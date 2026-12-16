# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Per-layer quality line during a conversion (policy, after the EXL3 comparison): for each finished decoder layer,
its error against the original on a few CHECK rows, printed and kept in work/quality.json (every job of the run adds to
it) and in the run record (work/run.json 'quality').

Check rows (policy, text audit): `--check-text FILE` (int64 token ids [rows, S], torch.save) gives the first `rows`
rows x `tokens` positions; at the start they are verified disjoint from the conversion's sample text (base + top-up
rows) by hash: no check row's first `tokens` ids equal any sample row's first `tokens` ids, and no whole check row
equals a sample row (the share of the check rows' 32-token windows found anywhere in the sample text is recorded too,
for information). Without --check-text, or when the check fails, the first sample rows are used and every figure is
labelled 'in-sample, not a quality figure' (numbers kept in quality.json under in_sample = true, never printed as a
quality figure; the relative warning still runs).
The check rows run through the ORIGINAL layers alongside the capture (after the statistics hooks are off; their
stream is kept in work/quality_x.pt for a resumed job), so each measured layer has its input x and original output y0.
Once the layer's records exist (L###.pt), in layer order, the layer is rebuilt with its records' weights (decoded
exactly as the readers decode the file; tensors stored exact keep the checkpoint's) and run:
  isolated    rel = ||layer_q(x) - y0||_F / ||y0||_F (and the median over tokens of the per-token ratio)
  cumulative  the same for z_{l+1} = layer_q(z_l), z_first = the first measured layer's x (our own stream)
the measure of bench/validation/layer_compare.py (bench-moe). A layer whose isolated error is above `warn` x the median
of its neighbours (up to 2 on each side) is flagged (QUALITY WARNING). Nothing is refused; the file does not change
(not a signature input). Streamed mode only; MTP not measured.
"""
from __future__ import annotations

import hashlib
import json
import statistics
from enum import Enum
from pathlib import Path

import torch

from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
from fitq.format.hadamard import unrotate_weight
from fitq.format.records import MXFP8Tensor, NVFP4Tensor, PackedTensor, Plain6Tensor, Plain8Tensor, SignVector

NGRAM = 32


def record_weight(rec, signs: dict, device) -> torch.Tensor:
    """W fp32 [N, K] in the original basis of a PackedTensor / Plain8Tensor / Plain6Tensor / NVFP4Tensor / MXFP8Tensor
    record (the reader's arithmetic: hxfile HxFile.weight). signs: {key: bool neg} of the sign vectors."""
    from fitq.format.container import code_choice, dequant_packed, dequant_u8, rht_from_signs, untile
    if isinstance(rec, (NVFP4Tensor, MXFP8Tensor)):   # kept as released: original basis, no rotation
        from fitq.format import blockfp
        nv = isinstance(rec, NVFP4Tensor)
        return torch.from_numpy(blockfp.values("nvfp4" if nv else "mxfp8", rec.data.cpu().numpy(),
                                               rec.scale.cpu().numpy(), rec.tensor_scale if nv else None,
                                               None if nv else rec.elem)).to(device)
    N, K = rec.shape
    if isinstance(rec, PackedTensor):
        from fitq.format.codes import read_code_set, SNAPSHOT
        snap = read_code_set(rec.code["code"], SNAPSHOT, V=rec.code.get("V"), centre=rec.code.get("centre"))
        cc = code_choice(rec.code["code"], snapshot=snap)
        st_dev = rec.states.to(device=device, dtype=torch.int64)
        if torch.device(device).type == "cuda":
            qb = cc.pm.qbytes(st_dev.reshape(-1, st_dev.shape[-1])).reshape(*st_dev.shape, cc.V)
        else:
            qb = cc.qbytes_cpu(st_dev)
        q = untile(qb)
        Wr = dequant_packed(q, rec.code["centre"], rec.code["unit"], rec.s_row.to(device))
    elif isinstance(rec, Plain8Tensor):
        Wr = dequant_u8(rec.u8.to(device), rec.s_row.to(device))
    elif isinstance(rec, Plain6Tensor):
        Wr = dequant_u8(rec.u6.to(device), rec.s_row.to(device), 32)
    else:
        raise TypeError(f"{getattr(rec, 'name', rec)}: not a packed / plain record")
    if rec.sign_in is not None and rec.sign_in not in signs:
        raise KeyError(f"{rec.name}: sign vector {rec.sign_in} not among the layer's records")
    U = rht_from_signs(K, rec.rot_in, signs.get(rec.sign_in), device)
    V = rht_from_signs(N, rec.rot_out, rec.out_neg, device)
    return unrotate_weight(Wr.to(device), U, V)


@torch.no_grad()
def apply_records(arch, layer, l: int, records: list, device) -> int:
    """Puts the decoded weights of a layer's records into the (original) layer module; returns the number replaced."""
    pfx = arch.layer_prefix(l)
    signs = {r.key: r.neg for r in records if isinstance(r, SignVector)}
    ex = arch.experts(layer)
    xm = arch.st.experts_module + "."
    from fitq.format.container import PrepackedRecord
    n = 0
    for r in records:
        if isinstance(r, PrepackedRecord):
            raise TypeError(f"{r.name}: apply_records requires unpacked records, not PrepackedRecord")
        if not isinstance(r, (PackedTensor, Plain8Tensor, Plain6Tensor, NVFP4Tensor, MXFP8Tensor)):
            continue
        W = record_weight(r, signs, device)
        rest = r.name[len(pfx):]
        if rest.startswith(xm):
            e, kind = rest[len(xm):].split(".")
            attr = "gate_up_proj" if kind == "gate_up" else "down_proj"
            p = getattr(ex, attr)
            if p.device.type == "cpu" and getattr(p, "_fitq_ro_mmap", False):
                p = torch.nn.Parameter(p.detach().clone(), requires_grad=False)
                setattr(ex, attr, p)
            p.data[int(e)].copy_(W.to(p.dtype))
        else:
            w = layer.get_submodule(rest[:-len(".weight")]).weight
            w.data.copy_(W.to(w.dtype))
        n += 1
        del W
    return n


def tok_sq(d: torch.Tensor) -> torch.Tensor:
    """per-position squared norm, fp32 [B, T] of d [B, T, ...] (fitq.convert.qside --per-token)"""
    return d.float().flatten(2).pow(2).sum(-1)


def rel_parts(y: torch.Tensor, y0: torch.Tensor, ref: torch.Tensor | None = None
              ) -> tuple[float, float, float, float]:
    """(||y - y0||_F / ||ref||_F, median_t ||y_t - y0_t|| / ||ref_t||, ||y - y0||_F, ||ref||_F), fp32.
    ref defaults to y0 (cumulative residual norm) or can be y0 - x0 (sublayer delta norm)."""
    d = (y.float() - y0.float()).flatten(2)
    r0 = (y0.float() if ref is None else ref.float()).flatten(2)
    num = float(d.norm())
    den = float(r0.norm())
    tot = float(num / max(den, 1e-30))
    per = (d.norm(dim=-1) / r0.norm(dim=-1).clamp_min(1e-30)).flatten()
    return tot, float(per.median()), num, den


def rel_delta(y: torch.Tensor, y0: torch.Tensor, x0: torch.Tensor) -> tuple[float, float, float, float]:
    """Layer isolation error normalized by sublayer delta ||y0 - x0||_F (avoids Pre-Norm layer 0/1 false alarms
    when residual norm ||y0||_F is small relative to deep layers). Falls back to ||y0||_F only if shapes differ
    or the sublayer delta is identically zero."""
    if y0.shape == x0.shape:
        delta = y0.float() - x0.float()
        if float(delta.norm()) > 1e-12:
            return rel_parts(y, y0, delta)
    return rel_parts(y, y0, y0)


def rel(y: torch.Tensor, y0: torch.Tensor) -> tuple[float, float]:
    """(||y - y0||_F / ||y0||_F, median over tokens of ||y_t - y0_t|| / ||y0_t||), fp32; y, y0 [B, T, ...]"""
    tot, med, _, _ = rel_parts(y, y0, y0)
    return tot, med


def flags(iso: dict, warn: float) -> list[int]:
    """layers whose isolated error is > warn x the median of up to 2 neighbours on each side"""
    out = []
    ls = sorted(iso)
    for i, l in enumerate(ls):
        nb = [iso[k] for k in ls[max(0, i - 2):i] + ls[i + 1:i + 3]]
        if nb and iso[l] > warn * statistics.median(nb):
            out.append(l)
    return out


def _row_hashes(ids: torch.Tensor) -> set:
    return {hashlib.sha256(r.to(torch.int64).numpy().tobytes()).hexdigest() for r in ids}


def _windows(ids: torch.Tensor, n: int) -> torch.Tensor:
    """int64 hash of every n-token window of every row (polynomial, wrapping), [rows * (S - n + 1)]"""
    if ids.shape[1] < n:
        return torch.empty(0, dtype=torch.int64)
    w = ids.to(torch.int64).unfold(1, n, 1)
    h = torch.zeros(w.shape[:2], dtype=torch.int64)
    for i in range(n):
        h = h * 1_000_003 + w[..., i]
    return h.flatten()


def disjoint(check: torch.Tensor, sample: torch.Tensor, T: int) -> dict:
    """check rows [R, S'] vs the sample text [N, S] by sha256 (the rule): no check row's first T ids equal a sample
    row's first T ids, no whole check row equals a sample row; NGRAM-window overlap share of the measured tokens
    (information)."""
    pref = len(_row_hashes(check[:, :T]) & _row_hashes(sample[:, :T])) if sample.shape[1] >= T else 0
    whole = len(_row_hashes(check) & _row_hashes(sample)) if sample.shape[1] == check.shape[1] else 0
    cw = _windows(check[:, :T], NGRAM)
    share = float(torch.isin(cw, _windows(sample, NGRAM)).double().mean()) if cw.numel() else 0.0
    return {"rows_equal_prefix": pref, "rows_equal": whole, f"window{NGRAM}_share_in_sample": share,
            "disjoint": pref == 0 and whole == 0}


class QualityState(str, Enum):
    OFF = "off"
    CONFIGURED = "configured"
    TRACKING = "tracking"
    STREAM_LOST = "stream_lost"


class LayerQuality:
    def __init__(self, rows: int, tokens: int, warn: float, log, work: Path | None = None):
        self.rows, self.tokens, self.warn, self.log = rows, tokens, warn, log
        self.work = work
        self.path = work / "quality.json" if work is not None else None
        self.xpath = work / "quality_x.pt" if work is not None else None
        self._state = QualityState.OFF if not (rows > 0 and tokens > 0) else QualityState.CONFIGURED
        self.held: dict = {}      # l -> (x, y0) on the CPU
        self.res: dict = {}       # l -> {"iso", "iso_med", "cum", "cum_med"} (+ earlier jobs' layers from path)
        self.check: dict = {}     # the check text record (name, sha256, rows, tokens, disjointness, in_sample)
        self.ids, self.x, self.x_next = None, None, None
        if self.path is not None and self.path.exists():
            old = json.loads(self.path.read_text())
            self.res = {int(l): r for l, r in old["layers"].items()}
            self.check = old.get("check", {})
        self.z, self.z_next = None, None
        self.tok: dict | None = None   # fitq.convert.qside --per-token: l -> per-position squared errors / norms (else off)

    def _xpath_for(self, layer_idx: int) -> Path | None:
        return (self.work / f"quality_x.{layer_idx % 2}.pt") if self.work is not None else None

    @property
    def on(self) -> bool:
        return self.rows > 0 and self.tokens > 0

    @property
    def in_sample(self) -> bool:
        return self.check.get("in_sample", True)

    def set_rows(self, check_text: str | None, sample: torch.Tensor, vocab: int | None = None, explicit: bool = True):
        """the check rows: --check-text / the site's default (verified disjoint from the sample text) or, without, the
        first sample rows. A site default that does not fit this model (too few rows / tokens, ids beyond its
        vocabulary: e.g. a tiny test model) is logged and not used; a given --check-text that does not fit is refused."""
        R, T = self.rows, self.tokens
        ids = torch.load(Path(check_text), weights_only=True) if check_text else None
        if ids is not None:
            bad = (ids.dim() != 2 or ids.shape[0] < R or ids.shape[1] < T or
                   (vocab is not None and int(ids.max()) >= vocab) or int(ids.min()) < 0)
            if bad and explicit:
                raise SystemExit(f"--check-text {check_text}: token ids [rows, S] of this model with >= {R} rows of "
                                 f">= {T} tokens needed, got {tuple(ids.shape)} (max id {int(ids.max())}, vocabulary "
                                 f"{vocab})")
            if bad:
                self.log(f"quality: the site's check text {check_text} does not fit this model; not used")
                check_text, ids = None, None
        if check_text:
            p = Path(check_text)
            d = disjoint(ids[:R].to(torch.int64), sample, T)
            ids = ids[:R, :T].to(torch.int64)
            rec = dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), rows=R, tokens=T, **d,
                       in_sample=not d["disjoint"])
            if not d["disjoint"]:
                self.log(f"--check-text {p.name}: NOT disjoint from the sample text ({d}): figures are in-sample")
        else:
            ids = sample[:R, :T].to(torch.int64)
            rec = dict(name=None, rows=R, tokens=T, in_sample=True,
                       note="no --check-text: the first sample rows (in-sample, not a quality figure)")
        if self.check and {k: self.check.get(k) for k in ("name", "sha256", "rows", "tokens")} != \
                {k: rec.get(k) for k in ("name", "sha256", "rows", "tokens")}:
            raise SystemExit(f"quality: this work dir measured on {self.check}; now {rec}: same --check-text needed")
        self.check, self.ids = rec, ids
        self.log(f"quality check rows: {rec}")

    def start(self, arch, l: int, device):
        """the check rows' original stream at layer l (layer 0: the embedding; later: parity-keyed work/quality_x.{0,1}.pt
        or legacy work/quality_x.pt if it holds l, so a mid-layer crash never clobbers l's input stream)."""
        if not self.on:
            self._state = QualityState.OFF
            return
        if l == 0:
            self.x, self.x_next = arch.embed(self.ids.to(device)).cpu(), 0
        else:
            for cand in (self._xpath_for(l), self.xpath):
                if cand is not None and cand.exists():
                    d = torch.load(cand, weights_only=True)
                    if int(d["next"]) == l:
                        self.x, self.x_next = d["x"], l
                        break
        if self.x is not None:
            self._state = QualityState.TRACKING
        else:
            self._state = QualityState.STREAM_LOST
            self.log(f"quality: no check-row stream for layer {l} (resumed past it): not measured in this job")

    @torch.no_grad()
    def capture(self, arch, layer, l: int, measure: bool, device):
        """the ORIGINAL layer l on the check rows (call with the statistics hooks off); measure: keep (x, y0)"""
        if self._state != QualityState.TRACKING or self.x is None or self.x_next != l:
            return
        y0 = arch.run_layer(layer, l, self.x.to(device), self.ids).cpu()
        if measure:
            self.held[l] = (self.x, y0)
            if self.z is None and self.z_next is None:   # the first measured layer: our own stream starts here
                self.z, self.z_next = self.x, l
        self.x, self.x_next = y0, l + 1
        xp = self._xpath_for(l + 1)
        if xp is not None:
            atomic_torch_save({"next": l + 1, "x": y0}, xp)

    def advance(self, arch, assembled, records_of, device, layer_of=None, apply=None):
        """measures every held layer whose records exist, in layer order (cumulative needs the previous layer); apply:
        puts layer l's weights into the module instead of apply_records(records_of(l)) (fitq.convert.qside's file source)"""
        for l in sorted(self.held):
            if not assembled(l):
                break
            x, y0 = self.held.pop(l)
            layer = layer_of(l) if layer_of is not None else None
            if layer is None:
                layer = arch.build_layer(l)
            if apply is not None:
                apply(arch, layer, l, device)
            else:
                apply_records(arch, layer, l, records_of(l), device)
            with torch.no_grad():
                yq = arch.run_layer(layer, l, x.to(device), self.ids)
                yq_cpu = yq.cpu()
                iso, iso_med, iso_num, iso_den = rel_delta(yq_cpu, y0, x)
                iso_y0, _ = rel(yq_cpu, y0)
                r = {"iso": iso, "iso_med": iso_med, "iso_num": iso_num, "iso_den": iso_den, "iso_y0": iso_y0}
                tok = None
                if self.tok is not None:   # fitq.convert.qside --per-token: squared error / norm per position [rows, S]
                    tok = {"norm": tok_sq(y0), "iso": tok_sq(yq_cpu.float() - y0.float())}
                if self.z is not None and self.z_next == l:
                    zq = arch.run_layer(layer, l, self.z.to(device), self.ids).cpu()
                    r["cum"], r["cum_med"], r["cum_num"], r["cum_den"] = rel_parts(zq, y0)
                    if tok is not None:
                        tok["cum"] = tok_sq(zq.float() - y0.float())
                    self.z, self.z_next = zq, l + 1
                else:
                    self.z = None   # a layer not measured in order (resumed run): cumulative stops here
            del layer, yq
            if tok is not None:
                self.tok[l] = tok
            self.res[l] = r
            if self.path is not None:   # every job of a run adds to the same record (the card job and the write job)
                atomic_write_json(self.path, {"check": self.check, "in_sample": self.in_sample,
                                              "layers": {str(k): v for k, v in sorted(self.res.items())}}, indent=1)
            if self.in_sample:
                line = f"quality layer {l}: in-sample, not a quality figure"
            else:
                line = (f"quality layer {l}: isolated {iso * 100:.3f} % (token median {iso_med * 100:.3f} %, "
                        f"num={iso_num:.4g}, den={iso_den:.4g})"
                        + (f", cumulative {r['cum'] * 100:.3f} %" if "cum" in r else "")
                        + f" [check text {self.check['name']}]")
            prev = {k: v["iso"] for k, v in self.res.items() if l - 2 <= k <= l}
            if l in flags(prev, self.warn) and len(prev) > 1:
                line += f"  QUALITY WARNING: > {self.warn:g}x its previous layers" + \
                        (" (relative, on in-sample rows)" if self.in_sample else "")
            self.log(line)

    def summary(self) -> dict:
        iso = {l: r["iso"] for l, r in self.res.items()}
        if not iso:
            return {}
        fl = flags(iso, self.warn)
        for l in fl:
            self.log(f"QUALITY WARNING layer {l}: isolated error > {self.warn:g}x the median of its neighbours"
                     + (" (relative, on in-sample rows)" if self.in_sample else f" ({iso[l] * 100:.3f} %)"))
        return {"check": self.check, "in_sample": self.in_sample, "warn": self.warn,
                "measure": "isolated rel ||y - y0||_F / ||y0 - x0||_F; cumulative rel ||z - y0||_F / ||y0||_F",
                "figures": "in-sample, not a quality figure" if self.in_sample else "quality figures (check text "
                "disjoint from the sample text)", "layers": {str(l): r for l, r in sorted(self.res.items())},
                "flagged": fl}

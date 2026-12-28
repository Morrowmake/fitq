# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Drafter checkpoints: a speculative-decoding drafter stored as a FITQ 2.0 folder, paired to one target.

    fitq drafter DRAFTER_DIR TARGET_DIR OUT_DIR [--linear plain8|fq4|fq5|fq6]
    fitq drafter MODEL_DIR TARGET_DIR OUT_DIR --prefix PREFIX ...

Two sources, one folder layout:
- a standalone drafter checkpoint (e.g. DFlash2): every tensor of the directory;
- a drafter built into a model's own checkpoint: ``--prefix`` selects its tensors.

Rounding (H = I, no input statistics):
- ``plain8`` (default): unrotated by default (``rot_in = 1``, ``rot_out = 1``, zero sign vectors;
  pass ``--rot-in-max`` to enable rotated basis W U^T with input sign key ``DRAFT.in.<module>``),
  rounded to nearest per row with ``Plain8Quantizer``.
- ``fq4`` / ``fq5`` / ``fq6`` (FITQ 2.0 packed codes): rotated basis W U^T
  (``rot_out = 1``, Hadamard block capped by ``--rot-in-max``), FP32 RMS row scale,
  tail-biting beam Viterbi with H = I (no tap capture needed, zero target KL impact).
- Optional ``--hot-vocab FILE.bin`` (``uint32[K]``, K > 0 and K % 128 == 0, unique token ids):
  embeds the hot vocabulary table as an exact U32 record ``hot_vocab`` (role ``drafter``) and
  records ``meta.drafter.hot_vocab``.
- Optional ``--codebook-kind int8row``: stores matching 2-D codebook / embedding tables per row
  in FITQ 2.0 ``int8row`` format (default ``exact``).
- Optional ``--slice-codebooks-to-hot-vocab`` (with ``--hot-vocab``): row-slices matching 2-D
  ``[V, D]`` codebook tensors where ``V == target_vocab_size`` down to ``[K_hot, D]`` indexed by
  ``hot_vocab``, recording ``meta.drafter.codebooks_sliced_to_hot_vocab = true``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

LINEAR_RE = r"(^|\.)(fc\d*|[a-z_]*proj[a-z_]*|w[123]|dense)\.weight$"
CODEBOOK_RE = r"(^|\.)([a-z0-9_]*codebook[a-z0-9_]*|[a-z0-9_]*embeddings?|embed_tokens)(\.weight)?$"
SLICE_CODEBOOK_RE = r"(^|\.)[a-z0-9_]*codebook[a-z0-9_]*(\.weight)?$"
CODEBOOK_KINDS = ("exact", "int8row")
PACKED_KINDS = ("fq4", "fq5", "fq6")
KINDS = ("exact", "int8", "plain8") + PACKED_KINDS
FORMATS = ("2.0", "2.0-dev")
ROLE = "drafter"
HOT_VOCAB_RECORD = "hot_vocab"
FILE_EXT = ".fitq"


def _target_header(target):
    """(path, header dict, stored header text) of a target file / folder after header-level integrity checks."""
    from fitq.format import container as hx
    from fitq.format.codes import is_legacy
    p = hx.resolve_weights_path(target)
    if not (p.suffix == hx.FILE_EXT or hx.is_v2_manifest_path(p)) or not p.is_file():
        raise SystemExit(f"--target {target}: not a FITQ file ({hx.FILE_EXT} / {hx.MANIFEST_NAME}) or model folder")
    try:
        _, hdr, text = hx.read_header_text(p)
        size = hx.expected_size(hdr)
        m = hdr["meta"]
        if is_legacy(m):
            sig = hashlib.sha256(hx.canonical_json({
                "meta": {k: v for k, v in m.items() if k != "signature"},
                "tensors": hdr["tensors"],
            }).encode()).hexdigest()
            ok = sig == m.get("signature")
        else:
            stored, sig = hx.stored_signature10(text)
            ok = sig == stored and m.get("weights_sha256") == hx.header_weights_sha256(hdr, text)
    except (hx.HxFormatError, ValueError, KeyError) as e:
        raise SystemExit(f"--target {p}: not a readable FITQ header ({e})") from None
    if not ok or p.stat().st_size != size:
        raise SystemExit(
            f"--target {p}: signature / weights_sha256 or size does not match its header (a damaged or partial file)"
        )
    return p, hdr, text


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def target_identity(target, *, pin_target_weights: bool = False) -> dict:
    """Target identity for ``meta.drafter.target`` (SPEC §4.2.4).

    Always records required ``model_type`` and ``config_sha256`` so generic drafters pair with any
    FITQ quantization of the same base model. Includes optional ``weights_sha256`` only when
    ``pin_target_weights=True``.
    """
    from fitq.format import container as hx
    p, hdr, text = _target_header(target)
    t_meta = hdr["meta"]
    if t_meta.get("partial") is not None:
        raise SystemExit(
            f"--target {p}: target is a partial layer-set file (meta.partial={t_meta['partial']!r}), "
            f"not a complete model; drafter pairing requires a complete target checkpoint"
        )
    if t_meta.get("trim") is not None:
        raise SystemExit(
            f"--target {p}: target is a trimmed engine-check file (meta.trim={t_meta['trim']!r}), "
            f"not a complete model; drafter pairing requires a complete target checkpoint"
        )
    model = t_meta.get("model") or {}
    model_type = model.get("model_type")
    config_sha256 = model.get("config_sha256")
    if not isinstance(model_type, str) or not model_type:
        raise SystemExit(f"--target {p}: meta.model.model_type is missing (required by SPEC §4.2.4)")
    if not isinstance(config_sha256, str) or not _HEX64_RE.match(config_sha256):
        raise SystemExit(
            f"--target {p}: meta.model.config_sha256 is missing or not 64 lowercase hex digits (required by SPEC §4.2.4)"
        )
    ident: dict[str, str] = {"model_type": model_type, "config_sha256": config_sha256}
    if pin_target_weights:
        ident["weights_sha256"] = hx.header_weights_sha256(hdr, text)
    return ident


def pairs(drafter, target) -> tuple[bool, str]:
    """(pairs, why) of a drafter file with a target file (SPEC §4.2.4).

    Generic drafters pair by required ``(model_type, config_sha256)``. When optional
    ``weights_sha256`` is also present on ``meta.drafter.target``, exact ``weights_sha256``
    equality is enforced as well.
    """
    from fitq.format import container as hx
    _, dh = hx.header(hx.resolve_weights_path(drafter))
    d_meta = dh["meta"]
    if d_meta.get("partial") is not None:
        return False, f"drafter is a partial layer-set checkpoint (meta.partial={d_meta['partial']!r}), not a complete model"
    if d_meta.get("trim") is not None:
        return False, f"drafter is a trimmed engine-check checkpoint (meta.trim={d_meta['trim']!r}), not a complete model"
    want = ((d_meta.get("drafter") or {}).get("target")) or {}
    if not isinstance(want, dict):
        return False, "meta.drafter.target is missing or not an object"
    w_type = want.get("model_type")
    w_cfg = want.get("config_sha256")
    if not isinstance(w_type, str) or not w_type:
        return False, "meta.drafter.target.model_type is missing or empty"
    if not isinstance(w_cfg, str) or not _HEX64_RE.match(w_cfg):
        return False, "meta.drafter.target.config_sha256 is missing or not 64 lowercase hex digits"

    _, th, text = _target_header(target)
    t_meta = th["meta"]
    if t_meta.get("partial") is not None:
        return False, f"target is a partial layer-set checkpoint (meta.partial={t_meta['partial']!r}), not a complete model"
    if t_meta.get("trim") is not None:
        return False, f"target is a trimmed engine-check checkpoint (meta.trim={t_meta['trim']!r}), not a complete model"
    t_model = t_meta.get("model") or {}
    t_type = t_model.get("model_type")
    t_cfg = t_model.get("config_sha256")
    if w_type != t_type:
        return False, f"model_type differs (drafter {w_type!r}, target {t_type!r})"
    if w_cfg != t_cfg:
        return False, f"config_sha256 differs (drafter {w_cfg[:16]}, target {str(t_cfg)[:16]})"

    if "weights_sha256" in want:
        w_sha = want["weights_sha256"]
        if not isinstance(w_sha, str) or not _HEX64_RE.match(w_sha):
            return False, "meta.drafter.target.weights_sha256 is not 64 lowercase hex digits"
        got = hx.header_weights_sha256(th, text)
        if w_sha != got:
            return False, f"weights_sha256 differs (drafter {w_sha[:16]}, target {got[:16]})"
        return True, f"pinned: model_type={w_type}, config_sha256={w_cfg[:16]}, weights_sha256={got[:16]}"
    return True, f"generic: model_type={w_type}, config_sha256={w_cfg[:16]}"


def _split_pass_cpu(pm, X: "torch.Tensor", start: "torch.Tensor", end: "torch.Tensor | None", keep: int) -> "torch.Tensor":
    """Pure-torch CPU tail-biting beam pass for FITQ 2.0 V=4 trellis codes (fq4/fq5/fq6)."""
    import torch
    from fitq.convert.enc.pmvit import M32, mul32
    sp = pm.fitq2
    if sp is None:
        raise RuntimeError(f"{pm.name}: CPU trellis encoder requires a V=4 FITQ 2.0 code")
    L, kS_c, f_bits, sc, delta = sp["L"], sp["kS_c"], sp["f_bits"], sp["sc"], sp["delta"]
    K0, K1 = sp["K0"], sp["K1"]
    mode_id = int(sp["mode_id"])
    if mode_id not in (1, 2, 3):
        raise RuntimeError(f"{pm.name}: CPU trellis encoder does not support mode_id={mode_id}")
    c_max = int(sp["max_c"]) + 1
    LG = L - kS_c
    maskL, maskG = pm.maskL, pm.maskG
    R = 1 << kS_c
    c_vals = torch.arange(c_max, dtype=torch.float32)
    f_vals = torch.arange(1 << f_bits, dtype=torch.float32)
    q_grid = (sc * c_vals[:, None] + delta * f_vals[None, :] - float(pm.centre)) * float(pm.unit)  # [c_max, F]
    c_all = torch.arange(R, dtype=torch.long)
    B, n, _ = X.shape
    out = torch.empty(B, n, dtype=torch.int64)
    for b in range(B):
        diff = X[b, :, :, None, None] - q_grid[None, None, :, :]
        tab_err, tab_f = (diff * diff).min(dim=-1)  # [n, 4, c_max]
        kept = torch.tensor([int(start[b]) & maskG], dtype=torch.long)
        Mk = torch.zeros(1, dtype=torch.float32)
        eb = None if end is None else (int(end[b]) & maskG)
        hist = []
        for t in range(n):
            ph = t & 3
            s = ((kept[:, None] << kS_c) | c_all[None, :]) & maskL
            s_flat = s.reshape(-1)
            A = mul32(s_flat, K0[ph])
            cw = ((A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)) & M32
            if mode_id == 2:
                Bv = mul32(s_flat, K1[ph])
                cw = (cw + (Bv & 0x0F0F0F0F)) & M32
            elif mode_id == 3:
                Bv = mul32(s_flat, K1[ph])
                cw = (cw + (Bv & 0x0F0F0F0F) + ((Bv >> 4) & 0x0F0F0F0F)) & M32
            step_e = (
                tab_err[t, 0, cw & 0xFF]
                + tab_err[t, 1, (cw >> 8) & 0xFF]
                + tab_err[t, 2, (cw >> 16) & 0xFF]
                + tab_err[t, 3, (cw >> 24) & 0xFF]
            )
            cand_cost = (Mk[:, None] + step_e.reshape(kept.shape[0], R)).reshape(-1)
            cand_u = s_flat & maskG
            cand_par = torch.arange(kept.shape[0], dtype=torch.long).repeat_interleave(R)
            if eb is not None:
                dd = n - 1 - t
                rem = LG - dd * kS_c
                if rem > 0:
                    cm = (1 << rem) - 1
                    ok = (cand_u & cm) == ((eb >> (dd * kS_c)) & cm)
                    cand_cost = torch.where(ok, cand_cost, torch.full_like(cand_cost, math.inf))
            fin = torch.isfinite(cand_cost).nonzero().flatten()
            if fin.numel() == 0:
                raise RuntimeError(f"{pm.name}: CPU split-trellis beam emptied at seq {b} step {t}")
            order = fin[torch.argsort(cand_cost[fin], stable=True)]
            seen_u: set[int] = set()
            sel: list[int] = []
            for idx_pos, uv in enumerate(cand_u[order].tolist()):
                if uv not in seen_u:
                    seen_u.add(uv)
                    sel.append(int(order[idx_pos]))
                    if len(sel) >= keep:
                        break
            sel_t = torch.tensor(sel, dtype=torch.long)
            kept = cand_u[sel_t]
            Mk = cand_cost[sel_t]
            hist.append((kept, cand_par[sel_t]))
        j = 0
        us = [0] * n
        for t in range(n - 1, -1, -1):
            idx_t, par_t = hist[t]
            us[t] = int(idx_t[j])
            j = int(par_t[j])
        g = int(start[b]) & maskG
        for t in range(n):
            st_c = ((g << kS_c) | (us[t] & (R - 1))) & maskL
            g = us[t]
            ph = t & 3
            st_t = torch.tensor(st_c, dtype=torch.long)
            A = int(mul32(st_t, K0[ph]))
            cw = ((A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)) & M32
            if mode_id == 2:
                Bv = int(mul32(st_t, K1[ph]))
                cw = (cw + (Bv & 0x0F0F0F0F)) & M32
            elif mode_id == 3:
                Bv = int(mul32(st_t, K1[ph]))
                cw = (cw + (Bv & 0x0F0F0F0F) + ((Bv >> 4) & 0x0F0F0F0F)) & M32
            f0 = int(tab_f[t, 0, cw & 0xFF])
            f1 = int(tab_f[t, 1, (cw >> 8) & 0xFF])
            f2 = int(tab_f[t, 2, (cw >> 16) & 0xFF])
            f3 = int(tab_f[t, 3, (cw >> 24) & 0xFF])
            fp = f0 | (f1 << 4) | (f2 << 8) | (f3 << 12)
            out[b, t] = st_c | (fp << 32)
    return out


def _encode_split_cpu(pm, X: "torch.Tensor") -> "torch.Tensor":
    import torch
    from fitq.convert.enc.pmvit import M32
    if not bool(torch.isfinite(X).all()):
        raise RuntimeError(f"{pm.name}: non-finite targets (NaN / inf)")
    n = X.shape[1]
    h = n // 2
    z = torch.zeros(X.shape[0], dtype=torch.long)
    st1 = _split_pass_cpu(pm, torch.roll(X, h, dims=1), z, None, pm.keep)
    o = ((st1[:, h] & M32) >> pm.kS_c) & pm.maskG
    return _split_pass_cpu(pm, X, o, o, pm.keep)


def load_hot_vocab(path: Path | str, vocab_size: int | None = None):
    """Read and validate a ``uint32[K]`` hot-vocab binary file (K > 0, K % 128 == 0, unique ids < vocab_size)."""
    import torch
    from fitq.format.records import ExactTensor
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"--hot-vocab {p}: file not found")
    raw = p.read_bytes()
    if len(raw) == 0 or len(raw) % 4 != 0:
        raise SystemExit(f"--hot-vocab {p}: byte length {len(raw)} is not a positive multiple of 4 (uint32)")
    t = torch.frombuffer(bytearray(raw), dtype=torch.uint32).clone()
    K = int(t.numel())
    if K % 128 != 0:
        raise SystemExit(f"--hot-vocab {p}: count {K} is not a multiple of 128")
    t64 = t.to(torch.int64)
    if int(torch.unique(t64).numel()) != K:
        raise SystemExit(f"--hot-vocab {p}: duplicate token ids in hot vocabulary")
    if vocab_size is not None and int(t64.max()) >= vocab_size:
        raise SystemExit(f"--hot-vocab {p}: token id {int(t64.max())} >= vocab_size {vocab_size}")
    meta = dict(tensor=HOT_VOCAB_RECORD, count=K, sha256=hashlib.sha256(raw).hexdigest())
    return ExactTensor(name=HOT_VOCAB_RECORD, tensor=t, role=ROLE), meta


def rounded(
    name: str,
    W: "torch.Tensor",
    kind: str,
    rots,
    layer: int,
    choice=None,
    *,
    fp32_scales: bool = False,
    orig_tensor: "torch.Tensor | None" = None,
):
    """(matrix record, sign record) of W [N, K]: rotated W U^T, rounded with H = I (no input statistics).
    Automatically promotes to ExactTensor (returning ``(ExactTensor, None)``) if the universal
    reconstruction-error guard triggers (e.g., near-identity joining projections like ``mtp_linear``)."""
    import sys as _sys
    import torch
    from fitq.convert.protect import check_recon_guard
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector
    N, K = W.shape
    if N % 16 or K % 16:
        raise SystemExit(
            f"{name}: shape [{N}, {K}] is not a multiple of 16 (a plain / packed matrix needs it); "
            f"exclude it with --linear-re to store it exact"
        )
    key = f"DRAFT.in.{name.removesuffix('.weight')}"
    U = rots.get(key, K)
    si_key = key if U.b > 1 else None
    sv = SignVector(key=key, neg=(U.signs < 0).cpu(), block=U.b) if U.b > 1 else None
    Wr = U.fwd(W.to(rots.device).double()).float()
    s_dtype = torch.float32 if fp32_scales else torch.float16
    if kind in PACKED_KINDS:
        assert choice is not None
        q = choice.quantizer(name, fp32_scales=fp32_scales)
        q.fit(Wr, None)
        q.fit_group(Wr, 0)
        if Wr.is_cuda:
            Qr = q.quantize(Wr, 0)
            st = q.last_states
        else:
            if getattr(choice, "starts", 1) != 1:
                raise SystemExit(
                    f"--starts {choice.starts}: CPU drafter encoding supports --starts 1 only; use --device cuda for multi-start"
                )
            st = _encode_split_cpu(choice.pm, q._tiles(Wr / q.s))
            Qr = q._untile(choice.pm.decode(st).to(Wr.dtype), N, K) * q.s
        wmse = float((Wr - Qr).pow(2).sum() / Wr.pow(2).sum().clamp_min(1e-30))
        trig, lim = check_recon_guard(choice, wmse)
        if trig:
            print(
                f"  WARNING: recon_guard: {name} ({choice.name}) wmse={wmse:.4%} > limit={lim:.2%} -> storing exact",
                file=_sys.stderr, flush=True,
            )
            exact_t = (orig_tensor if orig_tensor is not None else W).detach().cpu()
            return ExactTensor(name=name, tensor=exact_t, role=ROLE), None
        states = st.reshape(N // 16, K // 16, choice.nsteps).to(torch.int64).cpu()
        s = q.s.view(-1).to(s_dtype).cpu()
        rec = PackedTensor(
            name=name, layer=layer, shape=(N, K), code=choice.describe(), states=states, s_row=s,
            sign_in=si_key, rot_in=U.b, out_neg=None, rot_out=1, role=ROLE,
        )
        return rec, sv
    q = Plain8Quantizer(name, fp32_scales=fp32_scales)
    q.fit_group(Wr, 0)
    Qr = q.quantize(Wr, 0)
    wmse = float((Wr - Qr).pow(2).sum() / Wr.pow(2).sum().clamp_min(1e-30))
    trig, lim = check_recon_guard("plain8", wmse)
    if trig:
        print(
            f"  WARNING: recon_guard: {name} (plain8) wmse={wmse:.4%} > limit={lim:.2%} -> storing exact",
            file=_sys.stderr, flush=True,
        )
        exact_t = (orig_tensor if orig_tensor is not None else W).detach().cpu()
        return ExactTensor(name=name, tensor=exact_t, role=ROLE), None
    u = q.last_u.to(torch.uint8).cpu()
    s = q.s.view(-1).to(s_dtype).cpu()
    rec = Plain8Tensor(
        u8=u, name=name, layer=layer, shape=(N, K), s_row=s,
        sign_in=si_key, rot_in=U.b, out_neg=None, rot_out=1, role=ROLE,
    )
    return rec, sv


def source_record(model: Path, ck, prefix: str) -> dict:
    from fitq.convert.ckpt import read_header
    from fitq.format import container as hx
    base_dir = model.parent if model.is_file() else model
    cfg = base_dir / "config.json"
    if cfg.is_file():
        raw = cfg.read_bytes()
        cfg_sha = hashlib.sha256(raw).hexdigest()
        cfg_doc = json.loads(raw)
    elif model.is_file():
        cfg_sha = None
        cfg_doc = {}
    else:
        raise SystemExit(f"{model}: no config.json")
    headers = {}
    for fn in sorted(set(ck.map.values())):
        h = read_header(base_dir / fn)
        headers[fn] = {k: {kk: v[kk] for kk in ("dtype", "shape", "data_offsets")} for k, v in sorted(h.items())}
    return dict(
        config_sha256=cfg_sha,
        config=cfg_doc,
        headers_sha256=hashlib.sha256(hx.canonical_json(headers).encode()).hexdigest(),
        prefix=prefix,
    )


def _target_vocab_size(target) -> int | None:
    _, thdr, _ = _target_header(target)
    tensors_map = thdr.get("tensors") or {}
    if not isinstance(tensors_map, dict):
        return None
    emb_vocab = None
    for tname, tinfo in tensors_map.items():
        if not isinstance(tinfo, dict):
            continue
        sh = tinfo.get("shape")
        if not (isinstance(sh, list) and sh):
            continue
        role = tinfo.get("role")
        if role == "head" or str(tname).endswith("lm_head.weight"):
            return int(sh[0])
        if emb_vocab is None and (role == "embedding" or str(tname).endswith("embed_tokens.weight")):
            emb_vocab = int(sh[0])
    return emb_vocab


def convert(
    model,
    target,
    out,
    linear: str = "plain8",
    prefix: str = "",
    linear_re: str = LINEAR_RE,
    seed: int = 0,
    rot_in_max: int | None = None,
    fmt: str = "2.0",
    log=print,
    converter: dict | None = None,
    effort: str | None = None,
    device: str = "auto",
    hot_vocab: str | Path | None = None,
    pin_target_weights: bool = False,
    starts: int | None = None,
    codebook_kind: str = "exact",
    slice_codebooks_to_hot_vocab: bool = False,
) -> dict:
    """Write a FITQ 2.0 drafter folder ``out``; returns ``hxfile`` result dict."""
    import torch
    from fitq.convert.ckpt import Checkpoint
    from fitq.convert.runtime.version import version as converter_version
    from fitq.format import codes as _codes
    from fitq.format import container as hx
    from fitq.format.codes import CodeChoice, code_set, set_snapshot
    from fitq.format.hadamard import Rotations
    from fitq.format.records import ExactTensor
    from fitq.format.tables import int8_rows

    if fmt == "2.0-dev":
        fmt = "2.0"
    if fmt != "2.0":
        raise SystemExit(f"unsupported format {fmt!r}: FITQ 2.0 drafter emits FITQ 2.0 folders only")
    if linear not in KINDS:
        raise SystemExit(
            f"--linear {linear}: expected one of exact / int8 / fq6 / fq5 / fq4 "
            f"(other packed codes need input statistics from target taps)"
        )
    if codebook_kind not in CODEBOOK_KINDS:
        raise SystemExit(f"--codebook-kind {codebook_kind}: expected one of {' / '.join(CODEBOOK_KINDS)}")
    if slice_codebooks_to_hot_vocab and hot_vocab is None:
        raise SystemExit("--slice-codebooks-to-hot-vocab requires --hot-vocab")
    if linear == "int8":
        linear = "plain8"
    fp32_scales = True
    if device == "auto":
        dev = "cuda" if (linear in PACKED_KINDS and torch.cuda.is_available()) else "cpu"
    elif device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is not available")
        dev = device
    else:
        raise SystemExit(f"--device {device}: auto, cpu or cuda")
    if starts is None:
        starts = 1
    if starts not in (1, 2, 4):
        raise SystemExit(f"--starts {starts}: expected 1, 2, or 4")

    old_snap = _codes.SNAPSHOT
    set_snapshot(code_set(fmt))
    try:
        raw_model = Path(str(model)).expanduser()
        if raw_model.is_file() or raw_model.is_dir():
            model = raw_model
        else:
            from fitq.plan import PlanError, resolve_model_dir
            try:
                model = resolve_model_dir(model)
            except PlanError as e:
                raise SystemExit(str(e)) from None
        out_raw = Path(out)
        if out_raw.name.endswith(FILE_EXT):
            raise SystemExit(
                f"--out {out_raw}: FITQ 2.0 drafters write standard safetensors folders "
                f"(pass a directory, not {FILE_EXT})"
            )
        out_is_folder = True
        if out_raw.name == hx.MANIFEST_NAME:
            if out_raw.exists():
                raise SystemExit(f"{out_raw} exists; never overwritten")
            out = out_raw
        else:
            if out_raw.exists():
                raise SystemExit(f"{out_raw} exists; never overwritten")
            out = out_raw / hx.MANIFEST_NAME
        ident = target_identity(target, pin_target_weights=pin_target_weights)
        ck = Checkpoint(model)
        src_rec = source_record(model, ck, prefix)
        hv_rec, hv_meta, hv_idx = None, None, None
        slice_vocab_sz = None
        if hot_vocab is not None:
            cfg_doc = src_rec.get("config") or {}
            cfg_vocab_sz = cfg_doc.get("vocab_size")
            if cfg_vocab_sz is None and isinstance(cfg_doc.get("text_config"), dict):
                cfg_vocab_sz = cfg_doc["text_config"].get("vocab_size")
            tgt_vocab_sz = _target_vocab_size(target) if (cfg_vocab_sz is None or slice_codebooks_to_hot_vocab) else None
            vocab_sz = cfg_vocab_sz if cfg_vocab_sz is not None else tgt_vocab_sz
            hv_rec, hv_meta = load_hot_vocab(hot_vocab, int(vocab_sz) if vocab_sz is not None else None)
            if slice_codebooks_to_hot_vocab:
                slice_vocab_sz = int(tgt_vocab_sz if tgt_vocab_sz is not None else cfg_vocab_sz) if (tgt_vocab_sz is not None or cfg_vocab_sz is not None) else None
                if slice_vocab_sz is None:
                    raise SystemExit(
                        "--slice-codebooks-to-hot-vocab: unable to determine target vocab_size from target or source config"
                    )
                hv_idx = hv_rec.tensor.to(torch.int64)
        names = sorted(k for k in ck.map if k.startswith(prefix))
        if not names:
            raise SystemExit(f"{model}: no tensor under prefix {prefix!r}")
        rx = re.compile(linear_re)
        cb_rx = re.compile(CODEBOOK_RE)
        slice_cb_rx = re.compile(SLICE_CODEBOOK_RE)
        if prefix:
            layer_prefix = prefix + "layers."
            emb_name = prefix + "embed_tokens.weight"
            head_name = prefix + "lm_head.weight"
        else:
            if any(k.startswith("model.language_model.layers.") for k in names):
                base_pfx = "model.language_model."
            elif any(k.startswith("language_model.model.layers.") for k in names):
                base_pfx = "language_model.model."
            elif any(k.startswith("model.layers.") for k in names):
                base_pfx = "model."
            else:
                base_pfx = ""
            layer_prefix = base_pfx + "layers."
            emb_name = base_pfx + "embed_tokens.weight"
            head_name = (
                "language_model.lm_head.weight"
                if any(k == "language_model.lm_head.weight" for k in names)
                else "lm_head.weight"
            )
        file_names = hx.Names(layer_prefix, "mlp.experts", emb_name, head_name)
        from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, validate_rot_in_max
        if rot_in_max is None:
            eff_rot_in_max = 1 if linear in ("plain8", "exact") else DEFAULT_ROT_IN_MAX_20
        else:
            eff_rot_in_max = validate_rot_in_max(rot_in_max)
        rots = Rotations(seed, dev, eff_rot_in_max, None)
        choice = CodeChoice(linear, effort=effort, snapshot=fmt, starts=starts) if linear in PACKED_KINDS else None
        recs, nlin, ncb, ncb_sliced = [], 0, 0, 0
        for k in names:
            t = ck.get(k)
            rel_k = k[len(prefix):]
            if linear != "exact" and t.dim() == 2 and rx.search(rel_k):
                rec, sv = rounded(
                    k, t.float(), linear, rots, file_names.layer_of(k), choice=choice, fp32_scales=fp32_scales,
                    orig_tensor=t,
                )
                recs.append(rec)
                if sv is not None:
                    recs.append(sv)
                nlin += 1
            else:
                if (
                    slice_codebooks_to_hot_vocab
                    and hv_idx is not None
                    and slice_vocab_sz is not None
                    and t.dim() == 2
                    and int(t.shape[0]) == slice_vocab_sz
                    and slice_cb_rx.search(rel_k)
                ):
                    t = t.index_select(0, hv_idx)
                    ncb_sliced += 1
                if codebook_kind == "int8row" and t.dim() == 2 and cb_rx.search(rel_k):
                    cb_rec, _ = int8_rows(k, t, role=ROLE, need_recon=False)
                    recs.append(cb_rec)
                    ncb += 1
                else:
                    recs.append(ExactTensor(name=k, tensor=t, role=ROLE))
        if linear != "exact" and not nlin:
            raise SystemExit(
                f"--linear-re {linear_re!r} matches no 2-D tensor under {prefix!r}: nothing would be rounded"
            )
        if slice_codebooks_to_hot_vocab and not ncb_sliced:
            raise SystemExit(
                f"--slice-codebooks-to-hot-vocab: no 2-D codebook tensor matched shape[0] == {slice_vocab_sz}"
            )
        if hv_rec is not None:
            recs.append(hv_rec)
        drafter_meta = dict(target=ident, source=src_rec, linear=linear, linear_re=linear_re, statistics=None)
        if choice is not None:
            drafter_meta["effort"] = choice.effort
            if starts != 1:
                drafter_meta["starts"] = int(starts)
        if hv_meta is not None:
            drafter_meta["hot_vocab"] = hv_meta
        if codebook_kind != "exact":
            drafter_meta["codebook_kind"] = codebook_kind
        if slice_codebooks_to_hot_vocab:
            drafter_meta["codebooks_sliced_to_hot_vocab"] = True
        meta = dict(
            converter=converter or converter_version(),
            partial=None,
            drafter=drafter_meta,
            rotation={"rht": eff_rot_in_max != 1, "had_block_in": eff_rot_in_max, "had_block_out": None},
            seeds={"rotation": seed},
            snapshot=fmt,
            names=file_names.as_dict(),
            **({"a8_block_size": 128} if (fmt in ("2.0", "2.0-dev") and eff_rot_in_max != 1) else {}),
        )
        if out_is_folder:
            out.parent.mkdir(parents=True, exist_ok=True)
        res = hx.write(out, recs, meta, spool_dir=out.resolve().parent)
        if out_is_folder:
            from fitq.convert.runtime.atomic import atomic_write_text
            h = hashlib.sha256()
            with open(out, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            atomic_write_text(out.with_name(out.name + ".sha256"), f"{h.hexdigest()}  {out.name}\n")
        cb_note = f", {ncb} {codebook_kind} codebook(s)" if ncb else ""
        sl_note = f", {ncb_sliced} sliced" if ncb_sliced else ""
        hv_note = f", hot_vocab={hv_meta['count']}" if hv_meta is not None else ""
        tgt_meta = meta["drafter"]["target"]
        pin_note = f" weights_sha256={tgt_meta['weights_sha256'][:16]}" if "weights_sha256" in tgt_meta else " (generic)"
        log(
            f"drafter: {len(names)} tensors ({nlin} {linear}, {len(names) - nlin - ncb} exact{cb_note}{sl_note}{hv_note}) -> {out} "
            f"({res['file_bytes']} bytes), for target {tgt_meta['model_type']} "
            f"config_sha256={tgt_meta['config_sha256'][:16]}{pin_note}"
        )
        return res
    finally:
        set_snapshot(old_snap)
        from fitq.convert.enc.pmvit import clear_workspaces
        clear_workspaces()


class _DrafterArgumentParser(argparse.ArgumentParser):
    """Support positional ``fitq drafter SRC TARGET OUT`` alongside ``--model`` / ``--target`` / ``--out``."""

    def parse_args(self, args=None, namespace=None):
        ns = super().parse_args(args, namespace)
        for pos_k, opt_k, lbl in (("model_pos", "model", "SRC/--model"), ("target_pos", "target", "TARGET/--target"), ("out_pos", "out", "OUT/--out")):
            pv, ov = getattr(ns, pos_k, None), getattr(ns, opt_k, None)
            if pv and ov and pv != ov:
                self.error(f"{lbl} specified twice: {pv!r} and {ov!r}")
            val = ov or pv
            if not val:
                self.error(f"{lbl} is required")
            setattr(ns, opt_k, val)
        return ns


def parser() -> argparse.ArgumentParser:
    ap = _DrafterArgumentParser(prog="fitq drafter", description=__doc__.split("\n")[0])
    g_core = ap.add_argument_group("Core")
    g_core.add_argument("model_pos", nargs="?", default=None, metavar="SRC",
                        help="Drafter checkpoint dir, standalone .safetensors file, or target dir with --prefix")
    g_core.add_argument("target_pos", nargs="?", default=None, metavar="TARGET",
                        help="Target FITQ 2.0 model folder this drafter pairs with")
    g_core.add_argument("out_pos", nargs="?", default=None, metavar="OUT",
                        help="Output FITQ 2.0 drafter folder")
    g_core.add_argument("--model", default=None, help=argparse.SUPPRESS)
    g_core.add_argument("--target", default=None, help=argparse.SUPPRESS)
    g_core.add_argument("--out", default=None, help=argparse.SUPPRESS)
    g_core.add_argument(
        "--linear",
        default="int8",
        choices=KINDS,
        metavar="exact|int8|fq6|fq5|fq4",
        help="Linear weight storage: int8 (default, unrotated plain8) | exact | fq6 | fq5 | fq4",
    )
    g_core.add_argument("--hot-vocab", default=None, help="Optional uint32[K] (K %% 128 == 0) hot-vocab binary file to embed")
    g_core.add_argument(
        "--codebook-kind",
        default="exact",
        choices=CODEBOOK_KINDS,
        help="Storage for matching 2-D codebook / embedding tables: exact (default) | int8row",
    )
    g_core.add_argument(
        "--slice-codebooks-to-hot-vocab",
        action="store_true",
        help="Row-slice matching 2-D [V, D] codebooks (V == target_vocab_size) down to [K_hot, D] using --hot-vocab",
    )

    g_adv = ap.add_argument_group("Advanced")
    g_adv.add_argument("--effort", default=None, help="Code effort for packed drafters (e.g. 1x, 2x, keep1024)")
    g_adv.add_argument("--prefix", default="", help="Built-in drafter: only tensors whose name starts with PREFIX")
    g_adv.add_argument("--linear-re", default=LINEAR_RE, help="Regex for 2D matrices (after PREFIX) stored in --linear")
    g_adv.add_argument("--starts", type=int, default=None, choices=(1, 2, 4), help="Cyclic multi-start count for packed drafters (default: 1; 2 or 4 opt-in)")
    g_adv.add_argument("--seed", type=int, default=0)
    g_adv.add_argument(
        "--rot-in-max",
        type=int,
        default=None,
        help="Cap input Hadamard block size (default: 1 unrotated for plain8; 128 for fq4/fq5/fq6)",
    )
    g_adv.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    g_adv.add_argument(
        "--pin-target-weights",
        action="store_true",
        help="Pin meta.drafter.target.weights_sha256 to this exact quantized target (default: generic model_type + config_sha256 pairing)",
    )
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    from fitq.format.blockfp import BlockFPError
    from fitq.format.container import HxFormatError
    try:
        convert(
            a.model, a.target, a.out, a.linear, a.prefix, a.linear_re, a.seed, a.rot_in_max, "2.0",
            effort=a.effort, device=a.device, hot_vocab=a.hot_vocab, pin_target_weights=a.pin_target_weights,
            starts=a.starts, codebook_kind=a.codebook_kind,
            slice_codebooks_to_hot_vocab=a.slice_codebooks_to_hot_vocab,
        )
    except (FileNotFoundError, ValueError, re.error, HxFormatError, BlockFPError, OSError) as exc:
        print(f"fitq drafter: {exc}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(f"fitq drafter: {exc.code}", file=sys.stderr)
            return 2
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

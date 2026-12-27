# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Dense ``H_in`` cache emitted during ``hout_run``'s unquantized BF16 forward pass.

During ``hout.build``, every decoder layer already runs an exact unquantized BF16 forward pass over the
calibration rows before the backward pass. For dense models (e.g. Nanbeige, Qwen-27B), capturing exact
triu-packed ``H_in`` during that forward pass lets ``convert`` skip 95-100% of dense activation capture
with 0-bit identical statistics.

All cache entries carry strict SHA-256 integrity hashes and a canonical signature over model identity,
``ids_sha256``, ``valid_mask_sha256``, ``seq_len``, ``n_layers``, ``dtype``, and ``text_id``. Stale,
incomplete, tampered, or mismatched caches are refused loudly via ``HinCacheError``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch

from fitq.convert.capture import HessianHooks
from fitq.convert.expert_tap_fast import pack_sym_triu, unpack_sym_triu
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.subprocess_orch import atomic_hash_torch_save
from fitq.convert.sources import _mask_sha256, file_sha256, ids_sha256
from fitq.convert.syrk import is_gram_psd

HIN_CACHE_FORMAT = "fitq.hout-hin-cache/1"
HIN_ACCUM_FORMAT = "fitq.hout-hin-accum/1"


class HinCacheError(RuntimeError):
    """Raised on any missing, stale, signature-mismatched, or corrupted dense ``H_in`` cache."""


def resolve_model_fingerprint(arch, model_dir: str | Path | None = None) -> str:
    """Stable model identity fingerprint for cache signature binding."""
    mid = getattr(arch, "model_id", None)
    if isinstance(mid, str) and mid:
        return mid
    if model_dir is not None:
        mp = Path(model_dir)
        cfg = mp / "config.json"
        if cfg.is_file():
            return f"cfg:{file_sha256(cfg)}"
        return f"path:{mp.resolve()}"
    return f"arch:{type(arch).__name__}:{getattr(arch, 'n_layers', 0)}:{getattr(arch, 'D', 0)}"


def compute_hin_signature(
    *,
    model_id: str,
    ids: torch.Tensor,
    n_layers: int,
    dtype: torch.dtype | str,
    valid_mask: torch.Tensor | None = None,
    text_id: str | None = None,
    position_weights: Any = None,
) -> str:
    """Compute canonical SHA-256 signature binding a dense ``H_in`` cache to exact model + calibration inputs."""
    if ids.ndim != 2:
        raise ValueError(f"compute_hin_signature: expected 2D ids [N, S], got {tuple(ids.shape)}")
    payload = {
        "format": HIN_CACHE_FORMAT,
        "model_id": str(model_id),
        "rows": int(ids.shape[0]),
        "seq_len": int(ids.shape[1]),
        "ids_sha256": ids_sha256(ids),
        "valid_mask_sha256": _mask_sha256(valid_mask) if valid_mask is not None else None,
        "text_id": None if text_id is None else str(text_id),
        "n_layers": int(n_layers),
        "dtype": str(dtype),
        "position_weights": position_weights,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def pack_hin_result(hres: dict, *, layer: int, sig: str) -> dict:
    """Pack a ``HessianHooks.result()`` dict into upper-triangle storage (2x smaller, 0-bit exact)."""
    h_triu: dict[str, torch.Tensor] = {}
    h_dims: dict[str, int] = {}
    h_dtypes: dict[str, str] = {}
    for k, mat in hres["H"].items():
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise HinCacheError(f"L{layer:03d}: non-square H[{k!r}] shape {tuple(mat.shape)}")
        d = int(mat.shape[0])
        dt = torch.float64 if mat.dtype == torch.float64 else torch.float32
        h_triu[k] = pack_sym_triu(mat.detach().to(device="cpu", dtype=dt), dtype=dt)
        h_dims[k] = d
        h_dtypes[k] = "float64" if dt == torch.float64 else "float32"
    return {
        "format": HIN_CACHE_FORMAT,
        "layer": int(layer),
        "sig": str(sig),
        "leader": dict(hres["leader"]),
        "n": {k: int(v) for k, v in hres["n"].items()},
        "n_tok": int(hres["n_tok"]),
        "H_triu": h_triu,
        "H_dims": h_dims,
        "H_dtypes": h_dtypes,
    }


def unpack_hin_record(
    obj: dict,
    *,
    expected_layer: int,
    expected_sig: str,
    device="cpu",
) -> dict:
    """Validate and unpack one triu-packed layer record into exact ``HessianHooks.result()`` format."""
    if not isinstance(obj, dict) or obj.get("format") != HIN_CACHE_FORMAT:
        raise HinCacheError(f"L{expected_layer:03d}: unexpected H_in cache format {obj.get('format') if isinstance(obj, dict) else type(obj)!r}")
    if int(obj.get("layer", -1)) != int(expected_layer):
        raise HinCacheError(f"L{expected_layer:03d}: cached layer index {obj.get('layer')!r} != expected {expected_layer}")
    if obj.get("sig") != expected_sig:
        raise HinCacheError(f"L{expected_layer:03d}: cached H_in signature mismatch (stale or incompatible cache)")
    leader = obj.get("leader")
    n_map = obj.get("n")
    h_triu = obj.get("H_triu")
    h_dims = obj.get("H_dims")
    h_dtypes = obj.get("H_dtypes")
    if not all(isinstance(x, dict) for x in (leader, n_map, h_triu, h_dims, h_dtypes)):
        raise HinCacheError(f"L{expected_layer:03d}: malformed H_in cache record structure")
    if set(h_triu.keys()) != set(h_dims.keys()) or set(h_triu.keys()) != set(h_dtypes.keys()):
        raise HinCacheError(f"L{expected_layer:03d}: inconsistent H_triu/H_dims/H_dtypes keys")
    out_h: dict[str, torch.Tensor] = {}
    for k, vec in h_triu.items():
        d = int(h_dims[k])
        dt_s = str(h_dtypes[k])
        if dt_s not in ("float32", "float64"):
            raise HinCacheError(f"L{expected_layer:03d}: unsupported dtype {dt_s!r} for {k!r}")
        dt = torch.float64 if dt_s == "float64" else torch.float32
        expected_len = d * (d + 1) // 2
        if not isinstance(vec, torch.Tensor) or vec.ndim != 1 or int(vec.numel()) != expected_len:
            raise HinCacheError(f"L{expected_layer:03d}: truncated or malformed triu vector for {k!r}")
        out_h[k] = unpack_sym_triu(vec, d, device=device, dtype=dt)
    return {
        "H": out_h,
        "leader": dict(leader),
        "n": {k: int(v) for k, v in n_map.items()},
        "n_tok": int(obj["n_tok"]),
    }


def should_emit_hin(arch, *, mode: str = "auto", shared_reduce=None) -> bool:
    """Decide whether ``hout_run`` should emit a dense ``H_in`` cache during its forward pass."""
    m = str(mode or "auto").strip().lower()
    if m == "auto":
        env_m = os.environ.get("FITQ_EMIT_HIN", "").strip().lower()
        if env_m in ("off", "0", "false", "no"):
            return False
        if env_m in ("on", "1", "true", "yes"):
            m = "on"
    if m in ("off", "0", "false", "no"):
        return False
    if shared_reduce is not None:
        return False
    if not (hasattr(arch, "run_layer") and hasattr(arch, "n_layers")):
        return False
    if int(getattr(arch, "n_layers", 0)) <= 0:
        return False
    from fitq.convert.runner import is_looped_arch

    if is_looped_arch(arch):
        return False
    if m == "on":
        return True
    # auto: enable automatically on dense (non-MoE) models where convert capture is 100% dense H_in.
    return not bool(getattr(arch, "moe", False))


class DenseHinEmitter:
    """Captures exact dense ``H_in`` during ``hout.build``'s BF16 forward pass via a non-invasive ``run_layer`` wrapper.

    Handles both single-chunk and multi-chunk (``--row-chunk`` / ``--budget-min`` resumable) builds cleanly:
    - Hooks only ``torch.no_grad()`` forward calls during ``phase == 'fwd'`` (never backward or ``prepare_hout``).
    - Verifies exact ``ids`` row alignment whenever ``valid_mask`` is active.
    - Persists atomic SHA-256-verified triu-packed ``L###.pt`` files and writes ``manifest.json`` ONLY on complete
      finish across all ``n_layers`` and all ``N`` rows.
    """

    def __init__(
        self,
        arch,
        ids: torch.Tensor,
        cache_dir: Path,
        work_dir: Path,
        *,
        model_id: str,
        row_chunk: int,
        valid_mask: torch.Tensor | None = None,
        text_id: str | None = None,
        log=print,
    ):
        self.arch = arch
        self.ids_cpu = ids.detach().to(device="cpu")
        self.N = int(self.ids_cpu.shape[0])
        self.S = int(self.ids_cpu.shape[1])
        self.L = int(arch.n_layers)
        self.row_chunk = max(1, min(int(row_chunk), self.N))
        self.nchunks = (self.N + self.row_chunk - 1) // self.row_chunk
        self.valid_mask = valid_mask.detach().to(device="cpu", dtype=torch.bool) if valid_mask is not None else None
        self.cache_dir = Path(cache_dir)
        self.work_dir = Path(work_dir)
        self.accum_dir = self.work_dir / "hin_accum"
        self.log = log
        self.signature = compute_hin_signature(
            model_id=model_id,
            ids=self.ids_cpu,
            n_layers=self.L,
            dtype=getattr(arch, "dtype", torch.bfloat16),
            valid_mask=self.valid_mask,
            text_id=text_id,
        )
        self._row_order = None
        self._orig_run_layer = None
        self._active_hooks: dict[int, HessianHooks] = {}
        self._active_layer_id: dict[int, int] = {}
        self._active_rows: dict[int, int] = {}
        self._active_chunk: int = 0
        self._done_chunk_layers: set[tuple[int, int]] = set()
        self._layer_shas: dict[str, str] = {}
        self._last_state_phase: str = "fwd"
        self._last_checked_layer: int | None = None
        self._restore_existing_progress()

    def _restore_existing_progress(self) -> None:
        """Reload already-finished layer files from a resumed run iff their signature matches."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for l in range(self.L):
            lp = self.cache_dir / f"L{l:03d}.pt"
            if not lp.is_file():
                continue
            try:
                obj = torch.load(lp, map_location="cpu", weights_only=False)
                if (
                    isinstance(obj, dict)
                    and obj.get("format") == HIN_CACHE_FORMAT
                    and int(obj.get("layer", -1)) == l
                    and obj.get("sig") == self.signature
                ):
                    self._layer_shas[lp.name] = file_sha256(lp)
                    for c in range(self.nchunks):
                        self._done_chunk_layers.add((c, l))
                else:
                    lp.unlink(missing_ok=True)
            except Exception:
                lp.unlink(missing_ok=True)
        if self.accum_dir.is_dir():
            for ap in self.accum_dir.glob("L*.accum.pt"):
                try:
                    aobj = torch.load(ap, map_location="cpu", weights_only=False)
                    if not isinstance(aobj, dict) or aobj.get("sig") != self.signature:
                        ap.unlink(missing_ok=True)
                    else:
                        l_i = int(aobj["layer"])
                        for c in aobj.get("chunks", ()):
                            self._done_chunk_layers.add((int(c), l_i))
                except Exception:
                    ap.unlink(missing_ok=True)

    def _read_hout_state(self) -> tuple[str, int]:
        sp = self.work_dir / "state.json"
        if not sp.is_file():
            return "fwd", 0
        try:
            st = json.loads(sp.read_text(encoding="utf-8"))
            self._row_order = st.get("row_layout", {}).get("order")
            return str(st.get("phase", "fwd")), int(st.get("chunk", 0))
        except Exception:
            return "fwd", 0

    def _chunk_span(self, chunk: int) -> tuple[int, int]:
        r0 = int(chunk) * self.row_chunk
        return r0, min(self.N, r0 + self.row_chunk) - r0

    def _finalize_chunk_layer(self, l: int, chunk: int) -> None:
        hooks = self._active_hooks.pop(l, None)
        self._active_layer_id.pop(l, None)
        self._active_rows.pop(l, None)
        if hooks is None:
            return
        try:
            if self.nchunks == 1:
                hres = hooks.result()
                lp = self.cache_dir / f"L{l:03d}.pt"
                sha = atomic_hash_torch_save(pack_hin_result(hres, layer=l, sig=self.signature), lp)
                self._layer_shas[lp.name] = sha
            else:
                self.accum_dir.mkdir(parents=True, exist_ok=True)
                ap = self.accum_dir / f"L{l:03d}.accum.pt"
                cur_H = {k: v.detach().to(device="cpu", dtype=torch.float64) for k, v in hooks.H.items()}
                cur_n = {k: int(v) for k, v in hooks.n.items()}
                cur_ntok = int(hooks.total_tokens())
                cur_leader = dict(hooks.leader)
                if ap.is_file():
                    prev = torch.load(ap, map_location="cpu", weights_only=False)
                    if prev.get("sig") != self.signature or prev.get("format") != HIN_ACCUM_FORMAT:
                        raise HinCacheError(f"{ap}: mismatched H_in chunk accumulator")
                    if list(prev["leader"].items()) != list(cur_leader.items()) or set(prev["H"]) != set(cur_H):
                        raise HinCacheError(f"L{l:03d}: leader map changed across hout chunks")
                    chunks = list(prev["chunks"])
                    if chunk not in chunks:
                        for k in cur_H:
                            prev["H"][k].add_(cur_H[k])
                            prev["n"][k] = int(prev["n"][k]) + cur_n[k]
                        prev["n_tok"] = int(prev["n_tok"]) + cur_ntok
                        chunks.append(int(chunk))
                        prev["chunks"] = sorted(chunks)
                    acc = prev
                else:
                    acc = {
                        "format": HIN_ACCUM_FORMAT,
                        "layer": int(l),
                        "sig": self.signature,
                        "leader": cur_leader,
                        "H": cur_H,
                        "n": cur_n,
                        "n_tok": cur_ntok,
                        "chunks": [int(chunk)],
                    }
                if len(acc["chunks"]) == self.nchunks:
                    out_H = {}
                    for k, v64 in acc["H"].items():
                        h64 = v64 / max(1, int(acc["n"][k]))
                        h32 = h64.float()
                        out_H[k] = (h32 if is_gram_psd(h32, 1e-3) else h64).cpu()
                    hres = {"H": out_H, "leader": acc["leader"], "n": acc["n"], "n_tok": int(acc["n_tok"])}
                    lp = self.cache_dir / f"L{l:03d}.pt"
                    sha = atomic_hash_torch_save(pack_hin_result(hres, layer=l, sig=self.signature), lp)
                    self._layer_shas[lp.name] = sha
                    ap.unlink(missing_ok=True)
                else:
                    atomic_hash_torch_save(acc, ap)
            self._done_chunk_layers.add((int(chunk), int(l)))
        finally:
            hooks.remove()

    def _wrapped_run_layer(self, layer, l: int, x: torch.Tensor, row_ids: torch.Tensor, *args, **kw):
        assert self._orig_run_layer is not None
        if torch.is_grad_enabled() or kw.get("prepare_hout") or l < 0 or l >= self.L:
            return self._orig_run_layer(layer, l, x, row_ids, *args, **kw)
        if l not in self._active_hooks or self._last_checked_layer != l:
            phase, chunk = self._read_hout_state()
            self._last_state_phase = phase
            self._active_chunk = chunk
            self._last_checked_layer = l
        else:
            phase, chunk = self._last_state_phase, self._active_chunk
        if phase != "fwd" or (chunk, l) in self._done_chunk_layers:
            return self._orig_run_layer(layer, l, x, row_ids, *args, **kw)

        r0, n_chunk = self._chunk_span(chunk)
        bs = int(row_ids.shape[0])
        if l not in self._active_hooks or self._active_layer_id.get(l) != id(layer):
            old = self._active_hooks.pop(l, None)
            if old is not None:
                old.remove()
            self._active_hooks[l] = HessianHooks(layer)
            self._active_layer_id[l] = id(layer)
            self._active_rows[l] = 0
        hooks = self._active_hooks[l]
        seen_r = self._active_rows[l]
        if seen_r + bs > n_chunk:
            # Unexpected extra no_grad pass (e.g. non-fwd recompute): detach and pass through cleanly.
            hooks.remove()
            self._active_hooks.pop(l, None)
            return self._orig_run_layer(layer, l, x, row_ids, *args, **kw)
        if self.valid_mask is not None:
            rows = slice(r0 + seen_r, r0 + seen_r + bs)
            if self._row_order is not None:
                rows = self._row_order[rows]
            width = int(row_ids.shape[1])
            expect_ids = self.ids_cpu[rows, :width]
            got_ids = row_ids.detach().to(device="cpu")
            if (expect_ids.shape != got_ids.shape or not torch.equal(expect_ids, got_ids)
                    or self.valid_mask[rows, width:].any()):
                raise HinCacheError(
                    f"L{l:03d}: hout forward row_ids misaligned at chunk {chunk} offset {seen_r}; refusing H_in cache"
                )
            hooks.valid_mask = self.valid_mask[rows, :width]
        else:
            hooks.valid_mask = None
        hooks.reset_call()
        out = self._orig_run_layer(layer, l, x, row_ids, *args, **kw)
        self._active_rows[l] = seen_r + bs
        if self._active_rows[l] == n_chunk:
            self._finalize_chunk_layer(l, chunk)
        return out

    def install(self) -> None:
        if self._orig_run_layer is not None:
            return
        self._orig_run_layer = self.arch.run_layer
        self.arch.run_layer = self._wrapped_run_layer

    def close(self) -> None:
        for hooks in list(self._active_hooks.values()):
            hooks.remove()
        self._active_hooks.clear()
        self._active_layer_id.clear()
        self._active_rows.clear()
        if self._orig_run_layer is not None:
            self.arch.run_layer = self._orig_run_layer
            self._orig_run_layer = None

    def finalize(self) -> Path:
        """Verify all ``n_layers`` are emitted and atomically write ``manifest.json``."""
        self.close()
        missing = [l for l in range(self.L) if f"L{l:03d}.pt" not in self._layer_shas]
        if missing:
            raise HinCacheError(
                f"H_in cache incomplete: missing {len(missing)} layer(s) (first: {missing[:8]}); manifest not written"
            )
        manifest = {
            "format": HIN_CACHE_FORMAT,
            "signature": self.signature,
            "n_layers": self.L,
            "rows": self.N,
            "seq_len": self.S,
            "files": dict(sorted(self._layer_shas.items())),
            "completed": True,
        }
        mp = self.cache_dir / "manifest.json"
        atomic_write_json(mp, manifest)
        shutil.rmtree(self.accum_dir, ignore_errors=True)
        self.log(f"hout: emitted triu-packed dense H_in cache ({self.L} layers) -> {self.cache_dir}")
        return mp

    def __enter__(self) -> "DenseHinEmitter":
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class HinCacheReader:
    """Strict, fail-closed reader for triu-packed dense ``H_in`` caches emitted by ``hout_run``."""

    def __init__(self, cache_dir: Path, *, expected_signature: str, n_layers: int | None = None):
        self.cache_dir = Path(cache_dir)
        self.expected_signature = str(expected_signature)
        mp = self.cache_dir / "manifest.json"
        try:
            has_manifest = mp.is_file()
        except OSError as exc:
            raise HinCacheError(f"{mp}: unreadable manifest.json path") from exc
        if not has_manifest:
            raise HinCacheError(f"{self.cache_dir}: missing manifest.json (incomplete or absent H_in cache)")
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HinCacheError(f"{mp}: unreadable manifest.json") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != HIN_CACHE_FORMAT:
            raise HinCacheError(f"{mp}: unsupported H_in cache format {manifest.get('format') if isinstance(manifest, dict) else None!r}")
        if not manifest.get("completed"):
            raise HinCacheError(f"{mp}: H_in cache manifest is not marked completed")
        if manifest.get("signature") != self.expected_signature:
            raise HinCacheError(
                f"{mp}: H_in cache signature mismatch (stale or incompatible model/calibration inputs)"
            )
        self.n_layers = int(manifest.get("n_layers", 0))
        if n_layers is not None and self.n_layers != int(n_layers):
            raise HinCacheError(f"{mp}: cached n_layers={self.n_layers} != expected {int(n_layers)}")
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise HinCacheError(f"{mp}: missing files table in manifest")
        self.files: dict[str, str] = {str(k): str(v) for k, v in files.items()}
        for l in range(self.n_layers):
            fname = f"L{l:03d}.pt"
            if fname not in self.files:
                raise HinCacheError(f"{mp}: missing layer entry {fname}")
            fp = self.cache_dir / fname
            try:
                has_layer = fp.is_file()
            except OSError as exc:
                raise HinCacheError(f"{fp}: unreadable cached H_in layer path") from exc
            if not has_layer:
                raise HinCacheError(f"{fp}: cached H_in layer file missing on disk")
        self.manifest = manifest

    def verify_all(self) -> None:
        """Verify SHA-256 of every cached layer file upfront."""
        for fname, want_sha in self.files.items():
            lp = self.cache_dir / fname
            if not lp.is_file():
                raise HinCacheError(f"{lp}: missing H_in layer file")
            got_sha = file_sha256(lp)
            if got_sha != want_sha:
                raise HinCacheError(f"{lp}: sha256 mismatch ({got_sha[:16]} != {want_sha[:16]})")

    def load_layer(self, layer: int, *, device="cpu") -> dict:
        """Verify SHA-256 + signature and unpack layer ``layer``'s exact ``HessianHooks.result()`` dict."""
        l = int(layer)
        fname = f"L{l:03d}.pt"
        want_sha = self.files.get(fname)
        if want_sha is None:
            raise HinCacheError(f"{self.cache_dir}: layer {l} not present in H_in cache manifest")
        lp = self.cache_dir / fname
        if not lp.is_file():
            raise HinCacheError(f"{lp}: missing H_in layer file")
        got_sha = file_sha256(lp)
        if got_sha != want_sha:
            raise HinCacheError(f"{lp}: sha256 mismatch ({got_sha[:16]} != {want_sha[:16]})")
        obj = torch.load(lp, map_location="cpu", weights_only=False)
        return unpack_hin_record(obj, expected_layer=l, expected_sig=self.expected_signature, device=device)


def try_open_hin_cache(
    cache_dir: Path | None,
    *,
    expected_signature: str,
    n_layers: int | None = None,
) -> HinCacheReader | None:
    """Open a dense ``H_in`` cache if ``cache_dir`` exists; refuse loudly if present but stale/corrupt."""
    if cache_dir is None or not Path(cache_dir).exists():
        return None
    return HinCacheReader(Path(cache_dir), expected_signature=expected_signature, n_layers=n_layers)


def maybe_open_dense_hin_cache(
    *,
    hout_dir: Path | None,
    arch,
    model_dir: str | Path,
    base_ids: torch.Tensor,
    base_vm: torch.Tensor | None,
    text: dict | None,
    rec: dict | None,
    up_on: bool,
    looped: bool,
    record_to: str | None,
    round_from: str | None,
    is_worker: bool,
    has_long_stream: bool,
    ends_too: bool,
    need_mtp_stream: bool,
    head_choice: Any,
    log=print,
) -> HinCacheReader | None:
    """Auto-open ``<hout_dir>/hin_cache`` by default for dense models when trunk hidden states are unneeded downstream."""
    env_raw = os.environ.get("FITQ_USE_HIN_CACHE", "1").strip().lower()
    if env_raw in ("0", "off", "false", "no"):
        return None
    if (
        hout_dir is None
        or is_worker
        or bool(getattr(arch, "moe", False))
        or up_on
        or looped
        or record_to
        or round_from
        or has_long_stream
    ):
        return None
    pos_w = (rec or {}).get("deviations", {}).get("position_weights")
    if pos_w is not None:
        return None
    # Trunk hidden states are still required after the layer loop when MTP or Hessian-rounded lm_head will run.
    need_trunk_hidden_out = bool(ends_too and (need_mtp_stream or head_choice not in ("int8row", "exact")))
    if need_trunk_hidden_out:
        return None
    hin_dir = Path(hout_dir) / "hin_cache"
    if not hin_dir.exists():
        return None
    expected_sig = compute_hin_signature(
        model_id=resolve_model_fingerprint(arch, model_dir),
        ids=base_ids,
        n_layers=int(arch.n_layers),
        dtype=getattr(arch, "dtype", torch.bfloat16),
        valid_mask=base_vm,
        text_id=(text.get("text_id") if isinstance(text, dict) else None),
        position_weights=pos_w,
    )
    reader = try_open_hin_cache(hin_dir, expected_signature=expected_sig, n_layers=int(arch.n_layers))
    if reader is not None:
        log(f"hout H_in cache: auto-active ({reader.n_layers} layers from {hin_dir}; skipping dense forward capture)")
    return reader

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bounded, SHA-verified BF16 teacher reference caching for ``fitq eval``.

Caches the original (teacher) model's exact post-final-norm, pre-``lm_head`` hidden states
at active scored token positions so repeated evaluations of different quantized checkpoints
(or activation/TP routes) against the same teacher model and evaluation corpus skip the
entire teacher trunk forward pass with bit-for-bit (0.0 diff) identical metrics.

Each cache entry consists of two sibling files under the cache directory:
  - ``<key>.pt``         — contiguous 2D tensor ``[T_scored, D]`` in the teacher's exact dtype
  - ``<key>.meta.json``  — schema version, full content-bound fingerprint, tensor shape/dtype,
                           and both payload file SHA-256 and raw tensor-bytes SHA-256

Writes are atomic (unique temp file + ``os.replace``, ``.pt`` committed before ``.meta.json``).
Corrupt, truncated, or mismatched entries are ignored cleanly and recomputed — never silently
producing wrong metrics. Default ``"auto"`` mode enforces a bounded LRU disk cap (default
``16 GiB``, configurable via ``FITQ_EVAL_REF_CACHE_MAX_GIB``) and skips writes gracefully
when free disk space is low or the target directory is unwritable. The cap applies to
identifiable cache pairs. Orphan payloads left by interrupted writes are preserved
outside the budget until the same key is rewritten.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import threading
import time
from typing import Any
import zipfile

import numpy as np
import torch

from fitq.eval_text import EvalError

REF_CACHE_SCHEMA_VERSION = "fitq-eval-ref-cache/1"
DEFAULT_REF_CACHE_MAX_GIB = 16.0
DEFAULT_REF_CACHE_MIN_FREE_GIB = 2.0

ENV_REF_CACHE_DIR = "FITQ_EVAL_REF_CACHE_DIR"
ENV_REF_CACHE_MAX_GIB = "FITQ_EVAL_REF_CACHE_MAX_GIB"
ENV_REF_CACHE_MIN_FREE_GIB = "FITQ_EVAL_REF_CACHE_MIN_FREE_GIB"

_SMALL_FILE_FULL_HASH_BYTES = 4 << 20   # 4 MiB: full SHA-256 for small weight files
_SINGLE_READ_MAX_BYTES = 512 << 20      # 512 MiB: single-read BytesIO verify + load
_SAMPLE_BYTES = 65536                   # 64 KiB head/mid/tail samples for large shards
_ORPHAN_GRACE_SECONDS = 60.0            # Do not reap fresh temp files from parallel writers
_MAX_SIDECAR_BYTES = 64 << 10
_CACHE_KEY = re.compile(r"[0-9a-f]{64}")
_TEMP_NAME = re.compile(_CACHE_KEY.pattern + r"\.(?:pt|meta\.json)(?:\.[0-9]+){3}\.tmp")

_DTYPE_TO_STR: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
    torch.float16: "fp16",
}
_STR_TO_DTYPE: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
}


class _CorruptCacheEntry(Exception):
    """Internal marker for any schema, fingerprint, size, SHA-256, or tensor integrity violation."""


def _parse_nonneg_gib_env(env_name: str) -> int | None:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        raise EvalError(f"Invalid {env_name}={raw!r}: expected non-negative float GiB") from None
    if not math.isfinite(val) or val < 0.0:
        raise EvalError(f"Invalid {env_name}={raw!r}: expected finite value >= 0")
    return int(val * (1 << 30))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(4 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _tensor_bytes_sha256(t: torch.Tensor) -> str:
    """Zero-copy chunked SHA-256 over raw bytes of a contiguous CPU tensor."""
    flat = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    h = hashlib.sha256()
    step = 16 << 20
    for i in range(0, int(flat.size), step):
        h.update(memoryview(flat[i : i + step]))
    return h.hexdigest()


def _nearest_existing_dir(path: Path) -> Path:
    cur = path
    while not cur.is_dir():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def device_compute_tag(dev: torch.device) -> str:
    """Compute-backend tag isolating CPU/MPS/GPU-arch rounding while sharing identical GPUs."""
    if dev.type == "cuda":
        try:
            major, minor = torch.cuda.get_device_capability(dev)
            return f"cuda:sm{int(major)}{int(minor)}"
        except Exception:
            return "cuda"
    return str(dev.type)


def fingerprint_model_dir(
    orig_dir: Path,
    *,
    model_settings: str | Path | None = None,
    trust_remote_code: bool = False,
) -> str:
    """Fast content-bound SHA-256 over model configs, weight files, and optional settings."""
    root = Path(orig_dir)
    h = hashlib.sha256()
    h.update(b"fitq-model-fp/1\0")

    cfg_files = (
        "config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "generation_config.json",
        "model_settings.json",
    )
    for fname in cfg_files:
        fp = root / fname
        if fp.is_file():
            h.update(f"cfg:{fname}\0".encode("utf-8"))
            h.update(_file_sha256(fp).encode("ascii"))

    if trust_remote_code:
        for pyf in sorted(root.glob("*.py")):
            if pyf.is_file():
                h.update(f"py:{pyf.name}\0".encode("utf-8"))
                h.update(_file_sha256(pyf).encode("ascii"))

    weight_files = sorted(p for p in root.glob("*.safetensors") if p.is_file())
    if not weight_files:
        weight_files = sorted(
            p for p in root.glob("*.bin")
            if p.is_file() and p.name not in ("training_args.bin", "optimizer.bin")
        )
    for wf in weight_files:
        st = wf.stat()
        sz = int(st.st_size)
        h.update(f"w:{wf.name}:{sz}:{int(st.st_mtime_ns)}\0".encode("utf-8"))
        if sz <= _SMALL_FILE_FULL_HASH_BYTES:
            h.update(_file_sha256(wf).encode("ascii"))
        else:
            with open(wf, "rb") as fh:
                h.update(fh.read(_SAMPLE_BYTES))
                mid = max(0, (sz - _SAMPLE_BYTES) // 2)
                fh.seek(mid)
                h.update(fh.read(_SAMPLE_BYTES))
                fh.seek(max(0, sz - _SAMPLE_BYTES))
                h.update(fh.read(_SAMPLE_BYTES))

    if model_settings is not None:
        ms_p = Path(model_settings)
        h.update(b"settings:")
        if ms_p.is_file():
            h.update(_file_sha256(ms_p).encode("ascii"))
        else:
            h.update(str(model_settings).encode("utf-8"))

    return h.hexdigest()


def count_active_scored_tokens(
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    row_lens: list[int],
    eff_bs: int,
) -> int:
    """Count exact scored positions evaluated by ``_score_logit_pair`` for this pass."""
    n_rows, s_len = int(ids.shape[0]), int(ids.shape[1])
    bs = max(1, int(eff_bs))
    total = 0
    for r0 in range(0, n_rows, bs):
        r1 = min(n_rows, r0 + bs)
        b_len = min(s_len, max(int(row_lens[r]) for r in range(r0, r1)))
        b_pred = max(0, b_len - 1)
        if b_pred > 0:
            total += int(score_mask[r0:r1, :b_pred].sum().item())
    return total


def fingerprint_pass_tokens(
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    row_lens: list[int],
    eff_bs: int,
) -> tuple[str, str, str]:
    """Return ``(ids_sha256, score_mask_sha256, row_lens_sha256)`` over exact active batch slices."""
    n_rows, s_len = int(ids.shape[0]), int(ids.shape[1])
    bs = max(1, int(eff_bs))
    ids_np = ids.detach().cpu().numpy()
    mask_np = score_mask.detach().cpu().numpy().astype(np.bool_, copy=False)
    h_ids = hashlib.sha256()
    h_mask = hashlib.sha256()
    for r0 in range(0, n_rows, bs):
        r1 = min(n_rows, r0 + bs)
        b_len = min(s_len, max(int(row_lens[r]) for r in range(r0, r1)))
        b_pred = max(0, b_len - 1)
        h_ids.update(int(r1 - r0).to_bytes(4, "little"))
        h_ids.update(int(b_len).to_bytes(4, "little"))
        h_ids.update(np.ascontiguousarray(ids_np[r0:r1, :b_len], dtype=np.int64).tobytes())
        h_mask.update(int(r1 - r0).to_bytes(4, "little"))
        h_mask.update(int(b_pred).to_bytes(4, "little"))
        if b_pred > 0:
            h_mask.update(np.ascontiguousarray(mask_np[r0:r1, :b_pred], dtype=np.uint8).tobytes())
    rl_sha = hashlib.sha256(
        json.dumps([int(x) for x in row_lens], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return h_ids.hexdigest(), h_mask.hexdigest(), rl_sha


def compute_ref_cache_key(
    *,
    model_fp: str,
    dtype: str,
    device_tag: str,
    trust_remote_code: bool,
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    row_lens: list[int],
    eff_bs: int,
    score_tokens_mode: str,
    scored_tokens: int,
) -> tuple[str, dict[str, Any]]:
    """Compute canonical SHA-256 cache key and full fingerprint payload for one eval pass."""
    ids_sha, mask_sha, rl_sha = fingerprint_pass_tokens(ids, score_mask, row_lens, eff_bs)
    fp: dict[str, Any] = {
        "schema_version": REF_CACHE_SCHEMA_VERSION,
        "model_fp": str(model_fp),
        "dtype": str(dtype),
        "device_tag": str(device_tag),
        "trust_remote_code": bool(trust_remote_code),
        "rows": int(ids.shape[0]),
        "seq_len": int(ids.shape[1]),
        "batch_size": int(eff_bs),
        "score_tokens_mode": str(score_tokens_mode),
        "scored_tokens": int(scored_tokens),
        "ids_sha256": ids_sha,
        "score_mask_sha256": mask_sha,
        "row_lens_sha256": rl_sha,
    }
    raw = json.dumps(fp, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), fp


class EvalRefCache:
    """Disk-backed, SHA-verified, bounded-LRU teacher reference hidden-state cache."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        mode: str = "auto",
        max_bytes: int | None = None,
        min_free_bytes: int = int(DEFAULT_REF_CACHE_MIN_FREE_GIB * (1 << 30)),
        quiet: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.mode = str(mode)
        self.max_bytes = None if max_bytes is None else max(0, int(max_bytes))
        self.min_free_bytes = max(0, int(min_free_bytes))
        self.quiet = bool(quiet)
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.skips = 0
        self.corrupt_misses = 0
        self.evictions = 0

    def _entry_paths(self, key: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{key}.pt", self.cache_dir / f"{key}.meta.json"

    def _scan_entries(self) -> list[tuple[int, str, Path, Path, int]]:
        """Return ``(mtime_ns, key, meta_path, pt_path, total_bytes)`` sorted oldest-first."""
        if not self.cache_dir.is_dir():
            return []
        entries: list[tuple[int, str, Path, Path, int]] = []
        now = time.time()
        try:
            dir_items = list(self.cache_dir.iterdir())
        except OSError:
            return []
        # A user-selected directory may be shared. A bare .pt file, even one
        # named after a SHA-256, cannot be identified as ours without its sidecar.
        for p in dir_items:
            try:
                if _TEMP_NAME.fullmatch(p.name):
                    st = p.lstat()
                    if stat.S_ISREG(st.st_mode) and now - st.st_mtime > _ORPHAN_GRACE_SECONDS:
                        p.unlink(missing_ok=True)
                    continue
                if not p.name.endswith(".meta.json"):
                    continue
                key = p.name.removesuffix(".meta.json")
                if not _CACHE_KEY.fullmatch(key):
                    continue
                pt_p, _ = self._entry_paths(key)
                mst, pst = p.lstat(), pt_p.lstat()
                if not stat.S_ISREG(mst.st_mode) or not stat.S_ISREG(pst.st_mode):
                    continue
                # Generated sidecars are small. Avoid loading arbitrary large files during scans.
                if mst.st_size > _MAX_SIDECAR_BYTES:
                    continue
                meta = json.loads(p.read_text(encoding="utf-8"))
                if (
                    isinstance(meta, dict)
                    and meta.get("schema_version") == REF_CACHE_SCHEMA_VERSION
                    and meta.get("key") == key
                    and meta.get("payload_file") == pt_p.name
                ):
                    entries.append((mst.st_mtime_ns, key, p, pt_p, mst.st_size + pst.st_size))
            except (OSError, ValueError, RecursionError):
                continue
        entries.sort(key=lambda item: (item[0], item[1]))
        return entries

    def _touch_lru(self, meta_path: Path) -> None:
        """Update ``meta_path`` mtime strictly above all existing entries for deterministic LRU order."""
        try:
            max_ns = 0
            if self.cache_dir.is_dir():
                for p in self.cache_dir.iterdir():
                    if p.name.endswith(".meta.json"):
                        try:
                            ns = int(p.stat().st_mtime_ns)
                            if ns > max_ns:
                                max_ns = ns
                        except OSError:
                            pass
            now_ns = time.time_ns()
            target_ns = max(now_ns, max_ns + 1_000_000)  # +1 ms strictly monotonic step
            os.utime(meta_path, ns=(target_ns, target_ns))
        except OSError:
            pass

    def _evict_to_budget(self, target_max_bytes: int, *, protect_key: str | None = None) -> int:
        """Evict oldest LRU entries until total cache bytes <= ``target_max_bytes``."""
        if target_max_bytes < 0:
            target_max_bytes = 0
        entries = self._scan_entries()
        total = sum(e[4] for e in entries)
        evicted = 0
        for _mtime, key, meta_p, pt_p, sz in entries:
            if total <= target_max_bytes:
                break
            if protect_key is not None and key == protect_key:
                continue
            try:
                meta_p.unlink(missing_ok=True)
                pt_p.unlink(missing_ok=True)
                total = max(0, total - sz)
                evicted += 1
            except OSError:
                continue
        self.evictions += evicted
        return evicted

    def _drop_corrupt(self, pt_path: Path, meta_path: Path) -> None:
        for p in (meta_path, pt_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def load(
        self,
        key: str,
        fingerprint: dict[str, Any],
        *,
        expected_scored_tokens: int,
    ) -> torch.Tensor | None:
        """Verify sidecar + payload SHA-256 and load cached tensor, or return ``None`` on miss/corruption."""
        pt_path, meta_path = self._entry_paths(key)
        if not meta_path.is_file() or not pt_path.is_file():
            self.misses += 1
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise _CorruptCacheEntry("metadata is not a JSON object")
            if meta.get("schema_version") != REF_CACHE_SCHEMA_VERSION:
                raise _CorruptCacheEntry(f"schema mismatch {meta.get('schema_version')!r}")
            if meta.get("key") != key:
                raise _CorruptCacheEntry("key mismatch")
            if meta.get("fingerprint") != fingerprint:
                raise _CorruptCacheEntry("fingerprint mismatch")
            if meta.get("payload_file") != pt_path.name:
                raise _CorruptCacheEntry("payload_file mismatch")

            exp_size = int(meta["file_size"])
            exp_fsha = str(meta["file_sha256"])
            exp_tsha = str(meta["tensor_sha256"])
            exp_shape = meta["shape"]
            exp_dt = _STR_TO_DTYPE.get(str(meta.get("tensor_dtype", "")).lower())
            if (
                exp_size <= 0
                or len(exp_fsha) != 64
                or len(exp_tsha) != 64
                or not isinstance(exp_shape, list)
                or len(exp_shape) != 2
                or int(exp_shape[0]) != int(expected_scored_tokens)
                or int(exp_shape[1]) <= 0
                or exp_dt is None
            ):
                raise _CorruptCacheEntry("invalid tensor metadata")

            actual_size = int(pt_path.stat().st_size)
            if actual_size != exp_size:
                raise _CorruptCacheEntry(f"size mismatch ({actual_size} != {exp_size})")

            if exp_size <= _SINGLE_READ_MAX_BYTES:
                raw = pt_path.read_bytes()
                if len(raw) != exp_size:
                    raise _CorruptCacheEntry(f"short read ({len(raw)} != {exp_size})")
                if hashlib.sha256(raw).hexdigest() != exp_fsha:
                    raise _CorruptCacheEntry("file SHA-256 mismatch")
                obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                del raw
            else:
                if _file_sha256(pt_path) != exp_fsha:
                    raise _CorruptCacheEntry("file SHA-256 mismatch")
                obj = torch.load(pt_path, map_location="cpu", weights_only=True)

            if not isinstance(obj, torch.Tensor):
                raise _CorruptCacheEntry(f"payload is {type(obj).__name__}, expected Tensor")
            if list(obj.shape) != [int(exp_shape[0]), int(exp_shape[1])]:
                raise _CorruptCacheEntry(f"tensor shape mismatch ({list(obj.shape)} != {exp_shape})")
            if obj.dtype != exp_dt:
                raise _CorruptCacheEntry(f"tensor dtype mismatch ({obj.dtype} != {exp_dt})")
            if _tensor_bytes_sha256(obj) != exp_tsha:
                raise _CorruptCacheEntry("tensor SHA-256 mismatch")
            if not bool(torch.isfinite(obj).all()):
                raise _CorruptCacheEntry("non-finite values in cached tensor")

            self._touch_lru(meta_path)
            self.hits += 1
            return obj.contiguous()
        except (
            _CorruptCacheEntry,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            EOFError,
            zipfile.BadZipFile,
        ) as exc:
            print(
                f"[fitq eval] ref-cache ignoring invalid/corrupt entry {key[:12]} ({exc}); recomputing",
                file=sys.stderr,
                flush=True,
            )
            self._drop_corrupt(pt_path, meta_path)
            self.corrupt_misses += 1
            self.misses += 1
            return None

    def save(
        self,
        key: str,
        fingerprint: dict[str, Any],
        tensor: torch.Tensor,
        *,
        pass_name: str | None = None,
    ) -> bool:
        """Atomically save a verified tensor + sidecar, enforcing LRU cap and free-disk guard."""
        t_cpu = tensor.detach().cpu().contiguous()
        if t_cpu.ndim != 2 or int(t_cpu.numel()) == 0:
            self.skips += 1
            return False
        dt_str = _DTYPE_TO_STR.get(t_cpu.dtype)
        if dt_str is None:
            self.skips += 1
            return False
        if not bool(torch.isfinite(t_cpu).all()):
            self.skips += 1
            return False

        raw_tensor_bytes = int(t_cpu.numel()) * int(t_cpu.element_size())
        tensor_sha = _tensor_bytes_sha256(t_cpu)
        pt_path, meta_path = self._entry_paths(key)

        raw_pt: bytes | None = None
        if raw_tensor_bytes <= _SINGLE_READ_MAX_BYTES:
            buf = io.BytesIO()
            torch.save(t_cpu, buf)
            raw_pt = buf.getvalue()
            del buf
            est_pt_size = len(raw_pt)
            file_sha: str | None = hashlib.sha256(raw_pt).hexdigest()
        else:
            est_pt_size = raw_tensor_bytes + 4096
            file_sha = None

        meta_stub = {
            "schema_version": REF_CACHE_SCHEMA_VERSION,
            "key": key,
            "payload_file": pt_path.name,
            "file_size": int(est_pt_size),
            "file_sha256": file_sha or ("0" * 64),
            "tensor_sha256": tensor_sha,
            "shape": [int(t_cpu.shape[0]), int(t_cpu.shape[1])],
            "tensor_dtype": dt_str,
            "pass_name": pass_name,
            "created_at": time.time(),
            "fingerprint": fingerprint,
        }
        est_meta_size = len(json.dumps(meta_stub, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        est_entry_bytes = int(est_pt_size) + int(est_meta_size)

        if self.max_bytes is not None:
            # Never evict for or commit an entry that _scan_entries cannot track.
            if not _CACHE_KEY.fullmatch(key) or est_meta_size > _MAX_SIDECAR_BYTES:
                self.skips += 1
                return False
            if self.max_bytes <= 0 or est_entry_bytes > self.max_bytes:
                print(
                    f"[fitq eval] ref-cache skip write: entry ({est_entry_bytes / (1 << 20):.2f} MiB) "
                    f"exceeds cap ({self.max_bytes / (1 << 20):.2f} MiB)",
                    file=sys.stderr,
                    flush=True,
                )
                self.skips += 1
                return False
            self._evict_to_budget(self.max_bytes - est_entry_bytes, protect_key=key)

        probe_dir = _nearest_existing_dir(self.cache_dir)
        try:
            free_bytes = int(shutil.disk_usage(probe_dir).free)
        except OSError as exc:
            print(
                f"[fitq eval] ref-cache skip write: cannot inspect disk space at {probe_dir} ({exc})",
                file=sys.stderr,
                flush=True,
            )
            self.skips += 1
            return False

        req_free = max(int(self.min_free_bytes), 2 * est_entry_bytes)
        if free_bytes < req_free:
            print(
                f"[fitq eval] ref-cache skip write: low disk space "
                f"({free_bytes / (1 << 30):.2f} GiB free < {req_free / (1 << 30):.2f} GiB required)",
                file=sys.stderr,
                flush=True,
            )
            self.skips += 1
            return False

        uniq = f"{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
        tmp_pt = self.cache_dir / f"{key}.pt.{uniq}.tmp"
        tmp_meta = self.cache_dir / f"{key}.meta.json.{uniq}.tmp"
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if raw_pt is not None:
                tmp_pt.write_bytes(raw_pt)
                actual_pt_size = len(raw_pt)
                actual_fsha = file_sha
                del raw_pt
            else:
                torch.save(t_cpu, tmp_pt)
                actual_pt_size = int(tmp_pt.stat().st_size)
                actual_fsha = _file_sha256(tmp_pt)
            assert actual_fsha is not None

            meta_stub["file_size"] = actual_pt_size
            meta_stub["file_sha256"] = actual_fsha
            meta_bytes = json.dumps(meta_stub, sort_keys=True, separators=(",", ":")).encode("utf-8")

            if self.max_bytes is not None and (
                len(meta_bytes) > _MAX_SIDECAR_BYTES or actual_pt_size + len(meta_bytes) > self.max_bytes
            ):
                tmp_pt.unlink(missing_ok=True)
                print(
                    f"[fitq eval] ref-cache skip write: serialized entry "
                    f"({(actual_pt_size + len(meta_bytes)) / (1 << 20):.2f} MiB) exceeds cap",
                    file=sys.stderr,
                    flush=True,
                )
                self.skips += 1
                return False

            # Commit .pt BEFORE .meta.json so a partial crash never exposes a dangling sidecar.
            os.replace(tmp_pt, pt_path)
            tmp_meta.write_bytes(meta_bytes)
            os.replace(tmp_meta, meta_path)
            self._touch_lru(meta_path)
            if self.max_bytes is not None:
                self._evict_to_budget(self.max_bytes, protect_key=key)
            self.writes += 1
            return True
        except OSError as exc:
            for p in (tmp_pt, tmp_meta):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            print(
                f"[fitq eval] ref-cache skip write: unwritable cache dir ({exc})",
                file=sys.stderr,
                flush=True,
            )
            self.skips += 1
            return False


def resolve_ref_cache(
    spec: str | Path | EvalRefCache | None = "auto",
    *,
    max_bytes: int | None = None,
    min_free_bytes: int | None = None,
    quiet: bool = False,
) -> EvalRefCache | None:
    """Resolve ``--ref-cache auto|PATH|off`` into an ``EvalRefCache`` (or ``None`` when disabled)."""
    if isinstance(spec, EvalRefCache):
        return spec
    if spec is None:
        raw = "auto"
    else:
        raw = str(spec).strip()
    if not raw:
        raise EvalError("--ref-cache cannot be empty; pass 'auto', 'off', or a directory path")
    low = raw.lower()
    if low == "off":
        return None

    env_max = _parse_nonneg_gib_env(ENV_REF_CACHE_MAX_GIB) if max_bytes is None else None
    eff_min_free = (
        int(min_free_bytes)
        if min_free_bytes is not None
        else (
            _parse_nonneg_gib_env(ENV_REF_CACHE_MIN_FREE_GIB)
            if os.environ.get(ENV_REF_CACHE_MIN_FREE_GIB, "").strip()
            else int(DEFAULT_REF_CACHE_MIN_FREE_GIB * (1 << 30))
        )
    )
    assert eff_min_free is not None

    if low == "auto":
        env_dir = os.environ.get(ENV_REF_CACHE_DIR, "").strip()
        cache_dir = Path(env_dir).expanduser() if env_dir else (Path.home() / ".cache" / "fitq" / "eval_ref")
        eff_max = (
            max_bytes
            if max_bytes is not None
            else (env_max if env_max is not None else int(DEFAULT_REF_CACHE_MAX_GIB * (1 << 30)))
        )
        return EvalRefCache(
            cache_dir=cache_dir,
            mode="auto",
            max_bytes=eff_max,
            min_free_bytes=eff_min_free,
            quiet=quiet,
        )

    cache_dir = Path(raw).expanduser()
    eff_max = max_bytes if max_bytes is not None else env_max
    return EvalRefCache(
        cache_dir=cache_dir,
        mode="path",
        max_bytes=eff_max,
        min_free_bytes=eff_min_free,
        quiet=quiet,
    )


def prepare_pass_ref_cache(
    states: list[dict[str, Any]],
    *,
    ref_cache_store: EvalRefCache | None,
    orig_dir: Path | None,
    dtype: str,
    dev: torch.device,
    model_settings: str | Path | None = None,
    trust_remote_code: bool = False,
    quiet: bool = False,
) -> None:
    """Populate per-pass ref-cache keys and load any verified cache hits onto ``states``."""
    for ps in states:
        ps["init_eff_bs"] = int(ps["eff_bs"])
        ps["needs_orig"] = True
        ps["cached_ref_act"] = None
        ps["ref_cache_key"] = None
        ps["ref_cache_fp"] = None

    if ref_cache_store is None or orig_dir is None or not states:
        return

    model_fp = fingerprint_model_dir(
        orig_dir,
        model_settings=model_settings,
        trust_remote_code=trust_remote_code,
    )
    dev_tag = device_compute_tag(dev)
    for ps in states:
        scored_n = count_active_scored_tokens(ps["ids"], ps["score_mask"], ps["row_lens"], ps["eff_bs"])
        if scored_n <= 0:
            continue
        key, fp = compute_ref_cache_key(
            model_fp=model_fp,
            dtype=dtype,
            device_tag=dev_tag,
            trust_remote_code=trust_remote_code,
            ids=ps["ids"],
            score_mask=ps["score_mask"],
            row_lens=ps["row_lens"],
            eff_bs=ps["eff_bs"],
            score_tokens_mode=str(ps["text_info"].get("score_tokens_mode", "all")),
            scored_tokens=scored_n,
        )
        ps["ref_cache_key"] = key
        ps["ref_cache_fp"] = fp
        hit = ref_cache_store.load(key, fp, expected_scored_tokens=scored_n)
        if hit is not None:
            ps["cached_ref_act"] = hit
            ps["needs_orig"] = False
            if not quiet:
                p_lbl = ps["spec"].get("pass_name") or "eval"
                print(
                    f"[fitq eval] ref-cache hit ({p_lbl}, {scored_n:,} scored tok, key={key[:12]})",
                    flush=True,
                )


def save_pass_ref_cache(
    ps: dict[str, Any],
    collect_ref_act: list[torch.Tensor] | None,
    *,
    ref_cache_store: EvalRefCache | None,
    quiet: bool = False,
) -> bool:
    """Save collected post-final teacher activations for a cache-miss pass."""
    if ref_cache_store is None or not collect_ref_act:
        return False
    key = ps.get("ref_cache_key")
    fp = ps.get("ref_cache_fp")
    if not key or not isinstance(fp, dict):
        return False
    if int(ps["eff_bs"]) != int(ps.get("init_eff_bs", ps["eff_bs"])):
        return False
    ref_cat = torch.cat(collect_ref_act, dim=0).contiguous()
    if int(ref_cat.shape[0]) != int(fp.get("scored_tokens", -1)):
        return False
    p_name = ps["spec"].get("pass_name")
    saved = ref_cache_store.save(key, fp, ref_cat, pass_name=p_name)
    if saved and not quiet:
        p_lbl = p_name or "eval"
        mb = (int(ref_cat.numel()) * int(ref_cat.element_size())) / (1 << 20)
        print(
            f"[fitq eval] ref-cache saved ({p_lbl}, {int(ref_cat.shape[0]):,} scored tok, {mb:.1f} MiB, key={key[:12]})",
            flush=True,
        )
    return saved

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Shared-accumulator multi-GPU ``H_out`` reducer (``O(1)`` scratch disk in ``N`` GPUs).

Instead of writing ``N`` full-model ``hout_shard_{r}/layer*.pt`` directories before merging,
``N`` GPU workers run their contiguous row slices with an identical chunk count ``K`` and emit
each finished layer's upper-triangle FP32 Gram ``H_{r,c,l}`` into a bounded-depth staging slot
(preferring ``/dev/shm/fitq-hout-reduce-<pid>-<tag>/`` when headroom allows, else ``work/stage/``).
A host CPU reducer sums ``prev_carry + H_0 + H_1 + ... + H_{N-1}`` in strict rank order ``0..N-1``,
commits the single shared carry/output layer atomically (``tmp -> fsync -> os.replace`` + durable
``reduce_state.json``), and immediately unlinks both the superseded carry ``c{c-1}`` and all ``N``
staging files.

Key properties:
  - Peak simultaneous ``.pt`` files across ``out + carry + stage`` is bounded by ``<= L + 1 + 2*N``
    (``O(1)`` in ``N`` GPUs for carries/outputs).
  - Zero GPU-to-GPU P2P transfers (100% CPU-staged).
  - 0-bit deterministic rank-order summation (identical to sequential ``hout.merge()`` for ``K=1``).
  - Full crash-resume safety even if workers, reducer, and ``/dev/shm`` are wiped mid-chunk.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

from fitq.convert.hout_plan import (
    BUILDER,
    VERSION,
    Budget,
    HoutError,
    _atomic_json,
    _load_verified_torch,
    _merged_manifest,
    manifest_signature,
    _sig_diff,
    text_rows,
)
from fitq.convert.runner import available_host_ram_bytes
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.subprocess_orch import (
    atomic_hash_torch_save,
    compute_row_ranges,
    gpu_env,
    spawn_stage,
    terminate_procs,
)
from fitq.convert.sources import ids_sha256, load_valid_mask, pathfree
from fitq.text.kl_mask import load_or_infer_kl_mask as _load_or_infer_kl_mask

REDUCE_STATE_FILE = "reduce_state.json"
ABORT_FILE = "abort.json"
REDUCER_PID_FILE = "reducer.pid"
RANK0_INIT_FILE = "rank_0_init.json"
DEFAULT_MAX_INFLIGHT = 2
VALID_REDUCE_DTYPES = ("fp32", "fp64")
RAW_STAGE_FORMAT = "raw_v1"
_RAW_ALIGN_BYTES = 64

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.uint8: "uint8",
    torch.bool: "bool",
}
_NAME_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}


def _is_json_primitive(val: Any) -> bool:
    if val is None or isinstance(val, (bool, int, float, str)):
        return True
    if isinstance(val, (list, tuple)):
        return all(_is_json_primitive(x) for x in val)
    if isinstance(val, dict):
        return all(isinstance(k, str) and _is_json_primitive(v) for k, v in val.items())
    return False


def _write_raw_stage_payload(payload: dict, dst_path: Path) -> dict | None:
    """Write ``payload`` tensors into one 64B-aligned raw binary file (zero zipfile/pickle overhead).

    Returns the JSON-serializable ``.ready`` manifest dict, or ``None`` if ``payload`` contains
    unsupported non-tensor/non-JSON objects (caller falls back to legacy ``atomic_hash_torch_save``).
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("dense"), dict):
        return None
    tensor_specs: list[tuple[str, str, torch.Tensor]] = []
    meta_extra: dict[str, Any] = {}
    experts_meta: dict[str, Any] = {}

    for k, v in payload.items():
        if k == "dense":
            for dk, dv in sorted(v.items()):
                if not isinstance(dk, str) or not torch.is_tensor(dv) or dv.dtype not in _DTYPE_TO_NAME:
                    return None
                tensor_specs.append(("dense", dk, dv))
        elif k == "experts":
            if not isinstance(v, dict):
                return None
            for ek, ev in sorted(v.items()):
                if not isinstance(ek, str):
                    return None
                if torch.is_tensor(ev):
                    if ev.dtype not in _DTYPE_TO_NAME:
                        return None
                    tensor_specs.append(("experts", ek, ev))
                elif _is_json_primitive(ev):
                    experts_meta[ek] = ev
                else:
                    return None
        elif _is_json_primitive(v):
            meta_extra[k] = v
        else:
            return None

    dst = Path(dst_path)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    entries: list[dict[str, Any]] = []
    off = 0
    zero_pad = b"\x00" * _RAW_ALIGN_BYTES
    try:
        with open(tmp, "wb") as fh:
            for section, name, ten in tensor_specs:
                tc = ten.detach().cpu().contiguous()
                nbytes = int(tc.numel()) * int(tc.element_size())
                pad = (-off) & (_RAW_ALIGN_BYTES - 1)
                if pad:
                    fh.write(zero_pad[:pad])
                    off += pad
                if nbytes > 0:
                    raw_u8 = tc.reshape(-1).view(torch.uint8)
                    fh.write(memoryview(raw_u8.numpy()))
                entries.append({
                    "section": section,
                    "name": name,
                    "dtype": _DTYPE_TO_NAME[tc.dtype],
                    "shape": list(tc.shape),
                    "offset": off,
                    "nbytes": nbytes,
                })
                off += nbytes
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    return {
        "format": RAW_STAGE_FORMAT,
        "total_bytes": off,
        "tensors": entries,
        "meta": meta_extra,
        **({"experts_meta": experts_meta, "has_experts": True} if "experts" in payload else {}),
    }


def _open_raw_stage_mmap(pt_path: Path, doc: dict) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Zero-copy mmap view of a ``raw_v1`` staging file with strict size & bounds verification."""
    if not pt_path.is_file():
        raise HoutError(f"{pt_path}: raw staging file missing")
    want_bytes = doc.get("total_bytes")
    if not isinstance(want_bytes, int) or want_bytes < 0:
        raise HoutError(f"{pt_path}: malformed raw staging total_bytes={want_bytes!r}")
    got_bytes = pt_path.stat().st_size
    if got_bytes != want_bytes:
        raise HoutError(f"{pt_path}: raw staging size mismatch ({got_bytes} != expected {want_bytes})")
    file_u8: torch.Tensor | None = (
        torch.from_file(str(pt_path), shared=False, size=want_bytes, dtype=torch.uint8)
        if want_bytes > 0
        else None
    )
    rec: dict[str, Any] = dict(doc.get("meta") or {})
    rec["dense"] = {}
    if doc.get("has_experts"):
        rec["experts"] = dict(doc.get("experts_meta") or {})
    for ent in doc.get("tensors") or ():
        sec = ent.get("section")
        name = ent.get("name")
        dt = _NAME_TO_DTYPE.get(str(ent.get("dtype")))
        shape = ent.get("shape")
        off = ent.get("offset")
        nb = ent.get("nbytes")
        if (
            sec not in ("dense", "experts")
            or not isinstance(name, str)
            or dt is None
            or not isinstance(shape, list)
            or not isinstance(off, int)
            or not isinstance(nb, int)
            or off < 0
            or nb < 0
            or off + nb > want_bytes
        ):
            raise HoutError(f"{pt_path}: invalid raw staging tensor entry {ent!r}")
        numel = 1
        for dim in shape:
            numel *= int(dim)
        if numel * int(torch.empty((), dtype=dt).element_size()) != nb:
            raise HoutError(f"{pt_path}: raw staging tensor {name!r} byte count mismatch")
        if nb == 0:
            ten = torch.empty(shape, dtype=dt)
        else:
            assert file_u8 is not None
            ten = file_u8[off : off + nb].view(dt).reshape(shape)
        if sec == "dense":
            rec["dense"][name] = ten
        else:
            rec.setdefault("experts", {})[name] = ten
    return rec, file_u8


def _clone_record_from_views(rec: dict, *, reduce_dtype: str = "fp32") -> tuple[dict, set[str]]:
    """Materialize owned accumulator tensors from rank-0 mmap views (promoting to fp64 if requested)."""
    fp64_orig: set[str] = set()
    out: dict[str, Any] = {k: v for k, v in rec.items() if k not in ("dense", "experts")}
    out_dense: dict[str, Any] = {}
    for k, v in sorted(rec["dense"].items()):
        if torch.is_tensor(v):
            if v.dtype == torch.float64:
                fp64_orig.add(k)
            if reduce_dtype == "fp64" and v.is_floating_point():
                out_dense[k] = v.to(dtype=torch.float64, copy=True)
            else:
                out_dense[k] = v.clone()
        else:
            out_dense[k] = v
    out["dense"] = out_dense
    if "experts" in rec:
        out_exp: dict[str, Any] = {}
        for k, v in rec["experts"].items():
            out_exp[k] = v.clone() if torch.is_tensor(v) else v
        out["experts"] = out_exp
    return out, fp64_orig

_ACTIVE_REDUCE_SHM_DIRS: set[Path] = set()


def _cleanup_active_reduce_shm_dirs() -> None:
    for p in list(_ACTIVE_REDUCE_SHM_DIRS):
        shutil.rmtree(p, ignore_errors=True)
        _ACTIVE_REDUCE_SHM_DIRS.discard(p)


atexit.register(_cleanup_active_reduce_shm_dirs)


def _fsync_atomic_json(path: Path, obj: Any) -> None:
    """Atomically write JSON with fsync before ``os.replace`` for durable crash-resume commits."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    raw = (json.dumps(obj, indent=1) + "\n").encode("utf-8")
    try:
        with open(tmp, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def select_shared_reduce_stage_dir(
    work_dir: Path | str,
    per_layer_bytes: int,
    n_ranks: int,
    *,
    shm_root: Path = Path("/dev/shm"),
    free_bytes_fn=None,
    avail_ram_fn=None,
) -> tuple[Path, bool]:
    """Select ``/dev/shm/fitq-hout-reduce-<pid>-<tag>`` when ``>= 3 * N * per_layer_bytes`` is free, else ``work/stage``."""
    fallback = Path(work_dir) / "stage"
    if os.name != "posix":
        return fallback, False
    if os.environ.get("FITQ_HOUT_NO_SHM", "").strip().lower() in ("1", "true", "yes"):
        return fallback, False
    req = max(1, int(per_layer_bytes)) * max(1, int(n_ranks)) * 3
    root = Path(shm_root)
    if not (root.is_dir() and os.access(root, os.W_OK)):
        return fallback, False
    try:
        shm_free = int(shutil.disk_usage(root).free) if free_bytes_fn is None else free_bytes_fn(root)
    except OSError:
        return fallback, False
    if shm_free is None or int(shm_free) < req:
        return fallback, False
    avail_ram = available_host_ram_bytes(fallback=None) if avail_ram_fn is None else avail_ram_fn()
    if avail_ram is not None:
        avail_i = int(avail_ram)
        if avail_i < int(math.ceil(req * 1.5)):
            return fallback, False
        if req >= (256 << 20) and (avail_i - req) < (4 << 30):
            return fallback, False
    from fitq.convert.runtime.ux import make_fitq_shm_dir

    tag = hashlib.sha256(str(Path(work_dir).resolve()).encode("utf-8")).hexdigest()[:12]
    return make_fitq_shm_dir("hout-reduce", tag, shm_root=root), True


def compute_rank_chunk_spans(n_rows: int, n_chunks: int, chunk_rows: int | None = None) -> list[tuple[int, int]]:
    """Return exactly ``n_chunks`` contiguous non-empty ``(r0, r1)`` spans covering ``[0, n_rows)``."""
    n = max(1, int(n_rows))
    k = max(1, min(int(n_chunks), n))
    if chunk_rows is not None and int(chunk_rows) >= 1:
        c = int(chunk_rows)
        if -(-n // c) == k:
            return [(i * c, min(n, (i + 1) * c)) for i in range(k)]
    return compute_row_ranges(n, k)


def compute_shared_chunk_count(
    slice_lens: list[int],
    row_chunk: str | int | None,
    *,
    per_row_bytes: int | None = None,
    mem_divisor: int | None = None,
    avail_ram_fn=None,
    work_dir: Path | str | None = None,
    low_disk: bool = False,
    shm_root: Path = Path("/dev/shm"),
    shm_free_bytes_fn=None,
    disk_free_bytes_fn=None,
) -> tuple[int, int | None]:
    """Compute a single identical chunk count ``K`` (and optional nominal ``chunk_rows``) across all ``N`` ranks."""
    lens = [max(1, int(x)) for x in slice_lens]
    if not lens:
        return 1, None
    min_n, max_n = min(lens), max(lens)
    raw = "off" if row_chunk is None else str(row_chunk).strip().lower()
    if raw == "off":
        return 1, None
    if raw == "auto":
        if per_row_bytes is None or int(per_row_bytes) <= 0:
            return 1, None
        avail = available_host_ram_bytes(fallback=None) if avail_ram_fn is None else avail_ram_fn()
        if avail is None:
            return 1, None
        from fitq.convert.hout_plan import (
            _auto_chunk_budget_bytes,
            auto_disk_chunk_budget_bytes,
            select_shm_hout_chunk_dir,
        )

        div = max(1, int(mem_divisor) if mem_divisor is not None else len(lens))
        budget = _auto_chunk_budget_bytes(
            int(avail), div, None, shm_root=shm_root, shm_free_bytes_fn=shm_free_bytes_fn,
        )
        c_rows = max(1, int(budget) // max(1, int(per_row_bytes)))
        if c_rows < max_n and work_dir is not None:
            k_shm = max(1, min(min_n, -(-max_n // c_rows)))
            shm_dir = select_shm_hout_chunk_dir(
                work_dir,
                int(c_rows) * int(per_row_bytes),
                n_gpus=div,
                shm_root=shm_root,
                free_bytes_fn=shm_free_bytes_fn,
                avail_ram_fn=(lambda: int(avail)),
            )
            disk_budget = auto_disk_chunk_budget_bytes(
                work_dir, div, low_disk=bool(low_disk), disk_free_bytes_fn=disk_free_bytes_fn,
            )
            if (shm_dir is None and disk_budget > budget) or (k_shm >= 8 and disk_budget >= 2 * budget):
                c_rows = max(c_rows, int(disk_budget) // max(1, int(per_row_bytes)))
        if c_rows >= max_n:
            return 1, None
        k = max(1, min(min_n, -(-max_n // c_rows)))
        return k, c_rows
    try:
        c_rows = int(raw)
    except ValueError:
        raise HoutError(f"invalid --row-chunk {row_chunk!r} for shared reduce") from None
    if c_rows < 1:
        raise HoutError(f"--row-chunk must be >= 1, got {c_rows}")
    if c_rows >= max_n:
        return 1, None
    k = max(1, min(min_n, -(-max_n // c_rows)))
    return k, c_rows


def add_shared_reduce_args(parser: argparse.ArgumentParser) -> None:
    """Register internal shared-reduce worker flags on ``hout.py`` / ``hout_run.py`` parsers."""
    parser.add_argument("--shared-reduce-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shared-reduce-stage", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shared-reduce-rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shared-reduce-world", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shared-reduce-chunks", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shared-reduce-max-inflight", type=int, default=DEFAULT_MAX_INFLIGHT, help=argparse.SUPPRESS)


def emitter_from_args(args) -> SharedHoutEmitter | None:
    """Construct a ``SharedHoutEmitter`` from parsed CLI args, or return ``None`` if inactive."""
    sr_dir = getattr(args, "shared_reduce_dir", None)
    if not sr_dir:
        return None
    rank = getattr(args, "shared_reduce_rank", None)
    world = getattr(args, "shared_reduce_world", None)
    chunks = getattr(args, "shared_reduce_chunks", None)
    stage = getattr(args, "shared_reduce_stage", None)
    max_inf = int(getattr(args, "shared_reduce_max_inflight", DEFAULT_MAX_INFLIGHT) or DEFAULT_MAX_INFLIGHT)
    if rank is None or world is None or chunks is None:
        raise HoutError("--shared-reduce-dir requires --shared-reduce-rank, --shared-reduce-world, and --shared-reduce-chunks")
    return SharedHoutEmitter(
        work_dir=Path(sr_dir),
        stage_dir=Path(stage) if stage else (Path(sr_dir) / "stage"),
        rank=int(rank),
        world_size=int(world),
        n_chunks=int(chunks),
        max_inflight=max_inf,
    )


def _stage_pt_name(chunk: int, item: str, rank: int) -> str:
    return f"c{chunk}_{item}_r{rank}.pt"


def _stage_ready_name(chunk: int, item: str, rank: int) -> str:
    return f"c{chunk}_{item}_r{rank}.ready"


def _carry_name(chunk: int, item: str) -> str:
    return f"c{chunk}_{item}.pt"


def _commit_key(chunk: int, item: str) -> str:
    return f"c{chunk}_{item}"


def _read_json_safe(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


class SharedHoutEmitter:
    """Per-rank worker handle emitting layer Grams to bounded staging slots for ``SharedHoutReducer``."""

    def __init__(
        self,
        *,
        work_dir: Path | str,
        stage_dir: Path | str,
        rank: int,
        world_size: int,
        n_chunks: int,
        max_inflight: int = DEFAULT_MAX_INFLIGHT,
        poll_sec: float = 0.02,
        chunk_rows: int | None = None,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise HoutError(f"invalid shared reduce rank {rank} for world_size={world_size}")
        if n_chunks < 1:
            raise HoutError(f"shared reduce n_chunks must be >= 1, got {n_chunks}")
        if max_inflight < 1:
            raise HoutError(f"shared reduce max_inflight must be >= 1, got {max_inflight}")
        self.work_dir = Path(work_dir)
        self.stage_dir = Path(stage_dir)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.n_chunks = int(n_chunks)
        self.max_inflight = int(max_inflight)
        self.poll_sec = max(0.005, float(poll_sec))
        self.chunk_rows = chunk_rows
        self._committed_cache: set[str] = set()

    def chunk_spans(self, n_rows: int) -> list[tuple[int, int]]:
        return compute_rank_chunk_spans(n_rows, self.n_chunks, chunk_rows=self.chunk_rows)

    def read_committed(self) -> set[str]:
        doc = _read_json_safe(self.work_dir / REDUCE_STATE_FILE)
        if doc and isinstance(doc.get("committed"), dict):
            self._committed_cache = set(doc["committed"].keys())
        return set(self._committed_cache)

    def is_committed(self, chunk: int, item: str) -> bool:
        k = _commit_key(chunk, item)
        if k in self._committed_cache:
            return True
        return k in self.read_committed()

    def resume_floor(self, n_layers: int, has_mtp: bool) -> tuple[int, int | None, bool]:
        """Return ``(start_chunk, highest_uncommitted_layer, mtp_committed)`` from durable ``reduce_state.json``."""
        comm = self.read_committed()
        for c in range(self.n_chunks):
            mtp_ok = (not has_mtp) or (_commit_key(c, "mtp") in comm)
            uncomm_layers = [l for l in range(n_layers - 1, -1, -1) if _commit_key(c, f"L{l:03d}") not in comm]
            if (not mtp_ok) or uncomm_layers:
                return c, (uncomm_layers[0] if uncomm_layers else None), mtp_ok
        return self.n_chunks, None, True

    def write_rank_init(self, info: dict) -> None:
        if self.rank != 0:
            return
        self.work_dir.mkdir(parents=True, exist_ok=True)
        _fsync_atomic_json(self.work_dir / RANK0_INIT_FILE, info)

    def write_rank_meta(self, meta: dict) -> Path:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        p = self.work_dir / f"rank_{self.rank}_meta.json"
        _fsync_atomic_json(p, meta)
        return p

    def count_inflight(self) -> int:
        if not self.stage_dir.is_dir():
            return 0
        suffix = f"_r{self.rank}.pt"
        n = 0
        try:
            with os.scandir(self.stage_dir) as it:
                for entry in it:
                    if entry.name.endswith(suffix):
                        n += 1
        except OSError:
            return 0
        return n

    def check_abort(self) -> None:
        ab = _read_json_safe(self.work_dir / ABORT_FILE)
        if ab is not None:
            raise HoutError(f"shared hout reduce aborted: {ab.get('reason', 'peer failure')}")
        pid_doc = _read_json_safe(self.work_dir / REDUCER_PID_FILE)
        if pid_doc is not None:
            rpid = int(pid_doc.get("pid", 0) or 0)
            if rpid > 0 and not _pid_alive(rpid):
                st = _read_json_safe(self.work_dir / REDUCE_STATE_FILE)
                if not (st and st.get("complete")):
                    raise HoutError(f"shared hout reducer (pid {rpid}) exited unexpectedly")

    def wait_for_slot(self, *, deadline: float | None = None) -> None:
        while self.count_inflight() >= self.max_inflight:
            self.check_abort()
            if deadline is not None and time.time() > deadline:
                raise Budget("budget reached while waiting for shared hout reducer backpressure slot")
            time.sleep(self.poll_sec)

    def emit(self, chunk: int, item: str, payload: dict, *, deadline: float | None = None) -> Path:
        """Emit chunk-local layer Gram to bounded staging slot and publish atomic ``.ready`` marker."""
        if self.is_committed(chunk, item):
            return self.stage_dir / _stage_pt_name(chunk, item, self.rank)
        self.wait_for_slot(deadline=deadline)
        self.check_abort()
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        pt_path = self.stage_dir / _stage_pt_name(chunk, item, self.rank)
        ready_path = self.stage_dir / _stage_ready_name(chunk, item, self.rank)
        raw_doc = _write_raw_stage_payload(payload, pt_path)
        if raw_doc is not None:
            raw_doc["chunk"] = int(chunk)
            raw_doc["item"] = str(item)
            raw_doc["rank"] = int(self.rank)
            atomic_write_json(ready_path, raw_doc)
        else:
            sha = atomic_hash_torch_save(payload, pt_path, fsync=False)
            atomic_write_json(
                ready_path,
                {"sha256": sha, "chunk": int(chunk), "item": str(item), "rank": int(self.rank)},
            )
        return pt_path


def _sum_dense_inplace(
    acc: dict,
    rec: dict,
    *,
    reduce_dtype: str = "fp32",
    fp64_orig_keys: set[str] | None = None,
) -> None:
    """Accumulate ``rec`` into ``acc`` in-place (strict rank order; exact FP32 or FP64 mode)."""
    acc_dense, rec_dense = acc["dense"], rec["dense"]
    if set(acc_dense.keys()) != set(rec_dense.keys()):
        raise HoutError(
            f"shared reduce dense key mismatch: {sorted(acc_dense.keys())[:4]} vs {sorted(rec_dense.keys())[:4]}"
        )
    acc_triu = acc.get("dense_triu") or {}
    rec_triu = rec.get("dense_triu") or {}
    if acc_triu != rec_triu:
        raise HoutError(f"shared reduce dense_triu mismatch: {acc_triu!r} vs {rec_triu!r}")
    for k in sorted(acc_dense.keys()):
        v = rec_dense[k]
        a = acc_dense[k]
        if fp64_orig_keys is not None and torch.is_tensor(v) and v.dtype == torch.float64:
            fp64_orig_keys.add(k)
        if reduce_dtype == "fp64" and torch.is_tensor(v) and v.is_floating_point():
            if a.dtype != torch.float64:
                a = a.to(torch.float64)
                acc_dense[k] = a
            a.add_(v.to(torch.float64) if v.dtype != torch.float64 else v)
        elif torch.is_tensor(a) and torch.is_tensor(v) and a.dtype == v.dtype:
            a.add_(v)
        else:
            acc_dense[k] = a + v
    if "experts" in rec:
        if "experts" not in acc:
            raise HoutError("shared reduce: rank has 'experts' stats but accumulator does not")
        from fitq.convert.hout_plan import matching_experts
        ea, eb = matching_experts(acc, rec)
        for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
            if torch.is_tensor(ea[k]) and torch.is_tensor(eb[k]) and ea[k].dtype == eb[k].dtype:
                ea[k].add_(eb[k])
            else:
                ea[k] = ea[k] + eb[k]
        ea["ntok"] += eb["ntok"]


def _promote_record_fp64(rec: dict) -> tuple[dict, set[str]]:
    fp64_orig: set[str] = set()
    dense = rec["dense"]
    for k in sorted(dense.keys()):
        v = dense[k]
        if torch.is_tensor(v) and v.is_floating_point():
            if v.dtype == torch.float64:
                fp64_orig.add(k)
            else:
                dense[k] = v.to(torch.float64)
    return rec, fp64_orig


class SharedHoutReducer:
    """Host CPU reducer combining ``N`` rank-staged layer Grams into one shared carry/output directory."""

    def __init__(
        self,
        *,
        out_dir: Path | str,
        work_dir: Path | str,
        stage_dir: Path | str,
        n_ranks: int,
        n_chunks: int,
        ids: torch.Tensor,
        text: dict,
        seed: int = 0,
        n_layers: int | None = None,
        has_mtp: bool | None = None,
        reduce_dtype: str = "fp32",
        keep_work: bool = False,
        kl_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        domain_scales: torch.Tensor | None = None,
        poll_sec: float = 0.02,
        log=print,
        is_shm_stage: bool = False,
        record_pid: bool = True,
        on_commit=None,
    ) -> None:
        if reduce_dtype not in VALID_REDUCE_DTYPES:
            raise HoutError(f"reduce_dtype must be one of {VALID_REDUCE_DTYPES}, got {reduce_dtype!r}")
        if n_ranks < 1 or n_chunks < 1:
            raise HoutError(f"n_ranks ({n_ranks}) and n_chunks ({n_chunks}) must be >= 1")
        self.out_dir = Path(out_dir)
        self.work_dir = Path(work_dir)
        self.carry_dir = self.work_dir / "carry"
        self.stage_dir = Path(stage_dir)
        self.state_path = self.work_dir / REDUCE_STATE_FILE
        self.n_ranks = int(n_ranks)
        self.n_chunks = int(n_chunks)
        self.ids = ids.cpu().contiguous()
        self.text = dict(text)
        self.seed = int(seed)
        self.n_layers = n_layers
        self.has_mtp = has_mtp
        self.reduce_dtype = str(reduce_dtype)
        self.keep_work = bool(keep_work)
        self.kl_mask = kl_mask
        self.valid_mask = valid_mask
        self.domain_scales = domain_scales
        self.poll_sec = max(0.005, float(poll_sec))
        self.log = log
        self.is_shm_stage = bool(is_shm_stage)
        self.record_pid = bool(record_pid)
        self.on_commit = on_commit
        self._stop_ev = threading.Event()
        self._state_lock = threading.Lock()
        self.state: dict[str, Any] = {}
        self._write_pool: ThreadPoolExecutor | None = None
        self._pending_writes: list[Future[str]] = []
        self._max_pending_writes: int = 1
        self._write_workers: int | None = None
        self._async_writes: bool = False

    def stop(self) -> None:
        self._stop_ev.set()

    def _base_sig(self) -> dict[str, Any]:
        from fitq.convert.sources import _mask_sha256
        from fitq.text.kl_mask import (
            hout_domain_scales_sha256 as _hout_domain_scales_sha256,
            kl_mask_sha256 as _kl_mask_sha256,
        )

        return {
            "builder": BUILDER,
            "version": VERSION,
            "rows": int(self.ids.shape[0]),
            "seq_len": int(self.ids.shape[1]),
            "rows_sha256": ids_sha256(self.ids),
            "seed": self.seed,
            "n_ranks": self.n_ranks,
            "n_chunks": self.n_chunks,
            "reduce_dtype": self.reduce_dtype,
            "kl_mask_sha256": (_kl_mask_sha256(self.kl_mask) if self.kl_mask is not None else None),
            "valid_mask_sha256": (
                _mask_sha256(self.valid_mask)
                if (self.valid_mask is not None and not bool(self.valid_mask.all().item()))
                else None
            ),
            "domain_weight_sha256": (
                _hout_domain_scales_sha256(self.domain_scales) if self.domain_scales is not None else None
            ),
        }

    def _check_abort_or_stop(self) -> None:
        if self._stop_ev.is_set():
            raise HoutError("shared hout reducer stopped")
        ab = _read_json_safe(self.work_dir / ABORT_FILE)
        if ab is not None:
            raise HoutError(f"shared hout reduce aborted: {ab.get('reason', 'worker failure')}")

    def _wait_for_layer_spec(self, timeout_s: float = 3600.0) -> tuple[int, bool]:
        if self.n_layers is not None and self.has_mtp is not None:
            return int(self.n_layers), bool(self.has_mtp)
        if self.state.get("n_layers") is not None and self.state.get("has_mtp") is not None:
            self.n_layers = int(self.state["n_layers"])
            self.has_mtp = bool(self.state["has_mtp"])
            return self.n_layers, self.has_mtp
        t0 = time.monotonic()
        init_p = self.work_dir / RANK0_INIT_FILE
        while True:
            self._check_abort_or_stop()
            doc = _read_json_safe(init_p)
            if doc is not None and "n_layers" in doc:
                self.n_layers = int(doc["n_layers"])
                self.has_mtp = bool(doc.get("has_mtp", False))
                return self.n_layers, self.has_mtp
            if time.monotonic() - t0 > timeout_s:
                raise HoutError(f"timed out waiting for rank 0 initialization ({init_p})")
            time.sleep(self.poll_sec)

    def _item_schedule(self, n_layers: int, has_mtp: bool) -> list[tuple[int, str, str]]:
        sched: list[tuple[int, str, str]] = []
        for c in range(self.n_chunks):
            if has_mtp:
                sched.append((c, "mtp", "mtp.pt"))
            for l in range(n_layers - 1, -1, -1):
                sched.append((c, f"L{l:03d}", f"layer{l:03d}.pt"))
        return sched

    def reconcile_on_startup(self) -> dict[str, Any]:
        """Load/validate ``reduce_state.json``, clean stale staging/tmp/superseded carries, verify intact carries."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.carry_dir.mkdir(parents=True, exist_ok=True)
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / ABORT_FILE).unlink(missing_ok=True)
        if self.record_pid:
            (self.work_dir / REDUCER_PID_FILE).unlink(missing_ok=True)

        want_sig = self._base_sig()
        if self.state_path.is_file():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(st, dict) or not isinstance(st.get("sig"), dict):
                raise HoutError(f"{self.state_path}: malformed reduce_state.json")
            if pathfree(st["sig"]) != pathfree(want_sig):
                raise HoutError(
                    f"{self.work_dir}: reduce_state.json belongs to another run ({_sig_diff(st['sig'], want_sig)})"
                )
            st.setdefault("committed", {})
            st.setdefault("carry_files", {})
            st.setdefault("final_files", {})
            st.setdefault("fp64_orig", {})
        else:
            st = {
                "sig": want_sig,
                "n_ranks": self.n_ranks,
                "n_chunks": self.n_chunks,
                "n_layers": self.n_layers,
                "has_mtp": self.has_mtp,
                "reduce_dtype": self.reduce_dtype,
                "committed": {},
                "carry_files": {},
                "final_files": {},
                "fp64_orig": {},
                "complete": False,
            }

        # Clean up all stale staging files and stray .tmp files (workers will re-emit uncommitted layers)
        for d in (self.stage_dir, self.work_dir / "stage"):
            if d.is_dir():
                for fp in d.iterdir():
                    if fp.is_file():
                        fp.unlink(missing_ok=True)
        for d in (self.carry_dir, self.out_dir):
            if d.is_dir():
                for fp in d.glob("*.tmp"):
                    fp.unlink(missing_ok=True)

        committed: dict[str, str] = st["committed"]
        # Determine the highest committed chunk for each item
        latest_by_item: dict[str, int] = {}
        for ck in committed:
            if not ck.startswith("c") or "_" not in ck:
                continue
            c_str, item = ck[1:].split("_", 1)
            try:
                c_idx = int(c_str)
            except ValueError:
                continue
            if item not in latest_by_item or c_idx > latest_by_item[item]:
                latest_by_item[item] = c_idx

        # Verify latest committed file exists for every item & remove any superseded or uncommitted carry files
        live_carry_names: set[str] = set()
        for item, c_max in latest_by_item.items():
            if c_max == self.n_chunks - 1:
                out_fn = "mtp.pt" if item == "mtp" else f"layer{int(item[1:]):03d}.pt"
                if not (self.out_dir / out_fn).is_file():
                    raise HoutError(f"{self.out_dir / out_fn}: committed final layer missing on resume")
            else:
                cn = _carry_name(c_max, item)
                if not (self.carry_dir / cn).is_file():
                    raise HoutError(f"{self.carry_dir / cn}: committed carry file missing on resume")
                live_carry_names.add(cn)
                st["carry_files"][cn] = committed[_commit_key(c_max, item)]

        # Remove superseded carries (c < c_max) and any uncommitted carry files left by a crash before state commit
        for fp in list(self.carry_dir.glob("*.pt")):
            if fp.name not in live_carry_names:
                fp.unlink(missing_ok=True)
                st["carry_files"].pop(fp.name, None)
        for cn in list(st["carry_files"].keys()):
            if cn not in live_carry_names:
                st["carry_files"].pop(cn, None)

        self.state = st
        _fsync_atomic_json(self.state_path, self.state)
        return self.state

    def _wait_ready_markers(self, chunk: int, item: str) -> list[tuple[Path, Path, dict]]:
        markers: list[tuple[Path, Path, dict]] = []
        ready_paths = [self.stage_dir / _stage_ready_name(chunk, item, r) for r in range(self.n_ranks)]
        pt_paths = [self.stage_dir / _stage_pt_name(chunk, item, r) for r in range(self.n_ranks)]
        while True:
            self._check_abort_or_stop()
            if all(rp.is_file() for rp in ready_paths):
                markers.clear()
                all_ok = True
                for r in range(self.n_ranks):
                    doc = _read_json_safe(ready_paths[r])
                    if doc is None or (
                        doc.get("format") != RAW_STAGE_FORMAT and not isinstance(doc.get("sha256"), str)
                    ):
                        all_ok = False
                        break
                    markers.append((pt_paths[r], ready_paths[r], doc))
                if all_ok:
                    return markers
            time.sleep(self.poll_sec)

    @staticmethod
    def _resolve_write_workers(sample_layer_bytes: int) -> int:
        """Choose RAM- and CPU-safe parallel writer thread count (1..4) for ``_commit_reduced_item``."""
        try:
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        except OSError:
            n_cpu = os.cpu_count() or 1
        cap = min(4, max(1, int(n_cpu) // 2))
        if sample_layer_bytes > 0:
            from fitq.convert.runner import available_host_ram_bytes

            avail = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
            if avail is not None and int(avail) > 0:
                # Each queued writer holds ~2x layer bytes transiently until atomic_hash_torch_save frees acc.
                per_w = max(1, int(sample_layer_bytes) * 2)
                cap = min(cap, max(1, int((int(avail) * 0.15) // per_w)))
        return max(1, cap)

    def _ensure_write_pool(self, sample_layer_bytes: int) -> None:
        if self._write_pool is not None:
            return
        nw = self._resolve_write_workers(sample_layer_bytes) if self._write_workers is None else max(1, int(self._write_workers))
        self._max_pending_writes = nw
        self._write_pool = ThreadPoolExecutor(max_workers=nw, thread_name_prefix="hout-save")

    def _reap_done_writes(self) -> None:
        still: list[Future[str]] = []
        for fut in self._pending_writes:
            if fut.done():
                fut.result()
            else:
                still.append(fut)
        self._pending_writes = still

    def _flush_pending_write(self) -> None:
        futs = self._pending_writes
        self._pending_writes = []
        for fut in futs:
            fut.result()

    def _commit_reduced_item(
        self,
        *,
        acc: dict,
        chunk: int,
        item: str,
        out_name: str,
        is_last: bool,
        fp64_orig: set[str],
        prev_carry_path: Path | None,
        markers: list[tuple[Path, Path, dict]],
    ) -> str:
        ck = _commit_key(chunk, item)
        dst = (self.out_dir / out_name) if is_last else (self.carry_dir / _carry_name(chunk, item))
        sha = atomic_hash_torch_save(acc, dst, fsync=True)
        del acc

        # Single atomic commit point: persist reduce_state.json BEFORE unlinking prior carry & staging files!
        import copy

        with self._state_lock:
            self.state["committed"][ck] = sha
            if fp64_orig:
                self.state.setdefault("fp64_orig", {})[item] = sorted(fp64_orig)
            if is_last:
                self.state["final_files"][out_name] = sha
            else:
                self.state["carry_files"][dst.name] = sha
            if prev_carry_path is not None:
                self.state["carry_files"].pop(prev_carry_path.name, None)
            state_snap = copy.deepcopy(self.state)
            _fsync_atomic_json(self.state_path, state_snap)

        # Immediately unlink superseded carry c{c-1} AND all N staging files + ready markers
        if prev_carry_path is not None:
            prev_carry_path.unlink(missing_ok=True)
        for pt_p, rp, _ in markers:
            pt_p.unlink(missing_ok=True)
            rp.unlink(missing_ok=True)

        if self.on_commit is not None:
            self.on_commit(chunk, item, dst, sha)
        return sha

    def reduce_item(self, chunk: int, item: str, out_name: str) -> str:
        """Reduce all ``N`` rank staging files for ``(chunk, item)`` in strict rank order ``0..N-1``."""
        ck = _commit_key(chunk, item)
        with self._state_lock:
            existing_sha = self.state["committed"].get(ck)
        if existing_sha is not None:
            return existing_sha

        markers = self._wait_ready_markers(chunk, item)
        prev_carry_path = (self.carry_dir / _carry_name(chunk - 1, item)) if chunk > 0 else None
        prev_ck = _commit_key(chunk - 1, item) if chunk > 0 else None

        if prev_carry_path is not None:
            # Ensure any in-flight write from prior chunk is committed before reading its carry
            self._flush_pending_write()

        acc: dict | None = None
        with self._state_lock:
            fp64_orig: set[str] = set(self.state.get("fp64_orig", {}).get(item) or ())
            prev_sha = self.state["committed"].get(prev_ck) if prev_ck is not None else None
        if prev_carry_path is not None:
            if not prev_sha:
                raise HoutError(f"missing committed SHA-256 for prior carry {prev_ck}")
            acc = _load_verified_torch(prev_carry_path, prev_sha)

        # Strict rank order 0 -> N-1 (O(1) host RAM: zero-copy mmap for raw_v1, verified torch for legacy)
        for pt_p, _rp, doc_r in markers:
            if doc_r.get("format") == RAW_STAGE_FORMAT:
                rec, mmap_buf = _open_raw_stage_mmap(pt_p, doc_r)
                try:
                    if acc is None:
                        acc, orig_k = _clone_record_from_views(rec, reduce_dtype=self.reduce_dtype)
                        fp64_orig.update(orig_k)
                    else:
                        _sum_dense_inplace(acc, rec, reduce_dtype=self.reduce_dtype, fp64_orig_keys=fp64_orig)
                finally:
                    del rec
                    del mmap_buf
            else:
                rec = _load_verified_torch(pt_p, str(doc_r["sha256"]))
                if acc is None:
                    if self.reduce_dtype == "fp64":
                        acc, orig_k = _promote_record_fp64(rec)
                        fp64_orig.update(orig_k)
                    else:
                        acc = rec
                else:
                    _sum_dense_inplace(acc, rec, reduce_dtype=self.reduce_dtype, fp64_orig_keys=fp64_orig)
                del rec

        assert acc is not None
        is_last = (chunk == self.n_chunks - 1)
        if is_last and self.reduce_dtype == "fp64":
            for k, v in list(acc["dense"].items()):
                if torch.is_tensor(v) and v.dtype == torch.float64 and k not in fp64_orig:
                    acc["dense"][k] = v.to(torch.float32)

        # Overlap final save + SHA-256 + fsync across a RAM-bounded parallel writer pool when running async
        if self._async_writes and self.on_commit is None:
            sample_b = 0
            if markers:
                try:
                    sample_b = int(markers[0][0].stat().st_size)
                except OSError:
                    sample_b = 0
            self._ensure_write_pool(sample_b)
            assert self._write_pool is not None
            self._reap_done_writes()
            while len(self._pending_writes) >= self._max_pending_writes:
                self._pending_writes.pop(0).result()
            self._pending_writes.append(
                self._write_pool.submit(
                    self._commit_reduced_item,
                    acc=acc,
                    chunk=chunk,
                    item=item,
                    out_name=out_name,
                    is_last=is_last,
                    fp64_orig=set(fp64_orig),
                    prev_carry_path=prev_carry_path,
                    markers=markers,
                )
            )
            return ""
        return self._commit_reduced_item(
            acc=acc,
            chunk=chunk,
            item=item,
            out_name=out_name,
            is_last=is_last,
            fp64_orig=fp64_orig,
            prev_carry_path=prev_carry_path,
            markers=markers,
        )

    def _wait_rank_metas(self, timeout_s: float = 3600.0) -> list[dict]:
        paths = [self.work_dir / f"rank_{r}_meta.json" for r in range(self.n_ranks)]
        t0 = time.monotonic()
        while True:
            self._check_abort_or_stop()
            if all(p.is_file() for p in paths):
                docs = [_read_json_safe(p) for p in paths]
                if all(d is not None for d in docs):
                    return docs  # type: ignore[return-value]
            if time.monotonic() - t0 > timeout_s:
                missing = [p.name for p in paths if not p.is_file()]
                raise HoutError(f"timed out waiting for rank metadata files: {missing}")
            time.sleep(self.poll_sec)

    def _validate_rank_metas(self, metas: list[dict]) -> None:
        N, S = int(self.ids.shape[0]), int(self.ids.shape[1])
        r0 = 0
        ref = metas[0]
        for r, m in enumerate(metas):
            if (
                int(m.get("row0", 0)) != r0
                or int(m["seq_len"]) != S
                or int(m["seed"]) != self.seed
                or m.get("builder") != BUILDER
                or int(m.get("version", -1)) != VERSION
                or pathfree(m.get("model")) != pathfree(ref.get("model"))
            ):
                raise HoutError(f"rank {r}: metadata mismatch (row0={m.get('row0')}, expected {r0})")
            rows_r = int(m["rows"])
            if m["rows_sha256"] != ids_sha256(self.ids[r0 : r0 + rows_r]):
                raise HoutError(f"rank {r}: rows_sha256 does not match rows {r0}..{r0 + rows_r - 1}")
            for opt in ("arith", "position_weights", "width_map_sha256"):
                if m.get(opt) != ref.get(opt):
                    raise HoutError(f"rank {r}: {opt} differs from rank 0")
            if manifest_signature(m)["dtype"] != manifest_signature(ref)["dtype"]:
                raise HoutError(f"rank {r}: dtype differs from rank 0")
            from fitq.convert.sources import _mask_sha256
            from fitq.text.kl_mask import (
                hout_domain_scales_sha256 as _hout_domain_scales_sha256,
                kl_mask_sha256 as _kl_mask_sha256,
            )

            want_km = _kl_mask_sha256(self.kl_mask[r0 : r0 + rows_r]) if self.kl_mask is not None else None
            if m.get("kl_mask_sha256") != want_km:
                raise HoutError(f"rank {r}: kl_mask_sha256 {m.get('kl_mask_sha256')!r} != expected {want_km!r}")
            if self.valid_mask is not None:
                sub_vm = self.valid_mask[r0 : r0 + rows_r]
                want_vm = None if bool(sub_vm.all().item()) else _mask_sha256(sub_vm)
            else:
                want_vm = None
            if m.get("valid_mask_sha256") != want_vm:
                raise HoutError(f"rank {r}: valid_mask_sha256 {m.get('valid_mask_sha256')!r} != expected {want_vm!r}")
            want_dw = (
                _hout_domain_scales_sha256(self.domain_scales[r0 : r0 + rows_r])
                if self.domain_scales is not None
                else None
            )
            if m.get("domain_weight_sha256") != want_dw:
                raise HoutError(f"rank {r}: domain_weight_sha256 {m.get('domain_weight_sha256')!r} != expected {want_dw!r}")
            r0 += rows_r
        if r0 != N:
            raise HoutError(f"shared reduce ranks cover rows 0..{r0 - 1}, expected {N}")

    def finalize_manifest(self, all_files: list[str]) -> Path:
        """Verify all final layer files, validate rank metadata, write ``out/manifest.json``, and clean up."""
        metas = self._wait_rank_metas()
        self._validate_rank_metas(metas)
        files: dict[str, str] = {}
        for fn in sorted(all_files):
            fp = self.out_dir / fn
            sha = self.state["final_files"].get(fn)
            if not fp.is_file() or not sha:
                raise HoutError(f"{fp}: final reduced statistics file missing")
            files[fn] = sha

        # Build compatible per-rank pseudo-manifests so _merged_manifest emits the final manifest in ONE atomic write
        for m in metas:
            m.setdefault("files", files)
        _merged_manifest(
            self.out_dir,
            metas,
            files,
            self.ids,
            self.text,
            self.seed,
            kl_mask=self.kl_mask,
            valid_mask=self.valid_mask,
            domain_scales=self.domain_scales,
            extra_fields={
                "arithmetic": (
                    metas[0]["arithmetic"]
                    + f"; shared-accumulator multi-GPU reduce (ranks={self.n_ranks}, chunks={self.n_chunks}, dtype={self.reduce_dtype})"
                ),
                "shared_reduce": {
                    "n_ranks": self.n_ranks,
                    "n_chunks": self.n_chunks,
                    "reduce_dtype": self.reduce_dtype,
                },
            },
        )
        man_p = self.out_dir / "manifest.json"
        with self._state_lock:
            self.state["complete"] = True
            st_snap = dict(self.state)
        _fsync_atomic_json(self.state_path, st_snap)
        self.log(
            f"hout: shared-reduce complete ({self.n_ranks} ranks x {self.n_chunks} chunk(s), "
            f"{self.ids.shape[0]} rows, {len(files)} layers) -> {self.out_dir}"
        )
        return man_p

    def run(self) -> Path:
        """Run the full shared-accumulator reduction lifecycle until ``out/manifest.json`` is written."""
        pid_path = self.work_dir / REDUCER_PID_FILE
        try:
            self.reconcile_on_startup()
            if self.record_pid:
                _fsync_atomic_json(pid_path, {"pid": os.getpid()})
            n_layers, has_mtp = self._wait_for_layer_spec()
            if self.state.get("n_layers") is None:
                self.state["n_layers"] = n_layers
                self.state["has_mtp"] = has_mtp
                _fsync_atomic_json(self.state_path, self.state)

            sched = self._item_schedule(n_layers, has_mtp)
            all_files = [f"layer{l:03d}.pt" for l in range(n_layers)] + (["mtp.pt"] if has_mtp else [])
            self._async_writes = self.on_commit is None
            try:
                for chunk, item, out_name in sched:
                    self.reduce_item(chunk, item, out_name)
                self._flush_pending_write()
            finally:
                self._async_writes = False
                if self._write_pool is not None:
                    self._write_pool.shutdown(wait=True)
                    self._write_pool = None

            man_p = self.finalize_manifest(all_files)
            if not self.keep_work:
                shutil.rmtree(self.carry_dir, ignore_errors=True)
                shutil.rmtree(self.work_dir / "stage", ignore_errors=True)
                for r in range(self.n_ranks):
                    (self.work_dir / f"rank_{r}_meta.json").unlink(missing_ok=True)
                    shutil.rmtree(self.work_dir / f"rank_{r}", ignore_errors=True)
                for fn in (REDUCE_STATE_FILE, RANK0_INIT_FILE, REDUCER_PID_FILE, ABORT_FILE):
                    (self.work_dir / fn).unlink(missing_ok=True)
                if self.work_dir.is_dir() and not any(self.work_dir.iterdir()):
                    self.work_dir.rmdir()
            return man_p
        finally:
            if self.record_pid:
                pid_path.unlink(missing_ok=True)
            if self.is_shm_stage:
                shutil.rmtree(self.stage_dir, ignore_errors=True)
                _ACTIVE_REDUCE_SHM_DIRS.discard(self.stage_dir)


def build_shared_reduce_spec(
    *,
    work_dir: Path,
    hout_dir: Path,
    model_dir: Path,
    effective_text_dir: Path,
    threads: int,
    hout_rows: int | None,
    model_settings: str | None,
    n_ranks: int,
    per_layer_bytes: int | None = None,
    keep_work: bool = False,
) -> dict[str, Any]:
    """Build shared-reduce orchestration metadata attached to multi-GPU non-looped ``hout`` plans."""
    sr_work = work_dir / "hout_reduce"
    reduce_argv = [
        "--model", str(model_dir),
        "--text", str(effective_text_dir),
        "--out", str(hout_dir),
        "--work", str(sr_work),
        "--ranks", str(int(n_ranks)),
        "--threads", str(int(threads)),
    ]
    if hout_rows is not None:
        reduce_argv += ["--rows", str(int(hout_rows))]
    if model_settings:
        reduce_argv += ["--model-settings", str(model_settings)]
    if keep_work:
        reduce_argv.append("--keep-work")
    return {
        "enabled": True,
        "work_dir": str(sr_work),
        "out_dir": str(hout_dir),
        "n_ranks": int(n_ranks),
        "per_layer_bytes": int(per_layer_bytes) if per_layer_bytes else None,
        "max_inflight": DEFAULT_MAX_INFLIGHT,
        "reduce_argv": reduce_argv,
    }


def _rewrite_flag(argv: list[str], flag: str, val: str) -> list[str]:
    out = list(argv)
    for i, tok in enumerate(out):
        if tok == flag and i + 1 < len(out):
            out[i + 1] = str(val)
            return out
        if tok.startswith(flag + "="):
            out[i] = f"{flag}={val}"
            return out
    out.extend([flag, str(val)])
    return out


def _extract_flag(argv: list[str], flag: str, default: str | None = None) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return str(argv[i + 1])
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return default


def run_shared_reduce_orchestrator(
    stage: dict[str, Any],
    *,
    extra_env: dict[str, str] | None = None,
    keep_work: bool = False,
    deadline: float | None = None,
    shm_root: Path = Path("/dev/shm"),
    spawn_stage_fn=None,
    terminate_procs_fn=None,
) -> int:
    """Orchestrate ``N`` GPU ``hout`` workers + 1 CPU-only ``fitq.convert.hout_reduce`` subprocess."""
    _spawn = spawn_stage if spawn_stage_fn is None else spawn_stage_fn
    _term = terminate_procs if terminate_procs_fn is None else terminate_procs_fn

    mg = stage["multi_gpu"]
    mod = stage["module"]
    sr = mg["shared_reduce"]
    shards: list[dict] = list((mg.get("waves") or [mg.get("shards") or []])[0])
    n_ranks = len(shards)
    sr_work = Path(sr["work_dir"])
    out_dir = Path(sr["out_dir"])
    max_inflight = int(sr.get("max_inflight", DEFAULT_MAX_INFLIGHT))

    from fitq.convert.runtime.subprocess_orch import has_valid_hout_manifest

    if has_valid_hout_manifest(out_dir):
        return 0

    left_min = None if deadline is None else (deadline - time.time()) / 60.0
    if left_min is not None and left_min < 1.0:
        print("[fitq quantize] stage=hout time budget used up before shared-reduce launch: paused (exit 3)", file=sys.stderr)
        return 3

    # Determine identical chunk count K across all ranks (reusing saved n_chunks on resume)
    existing_state = _read_json_safe(sr_work / REDUCE_STATE_FILE)
    slice_lens: list[int] = []
    for sh in shards:
        rr = str(sh.get("row_range") or "")
        if ":" in rr:
            r0_s, r1_s = rr.split(":", 1)
            slice_lens.append(max(1, int(r1_s) - int(r0_s)))
        else:
            slice_lens.append(1)

    if existing_state and existing_state.get("n_chunks"):
        n_chunks = int(existing_state["n_chunks"])
        chunk_rows = None
    else:
        wpp = mg.get("wave_plan_params") or {}
        rc_arg = _extract_flag(shards[0]["argv"], "--row-chunk", "auto")
        per_row_b: int | None = None
        if wpp and str(rc_arg).lower() == "auto":
            from fitq.budget.memory import hout_scratch_per_row_bytes

            per_row_b = hout_scratch_per_row_bytes(
                n_apps=int(wpp.get("n_apps") or 1),
                seq_len=int(wpp.get("seq_len") or 2048),
                hidden_size=int(wpp.get("hidden_size") or 4096),
                hc_mult=int(wpp.get("hc_mult") or 1),
                is_looped=False,
                has_history=bool(wpp.get("has_history", False)),
                carry_mult=wpp.get("carry_mult"),
                segment=int(wpp.get("segment") or 1),
                safety_margin=1.0,
            )
        explicit_chunk_cap = (
            _extract_flag(shards[0]["argv"], "--chunk-mem-gib") is not None
            or _extract_flag(shards[0]["argv"], "--chunk-dir") is not None
        )
        low_disk_flag = (
            str((extra_env or {}).get("FITQ_LOW_DISK", os.environ.get("FITQ_LOW_DISK", ""))).strip().lower()
            in ("1", "true", "yes")
        )
        n_chunks, chunk_rows = compute_shared_chunk_count(
            slice_lens, rc_arg, per_row_bytes=per_row_b, mem_divisor=n_ranks,
            work_dir=(None if explicit_chunk_cap else sr_work),
            low_disk=low_disk_flag,
            shm_root=shm_root,
        )

    per_layer_b = int(sr.get("per_layer_bytes") or (64 << 20))
    stage_dir, is_shm_stage = select_shared_reduce_stage_dir(
        sr_work, per_layer_b, n_ranks, shm_root=shm_root,
    )
    from fitq.convert.runtime.ux import (
        register_shm_cleanup_path,
        shm_signal_guard,
        unregister_shm_cleanup_path,
        write_shm_owner_meta,
    )

    if is_shm_stage:
        stage_dir.mkdir(parents=True, exist_ok=True)
        write_shm_owner_meta(stage_dir, kind="hout-reduce")
        register_shm_cleanup_path(stage_dir)
        _ACTIVE_REDUCE_SHM_DIRS.add(stage_dir)
        if max_inflight == DEFAULT_MAX_INFLIGHT:
            try:
                stv = os.statvfs(stage_dir)
                shm_avail = int(stv.f_bavail) * int(stv.f_frsize)
                if shm_avail >= max(16 << 30, per_layer_b * max(1, n_ranks) * 8):
                    max_inflight = 4
            except OSError:
                pass

    sr_work.mkdir(parents=True, exist_ok=True)
    (sr_work / ABORT_FILE).unlink(missing_ok=True)

    reduce_argv = list(sr["reduce_argv"]) + [
        "--stage-dir", str(stage_dir),
        "--chunks", str(n_chunks),
    ]
    sh0_argv = shards[0]["argv"]
    for fwd_flag in ("--seed", "--kl-mask", "--row-len"):
        fv = _extract_flag(sh0_argv, fwd_flag)
        if fv is not None and fwd_flag not in reduce_argv:
            reduce_argv += [fwd_flag, fv]
    if is_shm_stage:
        reduce_argv.append("--shm-stage")
    if keep_work and "--keep-work" not in reduce_argv:
        reduce_argv.append("--keep-work")

    reducer_env = {**(extra_env or {}), "CUDA_VISIBLE_DEVICES": ""}
    worker_procs: list[tuple[str, Any]] = []
    reducer_proc = None
    _shm_cm = shm_signal_guard((stage_dir,) if is_shm_stage else ())
    _shm_cm.__enter__()
    try:
        print(
            f"[fitq quantize] stage=hout shared-reduce ({n_ranks} GPUs, {n_chunks} chunk(s), "
            f"stage={'shm' if is_shm_stage else 'disk'}:{stage_dir}) -> {out_dir}",
            flush=True,
        )
        reducer_proc = _spawn("fitq.convert.hout_reduce", reduce_argv, extra_env=reducer_env)
        pid_file = sr_work / REDUCER_PID_FILE
        if spawn_stage_fn is None:
            t_wait = time.monotonic()
            while reducer_proc.poll() is None and (time.monotonic() - t_wait) < 120.0:
                pdoc = _read_json_safe(pid_file)
                if pdoc is not None and int(pdoc.get("pid", -1)) == int(reducer_proc.pid):
                    break
                time.sleep(0.05)
            if reducer_proc.poll() is not None:
                return int(reducer_proc.returncode)
            pdoc = _read_json_safe(pid_file)
            if pdoc is None or int(pdoc.get("pid", -1)) != int(reducer_proc.pid):
                print("[fitq quantize] stage=hout shared reducer did not signal ready within 120s; aborting", file=sys.stderr)
                _term([reducer_proc])
                return 1
        for r, sh in enumerate(shards):
            rank_out = sr_work / f"rank_{r}"
            w_argv = _rewrite_flag(list(sh["argv"]), "--out", str(rank_out))
            w_argv = _rewrite_flag(w_argv, "--work", str(rank_out / "work"))
            w_argv = _rewrite_flag(w_argv, "--row-chunk", "off" if n_chunks == 1 else str(chunk_rows or max(1, -(-max(slice_lens) // n_chunks))))
            if n_chunks > 1:
                w_argv = _rewrite_flag(w_argv, "--segment", "1")
            if left_min is not None:
                w_argv = _rewrite_flag(w_argv, "--max-minutes", f"{max(left_min, 0.01):.2f}")
            w_argv += [
                "--shared-reduce-dir", str(sr_work),
                "--shared-reduce-stage", str(stage_dir),
                "--shared-reduce-rank", str(r),
                "--shared-reduce-world", str(n_ranks),
                "--shared-reduce-chunks", str(n_chunks),
                "--shared-reduce-max-inflight", str(max_inflight),
            ]
            env_r = dict(extra_env or {})
            gid = sh.get("gpu")
            if gid is not None:
                env_r.update(gpu_env(gid))
            worker_procs.append((str(gid) if gid is not None else f"rank-{r}", _spawn(mod, w_argv, extra_env=env_r or None)))

        bad_rc, paused = 0, False
        done_workers: set[int] = set()
        while len(done_workers) < len(worker_procs):
            if reducer_proc.poll() is not None and int(reducer_proc.returncode) != 0:
                r_rc = int(reducer_proc.returncode)
                print(f"[fitq quantize] stage=hout shared reducer exited with code {r_rc}", file=sys.stderr)
                _fsync_atomic_json(sr_work / ABORT_FILE, {"reason": f"reducer exit {r_rc}"})
                _term([p for _, p in worker_procs])
                return r_rc
            for idx, (lbl, proc) in enumerate(worker_procs):
                if idx in done_workers:
                    continue
                rc = proc.poll()
                if rc is None:
                    continue
                done_workers.add(idx)
                if rc == 3:
                    print(f"[fitq quantize] stage=hout gpu={lbl} paused (exit 3)", file=sys.stderr)
                    paused = True
                elif rc != 0:
                    print(f"[fitq quantize] stage=hout gpu={lbl} exited with code {rc}", file=sys.stderr)
                    bad_rc = bad_rc or int(rc)
                    _fsync_atomic_json(sr_work / ABORT_FILE, {"reason": f"worker {lbl} exit {rc}"})
                    _term([p for j, (_, p) in enumerate(worker_procs) if j != idx] + [reducer_proc])
                    return bad_rc
            if len(done_workers) < len(worker_procs):
                time.sleep(0.1)

        if paused:
            _fsync_atomic_json(sr_work / ABORT_FILE, {"reason": "time budget pause"})
            _term([reducer_proc])
            (sr_work / ABORT_FILE).unlink(missing_ok=True)
            return 3

        r_rc = int(reducer_proc.wait())
        return r_rc
    except BaseException:
        try:
            _fsync_atomic_json(sr_work / ABORT_FILE, {"reason": "interrupted"})
        except OSError:
            pass
        _term([p for _, p in worker_procs] + ([reducer_proc] if reducer_proc is not None else []))
        raise
    finally:
        from fitq.convert.shared_experts import cleanup_shared_experts_at
        cleanup_shared_experts_at(sr_work)
        _shm_cm.__exit__(None, None, None)
        if is_shm_stage:
            shutil.rmtree(stage_dir, ignore_errors=True)
            _ACTIVE_REDUCE_SHM_DIRS.discard(stage_dir)
            unregister_shm_cleanup_path(stage_dir)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Shared-accumulator multi-GPU H_out host reducer.")
    p.add_argument("--model", required=True)
    p.add_argument("--model-settings", default=None)
    p.add_argument("--text", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--stage-dir", required=True)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--chunks", type=int, required=True)
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--row-len", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--reduce-dtype", choices=VALID_REDUCE_DTYPES, default="fp32")
    p.add_argument("--kl-mask", choices=("auto", "off"), default="auto")
    p.add_argument("--keep-work", action="store_true")
    p.add_argument("--shm-stage", action="store_true")
    p.add_argument("--poll-sec", type=float, default=0.02)
    a = p.parse_args(argv)

    old_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, int(a.threads)))
    try:
        ids, text = text_rows(a.text, a.model, a.rows, a.row_len)
        kl_mask, _ = (_load_or_infer_kl_mask(a.text, ids, model_dir=a.model) if a.kl_mask == "auto" else (None, "off"))
        valid_mask = load_valid_mask(a.text, ids, text) if a.text is not None else None
        if valid_mask is not None and bool(valid_mask.all().item()):
            valid_mask = None
        domain_scales = None

        reducer = SharedHoutReducer(
            out_dir=Path(a.out),
            work_dir=Path(a.work),
            stage_dir=Path(a.stage_dir),
            n_ranks=a.ranks,
            n_chunks=a.chunks,
            ids=ids,
            text=text,
            seed=a.seed,
            reduce_dtype=a.reduce_dtype,
            keep_work=a.keep_work,
            kl_mask=kl_mask,
            valid_mask=valid_mask,
            domain_scales=domain_scales,
            poll_sec=a.poll_sec,
            is_shm_stage=bool(a.shm_stage),
        )

        def _on_term(_signum, _frame):
            reducer.stop()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, _on_term)
        reducer.run()
        return 0
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main

    run_stage_main(main)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""RAM-bounded 1-layer-ahead weight prefetch and 1-slot async layer checkpoint committer.

Designed for zero-bubble layer I/O overlap during streamed conversion while preserving:
  - Strict <= 1 prefetched layer in flight, honoring ``--max-host-ram`` (``FITQ_MAX_HOST_RAM_BYTES``)
    and container cgroup caps via ``fitq.convert.runner.available_host_ram_bytes``.
  - Strict <= 1 in-flight background layer commit with main-thread state/pruning finalization,
    so crash-resume invariants and error propagation stay deterministic and loud.
  - 0-bit exact output parity regardless of whether prefetch or async commit is enabled or disabled.
"""
from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import secrets
import shutil
import time
from typing import Any, Callable

import torch

from fitq.convert.runner import available_host_ram_bytes

_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

DEFAULT_PREFETCH_RAM_RESERVE_BYTES = 2 << 30      # keep >= 2 GiB free host RAM headroom
DEFAULT_PIN_MAX_BYTES = 2 << 30                   # cap page-locked staging per layer at 2 GiB
DEFAULT_ASYNC_COMMIT_RAM_RESERVE_BYTES = 2 << 30  # keep >= 2 GiB free host RAM for async commit


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "off", "false", "no")


def estimate_layer_raw_bytes(arch, l: int) -> int:
    """Fast header-only estimate of raw checkpoint bytes for physical layer ``l`` (0 if unavailable)."""
    ck = getattr(arch, "ck", None)
    if ck is None or not hasattr(ck, "info") or not hasattr(arch, "layer_names"):
        return 0
    try:
        names = arch.layer_names(l)
    except Exception:
        return 0
    total = 0
    for k in names:
        try:
            info = ck.info(k)
        except Exception:
            continue
        shape = info.get("shape") or ()
        n = 1
        for s in shape:
            n *= int(s)
        eb = _DTYPE_BYTES.get(str(info.get("dtype", "BF16")).upper(), 2)
        total += n * eb
    return int(total)


def _raw_dict_nbytes(raw: dict | None) -> int:
    if not isinstance(raw, dict):
        return 0
    total = 0
    for v in raw.values():
        if isinstance(v, torch.Tensor):
            total += int(v.numel()) * int(v.element_size())
        elif hasattr(v, "nbytes"):
            total += int(v.nbytes)
    return total


def _try_pin_raw(raw: dict, *, dev_index: int | None, pin_cap_bytes: int) -> dict:
    """Best-effort pin of non-mmap CPU tensors for faster H2D DMA; falls back cleanly on any failure."""
    if pin_cap_bytes <= 0 or not torch.cuda.is_available():
        return raw
    nb = _raw_dict_nbytes(raw)
    if nb <= 0 or nb > pin_cap_bytes:
        return raw
    try:
        if dev_index is not None:
            torch.cuda.set_device(dev_index)
        pinned: dict = {}
        for k, v in raw.items():
            if (isinstance(v, torch.Tensor) and v.device.type == "cpu"
                    and not v.is_pinned() and v.is_contiguous()
                    and not getattr(v, "_fitq_ro_mmap", False)):
                # Avoid copying large mmap-backed / shared-expert tensors (their storage is file-backed)
                try:
                    if v.untyped_storage().nbytes() > 0:
                        pinned[k] = v.pin_memory()
                    else:
                        pinned[k] = v
                except Exception:
                    pinned[k] = v
            else:
                pinned[k] = v
        return pinned
    except Exception:
        return raw


class BoundedLayerPrefetcher:
    """Strictly 1-layer-ahead, host-RAM-bounded safetensors prefetcher with optional pinned CPU staging.

    - Never holds more than 1 prefetched layer in flight (``len(self._fut) <= 1``).
    - Checks ``available_host_ram_bytes()`` (honoring ``--max-host-ram`` / ``FITQ_MAX_HOST_RAM_BYTES``
      and cgroup limits) before submitting background reads; skips prefetch cleanly when tight.
    - Respects ``FITQ_LAYER_PREFETCH=0|off`` (or ``enabled=False``) for deterministic A/B parity tests.
    - Falls back directly to ``arch.build_layer(l)`` when ``arch`` lacks ``read_layer`` (unit-test mocks).
    """

    def __init__(
        self,
        arch,
        *,
        dev: torch.device | str | None = None,
        enabled: bool | None = None,
        pin_memory: bool = True,
        ram_reserve_bytes: int = DEFAULT_PREFETCH_RAM_RESERVE_BYTES,
        max_prefetch_bytes: int | None = None,
        pin_max_bytes: int = DEFAULT_PIN_MAX_BYTES,
        avail_ram_fn: Callable[[], int | None] | None = None,
        thread_prefix: str = "fitq-prefetch",
    ):
        self.arch = arch
        can_read = hasattr(arch, "read_layer")
        want = _env_enabled("FITQ_LAYER_PREFETCH", True) if enabled is None else bool(enabled)
        self.enabled = bool(can_read and want)
        self._dev = torch.device(dev) if dev is not None else None
        self._dev_is_cuda = bool(self._dev is not None and self._dev.type == "cuda" and torch.cuda.is_available())
        self._dev_index = self._dev.index if (self._dev_is_cuda and self._dev is not None) else None
        # Skip pin_memory when expert mmap is active so file-backed tensors are never duplicated
        self._pin_memory = bool(pin_memory and self._dev_is_cuda and getattr(arch, "expert_source", "copy") != "mmap")
        self._ram_reserve_bytes = max(0, int(ram_reserve_bytes))
        self._max_prefetch_bytes = None if max_prefetch_bytes is None else max(0, int(max_prefetch_bytes))
        self._pin_max_bytes = max(0, int(pin_max_bytes))
        self._avail_ram_fn = avail_ram_fn or (
            lambda: available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        )
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_prefix) if self.enabled else None
        self._fut: dict[int, Future] = {}
        self._est_cache: dict[int, int] = {}
        self._last_raw_bytes: int = 0
        # Diagnostics
        self.prefetched_hits: int = 0
        self.sync_misses: int = 0
        self.skipped_ram_guard: int = 0
        self.peak_inflight: int = 0
        self.prefetch_wait_sec: float = 0.0

    def _estimate_bytes(self, l: int) -> int:
        est = self._est_cache.get(l)
        if est is None:
            est = estimate_layer_raw_bytes(self.arch, l)
            self._est_cache[l] = est
        return est if est > 0 else self._last_raw_bytes

    def _can_prefetch_bytes(self, est_bytes: int) -> tuple[bool, int]:
        """Return ``(allow_prefetch, effective_pin_cap_bytes)`` under host RAM + ``--max-host-ram`` limits."""
        if self._max_prefetch_bytes is not None:
            if est_bytes > self._max_prefetch_bytes:
                return False, 0
        avail = self._avail_ram_fn()
        if avail is None:
            return True, self._pin_max_bytes
        avail_i = int(avail)
        # Need headroom for both the prefetched layer and runtime reserve (plus 2x safety for pin copy)
        budget = max(0, avail_i - self._ram_reserve_bytes)
        if self._max_prefetch_bytes is not None:
            budget = min(budget, self._max_prefetch_bytes)
        if est_bytes > 0 and est_bytes > budget:
            return False, 0
        # Allow pinning only when layer size fits comfortably in <= 1/8 of available host RAM
        pin_cap = min(self._pin_max_bytes, max(0, avail_i // 8))
        if est_bytes > 0 and 2 * est_bytes > budget:
            pin_cap = 0
        return True, pin_cap

    def _load_one(self, l: int, pin_cap: int) -> dict:
        raw = self.arch.read_layer(l, getattr(self.arch, "read_pool", None))
        if self._pin_memory and pin_cap > 0 and isinstance(raw, dict):
            raw = _try_pin_raw(raw, dev_index=self._dev_index, pin_cap_bytes=pin_cap)
        return raw

    def prefetch(self, nxt: int | None) -> bool:
        """Schedule at most 1 background read for physical layer ``nxt``; returns True if queued/already queued."""
        if not self.enabled or nxt is None or self._io is None:
            return False
        nxt_i = int(nxt)
        if nxt_i in self._fut:
            return True
        # Strictly <= 1 prefetched layer in flight: drop any stale entry before queuing nxt
        for k in list(self._fut):
            self._fut.pop(k).cancel()
        est_b = self._estimate_bytes(nxt_i)
        allow, pin_cap = self._can_prefetch_bytes(est_b)
        if not allow:
            self.skipped_ram_guard += 1
            return False
        self._fut[nxt_i] = self._io.submit(self._load_one, nxt_i, pin_cap)
        self.peak_inflight = max(self.peak_inflight, len(self._fut))
        return True

    def build(self, l: int, nxt: int | None = None):
        """Return built module for layer ``l`` (using prefetched raw dict when available) and prefetch ``nxt``."""
        if not self.enabled:
            return self.arch.build_layer(l)
        l_i = int(l)
        f = self._fut.pop(l_i, None)
        raw = None
        if f is not None:
            t0 = time.perf_counter()
            raw = f.result()
            self.prefetch_wait_sec += time.perf_counter() - t0
            self.prefetched_hits += 1
            nb = _raw_dict_nbytes(raw)
            if nb > 0:
                self._last_raw_bytes = nb
        else:
            self.sync_misses += 1
        # Cancel any other stale future so at most 1 layer is ever prefetched
        for k in list(self._fut):
            if nxt is None or k != int(nxt):
                self._fut.pop(k).cancel()
        if nxt is not None:
            self.prefetch(int(nxt))
        if raw is not None:
            return self.arch.build_layer(l_i, raw)
        return self.arch.build_layer(l_i)

    def clear(self) -> None:
        for f in self._fut.values():
            f.cancel()
        self._fut.clear()

    def close(self) -> None:
        self.clear()
        if self._io is not None:
            self._io.shutdown(wait=True)
            self._io = None


class AsyncLayerCommitter:
    """Strictly 1-slot background layer checkpoint writer with main-thread state finalization.

    Overlaps CPU prepacking and atomic disk writes (``_save_prepacked_source`` / ``atomic_torch_save``
    + part/capture cleanup) with the next layer's GPU work while keeping ``state.json`` updates,
    ``clock.progress``, and internal ``H_out`` pruning strictly serialized on the main thread.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        ram_reserve_bytes: int = DEFAULT_ASYNC_COMMIT_RAM_RESERVE_BYTES,
        avail_ram_fn: Callable[[], int | None] | None = None,
        thread_prefix: str = "fitq-commit",
    ):
        self.enabled = _env_enabled("FITQ_ASYNC_COMMIT", True) if enabled is None else bool(enabled)
        self._ram_reserve_bytes = max(0, int(ram_reserve_bytes))
        self._avail_ram_fn = avail_ram_fn or (
            lambda: available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        )
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_prefix) if self.enabled else None
        self._inflight: tuple[Future, Callable[[Any], None]] | None = None
        # Diagnostics
        self.async_commits: int = 0
        self.sync_commits: int = 0
        self.flush_wait_sec: float = 0.0

    @property
    def has_inflight(self) -> bool:
        return self._inflight is not None

    def _finish_inflight(self) -> None:
        if self._inflight is None:
            return
        fut, on_complete = self._inflight
        self._inflight = None
        t0 = time.perf_counter()
        result = fut.result()
        self.flush_wait_sec += time.perf_counter() - t0
        on_complete(result)

    def poll_completed(self) -> bool:
        """Non-blocking check: if the in-flight commit finished, run its main-thread finalizer immediately."""
        if self._inflight is None:
            return False
        fut, _ = self._inflight
        if not fut.done():
            return False
        self._finish_inflight()
        return True

    def flush(self) -> None:
        """Wait for any in-flight commit to finish, propagate any error, and run its main-thread finalizer."""
        self._finish_inflight()

    def _can_run_async(self, est_bytes: int) -> bool:
        if not self.enabled or self._pool is None:
            return False
        if est_bytes <= 0:
            return True
        avail = self._avail_ram_fn()
        if avail is None:
            return True
        # Require 2x est_bytes headroom (records + prepack buffer) plus reserve
        return int(avail) >= (2 * int(est_bytes) + self._ram_reserve_bytes)

    def submit(
        self,
        write_fn: Callable[[], Any],
        on_complete: Callable[[Any], None],
        *,
        on_async_complete: Callable[[Any], None] | None = None,
        est_bytes: int = 0,
        sync: bool = False,
    ) -> bool:
        """Commit one layer: drains any prior in-flight commit first (bounded depth = 1), then runs ``write_fn``.

        Returns ``True`` when dispatched asynchronously (``on_async_complete`` will also run on the main thread
        inside ``poll_completed()``/``flush()``), or ``False`` when executed synchronously inline.
        """
        self.flush()
        if sync or not self._can_run_async(est_bytes):
            self.sync_commits += 1
            res = write_fn()
            on_complete(res)
            return False
        assert self._pool is not None
        self.async_commits += 1

        def _both(res: Any) -> None:
            on_complete(res)
            if on_async_complete is not None:
                on_async_complete(res)

        fut = self._pool.submit(write_fn)
        self._inflight = (fut, _both)
        return True

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None


# ── Transient intra-layer dense-shard blob I/O (parallel safetensors + /dev/shm) ──

_ACTIVE_DSHARD_SHM_DIRS: set[Path] = set()
_DSHARD_SHM_MIN_FREE_BYTES = 4 << 30
_DSHARD_RAM_MIN_FREE_BYTES = 8 << 30
_DSHARD_SHM_MIN_PAYLOAD_BYTES = 16 << 20
_UP_KEY_PREFIX = "up."


def _cleanup_all_dshard_shm() -> None:
    for d in list(_ACTIVE_DSHARD_SHM_DIRS):
        shutil.rmtree(d, ignore_errors=True)
        _ACTIVE_DSHARD_SHM_DIRS.discard(d)


atexit.register(_cleanup_all_dshard_shm)


def _tensor_nbytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, dict):
        return sum(_tensor_nbytes(v) for v in obj.values())
    return 0


def choose_dense_shard_blob_dir(dcap: Path, est_bytes: int) -> Path:
    """Pick a transient ``/dev/shm`` scratch dir for intra-layer dense shard blobs when payload is large and headroom is ample."""
    from fitq.convert.runtime.workers import multi_host_enabled

    if int(est_bytes) < _DSHARD_SHM_MIN_PAYLOAD_BYTES:
        return dcap
    if platform.system() != "Linux" or multi_host_enabled() or not _env_enabled("FITQ_DSHARD_SHM", True):
        return dcap
    shm_root = Path("/dev/shm")
    if not shm_root.is_dir():
        return dcap
    need_shm = max(_DSHARD_SHM_MIN_FREE_BYTES, int(est_bytes) * 3)
    try:
        st = os.statvfs(shm_root)
        free_shm = int(st.f_bavail) * int(st.f_frsize)
    except OSError:
        return dcap
    if free_shm < need_shm:
        return dcap
    avail_ram = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
    if avail_ram is not None and int(avail_ram) < max(_DSHARD_RAM_MIN_FREE_BYTES, int(est_bytes) * 3):
        return dcap
    shm_dir = shm_root / f"fitq-dshards-{os.getpid()}-{secrets.token_hex(6)}"
    try:
        shm_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return dcap
    _ACTIVE_DSHARD_SHM_DIRS.add(shm_dir)
    return shm_dir


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], dst: Path) -> Path:
    from safetensors.torch import save_file
    from fitq.convert.runtime.atomic import tmp_tag

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{tmp_tag()}.tmp")
    seen_ptrs: set[int] = set()
    clean: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        t = v.detach().cpu().contiguous()
        ptr = int(t.data_ptr()) if t.numel() > 0 else 0
        if ptr and ptr in seen_ptrs:
            t = t.clone()
            ptr = int(t.data_ptr())
        if ptr:
            seen_ptrs.add(ptr)
        clean[k] = t
    try:
        save_file(clean, str(tmp))
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def write_dense_shard_blobs(
    *,
    dcap: Path,
    l: int,
    stage: int,
    hres: dict,
    hd: Any,
    hsrc: Any,
    tasks: list[dict],
    todo_tasks: list[dict],
    store_dir: Path,
    copy_task_meta: Callable[..., dict],
    io_workers_cap: int = 8,
) -> tuple[Path, bool, dict[str, str], list[dict]]:
    """Write per-leader ``H``/``up`` and per-task ``H_out`` blobs in parallel.

    When Linux ``/dev/shm`` has ample free headroom (>= 3x payload and >= 4 GiB) and host RAM is roomy:
      - Stages raw ``H``/``up`` tensors via Rust ``safetensors`` directly into ``/dev/shm`` (skipping
        ``torch.equal`` + ``pack_sym_triu`` / ``unpack_sym_triu`` CPU overhead and NVMe writes).
      - Also stages each task's already-verified (and already-packed) ``H_out`` tensor(s) from the
        lead's cached ``hsrc`` layer into ``/dev/shm`` so workers never redundantly SHA-256 or
        ``torch.load`` the full ``layer{l:03d}.pt`` archive.
    When ``/dev/shm`` is unavailable or tight, falls back cleanly to disk ``dcap`` with ``pack_sym_triu``
    leaders and direct ``hsrc`` referencing (zero extra disk ``H_out`` writes).
    """
    from fitq.convert.hout import HOUT_DENSE_TRIU_KEY, pack_dense_hout, pack_sym_triu
    from fitq.convert.runtime.atomic import atomic_torch_save

    use_direct_hout = bool(
        hsrc is not None
        and not getattr(hsrc, "legacy", True)
        and (
            hsrc.has_layer_file(l)
            if hasattr(hsrc, "has_layer_file")
            else (hsrc.root / f"layer{l:03d}.pt").is_file()
        )
    )
    leaders_todo = sorted({ld for t in todo_tasks for ld in t["leaders"]})

    # Extract already-cached raw dense H_out dict when lead holds non-legacy hsrc (0.0s cache hit).
    raw_hout_dense: dict | None = None
    raw_hout_triu: dict[str, int] | None = None
    if todo_tasks and use_direct_hout and hasattr(hsrc, "_load_raw_layer"):
        try:
            raw_layer = hsrc._load_raw_layer(l)
            if isinstance(raw_layer, dict) and isinstance(raw_layer.get("dense"), dict):
                raw_hout_dense = raw_layer["dense"]
                triu_raw = raw_layer.get(HOUT_DENSE_TRIU_KEY)
                raw_hout_triu = triu_raw if isinstance(triu_raw, dict) else None
        except Exception:
            raw_hout_dense = None
            raw_hout_triu = None

    # Estimate bytes for /dev/shm headroom check and verify tensor-only payloads for safetensors path.
    all_tensors = True
    est_bytes = 0
    for ld in leaders_todo:
        h_t = hres["H"][ld]
        if not isinstance(h_t, torch.Tensor):
            all_tensors = False
        est_bytes += _tensor_nbytes(h_t)
        if "up" in hres and ld in hres["up"]:
            up_d = hres["up"][ld]
            if not isinstance(up_d, dict) or not all(isinstance(v, torch.Tensor) for v in up_d.values()):
                all_tensors = False
            est_bytes += _tensor_nbytes(up_d)

    seen_hout_est: set[tuple[str, ...]] = set()
    for t in tasks:
        if not (t["two"] and not (store_dir / f"{t['tag']}.pt").exists()):
            continue
        nkey = tuple(t["names"])
        if nkey in seen_hout_est:
            continue
        seen_hout_est.add(nkey)
        src_d = raw_hout_dense if raw_hout_dense is not None else (hd if isinstance(hd, dict) else None)
        if src_d is not None:
            for n in t["names"]:
                if n in src_d:
                    if not isinstance(src_d[n], torch.Tensor):
                        all_tensors = False
                    est_bytes += _tensor_nbytes(src_d[n])

    blob_dir = choose_dense_shard_blob_dir(dcap, est_bytes) if todo_tasks else dcap
    is_shm = (blob_dir != dcap)
    # In /dev/shm, stage per-task H_out from lead's verified cache to avoid N redundant worker SHA-256 + torch.load.
    # On disk fallback (or small layers < 16 MiB), keep direct HoutSource referencing & triu .pt leaders (zero extra disk writes).
    stage_hout_in_blobs = bool(is_shm and raw_hout_dense is not None) or (not use_direct_hout)
    use_safetensors = bool(all_tensors and is_shm)
    ext = ".safetensors" if use_safetensors else ".pt"

    leader_files: dict[str, str] = {}
    man_tasks: list[dict] = []
    jobs: list[Callable[[], None]] = []

    if todo_tasks:
        for li, ld in enumerate(leaders_todo):
            lf = f"s{stage:02d}_leader_{li:04d}{ext}"
            lp = blob_dir / lf
            leader_files[ld] = lf
            if not lp.exists():
                H_t = hres["H"][ld]
                up_d = hres["up"][ld] if ("up" in hres and ld in hres["up"]) else None
                if use_safetensors:
                    def _save_leader_st(_lp=lp, _H=H_t, _up=up_d, _pack=(not is_shm)) -> None:
                        H_cpu = _H.detach().cpu()
                        td: dict[str, torch.Tensor] = {}
                        if (_pack and H_cpu.ndim == 2 and int(H_cpu.shape[0]) == int(H_cpu.shape[1])
                                and int(H_cpu.shape[0]) > 0 and torch.equal(H_cpu, H_cpu.T)):
                            td["H_triu"] = pack_sym_triu(H_cpu)
                            td["H_dim"] = torch.tensor([int(H_cpu.shape[0])], dtype=torch.int64)
                        else:
                            td["H"] = H_cpu
                        if _up is not None:
                            for uk, uv in _up.items():
                                td[f"{_UP_KEY_PREFIX}{uk}"] = uv
                        _atomic_save_safetensors(td, _lp)

                    jobs.append(_save_leader_st)
                else:
                    def _save_leader_pt(_lp=lp, _H=H_t, _up=up_d) -> None:
                        H_cpu = _H.detach().cpu()
                        up_cpu = ({k: v.detach().cpu() for k, v in _up.items()} if _up is not None else None)
                        if (H_cpu.ndim == 2 and int(H_cpu.shape[0]) == int(H_cpu.shape[1])
                                and int(H_cpu.shape[0]) > 0 and torch.equal(H_cpu, H_cpu.T)):
                            lobj = {"H_triu": pack_sym_triu(H_cpu), "H_dim": int(H_cpu.shape[0]), "up": up_cpu}
                        else:
                            lobj = {"H": H_cpu, "up": up_cpu}
                        atomic_torch_save(lobj, _lp)

                    jobs.append(_save_leader_pt)

        shared_hout_files: dict[tuple[str, ...], tuple[str, dict[str, int] | None]] = {}
        for t in tasks:
            hf: str | None = None
            hf_triu: dict[str, int] | None = None
            if t["two"] and stage_hout_in_blobs and not (store_dir / f"{t['tag']}.pt").exists():
                nkey = tuple(t["names"])
                if nkey in shared_hout_files:
                    hf, hf_triu = shared_hout_files[nkey]
                else:
                    hf = (
                        f"s{stage:02d}_hout_{len(shared_hout_files):04d}{ext}"
                        if t.get("row_range") is not None
                        else f"{t['tag']}_hout{ext}"
                    )
                    hp = blob_dir / hf
                    if raw_hout_dense is not None:
                        sub_d = {n: raw_hout_dense[n] for n in t["names"] if n in raw_hout_dense}
                        triu_sub = (
                            {n: int(raw_hout_triu[n]) for n in sub_d if raw_hout_triu and n in raw_hout_triu}
                            or None
                        )
                        hf_triu = triu_sub
                        shared_hout_files[nkey] = (hf, hf_triu)
                        if not hp.exists():
                            if use_safetensors:
                                jobs.append(lambda _td=sub_d, _hp=hp: _atomic_save_safetensors(_td, _hp))
                            else:
                                payload = {"__dense_triu__": triu_sub, "dense": sub_d} if triu_sub else sub_d
                                jobs.append(lambda _o=payload, _hp=hp: atomic_torch_save(_o, _hp))
                    else:
                        hout_d = {n: hd[n] for n in t["names"] if isinstance(hd, dict) and n in hd}
                        if use_safetensors and is_shm:
                            # In /dev/shm, save dense H_out tensors raw (skip pack_sym_triu CPU burn).
                            hf_triu = None
                            shared_hout_files[nkey] = (hf, hf_triu)
                            if not hp.exists():
                                jobs.append(lambda _td=hout_d, _hp=hp: _atomic_save_safetensors(_td, _hp))
                        elif use_safetensors:
                            packed_d, triu_dims = pack_dense_hout(hout_d)
                            hf_triu = {k: int(v) for k, v in triu_dims.items()} if triu_dims else None
                            shared_hout_files[nkey] = (hf, hf_triu)
                            if not hp.exists():
                                jobs.append(lambda _td=packed_d, _hp=hp: _atomic_save_safetensors(_td, _hp))
                        else:
                            hf_triu = None
                            shared_hout_files[nkey] = (hf, hf_triu)
                            if not hp.exists():
                                def _save_hout_pt(_hp=hp, _hd=hout_d) -> None:
                                    packed_d, triu_dims = pack_dense_hout(_hd)
                                    payload = {"__dense_triu__": triu_dims, "dense": packed_d} if triu_dims else packed_d
                                    atomic_torch_save(payload, _hp)

                                jobs.append(_save_hout_pt)
            meta_t = copy_task_meta(t, hout_file=hf)
            if hf_triu:
                meta_t["hout_triu"] = hf_triu
            man_tasks.append(meta_t)
    else:
        man_tasks = [copy_task_meta(t, hout_file=None) for t in tasks]

    if len(jobs) == 1:
        jobs[0]()
    elif len(jobs) > 1:
        max_w = max(1, min(io_workers_cap, len(jobs)))
        try:
            with ThreadPoolExecutor(max_workers=max_w, thread_name_prefix="dshard-io") as pool:
                futs = [pool.submit(fn) for fn in jobs]
                for fut in futs:
                    fut.result()
        except BaseException:
            cleanup_dense_shard_blob_dir(blob_dir, dcap)
            raise

    return blob_dir, use_direct_hout, leader_files, man_tasks


def load_dense_shard_blobs(dcap: Path, man: dict, task: dict, *, hsrc=None) -> tuple[dict, dict | None]:
    """Load only the ``H`` / ``up`` / ``H_out`` tensors needed by one dense shard task."""
    from fitq.convert.hout import unpack_dense_hout, unpack_sym_triu
    from safetensors.torch import load_file

    blob_dir = Path(man["blob_dir"]) if man.get("blob_dir") else dcap
    meta_h = man["hres_meta"]
    hres_sub: dict = {"leader": dict(meta_h["leader"]), "n": dict(meta_h["n"]), "H": {}}
    if meta_h.get("n_tok") is not None:
        hres_sub["n_tok"] = meta_h["n_tok"]
    up_sub: dict[str, dict] = {}
    for ld in task["leaders"]:
        lf = man["leader_files"][ld]
        lp = blob_dir / lf
        if lf.endswith(".safetensors"):
            td = load_file(str(lp), device="cpu")
            if "H_triu" in td and "H_dim" in td:
                hres_sub["H"][ld] = unpack_sym_triu(td["H_triu"], int(td["H_dim"].item()))
            else:
                hres_sub["H"][ld] = td["H"]
            up_ld = {k[len(_UP_KEY_PREFIX):]: v for k, v in td.items() if k.startswith(_UP_KEY_PREFIX)}
            if up_ld:
                up_sub[ld] = up_ld
        else:
            ldata = torch.load(lp, map_location="cpu", weights_only=False)
            if "H_triu" in ldata and "H_dim" in ldata:
                hres_sub["H"][ld] = unpack_sym_triu(ldata["H_triu"], int(ldata["H_dim"]))
            else:
                hres_sub["H"][ld] = ldata["H"]
            if ldata.get("up") is not None:
                up_sub[ld] = ldata["up"]
    if up_sub:
        hres_sub["up"] = up_sub

    hout_sub = None
    hf = task.get("hout_file")
    if hf:
        hp = blob_dir / hf
        if hf.endswith(".safetensors"):
            raw_hout = load_file(str(hp), device="cpu")
            triu = task.get("hout_triu")
            hout_sub = unpack_dense_hout(raw_hout, triu) if triu else raw_hout
        else:
            raw_hout = torch.load(hp, map_location="cpu", weights_only=False)
            if isinstance(raw_hout, dict) and "__dense_triu__" in raw_hout:
                hout_sub = unpack_dense_hout(raw_hout["dense"], raw_hout["__dense_triu__"])
            else:
                hout_sub = raw_hout
    elif task.get("two", True) and isinstance(man.get("hout_source"), dict) and hsrc is not None:
        hout_sub = hsrc.layer_dense_subset(int(man["hout_source"]["layer"]), set(task["names"]))
    return hres_sub, hout_sub


def cleanup_dense_shard_blob_dir(blob_dir: Path | str | None, dcap: Path) -> None:
    """Remove an out-of-tree ``/dev/shm`` dense-shard blob directory (safe no-op when ``blob_dir == dcap``)."""
    if not blob_dir:
        return
    bd = Path(blob_dir)
    if bd != dcap:
        shutil.rmtree(bd, ignore_errors=True)
        _ACTIVE_DSHARD_SHM_DIRS.discard(bd)


def cleanup_dense_shards(dcap: Path) -> None:
    """Remove ``L###.dshards`` and any external ``/dev/shm`` blob dirs referenced in its manifests."""
    if dcap.is_dir():
        for mp in dcap.glob("manifest_*.json"):
            try:
                man = json.loads(mp.read_text(encoding="utf-8"))
                cleanup_dense_shard_blob_dir(man.get("blob_dir"), dcap)
            except (OSError, json.JSONDecodeError):
                pass
    shutil.rmtree(dcap, ignore_errors=True)

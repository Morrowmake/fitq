# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fast GPU helpers for ``ExpertTap``: batched ``down_input``, buffered FP32 Gram accumulation,
and optional cross-worker shared ``Hall`` persistence.

All routines preserve exact FP32 Gram / FP64 accumulation semantics (zero approximation of ``Ad`` or
routed tokens) and fall back cleanly on CPU, non-standard expert modules, or tight VRAM.
"""
from __future__ import annotations

import errno
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from fitq.convert import clean_dead_shares as _cds
from fitq.convert import expert_fired
from fitq.convert.expert_upload import expert_to_device
from fitq.convert.runtime import atomic as _atomic
from fitq.convert.runtime.atomic import publish_new, tmp_tag
from fitq.convert.syrk import _TRITON_OK, syrk_gram, syrk_mode, triton_syrk, _use_triton_for

if _TRITON_OK:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _segmented_sum_f64_kernel(W_ptr, START_ptr, CNT_ptr, OUT_ptr, BLOCK: _tl.constexpr):
        e = _tl.program_id(0)
        cnt = _tl.load(CNT_ptr + e)
        if cnt <= 0:
            _tl.store(OUT_ptr + e, 0.0)
            return
        start = _tl.load(START_ptr + e)
        acc = _tl.zeros((BLOCK,), dtype=_tl.float64)
        offs = _tl.arange(0, BLOCK)
        i = 0
        while i < cnt:
            idx = i + offs
            m = idx < cnt
            v = _tl.load(W_ptr + start + idx, mask=m, other=0.0).to(_tl.float64)
            acc += v
            i += BLOCK
        _tl.store(OUT_ptr + e, _tl.sum(acc, axis=0))


def _segmented_cumsum_diff_f64(
    w_all: torch.Tensor,
    counts_t: torch.Tensor,
    mask_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync FP64 per-expert segmented sum via prefix-sum differencing (``< 1e-13`` exact)."""
    E = int(counts_t.numel())
    if w_all.numel() == 0 or E == 0:
        return torch.zeros(E, dtype=torch.float64, device=w_all.device)
    cs = torch.cumsum(w_all.to(dtype=torch.float64), dim=0)
    ends = torch.cumsum(counts_t, dim=0)
    starts = ends - counts_t
    nz = counts_t > 0
    end_v = cs[(ends - 1).clamp_min(0)]
    start_v = torch.where(starts > 0, cs[(starts - 1).clamp_min(0)], torch.zeros_like(end_v))
    out = torch.where(nz, end_v - start_v, torch.zeros_like(end_v))
    if mask_t is not None:
        out = torch.where(mask_t, out, torch.zeros_like(out))
    return out


def _segmented_sum_f64(
    w_all: torch.Tensor,
    counts_t: torch.Tensor,
    counts_list: list[int],
    *,
    mask_t: torch.Tensor | None = None,
    mask_list: list[bool] | None = None,
) -> torch.Tensor:
    """Deterministic zero-atomic FP64 per-expert weight sum with zero extra GPU->CPU syncs.

    - CUDA + Triton: 1-launch per-expert FP64 reduction (0 syncs, 0-ULP claim-partition invariant).
    - CUDA without Triton: GPU FP64 ``cumsum`` segmented diff (0 syncs, ``< 1e-13`` exact).
    - CPU: per-expert slice FP64 sum (0-ULP claim-partition invariant).
    """
    E = int(counts_t.numel())
    if w_all.numel() == 0 or E == 0:
        return torch.zeros(E, dtype=torch.float64, device=w_all.device)
    if w_all.is_cuda:
        from fitq.convert.runtime.compat import triton_cuda_arch_ok
        if _TRITON_OK and triton_cuda_arch_ok(w_all.device):
            w_c = w_all.contiguous()
            ends = torch.cumsum(counts_t, dim=0)
            starts = (ends - counts_t).contiguous()
            cnt_c = counts_t.contiguous()
            out = torch.empty(E, dtype=torch.float64, device=w_all.device)
            with torch.cuda.device(w_all.device):
                _segmented_sum_f64_kernel[(E,)](w_c, starts, cnt_c, out, BLOCK=256)
            if mask_t is not None:
                out = torch.where(mask_t, out, torch.zeros_like(out))
            return out
        return _segmented_cumsum_diff_f64(w_all, counts_t, mask_t=mask_t)
    w_f64 = w_all.detach().to(dtype=torch.float64)
    out = torch.zeros(E, dtype=torch.float64, device=w_all.device)
    s0 = 0
    for e, c_eff in enumerate(counts_list):
        if c_eff:
            s1 = s0 + c_eff
            if mask_list is None or mask_list[e]:
                out[e] = w_f64[s0:s1].sum()
            s0 = s1
    return out

_DEFAULT_FLUSH_ROWS = 3200
_WIDE_FLUSH_ROWS = 2048
_PER_EXPERT_MAX_BYTES = 64 << 20    # deterministic per-expert cap (>= 2048 rows at dim=7168 for Triton SYRK)
_EMERGENCY_MIN_FREE_BYTES = 2 << 30  # emergency OOM guard only when live free VRAM drops below 2 GiB
_VRAM_CHECK_STEP_BYTES = 256 << 20
_DOWN_GROUP_MAX = 8


def _deterministic_flush_rows(dim: int, flush_rows: int | None) -> int:
    """Per-expert flush row cap depending ONLY on ``(dim, flush_rows)`` (never on group size ``E``)."""
    if flush_rows is not None:
        return max(256, int(flush_rows))
    base = _WIDE_FLUSH_ROWS if int(dim) >= 1024 else _DEFAULT_FLUSH_ROWS
    cap_by_dim = max(256, _PER_EXPERT_MAX_BYTES // max(1, int(dim) * 4))
    return min(base, cap_by_dim)


def _cuda_avail_vram_bytes(device: torch.device) -> int:
    """Available VRAM (driver free + PyTorch caching-allocator headroom) on ``device``."""
    from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info

    try:
        free_b, _total_b = _cap_mem_get_info(device)
        cached_free = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
        return int(free_b) + cached_free
    except Exception:
        return 1 << 60


def _gram_add_fp64_(dst: torch.Tensor, X: torch.Tensor) -> None:
    """Accumulate ``X^T @ X`` into FP64 ``dst`` in place, using direct ``acc_fp64`` Triton SYRK when faster."""
    if X.shape[0] == 0:
        return
    m = syrk_mode()
    if (
        X.is_cuda
        and X.dtype == torch.float32
        and dst.is_cuda
        and dst.dtype == torch.float64
        and _use_triton_for(X, m)
        and X.shape[0] >= 2048
    ):
        triton_syrk(X, out=dst, layout="acc_fp64")
        return
    dst.add_(syrk_gram(X, psd_tol=None))


class BufferedGramAccum:
    """Per-expert row buffer that batches many small ``[c, D]`` Gram updates into large ``[N, D]`` SYRKs.

    Flush boundaries are strictly per-expert deterministic: expert ``j`` flushes solely when its own
    buffered row count reaches ``flush_rows`` (a function of ``dim`` only, independent of how many
    sibling experts share the tap group). This guarantees bit-identical per-expert Gram matrices across
    ``N = 1, 2, 4, 8`` GPU groupings. An emergency OOM guard evicts buffered experts only when explicit
    ``max_buf_bytes`` is exceeded or live free VRAM drops below ``emergency_min_free_bytes``.
    """

    def __init__(
        self,
        num_experts: int,
        dim: int,
        *,
        flush_rows: int | None = None,
        max_buf_bytes: int | None = None,
        emergency_min_free_bytes: int = _EMERGENCY_MIN_FREE_BYTES,
    ):
        self.num_experts = int(num_experts)
        self.dim = int(dim)
        self.flush_rows = _deterministic_flush_rows(self.dim, flush_rows)
        self.max_buf_bytes = None if max_buf_bytes is None else max(64 << 10, int(max_buf_bytes))
        self.emergency_min_free_bytes = max(64 << 20, int(emergency_min_free_bytes))
        self._chunks: list[list[torch.Tensor]] = [[] for _ in range(self.num_experts)]
        self._rows: list[int] = [0] * self.num_experts
        self._bytes: list[int] = [0] * self.num_experts
        self._total_bytes: int = 0
        self._next_vram_check: int = _VRAM_CHECK_STEP_BYTES
        self.emergency_evictions: int = 0

    def _need_emergency_evict(self, dev: torch.device, add_b: int) -> bool:
        if self.max_buf_bytes is not None:
            return (self._total_bytes + add_b) > self.max_buf_bytes
        if dev.type != "cuda":
            return False
        if (self._total_bytes + add_b) < self._next_vram_check:
            return False
        avail = _cuda_avail_vram_bytes(dev)
        if avail - add_b >= self.emergency_min_free_bytes:
            self._next_vram_check = self._total_bytes + add_b + _VRAM_CHECK_STEP_BYTES
            return False
        return True

    def add(self, j: int, X: torch.Tensor, dst_all: torch.Tensor) -> None:
        """Append ``X`` (``[c, dim]``) for local expert ``j``, flushing deterministically when ``_rows[j] >= flush_rows``."""
        c = int(X.shape[0])
        if c == 0:
            return
        if c >= self.flush_rows or not X.is_cuda:
            if self._rows[j] > 0:
                self.flush_one(j, dst_all[j])
            _gram_add_fp64_(dst_all[j], X)
            return
        add_b = c * self.dim * int(X.element_size())
        if self._need_emergency_evict(X.device, add_b):
            while self._total_bytes > 0 and self._need_emergency_evict(X.device, add_b):
                j_max = max(range(self.num_experts), key=self._bytes.__getitem__)
                if self._rows[j_max] <= 0:
                    break
                self.flush_one(j_max, dst_all[j_max])
                self.emergency_evictions += 1
            if self.max_buf_bytes is not None and (self._total_bytes + add_b) > self.max_buf_bytes:
                if self._rows[j] > 0:
                    self.flush_one(j, dst_all[j])
                _gram_add_fp64_(dst_all[j], X)
                return
        self._chunks[j].append(X)
        self._rows[j] += c
        self._bytes[j] += add_b
        self._total_bytes += add_b
        if self._rows[j] >= self.flush_rows:
            self.flush_one(j, dst_all[j])

    def flush_one(self, j: int, dst: torch.Tensor) -> None:
        chunks = self._chunks[j]
        if not chunks:
            return
        n_bytes = self._bytes[j]
        self._chunks[j] = []
        self._rows[j] = 0
        self._bytes[j] = 0
        self._total_bytes = max(0, self._total_bytes - n_bytes)
        X = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        del chunks
        _gram_add_fp64_(dst, X)

    def flush_all(self, dst_all: torch.Tensor) -> None:
        for j in range(self.num_experts):
            if self._rows[j] > 0:
                self.flush_one(j, dst_all[j])


def _is_ungated_experts(ex) -> bool:
    if getattr(ex, "_experts_gated", None) is False:
        return True
    return (
        hasattr(ex, "gate_up_proj")
        and hasattr(ex, "down_proj")
        and int(ex.gate_up_proj.shape[1]) == int(ex.down_proj.shape[2])
    )


def can_batch_down_input(ex) -> bool:
    """True when ``ex`` supports batched ``F.linear`` down-input (standard gated OR ungated ``_apply_gate``)."""
    if not (hasattr(ex, "gate_up_proj") and ex.gate_up_proj.dim() == 3):
        return False
    if _is_ungated_experts(ex):
        return hasattr(ex, "_apply_gate") or hasattr(ex, "act_fn")
    return (
        not hasattr(ex, "_apply_gate")
        and hasattr(ex, "act_fn")
        and (int(ex.gate_up_proj.shape[1]) % 2 == 0)
    )


def down_group_size(n_tok: int, i2: int, n_experts: int, *, max_group: int = _DOWN_GROUP_MAX, mem_budget: int = 256 << 20) -> int:
    """Choose a VRAM-safe group size ``G`` (<= ``mem_budget`` for intermediate ``[n_tok, G * i2]`` BF16)."""
    if n_experts <= 1 or n_tok <= 0 or i2 <= 0:
        return 1
    max_by_mem = int(mem_budget) // max(1, int(n_tok) * int(i2) * 2)
    return max(1, min(int(n_experts), int(max_group), int(max_by_mem)))


def batched_down_inputs(
    ex,
    x: torch.Tensor,
    w_group: torch.Tensor,
) -> torch.Tensor:
    """Compute ``a_g`` for ``G`` experts in ONE ``F.linear`` GEMM (both gated and ungated experts).

    Returns ``[G, N_tok, I]`` in ``x.dtype`` (contiguous per expert ``out[k]`` is ``[N_tok, I]``).
    """
    G, I2, D = int(w_group.shape[0]), int(w_group.shape[1]), int(w_group.shape[2])
    if w_group.device != x.device:
        w_group = expert_to_device(w_group, x.device)
    w_flat = w_group.reshape(G * I2, D)
    if _is_ungated_experts(ex):
        h = F.linear(x, w_flat).view(int(x.shape[0]), G, I2)
        a = ex._apply_gate(h) if hasattr(ex, "_apply_gate") else ex.act_fn(h)
        return a.permute(1, 0, 2).contiguous()
    I = I2 // 2
    gu = F.linear(x, w_flat).view(int(x.shape[0]), G, 2, I)
    a = ex.act_fn(gu[:, :, 0, :]) * gu[:, :, 1, :]
    return a.permute(1, 0, 2).contiguous()


def try_load_shared_hall(path: Path | None, D: int, device: torch.device) -> torch.Tensor | None:
    """Load precomputed layer-shared ``Hall`` ``[D, D]`` FP32 tensor if published by another worker."""
    if path is None or not path.is_file():
        return None
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, torch.Tensor) and obj.dim() == 2 and tuple(obj.shape) == (int(D), int(D)):
            return obj.to(device=device, dtype=torch.float32)
    except Exception:
        return None
    return None


def save_shared_hall(path: Path | None, hall: torch.Tensor) -> None:
    """Atomically publish layer-shared ``Hall`` ``[D, D]`` FP32 tensor (create-if-absent, safe under concurrency).

    Falls back to ``os.replace`` on filesystems without hardlink support (exFAT, some FUSE mounts).
    """
    if path is None or path.exists():
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{tmp_tag()}.tmp")
        torch.save(hall.detach().to(device="cpu", dtype=torch.float32), tmp)
        try:
            publish_new(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    except OSError:
        pass


# ----------------------------------------------------------------------------------------------------------------------
# Capture-Fused Online ExpertTap & Precomputed Packed-Triu Gram Store
# ----------------------------------------------------------------------------------------------------------------------
ONLINE_GRAM_FORMAT = "fitq.etap-gram/1"
_ONLINE_MIN_POST_FREE_BYTES = 16 << 30      # keep >= 16 GiB free VRAM after online FP64 accumulators
_ONLINE_MAX_EDD_ELEMS = 2_000_000_000       # cap E * D^2 <= 2B elements (~16 GB FP64)
_TRIU_IDX_CACHE: dict[tuple[int, str, int], tuple[torch.Tensor, torch.Tensor]] = {}
_ETAP_SHM_LOC_NAME = "etap_gram.shm.loc"


def _triu_indices_cached(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else (torch.cuda.current_device() if dev.type == "cuda" else -1)
    key = (int(n), dev.type, int(dev_idx))
    got = _TRIU_IDX_CACHE.get(key)
    if got is None:
        r, c = torch.triu_indices(int(n), int(n), device=dev)
        got = (r, c)
        _TRIU_IDX_CACHE[key] = got
    return got


def pack_sym_triu(m: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Pack symmetric ``[..., n, n]`` tensor into upper-triangle ``[..., n*(n+1)//2]``."""
    n = int(m.shape[-1])
    if m.dim() < 2 or int(m.shape[-2]) != n:
        raise ValueError(f"pack_sym_triu: expected [..., n, n], got {tuple(m.shape)}")
    r, c = _triu_indices_cached(n, m.device)
    out = m[..., r, c]
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype=dtype)
    return out.contiguous()


def unpack_sym_triu(
    triu: torch.Tensor,
    n: int,
    *,
    device=None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Unpack upper-triangle ``[..., n*(n+1)//2]`` into symmetric ``[..., n, n]`` on ``device``."""
    n = int(n)
    expected = n * (n + 1) // 2
    if triu.dim() < 1 or int(triu.shape[-1]) != expected:
        raise ValueError(f"unpack_sym_triu: expected trailing dim {expected} for n={n}, got {tuple(triu.shape)}")
    dst_dev = torch.device(device) if device is not None else triu.device
    dst_dtype = dtype if dtype is not None else triu.dtype
    src = triu.to(device=dst_dev, dtype=dst_dtype, non_blocking=(dst_dev.type == "cuda"))
    out = torch.empty((*src.shape[:-1], n, n), dtype=dst_dtype, device=dst_dev)
    r, c = _triu_indices_cached(n, dst_dev)
    out[..., r, c] = src
    out[..., c, r] = src
    return out


def _triu_layout(E: int, D: int, I: int) -> tuple[int, int, int]:
    """Return ``(nd, ni, total_elems)`` for flat packed-triu storage ``[Hall, R, Rd, Ad]``."""
    nd = int(D) * (int(D) + 1) // 2
    ni = int(I) * (int(I) + 1) // 2
    total = nd + int(E) * nd + 2 * int(E) * ni
    return nd, ni, total


def _triu_stripe_plan(E: int, D: int, I: int, n_stripes: int = 16) -> list[tuple[int, int, list[tuple[str, int, int, int, int]]]]:
    """Deterministically partition packed-triu ``[Hall, R, Rd, Ad]`` into matrix-aligned contiguous stripes.

    Returns a list of ``(stripe_start, stripe_end, items)`` where each item is
    ``(section, e0, e1, local_off_start, local_off_end)`` with ``section in ('Hall', 'R', 'Rd', 'Ad')``.
    """
    nd, ni, total = _triu_layout(E, D, I)
    if total == 0:
        return []
    target_stripes = max(1, min(int(n_stripes), 1 + 3 * int(E)))
    target_elems = max(1, (total + target_stripes - 1) // target_stripes)
    # Build atomic matrix units: (section, e_idx, elems, global_off)
    units: list[tuple[str, int, int, int]] = [("Hall", 0, nd, 0)]
    off = nd
    for e in range(int(E)):
        units.append(("R", e, nd, off))
        off += nd
    for e in range(int(E)):
        units.append(("Rd", e, ni, off))
        off += ni
    for e in range(int(E)):
        units.append(("Ad", e, ni, off))
        off += ni

    raw_stripes: list[list[tuple[str, int, int, int]]] = []
    cur: list[tuple[str, int, int, int]] = []
    cur_el = 0
    for u in units:
        if cur and cur_el >= target_elems and len(raw_stripes) + 1 < target_stripes:
            raw_stripes.append(cur)
            cur = []
            cur_el = 0
        cur.append(u)
        cur_el += u[2]
    if cur:
        raw_stripes.append(cur)

    plan: list[tuple[int, int, list[tuple[str, int, int, int, int]]]] = []
    for grp in raw_stripes:
        s0 = grp[0][3]
        s1 = grp[-1][3] + grp[-1][2]
        # Merge adjacent units of the same section into contiguous (section, e0, e1, local_a, local_b) runs.
        runs: list[tuple[str, int, int, int, int]] = []
        for sec, e_idx, el, g_off in grp:
            la = g_off - s0
            lb = la + el
            if runs and runs[-1][0] == sec and runs[-1][2] == e_idx and runs[-1][4] == la:
                p_sec, p_e0, _p_e1, p_la, _p_lb = runs[-1]
                runs[-1] = (p_sec, p_e0, e_idx + 1, p_la, lb)
            else:
                runs.append((sec, e_idx, e_idx + 1, la, lb))
        plan.append((s0, s1, runs))
    return plan


_SHM_FALLBACK_ERRNOS = frozenset(
    e for e in (getattr(errno, "ENOSPC", None), getattr(errno, "EDQUOT", None)) if e is not None
)


def _allocate_file_bytes(path: Path, nbytes: int) -> None:
    """Pre-allocate ``nbytes`` on ``path`` via ``posix_fallocate`` when available so ``ENOSPC``/``EDQUOT``
    surfaces cleanly as ``OSError`` before ``mmap`` (preventing uncatchable Linux ``SIGBUS`` on tmpfs quotas)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        if nbytes <= 0:
            return
        falloc = getattr(os, "posix_fallocate", None)
        if falloc is not None:
            try:
                falloc(f.fileno(), 0, int(nbytes))
                return
            except OSError as exc:
                if exc.errno in _SHM_FALLBACK_ERRNOS:
                    try:
                        f.close()
                    finally:
                        path.unlink(missing_ok=True)
                    raise
        f.truncate(int(nbytes))


def _mmap_triu_bin(path: Path, total_elems: int, dtype: torch.dtype, *, shared: bool, create_zero: bool = False) -> torch.Tensor:
    es = 4 if dtype == torch.float32 else 8
    nbytes = int(total_elems) * es
    path.parent.mkdir(parents=True, exist_ok=True)
    if create_zero or (shared and (not path.exists() or path.stat().st_size != nbytes)):
        _allocate_file_bytes(path, nbytes)
    t = torch.from_file(str(path), shared=shared, size=int(total_elems), dtype=dtype)
    if create_zero:
        t.zero_()
    return t


def _slice_triu_views(flat: torch.Tensor, E: int, D: int, I: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nd, ni, _ = _triu_layout(E, D, I)
    o0 = 0
    o1 = o0 + nd
    o2 = o1 + E * nd
    o3 = o2 + E * ni
    o4 = o3 + E * ni
    return (
        flat[o0:o1],
        flat[o1:o2].view(E, nd),
        flat[o2:o3].view(E, ni),
        flat[o3:o4].view(E, ni),
    )


def _is_record_to_cli() -> bool:
    for arg in sys.argv[1:]:
        if arg == "--record-to" or arg.startswith("--record-to="):
            return True
    return False


def _choose_etap_storage_dir(spill_dir: Path | None, need_bytes: int, tag: str) -> tuple[Path, bool]:
    """Prefer ``/dev/shm`` when ``need_bytes`` fits safely inside ``/dev/shm``, cgroup, host RAM, and
    unified-memory budgets; else store inside ``spill_dir``."""
    from fitq.convert.runtime.workers import multi_host_enabled

    etap_shm_env = os.environ.get("FITQ_ETAP_SHM", "1").strip().lower()
    allow_shm = (not multi_host_enabled()) and (etap_shm_env not in ("0", "off", "false", "no"))
    shm = Path("/dev/shm")
    if allow_shm and shm.is_dir():
        try:
            from fitq.convert.runtime.stream_budget import can_use_shm_for_bytes

            if can_use_shm_for_bytes(max(1, int(need_bytes)), shm_root=shm, shm_headroom_bytes=4 << 30):
                from fitq.convert.runtime.ux import make_fitq_shm_dir, register_shm_cleanup_path, register_shm_owner

                sdir = make_fitq_shm_dir("etap", tag, shm_root=shm)
                register_shm_owner(sdir, kind="etap")
                register_shm_cleanup_path(sdir)
                return sdir, True
        except OSError:
            pass
    if spill_dir is not None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        return spill_dir, False
    raise RuntimeError("No writable storage directory available for PrecomputedExpertGrams")


def _cleanup_failed_etap_shm_dir(store_dir: Path) -> None:
    try:
        from fitq.convert.runtime.ux import unregister_shm_cleanup_path

        unregister_shm_cleanup_path(store_dir)
    except Exception:
        pass
    if store_dir.name.startswith("fitq-") and store_dir.exists():
        shutil.rmtree(store_dir, ignore_errors=True)


def open_etap_triu_bin(
    spill_dir: Path | None,
    filename: str,
    total_elems: int,
    dtype: torch.dtype,
    tag: str,
) -> tuple[Path, Path, bool, torch.Tensor]:
    """Allocate and mmap a shared packed-triu file (preferring ``/dev/shm``), cleaning up and falling back
    to ``spill_dir`` on ``EDQUOT``/``ENOSPC`` (e.g. tmpfs per-user quotas)."""
    es = 4 if dtype == torch.float32 else 8
    need_bytes = int(total_elems) * es
    store_dir, in_shm = _choose_etap_storage_dir(spill_dir, need_bytes, tag)
    bp = store_dir / filename
    try:
        mm = _mmap_triu_bin(bp, total_elems, dtype, shared=True, create_zero=False)
        return store_dir, bp, in_shm, mm
    except OSError as exc:
        if not in_shm or exc.errno not in _SHM_FALLBACK_ERRNOS:
            raise
        _cleanup_failed_etap_shm_dir(store_dir)
        if spill_dir is None:
            raise
        print(
            f"[etap] /dev/shm quota/space exhausted for {filename} ({need_bytes / (1 << 30):.2f} GiB); "
            f"falling back to disk {spill_dir}",
            file=sys.stderr,
            flush=True,
        )
        spill_dir.mkdir(parents=True, exist_ok=True)
        bp_disk = spill_dir / filename
        mm = _mmap_triu_bin(bp_disk, total_elems, dtype, shared=True, create_zero=False)
        return spill_dir, bp_disk, False, mm


def cleanup_etap_shm_loc(spill_dir: Path) -> None:
    """Delete any ``/dev/shm`` directories referenced by ``*etap_gram.shm.loc`` inside ``spill_dir``."""
    d = Path(spill_dir)
    if not d.is_dir():
        return
    for loc in d.glob(f"*{_ETAP_SHM_LOC_NAME}"):
        if not loc.is_file():
            continue
        try:
            target = Path(loc.read_text(encoding="utf-8").strip())
            if target.name.startswith("fitq-"):
                from fitq.convert.runtime.ux import unregister_shm_cleanup_path

                unregister_shm_cleanup_path(target)
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
        except OSError:
            pass
        loc.unlink(missing_ok=True)


def should_enable_online_etap(
    ex,
    *,
    inputs: bool,
    spill: Path | None,
    online: bool | None = None,
    is_looped: bool = False,
    min_post_free_bytes: int = _ONLINE_MIN_POST_FREE_BYTES,
) -> bool:
    """Auto-VRAM & eligibility guard for capture-fused online ``ExpertTap``.

    Auto-disables cleanly (falling back to VRAM-guarded cached ``SpilledCalls``) when:
    - ``FITQ_ONLINE_ETAP=0|off|false``
    - ``inputs=False`` (forwarded-only layer outside ``--layers``)
    - ``--record-to`` is active (raw calls must be persisted on disk)
    - looped multi-application layers (``is_looped`` / ``_fitq_looped``)
    - CPU or CPU-offloaded experts
    - ``E * D^2`` exceeds safe cap or live VRAM headroom after FP64 accumulators is ``< 16 GiB``
    """
    if not inputs:
        return False
    env_raw = os.environ.get("FITQ_ONLINE_ETAP", "auto").strip().lower()
    if online is False or env_raw in ("0", "false", "off", "no"):
        return False
    if is_looped or getattr(ex, "_fitq_looped", False):
        return False
    if online is None:
        from fitq.convert.runtime.capshard import is_current_slice_looped

        if is_current_slice_looped() or spill is None or _is_record_to_cli():
            return False
    if not hasattr(ex, "gate_up_proj") or not ex.gate_up_proj.is_cuda:
        return False
    if getattr(ex, "_offload_experts", False):
        return False
    E, I2, D = int(ex.gate_up_proj.shape[0]), int(ex.gate_up_proj.shape[1]), int(ex.gate_up_proj.shape[2])
    gated = getattr(ex, "_experts_gated", True)
    I = int(ex.down_proj.shape[2]) if hasattr(ex, "down_proj") else (I2 // (2 if gated else 1))
    if E <= 0 or D <= 0 or I <= 0:
        return False
    if E * D * D > _ONLINE_MAX_EDD_ELEMS:
        return False
    accum_bytes = (D * D + E * D * D + 2 * E * I * I) * 8
    avail_vram = _cuda_avail_vram_bytes(ex.gate_up_proj.device)
    need_vram = accum_bytes + (0 if online is True else int(min_post_free_bytes))
    if avail_vram < need_vram:
        return False
    if spill is not None:
        _, _, tot_elems = _triu_layout(E, D, I)
        need_store = tot_elems * 8 + (4 << 30)
        shm_ok = False
        shm = Path("/dev/shm")
        if not _atomic.multi_host_enabled() and shm.is_dir():
            try:
                from fitq.convert.runtime.stream_budget import can_use_shm_for_bytes

                shm_ok = can_use_shm_for_bytes(tot_elems * 8, shm_root=shm, shm_headroom_bytes=4 << 30)
            except OSError:
                shm_ok = False
        if not shm_ok:
            try:
                if shutil.disk_usage(spill.parent).free < need_store:
                    return False
            except OSError:
                return False
    return True


class OnlineExpertTap:
    """Capture-fused online FP64 Gram accumulator for all ``E`` routed experts of one MoE layer.

    Hooks ``dispatch_grouped_experts`` while ``x_routed`` and ``h_routed`` are already live on GPU to
    accumulate ``Hall``, ``R``, ``Rd``, ``Ad``, ``gsum``, ``n`` directly without spilling/re-reading calls.
    Uses deterministic per-expert ``BufferedGramAccum`` so per-expert Gram matrices are independent of
    multi-GPU partitioning.
    """

    def __init__(self, ex, *, device=None, ad_cap: int = 0, shares: bool = False):
        ad_cap_i = int(ad_cap)
        if ad_cap_i < 0:
            raise ValueError(f"OnlineExpertTap: ad_cap must be >= 0, got {ad_cap!r}")
        self.ex = ex
        E, I2, D = int(ex.gate_up_proj.shape[0]), int(ex.gate_up_proj.shape[1]), int(ex.gate_up_proj.shape[2])
        gated = getattr(ex, "_experts_gated", True)
        I = int(ex.down_proj.shape[2]) if hasattr(ex, "down_proj") else (I2 // (2 if gated else 1))
        dev = torch.device(device) if device is not None else ex.gate_up_proj.device
        self.E, self.D, self.I, self.dev = E, D, I, dev
        self.ad_cap = ad_cap_i
        self.Hall = torch.zeros(D, D, device=dev, dtype=torch.float64)
        self.R = torch.zeros(E, D, D, device=dev, dtype=torch.float64)
        self.Rd = torch.zeros(E, I, I, device=dev, dtype=torch.float64)
        self.Ad = torch.zeros(E, I, I, device=dev, dtype=torch.float64)
        self.gsum = torch.zeros(E, device=dev, dtype=torch.float64)
        self.n = torch.zeros(E, device=dev, dtype=torch.long)
        self.ad_tok = torch.zeros(E, dtype=torch.long)
        self.ad_wsum: torch.Tensor | None = None
        self._n_cpu: list[int] = [0] * E
        self.N = 0
        self.Wsum: float | None = None
        self._can_batch_dn = bool(dev.type == "cuda" and can_batch_down_input(ex))
        self._r_buf = BufferedGramAccum(E, D) if (dev.type == "cuda" and E > 0 and D >= 512) else None
        self._rd_buf = BufferedGramAccum(E, I) if (dev.type == "cuda" and E > 0 and I >= 256) else None
        self._ad_buf = BufferedGramAccum(E, I) if (dev.type == "cuda" and E > 0 and I >= 256) else None
        self.fired = expert_fired.FiredAccum(E, I, D)   # which neurons were non-zero on a token of their expert
        # --clean-dead empirical: each neuron's largest share of its expert's output on its routed tokens
        self._shares = _cds.ShareAccum(E, I, dev, down=lambda e: ex.down_proj[e]) if shares else None

    def _accum_ad_all(self, hs_use: torch.Tensor, *, sp: torch.Tensor | None = None) -> None:
        from fitq.convert.capture import down_input
        from fitq.convert.runtime.compat import bmm_f32

        E = self.E
        n_tok = int(hs_use.shape[0])
        if E == 0 or n_tok == 0:
            return
        ad_buf = self._ad_buf
        i2 = int(self.ex.gate_up_proj.shape[1])
        # Fast zero-copy strided path for large unweighted BF16/FP16 calls: batched bmm_f32 replaces E
        # serial mm_f32 calls while avoiding [T, G, I] -> [G, T, I] contiguous HBM copies.
        if (
            self._can_batch_dn
            and E >= 2
            and sp is None
            and hs_use.is_cuda
            and hs_use.dtype in (torch.bfloat16, torch.float16)
            and n_tok >= 2048
        ):
            g_step = down_group_size(n_tok, i2, E, max_group=32, mem_budget=512 << 20)
            bmm_cap = max(1, (256 << 20) // max(1, self.I * self.I * 4))
            for b0 in range(0, E, g_step):
                b1 = min(E, b0 + g_step)
                g_cur = b1 - b0
                w_flat = self.ex.gate_up_proj[b0:b1].reshape(g_cur * i2, self.D)
                if _is_ungated_experts(self.ex):
                    h = F.linear(hs_use, w_flat).view(n_tok, g_cur, self.I)
                    a_tgi = self.ex._apply_gate(h) if hasattr(self.ex, "_apply_gate") else self.ex.act_fn(h)
                    del h
                else:
                    gu = F.linear(hs_use, w_flat).view(n_tok, g_cur, 2, self.I)
                    a_tgi = self.ex.act_fn(gu[:, :, 0, :]) * gu[:, :, 1, :]
                    del gu
                if ad_buf is not None:
                    for e in range(b0, b1):
                        if ad_buf._rows[e] > 0:
                            ad_buf.flush_one(e, self.Ad[e])
                for c0 in range(0, g_cur, bmm_cap):
                    c1 = min(g_cur, c0 + bmm_cap)
                    a_sub = a_tgi[:, c0:c1, :]
                    grams = bmm_f32(a_sub.permute(1, 2, 0), a_sub.permute(1, 0, 2))
                    self.Ad[b0 + c0 : b0 + c1].add_(grams)
                    del grams
                del a_tgi
            return

        if self._can_batch_dn and E >= 2:
            g_step = down_group_size(n_tok, i2, E)
        else:
            g_step = 1
        for b0 in range(0, E, g_step):
            b1 = min(E, b0 + g_step)
            if g_step > 1 and (b1 - b0) >= 2:
                a_grp = batched_down_inputs(self.ex, hs_use, self.ex.gate_up_proj[b0:b1])
            else:
                a_grp = None
            for k_loc, e in enumerate(range(b0, b1)):
                a = a_grp[k_loc] if a_grp is not None else down_input(self.ex, hs_use, e)
                a_in = a if sp is None else (a.float() * sp)
                if ad_buf is not None:
                    ad_buf.add(e, a_in, self.Ad)
                else:
                    _gram_add_fp64_(self.Ad[e], a_in)
            del a_grp

    def _accum_ad_subset(self, hs_use: torch.Tensor, active_ids: list[int], *, sp: torch.Tensor | None = None) -> None:
        """Accumulate ``Ad`` for a subset of still-warming experts using the same kernels as ``_accum_ad_all``."""
        from fitq.convert.capture import down_input
        from fitq.convert.runtime.compat import bmm_f32

        E_act = len(active_ids)
        n_tok = int(hs_use.shape[0])
        if E_act == 0 or n_tok == 0:
            return
        if E_act == self.E:
            self._accum_ad_all(hs_use, sp=sp)
            return
        ad_buf = self._ad_buf
        i2 = int(self.ex.gate_up_proj.shape[1])
        if (
            self._can_batch_dn
            and E_act >= 2
            and sp is None
            and hs_use.is_cuda
            and hs_use.dtype in (torch.bfloat16, torch.float16)
            and n_tok >= 2048
        ):
            act_t = torch.tensor(active_ids, dtype=torch.long, device=self.dev)
            g_step = down_group_size(n_tok, i2, E_act, max_group=32, mem_budget=512 << 20)
            bmm_cap = max(1, (256 << 20) // max(1, self.I * self.I * 4))
            for b0 in range(0, E_act, g_step):
                b1 = min(E_act, b0 + g_step)
                g_cur = b1 - b0
                w_flat = self.ex.gate_up_proj.index_select(0, act_t[b0:b1]).reshape(g_cur * i2, self.D)
                if _is_ungated_experts(self.ex):
                    h = F.linear(hs_use, w_flat).view(n_tok, g_cur, self.I)
                    a_tgi = self.ex._apply_gate(h) if hasattr(self.ex, "_apply_gate") else self.ex.act_fn(h)
                    del h
                else:
                    gu = F.linear(hs_use, w_flat).view(n_tok, g_cur, 2, self.I)
                    a_tgi = self.ex.act_fn(gu[:, :, 0, :]) * gu[:, :, 1, :]
                    del gu
                if ad_buf is not None:
                    for e in active_ids[b0:b1]:
                        if ad_buf._rows[e] > 0:
                            ad_buf.flush_one(e, self.Ad[e])
                for c0 in range(0, g_cur, bmm_cap):
                    c1 = min(g_cur, c0 + bmm_cap)
                    a_sub = a_tgi[:, c0:c1, :]
                    grams = bmm_f32(a_sub.permute(1, 2, 0), a_sub.permute(1, 0, 2))
                    sub_ids = active_ids[b0 + c0 : b0 + c1]
                    if sub_ids[-1] - sub_ids[0] + 1 == len(sub_ids) and all(
                        sub_ids[k] == sub_ids[0] + k for k in range(len(sub_ids))
                    ):
                        self.Ad[sub_ids[0] : sub_ids[-1] + 1].add_(grams)
                    else:
                        for k_loc, e in enumerate(sub_ids):
                            self.Ad[e].add_(grams[k_loc])
                    del grams
                del a_tgi
            return

        if self._can_batch_dn and E_act >= 2:
            g_step = down_group_size(n_tok, i2, E_act)
            act_t = torch.tensor(active_ids, dtype=torch.long, device=self.ex.gate_up_proj.device)
        else:
            g_step = 1
            act_t = None
        for b0 in range(0, E_act, g_step):
            b1 = min(E_act, b0 + g_step)
            if g_step > 1 and (b1 - b0) >= 2 and act_t is not None:
                a_grp = batched_down_inputs(self.ex, hs_use, self.ex.gate_up_proj.index_select(0, act_t[b0:b1]))
            else:
                a_grp = None
            for k_loc, e in enumerate(active_ids[b0:b1]):
                a = a_grp[k_loc] if a_grp is not None else down_input(self.ex, hs_use, e)
                a_in = a if sp is None else (a.float() * sp)
                if ad_buf is not None:
                    ad_buf.add(e, a_in, self.Ad)
                else:
                    _gram_add_fp64_(self.Ad[e], a_in)
            del a_grp

    def _accum_ad(
        self,
        hs_use: torch.Tensor,
        *,
        sp: torch.Tensor | None = None,
        active_ids: list[int] | None = None,
        pw_sum: float | None = None,
    ) -> None:
        n_tok = int(hs_use.shape[0])
        if self.E == 0 or n_tok == 0:
            return
        if active_ids is None:
            self._accum_ad_all(hs_use, sp=sp)
            self.ad_tok.add_(n_tok)
            if pw_sum is not None:
                if self.ad_wsum is None:
                    self.ad_wsum = torch.zeros(self.E, dtype=torch.float64)
                self.ad_wsum.add_(pw_sum)
            return
        if not active_ids:
            return
        self._accum_ad_subset(hs_use, active_ids, sp=sp)
        if len(active_ids) == self.E:
            self.ad_tok.add_(n_tok)
            if pw_sum is not None:
                if self.ad_wsum is None:
                    self.ad_wsum = torch.zeros(self.E, dtype=torch.float64)
                self.ad_wsum.add_(pw_sum)
        else:
            if pw_sum is not None and self.ad_wsum is None:
                self.ad_wsum = torch.zeros(self.E, dtype=torch.float64)
            for e in active_ids:
                self.ad_tok[e] += n_tok
                if pw_sum is not None and self.ad_wsum is not None:
                    self.ad_wsum[e] += pw_sum

    @torch.no_grad()
    def feed_from_dispatch(
        self,
        hidden_states: torch.Tensor,
        x_routed: torch.Tensor,
        h_routed: torch.Tensor,
        tok: torch.Tensor,
        wts: torch.Tensor,
        counts_t: torch.Tensor,
        offs: torch.Tensor,
        *,
        pw: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        topup_mask: torch.Tensor | None = None,
        topup_only: bool = False,
    ) -> torch.Tensor:
        """Accumulate one call online using already-gathered ``x_routed`` and already-computed ``h_routed``.

        Uses a single GPU mask compaction (1 sync total instead of E per-expert syncs) and vectorized
        weight/gsum/count updates. When ``topup_mask`` or ``topup_only`` is active (MoE coverage top-up),
        shared priors (``Hall``, ``Ad``, ``N``, ``Wsum``) are left untouched and only unresolved experts
        (where ``topup_mask[e]`` is True, or all experts if ``topup_only`` without a mask) are updated.
        Returns per-expert valid routed token counts on CPU (``int64[E]``).
        """
        is_topup = bool(topup_only) or (topup_mask is not None)
        if not is_topup and (pw is None) != (self.Wsum is None) and self.N:
            raise RuntimeError("OnlineExpertTap: calls with and without position weights mixed")
        vm_dev = None
        if valid_mask is not None:
            vm = valid_mask.reshape(-1).to(dtype=torch.bool)
            if vm.numel() != hidden_states.shape[0]:
                raise RuntimeError(f"OnlineExpertTap: {hidden_states.shape[0]} tokens, {vm.numel()} valid_mask entries")
            vm_dev = vm.to(device=self.dev)
            hs_use = hidden_states[vm_dev]
            if hs_use.shape[0] == 0:
                return torch.zeros(self.E, dtype=torch.long)
            valid_slot = vm_dev[tok]
        else:
            hs_use = hidden_states
            valid_slot = None

        pw_full = None
        sp = None
        pw_sum: float | None = None
        if pw is not None:
            if pw.numel() != hidden_states.shape[0]:
                raise RuntimeError(f"OnlineExpertTap: {hidden_states.shape[0]} tokens, {pw.numel()} position weights")
            pw_full = pw.to(device=self.dev, dtype=torch.float32)
            pw_use = pw_full[vm_dev] if vm_dev is not None else pw_full
            if not is_topup:
                pw_sum = float(pw_use.double().sum().item())
                self.Wsum = (self.Wsum or 0.0) + pw_sum
            sp = pw_use.sqrt()[:, None]

        if not is_topup:
            self.N += int(hs_use.shape[0])
            _gram_add_fp64_(self.Hall, hs_use if sp is None else (hs_use.float() * sp))

        n_prev = list(self._n_cpu) if (not is_topup and self.ad_cap > 0) else None

        if valid_slot is not None:
            # Dispatch already knows the slot count, so expanding the expert IDs
            # does not need to read the sum of the device counts back to the host.
            exp_ids = torch.repeat_interleave(
                torch.arange(self.E, device=self.dev, dtype=torch.long), counts_t, output_size=tok.numel(),
            )[valid_slot]
            x_routed = x_routed[valid_slot]
            h_routed = h_routed[valid_slot]
            wts = wts[valid_slot]
            if pw_full is not None:
                tok = tok[valid_slot]
            counts_valid_t = torch.bincount(exp_ids, minlength=self.E)[: self.E]
        else:
            counts_valid_t = counts_t

        w_all = wts.float()
        if pw_full is not None:
            w_all = w_all * pw_full[tok]
        sw_all = w_all.sqrt()[:, None]
        n_valid_cpu = counts_valid_t.cpu()
        counts_list = n_valid_cpu.tolist()

        tm_dev = None
        if topup_mask is not None:
            tm_cpu = topup_mask.detach().cpu().to(dtype=torch.bool).reshape(-1)
            if tm_cpu.numel() != self.E:
                raise RuntimeError(f"OnlineExpertTap: topup_mask len {tm_cpu.numel()} != E {self.E}")
            tm_list = tm_cpu.tolist()
            n_eff_cpu = n_valid_cpu * tm_cpu.to(dtype=torch.long)
            tm_dev = tm_cpu.to(device=self.dev)
            if any(c_eff and keep for c_eff, keep in zip(counts_list, tm_list, strict=True)):
                self.n.add_(counts_valid_t * tm_dev.to(dtype=counts_valid_t.dtype))
                for e_i, (c_eff, keep) in enumerate(zip(counts_list, tm_list, strict=True)):
                    if c_eff and keep:
                        self._n_cpu[e_i] += int(c_eff)
        else:
            tm_list = None
            n_eff_cpu = n_valid_cpu
            self.n.add_(counts_valid_t)
            for e_i, c_eff in enumerate(counts_list):
                if c_eff:
                    self._n_cpu[e_i] += int(c_eff)

        # Deterministic per-expert routing weight sum in FP64 (zero CUDA atomicAdd, zero extra GPU->CPU sync).
        if w_all.numel() > 0:
            gsum_delta = _segmented_sum_f64(
                w_all, counts_valid_t, counts_list, mask_t=tm_dev, mask_list=tm_list
            )
            self.gsum.add_(gsum_delta)

        r_buf, rd_buf = self._r_buf, self._rd_buf
        shares = self._shares
        total_routed = int(sw_all.shape[0])
        if total_routed > 0:
            active_rows = (
                sum(c_eff for c_eff, keep in zip(counts_list, tm_list, strict=True) if keep)
                if tm_list is not None
                else total_routed
            )
            if active_rows > 0:
                self.fired.note_sorted(h_routed, counts_valid_t, routed=not is_topup, expert_mask=tm_dev)
                if tm_list is not None and active_rows * 2 < total_routed:
                    # Sparse top-up: only scale the few active cold experts.
                    s0 = 0
                    for e in range(self.E):
                        c_eff = int(counts_list[e])
                        if c_eff == 0:
                            continue
                        s1 = s0 + c_eff
                        if tm_list[e]:
                            sw_e = sw_all[s0:s1]
                            xr = x_routed[s0:s1].float() * sw_e
                            if shares is not None and not is_topup:
                                shares.note(e, h_routed[s0:s1])
                            hr = h_routed[s0:s1].float() * sw_e
                            if r_buf is not None:
                                r_buf.add(e, xr, self.R)
                            else:
                                _gram_add_fp64_(self.R[e], xr)
                            if rd_buf is not None:
                                rd_buf.add(e, hr, self.Rd)
                            else:
                                _gram_add_fp64_(self.Rd[e], hr)
                        s0 = s1
                else:
                    # Vectorized slab-chunked cast+scale (<= 256 MiB temp VRAM, eliminates 2*E tiny kernel launches).
                    row_bytes = max(1, (self.D + self.I) * 4)
                    slab_rows = max(256, (256 << 20) // row_bytes)
                    e_cur = 0
                    s0 = 0
                    while e_cur < self.E:
                        # Group consecutive experts up to slab_rows.
                        sl_e0 = e_cur
                        sl_s0 = s0
                        sl_rows = 0
                        while e_cur < self.E:
                            c_eff = int(counts_list[e_cur])
                            if sl_rows > 0 and sl_rows + c_eff > slab_rows:
                                break
                            sl_rows += c_eff
                            s0 += c_eff
                            e_cur += 1
                        if sl_rows == 0:
                            continue
                        sl_s1 = sl_s0 + sl_rows
                        sw_sl = sw_all[sl_s0:sl_s1]
                        xr_sl = x_routed[sl_s0:sl_s1].float()
                        xr_sl = xr_sl.mul_(sw_sl) if x_routed.dtype != torch.float32 else (xr_sl * sw_sl)
                        hr_sl = h_routed[sl_s0:sl_s1].float()
                        hr_sl = hr_sl.mul_(sw_sl) if h_routed.dtype != torch.float32 else (hr_sl * sw_sl)
                        loc = 0
                        for e in range(sl_e0, e_cur):
                            c_eff = int(counts_list[e])
                            if c_eff == 0:
                                continue
                            loc1 = loc + c_eff
                            if tm_list is None or tm_list[e]:
                                xr_e = xr_sl[loc:loc1]
                                hr_e = hr_sl[loc:loc1]
                                if shares is not None and not is_topup:
                                    shares.note(e, h_routed[sl_s0 + loc:sl_s0 + loc1])
                                if r_buf is not None:
                                    # Detach buffered slice from whole-slab storage so BufferedGramAccum never pins slabs.
                                    r_buf.add(e, xr_e.clone() if (c_eff < r_buf.flush_rows and xr_e.is_cuda) else xr_e, self.R)
                                else:
                                    _gram_add_fp64_(self.R[e], xr_e)
                                if rd_buf is not None:
                                    rd_buf.add(e, hr_e.clone() if (c_eff < rd_buf.flush_rows and hr_e.is_cuda) else hr_e, self.Rd)
                                else:
                                    _gram_add_fp64_(self.Rd[e], hr_e)
                            loc = loc1
                        del xr_sl, hr_sl

        if not is_topup:
            active_ids = (
                [e for e in range(self.E) if n_prev[e] < self.ad_cap]
                if (self.ad_cap > 0 and n_prev is not None)
                else None
            )
            self._accum_ad(hs_use, sp=sp, active_ids=active_ids, pw_sum=pw_sum)
        return n_eff_cpu

    @torch.no_grad()
    def feed_fallback(
        self,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        pw: torch.Tensor | None = None,
        topup_mask: torch.Tensor | None = None,
        topup_only: bool = False,
    ) -> torch.Tensor:
        """Fallback online accumulation when ``ex.forward`` bypassed ``dispatch_grouped_experts``."""
        from fitq.convert.capture import down_input

        is_topup = bool(topup_only) or (topup_mask is not None)
        if x.shape[0] == 0:
            return torch.zeros(self.E, dtype=torch.long)
        if not is_topup and (pw is None) != (self.Wsum is None) and self.N:
            raise RuntimeError("OnlineExpertTap: calls with and without position weights mixed")
        pw_dev = None
        sp = None
        pw_sum: float | None = None
        if pw is not None:
            pw_dev = pw.to(device=self.dev, dtype=torch.float32)
            if not is_topup:
                pw_sum = float(pw_dev.double().sum().item())
                self.Wsum = (self.Wsum or 0.0) + pw_sum
            sp = pw_dev.sqrt()[:, None]
        if not is_topup:
            self.N += int(x.shape[0])
            _gram_add_fp64_(self.Hall, x if sp is None else (x.float() * sp))
        n_prev = list(self._n_cpu) if (not is_topup and self.ad_cap > 0) else None
        want_ad_flags = (
            [n_prev[e] < self.ad_cap for e in range(self.E)]
            if n_prev is not None
            else None
        )
        n_tok_x = int(x.shape[0])
        K = int(top_k_index.shape[1])
        flat = top_k_index.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts_t = torch.bincount(flat, minlength=self.E)[: self.E].cpu()
        counts = counts_t.tolist()
        tm_list = None
        if topup_mask is not None:
            tm_cpu = topup_mask.detach().cpu().to(dtype=torch.bool).reshape(-1)
            if tm_cpu.numel() != self.E:
                raise RuntimeError(f"OnlineExpertTap: topup_mask len {tm_cpu.numel()} != E {self.E}")
            tm_list = tm_cpu.tolist()
            n_eff_cpu = counts_t * tm_cpu.to(dtype=torch.long)
        else:
            n_eff_cpu = counts_t
        tok_all = torch.div(order, K, rounding_mode="floor")
        w_all = top_k_weights.reshape(-1)[order].float()
        offs = [0] * (self.E + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs[e + 1] = acc
        r_buf, rd_buf, ad_buf = self._r_buf, self._rd_buf, self._ad_buf
        shares = self._shares
        g_step = down_group_size(int(x.shape[0]), int(self.ex.gate_up_proj.shape[1]), self.E) if (self._can_batch_dn and self.E >= 2 and not is_topup) else 1
        for b0 in range(0, self.E, g_step):
            b1 = min(self.E, b0 + g_step)
            all_want_ad = want_ad_flags is None or all(want_ad_flags[e] for e in range(b0, b1))
            a_grp = batched_down_inputs(self.ex, x, self.ex.gate_up_proj[b0:b1]) if (g_step > 1 and (b1 - b0) >= 2 and all_want_ad) else None
            for k_loc, e in enumerate(range(b0, b1)):
                c = int(counts[e])
                want_e = (tm_list is None) or bool(tm_list[e])
                tk = sw = None
                if c and want_e:
                    s0 = offs[e]
                    tk = tok_all[s0 : s0 + c]
                    w = w_all[s0 : s0 + c] if pw_dev is None else (w_all[s0 : s0 + c] * pw_dev[tk])
                    sw = w.sqrt()[:, None]
                    xr = x[tk].float() * sw
                    if r_buf is not None:
                        r_buf.add(e, xr, self.R)
                    else:
                        _gram_add_fp64_(self.R[e], xr)
                    self.gsum[e] += w.sum().double()
                    self.n[e] += c
                    self._n_cpu[e] += c
                if not is_topup:
                    want_ad_e = want_ad_flags is None or want_ad_flags[e]
                    if want_ad_e:
                        a = a_grp[k_loc] if a_grp is not None else down_input(self.ex, x, e)
                        a_in = a if sp is None else (a.float() * sp)
                        if ad_buf is not None:
                            ad_buf.add(e, a_in, self.Ad)
                        else:
                            _gram_add_fp64_(self.Ad[e], a_in)
                        self.ad_tok[e] += n_tok_x
                        if pw_sum is not None:
                            if self.ad_wsum is None:
                                self.ad_wsum = torch.zeros(self.E, dtype=torch.float64)
                            self.ad_wsum[e] += pw_sum
                        if c:
                            a_routed = a[tk]
                            self.fired.note(e, a_routed)
                            if shares is not None:
                                shares.note(e, a_routed)
                            ar = a_routed.float() * sw
                            if rd_buf is not None:
                                rd_buf.add(e, ar, self.Rd)
                            else:
                                _gram_add_fp64_(self.Rd[e], ar)
                    elif c:
                        a_routed = down_input(self.ex, x[tk], e)
                        self.fired.note(e, a_routed)
                        if shares is not None:
                            shares.note(e, a_routed)
                        ar = a_routed.float() * sw
                        if rd_buf is not None:
                            rd_buf.add(e, ar, self.Rd)
                        else:
                            _gram_add_fp64_(self.Rd[e], ar)
                elif c and want_e:
                    a_routed = down_input(self.ex, x[tk], e)
                    self.fired.note(e, a_routed, routed=False)
                    ar = a_routed.float() * sw
                    if rd_buf is not None:
                        rd_buf.add(e, ar, self.Rd)
                    else:
                        _gram_add_fp64_(self.Rd[e], ar)
            del a_grp
        return n_eff_cpu

    def flush(self) -> None:
        if self._r_buf is not None:
            self._r_buf.flush_all(self.R)
        if self._rd_buf is not None:
            self._rd_buf.flush_all(self.Rd)
        if self._ad_buf is not None:
            self._ad_buf.flush_all(self.Ad)

    def reset_accum(self) -> None:
        """Zero FP64 GPU accumulators in place so the same VRAM allocation serves the next capture phase."""
        self.flush()
        self.Hall.zero_()
        self.R.zero_()
        self.Rd.zero_()
        self.Ad.zero_()
        self.gsum.zero_()
        self.n.zero_()
        self.ad_tok.zero_()
        self.ad_wsum = None
        self._n_cpu = [0] * self.E
        self.N = 0
        self.Wsum = None
        self.fired = expert_fired.FiredAccum(self.E, self.I, self.D)
        if self._shares is not None:
            self._shares.reset()

    def release_gpu(self) -> None:
        """Release all GPU accumulator buffers immediately."""
        self._r_buf = None
        self._rd_buf = None
        self._ad_buf = None
        self.Hall = None
        self.R = None
        self.Rd = None
        self.Ad = None
        self.gsum = None
        self.n = None

    def _ad_scale_div_gpu(self) -> torch.Tensor | None:
        if self.ad_cap <= 0:
            return None
        if self.Wsum is None:
            return self.ad_tok.to(device=self.dev, dtype=torch.float64).clamp_min(1.0).view(-1, 1, 1)
        ws = self.ad_wsum if self.ad_wsum is not None else torch.full((self.E,), float(self.Wsum), dtype=torch.float64)
        return ws.to(device=self.dev, dtype=torch.float64).clamp_min(1e-30).view(-1, 1, 1)

    def _pack_to_flat_host(
        self,
        dst_flat: torch.Tensor,
        *,
        scale_div: float | None = None,
        ad_scale_div: torch.Tensor | None = None,
        add_inplace: bool = False,
    ) -> None:
        """Pack GPU FP64 ``(Hall, R, Rd, Ad)`` into flat host/mmap ``dst_flat`` with double-buffered pinned D2H."""
        self.flush()
        dst_dtype = dst_flat.dtype
        h_v, r_v, rd_v, ad_v = _slice_triu_views(dst_flat, self.E, self.D, self.I)
        nd, ni, _ = _triu_layout(self.E, self.D, self.I)
        es = 4 if dst_dtype == torch.float32 else 8
        # 64 MiB chunks let GPU pack + PCIe D2H overlap cleanly with CPU copy into /dev/shm.
        chunk_d = max(1, min(self.E, (64 << 20) // max(1, nd * es)))
        chunk_i = max(1, min(self.E, (64 << 20) // max(1, ni * es)))
        use_pin = bool(self.dev.type == "cuda" and not getattr(torch.version, "hip", None))
        pin_elems = max(nd, chunk_d * nd, chunk_i * ni)
        if not use_pin:
            def _write_sync(dst_t: torch.Tensor, gpu_src: torch.Tensor, div=None) -> None:
                pk_c = pack_sym_triu((gpu_src / div) if div is not None else gpu_src, dtype=dst_dtype).cpu()
                if add_inplace:
                    dst_t.add_(pk_c)
                else:
                    dst_t.copy_(pk_c)

            _write_sync(h_v, self.Hall, scale_div)
            for e0 in range(0, self.E, chunk_d):
                e1 = min(self.E, e0 + chunk_d)
                _write_sync(r_v[e0:e1], self.R[e0:e1], scale_div)
            for e0 in range(0, self.E, chunk_i):
                e1 = min(self.E, e0 + chunk_i)
                _write_sync(rd_v[e0:e1], self.Rd[e0:e1], scale_div)
                ad_div = ad_scale_div[e0:e1] if ad_scale_div is not None else scale_div
                _write_sync(ad_v[e0:e1], self.Ad[e0:e1], ad_div)
            return

        # Double-buffered async D2H: enqueue next GPU pack+copy while CPU copies the previous buffer to dst_flat.
        pin_bufs = [
            torch.empty(pin_elems, dtype=dst_dtype, pin_memory=True),
            torch.empty(pin_elems, dtype=dst_dtype, pin_memory=True),
        ]
        evts = [torch.cuda.Event(), torch.cuda.Event()]
        pending: tuple[int, torch.Tensor, torch.Tensor] | None = None
        slot = 0

        def _drain_pending() -> None:
            nonlocal pending
            if pending is None:
                return
            p_slot, p_dst, p_stage = pending
            evts[p_slot].synchronize()
            if add_inplace:
                p_dst.add_(p_stage)
            else:
                p_dst.copy_(p_stage)
            pending = None

        def _enqueue(dst_t: torch.Tensor, gpu_src: torch.Tensor, div=None) -> None:
            nonlocal pending, slot
            pk = pack_sym_triu((gpu_src / div) if div is not None else gpu_src, dtype=dst_dtype)
            n_el = pk.numel()
            cur = slot
            slot ^= 1
            stage = pin_bufs[cur][:n_el].view(pk.shape)
            stage.copy_(pk, non_blocking=True)
            evts[cur].record()
            # Drain previous slot while current D2H runs asynchronously over PCIe.
            _drain_pending()
            pending = (cur, dst_t, stage)

        _enqueue(h_v, self.Hall, scale_div)
        for e0 in range(0, self.E, chunk_d):
            e1 = min(self.E, e0 + chunk_d)
            _enqueue(r_v[e0:e1], self.R[e0:e1], scale_div)
        for e0 in range(0, self.E, chunk_i):
            e1 = min(self.E, e0 + chunk_i)
            _enqueue(rd_v[e0:e1], self.Rd[e0:e1], scale_div)
            ad_div = ad_scale_div[e0:e1] if ad_scale_div is not None else scale_div
            _enqueue(ad_v[e0:e1], self.Ad[e0:e1], ad_div)
        _drain_pending()
        del pin_bufs

    def _pack_to_flat_gpu(self, scale_div: float, *, ad_scale_div: torch.Tensor | None = None) -> torch.Tensor:
        """Pack GPU FP64 ``(Hall, R, Rd, Ad)`` directly into GPU FP32 packed-triu (~35 ms, zero PCIe)."""
        self.flush()
        _, _, tot_elems = _triu_layout(self.E, self.D, self.I)
        flat_gpu = torch.empty(tot_elems, dtype=torch.float32, device=self.dev)
        h_v, r_v, rd_v, ad_v = _slice_triu_views(flat_gpu, self.E, self.D, self.I)
        h_v.copy_(pack_sym_triu(self.Hall / scale_div, dtype=torch.float32))
        chunk_d = max(1, min(self.E, (256 << 20) // max(1, (self.D * (self.D + 1) // 2) * 8)))
        for e0 in range(0, self.E, chunk_d):
            e1 = min(self.E, e0 + chunk_d)
            r_v[e0:e1].copy_(pack_sym_triu(self.R[e0:e1] / scale_div, dtype=torch.float32))
        chunk_i = max(1, min(self.E, (256 << 20) // max(1, (self.I * (self.I + 1) // 2) * 8)))
        for e0 in range(0, self.E, chunk_i):
            e1 = min(self.E, e0 + chunk_i)
            rd_v[e0:e1].copy_(pack_sym_triu(self.Rd[e0:e1] / scale_div, dtype=torch.float32))
            ad_div = ad_scale_div[e0:e1] if ad_scale_div is not None else scale_div
            ad_v[e0:e1].copy_(pack_sym_triu(self.Ad[e0:e1] / ad_div, dtype=torch.float32))
        return flat_gpu

    def pack_stripe_to_host(
        self,
        dst_slice: torch.Tensor,
        stripe_items: list[tuple[str, int, int, int, int]],
        *,
        add_inplace: bool = False,
    ) -> None:
        """Pack matrix-aligned ``stripe_items`` from GPU accumulators into ``dst_slice`` (host/mmap)."""
        dst_dtype = dst_slice.dtype
        nd, ni, _ = _triu_layout(self.E, self.D, self.I)
        es = 4 if dst_dtype == torch.float32 else 8
        chunk_d = max(1, (64 << 20) // max(1, nd * es))
        chunk_i = max(1, (64 << 20) // max(1, ni * es))
        use_pin = bool(self.dev.type == "cuda" and not getattr(torch.version, "hip", None))

        def _write_sync(dst_t: torch.Tensor, gpu_src: torch.Tensor) -> None:
            pk_c = pack_sym_triu(gpu_src, dtype=dst_dtype).cpu()
            if add_inplace:
                dst_t.add_(pk_c)
            else:
                dst_t.copy_(pk_c)

        if not use_pin:
            for sec, e0, e1, la, lb in stripe_items:
                if sec == "Hall":
                    _write_sync(dst_slice[la:lb], self.Hall)
                elif sec == "R":
                    v = dst_slice[la:lb].view(e1 - e0, nd)
                    for k0 in range(0, e1 - e0, chunk_d):
                        k1 = min(e1 - e0, k0 + chunk_d)
                        _write_sync(v[k0:k1], self.R[e0 + k0 : e0 + k1])
                elif sec == "Rd":
                    v = dst_slice[la:lb].view(e1 - e0, ni)
                    for k0 in range(0, e1 - e0, chunk_i):
                        k1 = min(e1 - e0, k0 + chunk_i)
                        _write_sync(v[k0:k1], self.Rd[e0 + k0 : e0 + k1])
                elif sec == "Ad":
                    v = dst_slice[la:lb].view(e1 - e0, ni)
                    for k0 in range(0, e1 - e0, chunk_i):
                        k1 = min(e1 - e0, k0 + chunk_i)
                        _write_sync(v[k0:k1], self.Ad[e0 + k0 : e0 + k1])
            return

        pin_elems = max(nd, min(self.E, chunk_d) * nd, min(self.E, chunk_i) * ni)
        pin_bufs = [
            torch.empty(pin_elems, dtype=dst_dtype, pin_memory=True),
            torch.empty(pin_elems, dtype=dst_dtype, pin_memory=True),
        ]
        evts = [torch.cuda.Event(), torch.cuda.Event()]
        pending: tuple[int, torch.Tensor, torch.Tensor] | None = None
        slot = 0

        def _drain() -> None:
            nonlocal pending
            if pending is None:
                return
            p_slot, p_dst, p_stage = pending
            evts[p_slot].synchronize()
            if add_inplace:
                p_dst.add_(p_stage)
            else:
                p_dst.copy_(p_stage)
            pending = None

        def _enqueue(dst_t: torch.Tensor, gpu_src: torch.Tensor) -> None:
            nonlocal pending, slot
            pk = pack_sym_triu(gpu_src, dtype=dst_dtype)
            n_el = pk.numel()
            cur = slot
            slot ^= 1
            stage = pin_bufs[cur][:n_el].view(pk.shape)
            stage.copy_(pk, non_blocking=True)
            evts[cur].record()
            _drain()
            pending = (cur, dst_t, stage)

        for sec, e0, e1, la, lb in stripe_items:
            if sec == "Hall":
                _enqueue(dst_slice[la:lb], self.Hall)
            elif sec == "R":
                v = dst_slice[la:lb].view(e1 - e0, nd)
                for k0 in range(0, e1 - e0, chunk_d):
                    k1 = min(e1 - e0, k0 + chunk_d)
                    _enqueue(v[k0:k1], self.R[e0 + k0 : e0 + k1])
            elif sec == "Rd":
                v = dst_slice[la:lb].view(e1 - e0, ni)
                for k0 in range(0, e1 - e0, chunk_i):
                    k1 = min(e1 - e0, k0 + chunk_i)
                    _enqueue(v[k0:k1], self.Rd[e0 + k0 : e0 + k1])
            elif sec == "Ad":
                v = dst_slice[la:lb].view(e1 - e0, ni)
                for k0 in range(0, e1 - e0, chunk_i):
                    k1 = min(e1 - e0, k0 + chunk_i)
                    _enqueue(v[k0:k1], self.Ad[e0 + k0 : e0 + k1])
        _drain()
        del pin_bufs

    def write_packed_sparse_bin(
        self,
        bin_path: Path,
        sparse_ids: Sequence[int],
        *,
        dtype: torch.dtype = torch.float32,
        mm: torch.Tensor | None = None,
    ) -> dict:
        """Flush and pack ONLY ``R[sparse_ids]`` and ``Rd[sparse_ids]`` (no Hall/Ad/warm experts) for sparse pool_gram."""
        self.flush()
        ids_sorted = sorted({int(e) for e in sparse_ids})
        if any(e < 0 or e >= self.E for e in ids_sorted):
            raise ValueError(f"write_packed_sparse_bin: expert id out of range 0..{self.E - 1}")
        K = len(ids_sorted)
        nd, ni, _ = _triu_layout(self.E, self.D, self.I)
        tot_elems = K * (nd + ni)
        if tot_elems == 0:
            bin_path.parent.mkdir(parents=True, exist_ok=True)
            bin_path.write_bytes(b"")
        else:
            if mm is None:
                mm = _mmap_triu_bin(bin_path, tot_elems, dtype, shared=True, create_zero=False)
            r_v = mm[: K * nd].view(K, nd)
            rd_v = mm[K * nd :].view(K, ni)
            es = 4 if dtype == torch.float32 else 8
            chunk_d = max(1, min(K, (64 << 20) // max(1, nd * es)))
            chunk_i = max(1, min(K, (64 << 20) // max(1, ni * es)))
            idx_dev = torch.tensor(ids_sorted, dtype=torch.long, device=self.dev)
            for k0 in range(0, K, chunk_d):
                k1 = min(K, k0 + chunk_d)
                r_v[k0:k1].copy_(pack_sym_triu(self.R.index_select(0, idx_dev[k0:k1]), dtype=dtype).cpu())
            for k0 in range(0, K, chunk_i):
                k1 = min(K, k0 + chunk_i)
                rd_v[k0:k1].copy_(pack_sym_triu(self.Rd.index_select(0, idx_dev[k0:k1]), dtype=dtype).cpu())
            del mm
        return {
            "bin": str(bin_path),
            "E": self.E,
            "D": self.D,
            "I": self.I,
            "dtype": "float32" if dtype == torch.float32 else "float64",
            "N": int(self.N),
            "Wsum": self.Wsum,
            "gsum": self.gsum.detach().cpu().clone(),
            "n": self.n.detach().cpu().clone(),
            "sparse": True,
            "sparse_ids": ids_sorted,
            "sparse_elems": tot_elems,
        }

    def write_packed_bin(
        self, bin_path: Path, *, dtype: torch.dtype = torch.float32, mm: torch.Tensor | None = None
    ) -> dict:
        """Flush and write raw packed-triu sums (default FP32 for 2x lower I/O & shm) to ``bin_path``."""
        self.flush()
        _, _, tot_elems = _triu_layout(self.E, self.D, self.I)
        if mm is None:
            mm = _mmap_triu_bin(bin_path, tot_elems, dtype, shared=True, create_zero=False)
        self._pack_to_flat_host(mm, scale_div=None, add_inplace=False)
        del mm
        meta = {
            "bin": str(bin_path),
            "E": self.E,
            "D": self.D,
            "I": self.I,
            "dtype": "float32" if dtype == torch.float32 else "float64",
            "N": int(self.N),
            "Wsum": self.Wsum,
            "gsum": self.gsum.detach().cpu().clone(),
            "n": self.n.detach().cpu().clone(),
        }
        if self.ad_cap > 0:
            meta["ad_tok"] = self.ad_tok.detach().cpu().clone()
            if self.ad_wsum is not None:
                meta["ad_wsum"] = self.ad_wsum.detach().cpu().clone()
        return meta

    def write_packed_f64_bin(self, bin_path: Path) -> dict:
        """Flush and write raw packed-triu FP64 sums to ``bin_path``; return lightweight CPU metadata."""
        return self.write_packed_bin(bin_path, dtype=torch.float64)

    def to_precomputed(self, *, n_calls: int, spill_dir: Path | None = None) -> "PrecomputedExpertGrams":
        """Finalize online FP64 accumulators into packed-triu FP32 ``PrecomputedExpertGrams`` and free GPU FP64."""
        self.flush()
        denom = float(max(self.N, 1)) if self.Wsum is None else float(self.Wsum)
        ad_scale_div = self._ad_scale_div_gpu()
        _, _, tot_elems = _triu_layout(self.E, self.D, self.I)
        gbar_cpu = (self.gsum / denom).float().cpu()
        n_cpu = self.n.detach().cpu().clone()
        ad_tok_cpu = self.ad_tok.detach().cpu().clone() if self.ad_cap > 0 else None
        ad_wsum_cpu = (
            self.ad_wsum.detach().cpu().clone()
            if (self.ad_cap > 0 and self.ad_wsum is not None)
            else None
        )
        N_tot = int(self.N)
        Wsum_tot = self.Wsum
        E, D, I = self.E, self.D, self.I
        shares_state = self._shares.state() if self._shares is not None else None
        self._shares = None
        # Keep packed-triu FP32 (~2.26 GiB on Qwen4) resident on GPU when ample VRAM headroom exists
        # so 1-GPU round_experts unpacks GPU->GPU in ~3 ms with zero PCIe roundtrip.
        flat_gpu = None
        flat_cpu = None
        if self.dev.type == "cuda" and _cuda_avail_vram_bytes(self.dev) >= tot_elems * 4 + (18 << 30):
            flat_gpu = self._pack_to_flat_gpu(denom, ad_scale_div=ad_scale_div)
        else:
            flat_cpu = torch.empty(tot_elems, dtype=torch.float32)
            self._pack_to_flat_host(flat_cpu, scale_div=denom, ad_scale_div=ad_scale_div, add_inplace=False)
        self.release_gpu()
        return PrecomputedExpertGrams(
            E=E,
            D=D,
            I=I,
            N=N_tot,
            Wsum=Wsum_tot,
            gvec=gbar_cpu,
            n=n_cpu,
            n_calls=int(n_calls),
            finalized_f32=True,
            flat_cpu=flat_cpu,
            flat_gpu=flat_gpu,
            spill_dir=spill_dir,
            ad_tok=ad_tok_cpu,
            ad_wsum=ad_wsum_cpu,
            fired=self.fired.state(),
            shares=shares_state,
        )


class PrecomputedExpertGrams:
    """Drop-in ``rec_calls`` replacement carrying precomputed packed-triu expert Grams (plus optional boundary tail).

    Supports two modes:
    1. ``finalized_f32=True`` (no boundary ``tail_calls``): ``extract_subset(ids, dev)`` slices ONLY the
       requested experts from GPU/mmap/RAM and unpacks symmetric FP32 tensors directly on GPU (0 tap passes!).
    2. ``finalized_f32=False`` (N-GPU boundary slice with ``tail_calls``): stores exact FP64 sums so
       ``load_into_tap(tap)`` initializes ``ExpertTap`` in exact FP64 before feeding only the tiny boundary tail.
    """

    def __init__(
        self,
        *,
        E: int,
        D: int,
        I: int,
        N: int,
        Wsum: float | None,
        gvec: torch.Tensor,
        n: torch.Tensor,
        n_calls: int,
        finalized_f32: bool,
        flat_cpu: torch.Tensor | None = None,
        flat_gpu: torch.Tensor | None = None,
        bin_path: Path | None = None,
        spill_dir: Path | None = None,
        shm_dir: Path | None = None,
        tail_calls=None,
        topup_quota: int | None = None,
        ad_tok: torch.Tensor | None = None,
        ad_wsum: torch.Tensor | None = None,
        fired: dict | None = None,
        shares: dict | None = None,
    ):
        self.E, self.D, self.I = int(E), int(D), int(I)
        self.fired = fired   # whole-layer expert_fired.FiredAccum.state() measured with the sums (None: without)
        # whole-layer output shares measured with the sums when a sink asked for them (clean_dead_shares.ShareAccum
        # .state()), and the sink that takes them when a subset is extracted
        self.shares = shares
        self.share_sink = None
        self.N = int(N)
        self.Wsum = None if Wsum is None else float(Wsum)
        self.gvec = gvec.detach().cpu()   # gbar (f32) when finalized_f32 else gsum (f64)
        self.n = n.detach().cpu().to(dtype=torch.long)
        self.ad_tok = ad_tok.detach().cpu().to(dtype=torch.long) if ad_tok is not None else None
        self.ad_wsum = ad_wsum.detach().cpu().to(dtype=torch.float64) if ad_wsum is not None else None
        self.n_calls = int(n_calls)
        self.finalized_f32 = bool(finalized_f32)
        self._flat_cpu = flat_cpu
        self._flat_gpu = flat_gpu
        self.bin_path = Path(bin_path) if bin_path is not None else None
        self.spill_dir = Path(spill_dir) if spill_dir is not None else None
        self.shm_dir = Path(shm_dir) if shm_dir is not None else None
        self.tail_calls = tail_calls
        self.topup_quota = int(topup_quota) if topup_quota is not None else None

    def release_device_cache(self) -> None:
        """Release any GPU-resident packed-triu buffer (e.g. before the final rounding batch of a layer)."""
        self._flat_gpu = None

    @property
    def has_tail_calls(self) -> bool:
        return self.tail_calls is not None and len(self.tail_calls) > 0

    def __len__(self) -> int:
        return self.n_calls

    def flush(self, *, raise_on_error: bool = True) -> None:
        if self.tail_calls is not None and hasattr(self.tail_calls, "flush"):
            self.tail_calls.flush(raise_on_error=raise_on_error)

    @property
    def shards(self) -> list:
        _, _, tot_elems = _triu_layout(self.E, self.D, self.I)
        es = 4 if self.finalized_f32 else 8
        out = [{"file": (self.bin_path.name if self.bin_path is not None else "etap_gram.bin"), "bytes": tot_elems * es}]
        if self.tail_calls is not None and hasattr(self.tail_calls, "shards"):
            out.extend(self.tail_calls.shards)
        return out

    def _open_flat(self) -> torch.Tensor:
        if self._flat_gpu is not None:
            return self._flat_gpu
        if self._flat_cpu is not None:
            return self._flat_cpu
        if self.bin_path is None or not self.bin_path.is_file():
            raise FileNotFoundError(f"PrecomputedExpertGrams: missing binary {self.bin_path}")
        _, _, tot_elems = _triu_layout(self.E, self.D, self.I)
        dt = torch.float32 if self.finalized_f32 else torch.float64
        return _mmap_triu_bin(self.bin_path, tot_elems, dt, shared=False, create_zero=False)

    @torch.no_grad()
    def extract_subset(self, ids: list[int], device, *, cached_hall: torch.Tensor | None = None) -> dict:
        """Materialize ``ExpertTap.result()`` dict for ``ids`` directly on ``device`` (zero call streaming)."""
        if self.has_tail_calls:
            raise RuntimeError("PrecomputedExpertGrams.extract_subset called when boundary tail_calls exist")
        dev = torch.device(device)
        flat = self._open_flat()
        h_v, r_v, rd_v, ad_v = _slice_triu_views(flat, self.E, self.D, self.I)
        idx_t = torch.tensor(ids, dtype=torch.long, device=flat.device)
        idx_cpu = torch.tensor(ids, dtype=torch.long)
        if self.finalized_f32:
            hall = cached_hall if cached_hall is not None else unpack_sym_triu(h_v, self.D, device=dev, dtype=torch.float32)
            R = unpack_sym_triu(r_v[idx_t], self.D, device=dev, dtype=torch.float32)
            Rd = unpack_sym_triu(rd_v[idx_t], self.I, device=dev, dtype=torch.float32)
            Ad = unpack_sym_triu(ad_v[idx_t], self.I, device=dev, dtype=torch.float32)
            gbar = self.gvec[idx_cpu].to(device=dev, dtype=torch.float32)
        else:
            denom = float(max(self.N, 1)) if self.Wsum is None else float(self.Wsum)
            hall = cached_hall if cached_hall is not None else (unpack_sym_triu(h_v, self.D, device=dev, dtype=torch.float64).div_(denom).float())
            R = unpack_sym_triu(r_v[idx_t], self.D, device=dev, dtype=torch.float64).div_(denom).float()
            Rd = unpack_sym_triu(rd_v[idx_t], self.I, device=dev, dtype=torch.float64).div_(denom).float()
            if self.Wsum is not None and self.ad_wsum is not None:
                ad_div = self.ad_wsum[idx_cpu].to(device=dev, dtype=torch.float64).clamp_min(1e-30).view(-1, 1, 1)
                Ad = unpack_sym_triu(ad_v[idx_t], self.I, device=dev, dtype=torch.float64).div_(ad_div).float()
            elif self.ad_tok is not None:
                ad_div = self.ad_tok[idx_cpu].to(device=dev, dtype=torch.float64).clamp_min(1.0).view(-1, 1, 1)
                Ad = unpack_sym_triu(ad_v[idx_t], self.I, device=dev, dtype=torch.float64).div_(ad_div).float()
            else:
                Ad = unpack_sym_triu(ad_v[idx_t], self.I, device=dev, dtype=torch.float64).div_(denom).float()
            gbar = (self.gvec[idx_cpu].to(device=dev, dtype=torch.float64) / denom).float()
        if self.share_sink is not None:
            if self.shares is None:
                self.share_sink.no_shares("precomputed expert sums")
            _cds.check_state(self.shares, (self.E, self.I), what="precomputed expert sums")
            self.share_sink.deposit(ids, _cds.select_state(self.shares, ids))
        return {
            "Hall": hall,
            "R": R,
            "Rd": Rd,
            "Ad": Ad,
            "gbar": gbar,
            "n": self.n[idx_cpu].clone(),
            "ntok": int(self.N),
            "experts": [int(e) for e in ids],
        }

    @torch.no_grad()
    def load_into_tap(self, tap) -> None:
        """Restore exact FP64 sums for ``tap.ids`` into a fresh ``ExpertTap`` before feeding ``tail_calls``."""
        if self.finalized_f32:
            raise RuntimeError("PrecomputedExpertGrams.load_into_tap requires FP64 sums (finalized_f32=False)")
        flat = self._open_flat()
        h_v, r_v, rd_v, ad_v = _slice_triu_views(flat, self.E, self.D, self.I)
        idx_t = torch.tensor(tap.ids, dtype=torch.long, device=flat.device)
        idx_cpu = torch.tensor(tap.ids, dtype=torch.long)
        tap.R.copy_(unpack_sym_triu(r_v[idx_t], self.D, device=tap.dev, dtype=torch.float64))
        tap.Rd.copy_(unpack_sym_triu(rd_v[idx_t], self.I, device=tap.dev, dtype=torch.float64))
        tap.Ad.copy_(unpack_sym_triu(ad_v[idx_t], self.I, device=tap.dev, dtype=torch.float64))
        tap.gsum.copy_(self.gvec[idx_cpu].to(device=tap.dev, dtype=torch.float64))
        tap.n.copy_(self.n[idx_cpu].to(device=tap.dev, dtype=torch.long))
        if hasattr(tap, "app_n"):
            tap.app_n.copy_(tap.n)
        if self.ad_tok is not None and hasattr(tap, "ad_tok"):
            tap.ad_tok.copy_(self.ad_tok[idx_cpu])
            tap._has_ad_counts = True
        elif hasattr(tap, "ad_tok") and getattr(tap, "_has_ad_counts", False):
            tap.ad_tok.fill_(int(self.N))
            if self.Wsum is not None:
                tap.ad_wsum = torch.full((len(idx_cpu),), float(self.Wsum), dtype=torch.float64)
        if self.ad_wsum is not None and hasattr(tap, "ad_wsum"):
            tap.ad_wsum = self.ad_wsum[idx_cpu].clone()
            tap._has_ad_counts = True
        tap.N = int(self.N)
        tap.Wsum = self.Wsum
        if hasattr(tap, "fired"):
            tap.fired.load(expert_fired.rows(self.fired, tap.ids))
        if getattr(tap, "_shares", None) is not None:
            if self.shares is None:
                tap._share_sink.no_shares("precomputed expert sums")
            _cds.check_state(self.shares, (self.E, self.I), what="precomputed expert sums")
            tap._shares.load(_cds.select_state(self.shares, tap.ids), what="precomputed expert sums")
        if tap.Hall is not None:
            tap.Hall.copy_(unpack_sym_triu(h_v, self.D, device=tap.dev, dtype=torch.float64))

    def write_index(self, cp: Path) -> None:
        """Atomically persist packed-triu binary (preferring ``/dev/shm``) and tiny index ``cp``."""
        cp = Path(cp)
        _, _, tot_elems = _triu_layout(self.E, self.D, self.I)
        dt = torch.float32 if self.finalized_f32 else torch.float64
        es = 4 if self.finalized_f32 else 8
        if self.bin_path is None:
            tag = f"{cp.stem}_{os.getpid()}"
            store_dir, bp, in_shm, mm = open_etap_triu_bin(
                self.spill_dir or cp.parent, f"{cp.stem}.etap_gram.bin", tot_elems, dt, tag
            )
            src_flat = self._flat_gpu if self._flat_gpu is not None else self._flat_cpu
            if src_flat is not None and src_flat.is_cuda:
                chunk = 32 * 1024 * 1024
                use_pin = not getattr(torch.version, "hip", None)
                stage = torch.empty(min(tot_elems, chunk), dtype=dt, pin_memory=use_pin)
                for off in range(0, tot_elems, chunk):
                    n_c = min(chunk, tot_elems - off)
                    stage[:n_c].copy_(src_flat[off : off + n_c], non_blocking=False)
                    mm[off : off + n_c].copy_(stage[:n_c])
                del stage
            else:
                mm.copy_(src_flat)
            del mm
            from fitq.convert.runtime.workers import multi_host_enabled
            if multi_host_enabled():
                _atomic.fsync_file(bp)
            self.bin_path = bp
            self._flat_cpu = None
            self._flat_gpu = None
            if in_shm:
                self.shm_dir = store_dir
                if self.spill_dir is not None:
                    from fitq.convert.runtime.atomic import atomic_write_bytes

                    self.spill_dir.mkdir(parents=True, exist_ok=True)
                    atomic_write_bytes(self.spill_dir / _ETAP_SHM_LOC_NAME, str(store_dir).encode("utf-8"))
        elif self.shm_dir is not None and self.spill_dir is not None:
            from fitq.convert.runtime.atomic import atomic_write_bytes

            self.spill_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(self.spill_dir / _ETAP_SHM_LOC_NAME, str(self.shm_dir).encode("utf-8"))
        else:
            from fitq.convert.runtime.workers import multi_host_enabled
            if multi_host_enabled() and self.bin_path is not None and self.bin_path.is_file():
                _atomic.fsync_file(self.bin_path)

        tail_meta = None
        if self.has_tail_calls:
            tail_meta = {
                "dir": os.path.relpath(self.tail_calls.dir, cp.parent),
                "shards": list(self.tail_calls.shards),
            }
        idx = {
            "format": ONLINE_GRAM_FORMAT,
            "E": self.E,
            "D": self.D,
            "I": self.I,
            "N": self.N,
            "Wsum": self.Wsum,
            "gvec": self.gvec,
            "n": self.n,
            "calls": self.n_calls,
            "finalized_f32": self.finalized_f32,
            "bin": str(self.bin_path) if self.bin_path.is_absolute() else os.path.relpath(self.bin_path, cp.parent),
            "bin_abs": bool(self.bin_path.is_absolute()),
            "bin_bytes": tot_elems * es,
            "tail": tail_meta,
            **({"topup_quota": int(self.topup_quota)} if self.topup_quota is not None else {}),
            **({"ad_tok": self.ad_tok} if self.ad_tok is not None else {}),
            **({"ad_wsum": self.ad_wsum} if self.ad_wsum is not None else {}),
            **({"fired": self.fired} if self.fired is not None else {}),
            **({"shares": self.shares} if self.shares is not None else {}),
        }
        tmp = cp.with_name(f"{cp.name}.{tmp_tag()}.tmp")
        try:
            torch.save(idx, tmp)
            os.replace(tmp, cp)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        if self.shm_dir is not None:
            # Once indexed by durable cp, SIGINT/SIGTERM must not unlink shm_dir out from under a resumable layer;
            # drop_spill() cleans it up when the layer commits and collect_resumable_shm_paths() preserves it on resume.
            from fitq.convert.runtime.ux import unregister_shm_cleanup_path

            unregister_shm_cleanup_path(self.shm_dir)

    @classmethod
    def from_index(cls, idx: dict, cap_dir: Path) -> "PrecomputedExpertGrams":
        from fitq.convert.capture import SpilledCalls

        bp = Path(idx["bin"]) if idx.get("bin_abs") else (Path(cap_dir) / idx["bin"])
        if not bp.is_file() or bp.stat().st_size != int(idx["bin_bytes"]):
            raise FileNotFoundError(f"{bp}: missing or resized precomputed expert gram binary")
        tail_calls = None
        tail_meta = idx.get("tail")
        if tail_meta is not None:
            td = Path(cap_dir) / tail_meta["dir"]
            for s in tail_meta["shards"]:
                if (td / s["file"]).stat().st_size != s["bytes"]:
                    raise FileNotFoundError(f"{td / s['file']}: tail shard missing or resized")
            tail_calls = SpilledCalls(td, tail_meta["shards"])
        return cls(
            E=int(idx["E"]),
            D=int(idx["D"]),
            I=int(idx["I"]),
            N=int(idx["N"]),
            Wsum=idx.get("Wsum"),
            gvec=idx["gvec"],
            n=idx["n"],
            n_calls=int(idx["calls"]),
            finalized_f32=bool(idx["finalized_f32"]),
            bin_path=bp,
            tail_calls=tail_calls,
            topup_quota=idx.get("topup_quota"),
            ad_tok=idx.get("ad_tok"),
            ad_wsum=idx.get("ad_wsum"),
            fired=idx.get("fired"),
            shares=idx.get("shares"),
        )

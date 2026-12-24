# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Batched two-sided LDLQ wavefront execution for identical-shape lockstep jobs.

When ``len(jobs) >= 2`` in ``twosided._lockstep`` share identical ``(m, n, d, tr, ng=1, blk_size)``
and row-major rotated weights, packing them along a batch axis ``[T, B, ...]`` collapses per-job Python
loops and tiny per-expert GEMMs into single batched ``torch.bmm`` / ``copy_`` / ``add_`` kernels while
preserving exact inner matrix strides and 0-bit quantized parity with per-job ``_Job``.
"""
from __future__ import annotations

import os
import threading

import torch

_ENABLE_TRI_FINISH_BATCHED = True


def _cuda_twosided_ops(dev: torch.device):
    """Return compiled CUDA fused two-sided wavefront ops on sm_80+ when enabled, else None."""
    if dev.type != "cuda":
        return None
    if os.environ.get("FITQ_TWOSIDED_FUSED_CUDA", "1").strip().lower() in ("0", "off", "false"):
        return None
    try:
        from fitq.convert.runtime.build import cuda_fast_ops
        ext = cuda_fast_ops(dev)
    except Exception:
        return None
    if ext is None:
        return None
    for attr in (
        "twosided_step1_fg",
        "twosided_step2_wavefront",
        "twosided_step5_compute_e",
        "twosided_step5_feedback",
    ):
        if getattr(ext, attr, None) is None:
            return None
    return ext


def _job_uoa_is_cm(j) -> bool:
    """True when the job's UoA_all_rev inner layout is column-major ``(1, tr)``."""
    raw = getattr(j, "_Uo_raw", None)
    if raw is not None:
        # Col-major Uo (stride 0 == 1) permutes cleanly to row-major UoA (uoa_cm=False); row-major Uo -> uoa_cm=True.
        return not (raw.stride(0) == 1)
    return j.UoA_all_rev.stride(-2) == 1


def can_batch_twosided_jobs(jobs) -> bool:
    """True when ``jobs`` can execute via ``run_batched_lockstep``."""
    if not jobs:
        return False
    from fitq.convert.trellis import _TileTrellisQuantizer

    j0 = jobs[0]
    if not (
        j0.W.is_cuda
        and j0.ng == 1
        and j0.d == 16
        and j0.tr == 16
        and j0._w_row_major
        and type(j0.q).fit_group is _TileTrellisQuantizer.fit_group
    ):
        return False
    if len(jobs) == 1:
        return (
            j0.blk_size is None
            and j0.R <= 65535
            and j0.C <= 65535
            and _cuda_twosided_ops(j0.W.device) is not None
        )
    m, n, blk = j0.m, j0.n, j0.blk_size
    uoa_cm = None if blk is not None else _job_uoa_is_cm(j0)
    dev = j0.W.device
    for j in jobs[1:]:
        if not (
            j.W.device == dev
            and j.m == m
            and j.n == n
            and j.d == 16
            and j.tr == 16
            and j.ng == 1
            and j._w_row_major
            and j.blk_size == blk
            and type(j.q).fit_group is _TileTrellisQuantizer.fit_group
        ):
            return False
        if blk is None and _job_uoa_is_cm(j) != uoa_cm:
            return False
    return True


def _stack_preserve_inner_cm(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Stack ``[A, r, c]`` tensors to ``[A, B, r, c]`` preserving col-major inner stride ``(1, r)``."""
    B = len(tensors)
    A, r, c = tensors[0].shape
    buf = torch.empty((A, B, c, r), dtype=tensors[0].dtype, device=tensors[0].device).transpose(-1, -2)
    for b, t in enumerate(tensors):
        buf[:, b].copy_(t)
    return buf


class _InputWindow:
    """Mirror the last R shared columns so each descending wave is contiguous."""

    def __init__(self, factors, rows):
        self.rows = rows
        self.source = None
        self.batch = len(factors)
        x = factors[0]
        c, d, n = x.shape
        if c > 2 * rows and all(t is x for t in factors):
            self.source = x
            self.buffer = x.new_empty((2 * rows, self.batch, n, d)).transpose(-1, -2)
            self.next = c - 1
        else:
            self.buffer = _stack_preserve_inner_cm(factors)

    def view(self, first, count, start):
        slot = first
        if self.source is not None:
            slot = first % self.rows
            if first == self.next:
                self.buffer[slot].copy_(self.source[first])
                self.buffer[slot + self.rows].copy_(self.buffer[slot])
                self.next -= 1
            elif first != 0 or self.next != -1:
                raise RuntimeError("out-of-order input factor wave")
        _, _, d, n = self.buffer.shape
        return torch.as_strided(self.buffer, size=(count*self.batch, d, n-start),
                                stride=(n*d, 1, d),
                                storage_offset=slot*self.batch*n*d + start*d)


def _stack_preserve_inner_rm(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Stack ``[A, r, c]`` tensors to ``[A, B, r, c]`` preserving row-major inner stride ``(c, 1)``."""
    B = len(tensors)
    A, r, c = tensors[0].shape
    buf = torch.empty((A, B, r, c), dtype=tensors[0].dtype, device=tensors[0].device)
    for b, t in enumerate(tensors):
        buf[:, b].copy_(t)
    return buf


def _feedback_prefix(gm, rows):
    # Legacy job-major helper retained for compatibility with storage layout unit tests.
    return gm[:rows].transpose(0, 1).view(gm.size(1), rows * gm.size(2), gm.size(3))


def _feedback_wave(gm, rows, lo, hi, d):
    _, batch, tr, n = gm.shape
    tiles = gm[:rows].view(rows, batch, tr, n // d, d)
    wave = tiles[:, :, :, lo:hi + 1].permute(3, 1, 0, 2, 4)
    if rows > 1:
        wave = wave.contiguous()
    return wave.view(-1, rows * tr, d)


def _feedback_prefix_col(gm_col: torch.Tensor, rows: int, tr: int) -> torch.Tensor:
    """Assemble ``[B, rows*tr, n]`` prefix view from ``[C, B, m, d]`` ``Gm_col`` (pure-PyTorch fallback)."""
    C, B, _m, d = gm_col.shape
    kmax = rows * tr
    return gm_col[:, :, :kmax, :].permute(1, 2, 0, 3).contiguous().view(B, kmax, C * d)


def _feedback_wave_col(gm_col: torch.Tensor, rows: int, lo: int, hi: int, tr: int) -> torch.Tensor:
    """Zero-copy ``[(hi - lo + 1) * B, rows * tr, d]`` wavefront view on ``[C, B, m, d]`` ``Gm_col``."""
    _C, batch, m, d = gm_col.shape
    count = hi - lo + 1
    kmax = rows * tr
    return torch.as_strided(
        gm_col,
        size=(count * batch, kmax, d),
        stride=(m * d, d, 1),
        storage_offset=lo * batch * m * d,
    )


def _can_pingpong_twosided(B: int, R: int, C: int, m: int, n: int, dev: torch.device, *, in_pipelined: bool) -> bool:
    """True when a two-sided batched lockstep group can split into 2 concurrent ping-pong streams."""
    if in_pipelined or dev.type != "cuda" or B < 16:
        return False
    if os.environ.get("FITQ_PINGPONG_OVERLAP", "1").strip().lower() in ("0", "off", "false"):
        return False
    from fitq.convert.pipe_accel import multistream_pack_enabled
    from fitq.convert.rounding import _cuda_avail_bytes

    if not multistream_pack_enabled():
        return False
    n_sm = max(1, int(torch.cuda.get_device_properties(dev).multi_processor_count))
    half = B // 2
    if half * min(R, C) < 4 * n_sm:
        return False
    avail_b = int(_cuda_avail_bytes(dev))
    if avail_b < (4 << 30):
        return False
    est_vram = B * (m * n * 12 + m * m * 4 + n * n * 4) + (384 << 20)
    return est_vram <= int(0.45 * avail_b)


def _pack_uoa_rev_batch(jobs, R: int, m: int, tr: int, uoa_cm: bool, dev: torch.device) -> torch.Tensor:
    """Pack ``UoA_all_rev_all`` ``[R, B, tr, m]`` directly from deferred ``j._Uo_raw`` or ``j.UoA_all_rev``."""
    B = len(jobs)
    if uoa_cm:
        buf = torch.empty((R, B, m, tr), dtype=torch.float32, device=dev).transpose(-1, -2)
    else:
        buf = torch.empty((R, B, tr, m), dtype=torch.float32, device=dev)
    for b, j in enumerate(jobs):
        raw = getattr(j, "_Uo_raw", None)
        if raw is not None:
            buf[:, b].copy_(raw.view(m, R, tr).permute(1, 2, 0).flip(0))
            j._Uo_raw = None
        else:
            buf[:, b].copy_(j.UoA_all_rev)
            j.UoA_all_rev = None
    return buf


def _step5_feedback_col_tri(
    E: torch.Tensor,
    ui3_full: torch.Tensor,
    Gm_col_5d: torch.Tensor,
    a0: int,
    c_hi: int,
    c_lo: int,
    T: int,
    B: int,
    C: int,
    tr: int,
    d: int,
    n: int,
    upd_buf_holder: list[torch.Tensor | None],
) -> None:
    """Triangular sub-chunked Step 5 ``Gm_col += E @ Ui3`` with preallocated ``_upd_buf`` (zero-copy ``ui3``)."""
    n_lo = c_lo * d
    if _ENABLE_TRI_FINISH_BATCHED and T >= 8 and (n - n_lo) >= 512:
        P = min(T // 2, 8 if T >= 64 else 4)
        max_chunk_t = (T + P - 1) // P
        need_tb = max_chunk_t * B
        buf = upd_buf_holder[0]
        if buf is None or buf.shape[0] < need_tb or buf.shape[2] < n:
            buf = torch.empty((need_tb, tr, n), dtype=E.dtype, device=E.device)
            upd_buf_holder[0] = buf
        for k in range(P):
            t0 = (T * k) // P
            t1 = (T * (k + 1)) // P
            if t0 >= t1:
                continue
            dt_k = t1 - t0
            c_min_k = c_hi - (t1 - 1)
            n_lo_k = c_min_k * d
            c_cnt_k = C - c_min_k
            ui3_k = ui3_full[t0 * B : t1 * B, :, n_lo_k - n_lo :]
            out_k = buf[: dt_k * B, :, : n - n_lo_k]
            torch.bmm(E[t0 * B : t1 * B], ui3_k, out=out_k)
            Gm_col_5d[c_min_k:C, :, a0 + t0 : a0 + t1, :, :].add_(
                out_k.view(dt_k, B, tr, c_cnt_k, d).permute(3, 1, 0, 2, 4)
            )
    else:
        upd = _bmm_match_single_batch(E, ui3_full) if T == 1 else torch.bmm(E, ui3_full)
        Gm_col_5d[c_lo:C, :, a0 : a0 + T, :, :].add_(
            upd.view(T, B, tr, C - c_lo, d).permute(3, 1, 0, 2, 4)
        )


def _step5_feedback_blk_tri(
    E: torch.Tensor,
    ui3_full: torch.Tensor,
    Gm_all: torch.Tensor,
    a0: int,
    c_hi: int,
    c_lo: int,
    T: int,
    B: int,
    tr: int,
    d: int,
    n: int,
    upd_buf_holder: list[torch.Tensor | None],
) -> None:
    """Triangular sub-chunked Step 5 into ``[R, B, tr, n]`` ``Gm_all`` for 3-D block-diagonal ``H_out``."""
    n_lo = c_lo * d
    if _ENABLE_TRI_FINISH_BATCHED and T >= 8 and (n - n_lo) >= 512:
        P = min(T // 2, 8 if T >= 64 else 4)
        max_chunk_t = (T + P - 1) // P
        need_tb = max_chunk_t * B
        buf = upd_buf_holder[0]
        if buf is None or buf.shape[0] < need_tb or buf.shape[2] < n:
            buf = torch.empty((need_tb, tr, n), dtype=E.dtype, device=E.device)
            upd_buf_holder[0] = buf
        for k in range(P):
            t0 = (T * k) // P
            t1 = (T * (k + 1)) // P
            if t0 >= t1:
                continue
            dt_k = t1 - t0
            c_min_k = c_hi - (t1 - 1)
            n_lo_k = c_min_k * d
            ui3_k = ui3_full[t0 * B : t1 * B, :, n_lo_k - n_lo :]
            out_k = buf[: dt_k * B, :, : n - n_lo_k]
            torch.bmm(E[t0 * B : t1 * B], ui3_k, out=out_k)
            Gm_all[a0 + t0 : a0 + t1, :, :, n_lo_k:].add_(out_k.view(dt_k, B, tr, n - n_lo_k))
    else:
        upd = _bmm_match_single_batch(E, ui3_full) if T == 1 else torch.bmm(E, ui3_full)
        Gm_all[a0 : a0 + T, :, :, n_lo:].add_(upd.view(T, B, tr, n - n_lo))


def _bmm_match_single_batch(a: torch.Tensor, b: torch.Tensor, *, prefix=False) -> torch.Tensor:
    """Exact batch=1 cuBLAS match when per-job ``_Job`` runs a single-tile ``bmm`` (avoids gemm vs batched-gemm 1-ULP drift)."""
    B = a.shape[0]
    out = torch.empty((B, a.shape[1], b.shape[2]), dtype=a.dtype, device=a.device)
    for i in range(B):
        # Restore the compact singleton batch pitch of the former prefix copy.
        rhs = b[i].unsqueeze(0) if prefix else b[i : i + 1]
        torch.bmm(a[i : i + 1], rhs, out=out[i : i + 1])
    return out


def _bmm_rm_rm_exact(a: torch.Tensor, b: torch.Tensor, T: int, *, max_batch: int = 256) -> torch.Tensor:
    """Exact cuBLAS match to per-job ``torch.bmm`` for row-major @ row-major across all ``T`` and ``B``.

    On sm_80 cuBLAS switches RM@RM kernels at ``batch==1``, ``2<=batch<=max_batch``, and ``batch>max_batch``
    (``max_batch=256`` for ``K<=128``, ``max_batch=64`` for ``K>128``). Matching the per-job ``T`` regime
    guarantees 0-bit parity.
    """
    TB = a.shape[0]
    if T == 1:
        return _bmm_match_single_batch(a, b)
    if T > max_batch or TB <= max_batch:
        return torch.bmm(a, b)
    out = torch.empty((TB, a.shape[1], b.shape[2]), dtype=a.dtype, device=a.device)
    for i0 in range(0, TB, max_batch):
        i1 = min(TB, i0 + max_batch)
        if i1 - i0 == 1:
            # Ensure chunk size >= 2 so cuBLAS stays in the batched regime.
            i0 = max(0, i1 - 2)
        torch.bmm(a[i0:i1], b[i0:i1], out=out[i0:i1])
    return out


def _blk_bmm_wavefront_batched(
    Gm_all: torch.Tensor,
    UoA_blk_rev_all: torch.Tensor,
    a0: int,
    a1: int,
    s: int,
    B: int,
    R: int,
    C: int,
    tr: int,
    d: int,
    blk: int,
    b_r: int,
) -> torch.Tensor:
    """Batched block-diagonal ``Uo @ Gm`` across wavefront ``a0..a1`` -> ``[T, B, tr, d]``."""
    nb = R // b_r
    Gm_blk = Gm_all.view(nb, b_r, B, tr, C, d)
    parts: list[torch.Tensor] = []
    cur = a0
    # Leading partial block
    if cur % b_r != 0:
        bid = cur // b_r
        end = min(a1, (bid + 1) * b_r - 1)
        tb = end - cur + 1
        k_blks = end % b_r + 1
        k_loc = k_blks * tr
        c_hi_b = s - cur
        c_lo_b = s - end
        r_rev0 = b_r - 1 - (end % b_r)
        uo_rev = torch.as_strided(
            UoA_blk_rev_all,
            size=(tb * B, tr, k_loc),
            stride=(blk * tr, 1, tr),
            storage_offset=(bid * b_r + r_rev0) * B * blk * tr,
        )
        gm_asc = (
            Gm_blk[bid, :k_blks, :, :, c_lo_b : c_hi_b + 1, :]
            .permute(3, 1, 0, 2, 4)
            .reshape(tb * B, k_loc, d)
        )
        p = _bmm_match_single_batch(uo_rev, gm_asc) if tb == 1 else torch.bmm(uo_rev, gm_asc)
        parts.append(p.view(tb, B, tr, d).flip(0))
        cur = end + 1
    # Middle full blocks
    if cur <= a1 and (a1 - cur + 1) >= b_r:
        fb0 = cur // b_r
        nf = (a1 - cur + 1) // b_r
        uo_full = torch.as_strided(
            UoA_blk_rev_all,
            size=(nf * b_r * B, tr, blk),
            stride=(blk * tr, 1, tr),
            storage_offset=fb0 * b_r * B * blk * tr,
        )
        c_start = s - fb0 * b_r - (b_r - 1)
        s_kb = B * tr * C * d
        s_nb = b_r * s_kb
        s_b = tr * C * d
        s_rr = C * d
        gm_full = torch.as_strided(
            Gm_all,
            size=(nf, b_r, B, b_r, tr, d),
            stride=(s_nb - b_r * d, d, s_b, s_kb, s_rr, 1),
            storage_offset=fb0 * s_nb + c_start * d,
        ).reshape(nf * b_r * B, blk, d)
        parts.append(torch.bmm(uo_full, gm_full).view(nf, b_r, B, tr, d).flip(1).reshape(nf * b_r, B, tr, d))
        cur += nf * b_r
    # Trailing partial block
    if cur <= a1:
        bid = cur // b_r
        end = a1
        tb = end - cur + 1
        k_blks = end % b_r + 1
        k_loc = k_blks * tr
        c_hi_b = s - cur
        c_lo_b = s - end
        r_rev0 = b_r - 1 - (end % b_r)
        uo_rev = torch.as_strided(
            UoA_blk_rev_all,
            size=(tb * B, tr, k_loc),
            stride=(blk * tr, 1, tr),
            storage_offset=(bid * b_r + r_rev0) * B * blk * tr,
        )
        gm_asc = (
            Gm_blk[bid, :k_blks, :, :, c_lo_b : c_hi_b + 1, :]
            .permute(3, 1, 0, 2, 4)
            .reshape(tb * B, k_loc, d)
        )
        p = _bmm_match_single_batch(uo_rev, gm_asc) if tb == 1 else torch.bmm(uo_rev, gm_asc)
        parts.append(p.view(tb, B, tr, d).flip(0))
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def run_batched_lockstep(jobs, tr: int, *, in_pipelined: bool = False) -> None:
    """Execute identical-shape row-major two-sided jobs in batched wavefront lockstep."""
    from fitq.convert.enc import pmvit
    from fitq.convert.trellis import AsyncAmpGuard

    j0 = jobs[0]
    B = len(jobs)
    m, n, d = j0.m, j0.n, j0.d
    R, C, steps = j0.R, j0.C, j0.steps
    dev = j0.W.device
    blk = j0.blk_size
    use_blk = blk is not None
    b_r = j0.b_r if use_blk else 0
    q0 = j0.q

    # Dual-stream ping-pong overlap (packing || rounding) on large same-code two-sided batches.
    ts_ext = _cuda_twosided_ops(dev) if (not use_blk and dev.type == "cuda" and R <= 65535 and C <= 65535) else None
    if ts_ext is not None and _can_pingpong_twosided(B, R, C, m, n, dev, in_pipelined=in_pipelined):
        half = B // 2
        if jobs[0].q is not jobs[half].q:
            from fitq.convert.pipe_accel import _ensure_cuda_linalg_initialized, get_by_code_streams

            _ensure_cuda_linalg_initialized(dev)
            main = torch.cuda.current_stream(dev)
            streams = get_by_code_streams(dev, 2)
            for st in streams:
                st.wait_stream(main)
            jobs_0, jobs_1 = list(jobs[:half]), list(jobs[half:])
            for j_grp, st in ((jobs_0, streams[0]), (jobs_1, streams[1])):
                for j in j_grp:
                    for attr in ("W", "Uobinv_T", "Uibinv_rev", "Ui3_rev", "UoA_all_rev", "_Uo_raw"):
                        t = getattr(j, attr, None)
                        if isinstance(t, torch.Tensor) and t.is_cuda:
                            t.record_stream(st)
            errs: list[BaseException] = []
            lock = threading.Lock()

            def _run_half(j_grp, st: torch.cuda.Stream) -> None:
                try:
                    with torch.cuda.device(dev), torch.cuda.stream(st):
                        run_batched_lockstep(j_grp, tr, in_pipelined=True)
                except BaseException as exc:
                    with lock:
                        errs.append(exc)

            t0 = threading.Thread(target=_run_half, args=(jobs_0, streams[0]), name="fitq-pp2s-0")
            t1 = threading.Thread(target=_run_half, args=(jobs_1, streams[1]), name="fitq-pp2s-1")
            t0.start()
            t1.start()
            t0.join()
            t1.join()
            for st in streams:
                main.wait_stream(st)
            if errs:
                raise errs[0]
            for j in jobs:
                for t in (j.Q, j.states, j.state.get("s"), j.state.get("_floored_nz")):
                    if isinstance(t, torch.Tensor) and t.is_cuda:
                        t.record_stream(main)
            return

    # Pack job tensors into [R/C, B, ...] layouts and release per-job copies immediately to bound peak VRAM.
    W_all = torch.empty((R, B, tr, n), dtype=torch.float32, device=dev)
    for b, j in enumerate(jobs):
        W_all[:, b].copy_(j.W.view(R, tr, n))
        j.W = None
        j.W4 = None
        j.Gm = None
        j.Q = None
        j.Q4 = None

    Uobinv_T_all = _stack_preserve_inner_rm([j.Uobinv_T for j in jobs])
    Uibinv_rev_all = _stack_preserve_inner_cm([j.Uibinv_rev for j in jobs])
    input_window = _InputWindow([j.Ui3_rev for j in jobs], R)
    for j in jobs:
        j.Uobinv_T = None
        j.Uibinv_rev = None
        j.Ui3_rev = None

    UoA_all_rev_all = None
    UoA_blk_all = None
    UoA_blk_rev_all = None
    uoa_cm = False
    if use_blk:
        nb = R // b_r
        UoA_blk_all = _stack_preserve_inner_cm([j.UoA_blk for j in jobs])
        UoA_blk_rev_all = torch.empty((nb, b_r, B, blk, tr), dtype=torch.float32, device=dev).transpose(-1, -2)
        for b, j in enumerate(jobs):
            UoA_blk_rev_all[:, :, b].copy_(j.UoA_blk_rev)
            j.UoA_blk = None
            j.UoA_blk_rev = None
    else:
        uoa_cm = _job_uoa_is_cm(j0)
        UoA_all_rev_all = _pack_uoa_rev_batch(jobs, R, m, tr, uoa_cm, dev)

    # Zero-copy [C, B, m, d] Gm_col layout eliminates wave.contiguous() copies on dense 2D H_out.
    Gm_all = torch.zeros((R, B, tr, n), dtype=torch.float32, device=dev) if use_blk else None
    Gm_col = None if use_blk else torch.zeros((C, B, m, d), dtype=torch.float32, device=dev)
    Gm_col_5d = None if Gm_col is None else Gm_col.view(C, B, R, tr, d)
    Q_all = W_all  # Each row is fitted before its first tile, each tile read once.
    s_all = torch.zeros((R, B, tr, 1), dtype=torch.float32, device=dev)
    fnz_all = torch.zeros((R, B, tr, 1), dtype=torch.bool, device=dev)
    states_all: torch.Tensor | None = None
    upd_buf_holder: list[torch.Tensor | None] = [None]

    w_tile_stride = (B * tr * C - 1) * d
    w_b_stride = tr * C * d
    w_row_stride = C * d
    segs_fit = [(j.q.tensor_name, tr) for j in jobs]
    use_fused_q = bool(getattr(q0, "_supports_ldlq_fused", False))

    with pmvit.deferred_status(every=32, allow_split_microbatch=False) as dctx:
        guard = AsyncAmpGuard(dctx, dev)
        for j in jobs:
            j.q._amp_guard = guard
        try:
            for s in range(steps):
                if s == R:
                    guard.mark_fits_done()
                a0, a1 = max(0, s - (C - 1)), min(R - 1, s)
                c_hi = s - a0
                c_lo = s - a1
                T = a1 + 1 - a0
                TB = T * B
                a_sl = slice(a0, a1 + 1)
                c_rev0 = C - 1 - c_hi

                UoA_rev_flat = None
                kmax = (a1 + 1) * tr
                if not use_blk and ts_ext is None:
                    a_rev0 = R - 1 - a1
                    if uoa_cm:
                        UoA_rev_flat = torch.as_strided(
                            UoA_all_rev_all,
                            size=(TB, tr, kmax),
                            stride=(m * tr, 1, tr),
                            storage_offset=a_rev0 * B * m * tr,
                        )
                    else:
                        UoA_rev_flat = torch.as_strided(
                            UoA_all_rev_all,
                            size=(TB, tr, kmax),
                            stride=(tr * m, m, 1),
                            storage_offset=a_rev0 * B * tr * m,
                        )

                # 1. Scale-group fit for new row-block s (when s < R)
                if s < R:
                    if use_blk:
                        bid = s // b_r
                        k_blks = s % b_r + 1
                        k_loc = k_blks * tr
                        b0_r = bid * b_r
                        uo_g = UoA_blk_all[s, :, :, :k_loc]  # [B, tr, k_loc]
                        gm_g = Gm_all[b0_r : b0_r + k_blks].permute(1, 0, 2, 3).reshape(B, k_loc, n)
                        Fg = _bmm_match_single_batch(uo_g, gm_g, prefix=False)
                        Xg = (W_all[s] - Fg).reshape(B * tr, n)
                    elif s == 0:
                        # Gm_col is all-zero before step 0 -> exact zero feedback without extra kernel launch.
                        Xg = W_all[0].reshape(B * tr, n)
                    elif ts_ext is not None:
                        Xg = ts_ext.twosided_step1_fg(
                            W_all[s], UoA_all_rev_all[R - 1 - s], Gm_col, s * tr, uoa_cm
                        ).reshape(B * tr, n)
                    else:
                        uo_g = UoA_rev_flat[:B]  # [B, tr, kmax]
                        gm_g = _feedback_prefix_col(Gm_col, a1 + 1, tr)
                        Fg = _bmm_match_single_batch(uo_g, gm_g, prefix=True)
                        Xg = (W_all[s] - Fg).reshape(B * tr, n)
                    q0.fit_group(Xg, 0, scale_segments=segs_fit)
                    s_all[s, :, :, 0].copy_(q0.s.view(B, tr))
                    fnz_all[s, :, :, 0].copy_(q0._floored_nz.view(B, tr))

                # 2. Wavefront targets X = W_diag - Uo @ Gm -> [T, B, tr, d]
                if ts_ext is not None:
                    X = ts_ext.twosided_step2_wavefront(
                        W_all, UoA_all_rev_all, Gm_col, a0, c_hi, T, uoa_cm
                    )
                else:
                    W_diag = torch.as_strided(
                        W_all,
                        size=(T, B, tr, d),
                        stride=(w_tile_stride, w_b_stride, w_row_stride, 1),
                        storage_offset=(a0 * B * tr * C + c_hi) * d,
                    )
                    if use_blk:
                        bmm_out = _blk_bmm_wavefront_batched(
                            Gm_all, UoA_blk_rev_all, a0, a1, s, B, R, C, tr, d, blk, b_r
                        )
                    else:
                        gm_c = _feedback_wave_col(Gm_col, a1 + 1, c_lo, c_hi, tr)
                        if T == 1:
                            bmm_raw = _bmm_match_single_batch(UoA_rev_flat, gm_c, prefix=True)
                        elif uoa_cm:
                            bmm_raw = torch.bmm(UoA_rev_flat, gm_c)
                        else:
                            bmm_raw = _bmm_rm_rm_exact(
                                UoA_rev_flat, gm_c, T, max_batch=(64 if kmax > 128 else 256)
                            )
                        bmm_out = bmm_raw.view(T, B, tr, d).flip(0)
                    X = torch.sub(W_diag, bmm_out, out=bmm_out)  # contiguous [T, B, tr, d]

                # 3. Quantize all T * B tiles in one fused encoder call
                q0.s = s_all[a_sl].view(TB * tr, 1)
                q0._floored_nz = fnz_all[a_sl].view(TB * tr, 1)
                q0._has_floored_nz = False if guard.all_fits_clean else None
                if not guard.all_fits_clean:
                    q0._amp_segments = [
                        (j.q.tensor_name, tr) for _ in range(T) for j in jobs
                    ]
                want_diff = use_fused_q and (s < steps - 1)
                if want_diff:
                    q0._ldlq_want_diff = True
                Qt = q0.quantize(X.view(TB * tr, d), 0).view(T, B, tr, d)
                diff_all = getattr(q0, "last_diff", None) if want_diff else None
                if want_diff:
                    q0.last_diff = None
                sts = q0.last_states.view(T, B, -1)

                # 4. Write Q & states in one batched strided copy each
                torch.as_strided(
                    Q_all,
                    size=(T, B, tr, d),
                    stride=(w_tile_stride, w_b_stride, w_row_stride, 1),
                    storage_offset=(a0 * B * tr * C + c_hi) * d,
                ).copy_(Qt)
                nsteps = sts.shape[2]
                if states_all is None:
                    states_all = torch.empty((R, B, C, nsteps), dtype=torch.int64, device=sts.device)
                torch.as_strided(
                    states_all,
                    size=(T, B, nsteps),
                    stride=((B * C - 1) * nsteps, C * nsteps, 1),
                    storage_offset=(a0 * B * C + c_hi) * nsteps,
                ).copy_(sts)

                if s == steps - 1:
                    break

                # 5. Batched error feedback into Gm_col / Gm_all
                err = diff_all.view(TB, tr, d) if diff_all is not None else (X - Qt).view(TB, tr, d)
                if ts_ext is not None:
                    E = ts_ext.twosided_step5_compute_e(
                        Uobinv_T_all, err.contiguous(), Uibinv_rev_all, a0, c_rev0, T
                    )
                    ui3_v = input_window.view(c_rev0, T, 0)
                    ts_ext.twosided_step5_feedback(E, ui3_v, Gm_col, a0, c_hi, T)
                else:
                    uob_v = Uobinv_T_all[a_sl].view(TB, tr, tr)
                    uib_v = torch.as_strided(
                        Uibinv_rev_all,
                        size=(TB, d, d),
                        stride=(d * d, 1, d),
                        storage_offset=c_rev0 * B * d * d,
                    )
                    t_e = _bmm_rm_rm_exact(uob_v, err, T)
                    E = _bmm_match_single_batch(t_e, uib_v) if T == 1 else torch.bmm(t_e, uib_v)
                    n_lo = c_lo * d
                    ui3_full = input_window.view(c_rev0, T, n_lo)
                    if use_blk:
                        _step5_feedback_blk_tri(
                            E, ui3_full, Gm_all, a0, c_hi, c_lo, T, B, tr, d, n, upd_buf_holder
                        )
                    else:
                        _step5_feedback_col_tri(
                            E, ui3_full, Gm_col_5d, a0, c_hi, c_lo, T, B, C, tr, d, n, upd_buf_holder
                        )

            guard.mark_fits_done()
            guard.drain()
        finally:
            for j in jobs:
                j.q._amp_guard = None
            q0._amp_segments = None

    # Unpack final outputs back onto individual _Job objects
    assert states_all is not None
    for b, j in enumerate(jobs):
        j.Q = Q_all[:, b].reshape(m, n).contiguous()
        j.states = states_all[:, b].contiguous()
        j.state["s"] = s_all[:, b].reshape(m, 1).contiguous()
        j.state["_floored_nz"] = fnz_all[:, b].reshape(m, 1).contiguous()

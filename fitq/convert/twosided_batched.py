# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Batched two-sided LDLQ wavefront execution for identical-shape lockstep jobs.

When ``len(jobs) >= 2`` in ``twosided._lockstep`` share identical ``(m, n, d, tr, ng=1, blk_size)``
and row-major rotated weights, packing them along a batch axis ``[T, B, ...]`` collapses per-job Python
loops and tiny per-expert GEMMs into single batched ``torch.bmm`` / ``copy_`` / ``add_`` kernels while
preserving exact inner matrix strides and 0-bit quantized parity with per-job ``_Job``.
"""
from __future__ import annotations

import torch


def can_batch_twosided_jobs(jobs) -> bool:
    """True when ``jobs`` can execute via ``run_batched_lockstep``."""
    if len(jobs) < 2:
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
    m, n, blk = j0.m, j0.n, j0.blk_size
    uoa_cm = None if j0.UoA_all_rev is None else (j0.UoA_all_rev.stride(-2) == 1)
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
        if blk is None and (j.UoA_all_rev.stride(-2) == 1) != uoa_cm:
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
    # Full-output backing is job-major. view() deliberately refuses a copy.
    return gm[:rows].transpose(0, 1).view(gm.size(1), rows * gm.size(2), gm.size(3))


def _feedback_wave(gm, rows, lo, hi, d):
    _, batch, tr, n = gm.shape
    tiles = gm[:rows].view(rows, batch, tr, n // d, d)
    wave = tiles[:, :, :, lo:hi + 1].permute(3, 1, 0, 2, 4)
    # The old row-major backing materialized every wave except the first.
    if rows > 1:
        wave = wave.contiguous()
    return wave.view(-1, rows * tr, d)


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
        uoa_cm = j0.UoA_all_rev.stride(-2) == 1
        UoA_all_rev_all = (
            _stack_preserve_inner_cm([j.UoA_all_rev for j in jobs])
            if uoa_cm
            else _stack_preserve_inner_rm([j.UoA_all_rev for j in jobs])
        )
        for j in jobs:
            j.UoA_all_rev = None

    shape = (R, B, tr, n) if use_blk else (B, R, tr, n)
    Gm_all = torch.zeros(shape, dtype=torch.float32, device=dev)
    if not use_blk:
        Gm_all = Gm_all.transpose(0, 1)
    Q_all = W_all  # Each row is fitted before its first tile, each tile read once.
    s_all = torch.zeros((R, B, tr, 1), dtype=torch.float32, device=dev)
    fnz_all = torch.zeros((R, B, tr, 1), dtype=torch.bool, device=dev)
    states_all: torch.Tensor | None = None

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

                if not use_blk:
                    a_rev0 = R - 1 - a1
                    kmax = (a1 + 1) * tr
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
                    else:
                        uo_g = UoA_rev_flat[:B]  # [B, tr, kmax] (a == s -> first B entries of reversed slice)
                        gm_g = _feedback_prefix(Gm_all, a1 + 1)
                    Fg = _bmm_match_single_batch(uo_g, gm_g, prefix=not use_blk)  # [B, tr, n], 0-ULP match to per-job batch=1 bmm
                    Xg = (W_all[s] - Fg).reshape(B * tr, n)
                    q0.fit_group(Xg, 0, scale_segments=segs_fit)
                    s_all[s, :, :, 0].copy_(q0.s.view(B, tr))
                    fnz_all[s, :, :, 0].copy_(q0._floored_nz.view(B, tr))

                # 2. Wavefront targets X = W_diag - Uo @ Gm -> [T, B, tr, d]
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
                    gm_c = _feedback_wave(Gm_all, a1 + 1, c_lo, c_hi, d)
                    if T == 1:
                        bmm_raw = _bmm_match_single_batch(UoA_rev_flat, gm_c, prefix=True)
                    elif uoa_cm:
                        bmm_raw = torch.bmm(UoA_rev_flat, gm_c)
                    else:
                        bmm_raw = _bmm_rm_rm_exact(UoA_rev_flat, gm_c, T, max_batch=(64 if kmax > 128 else 256))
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

                # 5. Batched error feedback into Gm_all (exact inner strides & cuBLAS batch regime for 0-bit parity)
                err = diff_all.view(TB, tr, d) if diff_all is not None else (X - Qt).view(TB, tr, d)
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
                ui3_v = input_window.view(c_rev0, T, n_lo)
                upd = _bmm_match_single_batch(E, ui3_v) if T == 1 else torch.bmm(E, ui3_v)
                Gm_all[a_sl, :, :, n_lo:].add_(upd.view(T, B, tr, n - n_lo))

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

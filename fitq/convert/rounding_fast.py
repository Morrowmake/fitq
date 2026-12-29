# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fast GPU paths for one-sided LDLQ: Triton plain8/plain6 d=1 lazy-block kernel and batched uniform tile LDLQ.

Both paths preserve 0-bit exact parity with scalar ``rounding._ldlq_steps`` and fall back cleanly on
non-CUDA devices, non-uniform batches, custom monkeypatched quantizers, or when Triton is unavailable.
"""
from __future__ import annotations

from collections.abc import Sequence
import os
import threading

import torch

from fitq.convert.runtime.clock import packing_timer

_ENABLE_PLAIN_TRITON = True
_ENABLE_BATCHED_1S = True

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _ld

    _HAS_TRITON = True
except Exception:  # pragma: no cover - optional GPU accelerator
    triton = None
    tl = None
    _ld = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _plain_ldlq_block_kernel(
        W1_ptr,
        U1_ptr,
        S_ptr,
        Q_ptr,
        U8_ptr,
        E1_ptr,
        Status_ptr,
        m,
        bw,
        stride_w1m,
        stride_u1r,
        stride_qm,
        stride_u8m,
        stride_e1m,
        z_val: tl.constexpr,
        minq: tl.constexpr,
        maxq: tl.constexpr,
        write_e1: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Exact IEEE-754 FP32 d=1 LDLQ over one lazy block of <= BLOCK_K columns for Plain8."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < m
        offs_k = tl.arange(0, BLOCK_K)
        s = tl.load(S_ptr + rows, mask=rmask, other=1.0)
        bad = tl.zeros((BLOCK_M,), dtype=tl.int32)
        for j in range(bw):
            wb = tl.load(W1_ptr + rows * stride_w1m + j, mask=rmask, other=0.0)
            is_bad_in = (wb != wb) | (tl.abs(wb) == float("inf"))
            bad = bad | tl.where(rmask & is_bad_in, 1, 0)
            ratio = _ld.div_rn(wb, s)
            rnd = _ld.rint(ratio)
            u = tl.minimum(tl.maximum(_ld.add_rn(rnd, z_val), minq), maxq)
            qb = _ld.mul_rn(s, _ld.sub_rn(u, z_val))
            is_bad_out = (qb != qb) | (tl.abs(qb) == float("inf"))
            bad = bad | tl.where(rmask & is_bad_out, 2, 0)
            tl.store(Q_ptr + rows * stride_qm + j, qb, mask=rmask)
            tl.store(U8_ptr + rows * stride_u8m + j, u.to(tl.uint8), mask=rmask)
            if write_e1 or (j + 1 < bw):
                u_jj = tl.load(U1_ptr + j * stride_u1r + j)
                e = _ld.div_rn(_ld.sub_rn(wb, qb), u_jj)
                if write_e1:
                    tl.store(E1_ptr + rows * stride_e1m + j, e, mask=rmask)
                if j + 1 < bw:
                    kmask = (offs_k > j) & (offs_k < bw)
                    u_row = tl.load(U1_ptr + j * stride_u1r + offs_k, mask=kmask, other=0.0)
                    mask2d = rmask[:, None] & kmask[None, :]
                    w_tile = tl.load(W1_ptr + rows[:, None] * stride_w1m + offs_k[None, :], mask=mask2d, other=0.0)
                    prod = _ld.mul_rn(e[:, None], u_row[None, :])
                    w_new = _ld.sub_rn(w_tile, prod)
                    tl.store(W1_ptr + rows[:, None] * stride_w1m + offs_k[None, :], w_new, mask=mask2d)
                    # Synchronize all warps in the CTA before next iteration loads column j + 1 from W1.
                    tl.debug_barrier()
        any_bad = tl.max(bad, axis=0)
        if any_bad != 0:
            tl.atomic_or(Status_ptr, any_bad)


def _is_unmodified_quantize(q, expected_cls_fn) -> bool:
    """True when ``q.quantize`` is either the class method itself or ``twosided._Capture`` wrapping it."""
    qfn = q.quantize
    wrapped = getattr(qfn, "_fitq_capture_wrap", None)
    if wrapped is not None:
        qfn = wrapped
    return getattr(qfn, "__func__", None) is expected_cls_fn


def can_use_plain_triton(W: torch.Tensor, q, lazy: int) -> bool:
    """True when ``ldlq`` can execute ``Plain8Quantizer`` via Triton."""
    if not (_ENABLE_PLAIN_TRITON and _HAS_TRITON and W.is_cuda and W.dim() == 2):
        return False
    from fitq.convert.runtime.compat import triton_cuda_arch_ok
    if not triton_cuda_arch_ok(W.device):
        return False
    from fitq.convert.quantizers import Plain8Quantizer

    if not isinstance(q, Plain8Quantizer):
        return False
    if getattr(q, "block_cols", 1) != 1 or not _is_unmodified_quantize(q, Plain8Quantizer.quantize):
        return False
    n_in = int(W.shape[1])
    if n_in <= 0 or q.group_cols(n_in) != n_in:
        return False
    return 1 <= int(lazy) <= 128


def ldlq_plain_triton(
    W: torch.Tensor,
    H: torch.Tensor,
    q,
    damp: float,
    lazy: int,
    what: str,
    *,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Bit-exact Triton accelerated one-sided LDLQ for ``Plain8Quantizer``."""
    from fitq.convert.enc import pmvit
    from fitq.convert.rounding import HessianError, _lazy_size, hinv_chol, prepare_hessian

    W_in = W.float()
    owns_w = (inplace or (W_in is not W)) and W_in.is_contiguous()
    n_out, n_in = W_in.shape
    q.fit(W_in, H)
    refit_fn = getattr(q, "refit_row_scales", None)
    need_ref = callable(refit_fn)
    if precomputed is not None:
        if not torch.isfinite(W_in).all():
            raise ValueError(f"{what}: weight matrix contains non-finite values")
        dead, U, _ = precomputed
        if not torch.isfinite(U).all():
            raise ValueError(f"{what}: non-finite precomputed Hessian factor")
        has_dead = bool(dead.any())
        if need_ref:
            if has_dead:
                W_ref = W_in if owns_w else W_in.clone()
                W_ref[:, dead] = 0
                W_work = W_ref.clone()
            else:
                W_ref = W_in
                W_work = W_in.clone()
        else:
            W_ref = None
            W_work = W_in if owns_w else W_in.clone()
            if has_dead:
                W_work[:, dead] = 0
    else:
        if need_ref:
            if owns_w and bool(torch.isfinite(H).all()) and bool((torch.diagonal(H) <= 0).any()):
                Hd, W_ref = prepare_hessian(H, W_in, damp, inplace=True)
                W_work = W_ref.clone()
            else:
                Hd, W_work = prepare_hessian(H, W_in, damp, inplace=False)
                W_ref = W_work.clone() if bool((torch.diagonal(H) <= 0).any()) else W_in
        else:
            Hd, W_work = prepare_hessian(H, W_in, damp, inplace=owns_w)
            W_ref = None
        U = hinv_chol(Hd, f"{what}: input Hessian", out_dtype=torch.float32, _assume_finite=True)
        del Hd

    B = _lazy_size(n_in, 1, n_in, lazy)
    block_k = 1 << (B - 1).bit_length()
    if block_k < 16:
        block_k = 16
    q.fit_group(W_work, 0)
    s_1d = q.s.reshape(-1).contiguous()
    z_val = float(q.z.reshape(-1)[0].item())
    minq = float(q.minq)
    maxq = float(q.maxq)

    dev = W_work.device
    Q = torch.empty_like(W_work)
    u8_dst = q._u8
    if u8_dst is None or u8_dst.shape != W_work.shape or u8_dst.device != dev:
        u8_dst = torch.empty(W_work.shape, dtype=torch.uint8, device=dev)
        q._u8 = u8_dst

    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.runtime.build import cuda_fast_ops

    # Preserve the per-matrix factorization above and the row-invariant updates below.
    ext = None
    if (type(q) is Plain8Quantizer and q.fp32_scales and (z_val, minq, maxq) == (128, 1, 255)
            and q.s.is_contiguous() and W_work.is_contiguous() and U.dtype == torch.float32 and u8_dst.is_contiguous()):
        ext = cuda_fast_ops(dev)
    W1_buf = torch.empty((n_out, B), dtype=torch.float32, device=dev)
    E1_buf = torch.empty((n_out, B), dtype=torch.float32, device=dev) if B < n_in else None
    status = torch.zeros(1, dtype=torch.int32, device=dev)
    block_m = 32
    grid = ((n_out + block_m - 1) // block_m,)

    with torch.cuda.device(dev), pmvit.deferred_status(every=32, allow_split_microbatch=True):
        for i1 in range(0, n_in, B):
            i2 = min(i1 + B, n_in)
            bw = i2 - i1
            if ext is not None:
                # Only non-final blocks need scratch errors for the cross-block update.
                errors = E1_buf if i2 < n_in else W1_buf.view(-1)[:n_out * bw].view(n_out, bw)
                ext.plain8_block(W_work, q.s, U, u8_dst, Q, errors, i1, i2, status)
            else:
                W1_v = W1_buf[:, :bw]
                W1_v.copy_(W_work[:, i1:i2])
                U1_c = U[i1:i2, i1:i2].contiguous()
                e1_ptr = E1_buf if (E1_buf is not None and i2 < n_in) else W1_buf
                e1_stride = e1_ptr.stride(0)
                _plain_ldlq_block_kernel[grid](
                    W1_v,
                    U1_c,
                    s_1d,
                    Q[:, i1:i2],
                    u8_dst[:, i1:i2],
                    e1_ptr,
                    status,
                    n_out,
                    bw,
                    W1_v.stride(0),
                    U1_c.stride(0),
                    Q.stride(0),
                    u8_dst.stride(0),
                    e1_stride,
                    z_val,
                    minq,
                    maxq,
                    i2 < n_in,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                )
            if i2 < n_in:
                from fitq.convert.dense_row_shard import sub_mm_row_invariant
                sub_mm_row_invariant(W_work[:, i2:], E1_buf[:, :bw], U[i1:i2, i2:])

    st_val = int(status.item())
    if st_val & 1:
        raise HessianError(f"{q.tensor_name}: non-finite values in {q.kind} quantize input (NaN/Inf)")
    if st_val & 2:
        raise HessianError(f"{q.tensor_name}: non-finite values in {q.kind} quantize output")

    q.last_u = u8_dst[:, n_in - 1 : n_in].to(torch.float32)
    cap = getattr(q, "_capture", None)
    if cap is not None:
        cap.u8 = u8_dst
    del W_work, U, W1_buf, E1_buf
    if W_ref is not None:
        Q = refit_fn(W_ref, H, Q)
    return Q


def can_batch_onesided_jobs(jobs, quantize_many, lazy: int) -> bool:
    """True when ``ldlq_multi`` can execute via ``ldlq_multi_batched``."""
    if not _ENABLE_BATCHED_1S or len(jobs) < 2:
        return False
    if getattr(quantize_many, "_fitq_default_capture", None) is None:
        return False
    from fitq.convert.trellis import _TileTrellisQuantizer

    W0, H0, q0, _ = jobs[0]
    if not (
        W0.is_cuda
        and W0.dim() == 2
        and isinstance(q0, _TileTrellisQuantizer)
        and type(q0).fit_group is _TileTrellisQuantizer.fit_group
        and getattr(q0, "_supports_ldlq_fused", False)
        and q0.block_cols == 16
        and q0.tr == 16
        and q0.tc == 16
    ):
        return False
    m, n = W0.shape
    from fitq.convert.dense_row_shard import ROW_GEMM_CHUNK
    if m > ROW_GEMM_CHUNK and len(jobs) < 8:
        return False
    if m % 16 != 0 or n % 16 != 0 or q0.group_cols(n) != n:
        return False
    dev = W0.device
    bk0 = q0.batch_key()
    for W, H, q, _ in jobs[1:]:
        if not (
            W.device == dev
            and H.device == dev
            and W.shape == (m, n)
            and isinstance(q, _TileTrellisQuantizer)
            and type(q).fit_group is _TileTrellisQuantizer.fit_group
            and q.batch_key() == bk0
            and q.group_cols(n) == n
        ):
            return False
    return True


def _factor_batch(jobs, pre_by_key, n, dev):
    """Reuse only a complete column-major batch in exact job order."""
    first = None
    for i, (_, h, _, _) in enumerate(jobs):
        pre = pre_by_key.get((id(h), 16))
        if pre is None:
            return None
        u = pre[1]
        if (u.device != dev or u.dtype != torch.float32 or u.shape != (n, n)
                or u.stride() != (1, n) or u.storage_offset() != i*n*n):
            return None
        if i == 0:
            first = u
            if u.data_ptr() % 256:
                return None
        elif u.untyped_storage().data_ptr() != first.untyped_storage().data_ptr():
            return None
    return first.as_strided((len(jobs), n, n), (n*n, 1, n))


def _factor_flags(jobs, pre_by_key):
    checks = []
    for w, h, _, _ in jobs:
        dead, u, inv = pre_by_key[(id(h), 16)]
        checks.append(torch.stack((torch.isfinite(w.float()).all(), torch.isfinite(u).all(),
                                   torch.isfinite(inv).all(), dead.any())))
    return torch.stack(checks).cpu().tolist()


def _pingpong_enabled() -> bool:
    return os.environ.get("FITQ_PINGPONG_OVERLAP", "1").strip().lower() not in ("0", "off", "false")


def can_pingpong_onesided(B: int, m: int, n: int, dev: torch.device, *, in_pingpong: bool = False) -> bool:
    """True when a one-sided batched LDLQ group can split into 2 concurrent ping-pong streams (packing || rounding).

    Enforces ``B >= 16``, tile-count floor ``(B // 2) * (m // 16) >= 4 * n_sm``, and strict ``<= 45%`` live VRAM guard.
    """
    if in_pingpong or dev.type != "cuda" or B < 16 or not _pingpong_enabled():
        return False
    from fitq.convert.pipe_accel import multistream_pack_enabled
    from fitq.convert.rounding import _cuda_avail_bytes

    if not multistream_pack_enabled():
        return False
    n_sm = max(1, int(torch.cuda.get_device_properties(dev).multi_processor_count))
    half = B // 2
    if half * (m // 16) < 4 * n_sm:
        return False
    avail_b = int(_cuda_avail_bytes(dev))
    if avail_b < (4 << 30):
        return False
    est_vram = B * (m * n * 16 + n * n * 4) + (384 << 20)
    return est_vram <= int(0.45 * avail_b)


def _run_pingpong_halves(dev: torch.device, fn0, fn1, in_tensors0, in_tensors1):
    """Execute two independent halves concurrently on 2 persistent side CUDA streams with strict stream fencing."""
    from fitq.convert.pipe_accel import _ensure_cuda_linalg_initialized, get_by_code_streams

    _ensure_cuda_linalg_initialized(dev)
    main = torch.cuda.current_stream(dev)
    streams = get_by_code_streams(dev, 2)
    for st in streams:
        st.wait_stream(main)
    for t in in_tensors0:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            t.record_stream(streams[0])
    for t in in_tensors1:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            t.record_stream(streams[1])

    out: list = [None, None]
    errs: list[BaseException] = []
    lock = threading.Lock()

    def _run(slot: int, fn, st: torch.cuda.Stream) -> None:
        try:
            with torch.cuda.device(dev), torch.cuda.stream(st):
                out[slot] = fn()
        except BaseException as exc:
            with lock:
                errs.append(exc)

    t0 = threading.Thread(target=_run, args=(0, fn0, streams[0]), name="fitq-pp1s-0")
    t1 = threading.Thread(target=_run, args=(1, fn1, streams[1]), name="fitq-pp1s-1")
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    for st in streams:
        main.wait_stream(st)
    if errs:
        raise errs[0]
    return out[0], out[1]


def ldlq_multi_batched(
    jobs,
    quantize_many,
    pre_by_key: dict,
    damp: float,
    lazy: int,
    inplace_flags: Sequence[bool],
    *,
    _in_pingpong: bool = False,
) -> list[torch.Tensor]:
    """Batched uniform one-sided LDLQ over ``[B, m, n]`` using single batched ``torch.bmm`` and zero-copy fused encode."""
    from fitq.convert.enc import pmvit
    from fitq.convert.rounding import _lazy_size, hinv_chol, prepare_hessian
    from fitq.convert.trellis import _compute_amp_fp64

    B = len(jobs)
    W0, H0, q0, _ = jobs[0]
    m, n = int(W0.shape[0]), int(W0.shape[1])
    d = 16
    nb = n // d
    dev = W0.device
    cap_of = quantize_many._fitq_default_capture

    # Dual-stream ping-pong overlap (packing || rounding) on large same-code batches (0-bit exact).
    if can_pingpong_onesided(B, m, n, dev, in_pingpong=_in_pingpong):
        half = B // 2
        if jobs[0][2] is not jobs[half][2]:
            jobs_0, jobs_1 = list(jobs[:half]), list(jobs[half:])
            inp_0, inp_1 = list(inplace_flags[:half]), list(inplace_flags[half:])
            pre_0 = {k: v for k, v in pre_by_key.items()}
            pre_1 = {k: v for k, v in pre_by_key.items()}
            ts0 = [t for W_j, H_j, _, _ in jobs_0 for t in (W_j, H_j)]
            ts1 = [t for W_j, H_j, _, _ in jobs_1 for t in (W_j, H_j)]
            for pre_v in pre_0.values():
                ts0.extend(t for t in pre_v if isinstance(t, torch.Tensor))
                ts1.extend(t for t in pre_v if isinstance(t, torch.Tensor))
            r0, r1 = _run_pingpong_halves(
                dev,
                lambda: ldlq_multi_batched(jobs_0, quantize_many, pre_0, damp, lazy, inp_0, _in_pingpong=True),
                lambda: ldlq_multi_batched(jobs_1, quantize_many, pre_1, damp, lazy, inp_1, _in_pingpong=True),
                ts0,
                ts1,
            )
            pre_by_key.clear()
            if r0 is None or r1 is None:
                return None
            main = torch.cuda.current_stream(dev)
            for t in (*r0, *r1):
                if isinstance(t, torch.Tensor) and t.is_cuda:
                    t.record_stream(main)
            return list(r0) + list(r1)

    # Fit quantizers and verify fused encoder eligibility before allocating batched state
    for W, H, q, _ in jobs:
        q.fit(W.float() if W.dtype != torch.float32 else W, H)
    code = q0.code
    nsteps_code = q0.n
    probe_2d = torch.empty((B * m, d), dtype=torch.float32, device=dev)
    if not (hasattr(code, "ldlq_fused_ok") and nsteps_code in (16, 32, 64) and code.ldlq_fused_ok(probe_2d)):
        del probe_2d
        return None  # caller falls back cleanly to standard lockstep generator path
    del probe_2d

    # Prepare W_work [B, m, n], U [B, n, n] (preserving col-major (1, n) inner strides), Ubinv [B, nb, 16, 16]
    W_work = torch.empty((B, m, n), dtype=torch.float32, device=dev)
    U_all = _factor_batch(jobs, pre_by_key, n, dev)
    flags = None
    if U_all is None:
        U_all = torch.empty((B, n, n), dtype=torch.float32, device=dev).transpose(-1, -2)
    else:
        flags = _factor_flags(jobs, pre_by_key)
    Ubinv_all = torch.empty((B, nb, d, d), dtype=torch.float32, device=dev)
    W_refs: list[torch.Tensor | None] = [None] * B
    refit_fns = [getattr(j[2], "refit_row_scales", None) for j in jobs]

    for i, ((W, H, q, what), owns_flag) in enumerate(zip(jobs, inplace_flags)):
        W_in = W.float()
        need_ref = callable(refit_fns[i])
        pre = pre_by_key.get((id(H), d))
        if pre is not None:
            dead, U_i, Ubinv_i = pre
            if flags is None:
                weight_ok = bool(torch.isfinite(W_in).all())
                factor_ok = bool(torch.isfinite(U_i).all())
                inverse_ok = Ubinv_i is None or bool(torch.isfinite(Ubinv_i).all())
                has_dead = bool(dead.any())
            else:
                weight_ok, factor_ok, inverse_ok, has_dead = flags[i]
            if not weight_ok:
                raise ValueError(f"{what}: weight matrix contains non-finite values")
            if not factor_ok or not inverse_ok:
                raise ValueError(f"{what}: non-finite precomputed Hessian factor")
            W_work[i].copy_(W_in)
            if has_dead:
                W_work[i, :, dead] = 0
                if need_ref:
                    W_refs[i] = W_work[i].clone()
            elif need_ref:
                W_refs[i] = W_in
            if flags is None:
                U_all[i].copy_(U_i)
            Ubinv_all[i].copy_(Ubinv_i)
            del pre, U_i, Ubinv_i, dead
        else:
            Hd, W_prep = prepare_hessian(H, W_in, damp, inplace=False)
            if need_ref:
                W_refs[i] = W_prep.clone() if bool((torch.diagonal(H) <= 0).any()) else W_in
            W_work[i].copy_(W_prep)
            del W_prep
            U_i = hinv_chol(Hd, f"{what}: input Hessian", out_dtype=torch.float32, _assume_finite=True)
            del Hd
            Ub = U_i.view(nb, d, nb, d).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
            Ubinv_i = torch.linalg.solve_triangular(
                Ub, torch.eye(d, device=dev, dtype=U_i.dtype).expand_as(Ub).contiguous(), upper=True
            )
            if not torch.isfinite(Ubinv_i).all():
                raise ValueError(f"{what}: non-finite Hessian inverse factor")
            U_all[i].copy_(U_i)
            Ubinv_all[i].copy_(Ubinv_i)
            del U_i, Ub, Ubinv_i
    pre_by_key.clear()

    B_lazy = _lazy_size(n, d, n, lazy)
    Q_all = W_work  # Completed columns never participate in later updates.
    W1_buf = torch.empty((B, m, B_lazy), dtype=torch.float32, device=dev)
    E1_buf = torch.empty((B, m, B_lazy), dtype=torch.float32, device=dev) if B_lazy < n else None
    wb_buf = torch.empty((B, m, d), dtype=torch.float32, device=dev)
    q_buf = torch.empty((B, m, d), dtype=torch.float32, device=dev)
    diff_buf = torch.empty((B, m, d), dtype=torch.float32, device=dev)
    states_all = torch.empty((B, m // 16, nb, nsteps_code), dtype=torch.int64, device=dev)
    segs = [(j[2].tensor_name, m) for j in jobs]

    with pmvit.deferred_status(every=32, allow_split_microbatch=True) as dctx:
        # Row-grouped (G == n): fit scales once across all B matrices before block 0
        q0.fit_group(W_work.view(B * m, n), 0, scale_segments=segs)
        s_all = q0.s.view(B, m, 1)
        fnz_all = q0._floored_nz.view(B, m, 1)
        s_flat = q0.s.view(B * m)
        has_any_fnz = bool(fnz_all.any())
        for i, (_, _, q, _) in enumerate(jobs):
            q.s = s_all[i].clone()
            q._floored_nz = fnz_all[i].clone()
            q._has_floored_nz = bool(fnz_all[i].any()) if has_any_fnz else False

        wb_2d = wb_buf.view(B * m, d)
        q_2d = q_buf.view(B * m, d)
        diff_2d = diff_buf.view(B * m, d)
        fnz_2d = fnz_all.view(B * m, 1) if has_any_fnz else None

        for i1 in range(0, n, B_lazy):
            i2 = min(i1 + B_lazy, n)
            bw = i2 - i1
            W1_v = W1_buf[:, :, :bw]
            W1_v.copy_(W_work[:, :, i1:i2])
            U1 = U_all[:, i1:i2, i1:i2]
            for j in range(0, bw, d):
                col = i1 + j
                b_idx = col // d
                need_fb = (j + d < bw) or (i2 < n)
                w_sl = W1_v[:, :, j : j + d]
                q_sl = Q_all[:, :, col : col + d]
                st_sl = states_all[:, :, b_idx]
                if not has_any_fnz and hasattr(code, "encode_ldlq_strided") and code.ldlq_fused_ok(w_sl):
                    with packing_timer(dev):
                        code.encode_ldlq_strided(
                            w_sl,
                            s_all,
                            out_dec=q_sl,
                            diff_out=diff_buf if need_fb else None,
                            out_states=st_sl,
                        )
                else:
                    # Keep contiguous (16, 1) strides for encode_ldlq_fused when strided fast-path is unavailable.
                    wb_buf.copy_(w_sl)
                    with packing_timer(dev):
                        sts = code.encode_ldlq_fused(
                            wb_2d,
                            s_flat,
                            out_dec=q_2d,
                            diff_out=diff_2d if need_fb else None,
                        )
                    q_sl.copy_(q_buf)
                    st_sl.copy_(sts.view(B, m // 16, nsteps_code))
                    if has_any_fnz:
                        amp_all = _compute_amp_fp64(wb_2d, q_2d, fnz_2d)
                        dctx.record_scale_floor_amp_many(segs, amp_all)
                if need_fb:
                    e = torch.bmm(diff_buf, Ubinv_all[:, b_idx])
                    if j + d < bw:
                        W1_v[:, :, j + d :].baddbmm_(e, U1[:, j : j + d, j + d :], beta=1.0, alpha=-1.0)
                    if E1_buf is not None and i2 < n:
                        E1_buf[:, :, j : j + d].copy_(e)
            if E1_buf is not None and i2 < n:
                W_work[:, :, i2:].baddbmm_(E1_buf[:, :, :bw], U_all[:, i1:i2, i2:], beta=1.0, alpha=-1.0)

    del U1, W1_v, wb_2d, q_2d, diff_2d
    del W_work, U_all, Ubinv_all, W1_buf, E1_buf, wb_buf, q_buf, diff_buf
    for i, (_, _, q, _) in enumerate(jobs):
        cap = cap_of.get(id(q))
        if cap is not None:
            cap.states = states_all[i].contiguous()
        q.last_states = states_all[i, :, nb - 1].contiguous()

    # Batched one-sided row-scale refit across all B experts when eligible (0-bit exact with serial refit_row_scales).
    from fitq.convert.trellis import _TileTrellisQuantizer
    from fitq.convert.runtime.build import cuda_fast_ops

    ext = cuda_fast_ops(dev) if dev.type == "cuda" else None
    batched_refit_ok = (
        ext is not None
        and B >= 2
        and all(
            W_refs[i] is not None
            and isinstance(jobs[i][2], _TileTrellisQuantizer)
            and getattr(jobs[i][2], "fp32_scales", False)
            and getattr(jobs[i][2], "srow_refit", False)
            and type(jobs[i][2]).refit_row_scales is _TileTrellisQuantizer.refit_row_scales
            and getattr(jobs[i][2], "s", None) is not None
            for i in range(B)
        )
    )
    if batched_refit_ok:
        from fitq.convert.dense_row_shard import ROW_GEMM_CHUNK, mm_row_invariant

        W_ref_b = torch.stack([w.to(device=dev, dtype=torch.float32) for w in W_refs], dim=0).contiguous()
        s_old_b = torch.stack([jobs[i][2].s.reshape(m).to(device=dev, dtype=torch.float32) for i in range(B)], dim=0).contiguous()
        shared_h = all(jobs[i][1] is jobs[0][1] for i in range(1, B))
        if shared_h and m % ROW_GEMM_CHUNK == 0:
            H0_sym = jobs[0][1].to(device=dev, dtype=torch.float32)
            H0_sym = (H0_sym + H0_sym.T).mul_(0.5)
            QH_b = mm_row_invariant(Q_all.view(B * m, n), H0_sym).view(B, m, n)
        else:
            QH_b = torch.empty_like(Q_all)
            previous = None
            for i in range(B):
                Hi = jobs[i][1]
                if Hi is not previous:
                    H_sym = None
                    H_sym = Hi.to(device=dev, dtype=torch.float32)
                    H_sym = (H_sym + H_sym.T).mul_(0.5)
                    previous = Hi
                QH_b[i] = mm_row_invariant(Q_all[i], H_sym)
            del H_sym
        lo, hi = q0.SROW_REFIT_CLAMP
        f32_min = q0.FP32_NORMAL_MIN
        if QH_b.dtype == torch.float32 and QH_b.is_contiguous():
            s_flat, q_flat, _dqh, amb = ext.trellis_refit(
                QH_b.view(B * m, n), W_ref_b.view(B * m, n), Q_all.view(B * m, n), s_old_b.view(B * m),
                float(lo), float(hi), float(f32_min), False,
            )
            if not amb.item():
                from fitq.convert.trellis import apply_energy_preserving_srow, energy_preserve_srow_enabled

                do_ep = energy_preserve_srow_enabled()
                s_new_b = s_flat.view(B, m)
                Q_out_b = q_flat.view(B, m, n)
                out_fast: list[torch.Tensor] = []
                for i in range(B):
                    qi = jobs[i][2]
                    q_i = Q_out_b[i].contiguous()
                    s_i = s_new_b[i].reshape(qi.s.shape).contiguous()
                    if do_ep:
                        q_i, s_i = apply_energy_preserving_srow(
                            W_refs[i], q_i, s_i, H=jobs[i][1], h_is_sym=False, f32_min=float(f32_min),
                        )
                    qi.s = s_i
                    out_fast.append(q_i)
                return out_fast
        del W_ref_b, s_old_b, QH_b

    out: list[torch.Tensor] = []
    for i, (_, H, q, _) in enumerate(jobs):
        Q_i = Q_all[i].contiguous()
        if W_refs[i] is not None:
            Q_i = refit_fns[i](W_refs[i], H, Q_i)
        out.append(Q_i)
    return out

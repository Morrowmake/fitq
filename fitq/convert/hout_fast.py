# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fast GPU/CPU upper-triangle symmetric pack/unpack, in-place Triton SYRK accumulation, and single-read I/O for ``hout``."""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any

import torch


def hout_batch_rows() -> int:
    """Return ``FITQ_HOUT_BATCH_ROWS`` (default 1 = stock single-row; 2..8 enables batched H_out)."""
    raw = os.environ.get("FITQ_HOUT_BATCH_ROWS", "1").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def group_hout_rows(ids, mask, kl, scales, posw, *, batch_rows, chunk_rows, spans,
                    eligible, state, resuming):
    """Bind physical chunk layout before reusing any partial activations or gradients."""
    from fitq.convert.hout_plan import HoutError
    from fitq.convert.length_batches import length_order, trim_enabled

    n = len(ids)
    layout = {}
    if eligible and mask is not None and trim_enabled():
        if spans is None:
            spans = [(i, min(i + chunk_rows, n)) for i in range(0, n, chunk_rows)]
        order = length_order(mask, batch_rows, spans)
        layout = dict(batch_rows=batch_rows, order=order)
    if resuming and state.get("row_layout", {}) != layout:
        hint = "restore FITQ_HOUT_BATCH_ROWS and FITQ_TRIM_PAD" if state.get("row_layout") else "set FITQ_TRIM_PAD=0"
        raise HoutError(f"H_out row layout changed since checkpoint. Please {hint} or restart")
    state["row_layout"] = layout
    if not layout:
        return ids, mask, kl, scales, posw, range(n), None
    if order is None:
        return ids, mask, kl, scales, posw, range(n), mask
    if posw is not None:
        posw = dict(posw, sqrt=posw["sqrt"][order])
    if kl is not None:
        kl = kl[order]
    if scales is not None:
        scales = scales[order]
    vm = mask[order]
    return ids[order], vm, kl, scales, posw, order, vm


def _trimmed_layer(run, x, ids, vm):
    if vm is None:
        return run(x, ids)
    from fitq.convert.capture_accel import compute_trimmed_seq_len, pad_trimmed_output

    s = compute_trimmed_seq_len(vm, ids.shape[1])
    y = run(x[:, :s].contiguous(), ids[:, :s].contiguous())
    return pad_trimmed_output(y, ids.shape[1])


def run_batched_hout_fwd(src_iter, ids: torch.Tensor, r0: int, batch_rows: int, run_fn, done_fn, guard_fn, *, mask=None) -> None:
    """Batch ``batch_rows`` consecutive H_out forward rows into one ``arch.run_layer`` call."""
    buf_i: list[int] = []
    buf_x: list[torch.Tensor] = []

    def _flush():
        if not buf_i:
            return
        guard_fn()
        i0, i1 = buf_i[0], buf_i[-1] + 1
        x_b = buf_x[0] if len(buf_x) == 1 else torch.cat(buf_x, dim=0)
        with torch.no_grad():
            rows = slice(r0 + i0, r0 + i1)
            y_b = _trimmed_layer(run_fn, x_b, ids[rows], mask[rows] if mask is not None else None)
        for k, idx in enumerate(buf_i):
            done_fn(idx, y_b[k : k + 1])
        buf_i.clear()
        buf_x.clear()

    for i, x in enumerate(src_iter):
        buf_i.append(i)
        buf_x.append(x)
        if len(buf_i) >= batch_rows:
            _flush()
    _flush()


def run_batched_hout_bwd(
    pair_iter, ids: torch.Tensor, r0: int, batch_rows: int,
    arch, layer, l0: int, app_kw: dict, cap, fins, write_gout, record_fins: bool, guard_fn, *, mask=None,
) -> None:
    """Batch ``batch_rows`` consecutive H_out backward rows into one forward+backward pass (experts='off')."""
    buf_i: list[int] = []
    buf_x: list[torch.Tensor] = []
    buf_g: list[torch.Tensor] = []

    def _replay(x, rows):
        def run(x_b, ids_b):
            # Hook masks are chunk-local. Index both axes when dropping a padded suffix.
            cap.set_row(rows if ids_b.shape[1] == ids.shape[1] else (rows, slice(None, ids_b.shape[1])))
            return arch.run_layer(layer, l0, x_b, ids_b, **app_kw)

        with torch.enable_grad():
            return _trimmed_layer(run, x, ids[r0:][rows], mask[r0:][rows] if mask is not None else None)

    def _flush():
        if not buf_i:
            return
        guard_fn()
        act_pos = [k for k, gk in enumerate(buf_g) if bool(gk.any())]
        if not act_pos and cap.dense:
            for k, idx in enumerate(buf_i):
                g_one = buf_g[k]
                if record_fins:
                    fins.add(idx, g_one)
                if write_gout is not None:
                    write_gout.put(idx, g_one)
            buf_i.clear()
            buf_x.clear()
            buf_g.clear()
            return
        if len(act_pos) == len(buf_i) or not act_pos:
            i0, i1 = buf_i[0], buf_i[-1] + 1
            x_b = (buf_x[0] if len(buf_x) == 1 else torch.cat(buf_x, dim=0)).detach().requires_grad_(True)
            g_b = buf_g[0] if len(buf_g) == 1 else torch.cat(buf_g, dim=0)
            y_b = _replay(x_b, slice(i0, i1))
            y_b.backward(g_b)
            gx = x_b.grad
            for k, idx in enumerate(buf_i):
                g_one = gx[k : k + 1]
                if record_fins:
                    fins.add(idx, g_one)
                if write_gout is not None:
                    write_gout.put(idx, g_one)
            del y_b, g_b, x_b, gx
        else:
            x_b = (buf_x[act_pos[0]] if len(act_pos) == 1 else torch.cat([buf_x[k] for k in act_pos], dim=0)).detach().requires_grad_(True)
            g_b = buf_g[act_pos[0]] if len(act_pos) == 1 else torch.cat([buf_g[k] for k in act_pos], dim=0)
            act_rows = [buf_i[k] for k in act_pos]
            y_b = _replay(x_b, act_rows)
            y_b.backward(g_b)
            gx = x_b.grad
            gx_map = {act_pos[j]: gx[j : j + 1] for j in range(len(act_pos))}
            for k, idx in enumerate(buf_i):
                g_one = gx_map.get(k, buf_g[k])
                if record_fins:
                    fins.add(idx, g_one)
                if write_gout is not None:
                    write_gout.put(idx, g_one)
            del y_b, g_b, x_b, gx, gx_map
        buf_i.clear()
        buf_x.clear()
        buf_g.clear()

    for i, (x, g) in enumerate(pair_iter):
        buf_i.append(i)
        buf_x.append(x)
        buf_g.append(g)
        if len(buf_i) >= batch_rows:
            _flush()
    _flush()

_TRITON_OK = False
try:
    import triton
    import triton.language as tl

    _TRITON_OK = True
except ImportError:
    triton = None
    tl = None


if _TRITON_OK:

    @triton.jit
    def _pack_triu_row_kernel(
        MAT_ptr,
        OUT_ptr,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        n64 = tl.full((), N, tl.int64)
        row_off = row * n64 - (row * (row - 1)) // 2
        rem = n64 - row
        mat_base = row * n64 + row
        col_rel = tl.arange(0, BLOCK).to(tl.int64)
        n_iters = tl.cdiv(N, BLOCK)
        for it in range(n_iters):
            off = it * BLOCK + col_rel
            mask = off < rem
            val = tl.load(MAT_ptr + mat_base + off, mask=mask)
            tl.store(OUT_ptr + row_off + off, val, mask=mask)

    @triton.jit
    def _unpack_triu_tile_kernel(
        PACKED_ptr,
        OUT_ptr,
        N: tl.constexpr,
        TILE: tl.constexpr,
    ):
        ti = tl.program_id(0)
        tj = tl.program_id(1)
        if ti > tj:
            return
        n64 = tl.full((), N, tl.int64)
        r = (ti * TILE + tl.arange(0, TILE)).to(tl.int64)
        c = (tj * TILE + tl.arange(0, TILE)).to(tl.int64)
        r2 = r[:, None]
        c2 = c[None, :]
        in_b = (r2 < n64) & (c2 < n64)
        mask_u = in_b & (r2 <= c2)
        p_idx = tl.where(mask_u, r2 * n64 - (r2 * (r2 - 1)) // 2 + (c2 - r2), 0)
        val = tl.load(PACKED_ptr + p_idx, mask=mask_u)
        tl.store(OUT_ptr + r2 * n64 + c2, val, mask=mask_u)
        # Mirror strictly upper elements into strictly lower triangle without racing on diagonal.
        val_t = tl.trans(val)
        c_row = c[:, None]
        r_col = r[None, :]
        mask_l = (c_row < n64) & (r_col < n64) & (c_row > r_col)
        tl.store(OUT_ptr + c_row * n64 + r_col, val_t, mask=mask_l)

    @triton.jit
    def _syrk_add_sym_kernel(
        X_ptr,
        ACC_ptr,
        LUT_R_ptr,
        LUT_C_ptr,
        N,
        D,
        stride_xn,
        stride_xd,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_D: tl.constexpr,
        CAST_F32: tl.constexpr,
    ):
        """Fused in-place symmetric ``ACC += X^T @ X`` (lower-triangle tiles, IEEE FP32 accumulation, 0 temp matrix)."""
        pid_tri = tl.program_id(0)
        tm = tl.load(LUT_R_ptr + pid_tri)
        tn = tl.load(LUT_C_ptr + pid_tri)

        offs_m = tm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k_base = tl.arange(0, BLOCK_K)
        num_k_tiles = tl.cdiv(N, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kt in range(0, num_k_tiles):
            offs_k = kt * BLOCK_K + offs_k_base
            ptrs_m = X_ptr + offs_k[:, None] * stride_xn + offs_m[None, :] * stride_xd
            ptrs_n = X_ptr + offs_k[:, None] * stride_xn + offs_n[None, :] * stride_xd
            if EVEN_K and EVEN_D:
                xm = tl.load(ptrs_m)
                xn = tl.load(ptrs_n)
            elif EVEN_D:
                mk = (offs_k < N)[:, None]
                xm = tl.load(ptrs_m, mask=mk, other=0.0)
                xn = tl.load(ptrs_n, mask=mk, other=0.0)
            else:
                mk = (offs_k < N)[:, None]
                xm = tl.load(ptrs_m, mask=mk & (offs_m[None, :] < D), other=0.0)
                xn = tl.load(ptrs_n, mask=mk & (offs_n[None, :] < D), other=0.0)
            if CAST_F32:
                xm = xm.to(tl.float32)
                xn = xn.to(tl.float32)
            acc = tl.dot(tl.trans(xm), xn, acc, input_precision="ieee")

        in_bounds = (offs_m[:, None] < D) & (offs_n[None, :] < D)
        mask_lower = in_bounds & (offs_m[:, None] >= offs_n[None, :])
        ptrs_l = ACC_ptr + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an
        old_l = tl.load(ptrs_l, mask=mask_lower, other=0.0)
        tl.store(ptrs_l, old_l + acc, mask=mask_lower)

        acc_t = tl.trans(acc)
        in_bounds_t = (offs_n[:, None] < D) & (offs_m[None, :] < D)
        mask_upper = in_bounds_t & (offs_m[None, :] > offs_n[:, None])
        ptrs_u = ACC_ptr + offs_n[:, None] * stride_am + offs_m[None, :] * stride_an
        old_u = tl.load(ptrs_u, mask=mask_upper, other=0.0)
        tl.store(ptrs_u, old_u + acc_t, mask=mask_upper)

    @triton.jit
    def _gather_seq_sum_kernel(
        Y_ptr,
        POS_ptr,
        OUT_ptr,
        T,
        D,
        stride_yt,
        stride_yd,
        stride_pt,
        stride_pk,
        stride_ot,
        stride_od,
        K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        REVERSE: tl.constexpr,
    ):
        """Bit-exact sequential top-K gather-add in register file (0 intermediate HBM traffic)."""
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        if REVERSE:
            p0 = tl.load(POS_ptr + pid_t * stride_pt + (K - 1) * stride_pk).to(tl.int64)
            acc = tl.load(Y_ptr + p0 * stride_yt + offs_d * stride_yd, mask=mask_d, other=0)
            for step in tl.static_range(1, K):
                j = K - 1 - step
                pj = tl.load(POS_ptr + pid_t * stride_pt + j * stride_pk).to(tl.int64)
                vj = tl.load(Y_ptr + pj * stride_yt + offs_d * stride_yd, mask=mask_d, other=0)
                acc = acc + vj
        else:
            p0 = tl.load(POS_ptr + pid_t * stride_pt).to(tl.int64)
            acc = tl.load(Y_ptr + p0 * stride_yt + offs_d * stride_yd, mask=mask_d, other=0)
            for j in tl.static_range(1, K):
                pj = tl.load(POS_ptr + pid_t * stride_pt + j * stride_pk).to(tl.int64)
                vj = tl.load(Y_ptr + pj * stride_yt + offs_d * stride_yd, mask=mask_d, other=0)
                acc = acc + vj
        tl.store(OUT_ptr + pid_t * stride_ot + offs_d * stride_od, acc, mask=mask_d)


_CPU_TRIU_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16)


def _cpu_triu_view(t: torch.Tensor):
    return t.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else t.numpy()


def _use_cpu_triu_view(t: torch.Tensor, n: int) -> bool:
    return t.device.type == "cpu" and n >= 1024 and t.dtype in _CPU_TRIU_DTYPES and not t.is_neg()


def pack_sym_triu_fast(t: torch.Tensor) -> torch.Tensor:
    """Bit-exact upper-triangle pack ``[n, n] -> [n*(n+1)//2]`` (Triton on CUDA, vectorized/row-sliced on CPU)."""
    if t.ndim != 2 or t.shape[0] != t.shape[1]:
        raise ValueError(f"pack_sym_triu expects a 2-D square tensor, got shape {tuple(t.shape)}")
    n = int(t.shape[0])
    if n == 0:
        return torch.empty((0,), dtype=t.dtype, device=t.device)
    tc = t.detach().contiguous()
    from fitq.convert.runtime.compat import triton_cuda_arch_ok
    if tc.is_cuda and _TRITON_OK and triton_cuda_arch_ok(tc.device) and n >= 64 and tc.dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
        out = torch.empty((n * (n + 1) // 2,), dtype=tc.dtype, device=tc.device)
        blk = 256 if n <= 512 else 1024
        with torch.cuda.device(tc.device):
            _pack_triu_row_kernel[(n,)](tc, out, N=n, BLOCK=blk, num_warps=4 if blk == 256 else 8)
        return out
    use_view = _use_cpu_triu_view(tc, n)
    if n <= 1024 and not use_view:
        r, c = torch.triu_indices(n, n, device=tc.device)
        return tc[r, c].contiguous()
    out = torch.empty((n * (n + 1) // 2,), dtype=tc.dtype, device=tc.device)
    if use_view:
        # Both buffers are contiguous. Step along the diagonal and copy each
        # row suffix as raw bytes without creating a NumPy array per row.
        src = memoryview(_cpu_triu_view(tc)).cast("B")
        dst = memoryview(_cpu_triu_view(out)).cast("B")
        item = tc.element_size()
        width = n * item
        off = 0
        for start in range(0, len(src), (n + 1) * item):
            dst[off : off + width] = src[start : start + width]
            off += width
            width -= item
        return out
    src, dst = tc, out
    off = 0
    for i in range(n):
        k = n - i
        dst[off : off + k] = src[i, i:]
        off += k
    return out


def unpack_sym_triu_fast(packed: torch.Tensor, n: int, *, device=None) -> torch.Tensor:
    """Bit-exact upper-triangle unpack ``[n*(n+1)//2] -> [n, n]`` (optional H2D + Triton GPU unpack)."""
    ni = int(n)
    if ni < 0:
        raise ValueError(f"unpack_sym_triu: invalid dim {ni}")
    expect = ni * (ni + 1) // 2
    if packed.ndim != 1 or int(packed.numel()) != expect:
        raise ValueError(
            f"unpack_sym_triu: expected 1-D tensor of length {expect} for dim {ni}, got shape {tuple(packed.shape)}"
        )
    dst_dev = torch.device(device) if device is not None else packed.device
    if ni == 0:
        return torch.empty((0, 0), dtype=packed.dtype, device=dst_dev)
    p = packed.detach().to(device=dst_dev, non_blocking=(dst_dev.type == "cuda")).contiguous()
    from fitq.convert.runtime.compat import triton_cuda_arch_ok
    if p.is_cuda and _TRITON_OK and triton_cuda_arch_ok(dst_dev) and ni >= 64 and p.dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
        out = torch.empty((ni, ni), dtype=p.dtype, device=dst_dev)
        tile = 32
        nt = (ni + tile - 1) // tile
        with torch.cuda.device(dst_dev):
            _unpack_triu_tile_kernel[(nt, nt)](p, out, N=ni, TILE=tile, num_warps=4)
        return out
    out = torch.empty((ni, ni), dtype=p.dtype, device=dst_dev)
    use_view = _use_cpu_triu_view(p, ni)
    if ni <= 1024 and not use_view:
        r, c = torch.triu_indices(ni, ni, device=dst_dev)
        out[r, c] = p
        out[c, r] = p
        return out
    src, dst = (_cpu_triu_view(p), _cpu_triu_view(out)) if use_view else (p, out)
    off = 0
    for i in range(ni):
        k = ni - i
        dst[i, i:] = src[off : off + k]
        off += k
    blk = 128 if use_view else 256
    for i0 in range(0, ni, blk):
        i1 = min(ni, i0 + blk)
        sub = dst[i0:i1, i0:i1]
        for r_i in range(1, i1 - i0):
            sub[r_i, :r_i] = sub[:r_i, r_i]
        for j0 in range(i1, ni, blk):
            j1 = min(ni, j0 + blk)
            dst[j0:j1, i0:i1] = dst[i0:i1, j0:j1].T
    return out


def _triton_syrk_add_inplace(acc: torch.Tensor, X: torch.Tensor, *, cast_f32: bool = False) -> bool:
    """In-place ``acc [D, D] fp32 += X^T @ X`` via lower-triangle Triton kernel (sm_86 <= 64 KiB SMEM, 0 temp matrix)."""
    from fitq.convert.runtime.compat import triton_cuda_arch_ok
    if not (_TRITON_OK and X.is_cuda and triton_cuda_arch_ok(X.device) and acc.is_cuda and acc.device == X.device and acc.dtype == torch.float32 and X.ndim == 2):
        return False
    if X.dtype not in (torch.bfloat16, torch.float32):
        return False
    N, D = int(X.shape[0]), int(X.shape[1])
    if N < 64 or D < 1536:
        return False
    from fitq.convert.syrk import _get_lower_lut, syrk_mode

    if syrk_mode() == "torch":
        return False
    do_cast = bool(cast_f32 and X.dtype != torch.float32)
    if X.dtype == torch.bfloat16 and not do_cast:
        # BM=128, BN=128, BK=32, ns=3 -> 2*128*32*2*3 = 48 KiB SMEM (sm_86 safe, 0 spills)
        BM, BN, BK, nw, ns, gm = (128, 128, 32, 8, 3, 4) if D >= 2048 else (64, 64, 64, 4, 4, 8)
    else:
        # BM=128, BN=128, BK=32, ns=2 -> <= 64 KiB SMEM even with FP32 dot staging (sm_86 safe, 0 spills)
        BM, BN, BK, nw, ns, gm = (128, 128, 32, 8, 2, 4) if D >= 2048 else (64, 64, 32, 4, 3, 4)
    lut_r, lut_c = _get_lower_lut(D, BM, BN, gm, X.device)
    num_tri = int(lut_r.numel())
    even_k = (N % BK == 0)
    even_d = (D % BM == 0) and (D % BN == 0)
    with torch.cuda.device(X.device):
        _syrk_add_sym_kernel[(num_tri,)](
            X, acc, lut_r, lut_c, N, D,
            X.stride(0), X.stride(1), acc.stride(0), acc.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            EVEN_K=even_k, EVEN_D=even_d,
            CAST_F32=do_cast,
            num_warps=nw, num_stages=ns,
        )
    return True


def syrk_add_inplace(acc: torch.Tensor, X: torch.Tensor, sums: str) -> None:
    """Fast ``acc [m, m] fp32 += X^T @ X`` (IEEE FP32 FMA for ``ieee``; BF16 TC for ``bf16``/``bf16_comp``)."""
    if X.shape[0] == 0:
        return
    if sums == "ieee" or not X.is_cuda:
        # True IEEE-754 FP32 FMA accumulation (0-bit exact to addmm_f32, avoids BF16 TC 8-term truncation).
        if X.is_cuda and acc.is_cuda and acc.dtype == torch.float32:
            if X.dtype == torch.bfloat16 and _triton_syrk_add_inplace(acc, X, cast_f32=True):
                return
            Xf = X if X.dtype == torch.float32 else X.float()
            if _triton_syrk_add_inplace(acc, Xf, cast_f32=False):
                return
            acc.addmm_(Xf.T, Xf)
            return
        Xf = X.float()
        acc.addmm_(Xf.T, Xf)
        return
    if X.dtype == torch.bfloat16:
        hi, lo = X, None
    else:
        hi = X.to(torch.bfloat16)
        lo = None if sums == "bf16" else (X.float() - hi.float()).to(torch.bfloat16)
    if not _triton_syrk_add_inplace(acc, hi):
        from fitq.convert.syrk import syrk_gram
        acc.add_(syrk_gram(hi, psd_tol=None))
    if lo is not None:
        from fitq.convert.runtime.compat import mm_f32
        c = mm_f32(hi.T, lo)
        acc.add_(c)
        acc.add_(c.T)


def gather_seq_sum(
    y: torch.Tensor,
    pos: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    reverse: bool = False,
) -> torch.Tensor:
    """Bit-exact sequential sum of ``y[pos[:, j]]`` for ``j = 0..K-1`` (or ``K-1..0`` when ``reverse=True``)."""
    T, K = int(pos.shape[0]), int(pos.shape[1])
    D = int(y.shape[-1])
    if T == 0 or K == 0:
        return torch.zeros((T, D), dtype=out_dtype, device=y.device)
    from fitq.convert.runtime.compat import triton_cuda_arch_ok
    if (
        _TRITON_OK
        and y.is_cuda
        and triton_cuda_arch_ok(y.device)
        and pos.is_cuda
        and y.device == pos.device
        and y.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and out_dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= K <= 16
    ):
        acc_dt = torch.promote_types(y.dtype, out_dtype) if not reverse else y.dtype
        yc = y.to(acc_dt).contiguous() if y.dtype != acc_dt else y.contiguous()
        pc = pos.contiguous()
        out = torch.empty((T, D), dtype=acc_dt, device=yc.device)
        blk_d = 256 if D >= 256 else 128
        grid = (T, (D + blk_d - 1) // blk_d)
        with torch.cuda.device(yc.device):
            _gather_seq_sum_kernel[grid](
                yc, pc, out, T, D,
                yc.stride(0), yc.stride(1),
                pc.stride(0), pc.stride(1),
                out.stride(0), out.stride(1),
                K=K, BLOCK_D=blk_d, REVERSE=reverse,
                num_warps=4,
            )
        return out.to(out_dtype) if out.dtype != out_dtype else out
    if reverse:
        out = y.index_select(0, pos[:, K - 1])
        for j in range(K - 2, -1, -1):
            out = out + y.index_select(0, pos[:, j])
        return out.to(out_dtype)
    out = torch.zeros((T, D), dtype=out_dtype, device=y.device)
    for j in range(K):
        out = out + y.index_select(0, pos[:, j])
    return out.to(out_dtype)


class ScatterSeqSum(torch.autograd.Function):
    """Differentiable bit-exact sequential top-K sum with single-gather backward."""

    @staticmethod
    def forward(ctx, y: torch.Tensor, pos: torch.Tensor, tok: torch.Tensor, out_dtype: torch.dtype):
        ctx.save_for_backward(tok)
        ctx.y_dtype = y.dtype
        return gather_seq_sum(y, pos, out_dtype, reverse=False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (tok,) = ctx.saved_tensors
        gy = grad_out.index_select(0, tok)
        if gy.dtype != ctx.y_dtype:
            gy = gy.to(ctx.y_dtype)
        return gy, None, None, None


def load_verified_torch(
    p: Path,
    expected_sha: str | None,
    label: str,
    *,
    work_dir: Path | None = None,
    weights_only: bool | None = False,
    error_cls: type[Exception] = RuntimeError,
) -> dict[str, Any]:
    """Verify SHA-256 via GIL-free streaming digest, then deserialize via native C++ file reader."""
    if not p.exists():
        hint = f"; delete {work_dir} and the output to restart" if work_dir is not None else ""
        raise error_cls(f"{p}: {label} missing or altered{hint}")
    fd_fn = getattr(hashlib, "file_digest", None)
    with open(p, "rb") as fh:
        if fd_fn is not None:
            got = fd_fn(fh, "sha256").hexdigest()
        else:
            h = hashlib.sha256()
            buf = bytearray(1 << 20)
            mv = memoryview(buf)
            while True:
                n = fh.readinto(buf)
                if not n:
                    break
                h.update(mv[:n])
            got = h.hexdigest()
    if got != expected_sha:
        hint = f"; delete {work_dir} and the output to restart" if work_dir is not None else ""
        raise error_cls(f"{p}: {label} missing or altered{hint}")
    if weights_only is None:
        return torch.load(str(p), map_location="cpu")
    return torch.load(str(p), map_location="cpu", weights_only=weights_only)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Self-contained Triton + cuBLAS exact IEEE FP32 kernels for causal 1D
depthwise convolution and chunked gated delta rule (forward + backward).
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .ux import fast_gdn_requested

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no-triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_MASK_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _chunk_masks(device: torch.device, c: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, c)
    cached = _MASK_CACHE.get(key)
    if cached is None:
        ones = torch.ones((c, c), dtype=torch.bool, device=device)
        cached = (ones.triu(1), ones.triu(0))
        _MASK_CACHE[key] = cached
    return cached


class _ScopedMatmulIEEE:
    """Enforce exact IEEE FP32 cuBLAS SGEMM inside chunk_gdn without leaking."""

    def __init__(self):
        self.prev: bool | None = None

    def __enter__(self):
        self.prev = bool(torch.backends.cuda.matmul.allow_tf32)
        if self.prev:
            torch.backends.cuda.matmul.allow_tf32 = False
        return self

    def __exit__(self, *_exc):
        if self.prev:
            torch.backends.cuda.matmul.allow_tf32 = True
        return False


def fast_gdn_enabled(dev=None) -> bool:
    from fitq.convert.runtime.compat import triton_cuda_arch_ok
    return _HAS_TRITON and fast_gdn_requested() and triton_cuda_arch_ok(dev)


# ==============================================================================
# 1. Causal 1D Depthwise Convolution (Forward + Backward)
# ==============================================================================
if _HAS_TRITON:

    @triton.jit
    def _causal_conv1d_fwd_kernel(
        X_ptr, W_ptr, B_ptr, Y_ptr,
        stride_xb, stride_xd, stride_xs,
        stride_wd, stride_wk,
        stride_yb, stride_yd, stride_ys,
        D, S,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        K: tl.constexpr,
        BD: tl.constexpr,
        BS: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_d = pid_d * BD + tl.arange(0, BD)
        offs_s = pid_s * BS + tl.arange(0, BS)
        mask_d = offs_d < D
        mask_s = offs_s < S

        base_x = X_ptr + pid_b * stride_xb
        acc = tl.zeros((BD, BS), dtype=tl.float32)
        if HAS_BIAS:
            b = tl.load(B_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc += b[:, None]

        for k in tl.static_range(K):
            w = tl.load(W_ptr + offs_d * stride_wd + k * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
            s_in = offs_s - (K - 1 - k)
            m_in = mask_d[:, None] & (s_in[None, :] >= 0) & (s_in[None, :] < S)
            x_val = tl.load(
                base_x + offs_d[:, None] * stride_xd + s_in[None, :] * stride_xs,
                mask=m_in,
                other=0.0,
            ).to(tl.float32)
            acc += x_val * w[:, None]

        if APPLY_SILU:
            # Match PyTorch F.conv1d(weight.dtype) -> F.silu rounding when inputs are bf16/fp16
            acc = acc.to(Y_ptr.dtype.element_ty).to(tl.float32)
            acc = acc * tl.sigmoid(acc)

        m_out = mask_d[:, None] & mask_s[None, :]
        tl.store(
            Y_ptr + pid_b * stride_yb + offs_d[:, None] * stride_yd + offs_s[None, :] * stride_ys,
            acc,
            mask=m_out,
        )

    @triton.jit
    def _causal_conv1d_bwd_kernel(
        X_ptr, W_ptr, B_ptr, DY_ptr, DX_ptr, DW_part_ptr, DB_part_ptr,
        stride_xb, stride_xd, stride_xs,
        stride_wd, stride_wk,
        stride_dyb, stride_dyd, stride_dys,
        stride_dxb, stride_dxd, stride_dxs,
        stride_dwp_b, stride_dwp_sb, stride_dwp_d, stride_dwp_k,
        stride_dbp_b, stride_dbp_sb, stride_dbp_d,
        D, S,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DW: tl.constexpr,
        NEED_DB: tl.constexpr,
        K: tl.constexpr,
        BD: tl.constexpr,
        BS: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_d = pid_d * BD + tl.arange(0, BD)
        offs_s = pid_s * BS + tl.arange(0, BS)
        mask_d = offs_d < D
        mask_s = offs_s < S

        base_x = X_ptr + pid_b * stride_xb
        base_dy = DY_ptr + pid_b * stride_dyb

        bias_v = tl.zeros((BD,), dtype=tl.float32)
        if HAS_BIAS:
            bias_v = tl.load(B_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        dx_acc = tl.zeros((BD, BS), dtype=tl.float32)

        for r in tl.static_range(K):
            s_out = offs_s + r
            m_out = mask_d[:, None] & (s_out[None, :] < S)
            dy_val = tl.load(
                base_dy + offs_d[:, None] * stride_dyd + s_out[None, :] * stride_dys,
                mask=m_out,
                other=0.0,
            ).to(tl.float32)

            if APPLY_SILU:
                pre = tl.zeros((BD, BS), dtype=tl.float32) + bias_v[:, None]
                for j in tl.static_range(K):
                    wj = tl.load(W_ptr + offs_d * stride_wd + j * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
                    s_in = s_out - (K - 1 - j)
                    m_in = m_out & (s_in[None, :] >= 0)
                    xv = tl.load(
                        base_x + offs_d[:, None] * stride_xd + s_in[None, :] * stride_xs,
                        mask=m_in,
                        other=0.0,
                    ).to(tl.float32)
                    pre += xv * wj[:, None]
                pre = pre.to(DY_ptr.dtype.element_ty).to(tl.float32)
                sig = tl.sigmoid(pre)
                d_pre = dy_val * (sig * (1.0 + pre * (1.0 - sig)))
            else:
                d_pre = dy_val

            d_pre = tl.where(m_out, d_pre, 0.0)

            if NEED_DX:
                k_match = K - 1 - r
                wk = tl.load(W_ptr + offs_d * stride_wd + k_match * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
                dx_acc += d_pre * wk[:, None]

            if r == 0:
                if NEED_DB:
                    db_v = tl.sum(d_pre, axis=1)
                    tl.store(
                        DB_part_ptr + pid_b * stride_dbp_b + pid_s * stride_dbp_sb + offs_d * stride_dbp_d,
                        db_v,
                        mask=mask_d,
                    )
                if NEED_DW:
                    for k in tl.static_range(K):
                        s_in = offs_s - (K - 1 - k)
                        m_in = mask_d[:, None] & mask_s[None, :] & (s_in[None, :] >= 0)
                        xv = tl.load(
                            base_x + offs_d[:, None] * stride_xd + s_in[None, :] * stride_xs,
                            mask=m_in,
                            other=0.0,
                        ).to(tl.float32)
                        dw_v = tl.sum(d_pre * xv, axis=1)
                        tl.store(
                            DW_part_ptr
                            + pid_b * stride_dwp_b
                            + pid_s * stride_dwp_sb
                            + offs_d * stride_dwp_d
                            + k * stride_dwp_k,
                            dw_v,
                            mask=mask_d,
                        )

        if NEED_DX:
            m_dx = mask_d[:, None] & mask_s[None, :]
            tl.store(
                DX_ptr + pid_b * stride_dxb + offs_d[:, None] * stride_dxd + offs_s[None, :] * stride_dxs,
                dx_acc,
                mask=m_dx,
            )


class _CausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, apply_silu: bool):
        B, D, S = x.shape
        K = int(weight.shape[-1])
        # Preserve channel-last [B, S, D].transpose(1, 2) layout so caller's .transpose(1, 2) is zero-copy contiguous
        if x.stride(1) == 1:
            out = torch.empty((B, S, D), device=x.device, dtype=x.dtype).transpose(1, 2)
        else:
            out = torch.empty_like(x)
        BD, BS = 64, 64
        grid = (B, triton.cdiv(D, BD), triton.cdiv(S, BS))
        _causal_conv1d_fwd_kernel[grid](
            x, weight, bias if bias is not None else weight, out,
            x.stride(0), x.stride(1), x.stride(2),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            D, S,
            HAS_BIAS=(bias is not None),
            APPLY_SILU=apply_silu,
            K=K, BD=BD, BS=BS,
            num_warps=4,
        )
        ctx.save_for_backward(x, weight, bias)
        ctx.apply_silu = apply_silu
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        B, D, S = x.shape
        K = int(weight.shape[-1])
        need_dx, need_dw, need_db = ctx.needs_input_grad[0], ctx.needs_input_grad[1], (
            bias is not None and ctx.needs_input_grad[2]
        )
        BD, BS = 64, 64
        ns = triton.cdiv(S, BS)
        if need_dx:
            if x.stride(1) == 1:
                dx = torch.empty((B, S, D), device=x.device, dtype=x.dtype).transpose(1, 2)
            else:
                dx = torch.empty_like(x)
        else:
            dx = x  # dummy
        dw_part = torch.empty((B, ns, D, K), device=x.device, dtype=torch.float32) if need_dw else weight
        db_part = torch.empty((B, ns, D), device=x.device, dtype=torch.float32) if need_db else weight
        grid = (B, triton.cdiv(D, BD), ns)
        _causal_conv1d_bwd_kernel[grid](
            x, weight, bias if bias is not None else weight, dy, dx, dw_part, db_part,
            x.stride(0), x.stride(1), x.stride(2),
            weight.stride(0), weight.stride(1),
            dy.stride(0), dy.stride(1), dy.stride(2),
            dx.stride(0), dx.stride(1), dx.stride(2),
            dw_part.stride(0) if need_dw else 0,
            dw_part.stride(1) if need_dw else 0,
            dw_part.stride(2) if need_dw else 0,
            dw_part.stride(3) if need_dw else 0,
            db_part.stride(0) if need_db else 0,
            db_part.stride(1) if need_db else 0,
            db_part.stride(2) if need_db else 0,
            D, S,
            HAS_BIAS=(bias is not None),
            APPLY_SILU=ctx.apply_silu,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            NEED_DB=need_db,
            K=K, BD=BD, BS=BS,
            num_warps=4,
        )
        grad_x = dx if need_dx else None
        grad_w = dw_part.sum(dim=(0, 1)).to(weight.dtype) if need_dw else None
        grad_b = db_part.sum(dim=(0, 1)).to(bias.dtype) if need_db else None
        return grad_x, grad_w, grad_b, None


def _torch_causal_conv1d_fallback(hidden_states, weight, bias=None, activation=None, **kwargs):
    """Depthwise causal convolution for unsupported devices and widths."""
    act = None if activation is None else str(activation).lower()
    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1
    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if act in ("silu", "swish"):
        out = F.silu(out)
    elif act is not None:
        from transformers.activations import ACT2FN
        out = ACT2FN[act](out)
    return out.to(hidden_states.dtype)


def fast_causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    **kwargs,
) -> torch.Tensor:
    """Drop-in Triton replacement for transformers ``causal_conv1d_fn``."""
    act = None if activation is None else str(activation).lower()
    if (
        not fast_gdn_enabled()
        or not hidden_states.is_cuda
        or hidden_states.ndim != 3
        or weight.ndim != 2
        or weight.shape[-1] > 8
        or act not in (None, "silu", "swish")
        or kwargs.get("cu_seqlens") is not None
        or kwargs.get("seq_idx") is not None
    ):
        return _torch_causal_conv1d_fallback(hidden_states, weight, bias, activation, **kwargs)
    return _CausalConv1dFn.apply(hidden_states, weight, bias, act in ("silu", "swish"))


# ==============================================================================
# 2. Chunked Gated Delta Rule (Forward + Backward, C=64, Exact IEEE FP32)
# ==============================================================================
if _HAS_TRITON:

    @triton.jit
    def _inv_16x16_unit_lower(M):
        """Exact IEEE FP32 inverse of (I + M) for strictly lower-triangular 16x16 M."""
        offs = tl.arange(0, 16)
        A = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)
        for r in range(1, 16):
            m_row = tl.sum(tl.where(offs[:, None] == r, M, 0.0), axis=0)
            new_row = -tl.sum(m_row[:, None] * A, axis=0)
            row_val = tl.where(offs == r, 1.0, new_row)
            A = tl.where(offs[:, None] == r, row_val[None, :], A)
        return A

    @triton.jit
    def _gdn_ut_inv_from_m_kernel(
        M_ptr, A_ptr,
        stride_m_b, stride_m_r, stride_m_c,
        stride_a_b, stride_a_r, stride_a_c,
    ):
        """Exact IEEE FP32 64x64 unit-lower inverse A = (I + tril(M, -1))^{-1} in SRAM.

        M [NBH, 64, 64] is precomputed via batched cuBLAS IEEE SGEMM so this kernel
        only executes four 16x16 forward-substitutions + six 16x16 block merges.
        """
        pid = tl.program_id(0)
        base_m = M_ptr + pid * stride_m_b
        base_a = A_ptr + pid * stride_a_b

        o16 = tl.arange(0, 16)
        stril = o16[:, None] > o16[None, :]

        # Diagonal 16x16 blocks (strictly lower triangular)
        M00 = tl.where(stril, tl.load(base_m + o16[:, None] * stride_m_r + o16[None, :] * stride_m_c).to(tl.float32), 0.0)
        M11 = tl.where(stril, tl.load(base_m + (o16 + 16)[:, None] * stride_m_r + (o16 + 16)[None, :] * stride_m_c).to(tl.float32), 0.0)
        M22 = tl.where(stril, tl.load(base_m + (o16 + 32)[:, None] * stride_m_r + (o16 + 32)[None, :] * stride_m_c).to(tl.float32), 0.0)
        M33 = tl.where(stril, tl.load(base_m + (o16 + 48)[:, None] * stride_m_r + (o16 + 48)[None, :] * stride_m_c).to(tl.float32), 0.0)

        D0 = _inv_16x16_unit_lower(M00)
        D1 = _inv_16x16_unit_lower(M11)
        D2 = _inv_16x16_unit_lower(M22)
        D3 = _inv_16x16_unit_lower(M33)

        # Off-diagonal lower 16x16 blocks
        M10 = tl.load(base_m + (o16 + 16)[:, None] * stride_m_r + o16[None, :] * stride_m_c).to(tl.float32)
        M20 = tl.load(base_m + (o16 + 32)[:, None] * stride_m_r + o16[None, :] * stride_m_c).to(tl.float32)
        M21 = tl.load(base_m + (o16 + 32)[:, None] * stride_m_r + (o16 + 16)[None, :] * stride_m_c).to(tl.float32)
        M30 = tl.load(base_m + (o16 + 48)[:, None] * stride_m_r + o16[None, :] * stride_m_c).to(tl.float32)
        M31 = tl.load(base_m + (o16 + 48)[:, None] * stride_m_r + (o16 + 16)[None, :] * stride_m_c).to(tl.float32)
        M32 = tl.load(base_m + (o16 + 48)[:, None] * stride_m_r + (o16 + 32)[None, :] * stride_m_c).to(tl.float32)

        # Exact IEEE FP32 64x64 block-triangular merge
        A10 = -tl.dot(D1, tl.dot(M10, D0, input_precision="ieee"), input_precision="ieee")
        A21 = -tl.dot(D2, tl.dot(M21, D1, input_precision="ieee"), input_precision="ieee")
        A32 = -tl.dot(D3, tl.dot(M32, D2, input_precision="ieee"), input_precision="ieee")
        A20 = -tl.dot(
            D2,
            tl.dot(M20, D0, input_precision="ieee") + tl.dot(M21, A10, input_precision="ieee"),
            input_precision="ieee",
        )
        A31 = -tl.dot(
            D3,
            tl.dot(M31, D1, input_precision="ieee") + tl.dot(M32, A21, input_precision="ieee"),
            input_precision="ieee",
        )
        A30 = -tl.dot(
            D3,
            tl.dot(M30, D0, input_precision="ieee")
            + tl.dot(M31, A10, input_precision="ieee")
            + tl.dot(M32, A20, input_precision="ieee"),
            input_precision="ieee",
        )

        Z = tl.zeros((16, 16), dtype=tl.float32)

        tl.store(base_a + o16[:, None] * stride_a_r + o16[None, :] * stride_a_c, D0)
        tl.store(base_a + o16[:, None] * stride_a_r + (o16 + 16)[None, :] * stride_a_c, Z)
        tl.store(base_a + o16[:, None] * stride_a_r + (o16 + 32)[None, :] * stride_a_c, Z)
        tl.store(base_a + o16[:, None] * stride_a_r + (o16 + 48)[None, :] * stride_a_c, Z)

        tl.store(base_a + (o16 + 16)[:, None] * stride_a_r + o16[None, :] * stride_a_c, A10)
        tl.store(base_a + (o16 + 16)[:, None] * stride_a_r + (o16 + 16)[None, :] * stride_a_c, D1)
        tl.store(base_a + (o16 + 16)[:, None] * stride_a_r + (o16 + 32)[None, :] * stride_a_c, Z)
        tl.store(base_a + (o16 + 16)[:, None] * stride_a_r + (o16 + 48)[None, :] * stride_a_c, Z)

        tl.store(base_a + (o16 + 32)[:, None] * stride_a_r + o16[None, :] * stride_a_c, A20)
        tl.store(base_a + (o16 + 32)[:, None] * stride_a_r + (o16 + 16)[None, :] * stride_a_c, A21)
        tl.store(base_a + (o16 + 32)[:, None] * stride_a_r + (o16 + 32)[None, :] * stride_a_c, D2)
        tl.store(base_a + (o16 + 32)[:, None] * stride_a_r + (o16 + 48)[None, :] * stride_a_c, Z)

        tl.store(base_a + (o16 + 48)[:, None] * stride_a_r + o16[None, :] * stride_a_c, A30)
        tl.store(base_a + (o16 + 48)[:, None] * stride_a_r + (o16 + 16)[None, :] * stride_a_c, A31)
        tl.store(base_a + (o16 + 48)[:, None] * stride_a_r + (o16 + 32)[None, :] * stride_a_c, A32)
        tl.store(base_a + (o16 + 48)[:, None] * stride_a_r + (o16 + 48)[None, :] * stride_a_c, D3)


def _l2norm_bwd(x: torch.Tensor, dy: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)
    y = x * inv_norm
    return inv_norm * (dy - y * (dy * y).sum(dim=-1, keepdim=True))


class _ChunkGatedDeltaRuleFn(torch.autograd.Function):
    """Exact IEEE FP32 chunked gated delta rule (forward + custom reverse-mode backward).

    Combines:
    - Batched exact IEEE FP32 cuBLAS SGEMMs for all parallel intra-chunk / inter-chunk ops,
    - SRAM-resident Triton exact IEEE FP32 64x64 unit-lower inverse (replacing slow
      ``solve_triangular`` + autograd through triangular solves),
    - Zero-autograd L2-resident in-place ``baddbmm`` inter-chunk state scan (the recurrent
      state [BH, K, V] is only 2-4 MB, staying resident in L2 cache while running hand-tuned
      cuBLAS IEEE FP32 SGEMM).
    """

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm: bool,
    ):
        init_dtype = query.dtype
        B, S, H, K_DIM = query.shape
        V_DIM = value.shape[-1]
        C = 64
        pad = (C - S % C) % C
        T = S + pad
        N = T // C
        BH = B * H
        scale = float(K_DIM) ** -0.5
        need_grad = any(t is not None and t.requires_grad for t in (query, key, value, g, beta, initial_state))

        # Contiguous FP32 [B, H, T, ...] matching reference torch_chunk_gated_delta_rule
        q_raw = query.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        k_raw = key.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        v_f = value.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        b_f = beta.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        g_f = g.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)

        if use_qk_l2norm:
            q_n = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)
            k_n = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
        else:
            q_n, k_n = q_raw, k_raw

        q_s = q_n * scale
        if pad:
            q_s = F.pad(q_s, (0, 0, 0, pad))
            k_n = F.pad(k_n, (0, 0, 0, pad))
            v_f = F.pad(v_f, (0, 0, 0, pad))
            b_f = F.pad(b_f, (0, pad))
            g_f = F.pad(g_f, (0, pad))

        # Layout [N, BH, C, D] so every chunk slice [BH, C, D] is contiguous for torch.bmm / baddbmm
        q_c = q_s.reshape(BH, N, C, K_DIM).transpose(0, 1).contiguous()
        k_c = k_n.reshape(BH, N, C, K_DIM).transpose(0, 1).contiguous()
        v_c = v_f.reshape(BH, N, C, V_DIM).transpose(0, 1).contiguous()
        b_c = b_f.reshape(BH, N, C).transpose(0, 1).contiguous()
        g_cum = g_f.reshape(BH, N, C).cumsum(dim=-1).transpose(0, 1).contiguous()

        upper, stril_upper = _chunk_masks(query.device, C)

        with _ScopedMatmulIEEE():
            exp_g = g_cum.exp()
            p_dec = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
            k_beta = k_c * b_c.unsqueeze(-1)
            M = torch.matmul(k_beta, k_c.transpose(-1, -2)) * p_dec

            # Stage 1a: exact IEEE FP32 64x64 unit-lower inverse A = (I + tril(M, -1))^{-1}
            A = torch.empty_like(M)
            M_flat = M.reshape(N * BH, C, C)
            A_flat = A.reshape(N * BH, C, C)
            _gdn_ut_inv_from_m_kernel[(N * BH,)](
                M_flat, A_flat,
                M_flat.stride(0), M_flat.stride(1), M_flat.stride(2),
                A_flat.stride(0), A_flat.stride(1), A_flat.stride(2),
                num_warps=4,
            )

            # Stage 1b: w = A @ (k * beta * exp(g_cum)), u = A @ (v * beta)
            kb_exp = k_beta * exp_g.unsqueeze(-1)
            v_beta = v_c * b_c.unsqueeze(-1)
            w = torch.matmul(A, kb_exp)
            u = torch.matmul(A, v_beta)

            # Stage 2: L2-resident in-place exact IEEE cuBLAS baddbmm state scan
            g_last = g_cum[..., -1:]
            k_dec_t = (k_c * (g_last - g_cum).exp().unsqueeze(-1)).transpose(-1, -2).contiguous()
            exp_gl = g_last.exp().unsqueeze(-1)  # [N, BH, 1, 1]
            q_dec = q_c * exp_g.unsqueeze(-1)

            if initial_state is None:
                h = torch.zeros((BH, K_DIM, V_DIM), device=query.device, dtype=torch.float32)
            else:
                h = initial_state.reshape(BH, K_DIM, V_DIM).to(torch.float32).clone().contiguous()

            v_new = torch.empty((N, BH, C, V_DIM), device=query.device, dtype=torch.float32)

            if need_grad:
                h_all = torch.empty((N, BH, K_DIM, V_DIM), device=query.device, dtype=torch.float32)
                for i in range(N):
                    h_all[i].copy_(h)
                    vn = torch.baddbmm(u[i], w[i], h, beta=1.0, alpha=-1.0)
                    v_new[i].copy_(vn)
                    h.mul_(exp_gl[i]).baddbmm_(k_dec_t[i], vn)
                attn = torch.matmul(q_c, k_c.transpose(-1, -2)) * p_dec
                out_c = torch.matmul(q_dec, h_all) + torch.matmul(attn, v_new)
            else:
                # Inference / capture / eval path: skip 64MB h_all allocation & read h directly from L2
                out_c = torch.empty((N, BH, C, V_DIM), device=query.device, dtype=torch.float32)
                for i in range(N):
                    vn = torch.baddbmm(u[i], w[i], h, beta=1.0, alpha=-1.0)
                    v_new[i].copy_(vn)
                    torch.bmm(q_dec[i], h, out=out_c[i])
                    h.mul_(exp_gl[i]).baddbmm_(k_dec_t[i], vn)
                attn = torch.matmul(q_c, k_c.transpose(-1, -2)) * p_dec
                out_c.add_(torch.matmul(attn, v_new))

        out = out_c.transpose(0, 1).reshape(B, H, T, V_DIM)[:, :, :S].transpose(1, 2).to(
            init_dtype, memory_format=torch.contiguous_format
        )
        final_state = h.reshape(B, H, K_DIM, V_DIM) if output_final_state else None
        if need_grad:
            ctx.save_for_backward(
                q_raw if use_qk_l2norm else torch.empty(0, device=query.device),
                k_raw if use_qk_l2norm else torch.empty(0, device=query.device),
                q_c, k_c, v_c, b_c, g_cum, A, w, u, h_all, v_new, M,
            )
            ctx.meta = (
                B, S, H, K_DIM, V_DIM, pad, init_dtype, g.dtype, beta.dtype,
                initial_state.dtype if initial_state is not None else torch.float32,
                use_qk_l2norm, initial_state is not None,
            )
        return out, final_state

    @staticmethod
    def backward(ctx, do_in: torch.Tensor, dhf_in: torch.Tensor | None):
        q_raw, k_raw, q_c, k_c, v_c, b_c, g_cum, A, w, u, h_all, v_new, M = ctx.saved_tensors
        (B, S, H, K_DIM, V_DIM, pad, init_dtype, g_dtype, b_dtype, h0_dtype,
         use_qk_l2norm, has_h0) = ctx.meta
        C = 64
        T = S + pad
        N = T // C
        BH = B * H
        scale = float(K_DIM) ** -0.5

        do_f = do_in.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        if pad:
            do_f = F.pad(do_f, (0, 0, 0, pad))
        do_c = do_f.reshape(BH, N, C, V_DIM).transpose(0, 1).contiguous()

        upper, stril_upper = _chunk_masks(q_c.device, C)

        with _ScopedMatmulIEEE():
            exp_g = g_cum.exp()
            g_last = g_cum[..., -1:]
            exp_gl_m_g = (g_last - g_cum).exp()
            exp_gl = g_last.squeeze(-1).exp()
            exp_gl_4 = exp_gl.unsqueeze(-1).unsqueeze(-1)
            q_dec = q_c * exp_g.unsqueeze(-1)
            k_dec = k_c * exp_gl_m_g.unsqueeze(-1)
            w_t = w.transpose(-1, -2).contiguous()

            p_dec = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
            attn = torch.matmul(q_c, k_c.transpose(-1, -2)) * p_dec

            # Pre-scan parallel batched GEMMs
            dv_o = torch.matmul(attn.transpose(-1, -2), do_c)
            dh_o = torch.matmul(q_dec.transpose(-1, -2), do_c)

            if dhf_in is None:
                dh = torch.zeros((BH, K_DIM, V_DIM), device=q_c.device, dtype=torch.float32)
            else:
                dh = dhf_in.reshape(BH, K_DIM, V_DIM).to(torch.float32).clone().contiguous()

            dv_new = torch.empty((N, BH, C, V_DIM), device=q_c.device, dtype=torch.float32)
            dh_out = torch.empty((N, BH, K_DIM, V_DIM), device=q_c.device, dtype=torch.float32)

            # L2-resident in-place reverse inter-chunk state scan
            for i in range(N - 1, -1, -1):
                dh_out[i].copy_(dh)
                dvn = torch.baddbmm(dv_o[i], k_dec[i], dh)
                dv_new[i].copy_(dvn)
                dh.mul_(exp_gl_4[i]).add_(dh_o[i]).baddbmm_(w_t[i], dvn, beta=1.0, alpha=-1.0)

            # Stage 3 grads
            dq_dec = torch.matmul(do_c, h_all.transpose(-1, -2))
            dq_c = dq_dec * exp_g.unsqueeze(-1)
            dg_cum = (dq_dec * q_dec).sum(dim=-1)

            d_attn = torch.matmul(do_c, v_new.transpose(-1, -2)).masked_fill(upper, 0.0)
            d_qk = d_attn * p_dec
            dq_c = dq_c + torch.matmul(d_qk, k_c)
            dk_c = torch.matmul(d_qk.transpose(-1, -2), q_c)

            attn_gp = d_attn * attn
            dg_cum = dg_cum + attn_gp.sum(dim=-1) - attn_gp.sum(dim=-2)

            # Stage 2 grads
            dk_dec = torch.matmul(v_new, dh_out.transpose(-1, -2))
            dk_c = dk_c + dk_dec * exp_gl_m_g.unsqueeze(-1)
            k_dec_dot = (dk_dec * k_dec).sum(dim=-1)
            dg_cum = dg_cum - k_dec_dot
            dg_last_scalar = (dh_out * h_all).sum(dim=(-1, -2)) * exp_gl + k_dec_dot.sum(dim=-1)
            dg_cum[..., -1] = dg_cum[..., -1] + dg_last_scalar

            dw = -torch.matmul(dv_new, h_all.transpose(-1, -2))
            du = dv_new

            # Stage 1 grads: u = A @ (v*beta), w = A @ (k*beta*exp(g)), A = (I + tril(M, -1))^{-1}
            AT = A.transpose(-1, -2)
            dv_beta = torch.matmul(AT, du)
            dk_beta_exp = torch.matmul(AT, dw)

            dM = -(
                torch.matmul(dv_beta, u.transpose(-1, -2)) + torch.matmul(dk_beta_exp, w.transpose(-1, -2))
            ).masked_fill(stril_upper, 0.0)
            p_dec_s = p_dec.masked_fill(stril_upper, 0.0)
            d_kbk = dM * p_dec_s

            k_beta = k_c * b_c.unsqueeze(-1)
            dk_beta = dk_beta_exp * exp_g.unsqueeze(-1) + torch.matmul(d_kbk, k_c)
            dk_c = dk_c + torch.matmul(d_kbk.transpose(-1, -2), k_beta) + dk_beta * b_c.unsqueeze(-1)

            dv_c = dv_beta * b_c.unsqueeze(-1)
            db_c = (dv_beta * v_c).sum(dim=-1) + (dk_beta * k_c).sum(dim=-1)

            # Reuse saved M (masked strictly lower) to skip redundant k_beta @ k_c^T GEMM
            M_gp = dM * M.masked_fill(stril_upper, 0.0)
            dg_cum = (
                dg_cum
                + (dk_beta_exp * (k_beta * exp_g.unsqueeze(-1))).sum(dim=-1)
                + M_gp.sum(dim=-1)
                - M_gp.sum(dim=-2)
            )

        dg_c = dg_cum.flip(-1).cumsum(-1).flip(-1)

        dq_f = dq_c.transpose(0, 1).reshape(B, H, T, K_DIM)[:, :, :S] * scale
        dk_f = dk_c.transpose(0, 1).reshape(B, H, T, K_DIM)[:, :, :S]
        dv_f = dv_c.transpose(0, 1).reshape(B, H, T, V_DIM)[:, :, :S]
        db_f = db_c.transpose(0, 1).reshape(B, H, T)[:, :, :S]
        dg_f = dg_c.transpose(0, 1).reshape(B, H, T)[:, :, :S]

        if use_qk_l2norm:
            dq_f = _l2norm_bwd(q_raw, dq_f, eps=1e-6)
            dk_f = _l2norm_bwd(k_raw, dk_f, eps=1e-6)

        save_dh0 = has_h0 and ctx.needs_input_grad[5]
        grad_q = dq_f.transpose(1, 2).to(init_dtype) if ctx.needs_input_grad[0] else None
        grad_k = dk_f.transpose(1, 2).to(init_dtype) if ctx.needs_input_grad[1] else None
        grad_v = dv_f.transpose(1, 2).to(init_dtype) if ctx.needs_input_grad[2] else None
        grad_g = dg_f.transpose(1, 2).to(g_dtype) if ctx.needs_input_grad[3] else None
        grad_b = db_f.transpose(1, 2).to(b_dtype) if ctx.needs_input_grad[4] else None
        grad_h0 = dh.reshape(B, H, K_DIM, V_DIM).to(h0_dtype) if save_dh0 else None
        return grad_q, grad_k, grad_v, grad_g, grad_b, grad_h0, None, None


def _can_use_fast_chunk_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    chunk_size: int,
    kwargs: dict[str, Any],
) -> bool:
    if not fast_gdn_enabled():
        return False
    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        return False
    if chunk_size != 64:
        return False
    if kwargs.get("cu_seqlens") is not None or kwargs.get("seq_idx") is not None:
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    if query.shape[2] != key.shape[2] or query.shape[2] != value.shape[2]:
        return False
    return True


def make_fast_chunk_gdn(fallback_fn):
    """Wrap a transformers ``torch_chunk_gated_delta_rule`` with the exact-FP32 kernel."""

    def _wrapped(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        chunk_size: int = 64,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        **kwargs,
    ):
        if not _can_use_fast_chunk_gdn(query, key, value, chunk_size, kwargs):
            return fallback_fn(
                query, key, value, g, beta,
                chunk_size=chunk_size,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                **kwargs,
            )
        return _ChunkGatedDeltaRuleFn.apply(
            query, key, value, g, beta,
            initial_state, bool(output_final_state), bool(use_qk_l2norm_in_kernel),
        )

    _wrapped._fitq_fast_gdn = True  # type: ignore[attr-defined]
    _wrapped._fitq_fallback = fallback_fn  # type: ignore[attr-defined]
    return _wrapped


def make_fast_causal_conv1d(fallback_fn):
    """Wrap a transformers ``causal_conv1d_fn`` with the self-contained Triton kernel."""

    def _wrapped(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
        **kwargs,
    ):
        act = None if activation is None else str(activation).lower()
        if (
            not fast_gdn_enabled()
            or not hidden_states.is_cuda
            or hidden_states.ndim != 3
            or weight.ndim != 2
            or weight.shape[-1] > 8
            or act not in (None, "silu", "swish")
            or kwargs.get("cu_seqlens") is not None
            or kwargs.get("seq_idx") is not None
        ):
            return fallback_fn(hidden_states, weight, bias=bias, activation=activation, **kwargs)
        return _CausalConv1dFn.apply(hidden_states, weight, bias, act in ("silu", "swish"))

    _wrapped._fitq_fast_gdn = True  # type: ignore[attr-defined]
    _wrapped._fitq_fallback = fallback_fn  # type: ignore[attr-defined]
    return _wrapped


def install_fast_gdn(modeling_module: Any) -> dict[str, bool]:
    """Patch ``causal_conv1d_fn``, ``torch_chunk_gated_delta_rule``, and ``chunk_gated_delta_rule`` in-place.

    Use the reference PyTorch functions even when Transformers imported other kernels.
    """
    applied = {
        "causal_conv1d_fn": False,
        "torch_chunk_gated_delta_rule": False,
        "chunk_gated_delta_rule": False,
    }
    if modeling_module is None:
        return applied

    enabled = fast_gdn_enabled()
    cc = getattr(modeling_module, "causal_conv1d_fn", None)
    if hasattr(modeling_module, "causal_conv1d_fn") and not getattr(cc, "_fitq_fast_gdn", False):
        if enabled:
            modeling_module.causal_conv1d_fn = make_fast_causal_conv1d(_torch_causal_conv1d_fallback)
            applied["causal_conv1d_fn"] = True
        elif callable(cc):
            # Some Transformers versions call this binding unconditionally.
            modeling_module.causal_conv1d_fn = _torch_causal_conv1d_fallback

    gdn = getattr(modeling_module, "torch_chunk_gated_delta_rule", None)
    if callable(gdn):
        if enabled and not getattr(gdn, "_fitq_fast_gdn", False):
            modeling_module.torch_chunk_gated_delta_rule = make_fast_chunk_gdn(gdn)
            applied["torch_chunk_gated_delta_rule"] = True
        if callable(getattr(modeling_module, "chunk_gated_delta_rule", None)):
            replacement = modeling_module.torch_chunk_gated_delta_rule
            if modeling_module.chunk_gated_delta_rule is not replacement:
                modeling_module.chunk_gated_delta_rule = replacement
                applied["chunk_gated_delta_rule"] = enabled

    return applied

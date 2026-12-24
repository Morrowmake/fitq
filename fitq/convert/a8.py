# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical FORMAT.md §9.2 A8 dynamic activation quantization and module bindings.

Kept strictly independent of ``fitq.eval`` and ``fitq.text.ingest`` so both evaluation
and sensitivity probing share identical A8 quantization behavior.
"""
from __future__ import annotations

import contextlib
import threading
import types
from typing import TYPE_CHECKING, Any
import weakref

from fitq._lazy import lazy_torch, lazy_torch_functional, lazy_torch_nn

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
else:
    torch: Any = lazy_torch()
    nn: Any = lazy_torch_nn()
    F: Any = lazy_torch_functional()

from fitq.convert.roles import PACKED_ROLES
from fitq.format.hadamard import RHT, name_seed, pow2_block

A8_BLOCK_SIZE_20 = 128

_A8_MEMO = threading.local()


def a8_block_size_for(fmt: str | None, meta: dict[str, Any] | None = None) -> int | None:
    """Return A8 block size: explicit ``meta['a8_block_size']`` when present, else ``128`` for FITQ 2.0."""
    if isinstance(meta, dict) and "a8_block_size" in meta:
        v = meta["a8_block_size"]
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or v < 16 or (v & (v - 1)) != 0:
            raise ValueError(f"meta.a8_block_size must be null or a power of 2 >= 16, got {v!r}")
        return int(v)
    _ = fmt
    return A8_BLOCK_SIZE_20


def _resolve_a8_block_size(k_dim: int, block_size: int | None) -> int | None:
    """Validate and resolve effective per-block A8 group width dividing ``k_dim`` (or ``None`` for whole-token)."""
    if block_size is None:
        return None
    b = int(block_size)
    if b < 16 or (b & (b - 1)) != 0:
        raise ValueError(f"a8 block_size must be a power of 2 >= 16, got {block_size!r}")
    b_eff = int(pow2_block(int(k_dim), b))
    if b_eff < 1 or (int(k_dim) % b_eff) != 0:
        raise ValueError(f"a8 block_size={b} cannot divide K={k_dim}")
    return b_eff


def rescale_a8_activation(a: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Multiply quantized INT8 activations ``a`` by whole-token, per-TP-rank, or per-block ``scale``."""
    if scale.ndim == a.ndim:
        return a * scale
    n_grp = int(scale.shape[-2])
    k_grp = int(a.shape[-1]) // n_grp
    return (a.reshape(*a.shape[:-1], n_grp, k_grp) * scale).reshape_as(a)


def clear_a8_memo() -> None:
    """Clear the thread-local 1-entry dense A8 activation quantization memo."""
    _A8_MEMO.entry = None


def quantize_activation_a8(
    x: torch.Tensor,
    U: RHT,
    *,
    tp_ranks: int = 1,
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 activation quantization in the input-rotated basis.

    - FITQ 1.0 (``block_size=None``, FORMAT.md §9.2): per-token (or per-TP-rank when ``tp_ranks > 1``)
      ``amax / 127`` with ``scale`` shape ``[..., 1]`` or ``[..., tp_ranks, 1]``.
    - FITQ 2.0 (``block_size=128``, FORMAT.md): per-block symmetric INT8 over each ``b_eff``-channel
      group (``b_eff = min(128, largest_pow2_divisor(K))``), with ``scale`` shape ``[..., K // b_eff, 1]``.
      Block-128 quantization is mathematically identical across ``tp_ranks=1, 2, 4, 8`` whenever ``b_eff``
      divides ``K // tp_ranks``.

    Memoizes the most recent ``(x, U, tp_ranks, block_size)`` quantization per thread (keyed by identity,
    tensor version, and ``U`` identity/signs version via weakrefs) so sibling projections (``q/k/v``,
    ``gate/up``, ``in_proj_qkv/z``) share bit-identical ``(a, scale)`` without retaining input tensors.
    """
    tp = int(tp_ranks)
    if tp < 1:
        raise ValueError(f"tp_ranks must be >= 1, got {tp_ranks!r}")
    k_dim = int(x.shape[-1])
    b_eff = _resolve_a8_block_size(k_dim, block_size)
    if tp > 1:
        if k_dim % tp != 0:
            raise ValueError(f"A8 TP={tp} simulation requires K={k_dim} divisible by {tp}")
        k_rank = k_dim // tp
        if k_rank % int(U.b) != 0:
            raise ValueError(
                f"A8 TP={tp} simulation requires rot_in={U.b} to divide K/tp={k_rank} "
                f"(checkpoint was not quantized with --tp-safe {tp})"
            )
        if b_eff is not None and (k_rank % b_eff) != 0:
            raise ValueError(
                f"A8 TP={tp} simulation requires a8 block_size={b_eff} to divide K/tp={k_rank}"
            )
    if U.signs.device != x.device:
        U.to(x.device)
    memo_tp = 1 if b_eff is not None else tp
    can_memo = not x.requires_grad
    if can_memo:
        ent = getattr(_A8_MEMO, "entry", None)
        if ent is not None:
            x_id, x_ver, u_id, s_ver, dev_s, tp_c, blk_c, x_ref, u_ref, a_cached, s_cached = ent
            if (
                x_id == id(x)
                and x_ver == x._version
                and u_id == id(U)
                and s_ver == U.signs._version
                and dev_s == x.device
                and tp_c == memo_tp
                and blk_c == b_eff
                and x_ref() is x
                and u_ref() is U
            ):
                return a_cached, s_cached
    x_rot = U.fwd(x.float())
    if b_eff is not None:
        n_blocks = k_dim // b_eff
        x_blk = x_rot.reshape(*x_rot.shape[:-1], n_blocks, b_eff)
        amax = x_blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        s_inv = 127.0 / amax
        a = torch.round(x_blk * s_inv).clamp(-127.0, 127.0).reshape_as(x_rot)
        scale = amax / 127.0
    elif tp == 1:
        amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        s_inv = 127.0 / amax
        a = torch.round(x_rot * s_inv).clamp(-127.0, 127.0)
        scale = amax / 127.0
    else:
        k_rank = k_dim // tp
        x_sh = x_rot.reshape(*x_rot.shape[:-1], tp, k_rank)
        amax = x_sh.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        s_inv = 127.0 / amax
        a = torch.round(x_sh * s_inv).clamp(-127.0, 127.0).reshape_as(x_rot)
        scale = amax / 127.0
    if can_memo:
        try:
            _A8_MEMO.entry = (
                id(x), x._version, id(U), U.signs._version, x.device, memo_tp, b_eff,
                weakref.ref(x), weakref.ref(U), a, scale,
            )
        except TypeError:
            _A8_MEMO.entry = None
    return a, scale


def _split_activation(a, scale):
    scaled = rescale_a8_activation(a, scale).reshape(-1, a.shape[-1])
    hi = scaled.to(torch.bfloat16)
    return hi, (scaled - hi.float()).to(torch.bfloat16)


def _split_mm(hi, lo, w_hi, w_lo):
    from fitq.convert.runtime.compat import mm_f32

    y = mm_f32(hi, w_hi.T) + mm_f32(lo, w_hi.T)
    if w_lo is not None:
        y = y + mm_f32(hi, w_lo.T)
    return y


def a8_matmul_hilo(
    a: torch.Tensor,
    w_hi: torch.Tensor,
    w_lo: torch.Tensor | None,
    scale: torch.Tensor,
    *,
    tp_ranks: int = 1,
    partial_dtype: torch.dtype | None = None,
    block_size: int | None = None,
) -> torch.Tensor:
    """Exact A8 matmul supporting whole-token (1.0), per-TP-rank, and per-block (2.0) scales.

    When ``block_size`` is set, applies each ``b_eff``-channel block scale before contraction (using
    BF16 ``hi/lo`` split on CUDA BF16 paths to preserve full FP32 scale precision without truncating
    per-block scales to BF16). When ``tp_ranks > 1``, computes each row-parallel rank's local matmul
    over its ``K // tp_ranks`` slice, optionally rounds each rank partial to ``partial_dtype`` (to
    match BF16 AllReduce serving numerics), and sums across ranks.
    """
    from fitq.convert.runtime.compat import mm_f32

    tp = int(tp_ranks)
    k_dim = int(a.shape[-1])
    b_eff = _resolve_a8_block_size(k_dim, block_size)
    if tp > 1:
        k_rank = k_dim // tp
        b_per_rank = (k_rank // b_eff) if b_eff is not None else None
        acc: torch.Tensor | None = None
        for r in range(tp):
            k0, k1 = r * k_rank, (r + 1) * k_rank
            w_lo_r = w_lo[:, k0:k1] if w_lo is not None else None
            if b_per_rank is not None:
                sc_r = scale[..., r * b_per_rank : (r + 1) * b_per_rank, :]
            else:
                sc_r = scale[..., r, :]
            y_r = a8_matmul_hilo(a[..., k0:k1], w_hi[:, k0:k1], w_lo_r, sc_r, block_size=b_eff)
            if partial_dtype is not None:
                y_r = y_r.to(partial_dtype).float()
            acc = y_r if acc is None else (acc + y_r)
        assert acc is not None
        return acc

    if b_eff is not None:
        if a.is_cuda and w_hi.dtype == torch.bfloat16:
            y2 = _split_mm(*_split_activation(a, scale), w_hi, w_lo)
            return y2.reshape(*a.shape[:-1], w_hi.shape[0])
        a_sc = rescale_a8_activation(a, scale)
        if w_lo is not None:
            return F.linear(a_sc, w_hi.float()) + F.linear(a_sc, w_lo.float())
        return F.linear(a_sc, w_hi.float())

    if w_lo is not None:
        if a.is_cuda and w_hi.dtype == torch.bfloat16:
            a2 = a.reshape(-1, k_dim).to(torch.bfloat16)
            y2 = mm_f32(a2, w_hi.T) + mm_f32(a2, w_lo.T)
            return y2.reshape(*a.shape[:-1], w_hi.shape[0]) * scale
        return (F.linear(a, w_hi.float()) + F.linear(a, w_lo.float())) * scale
    if a.is_cuda and w_hi.dtype == torch.bfloat16:
        a2 = a.reshape(-1, k_dim).to(torch.bfloat16)
        y2 = mm_f32(a2, w_hi.T)
        return y2.reshape(*a.shape[:-1], w_hi.shape[0]) * scale
    return F.linear(a.to(w_hi.dtype), w_hi).float() * scale


def bind_a8_linear(
    mod: nn.Module,
    U: RHT,
    w_lo: torch.Tensor | None = None,
    *,
    tp_ranks: int = 1,
    block_size: int | None = None,
) -> None:
    """Bind A8 forward onto an ``nn.Linear`` (weight already in input-rotated basis ``W_c``)."""
    if w_lo is not None:
        mod.register_buffer("_fitq_w_lo", w_lo, persistent=False)
    tp = int(tp_ranks)

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        a, scale = quantize_activation_a8(x, U, tp_ranks=tp, block_size=block_size)
        y = a8_matmul_hilo(
            a, self.weight, getattr(self, "_fitq_w_lo", None), scale,
            tp_ranks=tp, partial_dtype=(x.dtype if tp > 1 else None), block_size=block_size,
        )
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(x.dtype)

    mod.forward = types.MethodType(_fwd, mod)


def attach_a8_input_hook(
    mod: nn.Module,
    U: RHT,
    *,
    tp_ranks: int = 1,
    block_size: int | None = None,
):
    """Attach equivalent A8 input quantization pre-hook for custom ``nn.Linear`` subclasses (original-basis weight)."""
    tp = int(tp_ranks)

    def _pre(_m, args):
        x = args[0]
        a, scale = quantize_activation_a8(x, U, tp_ranks=tp, block_size=block_size)
        a_scaled = rescale_a8_activation(a, scale)
        x_q = U.inv(a_scaled).to(x.dtype)
        return (x_q, *args[1:])

    return mod.register_forward_pre_hook(_pre)


def bind_a8_experts(
    ex_mod: nn.Module,
    u_gu_list: list[RHT | None],
    u_dn_list: list[RHT | None],
    shared_u_gu: RHT | None,
    *,
    gu_lo: torch.Tensor | None = None,
    dn_lo: torch.Tensor | None = None,
    dn_tp_ranks: int = 1,
    block_size: int | None = None,
) -> None:
    """Bind A8 forward onto a fused MoE experts module (supports gated SiLU, ReLU², post_expert_norm)."""
    if gu_lo is not None:
        ex_mod.register_buffer("_fitq_gu_lo", gu_lo, persistent=False)
    if dn_lo is not None:
        ex_mod.register_buffer("_fitq_dn_lo", dn_lo, persistent=False)

    def _shared_inputs(self, h, routes):
        if shared_u_gu is None:
            return None, None
        a, scale = quantize_activation_a8(h, shared_u_gu, block_size=block_size)
        if (h.is_cuda and routes > 1 and block_size is not None and not torch.is_grad_enabled()
                and self.gate_up_proj.dtype == torch.bfloat16):
            # Both planes are pointwise. Gather them in the original route order.
            return _split_activation(a, scale)
        return a, scale

    def _a8_chunk_size(self, dev: torch.device) -> int:
        E = int(self.num_experts)
        if self.gate_up_proj.device == dev and self.down_proj.device == dev:
            return E
        base_c = int(getattr(self, "_offload_expert_chunk", 0) or 32)
        has_lo = getattr(self, "_fitq_gu_lo", None) is not None or getattr(self, "_fitq_dn_lo", None) is not None
        # Halve chunk when hi+lo buffers both stream over PCIe so peak VRAM stays identical to orig offload.
        return max(1, min(E, base_c // (2 if has_lo else 1)))

    def _run_expert_slice(
        self, e: int, w_gu: torch.Tensor, w_gu_lo: torch.Tensor | None,
        w_dn: torch.Tensor, w_dn_lo: torch.Tensor | None,
        hidden_states: torch.Tensor | None, input_dtype, shared_a: torch.Tensor | None, shared_s: torch.Tensor | None,
        t: torch.Tensor, wts_e: torch.Tensor, out: torch.Tensor, dev: torch.device,
        has_gate: bool, has_post_norm: bool,
    ) -> None:
        u_gu = u_gu_list[e]
        if u_gu is not None:
            if shared_a is not None:
                a_gu, s_gu = shared_a[t], shared_s[t]
            else:
                if u_gu.signs.device != dev:
                    u_gu.to(dev)
                a_gu, s_gu = quantize_activation_a8(hidden_states[t], u_gu, block_size=block_size)
            if shared_a is not None and a_gu.dtype == torch.bfloat16 and s_gu.dtype == torch.bfloat16:
                gu = _split_mm(a_gu, s_gu, w_gu, w_gu_lo).to(input_dtype)
            else:
                gu = a8_matmul_hilo(a_gu, w_gu, w_gu_lo, s_gu, block_size=block_size).to(input_dtype)
        else:
            gu = F.linear(hidden_states[t], w_gu)
        if has_gate:
            h = self._apply_gate(gu)
        else:
            g, u = gu.chunk(2, -1)
            h = self.act_fn(g) * u
        u_dn = u_dn_list[e]
        if u_dn is not None:
            if u_dn.signs.device != dev:
                u_dn.to(dev)
            dn_tp = int(dn_tp_ranks)
            a_dn, s_dn = quantize_activation_a8(h, u_dn, tp_ranks=dn_tp, block_size=block_size)
            y = a8_matmul_hilo(
                a_dn, w_dn, w_dn_lo, s_dn,
                tp_ranks=dn_tp, partial_dtype=(input_dtype if dn_tp > 1 else None),
                block_size=block_size,
            ).to(input_dtype)
        else:
            y = F.linear(h, w_dn)
        if has_post_norm:
            y = self.post_expert_norm(y, e)
        out.index_add_(0, t, y.float() * wts_e[:, None])

    def _fwd(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        dev = hidden_states.device
        E = int(self.num_experts)
        T, K = top_k_index.shape
        if T == 0 or top_k_index.numel() == 0:
            return torch.zeros_like(hidden_states)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E)[:E].tolist()
        offs_all = [0] * (E + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs_all[e + 1] = acc
        tok = order // K
        wts = top_k_weights.reshape(-1)[order].float()
        out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=dev)
        if shared_u_gu is not None and shared_u_gu.signs.device != dev:
            shared_u_gu.to(dev)
        shared_a, shared_s = _shared_inputs(self, hidden_states, K)
        has_gate = hasattr(self, "_apply_gate")
        has_post_norm = hasattr(self, "post_expert_norm")
        gu_lo_buf = getattr(self, "_fitq_gu_lo", None)
        dn_lo_buf = getattr(self, "_fitq_dn_lo", None)
        offloaded = self.gate_up_proj.device != dev or self.down_proj.device != dev
        chunk_size = _a8_chunk_size(self, dev)
        for c0 in range(0, E, chunk_size):
            c1 = min(E, c0 + chunk_size)
            if offs_all[c0] == offs_all[c1]:
                continue
            gu_c = self.gate_up_proj[c0:c1].to(dev, non_blocking=True) if offloaded else self.gate_up_proj[c0:c1]
            dn_c = self.down_proj[c0:c1].to(dev, non_blocking=True) if offloaded else self.down_proj[c0:c1]
            gu_lo_c = (gu_lo_buf[c0:c1].to(dev, non_blocking=True) if (gu_lo_buf is not None and gu_lo_buf.device != dev) else (gu_lo_buf[c0:c1] if gu_lo_buf is not None else None))
            dn_lo_c = (dn_lo_buf[c0:c1].to(dev, non_blocking=True) if (dn_lo_buf is not None and dn_lo_buf.device != dev) else (dn_lo_buf[c0:c1] if dn_lo_buf is not None else None))
            for e in range(c0, c1):
                s0, s1 = offs_all[e], offs_all[e + 1]
                if s0 == s1:
                    continue
                li = e - c0
                _run_expert_slice(
                    self, e,
                    gu_c[li], (gu_lo_c[li] if gu_lo_c is not None else None),
                    dn_c[li], (dn_lo_c[li] if dn_lo_c is not None else None),
                    hidden_states, hidden_states.dtype, shared_a, shared_s, tok[s0:s1], wts[s0:s1], out, dev,
                    has_gate, has_post_norm,
                )
            if offloaded:
                del gu_c, dn_c, gu_lo_c, dn_lo_c
        return out.to(hidden_states.dtype)

    def _batch_fwd(
        self,
        calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        dev: torch.device | str,
    ) -> list[torch.Tensor]:
        """Run ``M`` independent A8 routed-expert calls with ONE PCIe sweep over CPU-offloaded expert chunks."""
        if not calls:
            return []
        target_dev = torch.device(dev)
        E = int(self.num_experts)
        has_gate = hasattr(self, "_apply_gate")
        has_post_norm = hasattr(self, "post_expert_norm")
        gu_lo_buf = getattr(self, "_fitq_gu_lo", None)
        dn_lo_buf = getattr(self, "_fitq_dn_lo", None)
        if shared_u_gu is not None and shared_u_gu.signs.device != target_dev:
            shared_u_gu.to(target_dev)
        offloaded = self.gate_up_proj.device != target_dev or self.down_proj.device != target_dev
        chunk_size = _a8_chunk_size(self, target_dev)

        shared_only = (not torch.is_grad_enabled() and shared_u_gu is not None and len(u_gu_list) == E
                       and all(u is shared_u_gu for u in u_gu_list))
        prepared: list[dict | None] = []
        outs: list[torch.Tensor | None] = [None] * len(calls)
        for r_i, (h_cpu, idx_cpu, wts_cpu) in enumerate(calls):
            T, K = int(idx_cpu.shape[0]), int(idx_cpu.shape[1])
            if T == 0 or idx_cpu.numel() == 0:
                outs[r_i] = torch.zeros_like(h_cpu)
                prepared.append(None)
                continue
            h_d = h_cpu.to(target_dev, non_blocking=True)
            idx_d = idx_cpu.to(target_dev, non_blocking=True)
            wts_d = wts_cpu.to(target_dev, non_blocking=True)
            flat = idx_d.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=E)[:E].tolist()
            offs_all = [0] * (E + 1)
            acc = 0
            for e, c in enumerate(counts):
                acc += c
                offs_all[e + 1] = acc
            tok = order // K
            wts = wts_d.reshape(-1)[order].float()
            sa, ss = _shared_inputs(self, h_d, K)
            prepared.append({
                "h": None if shared_only and sa is not None and ss is not None else h_d,
                "sa": sa,
                "ss": ss,
                "offs_all": offs_all,
                "tok": tok,
                "wts": wts,
                "out": torch.zeros(h_d.shape, dtype=torch.float32, device=target_dev),
                "h_dt": h_d.dtype,
            })
            clear_a8_memo()
            del h_d, idx_d, wts_d, flat, order, sa, ss

        for c0 in range(0, E, chunk_size):
            c1 = min(E, c0 + chunk_size)
            if not any(p is not None and p["offs_all"][c0] != p["offs_all"][c1] for p in prepared):
                continue
            gu_c = self.gate_up_proj[c0:c1].to(target_dev, non_blocking=True) if offloaded else self.gate_up_proj[c0:c1]
            dn_c = self.down_proj[c0:c1].to(target_dev, non_blocking=True) if offloaded else self.down_proj[c0:c1]
            gu_lo_c = (gu_lo_buf[c0:c1].to(target_dev, non_blocking=True) if (gu_lo_buf is not None and gu_lo_buf.device != target_dev) else (gu_lo_buf[c0:c1] if gu_lo_buf is not None else None))
            dn_lo_c = (dn_lo_buf[c0:c1].to(target_dev, non_blocking=True) if (dn_lo_buf is not None and dn_lo_buf.device != target_dev) else (dn_lo_buf[c0:c1] if dn_lo_buf is not None else None))
            for p in prepared:
                if p is None:
                    continue
                offs_all = p["offs_all"]
                if offs_all[c0] == offs_all[c1]:
                    continue
                for e in range(c0, c1):
                    s0, s1 = offs_all[e], offs_all[e + 1]
                    if s0 == s1:
                        continue
                    li = e - c0
                    _run_expert_slice(
                        self, e,
                        gu_c[li], (gu_lo_c[li] if gu_lo_c is not None else None),
                        dn_c[li], (dn_lo_c[li] if dn_lo_c is not None else None),
                        p["h"], p["h_dt"], p["sa"], p["ss"], p["tok"][s0:s1], p["wts"][s0:s1], p["out"], target_dev,
                        has_gate, has_post_norm,
                    )
            if offloaded:
                del gu_c, dn_c, gu_lo_c, dn_lo_c

        for r_i, p in enumerate(prepared):
            if p is not None:
                outs[r_i] = p["out"].to(p["h_dt"]).cpu()
                p.clear()
        return [o for o in outs if o is not None]

    ex_mod.forward = types.MethodType(_fwd, ex_mod)
    # Store as plain unbound callable (not MethodType) to avoid creating a Python reference cycle on ex_mod.
    ex_mod._fitq_eval_batch_fn = _batch_fwd


def quantize_activation_a8_orig_basis(
    x: torch.Tensor,
    U: RHT,
    *,
    block_size: int | None = None,
) -> torch.Tensor:
    """Apply A8 quantization in rotated basis ``U`` and unrotate back to ``x``'s basis & dtype."""
    a, scale = quantize_activation_a8(x, U, block_size=block_size)
    return U.inv(rescale_a8_activation(a, scale)).to(x.dtype)


def head_a8_rht(dim: int, seed: int, device: torch.device | str) -> RHT | None:
    """Deterministic FORMAT.md §9.2 input RHT for ``lm_head`` (matches ``HEAD.in.lm_head`` in ``ends.py``)."""
    d = int(dim)
    if d < 16 or (d % 16) != 0:
        return None
    return RHT(d, name_seed("HEAD.in.lm_head", int(seed)), device=device)


class A8HookHandle:
    """Removable handle restoring all A8 linear pre-hooks and fused MoE expert wrappers on a decoder layer."""

    def __init__(
        self,
        handles: list[Any],
        ex_mod: nn.Module | None = None,
        had_orig_ex_fwd: bool = False,
        orig_ex_fwd: Any = None,
        n_linears: int = 0,
        has_experts: bool = False,
    ):
        self._handles = list(handles)
        self._ex_mod = ex_mod
        self._had_orig_ex_fwd = had_orig_ex_fwd
        self._orig_ex_fwd = orig_ex_fwd
        self.n_linears = int(n_linears)
        self.has_experts = bool(has_experts)
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        self._removed = True
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._ex_mod is not None:
            if self._had_orig_ex_fwd:
                self._ex_mod.forward = self._orig_ex_fwd
            elif "forward" in self._ex_mod.__dict__:
                del self._ex_mod.__dict__["forward"]
            for attr in ("_fitq_a8_u_gu", "_fitq_a8_u_dn", "_fitq_a8_block_size"):
                if hasattr(self._ex_mod, attr):
                    delattr(self._ex_mod, attr)
            self._ex_mod = None
            self._orig_ex_fwd = None

    def __enter__(self) -> "A8HookHandle":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.remove()


def _bind_a8_experts_orig_basis(
    ex_mod: nn.Module,
    shared_u_gu: RHT | None,
    u_dn_list: list[RHT | None],
    *,
    block_size: int | None = None,
) -> tuple[bool, Any]:
    """Wrap fused 3D MoE experts ``forward`` with A8 input quantization (original-basis weights)."""
    had_orig = "forward" in ex_mod.__dict__
    orig_fwd = ex_mod.__dict__.get("forward")
    ex_mod._fitq_a8_u_gu = shared_u_gu
    ex_mod._fitq_a8_u_dn = u_dn_list
    ex_mod._fitq_a8_block_size = block_size

    def _fwd(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        dev = hidden_states.device
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        wts_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        K = int(idx_flat.shape[-1])
        n_exp = int(getattr(self, "num_experts", self.gate_up_proj.shape[0]))
        inter_dim = int(self.down_proj.shape[-1])
        flat = idx_flat.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=n_exp).tolist()
        tok = order // K
        wts = wts_flat.reshape(-1)[order].float()
        out = torch.zeros(x_flat.shape, dtype=torch.float32, device=dev)
        x_q = (
            quantize_activation_a8_orig_basis(x_flat, shared_u_gu, block_size=block_size)
            if shared_u_gu is not None else x_flat
        )
        has_gate = hasattr(self, "_apply_gate")
        has_post_norm = hasattr(self, "post_expert_norm")
        a0 = 0
        for e, c in enumerate(counts[:n_exp]):
            if not c:
                continue
            t = tok[a0 : a0 + c]
            w_gu = self.gate_up_proj[e]
            if w_gu.device != dev:
                w_gu = w_gu.to(dev)
            gu = F.linear(x_q[t], w_gu)
            if has_gate:
                h = self._apply_gate(gu)
            elif int(gu.shape[-1]) == 2 * inter_dim:
                g, u = gu.chunk(2, -1)
                h = getattr(self, "act_fn", F.silu)(g) * u
            else:
                h = getattr(self, "act_fn", F.silu)(gu)
            u_dn = u_dn_list[e] if e < len(u_dn_list) else None
            h_q = quantize_activation_a8_orig_basis(h, u_dn, block_size=block_size) if u_dn is not None else h
            w_dn = self.down_proj[e]
            if w_dn.device != dev:
                w_dn = w_dn.to(dev)
            y = F.linear(h_q, w_dn)
            if has_post_norm:
                y = self.post_expert_norm(y, e)
            out.index_add_(0, t, y.float() * wts[a0 : a0 + c, None])
            a0 += c
        return out.reshape(orig_shape).to(hidden_states.dtype)

    ex_mod.forward = types.MethodType(_fwd, ex_mod)
    return had_orig, orig_fwd


def attach_layer_a8_hooks(
    layer_mod: nn.Module,
    arch: Any,
    layer_idx: int,
    seed: int,
    *,
    device: torch.device | str | None = None,
    block_size: int | None = None,
) -> A8HookHandle:
    """Attach deterministic rotated A8 input hooks to every mappable linear & MoE expert on ``layer_mod``.

    Shares one deterministic ``U_gu`` across all ``E`` routed experts (and pinned shared-expert inputs) per layer,
    matching serving engines and ``fitq eval`` with zero drift while keeping weights in their original basis.
    """
    st = getattr(arch, "st", None)
    router_mod = arch.router(layer_mod) if hasattr(arch, "router") else None
    ex_mod = arch.experts(layer_mod) if hasattr(arch, "experts") else None
    if device is not None:
        exec_dev = torch.device(device)
    elif getattr(arch, "dev", None) is not None:
        exec_dev = torch.device(arch.dev)
    else:
        exec_dev = next((p.device for p in layer_mod.parameters() if p.device.type == "cuda"), None)
        if exec_dev is None:
            exec_dev = next((p.device for p in layer_mod.parameters()), torch.device("cpu"))

    handles: list[Any] = []
    shared_u_gu: RHT | None = None
    bound_ex: nn.Module | None = None
    had_orig_ex_fwd = False
    orig_ex_fwd: Any = None
    ex_submods: set[int] = set()
    xm = getattr(st, "experts_module", None) or "mlp.experts"

    if (
        ex_mod is not None
        and isinstance(getattr(ex_mod, "gate_up_proj", None), torch.Tensor)
        and ex_mod.gate_up_proj.ndim == 3
        and isinstance(getattr(ex_mod, "down_proj", None), torch.Tensor)
        and ex_mod.down_proj.ndim == 3
    ):
        ex_submods = {id(m) for m in ex_mod.modules()}
        E = int(ex_mod.gate_up_proj.shape[0])
        D = int(ex_mod.gate_up_proj.shape[-1])
        I = int(ex_mod.down_proj.shape[-1])
        if D >= 16 and (D % 16) == 0:
            shared_u_gu = RHT(D, name_seed(f"L{layer_idx}.in.{xm}.gate_up", int(seed)), device=exec_dev)
        u_dn_list = [
            RHT(I, name_seed(f"L{layer_idx}.in.{xm}.{e}.down", int(seed)), device=exec_dev)
            if (I >= 16 and (I % 16) == 0) else None
            for e in range(E)
        ]
        if shared_u_gu is not None or any(u is not None for u in u_dn_list):
            had_orig_ex_fwd, orig_ex_fwd = _bind_a8_experts_orig_basis(
                ex_mod, shared_u_gu, u_dn_list, block_size=block_size,
            )
            bound_ex = ex_mod

    shared_inputs = set(getattr(st, "shared_expert_inputs", ()) or ()) if st is not None else set()
    n_linears = 0
    for name, mod in layer_mod.named_modules():
        if not isinstance(mod, nn.Linear) or mod is router_mod or id(mod) in ex_submods:
            continue
        if st is not None:
            try:
                role = st.linear_role(name, layer_idx)
            except KeyError:
                if name == "gate" or name.endswith(".gate") or "shared_expert_gate" in name:
                    continue
            else:
                if role not in PACKED_ROLES:
                    continue
        elif name == "gate" or name.endswith(".gate") or "shared_expert_gate" in name:
            continue
        K = int(mod.weight.shape[1])
        if K < 16 or (K % 16) != 0:
            continue
        if shared_u_gu is not None and name in shared_inputs and shared_u_gu.n == K:
            u_in = shared_u_gu
        else:
            u_in = RHT(K, name_seed(f"L{layer_idx}.in.{name}", int(seed)), device=exec_dev)
        handles.append(attach_a8_input_hook(mod, u_in, block_size=block_size))
        n_linears += 1

    return A8HookHandle(
        handles,
        ex_mod=bound_ex,
        had_orig_ex_fwd=had_orig_ex_fwd,
        orig_ex_fwd=orig_ex_fwd,
        n_linears=n_linears,
        has_experts=(bound_ex is not None),
    )


@contextlib.contextmanager
def a8_layer_context(
    layer_mod: nn.Module,
    arch: Any,
    layer_idx: int,
    seed: int,
    *,
    device: torch.device | str | None = None,
    enabled: bool = True,
    block_size: int | None = None,
):
    """Context manager attaching A8 input hooks on ``layer_mod`` and restoring cleanly on exit."""
    if not enabled:
        yield None
        return
    handle = attach_layer_a8_hooks(layer_mod, arch, layer_idx, seed, device=device, block_size=block_size)
    try:
        yield handle
    finally:
        handle.remove()

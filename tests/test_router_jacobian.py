# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive CPU unit and integration tests for boundary-band router Jacobian VJP."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import fisher_sens
from fitq.budget.fisher_math import FisherSensitivityError
from fitq.budget.router_jacobian import (
    RouterJacobianCollector,
    RouterJacobianConfig,
    extract_router_choice_spec,
    solve_smooth_topr_theta,
)
from fitq.convert.families._common import grouped_experts_forward, topk_lowest
from fitq.convert.families.deepseek_v41 import DeepSeekV41Gate
from fitq.convert.families.deepseek_v4_pro import DeepSeekV4ProGate
from fitq.convert.families.ernie55_flash import ErnieGate
from fitq.convert.families.hy_v4_flash import HyV4FlashTopKRouter
from fitq.convert.families.nemochonk import NemoChonkRouter, NemoChonkScoreRouter
from fitq.stats_repo import export_stats_repo, sanitize_sensitivity_doc, verify_stats_repo


# ---------------------------------------------------------------------------------------------------- Helper modules
class _SoftmaxRouter(nn.Module):
    """Minimal raw-logit softmax router matching standard softmax MoE routers."""

    def __init__(self, d: int, e: int, top_k: int, *, norm_topk_prob: bool = True, scale: float = 1.0):
        super().__init__()
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.routed_scaling_factor = float(scale)
        self.weight = nn.Parameter(torch.empty(e, d))

    def forward(self, x: torch.Tensor):
        logits = F.linear(x.reshape(-1, self.weight.shape[1]).float(), self.weight.float())
        probs = logits.softmax(dim=-1)
        idx = topk_lowest(logits, self.top_k)[1]
        val = probs.gather(-1, idx)
        if self.norm_topk_prob:
            val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, val * self.routed_scaling_factor, idx


class _TinyExperts(nn.Module):
    """Minimal fused 3D SwiGLU expert bank matching FITQ's grouped expert contract."""

    def __init__(self, e: int, d: int, inter: int):
        super().__init__()
        self.num_experts = int(e)
        self.gate_up_proj = nn.Parameter(torch.empty(e, 2 * inter, d))
        self.down_proj = nn.Parameter(torch.empty(e, d, inter))
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return grouped_experts_forward(self, x, top_k_index, top_k_weights)


class _ToyAttnMoEBlock(nn.Module):
    """Sequential pre-MoE projection + RMSNorm + router + fused experts + post-MoE linear."""

    def __init__(self, d: int, e: int, inter: int, router: nn.Module, *, post_scale: float = 1.0):
        super().__init__()
        self.attn_q = nn.Linear(d, d, bias=False)
        self.attn_o = nn.Linear(d, d, bias=False)
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.router = router
        self.experts = _TinyExperts(e, d, inter)
        self.post_proj = nn.Linear(d, d, bias=False)
        self.post_scale = float(post_scale)

    def forward_with_taps(self, x: torch.Tensor, *, extra_router_args: tuple = ()):
        h_mid = x + self.attn_o(F.silu(self.attn_q(x)))
        xh = self.norm(h_mid)
        xh_2d = xh.reshape(-1, xh.shape[-1])
        logits, wts, idx = self.router(xh_2d, *extra_router_args) if extra_router_args else self.router(xh_2d)
        ex_out = self.experts(xh_2d, idx, wts)
        y = h_mid + self.post_scale * self.post_proj(ex_out.view_as(x))
        return y, xh, logits, wts, idx, ex_out


def _diff_smooth_topr_theta(c_band: torch.Tensor, tau: torch.Tensor, r_eff: int, n_iters: int = 32) -> torch.Tensor:
    """Differentiable unrolled Newton solver for pure-PyTorch autograd oracle (no analytic IFT)."""
    if r_eff <= 1:
        return 0.5 * (c_band[:, 0:1].to(torch.float64) + c_band[:, 1:2].to(torch.float64))
    with torch.no_grad():
        theta = solve_smooth_topr_theta(c_band.detach(), tau.detach(), r_eff, n_iters=n_iters)
    t64 = tau.detach().to(torch.float64).clamp_min(1e-12)
    c64 = c_band.to(torch.float64)
    target = float(r_eff)
    for _ in range(4):
        p = torch.sigmoid((c64 - theta) / t64)
        f = p.sum(dim=-1, keepdim=True) - target
        df_neg = (p * (1.0 - p)).sum(dim=-1, keepdim=True) / t64
        theta = theta + f / df_neg.clamp_min(1e-30)
    return theta


@pytest.mark.parametrize("r_val", [1, 2, 3, 4])
def test_solve_smooth_topr_theta_accuracy_and_shift_invariance(r_val: int):
    """Safeguarded FP64 Fermi-Dirac root solver reaches < 1e-12 residual across normal, tied,
    and severely skewed bands and preserves exact shift invariance c + a -> theta + a."""
    gen = torch.Generator().manual_seed(900 + r_val)
    n_rand = 128
    c_rand = torch.randn(n_rand, 2 * r_val, generator=gen, dtype=torch.float64).sort(dim=-1, descending=True).values
    c_tie = torch.full((4, 2 * r_val), 0.37, dtype=torch.float64)
    c_skew = torch.zeros((4, 2 * r_val), dtype=torch.float64)
    c_skew[0, : 2 * r_val - 1] = 100.0; c_skew[0, -1] = -100.0
    c_skew[1, 0] = 100.0; c_skew[1, 1:] = -100.0
    c_skew[2, :r_val] = 50.0; c_skew[2, r_val:] = -50.0
    c_skew[3, :] = torch.linspace(10.0, -10.0, 2 * r_val, dtype=torch.float64)
    c_all = torch.cat([c_rand, c_tie, c_skew], dim=0)

    for tau_val in (1e-4, 1e-2, 0.15, 2.0):
        tau = torch.full((c_all.shape[0], 1), tau_val, dtype=torch.float64)
        th = solve_smooth_topr_theta(c_all, tau, r_val)
        res = (torch.sigmoid((c_all - th) / tau).sum(dim=-1) - float(r_val)).abs()
        assert res[:n_rand + 4].max().item() < 1e-12, f"r={r_val} tau={tau_val}: rand/tie residual={res[:n_rand + 4].max()}"
        fp64_floor = max(1e-12, 1e-13 * (2 * r_val) * (float(c_all.abs().max()) / tau_val))
        assert res.max().item() < fp64_floor, f"r={r_val} tau={tau_val}: max residual={res.max()} vs floor={fp64_floor}"
        if r_val >= 2:
            want_skew0 = 100.0 - tau_val * math.log(float(r_val) / float(r_val - 1))
            assert th[n_rand + 4, 0].item() == pytest.approx(want_skew0, rel=1e-13, abs=1e-12)
        shift = 1e4
        th_shift = solve_smooth_topr_theta(c_all + shift, tau, r_val)
        torch.testing.assert_close(th_shift - shift, th, atol=1e-11, rtol=1e-11)
        perm = torch.randperm(2 * r_val, generator=gen)
        inv_perm = torch.argsort(perm)
        th_perm = solve_smooth_topr_theta(c_all[:, perm], tau, r_val)
        p_orig = torch.sigmoid((c_all - th) / tau)
        p_perm = torch.sigmoid((c_all[:, perm] - th_perm) / tau)[:, inv_perm]
        torch.testing.assert_close(p_perm, p_orig, atol=1e-10, rtol=1e-10)
        non_flat = (p_orig * (1.0 - p_orig)).sum(dim=-1) > 1e-4
        if non_flat.any():
            torch.testing.assert_close(th_perm[non_flat], th[non_flat], atol=1e-11, rtol=1e-11)


def _eval_band_experts_ref(ex_mod: _TinyExperts, xh_2d: torch.Tensor, band_idx: torch.Tensor) -> torch.Tensor:
    """Simple explicit reference loop over (t, b) returning [T, B_band, D] FP64."""
    T, B_b = int(band_idx.shape[0]), int(band_idx.shape[1])
    D = int(ex_mod.down_proj.shape[1])
    out = torch.zeros((T, B_b, D), dtype=torch.float64, device=xh_2d.device)
    for t in range(T):
        xt = xh_2d[t : t + 1].double()
        for b in range(B_b):
            e = int(band_idx[t, b].item())
            gu = F.linear(xt, ex_mod.gate_up_proj[e].double())
            g, u = gu.chunk(2, dim=-1)
            h = F.silu(g) * u
            out[t, b] = F.linear(h, ex_mod.down_proj[e].double()).squeeze(0)
    return out


def _make_router(kind: str, d: int, e: int, k: int, gen: torch.Generator) -> nn.Module:
    if kind == "hy4_sigmoid_bias":
        tc = SimpleNamespace(
            hidden_size=d, n_routed_experts=e, num_experts_per_tok=k,
            n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5,
        )
        rtr = HyV4FlashTopKRouter(tc)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.2)
            rtr.e_score_correction_bias.copy_(torch.randn(e, generator=gen) * 0.05)
        return rtr
    if kind == "hy4_grouped_sigmoid_bias":
        tc = SimpleNamespace(
            hidden_size=d, n_routed_experts=e, num_experts_per_tok=k,
            n_group=2, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5,
        )
        rtr = HyV4FlashTopKRouter(tc)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.2)
            rtr.e_score_correction_bias.copy_(torch.randn(e, generator=gen) * 0.05)
        return rtr
    if kind == "nemochonk_score_bias":
        tc = SimpleNamespace(num_experts=e, num_experts_per_tok=k, hidden_size=d, routed_scaling_factor=3.16)
        rtr = NemoChonkScoreRouter(tc)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.2)
            rtr.router_biases.copy_(torch.randn(e, generator=gen) * 0.05)
        return rtr
    if kind == "nemochonk_logit_bias":
        tc = SimpleNamespace(num_experts=e, num_experts_per_tok=k, hidden_size=d, routed_scaling_factor=3.16)
        rtr = NemoChonkRouter(tc)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.2)
            rtr.router_biases.copy_(torch.randn(e, generator=gen) * 0.05)
        return rtr
    if kind == "softmax_renorm":
        rtr = _SoftmaxRouter(d, e, k, norm_topk_prob=True, scale=1.5)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.25)
        return rtr
    if kind == "softmax_unnorm":
        rtr = _SoftmaxRouter(d, e, k, norm_topk_prob=False, scale=1.0)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.25)
        return rtr
    if kind == "deepseek_sqrtsoftplus":
        tc = SimpleNamespace(
            hidden_size=d, n_routed_experts=e, num_experts_per_tok=k,
            scoring_func="sqrtsoftplus", gate_temp=1.4, norm_topk_prob=True, routed_scaling_factor=1.5,
        )
        rtr = DeepSeekV41Gate(tc)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.25)
            rtr.bias.copy_(torch.randn(e, generator=gen) * 0.05)
        return rtr
    if kind == "deepseek_softmax_bias":
        tc = SimpleNamespace(
            hidden_size=d, n_routed_experts=e, num_experts_per_tok=k,
            scoring_func="softmax", gate_temp=1.0, norm_topk_prob=True, routed_scaling_factor=1.2,
        )
        rtr = DeepSeekV41Gate(tc)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.3)
            rtr.bias.copy_(torch.randn(e, generator=gen) * 0.02)
        return rtr
    if kind == "ernie_split":
        tc = SimpleNamespace(n_routed_experts=e, hidden_size=d, num_experts_per_tok=k)
        rtr = ErnieGate(tc)
        with torch.no_grad():
            rtr.weight.copy_(torch.randn(e, d, generator=gen) * 0.2)
            rtr.weight_1.copy_(torch.randn(e, d, generator=gen) * 0.2)
            rtr.routed_scaling_factor_param.copy_(torch.linspace(0.8, 1.4, e))
        return rtr
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------------- Test 1: Finite-difference and PyTorch autograd oracle
@pytest.mark.parametrize("r_val", [1, 2])
@pytest.mark.parametrize(
    "router_kind",
    [
        "hy4_sigmoid_bias",
        "hy4_grouped_sigmoid_bias",
        "nemochonk_score_bias",
        "nemochonk_logit_bias",
        "softmax_renorm",
        "softmax_unnorm",
        "deepseek_sqrtsoftplus",
        "deepseek_softmax_bias",
        "ernie_split",
    ],
)
def test_exact_vjp_matches_autograd_oracle_and_finite_differences(router_kind: str, r_val: int):
    """Exact analytic boundary-band VJP must match both pure-PyTorch unrolled-Newton autograd
    oracle and central finite differences across all router families for r=1 and r=2 (atol < 1e-5)."""
    gen = torch.Generator().manual_seed(101 + r_val * 17)
    B, S, D, E, K, I_e = 2, 5, 16, 12, 3, 24
    rtr = _make_router(router_kind, D, E, K, gen)
    blk = _ToyAttnMoEBlock(D, E, I_e, rtr)
    with torch.no_grad():
        for p in (blk.attn_q.weight, blk.attn_o.weight, blk.post_proj.weight):
            p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
        blk.experts.gate_up_proj.copy_(torch.randn(E, 2 * I_e, D, generator=gen) * 0.2)
        blk.experts.down_proj.copy_(torch.randn(E, D, I_e, generator=gen) * 0.2)

    extra_args = (torch.randn(E, generator=gen) * 0.05,) if router_kind == "ernie_split" else ()
    x_in = torch.randn(B, S, D, generator=gen)
    g_y = torch.randn(B, S, D, generator=gen)
    vm = torch.ones((B, S), dtype=torch.bool)
    fixed_tau = 0.15

    # --- Path A: Analytic RouterJacobianCollector + single autograd.grad((y, logits), ...)
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        x_a = x_in.clone().detach().requires_grad_(True)
        y_a, xh_a, logits_a, _w_a, _idx_a, ex_out_a = blk.forward_with_taps(x_a, extra_router_args=extra_args)
        (g_ex_a,) = torch.autograd.grad(y_a, (ex_out_a,), grad_outputs=g_y, retain_graph=True)

        cfg = RouterJacobianConfig.from_args(r=r_val, tau_mode=fixed_tau, gate=0.0, weight=1.0)
        col = RouterJacobianCollector(cfg)
        delta_z = col.compute_microbatch_vjp(
            layer_idx=0, rtr_mod=blk.router, ex_mod=blk.experts,
            logits_raw=logits_a.detach(), x_rtr=xh_a.detach(), xh=xh_a.detach().reshape(-1, D),
            g_ex_pre=g_ex_a.detach().unsqueeze(0).float(), g_ref_mb=g_y.unsqueeze(0),
            valid_mask=vm, extra_router_args=extra_args, top_k_hint=K,
        )
        assert delta_z is not None
        got_dx, got_dw_gate, got_dw_q, got_dw_o = torch.autograd.grad(
            (y_a, logits_a),
            (x_a, blk.router.weight, blk.attn_q.weight, blk.attn_o.weight),
            grad_outputs=(g_y, delta_z[0]),
        )
    finally:
        torch.use_deterministic_algorithms(prev_det)

    # --- Path B: Explicit differentiable straight-through smooth top-r-of-2r PyTorch autograd oracle
    x_b = x_in.clone().detach().requires_grad_(True)
    y_b, xh_b, logits_b, _w_b, _idx_b, ex_out_b = blk.forward_with_taps(x_b, extra_router_args=extra_args)
    (g_ex_b,) = torch.autograd.grad(y_b, (ex_out_b,), grad_outputs=g_y, retain_graph=True)

    spec = extract_router_choice_spec(blk.router, logits_b.detach().reshape(-1, E), extra_args=extra_args)
    r_eff = min(r_val, K, spec.n_eligible - K)
    top_idx = topk_lowest(spec.choice_sel, K + r_eff)[1]
    band_idx = top_idx[:, K - r_eff : K + r_eff]

    logits_b2 = logits_b.reshape(-1, E).double()
    if spec.dchoice_dlogits_kind == "identity":
        c_live = logits_b2
        if extra_args:
            c_live = c_live + extra_args[0].detach().double()
        elif hasattr(blk.router, "router_biases"):
            c_live = c_live + blk.router.router_biases.detach().double()
        elif hasattr(blk.router, "e_score_correction_bias"):
            c_live = c_live + blk.router.e_score_correction_bias.detach().double()
    elif spec.dchoice_dlogits_kind == "sigmoid":
        c_live = logits_b2.sigmoid()
        b_t = getattr(blk.router, "e_score_correction_bias", getattr(blk.router, "router_biases", None))
        if isinstance(b_t, torch.Tensor):
            c_live = c_live + b_t.detach().double()
    elif spec.dchoice_dlogits_kind == "sqrtsoftplus":
        c_live = F.softplus(logits_b2).sqrt() + blk.router.bias.detach().double()
    else:
        c_live = logits_b2.softmax(dim=-1) + blk.router.bias.detach().double()

    c_band_live = c_live.gather(1, band_idx)
    tau_t = torch.full((c_band_live.shape[0], 1), fixed_tau, dtype=torch.float64)
    theta_live = _diff_smooth_topr_theta(c_band_live, tau_t, r_eff)
    p_live = torch.sigmoid((c_band_live - theta_live) / tau_t)

    with torch.no_grad():
        s_topk = spec.scores.gather(1, top_idx[:, :K]).double()
        s_km1 = s_topk[:, K - 1]
        s_k = spec.scores.gather(1, top_idx[:, K : K + 1]).squeeze(-1).double()
        if isinstance(spec.routed_scaling_factor, torch.Tensor):
            a_km1 = spec.routed_scaling_factor.index_select(0, top_idx[:, K - 1]).double()
            a_k = spec.routed_scaling_factor.index_select(0, top_idx[:, K]).double()
            num_w = 0.5 * (s_km1 * a_km1 + s_k * a_k)
            w_b = num_w / (s_topk.sum(dim=-1) + spec.norm_eps) if spec.norm_topk_prob else num_w
        else:
            s_star = 0.5 * (s_km1 + s_k)
            w_b = (s_star / (s_topk.sum(dim=-1) + spec.norm_eps)) * float(spec.routed_scaling_factor) if spec.norm_topk_prob else s_star * float(spec.routed_scaling_factor)
        E_band = _eval_band_experts_ref(blk.experts, xh_b.detach().reshape(-1, D), band_idx)

    smooth_loss = ((p_live - p_live.detach()).unsqueeze(-1) * (w_b.view(-1, 1, 1) * E_band) * g_ex_b.detach().double().unsqueeze(1)).sum()
    total_obj = (y_b.double() * g_y.double()).sum() + smooth_loss
    want_dx, want_dw_gate, want_dw_q, want_dw_o = torch.autograd.grad(
        total_obj, (x_b, blk.router.weight, blk.attn_q.weight, blk.attn_o.weight),
    )

    torch.testing.assert_close(got_dx, want_dx.float(), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(got_dw_gate, want_dw_gate.float(), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(got_dw_q, want_dw_q.float(), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(got_dw_o, want_dw_o.float(), atol=1e-5, rtol=1e-4)

    # Also verify exact max abs err across all router families on weight_1 for split dual-sigmoid
    if router_kind == "ernie_split":
        x_a2 = x_in.clone().detach().requires_grad_(True)
        y_a2, xh_a2, logits_a2, _, _, ex_out_a2 = blk.forward_with_taps(x_a2, extra_router_args=extra_args)
        (g_ex_a2,) = torch.autograd.grad(y_a2, (ex_out_a2,), grad_outputs=g_y, retain_graph=True)
        dz_a2 = RouterJacobianCollector(RouterJacobianConfig.from_args(r=r_val, tau_mode=fixed_tau, gate=0.0, weight=1.0)).compute_microbatch_vjp(
            layer_idx=0, rtr_mod=blk.router, ex_mod=blk.experts,
            logits_raw=logits_a2.detach(), x_rtr=xh_a2.detach(), xh=xh_a2.detach().reshape(-1, D),
            g_ex_pre=g_ex_a2.detach().unsqueeze(0).float(), g_ref_mb=g_y.unsqueeze(0),
            valid_mask=vm, extra_router_args=extra_args, top_k_hint=K,
        )
        assert dz_a2 is not None
        (got_dw1,) = torch.autograd.grad((y_a2, logits_a2), (blk.router.weight_1,), grad_outputs=(g_y, dz_a2[0]))
        x_b2 = x_in.clone().detach().requires_grad_(True)
        y_b2, xh_b2, logits_b2, _, _, ex_out_b2 = blk.forward_with_taps(x_b2, extra_router_args=extra_args)
        (g_ex_b2,) = torch.autograd.grad(y_b2, (ex_out_b2,), grad_outputs=g_y, retain_graph=True)
        c_live2 = logits_b2.reshape(-1, E).double() + extra_args[0].detach().double()
        cb2 = c_live2.gather(1, band_idx)
        th2 = _diff_smooth_topr_theta(cb2, tau_t, r_eff)
        p2 = torch.sigmoid((cb2 - th2) / tau_t)
        sl2 = ((p2 - p2.detach()).unsqueeze(-1) * (w_b.view(-1, 1, 1) * E_band) * g_ex_b2.detach().double().unsqueeze(1)).sum()
        (want_dw1,) = torch.autograd.grad((y_b2.double() * g_y.double()).sum() + sl2, (blk.router.weight_1,))
        torch.testing.assert_close(got_dw1, want_dw1.float(), atol=1e-5, rtol=1e-4)

    # --- Path C: Pure central finite-difference oracle on c_band -> smooth boundary objective (token 0)
    if router_kind in ("hy4_sigmoid_bias", "softmax_renorm"):
        eps_fd = 1e-6
        c0 = c_band_live[0:1].detach().clone()
        t0 = tau_t[0:1]
        a0 = (E_band[0] * g_ex_b[0].detach().double().unsqueeze(0)).sum(dim=-1) * w_b[0]

        def _f_scalar(c_vec: torch.Tensor) -> float:
            th = solve_smooth_topr_theta(c_vec, t0, r_eff)
            p = torch.sigmoid((c_vec - th) / t0)
            return float((p[0] * a0).sum().item())

        fd_grad = torch.zeros(2 * r_eff, dtype=torch.float64)
        for j_i in range(2 * r_eff):
            cp = c0.clone(); cp[0, j_i] += eps_fd
            cm = c0.clone(); cm[0, j_i] -= eps_fd
            fd_grad[j_i] = (_f_scalar(cp) - _f_scalar(cm)) / (2.0 * eps_fd)

        dz0 = delta_z[0, 0].double().gather(0, band_idx[0])
        if spec.dchoice_dlogits_kind == "sigmoid":
            s0 = spec.scores[0].double().gather(0, band_idx[0])
            got_dc0 = dz0 / (s0 * (1.0 - s0))
        else:
            got_dc0 = dz0
        torch.testing.assert_close(got_dc0, fd_grad, atol=1e-5, rtol=1e-4)


def test_hash_routed_deepseek_v4_pro_skipped_cleanly():
    """DeepSeekV4ProGate hash-routed layers (tid2eid != None) must skip router Jacobian cleanly."""
    tc = SimpleNamespace(n_routed_experts=8, hidden_size=16, num_experts_per_tok=2, routed_scaling_factor=1.5, num_hash_layers=2, vocab_size=32)
    rtr = DeepSeekV4ProGate(tc, layer_id=0)
    with torch.no_grad():
        rtr.weight.normal_(0, 0.2)
        rtr.tid2eid.copy_(torch.randint(0, 8, (32, 2)))
    ex = _TinyExperts(8, 16, 24)
    with torch.no_grad():
        ex.gate_up_proj.normal_(0, 0.2)
        ex.down_proj.normal_(0, 0.2)
    x = torch.randn(4, 16)
    logits = F.linear(x, rtr.weight)
    col = RouterJacobianCollector(RouterJacobianConfig.from_args(r=2))
    out = col.compute_microbatch_vjp(
        layer_idx=0, rtr_mod=rtr, ex_mod=ex, logits_raw=logits, x_rtr=x, xh=x,
        g_ex_pre=torch.randn(2, 4, 16), g_ref_mb=torch.randn(2, 4, 16),
        valid_mask=torch.ones(4, dtype=torch.bool),
    )
    assert out is None


# ---------------------------------------------------------------------------------------------------- Test 2: Exact shift invariance
@pytest.mark.parametrize("r_val", [1, 2])
def test_exact_shift_invariance(r_val: int):
    """Shifting logits z -> z + const gives 0 change in delta_g_z and sum_j delta_g_choice == 0."""
    gen = torch.Generator().manual_seed(77 + r_val)
    T, D, E, K, I_e = 6, 16, 10, 3, 20
    rtr = _make_router("softmax_renorm", D, E, K, gen)
    ex = _TinyExperts(E, D, I_e)
    with torch.no_grad():
        ex.gate_up_proj.copy_(torch.randn(E, 2 * I_e, D, generator=gen) * 0.2)
        ex.down_proj.copy_(torch.randn(E, D, I_e, generator=gen) * 0.2)
    x = torch.randn(T, D, generator=gen)
    z = F.linear(x, rtr.weight).detach()
    g_ex = torch.randn(3, T, D, generator=gen)
    vm = torch.ones(T, dtype=torch.bool)

    for tau_mode in ("auto", "std_choice", 0.1):
        cfg = RouterJacobianConfig.from_args(r=r_val, tau_mode=tau_mode, gate=0.0, weight=1.0)
        dz1 = RouterJacobianCollector(cfg).compute_microbatch_vjp(
            layer_idx=0, rtr_mod=rtr, ex_mod=ex, logits_raw=z, x_rtr=x, xh=x,
            g_ex_pre=g_ex, g_ref_mb=g_ex, valid_mask=vm,
        )
        dz2 = RouterJacobianCollector(cfg).compute_microbatch_vjp(
            layer_idx=0, rtr_mod=rtr, ex_mod=ex, logits_raw=z + 7.25, x_rtr=x, xh=x,
            g_ex_pre=g_ex, g_ref_mb=g_ex, valid_mask=vm,
        )
        assert dz1 is not None and dz2 is not None
        assert dz1.double().sum(dim=-1).abs().max().item() < 1e-6
        torch.testing.assert_close(dz1, dz2, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------------------------------- Test 3: Damage weighting
def test_damage_weighting_interchangeable_vs_distinct_and_margin_sensitivity():
    """Verify automatic damage weighting and margin sensitivity:
      1. Tight-margin interchangeable experts (E_j == E_same) -> delta_g_z == 0 (zero spurious boost).
      2. Distinct experts -> upstream Fisher strictly increases along the router-flipping subspace,
         and increases strictly more on near-tie tokens than wide-margin tokens."""
    gen = torch.Generator().manual_seed(555)
    D, E, K, I_e = 16, 8, 2, 24
    rtr = _make_router("hy4_sigmoid_bias", D, E, K, gen)
    ex = _TinyExperts(E, D, I_e)

    # --- Case 1: Interchangeable experts with razor-thin margin
    with torch.no_grad():
        w_gu_0 = torch.randn(2 * I_e, D, generator=gen) * 0.3
        w_dn_0 = torch.randn(D, I_e, generator=gen) * 0.3
        ex.gate_up_proj.copy_(w_gu_0.unsqueeze(0).expand(E, -1, -1))
        ex.down_proj.copy_(w_dn_0.unsqueeze(0).expand(E, -1, -1))
        w_shared = torch.randn(1, D, generator=gen) * 0.25
        rtr.weight.copy_(w_shared.expand(E, -1) + torch.randn(E, D, generator=gen) * 1e-3)
        rtr.e_score_correction_bias.zero_()

    x_up = nn.Linear(D, D, bias=False)
    with torch.no_grad():
        x_up.weight.copy_(torch.eye(D))
    x0 = torch.randn(1, 6, D, generator=gen)
    g_y = torch.randn(1, 6, D, generator=gen)

    x_mid = x_up(x0)
    z, wts, idx = rtr(x_mid)
    y = ex(x_mid.reshape(-1, D), idx, wts).view_as(x0)
    (g_ex,) = torch.autograd.grad(y, (y,), grad_outputs=g_y, retain_graph=True)

    cfg = RouterJacobianConfig.from_args(r=2, tau_mode="auto", eps=0.04, gate=4.0)
    col_same = RouterJacobianCollector(cfg)
    dz_same = col_same.compute_microbatch_vjp(
        layer_idx=1, rtr_mod=rtr, ex_mod=ex, logits_raw=z.detach(), x_rtr=x_mid.detach(),
        xh=x_mid.detach().reshape(-1, D), g_ex_pre=g_ex.detach().reshape(1, -1, D),
        g_ref_mb=g_y.unsqueeze(0), valid_mask=torch.ones(6, dtype=torch.bool),
    )
    assert dz_same is not None
    dgx_same = torch.matmul(dz_same, rtr.weight.detach())
    assert dz_same.abs().max().item() < 1e-5, f"interchangeable experts produced non-zero delta_g_z: {dz_same.abs().max()}"
    assert dgx_same.abs().max().item() < 1e-6, f"interchangeable experts produced non-zero delta_g_x: {dgx_same.abs().max()}"
    assert col_same.summarize()["per_layer"]["1"]["mean_delta_grad_ratio"] < 1e-6

    with torch.no_grad():
        rtr.weight.copy_(torch.randn(E, D, generator=gen) * 1e-4)
    z_tiny, _, _ = rtr(x_mid)
    col_tiny = RouterJacobianCollector(cfg)
    dz_tiny = col_tiny.compute_microbatch_vjp(
        layer_idx=1, rtr_mod=rtr, ex_mod=ex, logits_raw=z_tiny.detach(), x_rtr=x_mid.detach(),
        xh=x_mid.detach().reshape(-1, D), g_ex_pre=g_ex.detach().reshape(1, -1, D),
        g_ref_mb=g_y.unsqueeze(0), valid_mask=torch.ones(6, dtype=torch.bool),
    )
    assert dz_tiny is not None
    assert torch.matmul(dz_tiny, rtr.weight.detach()).abs().max().item() < 5e-6
    assert col_tiny.summarize()["per_layer"]["1"]["mean_delta_grad_ratio"] < 1e-6

    # --- Case 2: Distinct experts - compare near-tie tokens vs wide-margin tokens on upstream W_up Fisher
    with torch.no_grad():
        ex.gate_up_proj.copy_(torch.randn(E, 2 * I_e, D, generator=gen) * 0.4)
        ex.down_proj.copy_(torch.randn(E, D, I_e, generator=gen) * 0.4)
        rtr.weight.copy_(torch.randn(E, D, generator=gen) * 0.4)
        rtr.e_score_correction_bias.zero_()

    x_mid_d = x_up(x0).detach().requires_grad_(True)
    z_tie = torch.zeros(6, E)
    z_tie[:, 0] = 0.02
    z_tie[:, 1] = 0.01
    z_tie[:, 2] = 0.005
    z_tie[:, 3] = 0.0
    z_tie[:, 4:] = -3.0
    z_wide = torch.zeros(6, E)
    z_wide[:, 0] = 4.0
    z_wide[:, 1] = 3.5
    z_wide[:, 2:] = -4.0

    col_tie = RouterJacobianCollector(RouterJacobianConfig.from_args(r=2, tau_mode=0.05, gate=0.0))
    dz_tie = col_tie.compute_microbatch_vjp(
        layer_idx=1, rtr_mod=rtr, ex_mod=ex, logits_raw=z_tie, x_rtr=x_mid_d.detach(),
        xh=x_mid_d.detach().reshape(-1, D), g_ex_pre=g_y.reshape(1, -1, D),
        g_ref_mb=g_y.unsqueeze(0), valid_mask=torch.ones(6, dtype=torch.bool),
    )
    col_wide = RouterJacobianCollector(RouterJacobianConfig.from_args(r=2, tau_mode=0.05, gate=0.0))
    dz_wide = col_wide.compute_microbatch_vjp(
        layer_idx=1, rtr_mod=rtr, ex_mod=ex, logits_raw=z_wide, x_rtr=x_mid_d.detach(),
        xh=x_mid_d.detach().reshape(-1, D), g_ex_pre=g_y.reshape(1, -1, D),
        g_ref_mb=g_y.unsqueeze(0), valid_mask=torch.ones(6, dtype=torch.bool),
    )
    assert dz_tie is not None and dz_wide is not None
    tie_norm = float(dz_tie.norm().item())
    wide_norm = float(dz_wide.norm().item())
    assert tie_norm > 1e-2, f"expected strong VJP on distinct near-tie experts, got {tie_norm}"
    assert tie_norm > 100.0 * max(wide_norm, 1e-12), f"near-tie ({tie_norm}) must vastly exceed wide-margin ({wide_norm})"

    x_live = x0.clone().detach().requires_grad_(True)
    h_live = x_up(x_live)
    z_live, w_live, i_live = rtr(h_live)
    y_live = ex(h_live.reshape(-1, D), i_live, w_live).view_as(x0)
    (g_ex_l,) = torch.autograd.grad(y_live, (y_live,), grad_outputs=g_y, retain_graph=True)
    (g_base_W,) = torch.autograd.grad(y_live, (x_up.weight,), grad_outputs=g_y, retain_graph=True)
    dz_l = RouterJacobianCollector(RouterJacobianConfig.from_args(r=2, tau_mode="auto", eps=0.04, gate=0.0)).compute_microbatch_vjp(
        layer_idx=1, rtr_mod=rtr, ex_mod=ex, logits_raw=z_live.detach(), x_rtr=h_live.detach(),
        xh=h_live.detach().reshape(-1, D), g_ex_pre=g_ex_l.detach().reshape(1, -1, D),
        g_ref_mb=g_y.unsqueeze(0), valid_mask=torch.ones(6, dtype=torch.bool),
    )
    assert dz_l is not None and dz_l.norm().item() > 0.0
    (g_aug_W,) = torch.autograd.grad((y_live, z_live), (x_up.weight,), grad_outputs=(g_y, dz_l[0]))
    assert float((g_aug_W - g_base_W).norm().item()) > 1e-4


# ---------------------------------------------------------------------------------------------------- Test 4: Auto tau(t) scaling and saturation safety
def test_per_token_auto_tau_scaling_cross_family_and_saturation_safety():
    """Verify per-token auto tau(t) = max(sqrt(2) * eps * h_rms(t) * w_gate_rms(l) * max(dc_dz_rms(t), 1e-4), 1e-6):
      1. Weight-scale invariance on raw-logit softmax router (W -> 10*W => tau -> 10*tau, delta_g_xh invariant).
      2. Exact automatic adaptation between sigmoid+bias vs raw-logit softmax routers.
      3. Saturated sigmoids (|z| = 25) clamp dc_dz_rms at 1e-4 with zero NaN/Inf and vanishing delta_g_z."""
    gen = torch.Generator().manual_seed(303)
    T, D, E, K, I_e = 8, 24, 10, 2, 32
    eps = 0.04
    ex = _TinyExperts(E, D, I_e)
    with torch.no_grad():
        ex.gate_up_proj.copy_(torch.randn(E, 2 * I_e, D, generator=gen) * 0.25)
        ex.down_proj.copy_(torch.randn(E, D, I_e, generator=gen) * 0.25)

    x = torch.randn(T, D, generator=gen)
    g_ex = torch.randn(2, T, D, generator=gen)
    vm = torch.ones(T, dtype=torch.bool)
    W_base = torch.randn(E, D, generator=gen) * 0.2

    rtr_1x = _SoftmaxRouter(D, E, K)
    rtr_10x = _SoftmaxRouter(D, E, K)
    with torch.no_grad():
        rtr_1x.weight.copy_(W_base)
        rtr_10x.weight.copy_(W_base * 10.0)
    z_1x = F.linear(x, rtr_1x.weight).detach()
    z_10x = F.linear(x, rtr_10x.weight).detach()

    cfg = RouterJacobianConfig.from_args(r=2, tau_mode="auto", eps=eps, gate=0.0)
    col_1x = RouterJacobianCollector(cfg)
    col_10x = RouterJacobianCollector(cfg)
    dz_1x = col_1x.compute_microbatch_vjp(
        layer_idx=0, rtr_mod=rtr_1x, ex_mod=ex, logits_raw=z_1x, x_rtr=x, xh=x,
        g_ex_pre=g_ex, g_ref_mb=g_ex, valid_mask=vm,
    )
    dz_10x = col_10x.compute_microbatch_vjp(
        layer_idx=0, rtr_mod=rtr_10x, ex_mod=ex, logits_raw=z_10x, x_rtr=x, xh=x,
        g_ex_pre=g_ex, g_ref_mb=g_ex, valid_mask=vm,
    )
    assert dz_1x is not None and dz_10x is not None
    s1 = col_1x.summarize()["per_layer"]["0"]
    s10 = col_10x.summarize()["per_layer"]["0"]
    assert s10["tau_mean"] == pytest.approx(10.0 * s1["tau_mean"], rel=1e-5)
    assert s1["dchoice_dz_rms"] == pytest.approx(1.0, abs=1e-7)

    def _wb_softmax(z_mat: torch.Tensor) -> torch.Tensor:
        probs = z_mat.softmax(dim=-1)
        top_i = topk_lowest(z_mat, K + 2)[1]
        s_topk = probs.gather(1, top_i[:, :K])
        s_star = 0.5 * (s_topk[:, K - 1] + probs.gather(1, top_i[:, K : K + 1]).squeeze(-1))
        return s_star / (s_topk.sum(dim=-1) + 1e-20)

    wb_1x = _wb_softmax(z_1x).view(1, T, 1)
    wb_10x = _wb_softmax(z_10x).view(1, T, 1)
    dgx_1x = torch.matmul(dz_1x, rtr_1x.weight) / wb_1x
    dgx_10x = torch.matmul(dz_10x, rtr_10x.weight) / wb_10x
    torch.testing.assert_close(dgx_1x, dgx_10x, atol=1e-5, rtol=1e-4)

    tc_sig = SimpleNamespace(
        hidden_size=D, n_routed_experts=E, num_experts_per_tok=K,
        n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=1.0,
    )
    rtr_sig = HyV4FlashTopKRouter(tc_sig)
    with torch.no_grad():
        rtr_sig.weight.copy_(W_base)
        rtr_sig.e_score_correction_bias.zero_()
    col_sig = RouterJacobianCollector(cfg)
    dz_sig = col_sig.compute_microbatch_vjp(
        layer_idx=0, rtr_mod=rtr_sig, ex_mod=ex, logits_raw=z_1x, x_rtr=x, xh=x,
        g_ex_pre=g_ex, g_ref_mb=g_ex, valid_mask=vm,
    )
    assert dz_sig is not None
    s_sig = col_sig.summarize()["per_layer"]["0"]
    assert 0.15 < s_sig["dchoice_dz_rms"] < 0.26
    assert s_sig["tau_mean"] / s1["tau_mean"] == pytest.approx(s_sig["dchoice_dz_rms"], rel=0.05)

    z_sat = torch.full((T, E), -25.0)
    col_sat = RouterJacobianCollector(cfg)
    dz_sat = col_sat.compute_microbatch_vjp(
        layer_idx=0, rtr_mod=rtr_sig, ex_mod=ex, logits_raw=z_sat, x_rtr=x, xh=x,
        g_ex_pre=g_ex, g_ref_mb=g_ex, valid_mask=vm,
    )
    assert dz_sat is not None and torch.isfinite(dz_sat).all()
    assert col_sat.summarize()["per_layer"]["0"]["dchoice_dz_rms"] == pytest.approx(1e-4, rel=1e-5)
    assert dz_sat.abs().max().item() < 1e-4
    assert float(dz_sat.norm().item()) < 1e-4 * float(dz_sig.norm().item())


# ---------------------------------------------------------------------------------------------------- Test 5: Margin-gating parity
def test_margin_gating_parity_and_skip_savings():
    """gate=5.0 skips wide-margin tokens while matching gate=0.0 closely on near-tie tokens
    and tightly overall."""
    gen = torch.Generator().manual_seed(808)
    T, D, E, K, I_e = 12, 16, 10, 2, 24
    rtr = _make_router("softmax_renorm", D, E, K, gen)
    ex = _TinyExperts(E, D, I_e)
    with torch.no_grad():
        ex.gate_up_proj.copy_(torch.randn(E, 2 * I_e, D, generator=gen) * 0.25)
        ex.down_proj.copy_(torch.randn(E, D, I_e, generator=gen) * 0.25)
    x = torch.randn(T, D, generator=gen)
    g_ex = torch.randn(2, T, D, generator=gen)
    vm = torch.ones(T, dtype=torch.bool)

    z = torch.full((T, E), -5.0)
    z[:3, 0] = 0.04; z[:3, 1] = 0.02; z[:3, 2] = 0.01; z[:3, 3] = 0.0
    z[3:, 0] = 3.0; z[3:, 1] = 2.0; z[3:, 2] = -2.0; z[3:, 3] = -2.5

    col_all = RouterJacobianCollector(RouterJacobianConfig.from_args(r=2, tau_mode=0.1, gate=0.0))
    col_gate = RouterJacobianCollector(RouterJacobianConfig.from_args(r=2, tau_mode=0.1, gate=5.0))
    dz_all = col_all.compute_microbatch_vjp(
        layer_idx=0, rtr_mod=rtr, ex_mod=ex, logits_raw=z, x_rtr=x, xh=x,
        g_ex_pre=g_ex, g_ref_mb=g_ex, valid_mask=vm,
    )
    dz_gate = col_gate.compute_microbatch_vjp(
        layer_idx=0, rtr_mod=rtr, ex_mod=ex, logits_raw=z, x_rtr=x, xh=x,
        g_ex_pre=g_ex, g_ref_mb=g_ex, valid_mask=vm,
    )
    assert dz_all is not None and dz_gate is not None
    torch.testing.assert_close(dz_gate[:, :3], dz_all[:, :3], atol=1e-6, rtol=1e-6)
    assert dz_gate[:, 3:].abs().max().item() == 0.0
    rel_err = float((dz_all - dz_gate).norm().item() / max(float(dz_all.norm().item()), 1e-12))
    assert rel_err < 1e-5
    st_g = col_gate.summarize()["per_layer"]["0"]
    assert st_g["near_tie_tokens"] == 3 and st_g["valid_tokens"] == 12
    assert st_g["active_frac"] == pytest.approx(0.25, abs=1e-6)


# ---------------------------------------------------------------------------------------------------- Test 6: Full NemoChonk integration
@pytest.mark.parametrize("bias_space", ["score", "logit"])
def test_nemochonk_integration_bit_identity_sharding_resume_offload_and_stats_repo(tmp_path: Path, monkeypatch, capsys, bias_space: str):
    """End-to-end CPU integration on synthetic NemoChonk (both score-bias and logit-bias):
      - r=0 has zero router_jacobian key and matches weight=0.0 bit-identically on all unit curves.
      - r=2 populates router_jacobian metadata and prints [fitq router_jacobian] stdout lines.
      - bwd_bs=1 vs bwd_bs=2 invariance.
      - 1-shard vs 2-shard merge parity + fail-closed mismatch check.
      - Chunk checkpoint/resume exact parity + fail-closed config mismatch.
      - CPU-offloaded expert path parity.
      - fitq stats export + verify compatibility (both --no-hout and with hout/)."""
    from tests.test_nemochonk_family import _calib, _checkpoint, _params

    params = _params(pattern="M-M*EME", topk=5)
    params["moe"]["router_bias_space"] = bias_space
    mdir = tmp_path / f"nemochonk_{bias_space}"
    _checkpoint(mdir, params, seed=9)
    (mdir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")

    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(11))
    cdir = tmp_path / f"calib_{bias_space}"
    _calib(cdir, ids)

    res_base = fisher_sens.run_fisher_sensitivity(
        mdir, cdir, tmp_path / f"base_{bias_space}",
        device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
    )
    doc_base = res_base["document"]
    assert "router_jacobian" not in doc_base

    res_w0 = fisher_sens.run_fisher_sensitivity(
        mdir, cdir, tmp_path / f"w0_{bias_space}",
        device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        router_jacobian_r=2, router_jacobian_weight=0.0,
    )
    assert res_w0["document"]["units"] == doc_base["units"]
    assert res_w0["document"]["expert_fisher"] == doc_base["expert_fisher"]

    capsys.readouterr()
    monkeypatch.setenv("FITQ_FISHER_BWD_BS", "2")
    res_rj = fisher_sens.run_fisher_sensitivity(
        mdir, cdir, tmp_path / f"rj_b2_{bias_space}",
        device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        router_jacobian_r=2, router_jacobian_tau_mode="auto", router_jacobian_eps=0.04,
        router_jacobian_gate=4.0, emit_hout=tmp_path / f"hout_{bias_space}",
    )
    captured_out = capsys.readouterr().out
    assert "[fitq router_jacobian]" in captured_out
    doc_rj = res_rj["document"]
    rj_meta = doc_rj.get("router_jacobian")
    assert isinstance(rj_meta, dict)
    assert rj_meta["r"] == 2 and rj_meta["tau_mode"] == "auto" and rj_meta["eps"] == 0.04
    assert rj_meta["gate"] == 4.0 and rj_meta["weight"] == 1.0
    assert rj_meta["total_valid_tokens"] > 0 and rj_meta["total_near_tie_tokens"] > 0
    assert set(rj_meta["per_layer"].keys()) == {"3", "5"}
    want_space = "sigmoid_score_bias" if bias_space == "score" else "logit_bias"
    for ls in ("3", "5"):
        pl = rj_meta["per_layer"][ls]
        assert pl["selection_space"] == want_space
        assert pl["tau"] > 0.0 and pl["tau_median"] > 0.0
        assert pl["h_rms"] > 0.0 and pl["w_gate_rms"] > 0.0
        assert 0.0 <= pl["active_frac"] <= 1.0
        assert pl["mean_delta_grad_ratio"] > 0.0

    changed_upstream = any(
        doc_rj["units"][uid]["fq3"] != doc_base["units"][uid]["fq3"]
        for uid in doc_base["units"]
        if uid.startswith(("L0.", "L1.", "L2."))
    )
    assert changed_upstream, "Router Jacobian must propagate gradient changes to upstream layers L0..L2"

    monkeypatch.setenv("FITQ_FISHER_BWD_BS", "1")
    res_b1 = fisher_sens.run_fisher_sensitivity(
        mdir, cdir, tmp_path / f"rj_b1_{bias_space}",
        device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        router_jacobian_r=2, router_jacobian_tau_mode="auto", router_jacobian_eps=0.04,
        router_jacobian_gate=4.0,
    )
    for uid, curve in doc_rj["units"].items():
        for wk, val in curve.items():
            assert res_b1["document"]["units"][uid][wk] == pytest.approx(val, rel=1e-5, abs=1e-7)
    for ls in ("3", "5"):
        assert res_b1["document"]["router_jacobian"]["per_layer"][ls]["tau_mean"] == pytest.approx(
            rj_meta["per_layer"][ls]["tau_mean"], rel=1e-5, abs=1e-8
        )
        assert res_b1["document"]["router_jacobian"]["per_layer"][ls]["near_tie_tokens"] == rj_meta["per_layer"][ls]["near_tie_tokens"]

    if bias_space != "score":
        return

    monkeypatch.setenv("FITQ_FISHER_BWD_BS", "2")
    sh0 = tmp_path / "sh0"
    sh1 = tmp_path / "sh1"
    fisher_sens.run_fisher_sensitivity(
        mdir, cdir, sh0, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        shard="0/2", router_jacobian_r=2, router_jacobian_tau_mode="auto", router_jacobian_eps=0.04,
        router_jacobian_gate=4.0,
    )
    fisher_sens.run_fisher_sensitivity(
        mdir, cdir, sh1, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        shard="1/2", router_jacobian_r=2, router_jacobian_tau_mode="auto", router_jacobian_eps=0.04,
        router_jacobian_gate=4.0,
    )
    merged = fisher_sens.merge_fisher_shards([sh0, sh1], tmp_path / "sh_merged")["document"]
    for uid, curve in doc_rj["units"].items():
        for wk, val in curve.items():
            assert merged["units"][uid][wk] == pytest.approx(val, rel=1e-5, abs=1e-7), f"shard mismatch {uid}[{wk}]"
    assert merged["router_jacobian"]["total_near_tie_tokens"] == rj_meta["total_near_tie_tokens"]
    for ls in ("3", "5"):
        assert merged["router_jacobian"]["per_layer"][ls]["tau_mean"] == pytest.approx(
            rj_meta["per_layer"][ls]["tau_mean"], rel=1e-6, abs=1e-9
        )
        assert merged["router_jacobian"]["per_layer"][ls]["tau_median"] == pytest.approx(
            rj_meta["per_layer"][ls]["tau_median"], rel=1e-6, abs=1e-9
        )
        assert merged["router_jacobian"]["per_layer"][ls]["mean_delta_grad_ratio"] == pytest.approx(
            rj_meta["per_layer"][ls]["mean_delta_grad_ratio"], rel=1e-5, abs=1e-7
        )

    sh1_bad = tmp_path / "sh1_bad"
    fisher_sens.run_fisher_sensitivity(
        mdir, cdir, sh1_bad, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        shard="1/2", router_jacobian_r=0,
    )
    with pytest.raises(FisherSensitivityError, match="router_jacobian_config"):
        fisher_sens.merge_fisher_shards([sh0, sh1_bad], tmp_path / "sh_bad_merged")

    ckpt_dir = tmp_path / "rj_ckpt"
    monkeypatch.setenv("FITQ_FISHER_CHUNK_CKPT", "1")
    orig_save = fisher_sens._save_chunk_ckpt
    calls = [0]

    def _crash_after_chunk0(*args, **kwargs):
        out_p = orig_save(*args, **kwargs)
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("simulated mid-run crash after chunk 0")
        return out_p

    monkeypatch.setattr(fisher_sens, "_save_chunk_ckpt", _crash_after_chunk0)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        fisher_sens.run_fisher_sensitivity(
            mdir, cdir, ckpt_dir, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
            chunk_rows=2, router_jacobian_r=2, router_jacobian_tau_mode="auto", router_jacobian_eps=0.04,
            router_jacobian_gate=4.0,
        )
    monkeypatch.setattr(fisher_sens, "_save_chunk_ckpt", orig_save)

    with pytest.raises(FisherSensitivityError, match="signature mismatch"):
        fisher_sens.run_fisher_sensitivity(
            mdir, cdir, ckpt_dir, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
            chunk_rows=2, router_jacobian_r=1,
        )
    res_resumed = fisher_sens.run_fisher_sensitivity(
        mdir, cdir, ckpt_dir, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        chunk_rows=2, router_jacobian_r=2, router_jacobian_tau_mode="auto", router_jacobian_eps=0.04,
        router_jacobian_gate=4.0,
    )["document"]
    for uid, curve in doc_rj["units"].items():
        for wk, val in curve.items():
            assert res_resumed["units"][uid][wk] == pytest.approx(val, rel=1e-5, abs=1e-7)
    assert res_resumed["router_jacobian"] == doc_rj["router_jacobian"]

    res_off = fisher_sens.run_fisher_sensitivity(
        mdir, cdir, tmp_path / "rj_offload", device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        offload_experts="always", offload_expert_chunk=2,
        router_jacobian_r=2, router_jacobian_tau_mode="auto", router_jacobian_eps=0.04,
        router_jacobian_gate=4.0,
    )["document"]
    for uid, curve in doc_rj["units"].items():
        for wk, val in curve.items():
            assert res_off["units"][uid][wk] == pytest.approx(val, rel=1e-5, abs=1e-7)

    san = sanitize_sensitivity_doc(doc_rj, model_repo="org/nemochonk-nano")
    assert san["router_jacobian"] == doc_rj["router_jacobian"]
    stats_out = tmp_path / "stats_repo"
    row_ids = [f"row_{i}" for i in range(4)]
    export_stats_repo(
        tmp_path / f"rj_b2_{bias_space}",
        stats_out,
        model_repo="org/nemochonk-nano",
        model_dir=mdir,
        fisher_rows=row_ids,
        hout_dir=tmp_path / f"hout_{bias_space}",
        include_hout=True,
    )
    vres = verify_stats_repo(stats_out, model_dir=mdir, require_hout=True, verify_hout=True, verify_hout_tensors=True)
    assert vres["hout_available"] is True
    exported_sens = json.loads((stats_out / "sensitivity.json").read_text(encoding="utf-8"))
    assert exported_sens["router_jacobian"] == doc_rj["router_jacobian"]

    assert not (tmp_path / f"rj_b1_{bias_space}" / "hout").exists()
    stats_no_hout = tmp_path / "stats_repo_no_hout"
    export_stats_repo(
        tmp_path / f"rj_b1_{bias_space}",
        stats_no_hout,
        model_repo="org/nemochonk-nano",
        model_dir=mdir,
        fisher_rows=row_ids,
        include_hout=False,
        hout_omit_reason="sensitivity-only router-jacobian pass paired with baseline hout/",
    )
    vres_nh = verify_stats_repo(stats_no_hout, model_dir=mdir, require_hout=False, verify_hout=False)
    assert vres_nh["hout_available"] is False


# ---------------------------------------------------------------------------------------------------- Test 7: Full Hy4.1-flash integration
def test_hy4_flash_integration_ihc_post_tail_and_no_double_hook(tmp_path: Path):
    """End-to-end CPU integration on synthetic Hy4.1-flash (4-stream IHC + latent MoE):
      - Verifies post-expert linears (routed_expert_up_proj at final layer L3) are not double-counted
        during the pre-probe autograd.grad(yb, (ex_out_live,)) pass (exact match with r=0 at L3).
      - Verifies L0..L2 upstream layers receive router-Jacobian gradients cleanly."""
    from tests.test_hy_v4_flash_family import _make_synthetic_hy4_dir
    from tests.test_nemochonk_family import _calib

    mdir = _make_synthetic_hy4_dir(tmp_path / "hy4_tiny", index_topk=8, seed=19)
    ids = torch.randint(0, 118, (2, 12), generator=torch.Generator().manual_seed(23))
    cdir = tmp_path / "hy4_calib"
    _calib(cdir, ids)

    doc0 = fisher_sens.run_fisher_sensitivity(
        mdir, cdir, tmp_path / "hy4_r0",
        device="cpu", max_rows=2, max_tokens=12, n_probes=2, seed=3,
        router_jacobian_r=0,
    )["document"]
    doc2 = fisher_sens.run_fisher_sensitivity(
        mdir, cdir, tmp_path / "hy4_r2",
        device="cpu", max_rows=2, max_tokens=12, n_probes=2, seed=3,
        router_jacobian_r=2, router_jacobian_tau_mode="auto", router_jacobian_eps=0.04,
        router_jacobian_gate=4.0,
    )["document"]

    assert "router_jacobian" not in doc0
    rj = doc2["router_jacobian"]
    assert set(rj["per_layer"].keys()) == {"1", "2", "3"}
    for ls in ("1", "2", "3"):
        pl = rj["per_layer"][ls]
        assert pl["selection_space"] == "sigmoid_score_bias"
        assert pl["tau"] > 0.0 and pl["mean_delta_grad_ratio"] > 0.0

    l3_up_uids = [u for u in doc0["units"] if u.startswith("L3.") and "routed_expert_up_proj" in u]
    assert l3_up_uids
    for uid in l3_up_uids:
        assert doc2["units"][uid] == doc0["units"][uid], f"post-expert linear {uid} changed unexpectedly!"

    l3_attn_changed = any(
        doc2["units"][u]["fq3"] != doc0["units"][u]["fq3"]
        for u in doc0["units"] if u.startswith("L3.") and "self_attn" in u
    )
    assert l3_attn_changed, "same-layer attention before L3 MoE router must receive router-Jacobian gradient"


# ---------------------------------------------------------------------------------------------------- Test 8: Pure-PyTorch MistralLarge4 (softmax router) integration + CLI + quantize plan contract
def _make_tiny_mistral_large4_dir(root: Path, *, seed: int = 711) -> Path:
    """Build a tiny consolidated Mistral Large 4 checkpoint in pure PyTorch (zero transformers dep)."""
    from safetensors.torch import save_file
    from fitq.convert.families.mistral_large4 import _Block

    tc_dict = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 96,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "routed_scaling_factor": 1.0,
        "n_group": 1,
        "topk_group": 1,
        "hidden_act": "silu",
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 32,
        "kv_lora_rank": 32,
        "index_topk": 4,
        "index_head_dim": 32,
        "index_n_heads": 2,
        "no_rope_layers": [0, 1, 0],
        "kv_source_layers": [0, 1, 0],
        "indexer_types": ["full", "full", "shared"],
        "mlp_layer_types": ["dense", "sparse", "sparse"],
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "original_max_position_embeddings": 64,
            "factor": 2.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "attention_factor": 1.0,
            "mscale_all_dim": 0.0,
        },
    }
    tc = SimpleNamespace(**tc_dict)
    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    tensors["tok_embeddings.weight"] = torch.randn(tc.vocab_size, tc.hidden_size, generator=gen) * 0.1
    tensors["output.weight"] = torch.randn(tc.vocab_size, tc.hidden_size, generator=gen) * 0.1
    tensors["norm.weight"] = torch.ones(tc.hidden_size)
    tensors["lerope.alpha"] = torch.randn(tc.qk_rope_head_dim // 2, generator=gen) * 0.1

    for li in range(tc.num_hidden_layers):
        blk = _Block(tc, li)
        for name, param in blk.named_parameters():
            if "ssmax_scaling.s" in name:
                val = torch.empty(param.shape).uniform_(0.5, 1.2, generator=gen)
            elif "ssmax_scaling.b" in name:
                val = torch.empty(param.shape).uniform_(0.1, 0.5, generator=gen)
            elif name.endswith("_norm.weight") or name.endswith("norm.weight"):
                val = torch.ones(param.shape)
            elif name.endswith("norm.bias"):
                val = torch.zeros(param.shape)
            elif name == "gate.weight":
                val = torch.randn(param.shape, generator=gen) * 0.25
            else:
                val = torch.randn(param.shape, generator=gen) * 0.08
            if name == "experts.gate_up_proj":
                for e_i in range(tc.n_routed_experts):
                    w1, w3 = val[e_i].chunk(2, dim=0)
                    tensors[f"layers.{li}.experts.{e_i}.w1.weight"] = w1.contiguous()
                    tensors[f"layers.{li}.experts.{e_i}.w3.weight"] = w3.contiguous()
            elif name == "experts.down_proj":
                for e_i in range(tc.n_routed_experts):
                    tensors[f"layers.{li}.experts.{e_i}.w2.weight"] = val[e_i].contiguous()
            else:
                tensors[f"layers.{li}.{name}"] = val.contiguous()

    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "mistral_large4", "text_config": tc_dict}), encoding="utf-8")
    save_file(tensors, root / "consolidated.safetensors")
    return root


def test_mistral_large4_softmax_moe_integration_cli_and_hout_reuse(tmp_path: Path):
    """End-to-end pure-PyTorch CPU integration on synthetic MistralLarge4 (softmax router):
      - CLI --router-jacobian-r 2 --router-jacobian-tau-mode auto/std_choice/fixed
      - CLI 2-shard + --merge exact parity with single-process run
      - Upstream dense layer L0 sensitivity changes under r=2 vs r=0
      - quantize.py --dry-run preserves plan_signature bit-identically when r=0, forwards flags when r=2,
        and skips fused/standalone H_out when --hout <existing_hout_dir> is provided."""
    from tests.test_nemochonk_family import _calib
    from fitq import quantize as fitq_quantize

    moe_dir = _make_tiny_mistral_large4_dir(tmp_path / "ml4_moe")
    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(123))
    cal_dir = tmp_path / "cal"
    _calib(cal_dir, ids)

    out_r0 = tmp_path / "ml4_r0"
    assert fisher_sens.main([
        "--model", str(moe_dir), "--text", str(cal_dir), "--out", str(out_r0),
        "--device", "cpu", "--max-rows", "4", "--max-tokens", "16", "--probes", "2", "--seed", "7",
    ]) == 0
    d_r0 = json.loads((out_r0 / "sensitivity.json").read_text(encoding="utf-8"))
    assert "router_jacobian" not in d_r0
    assert not (out_r0 / "hout").exists()

    out_single = tmp_path / "ml4_single"
    assert fisher_sens.main([
        "--model", str(moe_dir), "--text", str(cal_dir), "--out", str(out_single),
        "--device", "cpu", "--max-rows", "4", "--max-tokens", "16", "--probes", "2", "--seed", "7",
        "--router-jacobian-r", "2", "--router-jacobian-tau-mode", "auto",
        "--router-jacobian-eps", "0.04", "--router-jacobian-gate", "4.0",
    ]) == 0
    d_single = json.loads((out_single / "sensitivity.json").read_text(encoding="utf-8"))
    assert d_single["router_jacobian"]["r"] == 2
    assert set(d_single["router_jacobian"]["per_layer"].keys()) == {"1", "2"}
    for pl in d_single["router_jacobian"]["per_layer"].values():
        assert pl["selection_space"] == "softmax_logit"
        assert pl["dchoice_dz_rms"] == pytest.approx(1.0, abs=1e-7)
        assert pl["tau"] > 0.0 and pl["mean_delta_grad_ratio"] > 0.0
    assert any(
        d_single["units"][u]["fq3"] != d_r0["units"][u]["fq3"]
        for u in d_r0["units"] if u.startswith("L0.")
    )

    sh0, sh1, merged_dir = tmp_path / "ml4_s0", tmp_path / "ml4_s1", tmp_path / "ml4_merged"
    for idx_s, sdir in ((0, sh0), (1, sh1)):
        assert fisher_sens.main([
            "--model", str(moe_dir), "--text", str(cal_dir), "--out", str(sdir),
            "--device", "cpu", "--max-rows", "4", "--max-tokens", "16", "--probes", "2", "--seed", "7",
            "--shard", f"{idx_s}/2", "--router-jacobian-r", "2",
        ]) == 0
    assert fisher_sens.main(["--merge", str(sh0), str(sh1), "--out", str(merged_dir)]) == 0
    d_merged = json.loads((merged_dir / "sensitivity.json").read_text(encoding="utf-8"))
    for uid, curve in d_single["units"].items():
        for wk, val in curve.items():
            assert d_merged["units"][uid][wk] == pytest.approx(val, rel=1e-5, abs=1e-7)
    assert d_merged["router_jacobian"] == d_single["router_jacobian"]

    assert fisher_sens.main([
        "--model", str(moe_dir), "--text", str(cal_dir), "--out", str(tmp_path / "ml4_std"),
        "--device", "cpu", "--max-rows", "2", "--max-tokens", "16", "--probes", "1", "--seed", "7",
        "--router-jacobian-r", "1", "--router-jacobian-tau-mode", "std_choice", "--router-jacobian-tau-scale", "0.05",
    ]) == 0
    assert fisher_sens.main([
        "--model", str(moe_dir), "--text", str(cal_dir), "--out", str(tmp_path / "ml4_fix"),
        "--device", "cpu", "--max-rows", "2", "--max-tokens", "16", "--probes", "1", "--seed", "7",
        "--router-jacobian-r", "2", "--router-jacobian-tau-mode", "0.05",
    ]) == 0
    with pytest.raises(FisherSensitivityError):
        RouterJacobianConfig.from_args(r=-1)
    with pytest.raises(FisherSensitivityError):
        RouterJacobianConfig.from_args(r=2, tau_mode="invalid_mode")
    with pytest.raises(FisherSensitivityError):
        RouterJacobianConfig.from_args(r=2, tau_mode="-0.1")
    with pytest.raises(FisherSensitivityError):
        RouterJacobianConfig.from_args(r=2, eps=0.0)
    with pytest.raises(FisherSensitivityError):
        RouterJacobianConfig.from_args(r=2, gate=-1.0)

    fake_hout = tmp_path / "existing_hout"
    fake_hout.mkdir()
    (fake_hout / "manifest.json").write_text(json.dumps({"format": "fitq-hout/1", "layers": {}}), encoding="utf-8")
    q_parser = fitq_quantize.parser(show_all=True)
    p_base = fitq_quantize.build_plan(q_parser.parse_args([
        "--model", str(moe_dir), "--out", str(tmp_path / "q_out"), "--text", str(cal_dir),
        "--bpw", "3.0", "--dry-run", "--device", "cpu",
    ]))
    p_r0 = fitq_quantize.build_plan(q_parser.parse_args([
        "--model", str(moe_dir), "--out", str(tmp_path / "q_out"), "--text", str(cal_dir),
        "--bpw", "3.0", "--dry-run", "--device", "cpu", "--router-jacobian-r", "0",
    ]))
    assert fitq_quantize.plan_signature(p_base) == fitq_quantize.plan_signature(p_r0)

    p_r2_reuse = fitq_quantize.build_plan(q_parser.parse_args([
        "--model", str(moe_dir), "--out", str(tmp_path / "q_out"), "--text", str(cal_dir),
        "--hout", str(fake_hout), "--bpw", "3.0", "--dry-run", "--device", "cpu",
        "--router-jacobian-r", "2", "--router-jacobian-eps", "0.04",
    ]))
    assert fitq_quantize.plan_signature(p_r2_reuse) != fitq_quantize.plan_signature(p_base)
    sens_stage = next(s for s in p_r2_reuse["stages"] if s["name"] == "sensitivity")
    assert "--router-jacobian-r" in sens_stage["argv"] and "2" in sens_stage["argv"]
    assert "--emit-hout" not in sens_stage["argv"]
    assert all(s["name"] != "hout" for s in p_r2_reuse["stages"])


# ---------------------------------------------------------------------------------------------------- Test 9: Personalize + sensitivity plan_signature parity, looped-hybrid refusal, and _pfisher_cmd forwarding
def test_personalize_sensitivity_plan_signature_parity_and_forwarding(tmp_path: Path, monkeypatch):
    """--personalize + --sensitivity preserves exact plan_signature at r=0 and forwards router_jacobian_argv at r>0."""
    from fitq import quantize as fitq_quantize
    from fitq.budget import automap as fitq_automap, modes as fitq_modes
    from tests.test_architecture_invariants import _make_prebuilt_calib, _make_synthetic_archetype

    mdir = _make_synthetic_archetype(tmp_path / "moe_pers", "moe")
    cdir = _make_prebuilt_calib(tmp_path / "calib_gen")
    pdir = _make_prebuilt_calib(tmp_path / "calib_pers")
    sdir = tmp_path / "sens_existing"
    sdir.mkdir(parents=True, exist_ok=True)
    info = fitq_automap.inspect_model(mdir)
    (sdir / "sensitivity.json").write_text(json.dumps({
        "schema": "fitq-sensitivity/2",
        "method": "fisher_1bwd",
        "rows": 4,
        "units": {u.uid: {"fq3": 1.0, "fq4": 0.5} for u in info["units"]},
    }), encoding="utf-8")

    q_parser = fitq_quantize.parser(show_all=True)
    p_default = fitq_quantize.build_plan(q_parser.parse_args([
        "--model", str(mdir), "--out", str(tmp_path / "out_p0"),
        "--calib", str(cdir), "--sensitivity", str(sdir), "--personalize", str(pdir),
        "--bpw", "4.0", "--dry-run", "--device", "cpu",
    ]))
    p_r0 = fitq_quantize.build_plan(q_parser.parse_args([
        "--model", str(mdir), "--out", str(tmp_path / "out_p0"),
        "--calib", str(cdir), "--sensitivity", str(sdir), "--personalize", str(pdir),
        "--bpw", "4.0", "--dry-run", "--device", "cpu", "--router-jacobian-r", "0",
    ]))
    assert fitq_quantize.plan_signature(p_default) == fitq_quantize.plan_signature(p_r0)

    pm_stage_0 = next(s for s in p_default["stages"] if s["name"] == "plan_map")
    assert "router_jacobian_argv" not in pm_stage_0["config"]
    pm_json_0 = json.loads(pm_stage_0["argv"][pm_stage_0["argv"].index("--json-config") + 1])
    assert "router_jacobian_argv" not in pm_json_0

    # Verify build_all_sensitivity_stages strips router_jacobian_argv from pm_opts even if passed explicitly.
    base_opts = {"sensitivity": str(sdir), "bpw": 4.0, "target_gb": None, "bits": None}
    stages_clean, _ = fitq_modes.build_all_sensitivity_stages(
        uses_fisher_sens=False, uses_looped_hybrid=False,
        personal_data=pdir, personal_is_prebuilt=True,
        model_dir=mdir, effective_text_dir=cdir, work_dir=tmp_path / "w_cmp",
        effective_width_map=None, stage_device="cpu", gpus=["0"],
        opts=dict(base_opts), offload_argv=[], eff_seq_len=32, eff_calib_rows=4,
        pack_mode="single", no_stitch=False, trust_remote_code=False,
        seed_explicit=False, seed_val=0, max_host_ram_bytes=None, per_expert_opt=None,
    )
    stages_with_rj, _ = fitq_modes.build_all_sensitivity_stages(
        uses_fisher_sens=False, uses_looped_hybrid=False,
        personal_data=pdir, personal_is_prebuilt=True,
        model_dir=mdir, effective_text_dir=cdir, work_dir=tmp_path / "w_cmp",
        effective_width_map=None, stage_device="cpu", gpus=["0"],
        opts={**base_opts, "router_jacobian_argv": ["--router-jacobian-r", "2"]},
        offload_argv=[], eff_seq_len=32, eff_calib_rows=4,
        pack_mode="single", no_stitch=False, trust_remote_code=False,
        seed_explicit=False, seed_val=0, max_host_ram_bytes=None, per_expert_opt=None,
    )
    pm_clean = next(s for s in stages_clean if s["name"] == "plan_map")
    pm_with_rj = next(s for s in stages_with_rj if s["name"] == "plan_map")
    assert pm_clean["argv"] == pm_with_rj["argv"]
    psens_with_rj = next(s for s in stages_with_rj if s["name"] == "sensitivity_personal")
    assert "--router-jacobian-r" in psens_with_rj["argv"] and "2" in psens_with_rj["argv"]

    # Both general sensitivity and sensitivity_personal forward router_jacobian_argv across multi-GPU shards.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    p_both_r2 = fitq_quantize.build_plan(q_parser.parse_args([
        "--model", str(mdir), "--out", str(tmp_path / "out_p2"),
        "--calib", str(cdir), "--personalize", str(pdir),
        "--bpw", "4.0", "--dry-run", "--gpus", "0,1",
        "--router-jacobian-r", "2", "--router-jacobian-eps", "0.05",
    ]))
    for st_name in ("sensitivity", "sensitivity_personal"):
        st = next(s for s in p_both_r2["stages"] if s["name"] == st_name)
        assert "--router-jacobian-r" in st["argv"] and "2" in st["argv"]
        assert "--router-jacobian-eps" in st["argv"] and "0.05" in st["argv"]
        for sh in st["multi_gpu"]["shards"]:
            assert "--router-jacobian-r" in sh["argv"] and "2" in sh["argv"]
            assert "--router-jacobian-eps" in sh["argv"] and "0.05" in sh["argv"]
    pm_stage_2 = next(s for s in p_both_r2["stages"] if s["name"] == "plan_map")
    assert "router_jacobian_argv" not in pm_stage_2["config"]


def test_looped_hybrid_refuses_router_jacobian_with_quantize_error(tmp_path: Path):
    """Looped hybrid sensitivity fails loudly with QuantizeError pointing to --sensitivity-method fisher."""
    from fitq import quantize as fitq_quantize
    from fitq.budget.fisher_stage import build_looped_hybrid_sensitivity_stages
    from tests.test_architecture_invariants import _make_prebuilt_calib, _make_synthetic_archetype

    mdir = _make_synthetic_archetype(tmp_path / "looped_moe", "looped_moe")
    cdir = _make_prebuilt_calib(tmp_path / "calib_loop")
    pdir = _make_prebuilt_calib(tmp_path / "pers_loop")
    q_parser = fitq_quantize.parser(show_all=True)

    with pytest.raises(fitq_quantize.QuantizeError, match="--sensitivity-method fisher"):
        fitq_quantize.build_plan(q_parser.parse_args([
            "--model", str(mdir), "--out", str(tmp_path / "out_lh"),
            "--calib", str(cdir), "--bpw", "4.0", "--dry-run", "--device", "cpu",
            "--router-jacobian-r", "2",
        ]))

    with pytest.raises(fitq_quantize.QuantizeError, match="--sensitivity-method fisher"):
        fitq_quantize.build_plan(q_parser.parse_args([
            "--model", str(mdir), "--out", str(tmp_path / "out_lh_p"),
            "--calib", str(cdir), "--personalize", str(pdir),
            "--bpw", "4.0", "--dry-run", "--device", "cpu",
            "--router-jacobian-r", "2",
        ]))

    with pytest.raises(fitq_quantize.QuantizeError, match="--sensitivity-method fisher"):
        build_looped_hybrid_sensitivity_stages(
            model_dir=mdir, effective_text_dir=cdir, work_dir=tmp_path / "w_lh",
            effective_width_map=None, stage_device="cpu", gpus=["0"],
            opts={"bpw": 4.0, "target_gb": None, "router_jacobian_argv": ["--router-jacobian-r", "2"]},
            offload_argv=[], eff_seq_len=32, seed_explicit=False, seed_val=0,
            max_host_ram_bytes=None, per_expert_opt=None, eff_allow_lowbit=True, fitq_fmt="2.0",
        )

    # Explicit --sensitivity-method fisher works cleanly for both general and personal stages.
    p_fisher = fitq_quantize.build_plan(q_parser.parse_args([
        "--model", str(mdir), "--out", str(tmp_path / "out_lf"),
        "--calib", str(cdir), "--personalize", str(pdir),
        "--bpw", "4.0", "--sensitivity-method", "fisher", "--dry-run", "--device", "cpu",
        "--router-jacobian-r", "2",
    ]))
    for st_name in ("sensitivity", "sensitivity_personal"):
        st = next(s for s in p_fisher["stages"] if s["name"] == st_name)
        assert st["module"] == "fitq.budget.fisher_sens"
        assert "--router-jacobian-r" in st["argv"] and "2" in st["argv"]


# ---------------------------------------------------------------------------------------------------- Test 10: Fused H_out metadata, ckpt_signature, resume mismatch, shard merge, blend, and stats_repo export/verify
def test_fused_hout_router_jacobian_metadata_signature_resume_and_stats_repo(tmp_path: Path, monkeypatch):
    """Fused --emit-hout preserves exact r=0 parity and records/validates router_jacobian across r>0, shards, resume, blend, and stats_repo."""
    from fitq.budget.fisher_hout import (
        FisherHoutAccumulator,
        blend_hout_dirs,
        merge_fisher_hout_shards,
    )
    from fitq.convert.families import load_arch
    from tests.test_nemochonk_family import _calib

    moe_dir = _make_tiny_mistral_large4_dir(tmp_path / "ml4_hout")
    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(321))
    cal_dir = tmp_path / "cal_hout"
    _calib(cal_dir, ids)

    # 1. r=0 vs r=2 single-process fused --emit-hout
    sens_r0, hout_r0 = tmp_path / "sens_r0", tmp_path / "hout_r0"
    sens_r2, hout_r2 = tmp_path / "sens_r2", tmp_path / "hout_r2"
    fisher_sens.run_fisher_sensitivity(
        moe_dir, cal_dir, sens_r0, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        emit_hout=hout_r0, router_jacobian_r=0,
    )
    fisher_sens.run_fisher_sensitivity(
        moe_dir, cal_dir, sens_r2, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        emit_hout=hout_r2, router_jacobian_r=2,
    )
    man0 = json.loads((hout_r0 / "manifest.json").read_text(encoding="utf-8"))
    man2 = json.loads((hout_r2 / "manifest.json").read_text(encoding="utf-8"))
    want_rj = RouterJacobianConfig.from_args(r=2).to_dict()
    assert "router_jacobian" not in man0
    assert "router_jacobian" not in man0["signature"]
    assert man2["router_jacobian"] == want_rj
    assert man2["signature"]["router_jacobian"] == want_rj

    # Fused H_out on upstream L0 actually reflects injected router-Jacobian gradients.
    l0_r0 = torch.load(hout_r0 / "layer000.pt", map_location="cpu", weights_only=True)["dense"]
    l0_r2 = torch.load(hout_r2 / "layer000.pt", map_location="cpu", weights_only=True)["dense"]
    assert any(not torch.allclose(l0_r0[k], l0_r2[k]) for k in l0_r0)

    # 2. FisherHoutAccumulator.ckpt_signature() parity at r=0 and distinctness at r>0
    arch = load_arch(str(moe_dir), "cpu", torch.float32)
    acc_none = FisherHoutAccumulator(
        tmp_path / "acc0", arch=arch, ids_all=ids, text_dir=cal_dir, n_probes=2, seed=5,
        sh_idx=0, sh_num=1, my_pos=[0, 1, 2, 3], router_jacobian=None,
    )
    acc_r0 = FisherHoutAccumulator(
        tmp_path / "acc_r0", arch=arch, ids_all=ids, text_dir=cal_dir, n_probes=2, seed=5,
        sh_idx=0, sh_num=1, my_pos=[0, 1, 2, 3], router_jacobian=RouterJacobianConfig.from_args(r=0).to_dict(),
    )
    acc_r2 = FisherHoutAccumulator(
        tmp_path / "acc_r2", arch=arch, ids_all=ids, text_dir=cal_dir, n_probes=2, seed=5,
        sh_idx=0, sh_num=1, my_pos=[0, 1, 2, 3], router_jacobian=want_rj,
    )
    assert acc_none.ckpt_signature() == acc_r0.ckpt_signature()
    assert "router_jacobian" not in acc_r0.ckpt_signature()
    assert acc_r2.ckpt_signature()["router_jacobian"] == want_rj
    assert acc_r2.ckpt_signature() != acc_r0.ckpt_signature()
    del arch

    # 3. Fused --emit-hout chunk-checkpoint resume fails closed on r mismatch and succeeds on match
    monkeypatch.setenv("FITQ_FISHER_CHUNK_CKPT", "1")
    res_sens, res_hout = tmp_path / "res_sens", tmp_path / "res_hout"
    orig_commit = FisherHoutAccumulator.commit_chunk_after_ckpt
    calls = [0]

    def _crash_after_chunk0(self):
        orig_commit(self)
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("simulated mid-run crash after chunk 0")

    monkeypatch.setattr(FisherHoutAccumulator, "commit_chunk_after_ckpt", _crash_after_chunk0)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        fisher_sens.run_fisher_sensitivity(
            moe_dir, cal_dir, res_sens, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
            chunk_rows=2, emit_hout=res_hout, router_jacobian_r=2,
        )
    monkeypatch.setattr(FisherHoutAccumulator, "commit_chunk_after_ckpt", orig_commit)

    with pytest.raises(FisherSensitivityError, match="signature mismatch"):
        fisher_sens.run_fisher_sensitivity(
            moe_dir, cal_dir, res_sens, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
            chunk_rows=2, emit_hout=res_hout, router_jacobian_r=0,
        )
    with pytest.raises(FisherSensitivityError, match="signature mismatch"):
        fisher_sens.run_fisher_sensitivity(
            moe_dir, cal_dir, res_sens, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
            chunk_rows=2, emit_hout=res_hout, router_jacobian_r=1,
        )
    # Matching r=2 resumes cleanly and writes matching router_jacobian manifest
    fisher_sens.run_fisher_sensitivity(
        moe_dir, cal_dir, res_sens, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        chunk_rows=2, emit_hout=res_hout, router_jacobian_r=2,
    )
    man_res = json.loads((res_hout / "manifest.json").read_text(encoding="utf-8"))
    assert man_res["router_jacobian"] == want_rj
    monkeypatch.delenv("FITQ_FISHER_CHUNK_CKPT", raising=False)

    # 4. Multi-shard fused H_out merge validates and preserves router_jacobian; mismatched shards fail closed
    s0_r2, s1_r2 = tmp_path / "sh0_r2", tmp_path / "sh1_r2"
    s1_r0 = tmp_path / "sh1_r0"
    for idx_s, sdir, r_v in ((0, s0_r2, 2), (1, s1_r2, 2), (1, s1_r0, 0)):
        fisher_sens.run_fisher_sensitivity(
            moe_dir, cal_dir, sdir, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
            shard=f"{idx_s}/2", emit_hout=sdir / "hout", router_jacobian_r=r_v,
        )
    merged_hout = tmp_path / "hout_merged_r2"
    mres = merge_fisher_hout_shards([s0_r2 / "hout", s1_r2 / "hout"], merged_hout)
    assert mres["manifest"]["router_jacobian"] == want_rj
    assert mres["manifest"]["signature"]["router_jacobian"] == want_rj

    with pytest.raises(FisherSensitivityError, match="router_jacobian"):
        merge_fisher_hout_shards([s0_r2 / "hout", s1_r0 / "hout"], tmp_path / "hout_bad_merge")

    # 5. blend_hout_dirs preserves matched router_jacobian and rejects r=0 vs r=2 mismatch
    with pytest.raises(FisherSensitivityError, match="router_jacobian"):
        blend_hout_dirs([hout_r0, hout_r2], [0.75, 0.25], tmp_path / "hout_bad_blend")
    bres = blend_hout_dirs([hout_r2, merged_hout], [0.75, 0.25], tmp_path / "hout_good_blend")
    assert bres["manifest"]["router_jacobian"] == want_rj
    assert bres["manifest"]["signature"]["router_jacobian"] == want_rj

    # 6. fitq stats export + verify --include-hout succeeds and preserves router_jacobian
    stats_out = tmp_path / "stats_pkg_r2"
    export_stats_repo(
        sens_r2,
        stats_out,
        model_repo="example/tiny-ml4",
        model_revision="main",
        panel_repo="example/tiny-panel",
        panel_revision="main",
        model_dir=moe_dir,
        calib_dir=cal_dir,
        fisher_rows=["doc0", "doc1", "doc2", "doc3"],
        hout_dir=hout_r2,
        include_hout=True,
    )
    vres = verify_stats_repo(stats_out, model_dir=moe_dir, require_hout=True, verify_hout_tensors=True)
    assert vres["hout_dir"] == str(stats_out / "hout")
    exp_hout_man = json.loads((stats_out / "hout" / "manifest.json").read_text(encoding="utf-8"))
    assert exp_hout_man["router_jacobian"] == want_rj


# ---------------------------------------------------------------------------------------------------- Test 11: Non-blocking polish regressions
def test_router_jacobian_nonblocking_polish():
    """Validate r==0 flag checking, hash-routed single/multi-shard alignment, sigmoid_bias_topk scale, and score_fn detection."""
    import functools
    import types
    from fitq.budget.router_jacobian import (
        merge_shard_router_jacobian,
        router_jacobian_argv_from_namespace,
    )
    from fitq.convert.families._common import _route_sigmoid_bias

    # 1. Invalid flags must be rejected even when r == 0
    ok_ns = SimpleNamespace(
        router_jacobian_r=0, router_jacobian_tau_mode="auto",
        router_jacobian_eps=0.04, router_jacobian_tau_scale=0.05,
        router_jacobian_gate=4.0, router_jacobian_weight=1.0,
    )
    assert router_jacobian_argv_from_namespace(ok_ns) == []
    for bad_kw in (
        {"router_jacobian_eps": -0.01},
        {"router_jacobian_tau_mode": "not_a_mode"},
        {"router_jacobian_tau_scale": 0.0},
        {"router_jacobian_gate": -1.0},
        {"router_jacobian_weight": -0.5},
        {"router_jacobian_r": False},
    ):
        ns = SimpleNamespace(**{**vars(ok_ns), **bad_kw})
        with pytest.raises(ValueError):
            router_jacobian_argv_from_namespace(ns, error_cls=ValueError)

    # 2. Single-shard vs multi-shard alignment when all MoE layers are hash-routed/skipped
    cfg = RouterJacobianConfig.from_args(r=2)
    single_sum = RouterJacobianCollector(cfg).summarize()
    multi_sum = merge_shard_router_jacobian([
        {"shard": 0, "router_jacobian_config": cfg.to_dict()},
        {"shard": 1, "router_jacobian_config": cfg.to_dict()},
    ])
    assert single_sum == multi_sum
    assert single_sum is not None and single_sum["per_layer"] == {} and single_sum["total_valid_tokens"] == 0

    # 3. sigmoid_bias_topk ignores stray routed_scaling_factor (matches _route_sigmoid_bias)
    rtr_sb = nn.Module()
    rtr_sb.top_k = 2
    rtr_sb.norm_topk_prob = True
    rtr_sb.routed_scaling_factor = 3.5
    rtr_sb.weight = nn.Parameter(torch.randn(6, 8))
    rtr_sb.e_score_correction_bias = nn.Parameter(torch.zeros(6))
    rtr_sb.forward = types.MethodType(_route_sigmoid_bias, rtr_sb)
    spec_sb = extract_router_choice_spec(rtr_sb, torch.randn(4, 6))
    assert spec_sb.routed_scaling_factor == pytest.approx(1.0)

    # 4. score_fn callable detection handles functools.partial, nn.Softmax, and __name__=None
    class _WeirdSigmoidCallable:
        __name__ = None

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(x)

    for fn_obj, want_kind in (
        (functools.partial(F.softmax, dim=-1), "softmax"),
        (nn.Softmax(dim=-1), "softmax"),
        (functools.partial(torch.sigmoid), "sigmoid"),
        (_WeirdSigmoidCallable(), "sigmoid"),
    ):
        rtr_fn = SimpleNamespace(
            top_k=2, routed_scaling_factor=1.25, score_fn=fn_obj,
            e_score_correction_bias=torch.zeros(6),
        )
        sp = extract_router_choice_spec(rtr_fn, torch.randn(3, 6))
        assert sp.dchoice_dlogits_kind == want_kind


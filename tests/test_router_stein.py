# SPDX-License-Identifier: Apache-2.0
"""Unit tests for calibrated Stein-weight Rademacher router-flip pricing (fitq.budget.router_stein)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget.fisher_math import sample_hutchinson_head_probe_v
from fitq.budget.router_stein import (
    InlineShadowSigmaCalibrator,
    SteinRouterConfig,
    SteinRouterDiagAccumulator,
    _compute_choice_and_scores_from_gate_input,
    _compute_router_choice_and_scores,
    build_stein_router_config,
    compute_exact_swap_delta,
    compute_stein_rademacher_gate_grad,
    fitq_nmse_for_bpw,
    inject_stein_rademacher_router_vjp,
)
from fitq.convert.families._common import RMSNormFP32, topk_lowest
from fitq.convert.families.nemochonk import NemoChonkScoreRouter, _Reader


class _SyntheticExperts(nn.Module):
    """Minimal ungated clamped-ReLU^2 MoE experts module for CPU/GPU unit testing."""

    def __init__(self, E: int, d_lat: int, d_inter: int, clamp: float = 16.0):
        super().__init__()
        self.num_experts = E
        self.clamp = clamp
        self.gate_up_proj = nn.Parameter(torch.randn(E, d_inter, d_lat) * 0.15)
        self.down_proj = nn.Parameter(torch.randn(E, d_lat, d_inter) * 0.15)

    def _apply_gate(self, h: torch.Tensor) -> torch.Tensor:
        return (self.clamp * torch.tanh(h.float() / self.clamp)).relu().square().to(h.dtype)

    def forward(self, xh: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        T, d_lat = xh.shape
        K = indices.shape[1]
        out = torch.zeros((T, d_lat), dtype=torch.float32, device=xh.device)
        for t in range(T):
            for k in range(K):
                e = int(indices[t, k].item())
                h = self._apply_gate(F.linear(xh[t : t + 1], self.gate_up_proj[e]))
                y = F.linear(h, self.down_proj[e]).float()
                out[t] += weights[t, k].float() * y[0]
        return out.to(xh.dtype)


class _SyntheticWideMoEBlock(nn.Module):
    def __init__(self, tc: SimpleNamespace):
        super().__init__()
        self.shortcut_moe_reader = _Reader(tc.num_residual_streams)
        self.shortcut_moe_pre_norm = RMSNormFP32(tc.hidden_size, tc.rms_norm_eps)
        self.gate = NemoChonkScoreRouter(tc)
        self.routed_expert_down_proj = nn.Linear(tc.hidden_size, tc.expert_hidden_size, bias=False)
        self.experts = _SyntheticExperts(tc.num_experts, tc.expert_hidden_size, tc.moe_intermediate_size)
        self.routed_expert_norm = RMSNormFP32(tc.expert_hidden_size, tc.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(tc.expert_hidden_size, tc.hidden_size, bias=False)
        with torch.no_grad():
            self.shortcut_moe_reader.read_logit.normal_(0.0, 0.3)
            self.shortcut_moe_pre_norm.weight.fill_(1.0)
            self.routed_expert_norm.weight.fill_(1.0)
            self.gate.weight.normal_(0.0, 0.15)
            self.gate.router_biases.normal_(0.0, 0.02)

    def forward(self, xb: torch.Tensor):
        routed_in = self.shortcut_moe_pre_norm(self.shortcut_moe_reader(xb))
        _, weights, indices = self.gate(routed_in)
        xh = self.routed_expert_down_proj(routed_in).flatten(0, -2)
        y_ex = self.experts(xh, indices, weights)
        y_up = self.routed_expert_up_proj(self.routed_expert_norm(y_ex)).view_as(routed_in)
        streams = xb.unflatten(-1, (3, -1)).clone()
        streams[:, :, 0, :] = streams[:, :, 0, :] + y_up
        return streams.flatten(-2), xh, y_ex


class _SyntheticSoftmaxGate(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int, *, norm_topk_prob: bool, scale: float = 1.0):
        super().__init__()
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = scale
        self.scoring_func = "softmax"
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_size) * 0.25)


def _exact_finite_flip_y_new(
    experts: _SyntheticExperts,
    xh: torch.Tensor,
    scores: torch.Tensor,
    top_idx: torch.Tensor,
    K: int,
    scale: float,
    renorm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids_old = top_idx[:, :K]
    ids_new = torch.cat([top_idx[:, : K - 1], top_idx[:, K : K + 1]], dim=1)
    s_old = scores.gather(1, ids_old).double()
    s_new = scores.gather(1, ids_new).double()
    if renorm:
        w_old = (scale * s_old / s_old.sum(-1, keepdim=True)).float()
        w_new = (scale * s_new / s_new.sum(-1, keepdim=True)).float()
    else:
        w_old = (scale * s_old).float()
        w_new = (scale * s_new).float()
    return experts(xh, ids_old, w_old), experts(xh, ids_new, w_new)


def test_pointwise_jacobian_and_noncontiguous_slice() -> None:
    torch.manual_seed(42)
    tc = SimpleNamespace(
        hidden_size=16, expert_hidden_size=8, moe_intermediate_size=12,
        num_experts=12, num_experts_per_tok=3, routed_scaling_factor=2.0,
        router_bias_space="score", num_residual_streams=3, rms_norm_eps=1e-5,
    )
    arch = SimpleNamespace(tc=tc)
    block = _SyntheticWideMoEBlock(tc)
    B, Sc, Si, W = 2, 6, 4, 48
    xb = torch.randn(B, Si, W, dtype=torch.float32)

    with torch.no_grad():
        c0, _, _ = _compute_router_choice_and_scores(block, arch, xb)
        _, top_idx = topk_lowest(c0, tc.num_experts_per_tok + 1)
        idx_K, idx_K1 = top_idx[:, tc.num_experts_per_tok - 1], top_idx[:, tc.num_experts_per_tok]

    xb_req = xb.reshape(-1, W).detach().float().requires_grad_(True)
    c_req, _, _ = _compute_router_choice_and_scores(block, arch, xb_req)
    diff = c_req.gather(1, idx_K[:, None]).squeeze(-1) - c_req.gather(1, idx_K1[:, None]).squeeze(-1)
    (v_auto,) = torch.autograd.grad(diff.sum(), (xb_req,))

    eps = 1e-3
    t_chk = 3
    v_fd = torch.zeros(W, dtype=torch.float64)
    with torch.no_grad():
        for d in range(W):
            xp = xb.reshape(-1, W).clone()
            xm = xb.reshape(-1, W).clone()
            xp[t_chk, d] += eps
            xm[t_chk, d] -= eps
            cp, _, _ = _compute_router_choice_and_scores(block, arch, xp)
            cm, _, _ = _compute_router_choice_and_scores(block, arch, xm)
            v_fd[d] = (
                float(cp[t_chk, idx_K[t_chk]] - cp[t_chk, idx_K1[t_chk]])
                - float(cm[t_chk, idx_K[t_chk]] - cm[t_chk, idx_K1[t_chk]])
            ) / (2.0 * eps)
    rel_err = float((v_auto[t_chk].double() - v_fd).norm() / v_fd.norm().clamp_min(1e-12))
    assert rel_err < 1e-3

    routed_in_req = block.shortcut_moe_pre_norm(block.shortcut_moe_reader(xb.reshape(-1, W))).detach().float().requires_grad_(True)
    z_chk = F.linear(routed_in_req, block.gate.weight.float())
    s_chk = z_chk.sigmoid()
    c_chk = s_chk + block.gate.router_biases.float()
    diff_chk = c_chk.gather(1, idx_K[:, None]).squeeze(-1) - c_chk.gather(1, idx_K1[:, None]).squeeze(-1)
    (v_routed_auto,) = torch.autograd.grad(diff_chk.sum(), (routed_in_req,))
    with torch.no_grad():
        sK = s_chk.gather(1, idx_K[:, None])
        sK1 = s_chk.gather(1, idx_K1[:, None])
        v_closed = (sK * (1.0 - sK)) * block.gate.weight.float()[idx_K] - (sK1 * (1.0 - sK1)) * block.gate.weight.float()[idx_K1]
        assert float((v_routed_auto - v_closed).abs().max().item()) < 1e-6

    P = 4
    G_cur = torch.randn(P, B, Sc, W, dtype=torch.float32)
    G_cur_before = G_cur.clone()
    G_mb = G_cur[:, :, :Si, :]
    assert not G_mb.is_contiguous()
    with torch.no_grad():
        _, xh, y_ex = block(xb)
    g_ex_all = torch.randn(P, B, Si, tc.expert_hidden_size, dtype=torch.float32)
    st = inject_stein_rademacher_router_vjp(
        arch=arch, lmod=block, ex_mod=block.experts, l_i=5,
        xb=xb, G_mb=G_mb, g_ex_all=g_ex_all, xh=xh, vm_mb=torch.ones(B, Si, dtype=torch.bool),
        sigma_l=0.05, row_global_ids=[0, 1], base_seed=0, min_z=0.01, max_z=10.0, y_ex_out=y_ex,
    )
    assert st["active_tokens"] > 0
    assert not torch.equal(G_cur[:, :, :Si, :], G_cur_before[:, :, :Si, :])
    assert torch.equal(G_cur[:, :, Si:, :], G_cur_before[:, :, Si:, :])


def test_exact_stein_variance_identity() -> None:
    torch.manual_seed(123)
    tc = SimpleNamespace(
        hidden_size=12, expert_hidden_size=6, moe_intermediate_size=10,
        num_experts=8, num_experts_per_tok=2, routed_scaling_factor=2.0,
        router_bias_space="score", num_residual_streams=3, rms_norm_eps=1e-5,
    )
    arch = SimpleNamespace(tc=tc)
    block = _SyntheticWideMoEBlock(tc)
    with torch.no_grad():
        block.gate.router_biases.normal_(0.0, 0.15)
    B, S, W, sigma = 1, 8, 36, 0.08
    xb = torch.randn(B, S, W, dtype=torch.float32)
    with torch.no_grad():
        _, xh, y_ex = block(xb)
    g_stock_0 = torch.randn(1, B, S, W, dtype=torch.float32)
    g_ex_0 = torch.randn(1, B, S, tc.expert_hidden_size, dtype=torch.float32)
    dx_probe = torch.randn(B, S, W, dtype=torch.float32)
    vm = torch.ones(B, S, dtype=torch.bool)

    with torch.no_grad():
        c0, sc0, _ = _compute_router_choice_and_scores(block, arch, xb)
        top_vals, top_idx = topk_lowest(c0, 3)
        idx_K, idx_K1 = top_idx[:, 1], top_idx[:, 2]
        m = (top_vals[:, 1] - top_vals[:, 2]).double()
        act = (m > 0.15 * sigma) & (m < 3.5 * sigma)
        assert act.any()
        y_old_gt, y_new_gt = _exact_finite_flip_y_new(block.experts, xh, sc0, top_idx, 2, 2.0, renorm=True)
        D_true = 0.5 * (g_ex_0[0, 0].double() * (y_new_gt - y_old_gt).double()).sum(-1) ** 2
        z = m / sigma
        phi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        lam = torch.where(act, D_true * m * phi / (2.0 * sigma ** 3), torch.zeros_like(D_true))

    xb_req = xb.reshape(S, W).detach().requires_grad_(True)
    c_req, _, _ = _compute_router_choice_and_scores(block, arch, xb_req)
    diff = c_req.gather(1, idx_K[:, None]).squeeze(-1) - c_req.gather(1, idx_K1[:, None]).squeeze(-1)
    (v_all,) = torch.autograd.grad(diff.sum(), (xb_req,))
    v_all = v_all.detach().double()

    expected_norm2_inc = float((2.0 * lam * v_all.pow(2).sum(-1)).sum().item())
    dm_probe = (v_all * dx_probe.reshape(S, W).double()).sum(-1)
    expected_kl_inc = float((lam * dm_probe.pow(2)).sum().item())
    g_stock_0 = g_stock_0 * (math.sqrt(expected_norm2_inc) / g_stock_0.norm().clamp_min(1e-12))

    P = 4096
    G_mb = g_stock_0.expand(P, B, S, W).clone()
    g_ex_all = g_ex_0.expand(P, B, S, tc.expert_hidden_size).clone()
    inject_stein_rademacher_router_vjp(
        arch=arch, lmod=block, ex_mod=block.experts, l_i=5,
        xb=xb, G_mb=G_mb, g_ex_all=g_ex_all, xh=xh, vm_mb=vm,
        sigma_l=sigma, row_global_ids=[7], base_seed=99, min_z=0.15, max_z=3.5, y_ex_out=y_ex,
    )
    delta_g = G_mb.double() - g_stock_0.double()
    emp_pure_dg2 = float(delta_g.pow(2).sum(dim=(1, 2, 3)).mean().item())
    emp_norm2_inc = float((G_mb.double().pow(2).sum(dim=(1, 2, 3)).mean() - g_stock_0.double().pow(2).sum()).item())
    a_tot = (G_mb.double() * dx_probe.double().unsqueeze(0)).sum(dim=(1, 2, 3))
    a_stk = (g_stock_0.double() * dx_probe.double().unsqueeze(0)).sum(dim=(1, 2, 3))
    da = (delta_g * dx_probe.double().unsqueeze(0)).sum(dim=(1, 2, 3))
    emp_kl_inc = float((0.5 * (a_tot ** 2).mean() - 0.5 * (a_stk ** 2).mean()).item())
    emp_pure_da2 = float((0.5 * (da ** 2).mean()).item())

    assert abs(emp_pure_dg2 - expected_norm2_inc) / max(expected_norm2_inc, 1e-12) < 1e-5
    assert abs(emp_norm2_inc - expected_norm2_inc) / max(expected_norm2_inc, 1e-12) < 0.05
    assert abs(emp_pure_da2 - expected_kl_inc) / max(expected_kl_inc, 1e-12) < 0.05
    assert abs(emp_kl_inc - expected_kl_inc) / max(expected_kl_inc, 1e-12) < 0.08


def test_exact_nats_physical_calibration() -> None:
    torch.manual_seed(777)
    tc = SimpleNamespace(
        hidden_size=32, expert_hidden_size=32, moe_intermediate_size=24,
        num_experts=16, num_experts_per_tok=6, routed_scaling_factor=2.5,
        router_bias_space="score", num_residual_streams=3, rms_norm_eps=1e-5,
    )
    arch = SimpleNamespace(tc=tc)
    W_dim, V, B, S, sigma = 3 * tc.hidden_size, 32, 2, 16, 0.015
    block = _SyntheticWideMoEBlock(tc)
    with torch.no_grad():
        block.experts.down_proj.mul_(0.20)
        block.gate.router_biases.normal_(0.0, 0.08)
    W_up = nn.Linear(W_dim, W_dim, bias=False)
    W_head = nn.Parameter(torch.randn(V, tc.hidden_size) * 0.35)
    readout = _Reader(3)
    with torch.no_grad():
        readout.read_logit.zero_()
    x0 = torch.randn(B, S, W_dim, dtype=torch.float32)
    scored_mask = torch.zeros(B, S, dtype=torch.bool)
    scored_mask[:, S // 2 :] = True
    T_scored = int(scored_mask.sum().item())

    xb_req = W_up(x0).detach().requires_grad_(True)
    y_blk, xh, y_ex = block(xb_req)
    logits_clean = F.linear(readout(y_blk), W_head)

    P = 64
    v_probes = torch.zeros(P, B, S, V, dtype=torch.float32)
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for r in range(B):
            pos = torch.nonzero(scored_mask[r], as_tuple=False).squeeze(-1)
            v_r = sample_hutchinson_head_probe_v(logits_clean[r].index_select(0, pos), n_probes=P, generator=gen)
            v_probes[:, r].index_copy_(1, pos, v_r)
    g_ex_all = torch.zeros(P, B, S, tc.expert_hidden_size, dtype=torch.float32)
    G_mb = torch.zeros(P, B, S, W_dim, dtype=torch.float32)
    for p in range(P):
        gx, ge = torch.autograd.grad((logits_clean * v_probes[p]).sum(), (xb_req, y_ex), retain_graph=(p < P - 1))
        G_mb[p].copy_(gx)
        g_ex_all[p].copy_(ge.reshape(B, S, -1))

    diag_acc = SteinRouterDiagAccumulator(
        SteinRouterConfig(mode="stein_rademacher", sigma_by_layer={5: sigma}, min_z=0.0, max_z=5.0)
    )
    inject_stein_rademacher_router_vjp(
        arch=arch, lmod=block, ex_mod=block.experts, l_i=5,
        xb=xb_req.detach(), G_mb=G_mb, g_ex_all=g_ex_all, xh=xh.detach(),
        vm_mb=torch.ones(B, S, dtype=torch.bool),
        sigma_l=sigma, row_global_ids=[0, 1], base_seed=5, min_z=0.0, max_z=5.0,
        y_ex_out=y_ex.detach(), diag_acc=diag_acc,
    )
    pred_flip_kl = diag_acc.summarize(T_scored)["total_pred_flip_kl_gated_nats"]

    with torch.no_grad():
        log_p = F.log_softmax(logits_clean, dim=-1)
        p_clean = log_p.exp()
        c0, sc0, _ = _compute_router_choice_and_scores(block, arch, xb_req.detach())
        top_vals, top_idx = topk_lowest(c0, 7)
        m_clean = top_vals[:, 5] - top_vals[:, 6]
        y_old_gt, y_new_gt = _exact_finite_flip_y_new(block.experts, xh.detach(), sc0, top_idx, 6, 2.5, renorm=True)
        emp_kls = []
        for _ in range(600):
            flipped = (m_clean + torch.randn(B * S) * sigma) < 0.0
            y_ex_mc = torch.where(flipped.unsqueeze(-1), y_new_gt, y_old_gt)
            y_up_mc = block.routed_expert_up_proj(block.routed_expert_norm(y_ex_mc)).view(B, S, -1)
            streams_mc = xb_req.detach().unflatten(-1, (3, -1)).clone()
            streams_mc[:, :, 0, :] = streams_mc[:, :, 0, :] + y_up_mc
            log_q = F.log_softmax(F.linear(readout(streams_mc.flatten(-2)), W_head), dim=-1)
            emp_kls.append(float(((p_clean * (log_p - log_q)).sum(dim=-1))[scored_mask].mean().item()))
        emp_flip_kl = float(np.mean(emp_kls))

    ratio = pred_flip_kl / max(emp_flip_kl, 1e-12)
    assert 0.80 <= ratio <= 1.25


def test_exact_renorm_score_bias_spike_elimination_and_softmax() -> None:
    torch.manual_seed(2027)
    tc = SimpleNamespace(
        hidden_size=16, expert_hidden_size=8, moe_intermediate_size=12,
        num_experts=10, num_experts_per_tok=3, routed_scaling_factor=3.16,
        router_bias_space="score", num_residual_streams=3, rms_norm_eps=1e-5,
    )
    arch = SimpleNamespace(tc=tc)
    block = _SyntheticWideMoEBlock(tc)
    B, S, W = 1, 6, 48
    xb = torch.randn(B, S, W, dtype=torch.float32)

    with torch.no_grad():
        block.gate.weight.zero_()
        u_mean = torch.zeros(tc.hidden_size)
        u_mean[0] = 1.0
        xb_aligned = xb.clone() * 0.15
        for st_i in range(3):
            xb_aligned[:, :, st_i * 16 : (st_i + 1) * 16] += 2.0 * u_mean
        routed_in = block.shortcut_moe_pre_norm(block.shortcut_moe_reader(xb_aligned)).reshape(-1, 16)
        scale_u = 1.0 / float((routed_in * u_mean).sum(dim=-1).mean().item())

        block.gate.weight[0] = 0.85 * scale_u * u_mean
        block.gate.weight[1] = 0.80 * scale_u * u_mean
        block.gate.weight[2] = 0.62 * scale_u * u_mean
        block.gate.weight[3] = -5.30 * scale_u * u_mean
        for e in range(4, 10):
            block.gate.weight[e] = -4.0 * scale_u * u_mean

        block.gate.router_biases.zero_()
        block.gate.router_biases[0] = 0.30
        block.gate.router_biases[1] = 0.25
        block.gate.router_biases[2] = -0.25
        block.gate.router_biases[3] = 0.388
        for e in range(4, 10):
            block.gate.router_biases[e] = -0.50
        block.experts.down_proj[3].mul_(15.0)

        _, xh, y_ex = block(xb_aligned)
        c0, sc0, _ = _compute_router_choice_and_scores(block, arch, xb_aligned)
        _, top_idx = topk_lowest(c0, 4)
        s_K = sc0.gather(1, top_idx[:, 2:3]).squeeze(-1)
        s_K1 = sc0.gather(1, top_idx[:, 3:4]).squeeze(-1)
        assert float((s_K1 / s_K).max().item()) < 0.05

        y_old_gt, y_new_gt = _exact_finite_flip_y_new(block.experts, xh, sc0, top_idx, 3, 3.16, renorm=True)
        dy_gt = y_new_gt - y_old_gt
        y_K = torch.stack([
            F.linear(block.experts._apply_gate(F.linear(xh[t:t+1], block.experts.gate_up_proj[2])), block.experts.down_proj[2])[0]
            for t in range(S)
        ])
        y_K1 = torch.stack([
            F.linear(block.experts._apply_gate(F.linear(xh[t:t+1], block.experts.gate_up_proj[3])), block.experts.down_proj[3])[0]
            for t in range(S)
        ])
        s_keep_sum = sc0.gather(1, top_idx[:, :2]).double().sum(dim=-1)
        dy_exact = compute_exact_swap_delta(
            y_old=y_ex, y_K=y_K, y_K1=y_K1,
            s_keep_sum=s_keep_sum, s_K=s_K, s_K1=s_K1,
            scale=3.16, renorm=True,
        )
        assert float((dy_exact - dy_gt).abs().max().item()) < 1e-6

        # Verify naive w_b * (E_{K+1} - E_K) creates >20x spurious spike that exact_renorm eliminates.
        g_ex = torch.randn(4, B, S, 8)
        G_mb = torch.zeros(4, B, S, W)
        D_gt = 0.5 * ((g_ex[:, 0].double() * dy_gt.double().unsqueeze(0)).sum(dim=-1) ** 2).mean(dim=0)
        w_b = (3.16 * s_K.double() / (s_keep_sum + s_K.double())).float()
        D_naive = 0.5 * ((g_ex[:, 0].double() * (w_b.unsqueeze(-1) * (y_K1 - y_K)).double().unsqueeze(0)).sum(dim=-1) ** 2).mean(dim=0)
        assert float((D_naive.sum() / D_gt.sum().clamp_min(1e-18)).item()) > 20.0

        st = inject_stein_rademacher_router_vjp(
            arch=arch, lmod=block, ex_mod=block.experts, l_i=25,
            xb=xb_aligned, G_mb=G_mb, g_ex_all=g_ex, xh=xh, vm_mb=torch.ones(B, S, dtype=torch.bool),
            sigma_l=0.02, row_global_ids=[0], base_seed=0, min_z=0.0, max_z=5.0, y_ex_out=y_ex,
        )
        assert abs(st["sum_D_active"] - float(D_gt.sum().item())) / max(float(D_gt.sum().item()), 1e-12) < 1e-6

        # Degenerate S_new == 0 guard returns -y_old cleanly.
        dy_zero = compute_exact_swap_delta(
            y_old=y_ex, y_K=y_K, y_K1=y_K1,
            s_keep_sum=torch.zeros(S), s_K=torch.ones(S), s_K1=torch.zeros(S),
            scale=3.16, renorm=True,
        )
        assert bool(torch.isfinite(dy_zero).all().item())
        assert float((dy_zero + y_ex).abs().max().item()) < 1e-6

        # Standard softmax routers (renorm=True and renorm=False).
        for renorm_flag in (True, False):
            sm_lmod = nn.Module()
            sm_lmod.gate = _SyntheticSoftmaxGate(8, 10, top_k=3, norm_topk_prob=renorm_flag, scale=1.0)
            sm_experts = _SyntheticExperts(10, 8, 12)
            sm_arch = SimpleNamespace(tc=SimpleNamespace(scoring_func="softmax"))
            x_sm = torch.randn(1, S, 8, dtype=torch.float32)
            c_sm, p_sm, _ = _compute_router_choice_and_scores(sm_lmod, sm_arch, x_sm)
            _, tidx_sm = topk_lowest(c_sm, 4)
            y_old_sm, y_new_sm = _exact_finite_flip_y_new(sm_experts, x_sm[0], p_sm, tidx_sm, 3, 1.0, renorm=renorm_flag)
            D_gt_sm = 0.5 * ((torch.ones(4, S, 8).double() * (y_new_sm - y_old_sm).double().unsqueeze(0)).sum(dim=-1) ** 2).mean(dim=0)
            st_sm = inject_stein_rademacher_router_vjp(
                arch=sm_arch, lmod=sm_lmod, ex_mod=sm_experts, l_i=1,
                xb=x_sm, G_mb=torch.zeros(4, 1, S, 8), g_ex_all=torch.ones(4, 1, S, 8),
                xh=x_sm[0], vm_mb=torch.ones(1, S, dtype=torch.bool),
                sigma_l=1.0, row_global_ids=[0], base_seed=0, min_z=0.0, max_z=10.0, y_ex_out=y_old_sm,
            )
            assert abs(st_sm["sum_D_active"] - float(D_gt_sm.sum().item())) / max(float(D_gt_sm.sum().item()), 1e-12) < 1e-6


def test_empty_active_and_off_mode_metadata() -> None:
    assert SteinRouterConfig(mode="off").metadata() is None
    torch.manual_seed(7)
    tc = SimpleNamespace(
        hidden_size=12, expert_hidden_size=6, moe_intermediate_size=10,
        num_experts=8, num_experts_per_tok=2, routed_scaling_factor=2.0,
        router_bias_space="score", num_residual_streams=3, rms_norm_eps=1e-5,
    )
    arch = SimpleNamespace(tc=tc)
    block = _SyntheticWideMoEBlock(tc)
    xb = torch.randn(2, 6, 36)
    with torch.no_grad():
        _, xh, y_ex = block(xb)
    G_mb = torch.randn(4, 2, 6, 36)
    G_before = G_mb.clone()
    st = inject_stein_rademacher_router_vjp(
        arch=arch, lmod=block, ex_mod=block.experts, l_i=5,
        xb=xb, G_mb=G_mb, g_ex_all=torch.randn(4, 2, 6, 6), xh=xh,
        vm_mb=torch.ones(2, 6, dtype=torch.bool),
        sigma_l=0.05, row_global_ids=[0, 1], base_seed=0, min_z=99.0, max_z=100.0, y_ex_out=y_ex,
    )
    assert st["active_tokens"] == 0.0
    assert st["valid_tokens"] == 12.0
    assert torch.equal(G_mb, G_before)


def test_inline_shadow_sigma_calibrator_and_ladder_nmse() -> None:
    # Monotonic FITQ20_LADDER distortion lookup
    m8 = fitq_nmse_for_bpw(8.0)
    m6 = fitq_nmse_for_bpw(6.0)
    m28 = fitq_nmse_for_bpw(2.8)
    m2 = fitq_nmse_for_bpw(2.0)
    assert 0.0 < m8 < m6 < m28 < m2 < 1.0

    torch.manual_seed(321)
    tc = SimpleNamespace(
        hidden_size=16, expert_hidden_size=8, moe_intermediate_size=12,
        num_experts=10, num_experts_per_tok=3, routed_scaling_factor=2.5,
        router_bias_space="score", num_residual_streams=3, rms_norm_eps=1e-5,
    )
    arch = SimpleNamespace(tc=tc)
    blocks = [(_SyntheticWideMoEBlock(tc), 0), (_SyntheticWideMoEBlock(tc), 1)]
    B, S, W = 4, 8, 48
    h_clean_0 = torch.randn(B, S, W)
    cal_ids = torch.zeros(B, S, dtype=torch.long)
    cal_vm = torch.ones(B, S, dtype=torch.bool)

    def _run_app(_arch, lmod, _l_i, x, _ids, _app_idx, _is_looped):
        y, _, _ = lmod(x)
        return y

    for mode in ("weight_rms", "output_rms"):
        cal = InlineShadowSigmaCalibrator(
            cal_ids=cal_ids, cal_vm=cal_vm, cal_row_lens=[S] * B,
            fwd_bs=2, dev=torch.device("cpu"), dtype=torch.float32,
            target_bpw=2.8, core_bpw=6.0, noise_mode=mode, seed=0,
        )
        cal.init_from_clean_embed(h_clean_0)
        h_cl = h_clean_0
        for lmod, li in blocks:
            w_before = lmod.routed_expert_up_proj.weight.detach().clone()
            cal.step_layer(
                arch=arch, lmod=lmod, l_i=li, app_idx=li, is_looped=False,
                run_app_fn=_run_app, h_clean_before=h_cl,
                ex_mod=lmod.experts, has_fused_ex=True,
                quantized_linear_keys=None, layer_prefix=f"layers.{li}.",
            )
            # Hooks must be removed cleanly and weights untouched.
            assert len(lmod.routed_expert_up_proj._forward_hooks) == 0
            assert len(lmod.experts._forward_hooks) == 0
            assert torch.equal(lmod.routed_expert_up_proj.weight, w_before)
            h_cl = _run_app(arch, lmod, li, h_cl, cal_ids, li, False)

        assert 0 in cal.sigma_by_layer and 1 in cal.sigma_by_layer
        assert math.isfinite(cal.sigma_by_layer[0]) and cal.sigma_by_layer[0] > 0.0
        assert math.isfinite(cal.sigma_by_layer[1]) and cal.sigma_by_layer[1] > cal.sigma_by_layer[0]


def test_multiboundary_3x3_norm_scaling_and_vjp_all_router_modes() -> None:
    """Verify exact analytical router VJP and 1/sqrt(B_in*B_out) marginal normalization across all router modes."""
    torch.manual_seed(2027)
    for bias_space in ("score", "logit", "softmax", "softmax_prob"):
        tc = SimpleNamespace(
            hidden_size=32, routed_expert_hidden_size=16, moe_intermediate_size=12,
            n_routed_experts=16, num_experts_per_tok=4, routed_scaling_factor=2.5,
            router_bias_space=bias_space, norm_topk_prob=True,
        )
        gate = NemoChonkScoreRouter(SimpleNamespace(
            hidden_size=32, num_experts=16, num_experts_per_tok=4, routed_scaling_factor=2.5,
        ))
        gate.top_k = 4
        gate.norm_topk_prob = True
        with torch.no_grad():
            gate.weight.normal_(0.0, 0.25)
            gate.router_biases.normal_(0.0, 0.08)
        ex_mod = _SyntheticExperts(16, 16, 12)
        lmod = SimpleNamespace(gate=gate)
        arch = SimpleNamespace(tc=tc, router=lambda m: m.gate)

        P, B, S = 4, 2, 8
        T = B * S
        x_gate = torch.randn(T, 32, dtype=torch.float32)
        xh = torch.randn(T, 16, dtype=torch.float32)
        g_ex = torch.randn(P, B, S, 16, dtype=torch.float32)
        vm = torch.ones(B, S, dtype=torch.bool)
        with torch.no_grad():
            c, sc, _ = _compute_choice_and_scores_from_gate_input(gate, arch, x_gate)
            _, top_i = topk_lowest(c, 4)
            w = sc.gather(1, top_i)
            w = w / (w.sum(-1, keepdim=True) + 1e-20) * 2.5
            y_ex = ex_mod(xh, top_i, w)

        vals, _ = topk_lowest(c, 7)
        sigma_l = float((vals[:, 3] - vals[:, 4]).median().item()) * 1.5 + 1e-3

        dg_auto, st_auto = compute_stein_rademacher_gate_grad(
            arch=arch, lmod=lmod, ex_mod=ex_mod, l_i=7,
            x_gate_in=x_gate, g_ex_all=g_ex, xh=xh, vm_mb=vm,
            sigma_l=sigma_l, row_global_ids=[3, 9], base_seed=42,
            min_z=0.15, max_z=3.5, boundary_in=3, boundary_out=3, boundary_norm="auto", y_ex_out=y_ex,
        )
        dg_none, st_none = compute_stein_rademacher_gate_grad(
            arch=arch, lmod=lmod, ex_mod=ex_mod, l_i=7,
            x_gate_in=x_gate, g_ex_all=g_ex, xh=xh, vm_mb=vm,
            sigma_l=sigma_l, row_global_ids=[3, 9], base_seed=42,
            min_z=0.15, max_z=3.5, boundary_in=3, boundary_out=3, boundary_norm="none", y_ex_out=y_ex,
        )
        assert dg_auto is not None and dg_none is not None
        assert st_auto["active_pairs"] > st_auto["active_tokens"]
        # Exact 1/sqrt(3) gradient scaling (1/3 lambda scaling) for 3x3 auto vs none!
        assert float((dg_auto - dg_none / math.sqrt(3.0)).abs().max().item()) < 1e-6
        assert abs(st_auto["pred_flip_kl_sum_gated"] - st_none["pred_flip_kl_sum_gated"] / 3.0) < 1e-10

        # Verify analytical router VJP vs torch.autograd.grad to <1e-6
        x_req = x_gate.detach().clone().requires_grad_(True)
        c_req, _, mode_tag = _compute_choice_and_scores_from_gate_input(gate, arch, x_req)
        g_c_test = torch.randn_like(c_req)
        (g_x_auto,) = torch.autograd.grad((c_req * g_c_test).sum(), (x_req,))
        with torch.no_grad():
            if mode_tag == "sigmoid":
                g_z_test = g_c_test * (sc * (1.0 - sc))
            elif mode_tag == "linear":
                g_z_test = g_c_test
            else:
                g_z_test = sc * (g_c_test - (g_c_test * sc).sum(dim=-1, keepdim=True))
            g_x_ana = torch.matmul(g_z_test, gate.weight.detach().float())
        assert float((g_x_ana - g_x_auto).abs().max().item()) < 1e-6

        # Verify exact 3x3 Stein variance identity with vectorized Monte Carlo probes
        dx = torch.randn_like(x_gate) * 1e-2
        P_mc = 4096
        g_ex_mc = g_ex.repeat(P_mc // P, 1, 1, 1)
        dg_mc, _ = compute_stein_rademacher_gate_grad(
            arch=arch, lmod=lmod, ex_mod=ex_mod, l_i=7,
            x_gate_in=x_gate, g_ex_all=g_ex_mc, xh=xh, vm_mb=vm,
            sigma_l=sigma_l, row_global_ids=[3, 9], base_seed=1234,
            min_z=0.15, max_z=3.5, boundary_in=3, boundary_out=3, boundary_norm="auto", y_ex_out=y_ex,
        )
        assert dg_mc is not None
        dots = (dg_mc * dx.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)
        per_p = (0.5 * dots.pow(2)).sum(dim=-1)
        mc_val = float(per_p.mean().item())
        mc_se = float(per_p.std(unbiased=True).item() / math.sqrt(P_mc))

        # Exact FP64 finite-difference directional derivative of choice
        with torch.no_grad():
            def _choice_f64(x_in: torch.Tensor) -> torch.Tensor:
                logits64 = F.linear(x_in.double(), gate.weight.detach().double())
                if bias_space == "score":
                    return logits64.sigmoid() + gate.router_biases.detach().double()
                if bias_space == "logit":
                    return logits64 + gate.router_biases.detach().double()
                if bias_space == "softmax":
                    return logits64
                return F.softmax(logits64, dim=-1)
            eps64 = 1e-7
            dc_fd = (_choice_f64(x_gate.double() + eps64 * dx.double()) - _choice_f64(x_gate.double() - eps64 * dx.double())) / (2.0 * eps64)
            K, b_in, b_out = 4, 3, 3
            top_vals, top_idx = topk_lowest(c, K + b_out)
            in_r = [K - 1 - i for i in range(b_in)]
            out_r = [K + j for j in range(b_out)]
            m_p = (top_vals[:, in_r].unsqueeze(2) - top_vals[:, out_r].unsqueeze(1)).clamp_min(0.0)
            pa = (m_p / sigma_l > 0.15) & (m_p / sigma_l < 3.5)
            s_topk = sc.gather(1, top_idx[:, :K]).double()
            s_base = s_topk[:, : K - b_in].sum(dim=-1)
            s_in = s_topk[:, in_r]
            s_out = sc.gather(1, top_idx[:, out_r]).double()
            g_flat = g_ex.reshape(P, T, -1).float()
            exact_val = 0.0
            for t in range(T):
                for i in range(b_in):
                    s_keep = s_base[t] + sum(s_in[t, k] for k in range(b_in) if k != i)
                    e_a = int(top_idx[t, in_r[i]].item())
                    ya = F.linear(ex_mod._apply_gate(F.linear(xh[t : t + 1], ex_mod.gate_up_proj[e_a])), ex_mod.down_proj[e_a])
                    for j in range(b_out):
                        if not bool(pa[t, i, j].item()):
                            continue
                        e_b = int(top_idx[t, out_r[j]].item())
                        yb_e = F.linear(ex_mod._apply_gate(F.linear(xh[t : t + 1], ex_mod.gate_up_proj[e_b])), ex_mod.down_proj[e_b])
                        dy = compute_exact_swap_delta(
                            y_old=y_ex[t : t + 1], y_K=ya, y_K1=yb_e,
                            s_keep_sum=s_keep.unsqueeze(0), s_K=s_in[t : t + 1, i], s_K1=s_out[t : t + 1, j],
                            scale=2.5, renorm=True,
                        )
                        dp = (g_flat[:, t, :] * dy).sum(dim=-1, dtype=torch.float64)
                        D_t = float((0.5 * dp.pow(2)).mean().item())
                        m_t = float(m_p[t, i, j].item())
                        z_t = m_t / sigma_l
                        lam_t = (1.0 / 3.0) * D_t * m_t * math.exp(-0.5 * z_t * z_t) / (math.sqrt(2.0 * math.pi) * 2.0 * (sigma_l ** 3))
                        dm_t = float((dc_fd[t, e_a] - dc_fd[t, e_b]).item())
                        exact_val += lam_t * (dm_t ** 2)
        z_stat = (mc_val - exact_val) / max(mc_se, 1e-30)
        assert abs(z_stat) < 4.0 and abs(mc_val - exact_val) / max(exact_val, 1e-12) < 0.08


def test_multiboundary_sequential_attn_moe_vjp_and_config_validation() -> None:
    """Verify sequential Attn+MoE receives Stein VJP on same-layer upstream linear AND config validation fails closed."""
    import pytest

    with pytest.raises(ValueError, match="router-boundary-in"):
        build_stein_router_config(router_jacobian_mode="stein_rademacher", router_boundary_in=0)
    with pytest.raises(ValueError, match="router-boundary-out"):
        build_stein_router_config(router_jacobian_mode="stein_rademacher", router_boundary_out=0)
    with pytest.raises(ValueError, match="router-boundary-norm"):
        build_stein_router_config(router_jacobian_mode="stein_rademacher", router_boundary_norm="bad")

    torch.manual_seed(99)
    d_model = 24
    attn_proj = nn.Linear(d_model, d_model, bias=False)
    gate = NemoChonkScoreRouter(SimpleNamespace(hidden_size=d_model, num_experts=12, num_experts_per_tok=4, routed_scaling_factor=2.0))
    gate.top_k = 4
    gate.norm_topk_prob = True
    ex_mod = _SyntheticExperts(12, d_model, 16)
    with torch.no_grad():
        gate.weight.normal_(0.0, 0.25)
        gate.router_biases.normal_(0.0, 0.08)

    class _SeqBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = attn_proj
            self.gate = gate
            self.experts = ex_mod

        def forward(self, x):
            h = x + self.attn(x)
            _, w, idx = self.gate(h)
            y_ex = self.experts(h.reshape(-1, d_model), idx, w).view_as(h)
            return h + y_ex, h, y_ex

    blk = _SeqBlock()
    arch = SimpleNamespace(tc=SimpleNamespace(router_bias_space="score"), router=lambda m: m.gate)
    xb = torch.randn(2, 6, d_model, requires_grad=True)
    yb, h_gate, y_ex = blk(xb)
    G = torch.randn(2, 2, 6, d_model)
    (g_ex0,) = torch.autograd.grad(yb, (y_ex,), grad_outputs=G[0], retain_graph=True)
    (g_ex1,) = torch.autograd.grad(yb, (y_ex,), grad_outputs=G[1], retain_graph=True)
    g_ex_all = torch.stack([g_ex0, g_ex1], dim=0)
    dg_gate, st = compute_stein_rademacher_gate_grad(
        arch=arch, lmod=blk, ex_mod=ex_mod, l_i=3, x_gate_in=h_gate, g_ex_all=g_ex_all,
        xh=h_gate.detach().reshape(-1, d_model), vm_mb=torch.ones(2, 6, dtype=torch.bool),
        sigma_l=0.10, row_global_ids=[0, 1], base_seed=7, min_z=0.05, max_z=4.0,
        boundary_in=3, boundary_out=3, boundary_norm="auto", y_ex_out=y_ex.detach(),
    )
    assert dg_gate is not None and st["active_pairs"] > 0
    (dx_stock, dw_stock) = torch.autograd.grad(yb, (xb, blk.attn.weight), grad_outputs=G[0], retain_graph=True)
    (dx_stein, dw_stein) = torch.autograd.grad(
        (yb, h_gate), (xb, blk.attn.weight), grad_outputs=(G[0], dg_gate[0]), retain_graph=False,
    )
    # Both upstream xb AND same-layer attn.weight must receive non-zero Stein VJP!
    assert float((dx_stein - dx_stock).abs().max().item()) > 1e-6
    assert float((dw_stein - dw_stock).abs().max().item()) > 1e-6

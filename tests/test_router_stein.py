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
    _compute_router_choice_and_scores,
    compute_exact_swap_delta,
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

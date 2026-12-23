# SPDX-License-Identifier: Apache-2.0
"""Ling 3.2 Flash text calibration, including the bundled MLA draft layer."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ._common import RMSNormFP32
from .decoder import DecoderArch
from .registry import ROUTER_FUNCTIONS, register_family


def _delta(q, k, v, decay, beta):
    """Differentiable KDA recurrence. State axes are key channel, value channel."""
    state = q.new_zeros((q.size(0), q.size(2), q.size(3), v.size(-1)))
    rows = []
    for qt, kt, vt, dt, bt in zip(*(t.unbind(1) for t in (q, k, v, decay, beta))):
        state = state * dt.unsqueeze(-1)
        error = vt - (kt.unsqueeze(-2) @ state).squeeze(-2)
        state = state + kt.unsqueeze(-1) * (bt.unsqueeze(-1) * error).unsqueeze(-2)
        rows.append((qt.unsqueeze(-2) @ state).squeeze(-2))
    return torch.stack(rows, 1) * q.size(-1) ** -0.5


class KDA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        width = c.num_attention_heads * c.head_dim
        kernel = c.short_conv_kernel_size
        for name in 'qkv':
            setattr(self, name + '_proj', nn.Linear(c.hidden_size, width, bias=False))
            conv = nn.Conv1d(width, width, kernel, groups=width, padding=kernel - 1, bias=False)
            setattr(self, name + '_conv1d', conv)
        self.f_proj = nn.Linear(c.hidden_size, width, bias=False)
        self.b_proj = nn.Linear(c.hidden_size, c.num_attention_heads, bias=False)
        self.A_log = nn.Parameter(torch.empty(c.num_attention_heads))
        self.dt_bias = nn.Parameter(torch.empty(width))
        self.g_proj = nn.Linear(c.hidden_size, width, bias=False)
        self.o_norm = RMSNormFP32(c.head_dim, eps=c.rms_norm_eps)
        self.o_proj = nn.Linear(width, c.hidden_size, bias=False)

    def forward(self, x):
        c = self.c
        shape = (*x.shape[:2], c.num_attention_heads, c.head_dim)

        def project(name):
            y = getattr(self, name + '_proj')(x)
            z = getattr(self, name + '_conv1d')(y.transpose(1, 2))
            return F.silu(z[..., :x.size(1)].transpose(1, 2)).reshape(shape).float()

        q, k, v = map(project, 'qkv')
        q, k = (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k))
        raw = (self.f_proj(x).float() + self.dt_bias.float()).reshape(shape)
        decay = (c.kda_lower_bound * (raw * self.A_log.float().exp()[:, None]).sigmoid()).exp()
        beta = self.b_proj(x).float().sigmoid()
        y = self.o_norm(_delta(q, k, v, decay, beta))
        return self.o_proj((y.flatten(2) * self.g_proj(x).float().sigmoid()).to(x.dtype))


def _rotate(x, theta):
    # Text positions are identical on all three M-RoPE axes.
    freq = theta ** (-torch.arange(0, x.size(-1), 2, device=x.device).float() / x.size(-1))
    angle = torch.arange(x.size(-2), device=x.device)[:, None] * freq
    a, b = x[..., ::2].float(), x[..., 1::2].float()
    cos, sin = angle.cos(), angle.sin()
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(x.dtype)


class MLA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        h, d = c.num_attention_heads, c.hidden_size
        self.q_a_proj = nn.Linear(d, c.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNormFP32(c.q_lora_rank, c.rms_norm_eps)
        self.q_b_proj = nn.Linear(c.q_lora_rank, h * (c.qk_nope_head_dim + c.qk_rope_head_dim), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(d, c.kv_lora_rank + c.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = RMSNormFP32(c.kv_lora_rank, c.rms_norm_eps)
        self.kv_b_proj = nn.Linear(c.kv_lora_rank, h * (c.qk_nope_head_dim + c.v_head_dim), bias=False)
        self.g_proj = nn.Linear(d, h, bias=False)
        self.dense = nn.Linear(h * c.v_head_dim, d, bias=False)

    def forward(self, x):
        c = self.c
        h = c.num_attention_heads
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q, qr = q.unflatten(-1, (h, -1)).transpose(1, 2).split((c.qk_nope_head_dim, c.qk_rope_head_dim), -1)
        kv, kr = self.kv_a_proj_with_mqa(x).split((c.kv_lora_rank, c.qk_rope_head_dim), -1)
        kv = self.kv_b_proj(self.kv_a_layernorm(kv))
        k, v = kv.unflatten(-1, (h, -1)).transpose(1, 2).split((c.qk_nope_head_dim, c.v_head_dim), -1)
        q = torch.cat((q, _rotate(qr, c.rope_theta)), -1)
        k = torch.cat((k, _rotate(kr, c.rope_theta)[:, None].expand(-1, h, -1, -1)), -1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
        return self.dense((y * self.g_proj(x).float().sigmoid().to(x.dtype)[..., None]).flatten(2))


def _swiglu(g, u, limit):
    gate = F.silu(g)
    if limit:
        gate, u = gate.clamp(max=limit), u.clamp(-limit, limit)
    return gate * u


class MLP(nn.Module):
    def __init__(self, d, width, limit=0):
        super().__init__()
        self.limit = limit
        self.gate_proj = nn.Linear(d, width, bias=False)
        self.up_proj = nn.Linear(d, width, bias=False)
        self.down_proj = nn.Linear(width, d, bias=False)

    def forward(self, x):
        return self.down_proj(_swiglu(self.gate_proj(x), self.up_proj(x), self.limit))


class LingRouter(nn.Module):
    """FamilyAdapter binds the grouped sigmoid router when loading the layer."""
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c.num_experts, c.hidden_size))
        self.expert_bias = nn.Parameter(torch.empty(c.num_experts))
        self.top_k = c.num_experts_per_tok
        self.n_group, self.topk_group = c.n_group, c.topk_group
        self.norm_topk_prob = self.top_k > 1
        self.routed_scaling_factor = c.routed_scaling_factor

    forward = ROUTER_FUNCTIONS["sigmoid_bias_group_topk_scaled"]

    @property
    def e_score_correction_bias(self):
        return self.expert_bias


class Experts(nn.Module):
    def __init__(self, c, limit):
        super().__init__()
        self.num_experts = e = c.num_experts
        w, d = c.moe_intermediate_size, c.hidden_size
        self.gate_up_proj = nn.Parameter(torch.empty(e, 2 * w, d))
        self.down_proj = nn.Parameter(torch.empty(e, d, w))
        self.act_fn = F.silu
        self.limit = limit

    def _apply_gate(self, gu):
        return _swiglu(*gu.chunk(2, -1), self.limit)


class MoE(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.gate = LingRouter(c)
        self.experts = Experts(c, (c.expert_swiglu_limit_list + [0])[index])
        self.shared_experts = MLP(c.hidden_size, c.moe_shared_expert_intermediate_size,
                                  (c.share_expert_swiglu_limit_list + [0])[index])

    def forward(self, x):
        flat = x.flatten(0, 1)
        _, weights, indices = self.gate(flat)
        return self.experts(flat, indices, weights).view_as(x) + self.shared_experts(x)


class LingLayer(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        d = c.hidden_size
        self.input_layernorm = RMSNormFP32(d, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFP32(d, c.rms_norm_eps)
        self.draft = index == c.num_hidden_layers
        self.attention = MLA(c) if self.draft or (index + 1) % c.layer_group_size == 0 else KDA(c)
        self.mlp = MLP(d, c.intermediate_size) if index < c.first_k_dense_replace else MoE(c, index)
        if self.draft:
            self.enorm = RMSNormFP32(d, c.rms_norm_eps)
            self.hnorm = RMSNormFP32(d, c.rms_norm_eps)
            self.eh_proj = nn.Linear(2 * d, d, bias=False)
            self.final_layernorm = RMSNormFP32(d, c.rms_norm_eps)

    def forward(self, x, emb=None):
        if self.draft:
            x = self.eh_proj(torch.cat((self.enorm(emb), self.hnorm(x)), -1))
        x = x + self.attention(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return self.final_layernorm(x) if self.draft else x


@register_family("ling3")
class LingArch(DecoderArch):
    CODE_PATH = "ling3"

    def _load_config(self):
        cfg = self.config_json()
        c = SimpleNamespace(**cfg["text_config"])
        if not (c.no_kda_lora and c.kda_safe_gate and getattr(c, "rope_interleave", True)
                and c.gated_attention_proj_granularity_type == "head_wise" and c.score_function == "sigmoid"):
            raise ValueError("Expected Ling 3.2 Flash full-rank safe KDA and head-gated MLA")
        return cfg, cfg["model_type"], c

    def _import_transformers_module(self):
        return None

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = LingLayer, RMSNormFP32, None

    @property
    def layer_types(self):
        return ["mla" if (i + 1) % self.tc.layer_group_size == 0 else "kda"
                for i in range(self.tc.num_hidden_layers)]

    def layer_kwargs_for(self, l, B, S):
        return {}

    def mtp_layer(self, m):
        return m

    @property
    def mtp_records(self):
        return self.n_layers, ""

    def build_mtp(self):
        if self.check_mtp() != self.layer_prefix(self.n_layers):
            raise ValueError("Expected the draft layer immediately after the decoder stack")
        return self.build_layer(self.n_layers)

    def run_mtp(self, m, h_final, ids):
        return m(h_final[:, :-1].to(self.dev), self.embed(ids[:, 1:]))

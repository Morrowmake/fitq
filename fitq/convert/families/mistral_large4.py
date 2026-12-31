# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 4 consolidated text decoder with shared DSA selections and NoPE KV."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from fitq.convert.families import CarryStreamLayout, DecoderArch, register_family, register_router, topk_lowest


@register_router("mistral_large4_softmax", contract={"kind": "softmax", "norm_topk_prob": True})
def _route(self, hidden_states):
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x.float(), self.weight.float())
    weights, indices = topk_lowest(logits.softmax(-1), self.top_k)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return logits, weights * self.routed_scaling_factor, indices


class MistralLarge4Router(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(tc.n_routed_experts, tc.hidden_size))
        self.top_k = tc.num_experts_per_tok
        self.routed_scaling_factor = tc.routed_scaling_factor

    def forward(self, x):
        logits = F.linear(x.flatten(0, -2).float(), self.weight.float())
        values, ids = logits.softmax(-1).topk(self.top_k, sorted=False)
        weights = values / (values.sum(-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, ids


class _Norm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps

    def forward(self, x):
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * z.to(x.dtype)


class _MLP(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.w1 = nn.Linear(dim, width, bias=False)
        self.w3 = nn.Linear(dim, width, bias=False)
        self.w2 = nn.Linear(width, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _Experts(nn.Module):
    """FamilyAdapter binds the grouped expert forward after checkpoint stacking."""

    def __init__(self, tc):
        super().__init__()
        self.num_experts = tc.n_routed_experts
        self.act_fn = F.silu
        d, i = tc.hidden_size, tc.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * i, d))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, d, i))


class _SSMax(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.s = nn.Parameter(torch.empty(heads))
        self.b = nn.Parameter(torch.empty(heads))

    def forward(self, q, log_pos):
        return q * (self.s * log_pos + self.b).unsqueeze(-1)


def _rotate(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.cat((even * cos - odd * sin, odd * cos + even * sin), -1)


class _Indexer(nn.Module):
    def __init__(self, tc, rope):
        super().__init__()
        self.heads, self.dim = tc.index_n_heads, tc.index_head_dim
        self.rope = rope
        self.budget = tc.index_topk
        self.q_input_norm = nn.LayerNorm(tc.hidden_size, eps=1e-6)
        self.wq_b = nn.Linear(tc.hidden_size, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(tc.hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.weights_proj = nn.Linear(tc.hidden_size, self.heads, bias=False)
        self.ssmax_scaling = _SSMax(self.heads)

    @torch.no_grad()
    def forward(self, x, log_pos, cos, sin):
        q = self.wq_b(self.q_input_norm(x)).unflatten(-1, (self.heads, self.dim))
        q = self.ssmax_scaling(q, log_pos)
        k = self.k_norm(self.wk(x)).unsqueeze(2)
        if self.rope:
            def rotate_first(t):
                return torch.cat((_rotate(t[..., :self.rope], cos, sin), t[..., self.rope:]), -1)
            q, k = rotate_first(q), rotate_first(k)
        k = k.squeeze(2).transpose(1, 2).float().unsqueeze(1)
        weights = self.weights_proj(x).float() * self.heads ** -0.5
        # Bound the per-head score scratch for long calibration windows.
        pos = torch.arange(x.shape[1], device=x.device)
        indices = []
        for start in range(0, x.shape[1], 128):
            rows = slice(start, start + 128)
            scores = F.relu((q[:, rows].float() @ k) * self.dim ** -0.5)
            scores = (weights[:, rows, None] @ scores).squeeze(2)
            scores.masked_fill_(pos > pos[rows, None], -torch.inf)
            vals, ids = scores.topk(min(self.budget, x.shape[1]))
            indices.append(ids.masked_fill(vals == -torch.inf, -1))
        return torch.cat(indices, 1)


class _Attention(nn.Module):
    def __init__(self, tc, layer):
        super().__init__()
        d, self.heads = tc.hidden_size, tc.num_attention_heads
        self.dim = tc.qk_nope_head_dim + tc.qk_rope_head_dim
        self.rope = tc.qk_rope_head_dim if tc.no_rope_layers[layer] else 0
        self.rank, self.value = tc.kv_lora_rank, tc.v_head_dim
        self.wq = nn.Linear(d, self.heads * self.dim, bias=False)
        self.ssmax_scaling = _SSMax(self.heads)
        self.reuse = tc.kv_source_layers[layer] != layer
        self.store = layer in tc.kv_source_layers[layer + 1:]
        if not self.reuse:
            self.wkv_a_with_mqa = nn.Linear(d, self.rank + self.rope, bias=False)
            self.kv_a_norm = _Norm(self.rank, tc.rms_norm_eps)
        self.wkv_b = nn.Linear(self.rank, self.heads * (self.dim - self.rope + self.value), bias=False)
        self.wo = nn.Linear(self.heads * self.value, d, bias=False)
        self.indexer = _Indexer(tc, self.rope) if tc.indexer_types[layer] == "full" else None

    def forward(self, x, kv, indices, log_pos, cos, sin):
        q = self.wq(x).unflatten(-1, (self.heads, self.dim))
        if self.reuse:
            latent = kv
        else:
            latent, rot = self.wkv_a_with_mqa(x).split([self.rank, self.rope], -1)
            latent = self.kv_a_norm(latent)
        key, value = self.wkv_b(latent).unflatten(-1, (self.heads, -1)).split(
            [self.dim - self.rope, self.value], -1
        )
        if self.rope:
            q = torch.cat((q[..., :-self.rope], _rotate(q[..., -self.rope:], cos, sin)), -1)
            rot = _rotate(rot.unsqueeze(2), cos, sin)
            key = torch.cat((key, rot.expand(-1, -1, self.heads, -1)), -1)
        q = self.ssmax_scaling(q, log_pos)
        if self.indexer is not None:
            indices = self.indexer(x, log_pos, cos, sin)
        # Scatter padding into an extra column to avoid overwriting a real selection of token 0.
        b, s = x.shape[:2]
        mask = torch.zeros((b, s, s + 1), dtype=torch.bool, device=x.device)
        mask.scatter_(-1, indices + 1, True)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask[:, None, :, 1:]
        )
        return self.wo(out.transpose(1, 2).flatten(2)), latent if self.store else kv, indices


class _Block(nn.Module):
    def __init__(self, tc, layer):
        super().__init__()
        self.attention_norm = _Norm(tc.hidden_size, tc.rms_norm_eps)
        self.attention = _Attention(tc, layer)
        self.ffn_norm = _Norm(tc.hidden_size, tc.rms_norm_eps)
        if tc.mlp_layer_types[layer] == "dense":
            self.feed_forward = _MLP(tc.hidden_size, tc.intermediate_size)
        else:
            self.gate = MistralLarge4Router(tc)
            self.experts = _Experts(tc)
            self.shared_experts = _MLP(tc.hidden_size, tc.moe_intermediate_size * tc.n_shared_experts)

    def forward(self, x, kv, indices, log_pos, cos, sin):
        a, kv, indices = self.attention(self.attention_norm(x), kv, indices, log_pos, cos, sin)
        x = x + a
        z = self.ffn_norm(x)
        if hasattr(self, "feed_forward"):
            out = self.feed_forward(z)
        else:
            _, weights, ids = self.gate(z)
            out = self.experts(z.flatten(0, 1), ids, weights).view_as(z) + self.shared_experts(z)
        return x + out, kv, indices


@register_family("mistral_large4")
class MistralLarge4Arch(DecoderArch):
    CODE_PATH = "mistral_large4"

    def _load_config(self):
        cfg = self.config_json()
        return cfg, cfg["model_type"], SimpleNamespace(**cfg["text_config"])

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = _Block, _Norm, None

    def _configure_text_config(self):
        tc = self.tc
        if tc.n_group != 1 or tc.topk_group != 1 or tc.hidden_act != "silu" or tc.attention_bias:
            raise ValueError("expected ungrouped routing, SwiGLU and bias-free attention")
        for name in ("kv_source_layers", "no_rope_layers", "indexer_types", "mlp_layer_types"):
            if len(getattr(tc, name)) != tc.num_hidden_layers:
                raise ValueError(f"{name} must have one entry per layer")
        if set(tc.indexer_types) - {"shared", "full"} or tc.indexer_types[0] != "full":
            raise ValueError("indexer_types must start with full and contain only full/shared")
        if set(tc.mlp_layer_types) - {"sparse", "dense"}:
            raise ValueError("invalid mlp_layer_types")
        # One live NoPE source, reused across non-adjacent layers.
        stored = None
        for i, source in enumerate(tc.kv_source_layers):
            if source == i and i in tc.kv_source_layers[i + 1:]:
                stored = i
            if source != i and (source != stored or tc.no_rope_layers[i] or tc.no_rope_layers[source]):
                raise ValueError(f"layer {i} must reuse the most recent stored NoPE latent")

    def _init_carry(self):
        # Each byte is exactly representable even in BF16. Zero encodes padding.
        self._digits = (self.tc.max_position_embeddings.bit_length() + 7) // 8
        self._carry = CarryStreamLayout({
            "hidden": self.D, "kv": self.tc.kv_lora_rank, "indices": self.tc.index_topk * self._digits,
        })
        self.W = self._carry.total_width

    def _init_rotary(self):
        rp = self.tc.rope_parameters
        if rp["rope_type"] != "yarn" or rp.get("mscale_all_dim", 0):
            raise ValueError("expected YaRN with no all-dimension scaling")
        dim, theta = self.tc.qk_rope_head_dim, rp["rope_theta"]
        def cutoff(beta):
            rotations = rp["original_max_position_embeddings"] / (2 * math.pi * beta)
            return dim * math.log(rotations) / (2 * math.log(theta))
        lo = max(0, math.floor(cutoff(rp["beta_fast"])))
        hi = min(dim - 1, math.ceil(cutoff(rp["beta_slow"])))
        channel = torch.arange(dim // 2, device=self.dev, dtype=torch.float32)
        ramp = ((channel - lo) / max(hi - lo, 0.001)).clamp(0, 1)
        freq = theta ** (channel * 2 / dim)
        alpha = self.ck.get("lerope.alpha").to(self.dev, torch.float32)
        if alpha.shape != freq.shape:
            raise ValueError("lerope.alpha must have one value per rotary pair")
        self._inv_freq = ((1 - ramp) / freq + ramp / (freq * rp["factor"])) * alpha.exp()

    def moe_block(self, layer):
        return self.experts(layer)

    def embed(self, ids):
        return F.pad(super().embed(ids), (0, self.W - self.D))

    def run_layer(self, layer, l, x, ids=None, app=None):
        seq = x.shape[1]
        if seq > self.tc.max_position_embeddings:
            raise ValueError("sequence exceeds max_position_embeddings")
        pos = torch.arange(seq, device=x.device, dtype=torch.float32)
        phase = pos[:, None, None] * self._inv_freq
        scale = self.tc.rope_parameters["attention_factor"]
        shifts = torch.arange(self._digits, device=x.device) * 8
        indices = None
        if self.tc.indexer_types[l] == "shared":
            raw = self._carry.get(x, "indices").unflatten(-1, (-1, self._digits))
            indices = (raw[..., :seq, :].long() << shifts).sum(-1) - 1
        hidden, kv, indices = layer(
            self._carry.get(x, "hidden"), self._carry.get(x, "kv"), indices,
            (pos + 1).log()[:, None].to(x.dtype), (phase.cos() * scale).to(x.dtype), (phase.sin() * scale).to(x.dtype),
        )
        digits = (((indices + 1).unsqueeze(-1) >> shifts) & 255).to(x.dtype).flatten(2)
        packed = F.pad(digits, (0, self._carry.widths["indices"] - digits.shape[-1]))
        return self._carry.pack({"hidden": hidden, "kv": kv, "indices": packed})

    def final(self, x):
        return super().final(self._carry.get(x, "hidden"))

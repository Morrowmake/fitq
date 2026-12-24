# SPDX-License-Identifier: Apache-2.0
"""Streaming text decoder for Step-5 Preview BF16."""
import json
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from fitq.convert.families._common import grouped_experts_forward, topk_lowest
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.registry import register_family


class Step5Norm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), (x.size(-1),), 1 + self.weight.float(), self.eps).to(x.dtype)


def _rotate(x, span, theta):
    # [batch, sequence, heads, dim], split-half pairs on the leading rotary span.
    freq = theta ** (-torch.arange(0, span, 2, device=x.device).float() / span)
    phase = torch.outer(torch.arange(x.size(1), device=x.device).float(), freq)[:, None]
    cos, sin = (f(phase).to(x.dtype).float() for f in (torch.cos, torch.sin))
    a, b = x[..., :span].float().chunk(2, -1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos, x[..., span:].float()), -1).to(x.dtype)


class Step5IndexerWeights(nn.Linear):
    """Store FP32 weights and round for the GEMM while preserving calibration hooks."""

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class Step5Attention(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        d = c.hidden_size
        self.heads, self.groups, self.dim = c.num_attention_heads, c.num_attention_groups, c.head_dim
        self.span = int(c.partial_rotary_factors[layer] * self.dim)
        self.theta = c.rope_theta[layer]
        self.q_proj = nn.Linear(d, self.heads * self.dim, bias=False)
        self.k_proj = nn.Linear(d, self.groups * self.dim, bias=False)
        self.v_proj = nn.Linear(d, self.groups * self.dim, bias=False)
        self.g_proj = nn.Linear(d, self.heads, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, d, bias=False)
        self.q_norm = Step5Norm(self.dim, c.rms_norm_eps)
        self.k_norm = Step5Norm(self.dim, c.rms_norm_eps)
        self.window = c.sliding_window if c.layer_types[layer] == "sliding_attention" else None
        if self.window is None:
            sc = c.sparse_config
            self.proxy = sc["proxy_dim"]
            self.region = sc["region_block_size"]
            self.topk = sc["topk"]
            self.idx_span = sc["sparse_indexer_rope_dim"]
            h = sc["sparse_indexer_num_heads"]
            self.sparse_indexer_q = nn.Linear(d, h * self.proxy, bias=False)
            self.sparse_indexer_k = nn.Linear(d, self.proxy, bias=False)
            self.sparse_indexer_z = nn.Linear(d, self.proxy, bias=False)
            self.sparse_indexer_w = Step5IndexerWeights(d, h, bias=False)
            self.sparse_indexer_q_norm = Step5Norm(self.proxy, c.rms_norm_eps)
            self.sparse_indexer_k_norm = nn.LayerNorm(self.proxy, eps=c.rms_norm_eps)
            # Stored by the checkpoint but inactive in the published inference path.
            self.ssmax_s = nn.Parameter(torch.zeros(self.heads))

    @torch.no_grad()
    def _regions(self, x):
        b, s, _ = x.shape
        # Indexer affine parameters are stored in FP32 but rounded before use.
        qn, kn = self.sparse_indexer_q_norm, self.sparse_indexer_k_norm
        q = self.sparse_indexer_q(x).view(b, s, -1, self.proxy).float()
        q = F.rms_norm(q, (self.proxy,), 1 + qn.weight.to(x.dtype).float(), qn.eps).to(x.dtype)
        k = self.sparse_indexer_k(x).float()
        mean = k.mean(-1, keepdim=True)
        var = k.square().mean(-1, keepdim=True) - mean.square()
        k = (k - mean) * torch.rsqrt(var + kn.eps)
        k = (k * kn.weight.to(x.dtype).float() + kn.bias.to(x.dtype).float()).to(x.dtype)
        q = _rotate(q, self.idx_span, self.theta).to(torch.float8_e4m3fn).float()
        k = _rotate(k.unsqueeze(2), self.idx_span, self.theta)
        z = self.sparse_indexer_z(x)
        w = self.sparse_indexer_w(x).float().view(b, s, self.groups, -1)
        # Only complete, strictly earlier regions compete. The current one is always live.
        n = (s - 1) // self.region
        if n <= self.topk:
            return None
        shape = (b, n, self.region, self.proxy)
        z = z[:, :n * self.region].float().reshape(shape)
        k = k[:, :n * self.region].float().reshape(shape)
        summary = (k * z.softmax(2)).sum(2).bfloat16().to(torch.float8_e4m3fn).float()
        dots = torch.einsum("bshd,bnd->bshn", q, summary).relu()
        scores = (dots.view(*w.shape, n) * (w * w.size(-1)**-0.5).unsqueeze(-1)).sum(3)
        current = torch.arange(s, device=x.device) // self.region
        scores.masked_fill_(torch.arange(n, device=x.device) >= current[:, None, None], -torch.inf)
        values, ids = topk_lowest(scores, self.topk)
        selected = torch.zeros(b, s, self.groups, n + 1, device=x.device, dtype=torch.bool)
        selected.scatter_(-1, ids, values.isfinite())
        selected.scatter_(-1, current.view(1, s, 1, 1).expand(b, s, self.groups, 1), True)
        return selected.transpose(1, 2)

    def forward(self, x):
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.heads, self.dim))
        k = self.k_norm(self.k_proj(x).view(b, s, self.groups, self.dim))
        v = self.v_proj(x).view_as(k).transpose(1, 2)
        q, k = (_rotate(t, self.span, self.theta).transpose(1, 2) for t in (q, k))
        regions = None if self.window else self._regions(x)
        pos = torch.arange(s, device=x.device)
        chunks = []
        for start in range(0, s, 256):
            end = min(start + 256, s)
            lo = max(0, start - self.window + 1) if self.window else 0
            distance = pos[start:end, None] - pos[lo:end]
            mask = distance >= 0
            if self.window:
                mask &= distance < self.window
            elif regions is not None:
                mask = mask & regions[:, :, start:end, pos[:end] // self.region].repeat_interleave(
                    self.heads // self.groups, dim=1)
            chunks.append(F.scaled_dot_product_attention(
                q[:, :, start:end], k[:, :, lo:end], v[:, :, lo:end], attn_mask=mask, enable_gqa=True))
        y = torch.cat(chunks, dim=2).transpose(1, 2)
        return self.o_proj((y * self.g_proj(x).sigmoid().unsqueeze(-1)).flatten(2))


def _swiglu(gate, up, limit):
    return (F.silu(gate.float()).clamp(max=limit) * up.float().clamp(-limit, limit)).to(gate.dtype)


class Step5MLP(nn.Module):
    def __init__(self, d, width, limit):
        super().__init__()
        self.gate_proj = nn.Linear(d, width, bias=False)
        self.up_proj = nn.Linear(d, width, bias=False)
        self.down_proj = nn.Linear(width, d, bias=False)
        self.limit = limit

    def forward(self, x):
        return self.down_proj(_swiglu(self.gate_proj(x), self.up_proj(x), self.limit))


class Step5Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c.moe_num_experts, c.hidden_size))
        self.e_score_correction_bias = nn.Parameter(torch.empty(c.moe_num_experts))
        self.norm_topk_prob = c.norm_expert_weight
        self.top_k = c.moe_top_k
        self.routed_scaling_factor = c.moe_router_scaling_factor

    def forward(self, x):
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.sigmoid()
        idx = topk_lowest(scores + self.e_score_correction_bias, self.top_k)[1]
        weights = scores.gather(1, idx)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, idx


class Step5Experts(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        n, d, i = c.moe_num_experts, c.hidden_size, c.moe_intermediate_size
        self.num_experts = n
        self.gate_up_proj = nn.Parameter(torch.empty(n, 2 * i, d))
        self.down_proj = nn.Parameter(torch.empty(n, d, i))
        self.limit = c.swiglu_limits[layer]
        self.act_fn = F.silu

    def _apply_gate(self, gu):
        return _swiglu(*gu.chunk(2, -1), self.limit)

    forward = grouped_experts_forward


class Step5MoE(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.gate = Step5Router(c)
        self.experts = Step5Experts(c, layer)

    def forward(self, x):
        flat = x.flatten(0, 1)
        _, weights, ids = self.gate(flat)
        return self.experts(flat, ids, weights).view_as(x)


class Step5Block(nn.Module):
    def __init__(self, c, layer, dtype=None):
        super().__init__()
        self.compute_dtype = dtype
        d = c.hidden_size
        self.input_layernorm = Step5Norm(d, c.rms_norm_eps)
        self.post_attention_layernorm = Step5Norm(d, c.rms_norm_eps)
        self.self_attn = Step5Attention(c, layer)
        if layer in c.moe_layer_list:
            self.moe = Step5MoE(c, layer)
            self.share_expert = Step5MLP(d, c.share_expert_dim, c.swiglu_limits_shared[layer])
        else:
            self.mlp = Step5MLP(d, c.intermediate_size, c.swiglu_limits[layer])

    def forward(self, x):
        dtype = self.compute_dtype or self.self_attn.q_proj.weight.dtype
        x = x.float()
        x = x + self.self_attn(self.input_layernorm(x).to(dtype)).float()
        h = self.post_attention_layernorm(x).to(dtype)
        if hasattr(self, "moe"):
            return x + (self.moe(h).float() + self.share_expert(h).float())
        return x + self.mlp(h).float()


@register_family("step5")
class Step5Arch(FamilyAdapter):
    CODE_PATH = "step5"

    def _load_config(self):
        cfg = json.loads((self.path / "config.json").read_text())
        tc = SimpleNamespace(**cfg["text_config"])
        if tc.model_type != "step5" or tc.num_hidden_layers > 92:
            raise ValueError("Expected Step-5 Preview text config with at most 92 decoder layers")
        if getattr(tc, "num_nextn_predict_layers", 0) and (tc.num_hidden_layers, tc.num_nextn_predict_layers) != (92, 3):
            raise ValueError("Step-5 Preview expects the three auxiliary layers at indices 92 through 94")
        if (getattr(tc, "rope_scaling", None) or {}).get("factor", 1) != 1:
            raise ValueError("Step-5 Preview requires unscaled RoPE")
        return cfg, cfg["model_type"], tc

    def _import_transformers_module(self):
        return None

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = Step5Block, Step5Norm, None

    def _configure_text_config(self):
        pass

    def _load_ends(self):
        super()._load_ends()
        self.norm.weight.data = self.ck.get(self.st.final_norm_name).to(self.dev, torch.float32)

    def new_layer(self, l):
        return Step5Block(self.tc, l, self.dtype)

    def expert_source_names(self, prefix=""):
        return tuple(prefix + f"moe.{kind}_proj.weight" for kind in ("gate", "up", "down"))

    def read_layer(self, l, pool=None, *, skip_routed_experts=False, skip_names=None):
        raw = super().read_layer(l, pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
        if l in self.tc.moe_layer_list:
            if "moe.router_bias" in raw:
                raw["moe.gate.e_score_correction_bias"] = raw.pop("moe.router_bias")
            if not skip_routed_experts and "_shared_experts" not in raw:
                gate, up, down = (raw.pop(k) for k in self.expert_source_names())
                if gate.shape != up.shape:
                    raise ValueError("Step-5 gate and up shapes disagree")
                raw["moe.experts.gate_up_proj"] = torch.cat((gate, up), dim=1)
                raw["moe.experts.down_proj"] = down
        return raw

    def run_layer(self, layer, l, x, ids=None, app=None):
        return layer(x)

    def final(self, x):
        return self.norm(x.float()).to(self.dtype)

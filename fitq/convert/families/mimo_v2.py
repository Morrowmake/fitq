# SPDX-License-Identifier: Apache-2.0
"""MiMo V2.6 Flash and Pro MOPD text decoder."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.registry import register_family
from fitq.format.blockfp_gpu import PackedBlockFP


class MiMoNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), (x.size(-1),), eps=self.eps).to(x.dtype) * self.weight


def _geometry(cfg, sliding):
    prefix = "swa_" if sliding else ""
    return tuple(getattr(cfg, prefix + field) for field in
                 ("num_attention_heads", "num_key_value_heads", "head_dim", "v_head_dim"))


class MiMoAttention(nn.Module):
    def __init__(self, cfg, sliding):
        super().__init__()
        self.heads, self.kv, self.dim, self.vdim = _geometry(cfg, sliding)
        self.window = cfg.sliding_window if sliding else None
        self.scale = cfg.attention_value_scale
        self.widths = (self.heads * self.dim, self.kv * self.dim, self.kv * self.vdim)
        self.qkv_proj = nn.Linear(cfg.hidden_size, sum(self.widths), bias=False)
        self.o_proj = nn.Linear(self.heads * self.vdim, cfg.hidden_size, bias=False)
        self.attention_sink_bias = None
        if sliding:
            self.attention_sink_bias = nn.Parameter(torch.empty(self.heads))

    def _sliding(self, q, k, v):
        # Restrict each query tile to the union of its windows. The sink
        # participates in normalization only, with an implicit zero value.
        chunks = []
        pos = torch.arange(q.size(2), device=q.device)
        for start in range(0, q.size(2), self.window):
            end = start + self.window
            left = max(0, start + 1 - self.window)
            delta = pos[start:end, None] - pos[None, left:end]
            logits = q[:, :, start:end] @ k[:, :, left:end].transpose(-1, -2)
            logits = logits * (self.dim ** -0.5)
            logits = logits.masked_fill((delta < 0) | (delta >= self.window), -torch.inf)
            sink = self.attention_sink_bias[None, :, None, None].expand_as(logits[..., :1])
            probs = torch.cat((logits, sink), -1).softmax(-1, dtype=torch.float32)
            chunks.append(probs[..., :-1].to(v.dtype) @ v[:, :, left:end])
        return torch.cat(chunks, 2)

    def forward(self, x, cos, sin):
        b, s, _ = x.shape
        q, k, v = self.qkv_proj(x).split(self.widths, -1)

        def rotate(t):
            t = t.reshape(b, s, -1, self.dim).transpose(1, 2)
            r = cos.size(-1)
            a, z = t[..., :r].chunk(2, -1)
            rot = t[..., :r] * cos + torch.cat((-z, a), -1) * sin
            return torch.cat((rot, t[..., r:]), -1)

        q, k = rotate(q), rotate(k)
        v = v.reshape(b, s, self.kv, self.vdim).transpose(1, 2) * self.scale
        k = k.repeat_interleave(self.heads // self.kv, 1)
        v = v.repeat_interleave(self.heads // self.kv, 1)
        if self.window:
            out = self._sliding(q, k, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(b, s, -1))


class MiMoGate(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob and self.top_k > 1
        self.routed_scaling_factor = 1.0 if cfg.routed_scaling_factor is None else cfg.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.hidden_size))
        self.e_score_correction_bias = nn.Parameter(torch.empty(cfg.n_routed_experts))

    def forward(self, x):
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.sigmoid()
        idx = (scores + self.e_score_correction_bias).topk(self.top_k).indices
        weights = scores.gather(1, idx)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, idx


class MiMoExperts(nn.Module):
    """Stacked checkpoint parameters dispatched by FamilyAdapter._bind_experts."""
    def __init__(self, cfg):
        super().__init__()
        self.num_experts = e = cfg.n_routed_experts
        h, m = cfg.hidden_size, cfg.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(e, 2 * m, h))
        self.down_proj = nn.Parameter(torch.empty(e, h, m))
        self.act_fn = F.silu


class MiMoMLP(nn.Module):
    def __init__(self, cfg, routed):
        super().__init__()
        self.routed = routed
        if routed:
            self.gate = MiMoGate(cfg)
            self.experts = MiMoExperts(cfg)
        else:
            h, m = cfg.hidden_size, cfg.intermediate_size
            self.gate_proj = nn.Linear(h, m, bias=False)
            self.up_proj = nn.Linear(h, m, bias=False)
            self.down_proj = nn.Linear(m, h, bias=False)

    def forward(self, x):
        if not self.routed:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        flat = x.reshape(-1, x.size(-1))
        _, weights, idx = self.gate(flat)
        return self.experts(flat, idx, weights).view_as(x)


class MiMoBlock(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.input_layernorm = MiMoNorm(cfg.hidden_size, cfg.layernorm_epsilon)
        self.post_attention_layernorm = MiMoNorm(cfg.hidden_size, cfg.layernorm_epsilon)
        self.self_attn = MiMoAttention(cfg, cfg.hybrid_layer_pattern[index])
        self.mlp = MiMoMLP(cfg, cfg.moe_layer_freq[index])

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


@register_family("mimo_v2")
class MiMoArch(DecoderArch):
    CODE_PATH = "mimo_v2"

    def _load_config(self):
        cfg = SimpleNamespace(**self.config_json())
        if (cfg.attention_projection_layout != "fused_qkv" or cfg.attention_bias
                or cfg.add_full_attention_sink_bias or not cfg.add_swa_attention_sink_bias
                or cfg.scoring_func != "sigmoid" or cfg.topk_method != "noaux_tc"
                or cfg.n_group != 1 or cfg.n_shared_experts or cfg.hidden_act != "silu"):
            raise ValueError("Expected MiMo V2.6 MOPD fused QKV, sliding sinks and ungrouped sigmoid routing")
        cfg.rms_norm_eps = cfg.layernorm_epsilon
        cfg.layer_types = ["sliding_attention" if f else "full_attention" for f in cfg.hybrid_layer_pattern]
        return cfg, cfg.model_type, cfg

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = MiMoBlock, MiMoNorm, None

    def read_layer(self, l, pool=None, *, skip_routed_experts=False, skip_names=None):
        raw = super().read_layer(l, pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
        tp = int(self.ck.metadata.get("tp_size", 1))
        if tp == 1:
            return raw
        # Checkpoint rows are [Q_i, K_i, V_i] per shard. Apply the permutation
        # after dequantization since scales can straddle K and V.
        h, kv, d, v = _geometry(self.tc, self.tc.hybrid_layer_pattern[l])
        if tp < 1 or h % tp or kv % tp:
            raise ValueError(f"Incompatible checkpoint tp_size={tp} for {h} heads and {kv} KV heads")
        key = "self_attn.qkv_proj.weight"
        if key not in raw:
            return raw
        weight = raw[key]
        if weight.shape[0] != (h + kv) * d + kv * v:
            raise ValueError(f"Layer {l}: fused QKV shape {weight.shape} disagrees with head dimensions")
        rows = np.arange(weight.shape[0]).reshape(tp, -1)
        parts = np.split(rows, [h * d // tp, (h + kv) * d // tp], axis=1)
        order = np.concatenate([part.ravel() for part in parts])
        raw[key] = weight.with_row_order(order) if isinstance(weight, PackedBlockFP) else weight[order]
        return raw

    def layer_kwargs(self, B, S):
        if S not in self._kw:
            pos = torch.arange(S, device=self.dev, dtype=torch.float32)
            self._kw = {S: {}}
            for kind, prefix in (("full_attention", ""), ("sliding_attention", "swa_")):
                dim = int(getattr(self.tc, prefix + "head_dim") * self.tc.partial_rotary_factor)
                theta = getattr(self.tc, prefix + "rope_theta")
                freq = 1 / (theta ** (torch.arange(0, dim, 2, device=self.dev).float() / dim))
                angle = torch.outer(pos, freq).repeat(1, 2)
                self._kw[S][kind] = dict(cos=angle.cos().to(self.dtype), sin=angle.sin().to(self.dtype))
        return self._kw[S]

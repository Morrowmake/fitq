# SPDX-License-Identifier: Apache-2.0
"""ERNIE 5.5 Flash Preview decoder. Use the checkpoint's full indexer, without optional head pruning."""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ._common import RMSNormFP32, dispatch_grouped_experts, topk_lowest
from .decoder import DecoderArch
from .registry import register_family, register_router


def _param(*shape):
    return nn.Parameter(torch.empty(*shape))


def _linear(d, out):
    return nn.Linear(d, out, bias=False)


def _rope(x, angle, *, index=False):
    """Interleaved trailing RoPE, except the indexer uses leading split halves."""
    width = angle.size(-1) * 2
    cos, sin = angle.cos()[:, None], angle.sin()[:, None]
    if index:
        a, b = x[..., :width].float().chunk(2, -1)
        rot = torch.cat((a * cos - b * sin, b * cos + a * sin), -1)
        return torch.cat((rot.to(x.dtype), x[..., width:]), -1)
    a, b = x[..., -width:].float().unflatten(-1, (-1, 2)).unbind(-1)
    rot = torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)
    return torch.cat((x[..., :-width], rot.to(x.dtype)), -1)


def _phase(pos, dim, base, scaling=None):
    i = torch.arange(dim // 2, device=pos.device, dtype=torch.float)
    freq = base ** (-2 * i / dim)
    if scaling:
        def bound(beta):
            turns = scaling["original_max_position_embeddings"] / (2 * math.pi * scaling[beta])
            return dim * math.log(turns) / (2 * math.log(base))

        low = max(math.floor(bound("beta_fast")), 0)
        high = min(math.ceil(bound("beta_slow")), dim - 1)
        ramp = ((i - low) / max(high - low, .001)).clamp(0, 1)
        freq = torch.lerp(freq, freq / scaling["factor"], ramp)
    return torch.outer(pos.float(), freq)


class _Compressor(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        self.ape = _param(ratio, c.head_dim)
        self.linear_wgate = _linear(c.hidden_size, c.head_dim)
        self.linear_wkv = _linear(c.hidden_size, c.head_dim)
        self.norm = RMSNormFP32(c.head_dim, c.rms_norm_eps)

    def forward(self, x, angle):
        r = self.ape.size(0)
        n = x.size(1) // r
        x = x[:, :n * r]
        gate = self.linear_wgate(x).unflatten(1, (n, r)).float() + self.ape
        pooled = (self.linear_wkv(x).unflatten(1, (n, r)) * gate.softmax(2)).sum(2)
        return _rope(self.norm(pooled.to(x.dtype)).unsqueeze(2), angle[:n * r:r])


class _Indexer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = c.index_n_heads
        self.wq_b = _linear(c.hybrid_mla_q_lora_rank, self.n * c.index_head_dim)
        self.wk = _linear(c.hidden_size, c.index_head_dim)
        self.k_norm = nn.LayerNorm(c.index_head_dim, eps=1e-6)
        self.weights_proj = _linear(c.hidden_size, self.n)

    @torch.no_grad()
    def forward(self, x, latent, angle):
        q = self.wq_b(latent).unflatten(-1, (self.n, -1))
        k = self.k_norm(self.wk(x)).unsqueeze(2)
        return _rope(q, angle, index=True), _rope(k, angle, index=True), self.weights_proj(x)


class _HybridAttention(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        self.c, self.ratio = c, ratio
        core = self.core_attention = nn.Module()
        d = c.hidden_size
        if ratio == -2:
            n, rank = c.hybrid_mla_num_attention_heads, c.hybrid_mla_q_lora_rank
            kv, v = c.hybrid_mla_kv_lora_rank, c.hybrid_mla_v_head_dim
            plain, rope = c.hybrid_mla_qk_nope_head_dim, c.hybrid_mla_qk_rope_head_dim
            self.q_a_proj = _linear(d, rank)
            self.q_a_layernorm = RMSNormFP32(rank, c.rms_norm_eps)
            self.q_b_proj = _linear(rank, n * (plain + rope))
            self.kv_a_proj_with_mqa = _linear(d, kv + rope)
            self.kv_a_layernorm = RMSNormFP32(kv, c.rms_norm_eps)
            self.kv_b_proj = _linear(kv, n * (plain + v))
            core.indexer = _Indexer(c)
            core.softmax_offset = _param(n)
            out = n * v
        else:
            n, rank = c.num_attention_heads, c.q_lora_rank
            self.linear_q_down_proj = _linear(d, rank)
            self.q_layernorm = RMSNormFP32(rank, c.rms_norm_eps)
            self.linear_q_up_proj = _linear(rank, n * c.head_dim)
            self.linear_kv_proj = _linear(d, c.head_dim)
            self.kv_layernorm = RMSNormFP32(c.head_dim, c.rms_norm_eps)
            core.compressor = _Compressor(c, ratio)
            core.attn_sink = _param(n)
            out = c.o_groups * c.o_lora_rank
            self.linear_o_group_proj = _param(out, n * c.head_dim // c.o_groups)
        self.vha_postmix_U = _param(n, 16)
        self.vha_postmix_V = _param(n, 16)
        self.gate_proj = _linear(rank, out)
        self.o_proj = _linear(out, d)

    def _attend(self, q, k, v, sink, pos, index=None):
        # Tile queries so calibration does not allocate a full heads x S x S matrix.
        c = self.c
        parts = []
        for start in range(0, pos.numel(), 128):
            end = min(start + 128, pos.numel())
            rows = pos[start:end, None]
            if self.ratio > 0:
                first = max(0, start + 1 - c.sliding_window)
                age = rows - pos[first:end]
                local = (age >= 0) & (age < c.sliding_window)
                slots = end // self.ratio
                allowed = torch.cat((local, pos[:slots] < (rows + 1) // self.ratio), -1)
                keys = vals = torch.cat((k[:, first:end], v[:, :slots]), 1)
            else:
                keys, vals = k[:, :end], v[:, :end]
                age = rows - pos[:end]
                allowed = age >= 0
                if end > c.sliding_window + c.index_topk:
                    iq, ik, iw = index
                    raw = torch.einsum("bthd,bkd->bthk", iq[:, start:end].float(), ik[:, :end, 0].float())
                    score = torch.einsum("bthk,bth->btk", raw.relu(), iw[:, start:end].float())
                    selected = topk_lowest(score.masked_fill(age < c.sliding_window, -torch.inf), c.index_topk)[1]
                    # Early rows in the first sparse tile still see their entire causal prefix.
                    mask = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, selected, True)
                    allowed = (allowed & ((age < c.sliding_window) | mask)).unsqueeze(1)
            scores = q[:, start:end].transpose(1, 2).float() @ keys.transpose(1, 2).float().transpose(-2, -1)
            scores = (scores * q.size(-1) ** -.5).masked_fill(~allowed, -torch.inf)
            extra = sink.float()[None, :, None, None].expand(*scores.shape[:-1], 1)
            probs = torch.cat((scores, extra), -1).softmax(-1)[..., :-1]
            parts.append((probs @ vals.transpose(1, 2).float()).transpose(1, 2))
        return torch.cat(parts, 1)

    def forward(self, x):
        c, core = self.c, self.core_attention
        pos = torch.arange(x.size(1), device=x.device)
        if self.ratio == -2:
            n, rope = c.hybrid_mla_num_attention_heads, c.hybrid_mla_qk_rope_head_dim
            angle = _phase(pos, rope, c.rope_theta)
            latent = self.q_a_layernorm(self.q_a_proj(x))
            q = _rope(self.q_b_proj(latent).unflatten(-1, (n, -1)), angle)
            kv, pe = self.kv_a_proj_with_mqa(x).split([c.hybrid_mla_kv_lora_rank, rope], -1)
            kv = self.kv_b_proj(self.kv_a_layernorm(kv)).unflatten(-1, (n, -1))
            k, v = kv.split([c.hybrid_mla_qk_nope_head_dim, c.hybrid_mla_v_head_dim], -1)
            k = torch.cat((k, _rope(pe.unsqueeze(2), angle).expand(-1, -1, n, -1)), -1)
            index = core.indexer(x, latent, angle) if x.size(1) > c.sliding_window + c.index_topk else None
            y = self._attend(q, k, v, core.softmax_offset, pos, index)
        else:
            angle = _phase(pos, c.qk_rope_head_dim, c.compress_rope_theta, c.rope_scaling)
            latent = self.q_layernorm(self.linear_q_down_proj(x))
            q = self.linear_q_up_proj(latent).unflatten(-1, (-1, c.head_dim))
            q = _rope(F.rms_norm(q.float(), (c.head_dim,), eps=c.rms_norm_eps), angle)
            kv = _rope(self.kv_layernorm(self.linear_kv_proj(x)).unsqueeze(2), angle)
            comp = core.compressor(x, angle) if x.size(1) >= self.ratio else kv[:, :0]
            y = self._attend(q, kv, comp, core.attn_sink, pos)
        y = y + self.vha_postmix_V.float() @ (self.vha_postmix_U.float().T @ y)
        if self.ratio > 0:
            groups = _rope(y, -angle).flatten(2).unflatten(-1, (c.o_groups, -1))
            proj = self.linear_o_group_proj.float().unflatten(0, (c.o_groups, -1))
            y = torch.einsum("bsgd,god->bsgo", groups, proj)
        return self.o_proj(y.flatten(2).to(x.dtype) * self.gate_proj(latent).sigmoid())


def _situ(c, gate, up):
    beta, limit = c.activation_situ_beta, c.activation_situ_linear_beta
    g = gate.float()
    return (beta * (g / beta).tanh() * g.sigmoid() * limit * (up.float() / limit).tanh()).to(gate.dtype)


class _Experts(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.num_experts = c, c.n_routed_experts
        self.gate_up_proj = _param(self.num_experts, 2 * c.moe_intermediate_size, c.moe_latent_size)
        self.down_proj = _param(self.num_experts, c.moe_latent_size, c.moe_intermediate_size)

    def _apply_gate(self, gu):
        return _situ(self.c, *gu.chunk(2, -1))

    def forward(self, x, ids, weights):
        return dispatch_grouped_experts(self, x, ids, weights, accum_dtype=torch.float32)


@register_router("ernie_split", contract={"kind": "split_dual_sigmoid"})
def _route(self, x, correction=None):
    scores = F.linear(x.float(), self.weight).sigmoid() + F.linear(x.float(), self.weight_1).sigmoid()
    ids = topk_lowest(scores if correction is None else scores + correction, self.top_k)[1]
    prob = scores.gather(-1, ids)
    prob = prob / prob.sum(-1, keepdim=True).clamp_min(1e-20)
    return scores, prob * self.routed_scaling_factor_param[ids], ids


class ErnieGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.top_k = c.num_experts_per_tok
        self.weight = _param(c.n_routed_experts, c.hidden_size)
        self.weight_1 = _param(c.n_routed_experts, c.hidden_size)
        self.routed_scaling_factor_param = _param(c.n_routed_experts)

    forward = _route


class _LatentMoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.gate = ErnieGate(c)
        self.e_score_correction_bias = _param(c.n_routed_experts)
        d, inner = c.hidden_size, c.n_shared_experts * c.moe_intermediate_size
        self.shared_experts = nn.Module()
        self.shared_experts.w1 = _linear(d, inner)
        self.shared_experts.w3 = _linear(d, inner)
        self.shared_experts.w2 = _linear(inner, d)
        self.fc1_latent_proj = _linear(d, c.moe_latent_size)
        self.experts = _Experts(c)
        self.latent_norm = RMSNormFP32(c.moe_latent_size, c.rms_norm_eps)
        self.fc2_latent_proj = _linear(c.moe_latent_size, d)

    def forward(self, x):
        _, weights, ids = self.gate(x.flatten(0, 1), self.e_score_correction_bias)
        latent = self.fc1_latent_proj(x)
        routed = self.experts(latent.flatten(0, 1), ids, weights).view_as(latent)
        s = self.shared_experts
        return self.fc2_latent_proj(self.latent_norm(routed)) + s.w2(_situ(self.c, s.w1(x), s.w3(x)))


class _HyperConnection(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        size = c.hc_mult * (2 + c.hc_mult)
        self.mapping_proj = nn.Module()
        self.mapping_proj.weight = _param(c.hc_mult * c.hidden_size, size)
        self.bias = _param(size)
        self.alpha_pre, self.alpha_post, self.alpha_res = _param(1), _param(1), _param(1)

    def forward(self, h):
        c, x = self.c, h.flatten(2).float()
        m, eps = c.hc_mult, c.hc_eps
        # The block uses epsilon outside sqrt, unlike the final contraction.
        mix = (x @ self.mapping_proj.weight) / (x.square().mean(-1, True).sqrt() + c.rms_norm_eps)
        pre, post, matrix = mix.split([m, m, m * m], -1)
        pre = (pre * self.alpha_pre + self.bias[:m]).sigmoid() + eps
        post = (post * self.alpha_post + self.bias[m:2 * m]).sigmoid() * 2
        matrix = (matrix * self.alpha_res + self.bias[2 * m:]).unflatten(-1, (m, m)).softmax(-1) + eps
        for i in range(c.hc_sinkhorn_iters):
            if i:
                matrix = matrix / (matrix.sum(-1, True) + eps)
            matrix = matrix / (matrix.sum(-2, True) + eps)
        reduced = (pre.unsqueeze(-1) * h).sum(2)
        return reduced.to(h.dtype), post.unsqueeze(-1), matrix.transpose(-2, -1) @ h.float()


class ErnieBlock(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.c = c
        self.self_attention_hyper_connection = _HyperConnection(c)
        self.input_layernorm = RMSNormFP32(c.hidden_size, c.rms_norm_eps)
        self.self_attn = _HybridAttention(c, c.compress_ratios[layer])
        self.mlp_hyper_connection = _HyperConnection(c)
        self.post_attention_layernorm = RMSNormFP32(c.hidden_size, c.rms_norm_eps)
        if layer < c.first_k_dense_replace:
            self.mlp = nn.Module()
            self.mlp.gate_proj = _linear(c.hidden_size, c.intermediate_size)
            self.mlp.up_proj = _linear(c.hidden_size, c.intermediate_size)
            self.mlp.down_proj = _linear(c.intermediate_size, c.hidden_size)
        else:
            self.block_sparse_moe = _LatentMoE(c)

    def forward(self, carry):
        h = carry.unflatten(-1, (self.c.hc_mult, -1))
        x, post, residual = self.self_attention_hyper_connection(h)
        a = self.self_attn(self.input_layernorm(x))
        h = (residual + post * a.unsqueeze(2)).to(h.dtype)
        x, post, residual = self.mlp_hyper_connection(h)
        x = self.post_attention_layernorm(x)
        if hasattr(self, "mlp"):
            m = self.mlp
            y = m.down_proj(_situ(self.c, m.gate_proj(x), m.up_proj(x)))
        else:
            y = self.block_sparse_moe(x)
        return (residual + post * y.unsqueeze(2)).flatten(2).to(h.dtype)


@register_family("ernie55_flash")
class ErnieArch(DecoderArch):
    CODE_PATH = "ernie55_flash"

    def _load_config(self):
        cfg = self.config_json()
        return cfg, cfg["model_type"], SimpleNamespace(**cfg)

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = ErnieBlock, RMSNormFP32, None

    def _configure_text_config(self):
        self.st.bind(self.cfg)
        c = self.tc
        if c.hidden_act != "situ" or c.experimental_attention_variant != "dsv4_hybrid":
            raise ValueError("Expected ERNIE hybrid attention and SiTU")
        if len(c.compress_ratios) != c.num_hidden_layers or not set(c.compress_ratios) <= {-2, 128}:
            raise ValueError("Expected one HCA (128) or MLA-DSA (-2) ratio per decoder layer")
        if not (c.norm_topk_prob and c.scoring_func == "sigmoid" and c.moe_split_feature_routing
                and c.enable_hyper_connections and c.use_vha_attention and c.moe_layer_freq == 1):
            raise ValueError("Expected split sigmoid routing, mHC and virtual head attention")

    @property
    def layer_types(self):
        return ["sparse_attention" if r == -2 else "compressed_attention" for r in self.tc.compress_ratios]

    def _init_carry(self):
        self.W = self.D * self.tc.hc_mult

    def _load_ends(self):
        super()._load_ends()
        self.fn, self.scale, self.base = (
            self.ck.get("model.mhc_contract.hc_head_" + k).to(self.dev, torch.float32)
            for k in ("fn", "scale", "base")
        )
        self.ranges, self.ts = (
            self.ck.get("model.lm_head.multimax_" + k).to(self.dev, torch.float32)
            for k in ("ranges", "ts")
        )

    def moe_block(self, layer):
        # H_out needs the gradient before latent normalization and expansion.
        return self.experts(layer)

    def embed(self, ids):
        return super().embed(ids).repeat(1, 1, self.tc.hc_mult)

    def layer_kwargs_for(self, l, B, S):
        return {}

    def final(self, x):
        x = x.to(self.dev)
        z = F.rms_norm(x.float(), (self.W,), eps=self.tc.rms_norm_eps)
        mix = ((z @ self.fn) * self.scale + self.base).sigmoid() + self.tc.hc_eps
        h = (mix.unsqueeze(-1) * x.unflatten(-1, (-1, self.D))).sum(2)
        return self.norm(h.to(x.dtype))

    def logits(self, h, W):
        x = F.linear(h, W)
        z, r, t = x.float(), self.ranges, self.ts
        return (z + t[0] * (r[0] - z).relu() + t[1] * (z - r[1]).relu()
                + t[2] * (r[2] - z).relu().square() + t[3] * (z - r[3]).relu().square()).to(x.dtype)

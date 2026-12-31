# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro streaming calibration in PyTorch.

The trunk carries only the HC streams between layers. Each layer builds its
own compressed KV, with a second, overlapping compressor for the indexer
on 4:1 layers. As in the other FITQ adapters we run floating activations
without inference-kernel cache/activation quantization. The common orthogonal
rotation of index queries and keys therefore cancels in their dot products.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import RMSNormFP32, apply_rotary_emb_pairs, topk_lowest
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.deepseek_v41 import (
    DeepSeekV41Arch,
    DeepSeekV41Attention,
    DeepSeekV41Block,
    DeepSeekV41Experts,
    DeepSeekV41SharedExpert,
    _get_window_topk_idxs,
    _sparse_attn_pytorch,
    _sparse_attn_q_chunk,
)
from fitq.convert.families.registry import register_family, register_router


def _rotate(x, freqs, *, inverse=False):
    rd = freqs.shape[-1] * 2
    return torch.cat((x[..., :-rd], apply_rotary_emb_pairs(x[..., -rd:], freqs, inverse)), dim=-1)


class _Compressor(nn.Module):
    def __init__(self, tc, ratio, dim):
        super().__init__()
        self.ratio = ratio
        width = 2 * dim if ratio == 4 else dim
        self.wkv = nn.Linear(tc.hidden_size, width, bias=False)
        self.wgate = nn.Linear(tc.hidden_size, width, bias=False)
        self.ape = nn.Parameter(torch.empty(ratio, width))
        self.norm = RMSNormFP32(dim, tc.rms_norm_eps)

    @staticmethod
    def _overlap(x, pad):
        prev, cur = x.chunk(2, dim=-1)
        if not x.size(1):
            return cur
        # The first half contributes to the *next* window. Exclude the
        # nonexistent predecessor entirely from the first softmax.
        shifted = F.pad(prev[:, :-1], (0, 0, 0, 0, 1, 0), value=pad)
        return torch.cat((shifted, cur), dim=2)

    def forward(self, x, freqs):
        r = self.ratio
        end = x.shape[1] // r * r
        # Run the projections on all rows, including an incomplete final
        # window, so Hessian and input-statistics hooks see token-aligned rows.
        xf = x.to(self.wkv.weight.dtype)
        kv = self.wkv(xf)[:, :end].float().unflatten(1, (end // r, r))
        gates = self.wgate(xf)[:, :end].float().unflatten(1, (end // r, r)) + self.ape.float()
        if r == 4:
            kv = self._overlap(kv, 0)
            gates = self._overlap(gates, -torch.inf)
        pooled = (kv * gates.softmax(dim=2)).sum(dim=2)
        return _rotate(self.norm(pooled.to(x.dtype)), freqs[:end:r])


class _Indexer(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.n_heads = tc.index_n_heads
        self.dim = tc.index_head_dim
        self.topk = tc.index_topk
        self.wq_b = nn.Linear(tc.q_lora_rank, self.n_heads * self.dim, bias=False)
        self.weights_proj = nn.Linear(tc.hidden_size, self.n_heads, bias=False)
        self.compressor = _Compressor(tc, 4, self.dim)

    @torch.no_grad()
    def forward(self, x, qr, freqs, lengths):
        b, s, _ = x.shape
        q = _rotate(self.wq_b(qr).unflatten(-1, (self.n_heads, self.dim)), freqs)
        keys = self.compressor(x, freqs).float()
        weights = self.weights_proj(x).float() * (self.dim * self.n_heads) ** -0.5
        n = keys.shape[1]
        if not n:
            return torch.empty((b, s, 0), dtype=torch.int32, device=x.device)
        # Bound the per-head scoring temporary, reducing to top-k per chunk.
        chunk = max(1, (128 << 20) // (4 * b * self.n_heads * n))
        candidates = torch.arange(n, device=x.device)
        selected = []
        for i in range(0, s, chunk):
            sl = slice(i, i + chunk)
            dot = torch.einsum("bshd,btd->bsht", q[:, sl].float(), keys)
            scores = (dot.relu_() * weights[:, sl, :, None]).sum(dim=2)
            scores.masked_fill_(candidates >= lengths[sl], -torch.inf)
            chosen = topk_lowest(scores, min(self.topk, n))[1]
            selected.append(torch.where(chosen < lengths[sl], chosen + s, -1).int())
        return torch.cat(selected, dim=1)


class _Attention(DeepSeekV41Attention):
    """Reuse the MLA projections and grouped output, with per-layer KV ownership."""

    def __init__(self, tc, layer_id):
        super().__init__(tc, layer_id)
        self.compressor = _Compressor(tc, self.compress_ratio, self.head_dim)
        self.indexer = _Indexer(tc) if self.compress_ratio == 4 else None

    def forward(self, x, freqs):
        b, s, _ = x.shape
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = _rotate(F.rms_norm(q.float(), (self.head_dim,), eps=self.eps).to(q.dtype), freqs)
        kv = _rotate(self.kv_norm(self.wkv(x)), freqs)
        comp = self.compressor(x, freqs)
        lengths = torch.arange(1, s + 1, device=x.device)[:, None] // self.compress_ratio
        window = _get_window_topk_idxs(self.window_size, b, s, x.device)
        if self.indexer is not None:
            extra = self.indexer(x, qr, freqs, lengths)
        else:
            idx = torch.arange(comp.shape[1], device=x.device)
            extra = torch.where(idx < lengths, idx + s, -1).int().expand(b, -1, -1)
        o = _sparse_attn_pytorch(q, torch.cat((kv, comp), dim=1), self.attn_sink,
                                 torch.cat((window, extra), dim=-1), self.softmax_scale)
        o = _rotate(o, freqs, inverse=True).reshape(b, s, self.n_groups, -1)
        return self.wo_b(self.wo_a(o))


@register_router("deepseek_v4_pro_sqrtsoftplus", contract={"kind": "score_func_bias", "default_score_func": "sqrtsoftplus", "norm_topk_prob": True, "norm_when_k1": True})
def _route(self, hidden_states, fixed_indices=None):
    logits = F.linear(hidden_states.float(), self.weight.float())
    scores = F.softplus(logits).sqrt()
    if fixed_indices is None:
        selection = scores if self.bias is None else scores + self.bias.float()
        fixed_indices = topk_lowest(selection, self.top_k)[1]
    weights = scores.gather(-1, fixed_indices)
    weights = weights / weights.sum(-1, keepdim=True)
    return logits, weights * self.route_scale, fixed_indices


class DeepSeekV4ProGate(nn.Module):
    def __init__(self, tc, layer_id):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(tc.n_routed_experts, tc.hidden_size))
        self.top_k = tc.num_experts_per_tok
        self.route_scale = tc.routed_scaling_factor
        if layer_id < tc.num_hash_layers:
            self.bias = None
            self.register_buffer("tid2eid", torch.empty(tc.vocab_size, self.top_k, dtype=torch.long))
        else:
            self.bias = nn.Parameter(torch.empty(tc.n_routed_experts))
            self.tid2eid = None

    forward = _route


class _MoE(nn.Module):
    def __init__(self, tc, layer_id):
        super().__init__()
        self.gate = DeepSeekV4ProGate(tc, layer_id)
        self.experts = DeepSeekV41Experts(tc)
        self.shared_experts = DeepSeekV41SharedExpert(tc)

    def prepare(self, x, ids):
        flat = x.flatten(0, 1)
        fixed = None
        if self.gate.tid2eid is not None:
            if ids is None or ids.shape != x.shape[:2]:
                raise ValueError("Token-ID routing requires ids with shape [batch, sequence]")
            fixed = self.gate.tid2eid.index_select(0, ids.to(x.device).flatten())
        _, weights, indices = self.gate(flat, fixed)
        return flat, indices, weights

    def forward(self, x, prepared):
        return self.experts(*prepared).view_as(x) + self.shared_experts(x)


class DeepSeekV4ProBlock(nn.Module):
    _hc_mixes = DeepSeekV41Block._hc_mixes
    hc_pre = staticmethod(DeepSeekV41Block.hc_pre)
    hc_post = staticmethod(DeepSeekV41Block.hc_post)

    def __init__(self, tc, layer_id):
        super().__init__()
        self.norm_eps, self.hc_eps = tc.rms_norm_eps, tc.hc_eps
        self.hc_mult, self.hc_sinkhorn_iters = tc.hc_mult, tc.hc_sinkhorn_iters
        self.attn = _Attention(tc, layer_id)
        self.ffn = _MoE(tc, layer_id)
        mix = (2 + self.hc_mult) * self.hc_mult
        for part in ("attn", "ffn"):
            setattr(self, part + "_norm", RMSNormFP32(tc.hidden_size, self.norm_eps))
            prefix = "hc_" + part
            setattr(self, prefix + "_fn", nn.Parameter(torch.empty(mix, self.hc_mult * tc.hidden_size)))
            setattr(self, prefix + "_base", nn.Parameter(torch.empty(mix)))
            setattr(self, prefix + "_scale", nn.Parameter(torch.empty(3)))

    def forward(self, h, freqs, ids, *, prepare_hout=False):
        pre, post, comb = self._hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        attn = self.attn(self.attn_norm(self.hc_pre(h, pre)), freqs)
        h = self.hc_post(attn, h, post, comb)
        pre, post, comb = self._hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm(self.hc_pre(h, pre))
        prepared = self.ffn.prepare(x, ids)
        if prepare_hout:
            return prepared, (x, h, post, comb)
        return self.hc_post(self.ffn(x, prepared), h, post, comb).flatten(2)


@register_family("deepseek_v4_pro")
class DeepSeekV4ProArch(DeepSeekV41Arch):
    """Share the per-expert MXFP4 loader, offload and packed H_out implementation."""

    CODE_PATH = "deepseek_v4_pro"
    FP32_PARAMS = frozenset()  # Declared by the Pro profile.
    eval_engram_lookup = False
    ple_cache = FamilyAdapter.ple_cache

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = DeepSeekV4ProBlock, RMSNormFP32, None

    def _configure_text_config(self):
        self.st.bind(self.cfg)
        tc = self.tc
        ratios = tc.compress_ratios[:tc.num_hidden_layers]
        if len(ratios) != tc.num_hidden_layers or not set(ratios) <= {4, 128}:
            raise ValueError("Expected one 4:1 or 128:1 compression ratio per Pro decoder layer")
        if (tc.scoring_func != "sqrtsoftplus" or tc.topk_method != "noaux_tc"
                or not tc.norm_topk_prob or tc.n_shared_experts != 1 or tc.hidden_act != "silu"):
            raise ValueError("Expected normalized sqrtsoftplus/noaux_tc routing and one shared SwiGLU expert")

    def _init_carry(self):
        self.hc_mult = self.tc.hc_mult
        self.W = self.D * self.hc_mult
        self._freqs_cache = {}

    def _load_ends(self):
        FamilyAdapter._load_ends(self)
        self.hc_head_fn, self.hc_head_scale, self.hc_head_base = (
            self.ck.get("hc_head_" + name).to(self.dev, torch.float32) for name in ("fn", "scale", "base")
        )

    def new_layer(self, l):
        return self.Layer(self.tc, l)

    def embed(self, ids):
        return F.embedding(ids.to(self.dev), self.embed_w).repeat(1, 1, self.hc_mult)

    def run_layer(self, layer, l, x, ids=None, app=None, *, prepare_hout=False):
        h = x.unflatten(-1, (self.hc_mult, self.D))
        return layer(h, self._freqs_for(x.size(1), True), ids, prepare_hout=prepare_hout)

    def fixed_hout_attention(self, layer, length, total):
        a = layer.attn
        n = length // a.compress_ratio
        keys = min(length, a.window_size) + (min(n, a.index_topk) if a.indexer is not None else n)
        return total < (28 << 30) or length == _sparse_attn_q_chunk(
            1, length, a.n_heads, a.head_dim, keys, free_vram_override=0)

    @staticmethod
    def _pack_result(h):
        return h.flatten(2)

    def final(self, x):
        x = x.to(self.dev)
        h = x.unflatten(-1, (self.hc_mult, self.D))
        xf = x.float()
        logits = F.linear(xf, self.hc_head_fn) * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.tc.rms_norm_eps)
        pre = torch.sigmoid(logits * self.hc_head_scale + self.hc_head_base) + self.tc.hc_eps
        return self.norm(self.Layer.hc_pre(h, pre))

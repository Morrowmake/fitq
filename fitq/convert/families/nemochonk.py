# SPDX-License-Identifier: Apache-2.0
"""NemoChonk consolidated text decoder: rank-R gated delta product and indexed NoPE MQA mixers over wide
residual streams, latent shortcut MoE with ungated MXFP4 experts, and one bundled draft block.

Layers are the checkpoint's sublayers. A routed MoE lives under its mixer's index, because its experts read
the residual streams from before the mixer. The index after such a mixer therefore holds no tensors and
passes the streams through. A dense feed-forward has its own index.
"""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from fitq.convert.families import (
    FamilyAdapter, RMSNormFP32, apply_checkpoint_transforms, fill_module, read_layer_tensors, register_family,
    register_router, topk_lowest,
)
from fitq.convert.runtime.bf16_table import Bf16Table
from fitq.convert.runtime.gdn_fast import fast_causal_conv1d_fn, make_fast_chunk_gdn

_MIXERS = {"M": "linear_attention", "*": "indexed_attention"}
_MERGED = "merged_experts"


def config_from_params(params: dict) -> dict:
    """``config.json`` for a checkpoint that ships ``params.json`` only."""
    pattern, moe, gdp, dsa = params["hybrid_layer_pattern"], params["moe"], params["gdp"], params["dsa"]
    wide, mtp = params["residual"]["wide_residual"], params.get("mtp")
    draft = mtp and mtp["dsa"]
    quant = params.get("quantization")
    quant_ok = not quant or (
        isinstance(quant, dict)
        and quant.get("qscheme_weight") == "BLOCK"
        and quant.get("qformat_weight") == "fp8_e4m3"
        and quant.get("use_ue8m0_for_qscales") is True
        and type(quant.get("block_size_out")) is int and quant.get("block_size_out") == 1
        and type(quant.get("block_size_in")) is int and quant.get("block_size_in") == 32
        and not quant.get("quantize_kv_a")
    )
    known = (
        len(pattern) == params["n_layers"] and not set(pattern) - set("M*-E")
        and params["n_kv_heads"] == 1 and params["nope"] == "nope" and params["ffn_type"] == "squared_relu"
        and params["unemb_logits_in_fp32"] and not params["tied_embeddings"] and quant_ok
        and moe["num_expert_groups"] == moe["num_shared_experts"] == 1 and moe["use_load_balancing_bias"]
        and moe["renorm_strategy"] == "NORMALIZED_SIGMOID" and moe["router_bias_space"] in ("logit", "score")
        and moe["expert_latent_rms_norm"] and moe["shortcut_moe_pos1"]
        and gdp["n_qk_heads"] == gdp["n_v_heads"] and gdp["output_gate"] == "mamba2"
        and gdp["decay"]["activation"] == "softplus" and not wide["wide_embedding"]
        and dsa["rope_head_dim"] == 0 and not dsa["ssmax_scaling"]
        and all((s == "full") == (c == "*") for s, c in zip(dsa["sharing"].split(","), pattern, strict=True))
        and (not mtp or (mtp["n_layers"] == 1 and mtp["is_moe"] and mtp["norm_strategy"] == "megatron"
                         and not mtp.get("dspark")
                         and all(draft[k] == dsa[k] for k in ("topk", "n_heads", "head_dim", "norm_eps"))))
    )
    types = []
    for i, kind in enumerate(pattern):
        previous = pattern[i - 1] if i else ""
        if kind in _MIXERS:
            types.append(_MIXERS[kind])
        else:
            known = known and bool(previous) and previous in "M*"
            types.append("feed_forward" if kind == "-" else _MERGED)
    if not known:
        raise ValueError("params.json: not a supported NemoChonk variant")
    return dict(
        architectures=["NemoChonkForCausalLM"], model_type="nemochonk", torch_dtype="bfloat16",
        num_hidden_layers=params["n_layers"], sublayer_types=types, hidden_size=params["dim"],
        intermediate_size=params["hidden_dim"], hidden_act="clamped_relu2",
        activation_clamp=params["squared_relu_tanh_clamp_scale"], vocab_size=params["vocab_size"],
        rms_norm_eps=params["norm_eps"], tie_word_embeddings=False,
        max_position_embeddings=params["max_position_embeddings"],
        num_attention_heads=params["n_heads"], num_key_value_heads=1, head_dim=params["head_dim"],
        index_topk=dsa["topk"], index_n_heads=dsa["n_heads"], index_head_dim=dsa["head_dim"],
        index_norm_eps=dsa["norm_eps"],
        gdp_heads=gdp["n_v_heads"], gdp_key_dim=gdp["qk_head_dim"], gdp_value_dim=gdp["v_head_dim"],
        gdp_rank=gdp["num_householder"], linear_conv_kernel_dim=gdp["conv_kernel_size"],
        gdp_decay_lower_bound=gdp["decay"]["lower_bound"],
        num_residual_streams=wide["num_residuals"], residual_max_forget=wide["retention"]["max_forget"],
        num_experts=moe["num_experts"], num_experts_per_tok=moe["num_experts_per_tok"],
        moe_intermediate_size=moe["expert_hidden_dim"], expert_hidden_size=moe["expert_latent_dim"],
        routed_scaling_factor=moe["routed_scale"], router_bias_space=moe["router_bias_space"],
        num_nextn_predict_layers=1 if mtp else 0, mtp_shortcut_moe=bool(mtp.get("shortcut_moe", False)) if mtp else False,
    )


@register_router("nemochonk_sigmoid_logit_bias")
def _route(self, hidden_states):
    """FP32 logits, top-k of logits + bias, renormalised sigmoid weights times the routed scale."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x.float(), self.weight.float())
    indices = topk_lowest(logits + self.router_biases.float(), self.top_k)[1]
    weights = logits.sigmoid().gather(1, indices)
    return logits, weights / weights.sum(-1, keepdim=True) * self.routed_scaling_factor, indices


class NemoChonkRouter(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.top_k, self.routed_scaling_factor = tc.num_experts_per_tok, tc.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(tc.num_experts, tc.hidden_size))
        self.router_biases = nn.Parameter(torch.empty(tc.num_experts))

    def forward(self, x):
        logits = F.linear(x.flatten(0, -2).float(), self.weight.float())
        ids = topk_lowest(logits + self.router_biases.float(), self.top_k)[1]
        scores = logits.gather(1, ids).sigmoid()
        return logits, scores * (self.routed_scaling_factor / scores.sum(-1, keepdim=True)), ids


@register_router("nemochonk_sigmoid_score_bias")
def _route_score(self, hidden_states):
    """FP32 logits, top-k of sigmoid(logits) + bias, renormalised sigmoid weights times the routed scale."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x.float(), self.weight.float())
    scores = logits.sigmoid()
    indices = topk_lowest(scores + self.router_biases.float(), self.top_k)[1]
    weights = scores.gather(1, indices)
    return logits, weights / weights.sum(-1, keepdim=True) * self.routed_scaling_factor, indices


class NemoChonkScoreRouter(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.top_k, self.routed_scaling_factor = tc.num_experts_per_tok, tc.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(tc.num_experts, tc.hidden_size))
        self.router_biases = nn.Parameter(torch.empty(tc.num_experts))

    def forward(self, x):
        logits = F.linear(x.flatten(0, -2).float(), self.weight.float())
        scores = logits.sigmoid()
        ids = topk_lowest(scores + self.router_biases.float(), self.top_k)[1]
        weights = scores.gather(1, ids)
        return logits, weights * (self.routed_scaling_factor / weights.sum(-1, keepdim=True)), ids


def _clamped(x, clamp):
    return clamp * torch.tanh(x.float() / clamp)


def _routed_gate(h, clamp):
    # The routed activation rounds the clamp before squaring. The shared one does not.
    return _clamped(h, clamp).to(h.dtype).float().relu().square().to(h.dtype)


_ROUTED_GATES: dict[float, Bf16Table] = {}   # by clamp, kept until the process ends: BF16 activations on a GPU are one table lookup


class _Weight(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape))


class _MLP(nn.Module):
    def __init__(self, tc, width):
        super().__init__()
        self.clamp = tc.activation_clamp
        self.w1 = nn.Linear(tc.hidden_size, width, bias=False)
        self.w2 = nn.Linear(width, tc.hidden_size, bias=False)

    def forward(self, x):
        return self.w2(_clamped(self.w1(x), self.clamp).relu().square().to(x.dtype))


class _Experts(nn.Module):
    """Ungated latent experts. The base class binds the grouped forward."""

    def __init__(self, tc):
        super().__init__()
        self.num_experts, self.clamp = tc.num_experts, tc.activation_clamp
        d, i = tc.expert_hidden_size, tc.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, i, d))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, d, i))

    def _apply_gate(self, h):
        clamp = float(self.clamp)
        gate = _ROUTED_GATES.get(clamp)
        if gate is None:
            gate = _ROUTED_GATES.setdefault(clamp, Bf16Table(functools.partial(_routed_gate, clamp=clamp)))   # one per clamp, also across threads
        return gate(h)


class _Reader(nn.Module):
    def __init__(self, streams):
        super().__init__()
        self.read_logit = nn.Parameter(torch.empty(streams))

    def forward(self, x):
        mix = self.read_logit.float().sigmoid().to(x.dtype).float()
        return torch.einsum("s,...sd->...d", mix, x.unflatten(-1, (len(mix), -1)).float()).to(x.dtype)


class _Writer(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.max_forget = tc.residual_max_forget
        self.write_logit = nn.Parameter(torch.empty(tc.num_residual_streams))
        self.discount = nn.Module()
        self.discount.retention_logit = nn.Parameter(torch.empty(tc.num_residual_streams))

    def forward(self, x, update):
        write = 2 * self.write_logit.float().sigmoid()[:, None]
        keep = 1 - self.max_forget * (-self.discount.retention_logit.float()).sigmoid()[:, None]
        streams = x.unflatten(-1, (len(write), -1)).float()
        return (streams * keep + update.float().unsqueeze(-2) * write).to(x.dtype).flatten(-2)


class _Connection(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.reader, self.writer = _Reader(tc.num_residual_streams), _Writer(tc)


def _delta_rule(query, key, value, g, beta, *, use_qk_l2norm_in_kernel, **_):
    """Reference recurrence with the kernel's interface. State axes are key channel, value channel."""
    q, k, v, g, b = (t.float() for t in (query, key, value, g, beta))
    if use_qk_l2norm_in_kernel:
        q, k = (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k))
    state = q.new_zeros(q.shape[0], *q.shape[2:], v.shape[-1])
    rows = []
    for qt, kt, vt, gt, bt in zip(*(t.unbind(1) for t in (q, k, v, g, b))):
        state = state * gt.exp()[..., None, None]
        error = vt - (kt.unsqueeze(-2) @ state).squeeze(-2)
        state = state + kt.unsqueeze(-1) * (bt.unsqueeze(-1) * error).unsqueeze(-2)
        rows.append((qt.unsqueeze(-2) @ state).squeeze(-2))
    return (torch.stack(rows, 1) * q.shape[-1] ** -0.5).to(query.dtype), None


_fast_delta_rule = make_fast_chunk_gdn(_delta_rule)


class _DeltaProduct(nn.Module):
    """Each token makes ``rank`` consecutive delta updates. It decays before the first and reads after the last."""

    def __init__(self, tc):
        super().__init__()
        self.tc = tc
        d, h, r = tc.hidden_size, tc.gdp_heads, tc.gdp_rank
        out = h * tc.gdp_value_dim
        for name, width in (("q", h * tc.gdp_key_dim), ("k", h * r * tc.gdp_key_dim), ("v", r * out)):
            setattr(self, "w" + name, nn.Linear(d, width, bias=False))
            setattr(self, name + "_conv1d", _Weight(width, tc.linear_conv_kernel_dim))
        self.wo_gate = nn.Linear(d, out, bias=False)
        self.w_decay = nn.Linear(d, h, bias=False)
        self.w_beta = nn.Linear(d, h * r, bias=False)
        self.decay = nn.Module()
        self.decay.A_log = nn.Parameter(torch.empty(h))
        self.decay.dt_bias = nn.Parameter(torch.empty(h))
        self.o_norm = _Weight(out)
        self.wo = nn.Linear(out, d, bias=False)

    def forward(self, x):
        tc, (b, s) = self.tc, x.shape[:2]
        h, r = tc.gdp_heads, tc.gdp_rank

        def project(name):
            y = getattr(self, "w" + name)(x).transpose(1, 2)
            y = fast_causal_conv1d_fn(y.float(), getattr(self, name + "_conv1d").weight.float(), activation="silu")
            return y.transpose(1, 2).to(x.dtype)

        q = project("q").view(b, s, 1, h, -1)
        q = torch.cat((q.new_zeros(b, s, r - 1, *q.shape[3:]), q), 2).flatten(1, 2)
        k, v = (project(n).view(b, s, h, r, -1).transpose(2, 3).flatten(1, 2) for n in "kv")
        decay = -self.decay.A_log.float().exp() * F.softplus(self.w_decay(x).float() + self.decay.dt_bias.float())
        if tc.gdp_decay_lower_bound is not None:
            decay = decay.clamp_min(tc.gdp_decay_lower_bound)
        decay = decay.unsqueeze(2)
        decay = torch.cat((decay, decay.new_zeros(b, s, r - 1, h)), 2).flatten(1, 2)
        beta = self.w_beta(x).float().sigmoid().view(b, s, h, r).transpose(2, 3).flatten(1, 2)
        y, _ = _fast_delta_rule(q, k, v, decay, beta, use_qk_l2norm_in_kernel=True)
        y = y[:, r - 1::r].float() * F.silu(self.wo_gate(x).float()).view(b, s, h, -1)
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + tc.rms_norm_eps)).flatten(2)
        return self.wo((y * self.o_norm.weight.float()).to(x.dtype))


class _LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps).to(x.dtype)


class _Indexer(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.heads, self.dim, self.topk = tc.index_n_heads, tc.index_head_dim, tc.index_topk
        self.q_input_norm = _LayerNorm(tc.hidden_size, eps=tc.index_norm_eps)
        self.wq_b = nn.Linear(tc.hidden_size, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(tc.hidden_size, self.dim, bias=False)
        self.k_norm = _LayerNorm(self.dim, eps=tc.index_norm_eps)
        self.weights_proj = nn.Linear(tc.hidden_size, self.heads, bias=False)

    @torch.no_grad()
    def forward(self, x):
        """Attention masks of consecutive query blocks, or None if every earlier token is selected."""
        q = self.wq_b(self.q_input_norm(x)).unflatten(-1, (self.heads, self.dim)).float()
        k, weights = self.k_norm(self.wk(x)).float(), self.weights_proj(x).float()
        if x.shape[1] <= self.topk:
            return None
        return lambda start, end: self._mask(q[:, start:end], k[:, :end], weights[:, start:end], start)

    @torch.no_grad()
    def _mask(self, q, k, weights, start):
        scores = torch.einsum("bqhd,bkd->bqhk", q, k).relu_()
        scores = torch.einsum("bqh,bqhk->bqk", weights, scores)
        causal = torch.ones(scores.shape[1:], dtype=torch.bool, device=q.device).tril(start)
        ids = topk_lowest(scores.masked_fill(~causal, -torch.inf), min(self.topk, k.shape[1]))[1]
        return (torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, True) & causal).unsqueeze(1)


class _Attention(nn.Module):
    """One key and value head without positions."""

    def __init__(self, tc):
        super().__init__()
        d, self.heads, dim = tc.hidden_size, tc.num_attention_heads, tc.head_dim
        self.wq = nn.Linear(d, self.heads * dim, bias=False)
        self.wk = nn.Linear(d, dim, bias=False)
        self.wv = nn.Linear(d, dim, bias=False)
        self.wo = nn.Linear(self.heads * dim, d, bias=False)
        self.indexer = _Indexer(tc)

    def forward(self, x):
        n = x.shape[1]
        q = self.wq(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = (p(x).unsqueeze(1).expand(-1, self.heads, -1, -1) for p in (self.wk, self.wv))
        mask = self.indexer(x)
        if mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = torch.cat([
                F.scaled_dot_product_attention(q[:, :, a:a + 128], k[:, :, :min(a + 128, n)], v[:, :, :min(a + 128, n)],
                                               attn_mask=mask(a, min(a + 128, n)))
                for a in range(0, n, 128)
            ], 2)
        return self.wo(y.transpose(1, 2).flatten(2))


class _Block(nn.Module):
    """A mixer with its optional latent MoE, or a dense feed-forward. ``streams=False`` is the draft block."""

    def __init__(self, tc, kind, moe, streams=True):
        super().__init__()
        d = tc.hidden_size
        self.kind, self.moe, self.streams = kind, moe, streams
        if kind != "feed_forward":
            self.attention_norm = RMSNormFP32(d, tc.rms_norm_eps)
            self.attention = _DeltaProduct(tc) if kind == "linear_attention" else _Attention(tc)
            if streams:
                self.attention_connection = _Connection(tc)
        if moe or kind == "feed_forward":
            self.ffn_norm = RMSNormFP32(d, tc.rms_norm_eps)
            if streams:
                self.ffn_connection = _Connection(tc)
        if kind == "feed_forward":
            self.ffn = nn.Module()
            self.ffn.ffn = _MLP(tc, tc.intermediate_size)
        if moe:
            bias_space = getattr(tc, "router_bias_space", "logit")
            if bias_space not in ("logit", "score"):
                raise ValueError(f"nemochonk: unsupported router_bias_space {bias_space!r} (expected 'logit' or 'score')")
            router_cls = NemoChonkScoreRouter if bias_space == "score" else NemoChonkRouter
            self.gate = router_cls(tc)
            self.routed_expert_down_proj = nn.Linear(d, tc.expert_hidden_size, bias=False)
            self.experts = _Experts(tc)
            self.routed_expert_norm = RMSNormFP32(tc.expert_hidden_size, tc.rms_norm_eps)
            self.routed_expert_up_proj = nn.Linear(tc.expert_hidden_size, d, bias=False)
            self.shared_experts = _MLP(tc, tc.moe_intermediate_size)
            if streams:
                self.shortcut_moe_reader = _Reader(tc.num_residual_streams)
                self.shortcut_moe_pre_norm = RMSNormFP32(d, tc.rms_norm_eps)
            elif getattr(tc, "mtp_shortcut_moe", False):
                self.shortcut_moe_pre_norm = RMSNormFP32(d, tc.rms_norm_eps)

    def routed(self, x):
        _, weights, indices = self.gate(x)
        y = self.experts(self.routed_expert_down_proj(x).flatten(0, -2), indices, weights)
        return self.routed_expert_up_proj(self.routed_expert_norm(y)).view_as(x)

    def forward(self, x):
        if not self.streams:
            before = x
            x = (x.float() + self.attention(self.attention_norm(x)).float()).to(x.dtype)
            z = self.ffn_norm(x)
            routed_in = self.shortcut_moe_pre_norm(before) if hasattr(self, "shortcut_moe_pre_norm") else z
            y = (self.routed(routed_in).float() + self.shared_experts(z).float()).to(x.dtype)
            return (x.float() + y.float()).to(x.dtype)
        before = x
        if self.kind != "feed_forward":
            y = self.attention(self.attention_norm(self.attention_connection.reader(x)))
            x = self.attention_connection.writer(x, y)
        if self.kind == "feed_forward":
            y = self.ffn.ffn(self.ffn_norm(self.ffn_connection.reader(x)))
        elif self.moe:
            y = self.routed(self.shortcut_moe_pre_norm(self.shortcut_moe_reader(before))).float()
            y = y + self.shared_experts(self.ffn_norm(self.ffn_connection.reader(x))).float()
        else:
            return x
        return self.ffn_connection.writer(x, y)


def _stack_experts(raw, where, prefix=""):
    """Stack ``experts.<e>.w1/w2`` in place. MXFP4 sources stay packed. A NaN scale byte is refused by name."""
    from fitq.format.blockfp import BlockFPError
    from fitq.format.blockfp_gpu import PackedBlockFP

    for part, name in (("w1", "gate_up_proj"), ("w2", "down_proj")):
        head, tail = prefix + "experts.", f".{part}.weight"
        found = {int(k[len(head):-len(tail)]): k for k in raw if k.startswith(head) and k.endswith(tail)}
        if not found:
            continue
        if sorted(found) != list(range(len(found))):
            raise KeyError(f"{head}*{tail}: expert indices are not contiguous")
        rows = [raw.pop(found[e]) for e in range(len(found))]
        packed = [isinstance(t, PackedBlockFP) for t in rows]
        if any(packed) and not all(packed):
            raise ValueError(f"{head}*{tail}: mixed packed and plain experts")
        for e, t in enumerate(rows if all(packed) else ()):
            if (t.scale == 255).any():
                raise BlockFPError(f"{where}{found[e]}_scale: scale byte 0xFF is the E8M0 NaN")
        raw[head + name] = PackedBlockFP.stack_experts(rows) if all(packed) else torch.stack(rows)


@register_family("nemochonk")
class NemoChonkArch(FamilyAdapter):
    CODE_PATH = "nemochonk"

    def _load_config(self):
        cfg = self.config_json()
        return cfg, cfg["model_type"], SimpleNamespace(**cfg)

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = _Block, RMSNormFP32, None

    @property
    def layer_types(self):
        # The config key is not ``layer_types``, because transformers accepts only its own names there.
        return list(self.tc.sublayer_types)

    def _configure_text_config(self):
        types = self.layer_types
        if len(types) != self.tc.num_hidden_layers:
            raise ValueError("sublayer_types must have one entry per layer")
        if any(t == _MERGED and (i == 0 or types[i - 1] not in _MIXERS.values()) for i, t in enumerate(types)):
            raise ValueError("merged_experts must follow its mixer")

    def _init_carry(self):
        self.W = self.tc.num_residual_streams * self.D

    def _load_ends(self):
        super()._load_ends()
        self.readout = _Reader(self.tc.num_residual_streams)
        self.readout.read_logit = nn.Parameter(
            self.ck.get("wide_residual_readout.read_logit").to(self.dev, self.dtype), requires_grad=False)

    def new_layer(self, l):
        kind = self.layer_types[l]
        if kind == _MERGED:
            m = nn.Identity()
            m._fitq_noop_passthrough = True
            return m
        return _Block(self.tc, kind, self.layer_types[l + 1:l + 2] == [_MERGED])

    def read_layer(self, l, pool=None, *, skip_routed_experts=False, skip_names=None):
        raw = super().read_layer(l, pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
        shared = raw.pop("_shared_experts", None)
        raw = apply_checkpoint_transforms(raw, self.st, l)
        _stack_experts(raw, self.layer_prefix(l))
        if shared is not None:
            raw["_shared_experts"] = shared
        return raw

    def moe_block(self, layer):
        # Output statistics sample the routed sum, before the latent norm and up-projection.
        return self.experts(layer)

    def embed(self, ids):
        return super().embed(ids).repeat(1, 1, self.tc.num_residual_streams)

    def run_layer(self, layer, l, x, ids=None, app=None):
        return layer(x)

    def final(self, x):
        return self.norm(self.readout(x.to(self.dev)))

    def logits(self, h, W):
        return F.linear(h.float(), W.float())

    fp32_eval_logits = logits

    def mtp_layer(self, m):
        return m.layers[0]

    def build_mtp(self):
        prefix = self.check_mtp()
        with torch.device("meta"):
            m = nn.Module()
            m.linear = nn.Linear(2 * self.D, self.D, bias=False)
            m.norm_e, m.norm_h, m.norm = (RMSNormFP32(self.D, self.tc.rms_norm_eps) for _ in range(3))
            m.layers = nn.ModuleList([_Block(self.tc, "indexed_attention", True, streams=False)])
        raw = read_layer_tensors(self.ck, "", self.ck.names(prefix), pool=self.read_pool)
        raw = {k[len(prefix):]: t for k, t in raw.items()}
        raw = apply_checkpoint_transforms(raw, self.st, self.n_layers)
        _stack_experts(raw, prefix, "layers.0.")
        m, offload, chunk = fill_module(self, m, raw, "draft block", expert_prefix="layers.0.")
        self._bind_experts(m.layers[0], self.n_layers, offload, chunk)
        return m

    def run_mtp(self, m, h_final, ids):
        e = F.embedding(ids[:, 1:].to(self.dev), self.embed_w)
        x = m.linear(torch.cat((m.norm_e(e), m.norm_h(h_final[:, :-1].to(self.dev))), -1))
        return m.norm(m.layers[0](x))


NEMOCHONK_CHAT_TEMPLATE = (
    r"""{%- set ns_think = namespace(has_reasoning=false) -%}
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.reasoning_content is defined and m.reasoning_content -%}
{%- set ns_think.has_reasoning = true -%}
{%- endif -%}
{%- endfor -%}
{%- if reasoning_effort is defined and reasoning_effort -%}
{%- set effort = reasoning_effort -%}
{%- elif enable_thinking is defined -%}
{%- set effort = 'high' if enable_thinking else 'none' -%}
{%- elif add_generation_prompt is defined and add_generation_prompt -%}
{%- set effort = 'high' -%}
{%- else -%}
{%- set effort = 'high' if ns_think.has_reasoning else 'none' -%}
{%- endif -%}
{%- if effort not in ['none', 'low', 'high', 'max'] -%}
{{- raise_exception('unsupported reasoning_effort: ' + effort) -}}
{%- endif -%}
{%- set head = namespace(done=false) -%}
{{- '<s>' -}}
{%- for message in messages -%}
{%- if not head.done and message.role != 'system' -%}
{%- set head.done = true -%}
{%- if tools is defined and tools -%}
{{- '[AVAILABLE_TOOLS][' -}}
{%- for tool in tools -%}
{%- set f = namespace(items={'name': tool.function.name}) -%}
{%- for key in ['description', 'parameters', 'strict'] if key in tool.function -%}
{%- set f.items = dict(f.items, **{key: tool.function[key]}) -%}
{%- endfor -%}
{{- ('' if loop.first else ', ') + ({'type': tool.type, 'function': f.items} | tojson) -}}
{%- endfor -%}
{{- '][/AVAILABLE_TOOLS]' -}}
{%- endif -%}
{{- '[MODEL_SETTINGS]' + ({'reasoning_effort': effort} | tojson) + '[/MODEL_SETTINGS]' -}}
{%- endif -%}
{%- if message.role == 'system' -%}
{{- '[SYSTEM_PROMPT]' + message.content + '[/SYSTEM_PROMPT]' -}}
{%- elif message.role == 'user' -%}
{%- set previous = messages[loop.index0 - 1].role if loop.index0 else '' -%}
{{- ('\n\n' if previous == 'user' else '[INST]') + message.content -}}
{%- if loop.last or messages[loop.index0 + 1].role != 'user' -%}{{- '[/INST]' -}}{%- endif -%}
{%- elif message.role == 'tool' -%}
{{- '[TOOL_RESULTS]' + message.content + '[/TOOL_RESULTS]' -}}
{%- elif message.role == 'assistant' -%}
{%- if message.reasoning_content is defined and message.reasoning_content -%}
{{- '[THINK]' + message.reasoning_content + '[/THINK]' -}}
{%- else -%}
{{- '[THINK][/THINK]' -}}
{%- endif -%}
{{- message.content or '' -}}
{%- for call in message.tool_calls or [] -%}
{%- set arguments = call.function.arguments -%}
{{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' + (arguments if arguments is string else arguments | tojson) -}}
{%- endfor -%}
{{- '</s>' -}}
{%- else -%}
{{- raise_exception('unsupported role: ' + message.role) -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt is defined and add_generation_prompt and effort == 'none' -%}
{{- '[THINK][/THINK]' -}}
{%- endif -%}
"""
)


def main(argv=None) -> int:
    """Link a ``params.json`` checkpoint into a new directory and add its ``config.json`` and default ``chat_template.jinja``. The source is only read."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    source, out = a.source.resolve(), a.out.resolve()
    if out == source or source in out.parents:
        ap.error(f"{a.out} is the source directory or lies inside it")
    config = config_from_params(json.loads((source / "params.json").read_text(encoding="utf-8")))
    out.mkdir(parents=True)
    for p in sorted(source.iterdir()):
        # A link named config.json would send the write below into the source.
        if p.name != "config.json":
            (out / p.name).symlink_to(p)
    with open(out / "config.json", "x", encoding="utf-8") as f:
        f.write(json.dumps(config, indent=2) + "\n")
    if not (source / "chat_template.jinja").exists() and not (source / "chat_template.jinja").is_symlink():
        with open(out / "chat_template.jinja", "x", encoding="utf-8") as f:
            f.write(NEMOCHONK_CHAT_TEMPLATE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

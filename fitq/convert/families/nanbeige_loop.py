# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Nanbeige4.3-3B looped transformer adapter (``code_path = 'nanbeige_loop'``).

Executes all ``num_hidden_layers`` physical decoder layers ``num_loops`` times sequentially,
applying the shared final RMSNorm (``model.norm``) between loops whenever
``skip_loop_final_norm`` is false (matching ``NanbeigeModel.forward`` in upstream
``modeling_nanbeige.py`` without requiring ``trust_remote_code``).
"""
from __future__ import annotations

import json
import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.registry import register_family


def _get_num_loops(tc) -> int:
    raw = getattr(tc, "num_loops", None)
    if raw is not None and (type(raw) is not int or raw < 1):
        raise ValueError(f"nanbeige_loop: num_loops must be an integer >= 1, got {raw!r}")
    loop_weights = getattr(tc, "loop_loss_weights", None)
    if loop_weights is not None:
        if not isinstance(loop_weights, (list, tuple)):
            raise ValueError(f"nanbeige_loop: loop_loss_weights must be a list/tuple, got {loop_weights!r}")
        if loop_weights:
            expected = len(loop_weights) + 1
            if raw is None or raw != expected:
                raise ValueError(
                    f"nanbeige_loop: loop_loss_weights has {len(loop_weights)} entries (implying {expected} loops), "
                    f"but num_loops={raw!r}; set num_loops={expected} so adapter, planner, and KV accounting agree"
                )
            return expected
    return 1 if raw is None else raw


def _parse_rope_scaling(rope_scaling: dict | None) -> tuple[str, float]:
    if rope_scaling is None:
        return "default", 1.0
    if not isinstance(rope_scaling, dict):
        raise ValueError(f"nanbeige_loop: rope_scaling must be a dict or None, got {rope_scaling!r}")
    if not rope_scaling:
        return "default", 1.0
    has_rt = "rope_type" in rope_scaling and rope_scaling["rope_type"] is not None
    has_t = "type" in rope_scaling and rope_scaling["type"] is not None
    if has_rt and has_t and rope_scaling["rope_type"] != rope_scaling["type"]:
        raise ValueError(
            f"nanbeige_loop: conflicting rope_scaling keys rope_type={rope_scaling['rope_type']!r} "
            f"vs type={rope_scaling['type']!r}"
        )
    stype = rope_scaling["rope_type"] if has_rt else (rope_scaling["type"] if has_t else None)
    if stype == "default":
        return "default", 1.0
    if stype in ("linear", "dynamic"):
        raw_factor = rope_scaling.get("factor")
        if not isinstance(raw_factor, (int, float)) or isinstance(raw_factor, bool):
            raise ValueError(f"nanbeige_loop: rope_scaling {stype!r} requires a numeric 'factor', got {rope_scaling!r}")
        factor = float(raw_factor)
        if not math.isfinite(factor) or factor < 1.0:
            raise ValueError(f"nanbeige_loop: rope_scaling 'factor' must be finite and >= 1.0, got {raw_factor!r}")
        return stype, factor
    raise ValueError(
        f"nanbeige_loop: unsupported rope_scaling type {stype!r} (supported: 'default', 'linear', 'dynamic')"
    )


class NanbeigeRMSNorm(nn.Module):
    """Exact match to upstream ``NanbeigeRMSNorm`` (FP32 variance, cast before weight multiply)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class NanbeigeRotaryEmbedding(nn.Module):
    """Exact match to upstream ``NanbeigeRotaryEmbedding`` (+ linear/dynamic scaling)."""

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
        rope_scaling: dict | None = None,
    ):
        super().__init__()
        self.dim = int(dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.base = float(base)
        self.rope_scaling = dict(rope_scaling) if isinstance(rope_scaling, dict) else None
        self.scaling_type, self.scaling_factor = _parse_rope_scaling(rope_scaling)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids.float()
        inv_freq = self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
        if self.scaling_type == "linear":
            pos = pos / self.scaling_factor
        elif self.scaling_type == "dynamic":
            seq_len = int(position_ids.max().item()) + 1
            if seq_len > self.max_position_embeddings:
                base = self.base * (
                    (self.scaling_factor * seq_len / self.max_position_embeddings) - (self.scaling_factor - 1.0)
                ) ** (self.dim / (self.dim - 2))
                inv_freq = 1.0 / (
                    base ** (torch.arange(0, self.dim, 2, dtype=torch.int64, device=position_ids.device).float() / self.dim)
                )
        inv_freq_expanded = inv_freq[None, :, None].expand(pos.shape[0], -1, 1)
        pos_expanded = pos[:, None, :]
        device_type = position_ids.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ pos_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, slen, head_dim)
        .reshape(bsz, n_kv * n_rep, slen, head_dim)
    )


class NanbeigeSdpaAttention(nn.Module):
    """Exact match to upstream ``NanbeigeSdpaAttention`` (GQA + RoPE + causal SDPA)."""

    def __init__(self, tc, layer_idx: int):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(tc.hidden_size)
        self.num_heads = int(tc.num_attention_heads)
        self.num_key_value_heads = int(getattr(tc, "num_key_value_heads", None) or self.num_heads)
        head_dim = getattr(tc, "head_dim", None)
        self.head_dim = int(head_dim) if head_dim is not None else (self.hidden_size // self.num_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        bias = bool(getattr(tc, "attention_bias", False))

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)
        k = _repeat_kv(k, self.num_key_value_groups)
        v = _repeat_kv(v, self.num_key_value_groups)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=(q_len > 1))
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class NanbeigeMLP(nn.Module):
    """Exact match to upstream ``NanbeigeMLP`` (SwiGLU)."""

    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        inter = int(tc.intermediate_size)
        act_name = str(getattr(tc, "hidden_act", "silu") or "silu").lower()
        if act_name != "silu":
            from transformers.activations import ACT2FN

            self.act_fn = ACT2FN[act_name]
        else:
            self.act_fn = F.silu
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class NanbeigeDecoderLayer(nn.Module):
    """Exact match to upstream ``NanbeigeDecoderLayer``."""

    def __init__(self, tc, layer_idx: int):
        super().__init__()
        raw_eps = getattr(tc, "rms_norm_eps", None)
        eps = 1e-6 if raw_eps is None else float(raw_eps)
        self.self_attn = NanbeigeSdpaAttention(tc, layer_idx)
        self.mlp = NanbeigeMLP(tc)
        self.input_layernorm = NanbeigeRMSNorm(int(tc.hidden_size), eps=eps)
        self.post_attention_layernorm = NanbeigeRMSNorm(int(tc.hidden_size), eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(self.input_layernorm(hidden_states), position_embeddings)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states


@register_family("nanbeige_loop")
class NanbeigeLoopArch(FamilyAdapter):
    """Streaming adapter for looped Nanbeige models (``num_loops >= 1`` + inter-loop RMSNorm)."""

    CODE_PATH = "nanbeige_loop"

    def _load_config(self):
        raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        mt = str(raw.get("model_type") or "")
        return raw, mt, types.SimpleNamespace(**raw)

    def _import_transformers_module(self):
        return None

    def _resolve_classes(self) -> None:
        self.Layer = NanbeigeDecoderLayer
        self.Norm = NanbeigeRMSNorm
        self.Rot = NanbeigeRotaryEmbedding

    def _configure_text_config(self) -> None:
        pass

    def _init_carry(self) -> None:
        self.num_loops = _get_num_loops(self.tc)
        self.skip_loop_final_norm = bool(getattr(self.tc, "skip_loop_final_norm", False))
        self._schedule = [
            (l, loop_idx) for loop_idx in range(self.num_loops) for l in range(self.n_layers)
        ]

    def _init_rotary(self) -> None:
        head_dim = getattr(self.tc, "head_dim", None)
        if head_dim is None:
            head_dim = int(self.tc.hidden_size) // int(self.tc.num_attention_heads)
        raw_max_pos = getattr(self.tc, "max_position_embeddings", None)
        raw_theta = getattr(self.tc, "rope_theta", None)
        self.rotary = NanbeigeRotaryEmbedding(
            dim=int(head_dim),
            max_position_embeddings=2048 if raw_max_pos is None else int(raw_max_pos),
            base=10000.0 if raw_theta is None else float(raw_theta),
            rope_scaling=getattr(self.tc, "rope_scaling", None),
        ).to(self.dev)

    @property
    def schedule(self) -> list[tuple[int, int]]:
        return self._schedule

    @property
    def has_history(self) -> bool:
        return self.is_looped

    def identity(self) -> dict:
        d = super().identity()
        d.update(
            num_loops=self.num_loops,
            skip_loop_final_norm=self.skip_loop_final_norm,
            schedule=[list(a) for a in self._schedule],
        )
        return d

    def app_of(self, l: int, app: int | None) -> int:
        hits = [a for a, (m, _) in enumerate(self._schedule) if m == l]
        if app is None and len(hits) == 1:
            return hits[0]
        if app not in hits:
            raise ValueError(f"layer {l} runs as applications {hits}, not {app}")
        return int(app)

    def history_refs(self, a: int) -> dict[str, list[int]]:
        return {"prev": [int(a)]}

    def history_out(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def history_pack(self, a: int, hist: dict[int, torch.Tensor]) -> torch.Tensor:
        return hist[int(a)].to(self.dev, self.dtype)

    def new_layer(self, l: int) -> nn.Module:
        return NanbeigeDecoderLayer(self.tc, l)

    def _position_embeddings(self, B: int, S: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(S), dtype)
        pe = self._kw.get(key)
        if pe is None:
            pos = torch.arange(S, device=self.dev).unsqueeze(0)
            pe = self.rotary(pos, dtype)
            if len(self._kw) >= 4:
                self._kw.clear()
            self._kw[key] = pe
        if B == 1:
            return pe
        return pe[0].expand(B, -1, -1), pe[1].expand(B, -1, -1)

    def run_layer(
        self,
        layer: nn.Module,
        l: int,
        x: torch.Tensor,
        ids: torch.Tensor | None = None,
        app: int | None = None,
    ) -> torch.Tensor:
        a = self.app_of(l, app)
        loop_idx = self._schedule[a][1]
        x = x.to(self.dev)
        B, S, _ = x.shape
        y = layer(x, self._position_embeddings(B, S, x.dtype))
        if l == self.n_layers - 1 and loop_idx < self.num_loops - 1 and not self.skip_loop_final_norm:
            y = self.norm(y)
        return y

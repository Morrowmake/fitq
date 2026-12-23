# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""GLM-5.3 Flash (``code_path = 'glm5n'``) streaming adapter: 4-stream hyper-connections, NoPE,
and layer-45 MTP drafting layer on top of ``DecoderArch``."""
from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import fill_module
from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.registry import register_family


def _cache_kwarg_name(fn) -> str:
    """Return ``'cache'`` on transformers >= 5.26 when ``past_key_values`` was renamed, else ``'past_key_values'``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return "past_key_values"
    return "cache" if ("cache" in params and "past_key_values" not in params) else "past_key_values"


def _call_mask_fn(fn, *, config, inputs_embeds: torch.Tensor):
    """Call a transformers mask helper across both ``past_key_values`` (<=5.25) and ``cache`` (>=5.26)."""
    kw: dict = {"config": config, "inputs_embeds": inputs_embeds, "attention_mask": None}
    kw[_cache_kwarg_name(fn)] = None
    return fn(**kw)


class DraftLayer(nn.Module):
    """Drafting layer as stored: ``eh_proj``, ``enorm``, ``hnorm``, ``shared_head.norm`` and one
    sparse-attention decoder layer without hyper-connections."""

    def __init__(self, M, tc, l: int, moe: bool):
        super().__init__()
        D, eps = tc.hidden_size, tc.rms_norm_eps
        self.eh_proj = nn.Linear(2 * D, D, bias=False)
        self.enorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.hnorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.shared_head = nn.Module()
        self.shared_head.norm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.input_layernorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.post_attention_layernorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.self_attn = M.Glm5NextTextAttention(tc, l)
        self.mlp = M.Glm5NextTextMoE(tc) if moe else M.Glm5NextTextMLP(tc)

    def forward(self, emb: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.eh_proj(torch.cat([self.enorm(emb), self.hnorm(h)], dim=-1))
        cache_kw = {_cache_kwarg_name(self.self_attn.forward): None}
        a, _, top = self.self_attn(
            hidden_states=self.input_layernorm(x), attention_mask=mask,
            prev_topk_indices=None, **cache_kw,
        )
        if top is not None:
            raise RuntimeError("drafting layer: its attention handed on a top-k (a 'shared' indexer after it)")
        y = x + a
        z = y + self.mlp(self.post_attention_layernorm(y))
        return self.shared_head.norm(z)


@register_family("glm5n")
class Glm5NextArch(DecoderArch):
    """GLM-5.3 Flash text model (+ layer-45 drafting layer), one decoder layer at a time."""

    CODE_PATH = "glm5n"

    def _resolve_classes(self) -> None:
        c = self.st.arch["classes"]
        self.Layer = getattr(self.M, c["layer"])
        self.Norm = getattr(self.M, c["norm"])
        self.Rot = None

    def _configure_text_config(self) -> None:
        super()._configure_text_config()
        shared = [i for i, t in enumerate(self.tc.indexer_types) if t != "full"]
        if shared:
            raise ValueError(
                f"{self.path}: indexer_types not 'full' at layers {shared}: a shared top-k is carried from "
                f"layer to layer, which a layer-at-a-time conversion does not do"
            )

    def _resolve_head_name(self) -> str:
        if self.tied or not self.ck.has(self.st.head_name):
            raise ValueError(f"glm5_next: the converter expects an untied {self.st.head_name}")
        return self.st.head_name

    def _init_carry(self) -> None:
        self.mtp_at = int(self.tc.num_hidden_layers)
        self._trim_info = self._read_trim()
        self.n_layers = self._trim_info["layers"] if self._trim_info else self.mtp_at
        self.hc = int(self.tc.hc_mult)
        self.W = self.hc * self.D

    @property
    def trim(self) -> dict | None:
        return self._trim_info

    def _read_trim(self) -> dict | None:
        p = self.path / "TRIM.json"
        if not p.exists():
            return None
        raw = p.read_bytes()
        t = json.loads(raw)
        n, of = t.get("layers"), self.mtp_at
        if not isinstance(n, int) or not 1 <= n < of:
            raise ValueError(f"{p}: layers {n!r} must be an int in 1..{of - 1} (config num_hidden_layers {of})")
        if t.get("mtp") and t.get("mtp_layer") != of:
            raise ValueError(f"{p}: mtp_layer {t.get('mtp_layer')!r} != config num_hidden_layers {of}")
        have = [l for l in range(of + 1) if self.ck.names(self.layer_prefix(l))]
        want = list(range(n)) + ([of] if t.get("mtp") else [])
        if have != want:
            raise ValueError(
                f"{p}: the checkpoint's layers {have} are not the cut's {want} (layers 0..{n - 1}"
                f"{' + drafting layer ' + str(of) if t.get('mtp') else ''})"
            )
        return dict(
            layers=n, of=of, mtp=bool(t.get("mtp")), what="engine-check cut: NOT the model",
            trim_sha256=hashlib.sha256(raw).hexdigest(),
        )

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W)
        if self.trim:
            d["trim"] = self.trim
        return d

    def _fill(
        self,
        mod: nn.Module,
        raw: dict,
        where: str,
        layer_idx: int = -1,
        *,
        pre_filled: set[str] | None = None,
        plan_offload: bool = True,
    ) -> nn.Module:
        mod, offload_names, chunk_size = fill_module(
            self, mod, raw, where, pre_filled=pre_filled, plan_offload=plan_offload
        )
        self._bind_experts(mod, layer_idx, offload_names, chunk_size)
        return mod

    def build_layer(
        self,
        l: int,
        raw: dict | None = None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
        skip_params: set[str] | frozenset[str] | None = None,
    ) -> nn.Module:
        if skip_params:
            return super().build_layer(
                l, raw, skip_routed_experts=skip_routed_experts, skip_names=skip_names, skip_params=skip_params
            )
        raw = self.read_layer(l, self.read_pool, skip_routed_experts=skip_routed_experts) if raw is None else raw
        with torch.device("meta"):
            layer = self.new_layer(l)
        pre_filled = set(self.expert_tensor_names("")) if skip_routed_experts else None
        return self._fill(
            layer, raw, f"layer {l}", layer_idx=l, pre_filled=pre_filled, plan_offload=(not skip_routed_experts)
        )

    def _uses_compression_mask(self) -> bool:
        """True on transformers >= 5.26.0 where ``glm5_next`` indexed_attention expects cumulative count masks."""
        return hasattr(self.M, "create_compression_mask") or hasattr(self.M, "prepare_compression_groups")

    def _resolve_compression_mask_fn(self):
        fn = getattr(self.M, "create_compression_mask", None)
        if fn is not None:
            return fn
        try:
            return getattr(importlib.import_module("transformers.masking_utils"), "create_compression_mask", None)
        except ImportError:
            return None

    def _build_mask_for_type(self, layer_type: str, fn_name: str, B: int, S: int, x: torch.Tensor) -> torch.Tensor:
        if layer_type == "indexed_attention" and self._uses_compression_mask():
            fn = self._resolve_compression_mask_fn()
            if fn is not None:
                m = _call_mask_fn(fn, config=self.tc, inputs_embeds=x)
                if m is not None:
                    return m
            # Right-aligned cumulative valid-token counts [0, 1, ..., S] for unpadded sequences (transformers >= 5.26).
            return torch.arange(0, S + 1, dtype=torch.long, device=self.dev).unsqueeze(0).expand(B, -1).contiguous()
        fn = getattr(self.M, fn_name)
        m = _call_mask_fn(fn, config=self.tc, inputs_embeds=x)
        return (torch.ones(B, S, dtype=torch.bool, device=self.dev) if m is None else m).bool()

    def layer_kwargs(self, B: int, S: int) -> dict:
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).unsqueeze(0)
            cache_key = _cache_kwarg_name(self.Layer.forward)
            kw = {}
            for t, fn in self.st.arch["layer_types"].items():
                m = self._build_mask_for_type(t, fn, B, S, x)
                kw[t] = dict(
                    attention_mask=m, position_ids=pos, position_embeddings=None,
                    prev_topk_indices=None, **{cache_key: None},
                )
            self._kw = {key: kw}
        return self._kw[key]

    def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor,
                  ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
        B, S, _ = x.shape
        y, top = layer(x.view(B, S, self.hc, self.D), **self.layer_kwargs_for(l, B, S))
        if top is not None:
            raise RuntimeError(f"layer {l} handed on a top-k (a 'shared' indexer layer follows): not supported")
        return y.reshape(B, S, self.W)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.dev), self.embed_w).repeat(1, 1, self.hc)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.dev)
        return self.norm(x.view(*x.shape[:-1], self.hc, self.D).mean(dim=-2))

    def mtp_layer(self, m) -> nn.Module:
        return m

    @property
    def mtp_records(self) -> tuple[int, str]:
        return self.mtp_at, ""

    def build_mtp(self) -> nn.Module:
        pre = self.check_mtp()
        L = self.mtp_at
        if pre != self.layer_prefix(L):
            raise ValueError(
                f"drafting prefix {pre!r}: GLM-5.3 Flash keeps it at layer num_hidden_layers ({self.layer_prefix(L)!r})"
            )
        raw = self.read_layer(L, self.read_pool)
        tc_m = copy.deepcopy(self.tc)
        tc_m.num_hidden_layers = L + 1
        tc_m.layer_types = list(self.tc.layer_types) + ["indexed_attention"]
        tc_m.mlp_layer_types = list(self.tc.mlp_layer_types) + ["sparse"]
        tc_m.indexer_types = list(self.tc.indexer_types) + ["full"]
        moe = (
            any(k.startswith(self.st.experts_module + ".") for k in raw)
            or any(k.startswith(self.st.experts_module + ".") for k in (raw.get("_shared_experts") or ()))
        )
        with torch.device("meta"):
            m = DraftLayer(self.M, tc_m, L, moe)
        return self._fill(m, raw, "drafting layer", layer_idx=L)

    def run_mtp(self, m, h_final: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        emb = F.embedding(ids[:, 1:].to(self.dev), self.embed_w)
        h = h_final[:, :-1].to(self.dev)
        B, S = h.shape[0], h.shape[1]
        fn_name = self.st.arch["layer_types"].get("indexed_attention", "create_recurrent_attention_mask")
        mask = self._build_mask_for_type("indexed_attention", fn_name, B, S, h)
        return m(emb, h, mask)

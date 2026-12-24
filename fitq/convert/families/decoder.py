# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Standard HuggingFace decoder-only text model adapter (``code_path = 'decoder'``)."""
from __future__ import annotations

import importlib
import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import apply_checkpoint_transforms
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.registry import register_family


@register_family("decoder")
class DecoderArch(FamilyAdapter):
    """Plain transformers decoder-only text model driven declaratively by ``fitq/format/models/<arch>.json``."""

    CODE_PATH = "decoder"
    expert_source_mmap_ok = False   # generic decoder checkpoints may rename / restack / reorder experts

    def _load_ends(self) -> None:
        super()._load_ends()
        en_cfg = self.st.caps.embed_norm
        if isinstance(en_cfg, dict) and en_cfg.get("class") and self.M is not None:
            cls = getattr(self.M, en_cfg["class"])
            eps = getattr(self.tc, "rms_norm_eps", getattr(self.tc, "layer_norm_eps", 1e-5))
            kw = {"eps": eps}
            if "with_scale" in en_cfg:
                kw["with_scale"] = bool(en_cfg["with_scale"])
            self.embed_norm = cls(**kw)
        else:
            self.embed_norm = None
        nk = self.st.caps.nope_zero_theta_key
        if nk:
            thetas = getattr(self.tc, nk, None)
            self._nope = [not th for th in thetas] if thetas is not None else None
        else:
            self._nope = None

    def new_layer(self, l: int) -> nn.Module:
        return self.Layer(self.tc, l)

    def read_layer(
        self,
        l: int,
        pool=None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
    ) -> dict:
        raw = super().read_layer(l, pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
        shared_ex = raw.pop("_shared_experts", None)
        preserve = (
            frozenset(getattr(self, "expert_source_names", self.expert_tensor_names)(""))
            if (not skip_routed_experts and getattr(self, "expert_source", "copy") == "mmap")
            else frozenset()
        )
        out = apply_checkpoint_transforms(raw, self.st, l, preserve_mmap_names=preserve)
        if shared_ex is not None:
            out["_shared_experts"] = shared_ex
        return out

    def layer_kwargs(self, B: int, S: int) -> dict:
        """Per-layer-type kwargs constructed via transformers' mask and rotary helpers."""
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).view(1, -1).expand(B, -1)
            mk = dict(config=self.tc, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=pos)
            needed_types = set(self.layer_types)

            def _mask_fn(fn_name: str):
                if hasattr(self.M, fn_name):
                    return getattr(self.M, fn_name)
                try:
                    return getattr(importlib.import_module("transformers.masking_utils"), fn_name)
                except (ImportError, AttributeError):
                    raise AttributeError(
                        f"mask function {fn_name!r} not found in {self.M.__name__} or transformers.masking_utils"
                    ) from None

            masks = {
                t: _mask_fn(fn)(**mk)
                for t, fn in self.st.arch["layer_types"].items()
                if t in needed_types
            }
            rot_fn = getattr(self.rotary, "forward", self.rotary)
            per_type_rot = "layer_type" in inspect.signature(rot_fn).parameters
            pe_shared = None if per_type_rot else self.rotary(x, pos)
            self._kw = {
                key: {
                    t: dict(
                        position_embeddings=(self.rotary(x, pos, layer_type=t) if per_type_rot else pe_shared),
                        attention_mask=m,
                        position_ids=pos,
                        past_key_values=None,
                        use_cache=False,
                    )
                    for t, m in masks.items()
                }
            }
        return self._kw[key]

    def layer_kwargs_for(self, l: int, B: int, S: int) -> dict:
        kw = self.layer_kwargs(B, S)[self.layer_types[l]]
        if getattr(self, "_nope", None) is not None and self._nope[l]:
            return dict(kw, position_embeddings=None)
        return kw

    def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor,
                  ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
        B, S, _ = x.shape
        y = layer(x, **self.layer_kwargs_for(l, B, S))
        return y[0] if isinstance(y, (tuple, list)) else y

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        out = super().embed(ids)
        if getattr(self, "embed_norm", None) is not None:
            out = self.embed_norm(out)
        scale = self.st.caps.embed_scale
        if scale == "sqrt_hidden":
            out = out * math.sqrt(self.D)
        elif isinstance(scale, (int, float)) and not isinstance(scale, bool):
            out = out * float(scale)
        return out

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        out = super().logits(h, W)
        sc_key = self.st.caps.logit_scale_key
        if sc_key:
            mult = getattr(self.tc, sc_key, None)
            if mult is not None:
                out = out * float(mult)
        cap_key = self.st.caps.logit_softcap_key
        softcap = getattr(self.tc, cap_key, None) if cap_key else None
        if softcap:
            out = torch.tanh(out / float(softcap)) * float(softcap)
        return out

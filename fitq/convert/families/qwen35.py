# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Qwen3.5 / Qwen3.8 dense & MoE family adapter (4D mRoPE positions + MTP drafting block)."""
from __future__ import annotations

import copy
import re

import torch
import torch.nn as nn

from fitq.convert.families._common import (
    grouped_experts_forward,
    pin_router,
    refuse_empty_buffers,
    set_module_tensor,
)
from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.registry import register_family


@register_family("qwen35")
class Qwen35Arch(DecoderArch):
    """Qwen3.5 dense / MoE text model (4D mRoPE + ``mtp.*`` multi-token prediction block)."""

    CODE_PATH = "qwen35"
    # Fused routed experts match the checkpoint layout directly (inherited by qwen4x).
    expert_source_mmap_ok = True

    def layer_kwargs(self, B: int, S: int) -> dict:
        """Per-layer-type kwargs using Qwen3.5 4D mRoPE position tensor ``[4, B, S]``."""
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).view(1, 1, -1).expand(4, B, -1)
            text_pos, pos3 = pos[0], pos[1:]
            mk = dict(config=self.tc, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=text_pos)
            masks = {t: getattr(self.M, fn)(**mk) for t, fn in self.st.arch["layer_types"].items()}
            pe = self.rotary(x, pos3)
            self._kw = {
                key: {
                    t: dict(
                        position_embeddings=pe,
                        attention_mask=m,
                        position_ids=text_pos,
                        past_key_values=None,
                        use_cache=False,
                    )
                    for t, m in masks.items()
                }
            }
        return self._kw[key]

    def build_mtp(self) -> nn.Module:
        pre = self.check_mtp()
        tc_m = copy.deepcopy(self.tc)
        tc_m.layer_types = list(self.tc.layer_types) + ["full_attention"]
        tc_m.num_hidden_layers = self.n_layers + 1
        with torch.device("meta"):
            m = nn.Module()
            m.fc = nn.Linear(2 * self.D, self.D, bias=False)
            mtp_eps = getattr(self.tc, "rms_norm_eps", None)
            if mtp_eps is None:
                mtp_eps = getattr(self.tc, "layer_norm_eps", 1e-5)
            m.pre_fc_norm_embedding = self.Norm(self.D, eps=mtp_eps)
            m.pre_fc_norm_hidden = self.Norm(self.D, eps=mtp_eps)
            m.norm = self.Norm(self.D, eps=mtp_eps)
            m.layers = nn.ModuleList([self.Layer(tc_m, self.n_layers)])
        m = m.to(self.dtype)
        meta_params = dict(m.named_parameters())
        offload_names, chunk_size = self._plan_layer_offload(meta_params, "MTP", prefix="layers.0.")
        for pname, p in meta_params.items():
            target_dev = torch.device("cpu") if pname in offload_names else self.dev
            set_module_tensor(m, pname, torch.empty(p.shape, dtype=p.dtype, device=target_dev))
        for bname, b in list(m.named_buffers()):
            set_module_tensor(m, bname, torch.empty(b.shape, dtype=b.dtype, device=self.dev))
        params = dict(m.named_parameters())
        filled = set()
        exp_re = re.compile(r"^layers\.0\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
        for k in self.ck.names(pre):
            rel = k[len(pre) :]
            t = self.ck.get(k)
            mm = exp_re.match(rel)
            if mm:
                e, p = int(mm.group(1)), mm.group(2)
                if p == "down":
                    params["layers.0.mlp.experts.down_proj"].data[e].copy_(t)
                    filled.add("layers.0.mlp.experts.down_proj")
                else:
                    gu = params["layers.0.mlp.experts.gate_up_proj"].data
                    I = gu.shape[1] // 2
                    (gu[e, :I] if p == "gate" else gu[e, I:]).copy_(t)
                    filled.add("layers.0.mlp.experts.gate_up_proj")
                continue
            if rel not in params:
                raise KeyError(f"MTP: checkpoint tensor {k} is not a parameter of the MTP block")
            if tuple(params[rel].shape) != tuple(t.shape):
                raise ValueError(f"MTP: {k} shape {tuple(t.shape)} != {tuple(params[rel].shape)}")
            dst_dt = self._param_dtype(rel, params[rel], t)
            target_dev = torch.device("cpu") if rel in offload_names else self.dev
            params[rel].data = t.to(target_dev, dst_dt)
            filled.add(rel)
        missing = [n_ for n_ in params if n_ not in filled]
        if missing:
            raise KeyError(f"MTP: parameters without a checkpoint tensor: {missing}")
        refuse_empty_buffers(m, "MTP", filled)
        m.eval().requires_grad_(False)
        ex = self.experts(m.layers[0])
        if ex is not None:
            ex.forward = grouped_experts_forward.__get__(ex)
            if offload_names:
                self._mark_offloaded_experts(ex, chunk_size)
            if self.st.arch.get("routers"):
                pin_router(self.router(m.layers[0]), self.st.arch["routers"])
        return m

    def run_mtp(self, m, h_final: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        e = m.pre_fc_norm_embedding(self.embed(ids[:, 1:]))
        h = m.pre_fc_norm_hidden(h_final[:, :-1].to(self.dev))
        x = m.fc(torch.cat([e, h], -1))
        B, S1, _ = x.shape
        kw = self.layer_kwargs(B, S1)["full_attention"]
        y = m.layers[0](x, **kw)
        y = y[0] if isinstance(y, (tuple, list)) else y
        return m.norm(y)

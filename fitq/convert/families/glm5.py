# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3: streaming MLA with shared DSA selections and one full-indexer MTP layer."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import CarryStreamLayout
from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.glm5n import _call_mask_fn
from fitq.convert.families.registry import register_family


def _pack_indices(indices: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Carry token positions as three exact base-256 digits, reserving zero for the -1 sentinel.

    Saving indices directly in a BF16 activation rounds positions above 256. The
    three digits cover the entire 1M context, remain finite, and survive replay
    even when the activation is cast between BF16, FP16 and FP32.
    """
    n = indices.to(torch.int32) + 1
    return torch.stack((n & 255, (n >> 8) & 255, n >> 16), dim=-1).flatten(-2).to(dtype)


def _unpack_indices(encoded: torch.Tensor) -> torch.Tensor:
    lo, mid, hi = encoded.to(torch.int32).unflatten(-1, (-1, 3)).unbind(-1)
    return lo + (mid << 8) + (hi << 16) - 1


@register_family("glm5")
class Glm5Arch(DecoderArch):
    CODE_PATH = "glm5"

    def _init_carry(self) -> None:
        modes = self.tc.indexer_types
        if (len(modes) != self.n_layers or not modes or modes[0] != "full"
                or set(modes) - {"full", "shared"}):
            raise ValueError("indexer_types must start with full and specify full/shared for every layer")
        self._k = self.tc.index_topk
        if self._k <= 0:
            raise ValueError("index_topk must be positive")
        self._carry = CarryStreamLayout({"hidden": self.D, "indices": 3 * self._k if "shared" in modes else 0})
        self.W = self._carry.total_width

    def identity(self) -> dict:
        return dict(super().identity(), carry_width=self.W)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.pad(super().embed(ids), (0, self.W - self.D))

    def final(self, x: torch.Tensor) -> torch.Tensor:
        return super().final(self._carry.get(x, "hidden"))

    def layer_kwargs(self, B: int, S: int) -> dict:
        if (B, S) not in self._kw:
            if S >= 1 << 24:
                raise ValueError("sequence length exceeds the 24-bit DSA index carry")
            pos = torch.arange(S, device=self.dev).unsqueeze(0)
            x = torch.empty(B, S, self.D, dtype=self.dtype, device=self.dev)
            if hasattr(self.M, "create_compression_mask"):
                mask = _call_mask_fn(self.M.create_compression_mask, config=self.tc, inputs_embeds=x)
            else:
                # Earlier transformers uses a 4D causal mask both for scoring and for SDPA.
                # Supply it explicitly even on unpadded inputs where SDPA normally elides it.
                mask = torch.ones(S, S, device=self.dev, dtype=torch.bool).tril()[None, None]
            kwargs = dict(attention_mask=mask, position_ids=pos, position_embeddings=self.rotary(x, pos))
            self._kw = {(B, S): {"indexed_attention": kwargs}}
        return self._kw[B, S]

    def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor,
                  ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
        B, S, _ = x.shape
        prev = None
        if self.tc.indexer_types[l] == "shared":
            prev = _unpack_indices(self._carry.get(x, "indices"))
            if not hasattr(self.M, "create_compression_mask"):
                prev = prev[..., :S]
        y, top = layer(self._carry.get(x, "hidden"), prev_topk_indices=prev, **self.layer_kwargs_for(l, B, S))
        if l + 1 == self.n_layers or self.tc.indexer_types[l + 1] == "full":
            return F.pad(y, (0, self.W - self.D))
        if prev is None:
            if top is None or top.shape[-1] not in (min(S, self._k), self._k):
                raise ValueError(f"layer {l}: missing or malformed DSA indices for the next shared layer")
            packed = _pack_indices(F.pad(top, (0, self._k - top.shape[-1]), value=-1), y.dtype)
        else:
            packed = self._carry.get(x, "indices").detach()
        return self._carry.pack({"hidden": y, "indices": packed})

    def new_layer(self, l: int) -> nn.Module:
        if l != self.n_layers:
            return super().new_layer(l)
        tc = copy.deepcopy(self.tc)
        tc.num_hidden_layers += 1
        tc.layer_types = [*tc.layer_types, "indexed_attention"]
        tc.indexer_types = [*tc.indexer_types, "full"]
        tc.mlp_layer_types = [*tc.mlp_layer_types, "sparse"]
        draft = self.Layer(tc, l)
        draft.eh_proj = nn.Linear(2 * self.D, self.D, bias=False)
        draft.enorm = self.Norm(self.D, eps=tc.rms_norm_eps)
        draft.hnorm = self.Norm(self.D, eps=tc.rms_norm_eps)
        draft.shared_head = nn.Module()
        draft.shared_head.norm = self.Norm(self.D, eps=tc.rms_norm_eps)
        return draft

    def mtp_layer(self, m) -> nn.Module:
        return m

    @property
    def mtp_records(self) -> tuple[int, str]:
        return self.n_layers, ""

    def build_mtp(self) -> nn.Module:
        if self.check_mtp() != self.layer_prefix(self.n_layers):
            raise ValueError("GLM-5.3 expects the drafting layer immediately after the trunk")
        return self.build_layer(self.n_layers)

    def run_mtp(self, m, h_final: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        emb = super().embed(ids[:, 1:])
        x = m.eh_proj(torch.cat((m.enorm(emb), m.hnorm(h_final[:, :-1].to(self.dev))), dim=-1))
        y, *_ = m(x, **self.layer_kwargs(*x.shape[:2])["indexed_attention"])
        return m.shared_head.norm(y)

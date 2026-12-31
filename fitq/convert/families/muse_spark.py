# SPDX-License-Identifier: Apache-2.0
"""Muse Spark text decoder with latent, post-normalized routed experts."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from fitq.convert.families import DecoderArch, register_family, register_router, topk_lowest


@register_router("muse_spark_sigmoid", contract={"kind": "sigmoid_score_bias", "norm_topk_prob": True})
def _route_spark(self, hidden_states):
    x = hidden_states.reshape(-1, self.hidden_dim).float()
    logits = F.linear(x, self.weight.float()) * self.output_multiplier
    scores = torch.sigmoid(logits)
    # The correction bias affects selection only, never the mixture coefficients.
    _, indices = topk_lowest(scores + self.e_score_correction_bias, self.top_k)
    selected = scores.gather(1, indices)
    weights = selected / (selected.sum(-1, keepdim=True) + self.norm_topk_prob_eps)
    return logits, weights * self.routed_scaling_factor, indices


@register_family("muse_spark")
class MuseSparkArch(DecoderArch):
    """Use the native HF layers and FITQ's grouped post-norm expert dispatch."""

    CODE_PATH = "muse_spark"
    expert_source_mmap_ok = True

    def patch_layer(self, layer, l):
        # FITQ passes expert IDs to the norm. Spark shares one scale across all experts.
        norm = layer.mlp.experts.post_expert_norm
        norm.register_forward_pre_hook(lambda module, args: args[:1])

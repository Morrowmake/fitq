# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 Flash text decoder with native Transformers indexed attention."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families import DecoderArch, register_family, register_router, topk_lowest


class _UnfusedDenseMLP(nn.Module):
    """Unfused SwiGLU-OAI MLP matching checkpoint gate_proj/up_proj/down_proj weights."""

    def __init__(self, hidden_size: int, inter: int, swiglu_alpha: float, swiglu_limit: float):
        super().__init__()
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_limit = swiglu_limit
        self.gate_proj = nn.Linear(hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_states).clamp(max=self.swiglu_limit)
        up = self.up_proj(hidden_states).clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        glu = gate * torch.sigmoid(gate * self.swiglu_alpha)
        return self.down_proj((up + 1.0) * glu)


def _unfuse_mlp(mod: nn.Module) -> nn.Module:
    if isinstance(getattr(mod, "gate_up_proj", None), nn.Linear):
        return _UnfusedDenseMLP(
            mod.down_proj.out_features, mod.down_proj.in_features, mod.swiglu_alpha, mod.swiglu_limit
        )
    return mod


@register_router("minimax_m3_sigmoid", contract={"kind": "sigmoid_score_bias", "norm_topk_prob": True, "router_scale_override": 1.0})
def _route(self, hidden_states):
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x.to(self.weight.dtype), self.weight)
    scores = logits.float().sigmoid()
    _, indices = topk_lowest(scores + self.e_score_correction_bias, self.top_k)
    weights = scores.gather(1, indices)
    # The MoE block applies routed_scaling_factor after combining the routed outputs.
    return logits, weights / weights.sum(-1, keepdim=True), indices


@register_family("minimax_m3")
class MiniMaxM3Arch(DecoderArch):
    CODE_PATH = "minimax_m3"

    def new_layer(self, l):
        layer = super().new_layer(l)
        if hasattr(layer.mlp, "experts"):
            if hasattr(layer.mlp, "shared_experts"):
                layer.mlp.shared_experts = _unfuse_mlp(layer.mlp.shared_experts)
            # Keep checkpoint paths for expert width maps and shared-input hooks.
            # Transformers forward uses mlp, so provide a non-registered alias.
            layer.block_sparse_moe = layer.mlp
            del layer.mlp
            object.__setattr__(layer, "mlp", layer.block_sparse_moe)
        else:
            layer.mlp = _unfuse_mlp(layer.mlp)
        return layer

    def _discover_keep_fp32(self):
        return (*super()._discover_keep_fp32(), "block_sparse_moe.gate.")

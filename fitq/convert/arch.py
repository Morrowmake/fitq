# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Backward-compatible facade re-exporting ``FamilyAdapter``, ``DecoderArch``, ``Qwen35Arch``,
and shared family utilities from ``fitq.convert.families``."""
from __future__ import annotations

from fitq.convert.families._common import (
    DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES,
    DEFAULT_OFFLOAD_HEADROOM_BYTES,
    DEFAULT_OFFLOAD_TAP_CHUNK,
    EXPERT_SOURCE_MODES,
    OFFLOAD_EXPERTS_MODES,
    _OffloadedLoopExpertsFn,
    _ROUTER_OK,
    _apply_expert_gate,
    _attr,
    _offload_chunk_size,
    _route_sigmoid_bias,
    _route_sigmoid_group,
    _route_sigmoid_score_bias_scaled,
    _route_softmax,
    _route_softmax_f32,
    _route_softmax_flag,
    apply_expert_gate,
    dispatch_grouped_experts,
    grouped_experts_forward,
    offloaded_experts_forward,
    pin_router,
    refuse_empty_buffers,
    set_module_tensor,
    topk_lowest,
)
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.qwen35 import Qwen35Arch
from fitq.convert.families.registry import (
    CODE_PATHS,
    ROUTER_FUNCTIONS,
    _FAMILY_CLASSES,
    _load_external_family_entrypoints,
    discover_family_code_paths,
    load_arch,
    register_code_path,
    register_family,
    register_router,
)
from fitq.convert.settings import ModelSettings, for_model

# Public base alias for contributors authoring custom model-family plugins.
BaseArch = FamilyAdapter

__all__ = [
    "BaseArch",
    "CODE_PATHS",
    "DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES",
    "DEFAULT_OFFLOAD_HEADROOM_BYTES",
    "DEFAULT_OFFLOAD_TAP_CHUNK",
    "DecoderArch",
    "EXPERT_SOURCE_MODES",
    "FamilyAdapter",
    "ModelSettings",
    "OFFLOAD_EXPERTS_MODES",
    "Qwen35Arch",
    "ROUTER_FUNCTIONS",
    "_FAMILY_CLASSES",
    "_OffloadedLoopExpertsFn",
    "_ROUTER_OK",
    "_apply_expert_gate",
    "_attr",
    "_load_external_family_entrypoints",
    "_offload_chunk_size",
    "_route_sigmoid_bias",
    "_route_sigmoid_group",
    "_route_sigmoid_score_bias_scaled",
    "_route_softmax",
    "_route_softmax_f32",
    "_route_softmax_flag",
    "apply_expert_gate",
    "discover_family_code_paths",
    "dispatch_grouped_experts",
    "for_model",
    "grouped_experts_forward",
    "load_arch",
    "offloaded_experts_forward",
    "pin_router",
    "refuse_empty_buffers",
    "register_code_path",
    "register_family",
    "register_router",
    "set_module_tensor",
    "topk_lowest",
]

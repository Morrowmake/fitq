# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Model-family plugins for FITQ.

To add a new custom model family with zero edits to core files:
  1. Add ``fitq/format/models/<family>.json`` (format ``fitq-model/1``).
  2. Add ``fitq/convert/families/<family>.py`` subclassing ``DecoderArch`` (or ``FamilyAdapter``)
     decorated with ``@register_family("<code_path>")`` (and ``@register_router(...)`` if needed).

Registry symbols are zero-torch; adapter classes load lazily via PEP 562 ``__getattr__``.
"""
from __future__ import annotations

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

_LAZY_EXPORTS = {
    "FamilyAdapter": ("fitq.convert.families.base", "FamilyAdapter"),
    "BaseArch": ("fitq.convert.families.base", "FamilyAdapter"),
    "DecoderArch": ("fitq.convert.families.decoder", "DecoderArch"),
    "Qwen35Arch": ("fitq.convert.families.qwen35", "Qwen35Arch"),
    "ModelSettings": ("fitq.convert.settings", "ModelSettings"),
    "for_model": ("fitq.convert.settings", "for_model"),
    "CarryStreamLayout": ("fitq.convert.families._common", "CarryStreamLayout"),
    "DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES": ("fitq.convert.families._common", "DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES"),
    "DEFAULT_OFFLOAD_HEADROOM_BYTES": ("fitq.convert.families._common", "DEFAULT_OFFLOAD_HEADROOM_BYTES"),
    "DEFAULT_OFFLOAD_TAP_CHUNK": ("fitq.convert.families._common", "DEFAULT_OFFLOAD_TAP_CHUNK"),
    "EXPERT_SOURCE_MODES": ("fitq.convert.families._common", "EXPERT_SOURCE_MODES"),
    "HostTableCache": ("fitq.convert.families._common", "HostTableCache"),
    "OFFLOAD_EXPERTS_MODES": ("fitq.convert.families._common", "OFFLOAD_EXPERTS_MODES"),
    "RMSNormFP32": ("fitq.convert.families._common", "RMSNormFP32"),
    "ThreadLocalSlot": ("fitq.convert.families._common", "ThreadLocalSlot"),
    "_OffloadedLoopExpertsFn": ("fitq.convert.families._common", "_OffloadedLoopExpertsFn"),
    "_ROUTER_OK": ("fitq.convert.families._common", "_ROUTER_OK"),
    "_apply_expert_gate": ("fitq.convert.families._common", "_apply_expert_gate"),
    "_attr": ("fitq.convert.families._common", "_attr"),
    "_offload_chunk_size": ("fitq.convert.families._common", "_offload_chunk_size"),
    "_route_sigmoid_bias": ("fitq.convert.families._common", "_route_sigmoid_bias"),
    "_route_sigmoid_group": ("fitq.convert.families._common", "_route_sigmoid_group"),
    "_route_sigmoid_score_bias_scaled": ("fitq.convert.families._common", "_route_sigmoid_score_bias_scaled"),
    "_route_softmax": ("fitq.convert.families._common", "_route_softmax"),
    "_route_softmax_f32": ("fitq.convert.families._common", "_route_softmax_f32"),
    "_route_softmax_flag": ("fitq.convert.families._common", "_route_softmax_flag"),
    "apply_checkpoint_transforms": ("fitq.convert.families._common", "apply_checkpoint_transforms"),
    "apply_expert_gate": ("fitq.convert.families._common", "apply_expert_gate"),
    "dispatch_grouped_experts": ("fitq.convert.families._common", "dispatch_grouped_experts"),
    "fill_module": ("fitq.convert.families._common", "fill_module"),
    "grouped_experts_forward": ("fitq.convert.families._common", "grouped_experts_forward"),
    "next_prime": ("fitq.convert.families._common", "next_prime"),
    "offloaded_experts_forward": ("fitq.convert.families._common", "offloaded_experts_forward"),
    "pin_router": ("fitq.convert.families._common", "pin_router"),
    "read_layer_tensors": ("fitq.convert.families._common", "read_layer_tensors"),
    "refuse_empty_buffers": ("fitq.convert.families._common", "refuse_empty_buffers"),
    "set_module_tensor": ("fitq.convert.families._common", "set_module_tensor"),
    "stack_per_expert_tensors": ("fitq.convert.families._common", "stack_per_expert_tensors"),
    "topk_lowest": ("fitq.convert.families._common", "topk_lowest"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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

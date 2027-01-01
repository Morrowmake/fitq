# SPDX-License-Identifier: Apache-2.0
"""Standalone PyTorch sm_80 integration modules for fitq2_core."""

from .fitq2_linear import (
    ALL_CODE_IDS,
    CODE_IDS,
    DENSE_PLANS,
    FITQ2_CORE_ABI_VERSION,
    Fitq2DenseWorkspace,
    fitq2_linear,
    fitq2_linear_general,
    get_ext,
    load_plan,
    select_dense_plan,
)
from .fitq2_moe import (
    ADJACENT_SW3_TRIPLETS,
    MOE_ACTIVATIONS,
    MOE_PLANS,
    Fitq2MoeGeneralHandle,
    Fitq2MoeLayerHandle,
    Fitq2MoeWorkspace,
    choose_mixed_mode,
    select_moe_plan,
)

__all__ = [
    "FITQ2_CORE_ABI_VERSION",
    "CODE_IDS",
    "ALL_CODE_IDS",
    "DENSE_PLANS",
    "MOE_PLANS",
    "MOE_ACTIVATIONS",
    "ADJACENT_SW3_TRIPLETS",
    "Fitq2DenseWorkspace",
    "Fitq2MoeWorkspace",
    "Fitq2MoeLayerHandle",
    "Fitq2MoeGeneralHandle",
    "fitq2_linear",
    "fitq2_linear_general",
    "get_ext",
    "load_plan",
    "select_dense_plan",
    "select_moe_plan",
    "choose_mixed_mode",
]

# SPDX-License-Identifier: Apache-2.0
"""Unified fitq2_core v2 sm_80 MoE integration for PyTorch.

Fast path (Fitq2MoeLayerHandle):
  - Normative IEEE-754 FITQ 2.0 v2.0.0 arithmetic (NO --use_fast_math, 0-bit cross-path parity).
  - CUDA-graph safe, zero dynamic allocations during forward, exact frozen T-to-plan JSON dispatch.
  - Supports all 11 V=4 codes in uniform mode, all 8 adjacent 3-code triplets in InCTA-Sw3,
    and arbitrary 3-code triplets in Bkt-3Str.

Isolated General Fallback (Fitq2MoeGeneralHandle):
  - Separate compiled TU (`fitq2_general_ops.cu`), NEVER entered by fast-path handles.
  - Supports >4 distinct codes/layer (up to all 16 FITQ 2.0 codes in one layer), V=16/V=8 codes,
    rot_in up to 1024, rot_out in {1, 16, 32, 64, 128, 256}, non-128 dims (16-aligned),
    GeGLU / GeGLUTanh / SwiGLU / ClampedSwiGLU / Relu2Tanh / Linear, bias, out_mask, and split_gate_up.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .fitq2_linear import ALL_CODE_IDS, CODE_IDS, get_ext, load_plan

import logging

logger = logging.getLogger("fitq2_core.sm80")

MOE_PLANS: dict[str, int] = {
    "dec8": 0,
    "p32x128": 1,
    "p32x256": 1,  # backward-compatible alias -> v2 4-warp p32x128
    "p64x128": 2,
    "dec8_wk2": 3,
    "dec8_wk4": 4,
    "p16x128": 5,
    "p16x128_pgu": 6,
}

MOE_ACTIVATIONS: dict[str, int] = {
    "linear": 0,
    "swiglu": 1,
    "clamped_swiglu": 2,
    "relu2_tanh": 3,
    "geglu": 4,
    "geglu_tanh": 5,
}

# 8 supported adjacent 3-code InCTA-Sw3 triplets (sorted by code ID)
ADJACENT_SW3_TRIPLETS: set[tuple[int, int, int]] = {
    (5, 6, 7),    # fq1p75 / fq2 / fq2p5
    (6, 7, 8),    # fq2 / fq2p5 / fq3
    (7, 8, 9),    # fq2p5 / fq3 / fq3p5
    (8, 9, 10),   # fq3 / fq3p5 / fq4
    (9, 10, 11),  # fq3p5 / fq4 / fq4p5
    (10, 11, 12), # fq4 / fq4p5 / fq5
    (11, 12, 13), # fq4p5 / fq5 / fq5p5
    (12, 13, 14), # fq5 / fq5p5 / fq6
}


def select_moe_plan(T: int, E_local: int, plan_dict: Optional[dict] = None) -> tuple[int, bool]:
    """Return (plan_id, act_1cta) from frozen JSON band plan or measured fallback."""
    p = plan_dict if plan_dict is not None else load_plan()
    bands = (p.get("moe") or {}).get("bands")
    if bands:
        for b in bands:
            if T <= int(b["max_t"]):
                return MOE_PLANS[b["plan"]], bool(b.get("act_1cta", True))
        last = bands[-1]
        return MOE_PLANS[last["plan"]], bool(last.get("act_1cta", False))

    # Default T-to-plan band fallback (large E_local >= 192 vs medium E_local < 192)
    is_fn = E_local >= 192
    if is_fn:
        if T <= 1:
            return MOE_PLANS["dec8_wk4"], True
        if T <= 2:
            return MOE_PLANS["dec8_wk2"], True
        if T <= 128:
            return MOE_PLANS["dec8"], True
        if T <= 256:
            return MOE_PLANS["p16x128"], False
        if T <= 1024:
            return MOE_PLANS["p32x128"], False
        return MOE_PLANS["p64x128"], False
    else:
        if T <= 1:
            return MOE_PLANS["dec8_wk4"], True
        if T <= 12:
            return MOE_PLANS["dec8_wk2"], True
        if T <= 160:
            return MOE_PLANS["dec8"], True
        if T <= 256:
            return MOE_PLANS["p16x128"], True
        if T <= 1024:
            return MOE_PLANS["p32x128"], False
        return MOE_PLANS["p64x128"], False


def choose_mixed_mode(codes: Sequence[int]) -> tuple[int, tuple[int, int, int]]:
    """Return (mode_id, sorted_triplet): mode_id=0 (InCTA-Sw3) if adjacent triplet, else 1 (Bkt-3Str)."""
    uniq = sorted(set(int(c) for c in codes))
    if len(uniq) > 3:
        raise ValueError(
            f"FITQ 2.0 MoE fast path supports at most 3 distinct codes per layer, got {uniq} "
            f"(use Fitq2MoeGeneralHandle for >3 codes/layer)"
        )
    while len(uniq) < 3:
        uniq.append(uniq[-1])
    trip = (uniq[0], uniq[1], uniq[2])
    if trip in ADJACENT_SW3_TRIPLETS:
        return 0, trip
    return 1, trip


class Fitq2MoeWorkspace:
    """Reusable per-GPU MoE workspace for zero-allocation CUDA-graph capture."""

    def __init__(self, max_t: int, H: int, I: int, E_local: int, topk: int, device: torch.device | str = "cuda"):
        max_pairs = max_t * topk
        max_tiles = 3 * (max_pairs + E_local)
        self.max_t = max_t
        self.H = H
        self.I = I
        self.E_local = E_local
        self.topk = topk
        self.sorted_buf = torch.empty((max_pairs,), dtype=torch.int32, device=device)
        self.place_buf = torch.empty((max_pairs,), dtype=torch.int32, device=device)
        self.tiles_buf = torch.empty((max_tiles, 4), dtype=torch.int32, device=device)
        self.counts_buf = torch.empty((16,), dtype=torch.int32, device=device)
        self.hist_buf = torch.empty((16 * 512,), dtype=torch.int32, device=device)
        self.a_gu = torch.empty((max_t, H), dtype=torch.int8, device=device)
        self.sc_gu = torch.empty((H // 128, max_t), dtype=torch.float32, device=device)
        self.ws_gu = torch.empty((max_t,), dtype=torch.float32, device=device)
        self.y_gu = torch.empty((max_pairs, 2 * I), dtype=torch.bfloat16, device=device)
        self.a_dn = torch.empty((max_pairs, I), dtype=torch.int8, device=device)
        self.sc_dn = torch.empty((I // 128, max_pairs), dtype=torch.float32, device=device)
        # Sized for max_pairs * (I // 128) so plan_id=6 (p16x128_pgu) stores per-block ws_dn_blk with zero ABI change
        self.ws_dn = torch.empty((max_pairs * max(1, I // 128),), dtype=torch.float32, device=device)
        self.y_dn = torch.empty((max_pairs, H), dtype=torch.bfloat16, device=device)


class Fitq2MoeLayerHandle:
    """Persistent GPU-resident expert descriptor table built once at weight load time (fast path)."""

    def __init__(
        self,
        w_gu: Sequence[torch.Tensor],
        srow_gu: Sequence[torch.Tensor],
        os_gu: Sequence[torch.Tensor],
        w_down: Sequence[torch.Tensor],
        srow_down: Sequence[torch.Tensor],
        os_down: Sequence[torch.Tensor],
        is_down: Sequence[torch.Tensor],
        sign_in_gu: torch.Tensor,
        unit_gu: Sequence[float],
        unit_down: Sequence[float],
        code_gu: Sequence[int],
        code_down: Sequence[int],
        H: int,
        I: int,
        lo_expert: int = 0,
        rot_in_gu: int = 256,
        rot_out_gu: int = 128,
        rot_in_down: int = 128,
        rot_out_down: int = 128,
        *,
        swiglu_limit: float,
    ):
        if swiglu_limit is None or isinstance(swiglu_limit, bool) or not isinstance(swiglu_limit, (int, float)):
            raise ValueError(
                f"swiglu_limit must be an explicit non-negative float (pass 0.0 for models with no limit), got {swiglu_limit!r}"
            )
        lim = float(swiglu_limit)
        if lim != lim or lim < 0.0:
            raise ValueError(f"swiglu_limit must be finite and >= 0.0, got {swiglu_limit!r}")
        self.swiglu_limit = lim
        self.H = int(H)
        self.I = int(I)
        self.E_local = len(w_gu)
        self.lo_expert = int(lo_expert)
        self.rot_in_gu = int(rot_in_gu)
        self.rot_out_gu = int(rot_out_gu)
        self.rot_in_down = int(rot_in_down)
        self.rot_out_down = int(rot_out_down)
        # Keep strong references so underlying weight tensors stay referenced for GPU pointer table
        self._refs = (
            list(w_gu), list(srow_gu), list(os_gu),
            list(w_down), list(srow_down), list(os_down), list(is_down),
            sign_in_gu,
        )
        self.sign_in_gu = sign_in_gu
        self.code_gu = [int(c) for c in code_gu]
        self.code_down = [int(c) for c in code_down]
        self.expert_table = get_ext().build_expert_table(
            list(w_gu), list(srow_gu), list(os_gu),
            list(w_down), list(srow_down), list(os_down), list(is_down),
            [float(u) for u in unit_gu], [float(u) for u in unit_down],
            self.rot_out_gu, self.rot_in_down, self.rot_out_down,
            self.code_gu, self.code_down,
        )
        uniq = sorted(set(self.code_gu) | set(self.code_down))
        self.is_uniform = (len(uniq) == 1)
        if self.is_uniform:
            self.uniform_code = uniq[0]
            self.mixed_mode = -1
            self.triplet = (uniq[0], uniq[0], uniq[0])
            self.exp_bucket_gu = torch.zeros((self.E_local,), dtype=torch.int32, device=sign_in_gu.device)
            self.exp_bucket_dn = self.exp_bucket_gu
        else:
            self.uniform_code = -1
            self.mixed_mode, self.triplet = choose_mixed_mode(uniq)
            bkt_map = {self.triplet[0]: 0, self.triplet[1]: 1, self.triplet[2]: 2}
            self.exp_bucket_gu = torch.tensor(
                [bkt_map[c] for c in self.code_gu], dtype=torch.int32, device=sign_in_gu.device
            )
            if self.code_down == self.code_gu:
                self.exp_bucket_dn = self.exp_bucket_gu
            else:
                self.exp_bucket_dn = torch.tensor(
                    [bkt_map[c] for c in self.code_down], dtype=torch.int32, device=sign_in_gu.device
                )

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        workspace: Fitq2MoeWorkspace,
        out: Optional[torch.Tensor] = None,
        plan_dict: Optional[dict] = None,
    ) -> torch.Tensor:
        T = x.shape[0]
        y_out = out if out is not None else torch.empty((T, self.H), dtype=torch.bfloat16, device=x.device)
        plan_id, act_1cta = select_moe_plan(T, self.E_local, plan_dict=plan_dict)
        ext = get_ext()
        if self.is_uniform:
            ext.moe_forward_single(
                x, topk_ids, topk_weights, self.expert_table, self.sign_in_gu,
                self.H, self.I, self.E_local, self.lo_expert,
                self.rot_in_gu, self.rot_in_down, self.uniform_code, plan_id, act_1cta, self.swiglu_limit,
                workspace.sorted_buf, workspace.place_buf, workspace.tiles_buf,
                workspace.counts_buf, workspace.hist_buf,
                workspace.a_gu, workspace.sc_gu, workspace.ws_gu, workspace.y_gu,
                workspace.a_dn, workspace.sc_dn, workspace.ws_dn, workspace.y_dn,
                y_out,
            )
        else:
            ext.moe_forward_mixed(
                x, topk_ids, topk_weights, self.expert_table, self.exp_bucket_gu, self.exp_bucket_dn, self.sign_in_gu,
                self.H, self.I, self.E_local, self.lo_expert,
                self.rot_in_gu, self.rot_in_down,
                self.triplet[0], self.triplet[1], self.triplet[2],
                self.mixed_mode, plan_id, act_1cta, self.swiglu_limit,
                workspace.sorted_buf, workspace.place_buf, workspace.tiles_buf,
                workspace.counts_buf, workspace.hist_buf,
                workspace.a_gu, workspace.sc_gu, workspace.ws_gu, workspace.y_gu,
                workspace.a_dn, workspace.sc_dn, workspace.ws_dn, workspace.y_dn,
                y_out,
            )
        return y_out


class Fitq2MoeGeneralHandle:
    """Strictly isolated general-fallback MoE handle for exotic community FITQ 2.0 layers."""

    def __init__(
        self,
        w1_list: Sequence[torch.Tensor],
        srow_1: Sequence[torch.Tensor],
        w2_list: Sequence[torch.Tensor],
        srow_2: Sequence[torch.Tensor],
        unit_1: Sequence[float],
        unit_2: Sequence[float],
        code_1: Sequence[int],
        code_2: Sequence[int],
        H: int,
        I: int,
        *,
        lo_expert: int = 0,
        sign_in_1: Optional[torch.Tensor] = None,
        os_1: Optional[Sequence[Optional[torch.Tensor]]] = None,
        bias_1: Optional[Sequence[Optional[torch.Tensor]]] = None,
        mask_1: Optional[Sequence[Optional[torch.Tensor]]] = None,
        w3_list: Optional[Sequence[torch.Tensor]] = None,
        srow_3: Optional[Sequence[torch.Tensor]] = None,
        os_3: Optional[Sequence[Optional[torch.Tensor]]] = None,
        bias_3: Optional[Sequence[Optional[torch.Tensor]]] = None,
        unit_3: Optional[Sequence[float]] = None,
        code_3: Optional[Sequence[int]] = None,
        os_2: Optional[Sequence[Optional[torch.Tensor]]] = None,
        is_2: Optional[Sequence[Optional[torch.Tensor]]] = None,
        bias_2: Optional[Sequence[Optional[torch.Tensor]]] = None,
        rot_in_1: int = 128,
        rot_out_1: int = 128,
        rot_in_2: int = 128,
        rot_out_2: int = 128,
        gated: bool = True,
        split_gate_up: bool = False,
        activation: str | int = "swiglu",
        act_limit: float = 0.0,
    ):
        E = len(w1_list)
        if E <= 0:
            raise ValueError("Fitq2MoeGeneralHandle requires E_local > 0")
        dev = w1_list[0].device
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
        empty_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
        empty_u8 = torch.empty((0,), dtype=torch.uint8, device=dev)

        def _norm_opt(seq, empty):
            if seq is None:
                return [empty] * E
            return [t if t is not None else empty for t in seq]

        if isinstance(activation, str):
            if activation not in MOE_ACTIVATIONS:
                raise ValueError(f"Unknown activation {activation!r}; expected one of {sorted(MOE_ACTIVATIONS)}")
            act_id = MOE_ACTIVATIONS[activation]
        else:
            act_id = int(activation)

        self.H = int(H)
        self.I = int(I)
        self.E_local = E
        self.lo_expert = int(lo_expert)
        self.rot_in_1 = int(rot_in_1)
        self.rot_out_1 = int(rot_out_1)
        self.rot_in_2 = int(rot_in_2)
        self.rot_out_2 = int(rot_out_2)
        self.gated = bool(gated)
        self.split_gate_up = bool(split_gate_up)
        self.activation = act_id
        self.act_limit = float(act_limit)

        self.sign_in_1 = sign_in_1 if sign_in_1 is not None else empty_i32
        self.w1_list = list(w1_list)
        self.srow_1 = list(srow_1)
        self.os_1 = _norm_opt(os_1, empty_i32)
        self.bias_1 = _norm_opt(bias_1, empty_f32)
        self.mask_1 = _norm_opt(mask_1, empty_u8)
        self.unit_1 = [float(u) for u in unit_1]
        self.code_1 = [int(c) for c in code_1]

        self.w3_list = list(w3_list) if w3_list is not None else []
        self.srow_3 = list(srow_3) if srow_3 is not None else []
        self.os_3 = _norm_opt(os_3, empty_i32) if self.split_gate_up else []
        self.bias_3 = _norm_opt(bias_3, empty_f32) if self.split_gate_up else []
        self.unit_3 = [float(u) for u in unit_3] if unit_3 is not None else []
        self.code_3 = [int(c) for c in code_3] if code_3 is not None else []

        self.w2_list = list(w2_list)
        self.srow_2 = list(srow_2)
        self.os_2 = _norm_opt(os_2, empty_i32)
        self.is_2 = _norm_opt(is_2, empty_i32)
        self.bias_2 = _norm_opt(bias_2, empty_f32)
        self.unit_2 = [float(u) for u in unit_2]
        self.code_2 = [int(c) for c in code_2]

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        T = x.shape[0]
        y_out = out if out is not None else torch.empty((T, self.H), dtype=x.dtype, device=x.device)
        get_ext().moe_forward_general(
            x, topk_ids, topk_weights, self.sign_in_1,
            self.w1_list, self.srow_1, self.os_1, self.bias_1, self.mask_1, self.unit_1, self.code_1,
            self.w3_list, self.srow_3, self.os_3, self.bias_3, self.unit_3, self.code_3,
            self.w2_list, self.srow_2, self.os_2, self.is_2, self.bias_2, self.unit_2, self.code_2,
            self.H, self.I, self.lo_expert,
            self.rot_in_1, self.rot_out_1, self.rot_in_2, self.rot_out_2,
            self.gated, self.split_gate_up, self.activation, self.act_limit,
            y_out,
        )
        return y_out

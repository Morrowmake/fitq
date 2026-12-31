# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Damage-Weighted Smooth Top-r-of-2r Boundary-Band Router Jacobian VJP.

Standard PyTorch autograd differentiates through MoE routing weights ``w_j(z)`` for the fixed
hard-selected top-K expert set, but has exact zero derivative through the discrete top-K index
selection ``argtopk(choice(z))``. Consequently, upstream attention/MLP/expert layers receive zero
Fisher signal for hidden-state perturbations that flip discrete expert assignments at near-tie
tokens.

This module adds an opt-in (``--router-jacobian-r R``, default ``0`` = completely off, bit-exact
to baseline) smooth top-``r``-of-``2r`` boundary-band VJP injected directly into the router logits
``z`` inside ``fisher_sens.py``'s single existing ``torch.autograd.grad`` backward pass:

  1. On each MoE layer, form the boundary band ``B_r = {I_{K-r}, ..., I_{K-1}, I_K, ..., I_{K+r-1}}``
     (``r`` weakest active experts + ``r`` strongest runner-up experts by selection score ``choice``).
  2. Solve the smooth top-``r``-of-``2r`` Fermi-Dirac threshold ``theta`` satisfying
     ``sum_{j in B_r} sigmoid((c_j - theta) / tau(t)) = r`` (closed-form midpoint
     ``c* = 0.5 * (c_{K-1} + c_K)`` for ``r = 1``; safeguarded FP64 Newton-Raphson for ``r >= 2``).
  3. By the Implicit Function Theorem, ``dp_j / dc_k = u_j * delta_{jk} - u_j * u_k / U`` where
     ``p_j = sigmoid((c_j - theta) / tau(t))``, ``u_j = p_j * (1 - p_j) / tau(t)``, ``U = sum_m u_m``.
     For the smooth boundary output ``sum_{j in B_r} w_b * p_j(c) * E_j(x_h)``, the exact VJP is:
       ``delta_g_choice[p, j] = u_j * <g_ex[p], w_b * (E_j(x_h) - E_bar)>``
     where ``E_bar = sum_{m in B_r} (u_m / U) * E_m(x_h)``.
     This guarantees:
       - Exact shift invariance: ``sum_{j in B_r} delta_g_choice[p, j] == 0`` identically.
       - Automatic damage weighting: if boundary experts are interchangeable (``E_j == E_bar``),
         ``delta_g_choice == 0`` (zero spurious boost on interchangeable MoE layers).
  4. Chain-rule ``delta_g_choice -> delta_g_z`` using the exact router activation derivative
     (``s*(1-s)`` for sigmoid+bias, ``1`` for raw-logit / logit-bias, exact sqrtsoftplus / softmax
     derivatives where used) and pass ``(yb, router_logits)`` with ``(G_mb[p], delta_g_z[p])`` to
     the single existing ``torch.autograd.grad`` call so same-layer attention/norms and all upstream
     layers accumulate the router-flip Fisher signal with zero extra attention/expert backwards.

Temperature calibration (``--router-jacobian-tau-mode``, default ``"auto"``):
  - ``"auto"``: per-token physics-calibrated temperature (zero cross-host/multi-GPU barriers,
    100% invariant to ``bwd_bs``, ``chunk_rows``, multi-GPU/multi-host sharding, and resume):
      ``tau(t) = max(sqrt(2.0) * eps * h_rms(t) * w_gate_rms(l) * max(dchoice_dz_rms(t), 1e-4), 1e-6)``
    where ``w_gate_rms(l) = sqrt(mean_j ||W_gate[j]||_2^2)``, ``h_rms(t) = rms(x_router[t])``,
    ``dchoice_dz_rms(t) = rms_{j in B_r}(|d(choice_j)/d(z_j)|)``, and ``--router-jacobian-eps``
    (default ``0.04``) is the dimensionless relative hidden-state quantization RMS error ``||dH||/||H||``.
  - ``"std_choice"``: per-token ``tau(t) = max(tau_scale * std(choice(t)), 1e-6)``.
  - ``<positive float>``: fixed constant ``tau`` override for ablations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from fitq._lazy import lazy_torch, lazy_torch_functional
from fitq.budget.fisher_math import FisherSensitivityError

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
else:
    torch: Any = lazy_torch()
    F: Any = lazy_torch_functional()

DEFAULT_ROUTER_JACOBIAN_R: int = 0
DEFAULT_ROUTER_JACOBIAN_TAU_MODE: str = "auto"
DEFAULT_ROUTER_JACOBIAN_EPS: float = 0.04
DEFAULT_ROUTER_JACOBIAN_TAU_SCALE: float = 0.05
DEFAULT_ROUTER_JACOBIAN_GATE: float = 4.0
DEFAULT_ROUTER_JACOBIAN_WEIGHT: float = 1.0

_TAU_FLOOR: float = 1e-6
_DCHOICE_DZ_FLOOR: float = 1e-4
_SQRT2: float = math.sqrt(2.0)

# Deterministic log-linear histogram over non-negative scalars:
#   bin 0: x <= 0.0 (exact zeros)
#   bins 1.._N_BINS: log10(x) in [_LOG_MIN, _LOG_MAX)
#   bin _N_BINS + 1: x >= 10**_LOG_MAX
_N_BINS: int = 2048
_LOG_MIN: float = -7.0
_LOG_MAX: float = 3.0
_LOG_STEP: float = (_LOG_MAX - _LOG_MIN) / float(_N_BINS)
_TOTAL_BINS: int = _N_BINS + 2


class _LogHist:
    """Compact deterministic log-spaced histogram for streaming non-negative quantiles."""

    __slots__ = ("counts",)

    def __init__(self, counts: np.ndarray | None = None) -> None:
        if counts is None:
            self.counts = np.zeros(_TOTAL_BINS, dtype=np.int64)
        else:
            arr = np.asarray(counts, dtype=np.int64)
            if arr.shape != (_TOTAL_BINS,):
                raise ValueError(f"expected {_TOTAL_BINS} histogram bins, got {arr.shape}")
            self.counts = arr.copy()

    def update(self, vals: np.ndarray) -> None:
        if vals.size == 0:
            return
        v = np.asarray(vals, dtype=np.float64).reshape(-1)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return
        bins = np.empty(v.size, dtype=np.int64)
        pos = v > 0.0
        bins[~pos] = 0
        if np.any(pos):
            vp = v[pos]
            ov = vp >= (10.0 ** _LOG_MAX)
            bp = np.empty(vp.size, dtype=np.int64)
            bp[ov] = _N_BINS + 1
            mid = ~ov
            if np.any(mid):
                lv = np.log10(np.maximum(vp[mid], 10.0 ** _LOG_MIN))
                idx = np.floor((lv - _LOG_MIN) / _LOG_STEP).astype(np.int64) + 1
                bp[mid] = np.clip(idx, 1, _N_BINS)
            bins[pos] = bp
        self.counts += np.bincount(bins, minlength=_TOTAL_BINS)

    def merge_inplace(self, other: "_LogHist") -> None:
        self.counts += other.counts

    def quantile(self, q: float) -> float:
        total = int(self.counts.sum())
        if total <= 0:
            return 0.0
        target = float(q) * float(total)
        csum = np.cumsum(self.counts)
        idx = int(np.searchsorted(csum, target, side="left"))
        if idx >= _TOTAL_BINS:
            idx = _TOTAL_BINS - 1
        if idx == 0:
            return 0.0
        if idx == _N_BINS + 1:
            return float(10.0 ** _LOG_MAX)
        prev = float(csum[idx - 1])
        cnt = float(self.counts[idx])
        frac = min(1.0, max(0.0, (target - prev) / cnt)) if cnt > 0.0 else 0.5
        lo = _LOG_MIN + float(idx - 1) * _LOG_STEP
        return float(10.0 ** (lo + frac * _LOG_STEP))

    def to_sparse(self) -> list[list[int]]:
        nz = np.flatnonzero(self.counts)
        return [[int(i), int(self.counts[i])] for i in nz]

    @classmethod
    def from_sparse(cls, pairs: list[list[int]]) -> "_LogHist":
        h = cls()
        for pair in pairs:
            if len(pair) == 2:
                idx, cnt = int(pair[0]), int(pair[1])
                if 0 <= idx < _TOTAL_BINS and cnt > 0:
                    h.counts[idx] += cnt
        return h


def parse_tau_mode(raw: Any) -> tuple[str, float | None]:
    """Parse ``--router-jacobian-tau-mode`` into ``(mode, fixed_val)``.

    Accepts ``'auto'``, ``'std_choice'``, or a strictly positive finite float (string or number).
    """
    if isinstance(raw, bool):
        raise FisherSensitivityError(
            f"--router-jacobian-tau-mode must be 'auto', 'std_choice', or a positive float, got {raw!r}"
        )
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise FisherSensitivityError(
                f"--router-jacobian-tau-mode fixed float must be finite and > 0, got {raw!r}"
            )
        return "fixed", val
    s = str(raw if raw is not None else DEFAULT_ROUTER_JACOBIAN_TAU_MODE).strip().lower()
    if s in ("auto", "std_choice"):
        return s, None
    try:
        val = float(s)
    except ValueError:
        raise FisherSensitivityError(
            f"--router-jacobian-tau-mode must be 'auto', 'std_choice', or a positive float, got {raw!r}"
        ) from None
    if not math.isfinite(val) or val <= 0.0:
        raise FisherSensitivityError(
            f"--router-jacobian-tau-mode fixed float must be finite and > 0, got {raw!r}"
        )
    return "fixed", val


@dataclass(frozen=True)
class RouterJacobianConfig:
    """Validated immutable configuration for boundary-band router Jacobian VJP."""

    r: int = DEFAULT_ROUTER_JACOBIAN_R
    tau_mode: str = DEFAULT_ROUTER_JACOBIAN_TAU_MODE   # "auto" | "std_choice" | "fixed"
    tau_fixed: float | None = None
    eps: float = DEFAULT_ROUTER_JACOBIAN_EPS
    tau_scale: float = DEFAULT_ROUTER_JACOBIAN_TAU_SCALE
    gate: float = DEFAULT_ROUTER_JACOBIAN_GATE
    weight: float = DEFAULT_ROUTER_JACOBIAN_WEIGHT

    @property
    def enabled(self) -> bool:
        return int(self.r) > 0

    def tau_mode_cli_str(self) -> str:
        if self.tau_mode == "fixed" and self.tau_fixed is not None:
            return f"{self.tau_fixed:g}"
        return str(self.tau_mode)

    def to_dict(self) -> dict[str, Any]:
        return {
            "r": int(self.r),
            "tau_mode": str(self.tau_mode),
            "tau_fixed": (None if self.tau_fixed is None else float(self.tau_fixed)),
            "eps": float(self.eps),
            "tau_scale": float(self.tau_scale),
            "gate": float(self.gate),
            "weight": float(self.weight),
        }

    @classmethod
    def from_args(
        cls,
        *,
        r: int = DEFAULT_ROUTER_JACOBIAN_R,
        tau_mode: Any = DEFAULT_ROUTER_JACOBIAN_TAU_MODE,
        eps: float = DEFAULT_ROUTER_JACOBIAN_EPS,
        tau_scale: float = DEFAULT_ROUTER_JACOBIAN_TAU_SCALE,
        gate: float = DEFAULT_ROUTER_JACOBIAN_GATE,
        weight: float = DEFAULT_ROUTER_JACOBIAN_WEIGHT,
    ) -> "RouterJacobianConfig":
        if isinstance(r, bool) or not isinstance(r, int) or int(r) < 0:
            raise FisherSensitivityError(f"--router-jacobian-r must be a non-negative integer, got {r!r}")
        mode, fixed_val = parse_tau_mode(tau_mode)
        for name, val, allow_zero in (
            ("--router-jacobian-eps", eps, False),
            ("--router-jacobian-tau-scale", tau_scale, False),
            ("--router-jacobian-gate", gate, True),
            ("--router-jacobian-weight", weight, True),
        ):
            if isinstance(val, bool):
                raise FisherSensitivityError(f"{name} must be a finite number, got {val!r}")
            fv = float(val)
            if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
                bound = ">= 0" if allow_zero else "> 0"
                raise FisherSensitivityError(f"{name} must be finite and {bound}, got {val!r}")
        return cls(
            r=int(r),
            tau_mode=mode,
            tau_fixed=fixed_val,
            eps=float(eps),
            tau_scale=float(tau_scale),
            gate=float(gate),
            weight=float(weight),
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RouterJacobianConfig":
        return cls(
            r=int(d["r"]),
            tau_mode=str(d.get("tau_mode", DEFAULT_ROUTER_JACOBIAN_TAU_MODE)),
            tau_fixed=(None if d.get("tau_fixed") is None else float(d["tau_fixed"])),
            eps=float(d.get("eps", DEFAULT_ROUTER_JACOBIAN_EPS)),
            tau_scale=float(d.get("tau_scale", DEFAULT_ROUTER_JACOBIAN_TAU_SCALE)),
            gate=float(d.get("gate", DEFAULT_ROUTER_JACOBIAN_GATE)),
            weight=float(d.get("weight", DEFAULT_ROUTER_JACOBIAN_WEIGHT)),
        )


def add_router_jacobian_cli_args(p: Any, *, suppress_help: bool = False) -> None:
    """Register boundary-band router-Jacobian CLI flags on an ArgumentParser or argument group."""
    import argparse

    H = (lambda _s: argparse.SUPPRESS) if suppress_help else (lambda s: s)
    p.add_argument(
        "--router-jacobian-r", type=int, default=DEFAULT_ROUTER_JACOBIAN_R, metavar="R",
        help=H("Boundary-band smooth top-r-of-2r router Jacobian VJP half-width (0=off, 2=enabled)"),
    )
    p.add_argument(
        "--router-jacobian-tau-mode", default=DEFAULT_ROUTER_JACOBIAN_TAU_MODE, metavar="MODE",
        help=H("Router Jacobian temperature mode: 'auto' (per-token physics), 'std_choice', or fixed positive float"),
    )
    p.add_argument(
        "--router-jacobian-eps", type=float, default=DEFAULT_ROUTER_JACOBIAN_EPS, metavar="EPS",
        help=H("Dimensionless relative hidden-state perturbation ||dH||/||H|| for auto tau(t) (default 0.04)"),
    )
    p.add_argument(
        "--router-jacobian-tau-scale", type=float, default=DEFAULT_ROUTER_JACOBIAN_TAU_SCALE, metavar="SCALE",
        help=H("Multiplier on per-token std(choice) when --router-jacobian-tau-mode=std_choice (default 0.05)"),
    )
    p.add_argument(
        "--router-jacobian-gate", type=float, default=DEFAULT_ROUTER_JACOBIAN_GATE, metavar="G",
        help=H("Margin-gating cutoff in units of tau(t) (0=no gating, default 4.0)"),
    )
    p.add_argument(
        "--router-jacobian-weight", type=float, default=DEFAULT_ROUTER_JACOBIAN_WEIGHT, metavar="W",
        help=H("Multiplicative scale on additive router Jacobian VJP (default 1.0)"),
    )


def router_jacobian_cli_argv(cfg: RouterJacobianConfig | None) -> list[str]:
    """Serialize non-default router-Jacobian flags into CLI argv (empty list when disabled)."""
    if cfg is None or not cfg.enabled:
        return []
    av = ["--router-jacobian-r", str(int(cfg.r))]
    if cfg.tau_mode != DEFAULT_ROUTER_JACOBIAN_TAU_MODE or cfg.tau_fixed is not None:
        av += ["--router-jacobian-tau-mode", cfg.tau_mode_cli_str()]
    if cfg.eps != DEFAULT_ROUTER_JACOBIAN_EPS:
        av += ["--router-jacobian-eps", f"{cfg.eps:g}"]
    if cfg.tau_scale != DEFAULT_ROUTER_JACOBIAN_TAU_SCALE:
        av += ["--router-jacobian-tau-scale", f"{cfg.tau_scale:g}"]
    if cfg.gate != DEFAULT_ROUTER_JACOBIAN_GATE:
        av += ["--router-jacobian-gate", f"{cfg.gate:g}"]
    if cfg.weight != DEFAULT_ROUTER_JACOBIAN_WEIGHT:
        av += ["--router-jacobian-weight", f"{cfg.weight:g}"]
    return av


def router_jacobian_argv_from_namespace(a: Any, *, error_cls: type[Exception] = FisherSensitivityError) -> list[str]:
    """Validate and build CLI argv for ``--router-jacobian-*`` flags on an argparse Namespace."""
    try:
        cfg = RouterJacobianConfig.from_args(
            r=getattr(a, "router_jacobian_r", DEFAULT_ROUTER_JACOBIAN_R),
            tau_mode=getattr(a, "router_jacobian_tau_mode", DEFAULT_ROUTER_JACOBIAN_TAU_MODE),
            eps=getattr(a, "router_jacobian_eps", DEFAULT_ROUTER_JACOBIAN_EPS),
            tau_scale=getattr(a, "router_jacobian_tau_scale", DEFAULT_ROUTER_JACOBIAN_TAU_SCALE),
            gate=getattr(a, "router_jacobian_gate", DEFAULT_ROUTER_JACOBIAN_GATE),
            weight=getattr(a, "router_jacobian_weight", DEFAULT_ROUTER_JACOBIAN_WEIGHT),
        )
    except FisherSensitivityError as exc:
        raise error_cls(str(exc)) from None
    return router_jacobian_cli_argv(cfg)


# ---------------------------------------------------------------------------------------------------- Router spec extraction
@dataclass
class RouterChoiceSpec:
    """Per-call choice-space scores, routing scores, and exact derivative contract for a router."""

    choice_raw: torch.Tensor              # [T, E] FP32 unmasked choice scores
    choice_sel: torch.Tensor              # [T, E] FP32 selection scores (with group mask if n_group > 1)
    scores: torch.Tensor                  # [T, E] FP32 post-activation routing scores
    space: str                            # human-readable selection space label
    top_k: int
    n_experts: int
    n_eligible: int                       # <= E when n_group > 1
    norm_topk_prob: bool
    norm_eps: float
    routed_scaling_factor: float | torch.Tensor  # scalar float or [E] FP32 tensor (split dual-sigmoid)
    dchoice_dlogits_kind: str             # "identity" | "sigmoid" | "sqrtsoftplus" | "softmax"
    input_grad_scale: float = 1.0         # e.g. 1/gate_temp or output_multiplier for telemetry
    skip_reason: str | None = None


def _resolve_router_contract(rtr_mod: Any) -> tuple[str | None, dict[str, Any]]:
    """Resolve generic registered router name and declarative choice contract without family branching."""
    from fitq.convert.families.registry import ROUTER_CONTRACTS, ROUTER_FUNCTIONS

    fwd = getattr(rtr_mod, "forward", None)
    fn = getattr(fwd, "__func__", fwd)
    reg_name: str | None = None
    for name, reg_fn in ROUTER_FUNCTIONS.items():
        if fn is reg_fn:
            reg_name = name
            break
    contract: dict[str, Any] = {}
    if reg_name is not None and reg_name in ROUTER_CONTRACTS:
        contract = dict(ROUTER_CONTRACTS[reg_name])
    fn_c = getattr(fn, "_router_choice_contract", None)
    if isinstance(fn_c, dict):
        contract = {**contract, **fn_c}
    mod_c = getattr(rtr_mod, "_router_choice_contract", None)
    if isinstance(mod_c, dict):
        contract = {**contract, **mod_c}
    return reg_name, contract


def _is_split_dual_sigmoid(rtr_mod: Any, contract: dict[str, Any]) -> bool:
    return (
        contract.get("kind") == "split_dual_sigmoid"
        or (
            isinstance(getattr(rtr_mod, "weight_1", None), torch.Tensor)
            and isinstance(getattr(rtr_mod, "routed_scaling_factor_param", None), torch.Tensor)
        )
    )


def _lookup_bias_tensor(rtr_mod: Any, contract: dict[str, Any]) -> torch.Tensor | None:
    attr = contract.get("bias_attr")
    if isinstance(attr, str) and attr:
        val = getattr(rtr_mod, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    for name in ("e_score_correction_bias", "router_biases"):
        val = getattr(rtr_mod, name, None)
        if isinstance(val, torch.Tensor):
            return val
    return None


def _is_softmax_callable(fn: Any) -> bool:
    """Detect softmax callables safely (plain functions, ``functools.partial``, ``nn.Softmax``, etc.)."""
    seen: set[int] = set()
    cur = fn
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = getattr(cur, "__name__", None)
        if isinstance(name, str) and "softmax" in name.lower():
            return True
        cls_name = type(cur).__name__
        if isinstance(cls_name, str) and "softmax" in cls_name.lower():
            return True
        inner = getattr(cur, "func", None)
        if inner is None:
            break
        cur = inner
    return False


def _apply_group_mask(
    choice_raw: torch.Tensor,
    n_group: int,
    topk_group: int,
) -> tuple[torch.Tensor, int]:
    from fitq.convert.families._common import topk_lowest

    E = int(choice_raw.shape[-1])
    if n_group <= 1 or topk_group >= n_group or (E % n_group) != 0:
        return choice_raw, E
    grp_sz = E // n_group
    g = choice_raw.view(choice_raw.shape[0], n_group, grp_sz)
    k_g = min(2, grp_sz)
    keep = topk_lowest(g.topk(k_g, dim=-1)[0].sum(-1), topk_group)[1]
    gm = torch.zeros(g.shape[:2], dtype=torch.bool, device=g.device).scatter_(1, keep, True)
    choice_sel = choice_raw.masked_fill(~gm.repeat_interleave(grp_sz, dim=1), float("-inf"))
    return choice_sel, int(topk_group) * grp_sz


def extract_router_choice_spec(
    rtr_mod: Any,
    out0_2d: torch.Tensor,
    *,
    extra_args: tuple[Any, ...] = (),
    top_k_hint: int | None = None,
) -> RouterChoiceSpec:
    """Extract exact choice scores, routing weights contract, and ``d(choice)/d(out[0])`` for any MoE router."""
    logits = out0_2d.float()
    E = int(logits.shape[-1])
    dev = logits.device
    reg_name, contract = _resolve_router_contract(rtr_mod)
    kind = str(contract.get("kind") or "")

    k = int(
        getattr(rtr_mod, "top_k", 0)
        or getattr(rtr_mod, "num_experts_per_tok", 0)
        or (top_k_hint or 0)
    )
    if getattr(rtr_mod, "tid2eid", None) is not None:
        return RouterChoiceSpec(
            choice_raw=logits, choice_sel=logits, scores=logits,
            space="hash_routed", top_k=k, n_experts=E, n_eligible=E,
            norm_topk_prob=True, norm_eps=1e-20, routed_scaling_factor=1.0,
            dchoice_dlogits_kind="identity", skip_reason="hash_routed",
        )

    # 1. Dual split-sigmoid router: out[0] is already `scores = sigmoid(x@W^T) + sigmoid(x@W_1^T)`
    if _is_split_dual_sigmoid(rtr_mod, contract):
        corr = extra_args[0] if (extra_args and torch.is_tensor(extra_args[0])) else None
        choice_raw = logits + corr.detach().float().to(dev) if corr is not None else logits
        scale_p = getattr(rtr_mod, "routed_scaling_factor_param", None)
        scale_val: float | torch.Tensor = (
            scale_p.detach().float().to(dev) if isinstance(scale_p, torch.Tensor) else 1.0
        )
        return RouterChoiceSpec(
            choice_raw=choice_raw, choice_sel=choice_raw, scores=logits,
            space="split_dual_sigmoid", top_k=k, n_experts=E, n_eligible=E,
            norm_topk_prob=True, norm_eps=1e-20, routed_scaling_factor=scale_val,
            dchoice_dlogits_kind="identity",
        )

    # 2. Logit-space bias selection with sigmoid routing weights
    if kind == "sigmoid_logit_bias" or reg_name == "sigmoid_bias_topk":
        bias_t = _lookup_bias_tensor(rtr_mod, contract)
        scores = logits.sigmoid()
        choice_raw = logits + bias_t.detach().float().to(dev) if bias_t is not None else logits
        norm_p = bool(contract["norm_topk_prob"]) if "norm_topk_prob" in contract else bool(getattr(rtr_mod, "norm_topk_prob", False))
        default_scale = 1.0 if reg_name == "sigmoid_bias_topk" else getattr(rtr_mod, "routed_scaling_factor", 1.0)
        scale = float(contract.get("router_scale_override", default_scale))
        return RouterChoiceSpec(
            choice_raw=choice_raw, choice_sel=choice_raw, scores=scores,
            space="logit_bias", top_k=k, n_experts=E, n_eligible=E,
            norm_topk_prob=norm_p, norm_eps=1e-20, routed_scaling_factor=scale,
            dchoice_dlogits_kind="identity",
        )

    # 3. Configurable score_func (sqrtsoftplus / sigmoid / softmax) + optional additive bias
    if kind == "score_func_bias" or hasattr(rtr_mod, "score_func"):
        sf = str(getattr(rtr_mod, "score_func", contract.get("default_score_func", "sqrtsoftplus"))).lower()
        if sf == "softmax":
            scores = logits.softmax(dim=-1)
            dkind = "softmax"
        elif sf == "sigmoid":
            scores = logits.sigmoid()
            dkind = "sigmoid"
        else:
            scores = F.softplus(logits).sqrt()
            dkind = "sqrtsoftplus"
        b = getattr(rtr_mod, "bias", None)
        if isinstance(b, torch.Tensor):
            choice_raw = scores + b.detach().float().to(dev)
            space = f"{sf}_score_bias"
        else:
            if sf == "softmax":
                choice_raw = logits
                dkind = "identity"
                space = "softmax_logit"
            else:
                choice_raw = scores
                space = sf
        norm_cfg = bool(contract["norm_topk_prob"]) if "norm_topk_prob" in contract else bool(getattr(rtr_mod, "norm_topk_prob", True))
        norm_p = norm_cfg and (k > 1 or bool(contract.get("norm_when_k1", False)))
        scale = float(getattr(rtr_mod, "route_scale", getattr(rtr_mod, "routed_scaling_factor", 1.0)))
        gt = float(getattr(rtr_mod, "gate_temp", 1.0) or 1.0)
        return RouterChoiceSpec(
            choice_raw=choice_raw, choice_sel=choice_raw, scores=scores,
            space=space, top_k=k, n_experts=E, n_eligible=E,
            norm_topk_prob=norm_p, norm_eps=1e-20, routed_scaling_factor=scale,
            dchoice_dlogits_kind=dkind, input_grad_scale=(1.0 / gt),
        )

    # 4. Custom score_fn callable + optional correction bias
    if kind == "score_fn_bias" or reg_name == "sigmoid_score_bias_topk_scaled" or hasattr(rtr_mod, "score_fn"):
        score_fn = getattr(rtr_mod, "score_fn", torch.sigmoid)
        scores = score_fn(logits).float()
        bias_t = _lookup_bias_tensor(rtr_mod, contract)
        choice_raw = scores + bias_t.detach().float().to(dev) if bias_t is not None else scores
        dkind = "softmax" if _is_softmax_callable(score_fn) else "sigmoid"
        scale = float(getattr(rtr_mod, "routed_scaling_factor", 1.0))
        return RouterChoiceSpec(
            choice_raw=choice_raw, choice_sel=choice_raw, scores=scores,
            space=f"{dkind}_score_bias" if bias_t is not None else dkind,
            top_k=k, n_experts=E, n_eligible=E,
            norm_topk_prob=True, norm_eps=1e-20, routed_scaling_factor=scale,
            dchoice_dlogits_kind=dkind,
        )

    # 5. Sigmoid score-space + correction bias (with optional group mask, output_multiplier, norm_eps)
    bias_t = _lookup_bias_tensor(rtr_mod, contract)
    if kind == "sigmoid_score_bias" or reg_name == "sigmoid_bias_group_topk_scaled" or bias_t is not None:
        scores = logits.sigmoid()
        choice_raw = scores + bias_t.detach().float().to(dev) if bias_t is not None else scores
        n_grp = int(getattr(rtr_mod, "num_group", getattr(rtr_mod, "n_group", 1)) or 1)
        topk_grp = int(getattr(rtr_mod, "topk_group", 1) or 1)
        choice_sel, n_elig = _apply_group_mask(choice_raw, n_grp, topk_grp)
        norm_p = bool(contract["norm_topk_prob"]) if "norm_topk_prob" in contract else bool(getattr(rtr_mod, "norm_topk_prob", True))
        scale = float(contract.get("router_scale_override", getattr(rtr_mod, "routed_scaling_factor", 1.0)))
        eps_n = max(float(getattr(rtr_mod, "norm_topk_prob_eps", 1e-20)), 1e-20)
        out_mul = float(getattr(rtr_mod, "output_multiplier", 1.0))
        return RouterChoiceSpec(
            choice_raw=choice_raw, choice_sel=choice_sel, scores=scores,
            space="sigmoid_score_bias", top_k=k, n_experts=E, n_eligible=n_elig,
            norm_topk_prob=norm_p, norm_eps=eps_n, routed_scaling_factor=scale,
            dchoice_dlogits_kind="sigmoid", input_grad_scale=out_mul,
        )

    # 6. Softmax routers: selection is monotone in raw logits -> exact logit-space selection with d(choice)/dz = 1.0.
    scores = logits.softmax(dim=-1)
    if "norm_topk_prob" in contract:
        norm_p = bool(contract["norm_topk_prob"])
    elif reg_name == "softmax_topk":
        norm_p = bool(getattr(rtr_mod, "norm_topk_prob", False))
    elif reg_name in ("softmax_topk_renorm", "softmax_topk_renorm_f32"):
        norm_p = True
    else:
        norm_p = bool(getattr(rtr_mod, "norm_topk_prob", True))
    default_scale = (
        1.0
        if reg_name in ("softmax_topk", "softmax_topk_renorm", "softmax_topk_renorm_f32")
        else getattr(rtr_mod, "routed_scaling_factor", 1.0)
    )
    scale = float(contract.get("router_scale_override", default_scale))
    return RouterChoiceSpec(
        choice_raw=logits, choice_sel=logits, scores=scores,
        space="softmax_logit", top_k=k, n_experts=E, n_eligible=E,
        norm_topk_prob=norm_p, norm_eps=1e-20, routed_scaling_factor=scale,
        dchoice_dlogits_kind="identity",
    )


def compute_router_w_gate_rms(rtr_mod: Any, *, input_grad_scale: float = 1.0) -> float:
    """Compute ``sqrt(mean_j ||W_gate[j]||_2^2) * input_grad_scale`` from router weight parameters."""
    w = getattr(rtr_mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim < 2 or w.shape[0] == 0:
        return 1.0
    row_sq = w.detach().float().square().sum(dim=-1)
    _, contract = _resolve_router_contract(rtr_mod)
    w1 = getattr(rtr_mod, "weight_1", None)
    if _is_split_dual_sigmoid(rtr_mod, contract) and isinstance(w1, torch.Tensor) and w1.shape == w.shape:
        row_sq = row_sq + w1.detach().float().square().sum(dim=-1)
    return float(math.sqrt(max(0.0, float(row_sq.mean(dtype=torch.float64).item())))) * abs(float(input_grad_scale))


def _band_dchoice_dz_rms_per_token(
    spec: RouterChoiceSpec,
    logits_2d: torch.Tensor,
    band_idx: torch.Tensor,
    *,
    rtr_mod: Any = None,
    x_rtr_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return per-token ``rms_{j in B_r}(|d(choice_j)/d(z_j)|)`` (shape ``[T]`` FP32, floored at ``1e-4``)."""
    T = int(band_idx.shape[0])
    dev = band_idx.device
    if spec.space == "split_dual_sigmoid" and rtr_mod is not None and x_rtr_2d is not None:
        w0 = rtr_mod.weight.detach().float().to(dev)
        w1 = rtr_mod.weight_1.detach().float().to(dev)
        s0 = F.linear(x_rtr_2d.float(), w0).sigmoid().gather(1, band_idx)
        s1 = F.linear(x_rtr_2d.float(), w1).sigmoid().gather(1, band_idx)
        d0 = s0 * (1.0 - s0)
        d1 = s1 * (1.0 - s1)
        rms = (0.5 * (d0.square() + d1.square())).mean(dim=-1).sqrt()
        return rms.clamp_min(_DCHOICE_DZ_FLOOR)
    if spec.dchoice_dlogits_kind == "identity":
        return torch.ones((T,), dtype=torch.float32, device=dev)
    if spec.dchoice_dlogits_kind == "sigmoid":
        s_b = spec.scores.gather(1, band_idx).float()
        dc = s_b * (1.0 - s_b)
        return dc.square().mean(dim=-1).sqrt().clamp_min(_DCHOICE_DZ_FLOOR)
    if spec.dchoice_dlogits_kind == "sqrtsoftplus":
        z_b = logits_2d.gather(1, band_idx).float()
        s_b = spec.scores.gather(1, band_idx).float()
        dc = torch.sigmoid(z_b) / (2.0 * s_b.clamp_min(1e-12))
        return dc.square().mean(dim=-1).sqrt().clamp_min(_DCHOICE_DZ_FLOOR)
    # Softmax-space choice with additive bias: diagonal Jacobian entry p_j * (1 - p_j)
    p_b = spec.scores.gather(1, band_idx).float()
    dc = p_b * (1.0 - p_b)
    return dc.square().mean(dim=-1).sqrt().clamp_min(_DCHOICE_DZ_FLOOR)


# ---------------------------------------------------------------------------------------------------- Smooth top-r-of-2r math
def solve_smooth_topr_theta(
    c_band: torch.Tensor,
    tau: torch.Tensor,
    r_eff: int,
    *,
    n_iters: int = 32,
) -> torch.Tensor:
    """Solve ``sum_{j=0}^{2r-1} sigmoid((c_j - theta) / tau) = r`` in FP64 (exact for ``r=1``).

    ``c_band`` has shape ``[N, 2*r_eff]`` and ``tau`` has shape ``[N, 1]`` (> 0).
    Centers ``c_band`` around its bracket midpoint before safeguarded Newton-Raphson in FP64
    and freezes converged rows (``|f| <= 1e-14``) so an exact root never bounces back to the
    bracket midpoint. Guarantees exact shift invariance ``c + a -> theta + a`` and ``|f| < 1e-12``.
    """
    if r_eff <= 1:
        return 0.5 * (c_band[:, 0:1].to(torch.float64) + c_band[:, 1:2].to(torch.float64))
    c64 = c_band.to(torch.float64)
    t64 = tau.to(torch.float64).clamp_min(1e-12)
    c_min = c64.amin(dim=-1, keepdim=True)
    c_max = c64.amax(dim=-1, keepdim=True)
    c_mid = 0.5 * (c_min + c_max)
    c_rel = c64 - c_mid
    lo = c_min - c_mid
    hi = c_max - c_mid
    theta = (0.5 * (c_rel[:, r_eff - 1 : r_eff] + c_rel[:, r_eff : r_eff + 1])).clamp(min=lo, max=hi)
    target = float(r_eff)
    for _ in range(int(n_iters)):
        p = torch.sigmoid((c_rel - theta) / t64)
        f = p.sum(dim=-1, keepdim=True) - target
        lo = torch.where(f > 0.0, theta, lo)
        hi = torch.where(f < 0.0, theta, hi)
        df_neg = (p * (1.0 - p)).sum(dim=-1, keepdim=True) / t64
        cand = theta + f / df_neg.clamp_min(1e-30)
        converged = (f.abs() <= 1e-14) | ((df_neg > 1e-18) & (cand == theta))
        use_newton = (df_neg > 1e-18) & (cand > lo) & (cand < hi)
        nxt = torch.where(use_newton, cand, 0.5 * (lo + hi))
        theta = torch.where(converged, theta, nxt)
    return c_mid + theta


def _eval_band_experts_nograd(
    ex_mod: nn.Module,
    xh_act: torch.Tensor,
    band_idx: torch.Tensor,
    *,
    chunk_size: int = 48,
) -> torch.Tensor:
    """Evaluate unweighted boundary-band experts ``E_j(x_h)`` -> ``[T_act, B_band, D_out]`` FP32.

    Deterministic under ``torch.use_deterministic_algorithms(True, warn_only=False)`` on both
    CUDA and CPU (uses ``torch.sort`` + ``torch.searchsorted`` instead of ``torch.bincount``),
    and streams only active experts in bounded chunks when weights are CPU-offloaded.
    """
    from fitq.convert.expert_upload import expert_to_device
    from fitq.convert.families._common import _can_use_grouped_mm
    from fitq.convert.runner import apply_expert_gate

    with torch.no_grad():
        T_act, B_band = int(band_idx.shape[0]), int(band_idx.shape[1])
        W_gu = ex_mod.gate_up_proj.data
        W_dn = ex_mod.down_proj.data
        E = int(W_gu.shape[0])
        D_out = int(W_dn.shape[1])
        inter_dim = int(W_dn.shape[2])
        dev = xh_act.device
        if T_act == 0 or B_band == 0:
            return torch.empty((T_act, B_band, D_out), dtype=torch.float32, device=dev)

        post_expert_fn = getattr(ex_mod, "post_expert_norm", None)
        flat_e = band_idx.reshape(-1).long()
        flat_e_sorted, order = torch.sort(flat_e, stable=True)
        edges = torch.arange(E + 1, device=dev, dtype=flat_e_sorted.dtype)
        offs_all = torch.searchsorted(flat_e_sorted, edges)
        offs_cpu = [int(v) for v in offs_all.detach().cpu().tolist()]
        tok_sorted = order // B_band

        use_gmm = bool(
            xh_act.is_cuda
            and post_expert_fn is None
            and _can_use_grouped_mm(ex_mod, xh_act, allow_grad=False)
        )
        out_sorted = torch.empty((T_act * B_band, D_out), dtype=torch.float32, device=dev)
        same_dev = (W_gu.device == dev and W_dn.device == dev)

        if same_dev:
            if use_gmm and (T_act * B_band) <= 65536:
                offs = offs_all[1:].to(torch.int32)
                x_ord = xh_act.index_select(0, tok_sorted)
                gu = F.grouped_mm(x_ord, W_gu.transpose(-2, -1), offs=offs)
                h = apply_expert_gate(ex_mod, gu, inter_dim)
                y = F.grouped_mm(h, W_dn.transpose(-2, -1), offs=offs)
                out_sorted.copy_(y.float())
                del x_ord, gu, h, y
            elif use_gmm:
                step = max(1, int(chunk_size))
                for e0 in range(0, E, step):
                    e1 = min(E, e0 + step)
                    s0, s1 = offs_cpu[e0], offs_cpu[e1]
                    if s0 == s1:
                        continue
                    offs_c = (offs_all[e0 + 1 : e1 + 1] - s0).to(torch.int32)
                    x_c = xh_act.index_select(0, tok_sorted[s0:s1])
                    gu = F.grouped_mm(x_c, W_gu[e0:e1].transpose(-2, -1), offs=offs_c)
                    h = apply_expert_gate(ex_mod, gu, inter_dim)
                    y = F.grouped_mm(h, W_dn[e0:e1].transpose(-2, -1), offs=offs_c)
                    out_sorted[s0:s1].copy_(y.float())
                    del x_c, gu, h, y
            else:
                for e_i in range(E):
                    s0, s1 = offs_cpu[e_i], offs_cpu[e_i + 1]
                    if s0 == s1:
                        continue
                    xe = xh_act.index_select(0, tok_sorted[s0:s1])
                    w_gu_e = W_gu[e_i] if W_gu.dtype == xe.dtype else W_gu[e_i].to(xe.dtype)
                    w_dn_e = W_dn[e_i] if W_dn.dtype == xe.dtype else W_dn[e_i].to(xe.dtype)
                    h_e = apply_expert_gate(ex_mod, F.linear(xe, w_gu_e), inter_dim)
                    y_e = F.linear(h_e, w_dn_e)
                    if post_expert_fn is not None:
                        y_e = post_expert_fn(y_e, e_i)
                    out_sorted[s0:s1].copy_(y_e.float())
        else:
            # CPU-offloaded experts: stream only active expert indices in bounded chunks.
            active_es = [e for e in range(E) if offs_cpu[e] < offs_cpu[e + 1]]
            step = max(1, int(chunk_size))
            for a0 in range(0, len(active_es), step):
                chunk_es = active_es[a0 : a0 + step]
                idx_cpu = torch.tensor(chunk_es, dtype=torch.long)
                w_gu_c = expert_to_device(W_gu.index_select(0, idx_cpu), dev, non_blocking=False)
                w_dn_c = expert_to_device(W_dn.index_select(0, idx_cpu), dev, non_blocking=False)
                if w_gu_c.dtype != xh_act.dtype:
                    w_gu_c = w_gu_c.to(xh_act.dtype)
                if w_dn_c.dtype != xh_act.dtype:
                    w_dn_c = w_dn_c.to(xh_act.dtype)
                if use_gmm and len(chunk_es) > 1:
                    tok_parts = [tok_sorted[offs_cpu[e] : offs_cpu[e + 1]] for e in chunk_es]
                    cnts = [offs_cpu[e + 1] - offs_cpu[e] for e in chunk_es]
                    tok_c = torch.cat(tok_parts, dim=0)
                    offs_c = torch.tensor(cnts, dtype=torch.int32, device=dev).cumsum(0).to(torch.int32)
                    x_c = xh_act.index_select(0, tok_c)
                    gu = F.grouped_mm(x_c, w_gu_c.transpose(-2, -1), offs=offs_c)
                    h = apply_expert_gate(ex_mod, gu, inter_dim)
                    y = F.grouped_mm(h, w_dn_c.transpose(-2, -1), offs=offs_c).float()
                    pos = 0
                    for e_i, c_i in zip(chunk_es, cnts):
                        out_sorted[offs_cpu[e_i] : offs_cpu[e_i + 1]].copy_(y[pos : pos + c_i])
                        pos += c_i
                    del tok_c, offs_c, x_c, gu, h, y
                else:
                    for loc_i, e_i in enumerate(chunk_es):
                        s0, s1 = offs_cpu[e_i], offs_cpu[e_i + 1]
                        xe = xh_act.index_select(0, tok_sorted[s0:s1])
                        h_e = apply_expert_gate(ex_mod, F.linear(xe, w_gu_c[loc_i]), inter_dim)
                        y_e = F.linear(h_e, w_dn_c[loc_i])
                        if post_expert_fn is not None:
                            y_e = post_expert_fn(y_e, e_i)
                        out_sorted[s0:s1].copy_(y_e.float())
                del w_gu_c, w_dn_c

        inv_order = torch.argsort(order)
        return out_sorted.index_select(0, inv_order).view(T_act, B_band, D_out)


# ---------------------------------------------------------------------------------------------------- Per-layer telemetry
class LayerRouterJacobianStats:
    """Strictly associative per-layer telemetry accumulator (exact across chunks and multi-host shards)."""

    def __init__(
        self,
        *,
        selection_space: str = "unknown",
        top_k: int = 0,
        n_experts: int = 0,
        r_eff: int = 0,
        w_gate_rms: float = 0.0,
    ) -> None:
        self.selection_space: str = str(selection_space)
        self.top_k: int = int(top_k)
        self.n_experts: int = int(n_experts)
        self.r_eff: int = int(r_eff)
        self.w_gate_rms: float = float(w_gate_rms)
        self.valid_tokens: int = 0
        self.near_tie_tokens: int = 0
        self.eval_tokens: int = 0
        self.tau_sum: float = 0.0
        self.tau_hist: _LogHist = _LogHist()
        self.h_sq_sum: float = 0.0
        self.dc_sq_sum: float = 0.0
        self.choice_var_sum: float = 0.0
        self.delta_grad_sq_sum: float = 0.0
        self.ref_grad_sq_sum: float = 0.0

    def h_rms(self) -> float:
        return math.sqrt(self.h_sq_sum / float(self.valid_tokens)) if self.valid_tokens > 0 else 0.0

    def dchoice_dz_rms(self) -> float:
        return math.sqrt(self.dc_sq_sum / float(self.valid_tokens)) if self.valid_tokens > 0 else 0.0

    def choice_std(self) -> float:
        return math.sqrt(self.choice_var_sum / float(self.valid_tokens)) if self.valid_tokens > 0 else 0.0

    def tau_mean(self) -> float:
        return (self.tau_sum / float(self.valid_tokens)) if self.valid_tokens > 0 else 0.0

    def tau_median(self) -> float:
        return self.tau_hist.quantile(0.50) if self.valid_tokens > 0 else 0.0

    def merge_inplace(self, other: "LayerRouterJacobianStats") -> None:
        if self.selection_space == "unknown" and other.selection_space != "unknown":
            self.selection_space = other.selection_space
        if self.top_k == 0 and other.top_k > 0:
            self.top_k = other.top_k
        if self.n_experts == 0 and other.n_experts > 0:
            self.n_experts = other.n_experts
        if self.r_eff == 0 and other.r_eff > 0:
            self.r_eff = other.r_eff
        if self.w_gate_rms == 0.0 and other.w_gate_rms > 0.0:
            self.w_gate_rms = other.w_gate_rms
        self.valid_tokens += int(other.valid_tokens)
        self.near_tie_tokens += int(other.near_tie_tokens)
        self.eval_tokens += int(other.eval_tokens)
        self.tau_sum += float(other.tau_sum)
        self.tau_hist.merge_inplace(other.tau_hist)
        self.h_sq_sum += float(other.h_sq_sum)
        self.dc_sq_sum += float(other.dc_sq_sum)
        self.choice_var_sum += float(other.choice_var_sum)
        self.delta_grad_sq_sum += float(other.delta_grad_sq_sum)
        self.ref_grad_sq_sum += float(other.ref_grad_sq_sum)

    def summarize(self) -> dict[str, Any]:
        n_v = int(self.valid_tokens)
        act_frac = (float(self.near_tie_tokens) / float(n_v)) if n_v > 0 else 0.0
        ratio = math.sqrt(self.delta_grad_sq_sum / self.ref_grad_sq_sum) if self.ref_grad_sq_sum > 0.0 else 0.0
        d_rms = math.sqrt(self.delta_grad_sq_sum / float(n_v)) if n_v > 0 else 0.0
        r_rms = math.sqrt(self.ref_grad_sq_sum / float(n_v)) if n_v > 0 else 0.0
        t_mean = self.tau_mean()
        t_med = self.tau_median()
        return {
            "selection_space": self.selection_space,
            "top_k": int(self.top_k),
            "n_experts": int(self.n_experts),
            "r_eff": int(self.r_eff),
            "tau": round(float(t_mean), 10),
            "tau_mean": round(float(t_mean), 10),
            "tau_median": round(float(t_med), 10),
            "h_rms": round(float(self.h_rms()), 8),
            "w_gate_rms": round(float(self.w_gate_rms), 8),
            "dchoice_dz_rms": round(float(self.dchoice_dz_rms()), 8),
            "choice_std": round(float(self.choice_std()), 10),
            "valid_tokens": n_v,
            "near_tie_tokens": int(self.near_tie_tokens),
            "eval_tokens": int(self.eval_tokens),
            "active_frac": round(act_frac, 8),
            "mean_delta_grad_ratio": round(ratio, 8),
            "delta_grad_rms": round(d_rms, 8),
            "ref_grad_rms": round(r_rms, 8),
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "selection_space": self.selection_space,
            "top_k": int(self.top_k),
            "n_experts": int(self.n_experts),
            "r_eff": int(self.r_eff),
            "w_gate_rms": float(self.w_gate_rms),
            "valid_tokens": int(self.valid_tokens),
            "near_tie_tokens": int(self.near_tie_tokens),
            "eval_tokens": int(self.eval_tokens),
            "tau_sum": float(self.tau_sum),
            "tau_hist": self.tau_hist.to_sparse(),
            "h_sq_sum": float(self.h_sq_sum),
            "dc_sq_sum": float(self.dc_sq_sum),
            "choice_var_sum": float(self.choice_var_sum),
            "delta_grad_sq_sum": float(self.delta_grad_sq_sum),
            "ref_grad_sq_sum": float(self.ref_grad_sq_sum),
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "LayerRouterJacobianStats":
        obj = cls(
            selection_space=str(d.get("selection_space", "unknown")),
            top_k=int(d.get("top_k", 0)),
            n_experts=int(d.get("n_experts", 0)),
            r_eff=int(d.get("r_eff", 0)),
            w_gate_rms=float(d.get("w_gate_rms", 0.0)),
        )
        obj.valid_tokens = int(d.get("valid_tokens", 0))
        obj.near_tie_tokens = int(d.get("near_tie_tokens", 0))
        obj.eval_tokens = int(d.get("eval_tokens", 0))
        obj.tau_sum = float(d.get("tau_sum", 0.0))
        if isinstance(d.get("tau_hist"), list):
            obj.tau_hist = _LogHist.from_sparse(d["tau_hist"])
        obj.h_sq_sum = float(d.get("h_sq_sum", 0.0))
        obj.dc_sq_sum = float(d.get("dc_sq_sum", 0.0))
        obj.choice_var_sum = float(d.get("choice_var_sum", 0.0))
        obj.delta_grad_sq_sum = float(d.get("delta_grad_sq_sum", 0.0))
        obj.ref_grad_sq_sum = float(d.get("ref_grad_sq_sum", 0.0))
        return obj


# ---------------------------------------------------------------------------------------------------- Collector & VJP Engine
def attach_router_capture_hook(
    rtr_mod: Any,
    capture: list[tuple[torch.Tensor, torch.Tensor | None, tuple[Any, ...]]],
) -> Any:
    """Register a forward hook on ``rtr_mod`` to capture live logits, detached router input, and extra args."""
    def _rj_rtr_fh(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> None:
        if isinstance(out, tuple) and len(out) >= 2 and torch.is_tensor(out[0]):
            x_in_r = args[0].detach() if (args and torch.is_tensor(args[0])) else (
                kwargs["hidden_states"].detach() if torch.is_tensor(kwargs.get("hidden_states")) else None
            )
            extra_r = args[1:] if len(args) > 1 else ()
            if not extra_r and torch.is_tensor(kwargs.get("correction")):
                extra_r = (kwargs["correction"],)
            capture.append((out[0], x_in_r, extra_r))
    return rtr_mod.register_forward_hook(_rj_rtr_fh, with_kwargs=True)


class RouterJacobianCollector:
    """Per-token boundary-band router Jacobian VJP engine with exact checkpoint and multi-shard merge."""

    def __init__(self, cfg: RouterJacobianConfig) -> None:
        self.cfg: RouterJacobianConfig = cfg
        self.layers: dict[str, LayerRouterJacobianStats] = {}

    def _get_or_init_layer(
        self,
        ls: str,
        spec: RouterChoiceSpec,
        rtr_mod: Any,
        r_eff: int,
    ) -> LayerRouterJacobianStats:
        acc = self.layers.get(ls)
        if acc is None:
            w_rms = compute_router_w_gate_rms(rtr_mod, input_grad_scale=spec.input_grad_scale)
            acc = LayerRouterJacobianStats(
                selection_space=spec.space,
                top_k=spec.top_k,
                n_experts=spec.n_experts,
                r_eff=r_eff,
                w_gate_rms=w_rms,
            )
            self.layers[ls] = acc
        elif acc.w_gate_rms == 0.0:
            acc.w_gate_rms = compute_router_w_gate_rms(rtr_mod, input_grad_scale=spec.input_grad_scale)
        return acc

    def prepare_microbatch_vjp(
        self,
        *,
        layer_idx: int,
        rtr_mod: Any,
        ex_mod: nn.Module,
        yb: torch.Tensor,
        G_mb: torch.Tensor,
        n_probes: int,
        cur_p_box: list[int],
        rj_rtr_cap: list[tuple[torch.Tensor, torch.Tensor | None, tuple[Any, ...]]],
        rj_ex_out: list[torch.Tensor],
        ex_cap: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        valid_mask: torch.Tensor,
        chunk_size: int = 48,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute pre-probe expert output gradients (with hooks muted) and return ``(logits_live, delta_g_z)``."""
        if not (
            self.cfg.enabled and rtr_mod is not None and rj_rtr_cap and rj_ex_out and ex_cap
            and rj_rtr_cap[0][0].requires_grad and rj_ex_out[0].requires_grad
        ):
            return None, None
        logits_live, x_rtr, extra_args = rj_rtr_cap[0]
        ex_out_live = rj_ex_out[0]
        dev = logits_live.device
        cur_p_box[0] = -1
        g_ex_pre = torch.zeros((n_probes, *ex_out_live.shape), dtype=torch.float32, device=dev)
        for p_idx in range(n_probes):
            (gp_ex,) = torch.autograd.grad(
                yb, (ex_out_live,), grad_outputs=G_mb[p_idx],
                retain_graph=True, allow_unused=True,
            )
            if gp_ex is not None:
                g_ex_pre[p_idx].copy_(gp_ex.detach().float())
            del gp_ex
        delta_z = self.compute_microbatch_vjp(
            layer_idx=layer_idx, rtr_mod=rtr_mod, ex_mod=ex_mod,
            logits_raw=logits_live.detach(), x_rtr=x_rtr,
            xh=ex_cap[0][0], g_ex_pre=g_ex_pre, g_ref_mb=G_mb,
            valid_mask=valid_mask, extra_router_args=extra_args,
            top_k_hint=int(ex_cap[0][1].shape[-1]), chunk_size=chunk_size,
        )
        del g_ex_pre, ex_out_live
        return logits_live, delta_z

    def compute_microbatch_vjp(
        self,
        *,
        layer_idx: int,
        rtr_mod: Any,
        ex_mod: nn.Module,
        logits_raw: torch.Tensor,
        x_rtr: torch.Tensor | None,
        xh: torch.Tensor,
        g_ex_pre: torch.Tensor,
        g_ref_mb: torch.Tensor | None,
        valid_mask: torch.Tensor,
        extra_router_args: tuple[Any, ...] = (),
        top_k_hint: int | None = None,
        chunk_size: int = 48,
    ) -> torch.Tensor | None:
        """Compute ``delta_g_z`` of shape ``[P, *logits_raw.shape]`` for one MoE backward micro-batch.

        Strictly per-token: zero cross-batch, cross-chunk, or cross-shard dependence.
        Returns ``None`` if the layer is skipped (e.g. hash-routed, ``r_eff == 0``, or 0 active tokens).
        """
        if not self.cfg.enabled:
            return None
        from fitq.convert.families._common import topk_lowest

        with torch.no_grad():
            ls = str(int(layer_idx))
            orig_shape = tuple(logits_raw.shape)
            E = int(orig_shape[-1])
            logits_2d = logits_raw.detach().reshape(-1, E).float()
            T = int(logits_2d.shape[0])
            dev = logits_2d.device
            P = int(g_ex_pre.shape[0])

            xh_flat = xh.detach().reshape(-1, int(xh.shape[-1]))
            g_ex_flat = g_ex_pre.detach().reshape(P, -1, int(g_ex_pre.shape[-1]))
            if int(xh_flat.shape[0]) != T or int(g_ex_flat.shape[1]) != T:
                return None

            spec = extract_router_choice_spec(rtr_mod, logits_2d, extra_args=extra_router_args, top_k_hint=top_k_hint)
            if spec.skip_reason is not None:
                return None
            K = spec.top_k
            r_eff = min(int(self.cfg.r), K, spec.n_eligible - K)
            if K <= 0 or r_eff <= 0:
                return None

            vm_flat = valid_mask.reshape(-1).to(device=dev, dtype=torch.bool)
            if int(vm_flat.shape[0]) != T:
                vm_flat = torch.ones((T,), dtype=torch.bool, device=dev)

            acc = self._get_or_init_layer(ls, spec, rtr_mod, r_eff)

            # Top-(K+r) selection in choice space (lowest-index tie-breaking matching pinned routers)
            top_vals, top_idx = topk_lowest(spec.choice_sel, K + r_eff)
            band_idx_all = top_idx[:, K - r_eff : K + r_eff]                    # [T, 2 * r_eff]

            # Per-token h_rms(t) and boundary d(choice)/dz RMS (needed for auto tau(t) and telemetry)
            x_rtr_2d: torch.Tensor | None = None
            if x_rtr is not None and torch.is_tensor(x_rtr):
                xf = x_rtr.detach().reshape(-1, int(x_rtr.shape[-1]))
                if int(xf.shape[0]) == T:
                    x_rtr_2d = xf.float()
            h_rms_t = (
                x_rtr_2d.square().mean(dim=-1).sqrt()
                if x_rtr_2d is not None
                else torch.ones((T,), dtype=torch.float32, device=dev)
            )
            dc_rms_t = _band_dchoice_dz_rms_per_token(
                spec, logits_2d, band_idx_all, rtr_mod=rtr_mod, x_rtr_2d=x_rtr_2d,
            )

            # Per-token temperature tau(t):
            #   - "auto":       max(sqrt(2) * eps * h_rms(t) * w_gate_rms(l) * max(dc_rms(t), 1e-4), 1e-6)
            #   - "std_choice": max(tau_scale * std(choice(t)), 1e-6)
            #   - "fixed":      max(tau_fixed, 1e-6)
            if self.cfg.tau_mode == "auto":
                tau_t = (_SQRT2 * float(self.cfg.eps) * float(acc.w_gate_rms) * h_rms_t * dc_rms_t).clamp_min(_TAU_FLOOR)
            elif self.cfg.tau_mode == "std_choice":
                c_std = spec.choice_raw.std(dim=-1, unbiased=False)
                tau_t = (float(self.cfg.tau_scale) * c_std).clamp_min(_TAU_FLOOR)
            else:
                assert self.cfg.tau_fixed is not None
                tau_t = torch.full((T,), max(float(self.cfg.tau_fixed), _TAU_FLOOR), dtype=torch.float32, device=dev)

            c_star = 0.5 * (top_vals[:, K - 1] + top_vals[:, K])
            half_m = (c_star - top_vals[:, K]).clamp_min(0.0)
            if self.cfg.gate > 0.0:
                near_tie_mask = vm_flat & (half_m <= float(self.cfg.gate) * tau_t)
            else:
                near_tie_mask = vm_flat

            g_ex_nonzero = (g_ex_flat.abs().amax(dim=(0, 2)) > 0.0)
            eval_mask = near_tie_mask & g_ex_nonzero

            n_val = int(vm_flat.sum().item())
            n_tie = int(near_tie_mask.sum().item())
            n_eval = int(eval_mask.sum().item())
            acc.valid_tokens += n_val
            acc.near_tie_tokens += n_tie
            acc.eval_tokens += n_eval
            if n_val > 0:
                tau_val = tau_t[vm_flat]
                acc.tau_sum += float(tau_val.double().sum().item())
                acc.tau_hist.update(tau_val.detach().cpu().numpy().astype(np.float64, copy=False))
                acc.h_sq_sum += float(h_rms_t[vm_flat].double().square().sum().item())
                acc.dc_sq_sum += float(dc_rms_t[vm_flat].double().square().sum().item())
                acc.choice_var_sum += float(spec.choice_raw[vm_flat].double().var(dim=-1, unbiased=False).sum().item())
                if g_ref_mb is not None:
                    d_rtr = int(rtr_mod.weight.shape[1]) if isinstance(getattr(rtr_mod, "weight", None), torch.Tensor) else int(g_ex_flat.shape[-1])
                    g_ref_2d = g_ref_mb.detach().reshape(P, T, -1)[:, vm_flat, :]
                    n_streams = max(1.0, float(g_ref_2d.shape[-1]) / float(max(1, d_rtr)))
                    acc.ref_grad_sq_sum += float(g_ref_2d.double().square().sum().item()) / (float(P) * n_streams)
                else:
                    acc.ref_grad_sq_sum += float(g_ex_flat[:, vm_flat, :].double().square().sum().item()) / float(P)

            if n_eval == 0 or float(self.cfg.weight) == 0.0:
                return None

            act_idx = torch.nonzero(eval_mask, as_tuple=False).squeeze(-1)
            idx_act = top_idx.index_select(0, act_idx)                          # [T_act, K + r_eff]
            band_idx = band_idx_all.index_select(0, act_idx)                    # [T_act, 2 * r_eff]
            c_band = top_vals.index_select(0, act_idx)[:, K - r_eff : K + r_eff].double()
            tau_act = tau_t.index_select(0, act_idx).double().unsqueeze(-1)     # [T_act, 1]

            # Effective routing weight at cutoff w_b = 0.5 * (w_{K-1} + w_hypothetical_K)
            scores_act = spec.scores.index_select(0, act_idx)                   # [T_act, E]
            s_topk = scores_act.gather(1, idx_act[:, :K])                       # [T_act, K]
            s_km1 = s_topk[:, K - 1]
            s_k = scores_act.gather(1, idx_act[:, K : K + 1]).squeeze(-1)
            if isinstance(spec.routed_scaling_factor, torch.Tensor):
                a_km1 = spec.routed_scaling_factor.index_select(0, idx_act[:, K - 1])
                a_k = spec.routed_scaling_factor.index_select(0, idx_act[:, K])
                num_w = 0.5 * (s_km1 * a_km1 + s_k * a_k)
                w_b = (num_w / (s_topk.sum(dim=-1) + spec.norm_eps)) if spec.norm_topk_prob else num_w
            else:
                s_star = 0.5 * (s_km1 + s_k)
                if spec.norm_topk_prob:
                    w_b = (s_star / (s_topk.sum(dim=-1) + spec.norm_eps)) * float(spec.routed_scaling_factor)
                else:
                    w_b = s_star * float(spec.routed_scaling_factor)

            # Solve smooth top-r-of-2r threshold theta and analytic IFT weights u_j = p_j*(1 - p_j)/tau
            theta = solve_smooth_topr_theta(c_band, tau_act, r_eff)
            p_band = torch.sigmoid((c_band - theta) / tau_act)                  # [T_act, 2*r_eff] FP64
            u_band = (p_band * (1.0 - p_band)) / tau_act                        # [T_act, 2*r_eff] FP64
            u_sum = u_band.sum(dim=-1, keepdim=True)                            # [T_act, 1] FP64
            u_norm = torch.where(
                u_sum > 1e-18,
                u_band / u_sum.clamp_min(1e-30),
                torch.zeros_like(u_band),
            )

            # Evaluate only the 2*r_eff boundary experts once across all P probes.
            E_band = _eval_band_experts_nograd(ex_mod, xh_flat.index_select(0, act_idx), band_idx, chunk_size=chunk_size)
            g_ex_act = g_ex_flat.index_select(1, act_idx).float()               # [P, T_act, D_out]

            # Scalar damage: a_{p,t,j} = <g_ex[p,t], E_j>, delta_g_choice = w_b * u_j * (a_j - sum_m (u_m/U) a_m)
            a_ptb = torch.einsum("ptd,tbd->ptb", g_ex_act, E_band).double()     # [P, T_act, 2*r_eff] FP64
            a_bar = (u_norm.unsqueeze(0) * a_ptb).sum(dim=-1, keepdim=True)     # [P, T_act, 1] FP64
            w_scale = (w_b.double() * float(self.cfg.weight)).view(1, -1, 1)
            delta_g_choice = (a_ptb - a_bar) * (w_scale * u_band.unsqueeze(0))  # [P, T_act, 2*r_eff] FP64
            delta_g_choice = torch.where((u_sum > 1e-18).unsqueeze(0), delta_g_choice, torch.zeros_like(delta_g_choice))
            del E_band, a_ptb, a_bar

            # Chain-rule delta_g_choice -> delta_g_z ([P, T_act, E])
            T_act = int(act_idx.shape[0])
            b_exp = band_idx.unsqueeze(0).expand(P, T_act, 2 * r_eff)
            if spec.dchoice_dlogits_kind == "identity":
                delta_g_z_act = torch.zeros((P, T_act, E), dtype=torch.float64, device=dev)
                delta_g_z_act.scatter_(-1, b_exp, delta_g_choice)
            elif spec.dchoice_dlogits_kind == "sigmoid":
                s_band = scores_act.gather(1, band_idx).double()
                dc_dz = s_band * (1.0 - s_band)
                delta_g_z_act = torch.zeros((P, T_act, E), dtype=torch.float64, device=dev)
                delta_g_z_act.scatter_(-1, b_exp, delta_g_choice * dc_dz.unsqueeze(0))
            elif spec.dchoice_dlogits_kind == "sqrtsoftplus":
                z_band = logits_2d.index_select(0, act_idx).gather(1, band_idx).double()
                s_band = scores_act.gather(1, band_idx).double()
                dc_dz = torch.sigmoid(z_band) / (2.0 * s_band.clamp_min(1e-12))
                delta_g_z_act = torch.zeros((P, T_act, E), dtype=torch.float64, device=dev)
                delta_g_z_act.scatter_(-1, b_exp, delta_g_choice * dc_dz.unsqueeze(0))
            else:
                p_act = scores_act.double()                                     # [T_act, E]
                p_band = p_act.gather(1, band_idx)                              # [T_act, 2*r_eff]
                dot_p = (delta_g_choice * p_band.unsqueeze(0)).sum(dim=-1, keepdim=True)
                sparse_dc = torch.zeros((P, T_act, E), dtype=torch.float64, device=dev)
                sparse_dc.scatter_(-1, b_exp, delta_g_choice)
                delta_g_z_act = p_act.unsqueeze(0) * (sparse_dc - dot_p)

            # Telemetry: exact ||delta_g_x_rtr||^2
            delta_z_f32 = delta_g_z_act.float()
            if spec.space == "split_dual_sigmoid" and x_rtr_2d is not None and hasattr(rtr_mod, "weight_1"):
                x_act = x_rtr_2d.index_select(0, act_idx)
                w0 = rtr_mod.weight.detach().to(device=dev, dtype=torch.float32)
                w1 = rtr_mod.weight_1.detach().to(device=dev, dtype=torch.float32)
                s0 = F.linear(x_act, w0).sigmoid()
                s1 = F.linear(x_act, w1).sigmoid()
                d_x = torch.matmul(delta_z_f32 * (s0 * (1.0 - s0)).unsqueeze(0), w0) + torch.matmul(
                    delta_z_f32 * (s1 * (1.0 - s1)).unsqueeze(0), w1
                )
                acc.delta_grad_sq_sum += float(d_x.double().square().sum().item()) / float(P)
                del d_x
            elif isinstance(getattr(rtr_mod, "weight", None), torch.Tensor):
                w_g = rtr_mod.weight.detach().to(device=dev, dtype=torch.float32)
                d_x = torch.matmul(delta_z_f32, w_g) * float(spec.input_grad_scale)
                acc.delta_grad_sq_sum += float(d_x.double().square().sum().item()) / float(P)
                del d_x

            delta_g_z = torch.zeros((P, T, E), dtype=logits_raw.dtype, device=dev)
            delta_g_z.index_copy_(1, act_idx, delta_z_f32.to(logits_raw.dtype))
            return delta_g_z.reshape(P, *orig_shape)

    def summarize(self) -> dict[str, Any] | None:
        if not self.cfg.enabled:
            return None
        per_layer = {
            ls: self.layers[ls].summarize()
            for ls in sorted(self.layers, key=lambda x: int(x))
        }
        tot_valid = sum(int(d["valid_tokens"]) for d in per_layer.values())
        tot_tie = sum(int(d["near_tie_tokens"]) for d in per_layer.values())
        overall_frac = (float(tot_tie) / float(tot_valid)) if tot_valid > 0 else 0.0
        return {
            **self.cfg.to_dict(),
            "total_valid_tokens": int(tot_valid),
            "total_near_tie_tokens": int(tot_tie),
            "overall_active_frac": round(overall_frac, 8),
            "per_layer": per_layer,
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "config": self.cfg.to_dict(),
            "layers": {ls: self.layers[ls].to_state() for ls in sorted(self.layers, key=lambda x: int(x))},
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "RouterJacobianCollector":
        cfg = RouterJacobianConfig.from_dict(state["config"])
        col = cls(cfg)
        raw_layers = state.get("layers") or {}
        if isinstance(raw_layers, dict):
            for ls, ld in raw_layers.items():
                if isinstance(ld, dict):
                    col.layers[str(ls)] = LayerRouterJacobianStats.from_state(ld)
        return col

    def merge_inplace(self, other: "RouterJacobianCollector") -> None:
        for ls, lacc in other.layers.items():
            if ls not in self.layers:
                self.layers[ls] = LayerRouterJacobianStats.from_state(lacc.to_state())
            else:
                self.layers[ls].merge_inplace(lacc)


def merge_shard_router_jacobian(shard_docs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Merge per-shard router-Jacobian telemetry into ``sensitivity.json['router_jacobian']``."""
    cfgs = [doc.get("router_jacobian_config") for doc in shard_docs]
    first_cfg = cfgs[0]
    for i, c in enumerate(cfgs[1:], start=1):
        if c != first_cfg:
            raise FisherSensitivityError(
                f"merge_fisher_shards: shard {shard_docs[i].get('shard')} mismatch on 'router_jacobian_config'"
            )
    if not isinstance(first_cfg, dict) or int(first_cfg.get("r", 0)) <= 0:
        return None
    merged = RouterJacobianCollector(RouterJacobianConfig.from_dict(first_cfg))
    for doc in shard_docs:
        raw = doc.get("_router_jacobian_raw")
        if isinstance(raw, dict) and raw:
            merged.merge_inplace(RouterJacobianCollector.from_state(raw))
    return merged.summarize()


def format_summary_lines(summary: dict[str, Any] | None) -> list[str]:
    """Compact one-line-per-layer summary for ``[fitq router_jacobian]`` stdout logs."""
    if not isinstance(summary, dict):
        return []
    per_layer = summary.get("per_layer")
    if not isinstance(per_layer, dict) or not per_layer:
        return []
    lines: list[str] = []
    for ls in sorted(per_layer, key=lambda x: int(x)):
        d = per_layer[ls]
        lines.append(
            f"L{int(ls):02d} ({d.get('selection_space', '?')}, r={d.get('r_eff', summary.get('r', 0))}): "
            f"tau={d['tau_mean']:.3e} med={d['tau_median']:.3e} "
            f"(h_rms={d['h_rms']:.3f} w_rms={d['w_gate_rms']:.3f} "
            f"dc_dz={d['dchoice_dz_rms']:.3f} c_std={d['choice_std']:.3e}) | "
            f"active={100.0 * d['active_frac']:.1f}% ({d['near_tie_tokens']:,}/{d['valid_tokens']:,}) | "
            f"delta_g/g={d['mean_delta_grad_ratio']:.4f}"
        )
    return lines

# SPDX-License-Identifier: Apache-2.0
"""Calibrated Stein-weight Rademacher router-flip VJP ('Radioactive Beer') for FITQ 2.0 fisher_sens.

Supports both Single-Boundary (``boundary_in=1, boundary_out=1``) and Multi-Boundary Top-M
(``boundary_in=B_in, boundary_out=B_out``) across both parallel shortcut-MoE and sequential
Attn+MoE architectures with ZERO extra full backward passes:

  - Inline shadow ``sigma_l = RMS(d(choice_K - choice_{K+1}))`` calibrator captures each layer's
    real ``gate`` inputs via a lightweight forward pre-hook during clean and noisy-shadow forwards
    (automatically including same-layer attention/auxiliary noise on sequential MoE blocks).
  - Backward VJP injection computes ``g_ex_all`` via the cheap MoE-tail VJP
    ``autograd.grad(yb, (ex_out_live,), grad_outputs=G_mb[p], retain_graph=True)`` (``cur_p_box=-1``,
    never entering attention/experts), evaluates only active boundary experts in
    ``min_z * sigma_l < c_a - c_b < max_z * sigma_l``, computes exact renormalized swap damages
    ``D_{ab} = (1/P) * sum_p 0.5 * (<g_ex_all[p], y_{a->b} - y_old>)^2`` via FP64 factorized
    dot products, forms exact Stein marginal weights
    ``lambda_{ab} = lam_scale * D_{ab} * m_{ab} * phi(m_{ab} / sigma_l) / (2 * sigma_l^3)``,
    accumulates independent Rademacher signs ``s_{p,t,ab} * sqrt(2 * lambda_{ab})`` into one
    router-choice gradient vector, and maps analytically to ``delta_g_gate[p]`` w.r.t. the live
    ``gate`` input tensor ``gate_in_live``.
  - The existing single backward loop calls
    ``autograd.grad((yb, gate_in_live), (xb,), grad_outputs=(G_mb[p], delta_g_gate[p]))``,
    propagating the exact router-flip VJP into both same-layer upstream modules and all earlier
    layers ``0..l-1`` in ONE backward pass.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import _can_use_grouped_mm, topk_lowest
from fitq.convert.runner import apply_expert_gate

VALID_ROUTER_JACOBIAN_MODES: tuple[str, ...] = ("off", "stein_rademacher")
VALID_ROUTER_BOUNDARY_NORMS: tuple[str, ...] = ("auto", "none")
DEFAULT_STEIN_MIN_Z: float = 0.15
DEFAULT_STEIN_MAX_Z: float = 3.5
DEFAULT_ROUTER_TARGET_BPW: float = 2.8
DEFAULT_ROUTER_CORE_BPW: float = 6.0
DEFAULT_ROUTER_CALIB_ROWS: int = 8
DEFAULT_ROUTER_BOUNDARY_IN: int = 1
DEFAULT_ROUTER_BOUNDARY_OUT: int = 1
DEFAULT_ROUTER_BOUNDARY_NORM: str = "auto"
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_EXPERT_EVAL_CHUNK: int = 16384


def fitq_nmse_for_bpw(bpw: float) -> float:
    """Log-linear interpolation of FITQ 2.0 measured Gaussian normalized MSE from ``FITQ20_LADDER``."""
    from fitq.budget.rules import FITQ20_LADDER

    pts = sorted((float(bits), float(mse)) for _w, bits, _c, mse in FITQ20_LADDER)
    b = float(bpw)
    if not math.isfinite(b):
        raise ValueError(f"fitq_nmse_for_bpw: non-finite bpw {bpw!r}")
    if b <= pts[0][0]:
        return pts[0][1]
    if b >= pts[-1][0]:
        return pts[-1][1]
    for (b0, m0), (b1, m1) in zip(pts, pts[1:]):
        if b0 <= b <= b1:
            t = (b - b0) / max(b1 - b0, 1e-12)
            return math.exp((1.0 - t) * math.log(m0) + t * math.log(m1))
    return pts[-1][1]


def resolve_router_module(lmod: nn.Module, arch: Any) -> nn.Module | None:
    """Locate the MoE router module on ``lmod`` via ``arch.router(lmod)`` with fallback to ``lmod.gate``."""
    if arch is not None and hasattr(arch, "router"):
        try:
            g = arch.router(lmod)
            if g is not None:
                return g
        except Exception:
            pass
    return getattr(lmod, "gate", None)


@dataclass
class SteinRouterConfig:
    mode: str = "off"
    sigma_by_layer: dict[int, float] = field(default_factory=dict)
    min_z: float = DEFAULT_STEIN_MIN_Z
    max_z: float = DEFAULT_STEIN_MAX_Z
    boundary_in: int = DEFAULT_ROUTER_BOUNDARY_IN
    boundary_out: int = DEFAULT_ROUTER_BOUNDARY_OUT
    boundary_norm: str = DEFAULT_ROUTER_BOUNDARY_NORM
    sigma_source: str = "inline_shadow"  # "inline_shadow", "json", or "damage_scale"
    target_bpw: float | None = DEFAULT_ROUTER_TARGET_BPW
    core_bpw: float = DEFAULT_ROUTER_CORE_BPW
    calib_rows: int = DEFAULT_ROUTER_CALIB_ROWS
    noise_mode: str = "weight_rms"  # "weight_rms" (Hadamard-isotropic) or "output_rms"
    sigma_json_path: str | None = None
    diag_out: str | None = None

    @property
    def enabled(self) -> bool:
        return self.mode == "stein_rademacher"

    @property
    def needs_inline_calibration(self) -> bool:
        return self.enabled and self.sigma_source == "inline_shadow" and not self.sigma_by_layer

    def metadata(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        meta: dict[str, Any] = {
            "mode": self.mode,
            "swap_delta": "exact_renorm",
            "eval_scope": "active_only",
            "vjp_hook": "gate_in_live",
            "r": 1,
            "boundary_in": int(self.boundary_in),
            "boundary_out": int(self.boundary_out),
            "boundary_norm": str(self.boundary_norm),
            "min_z": float(self.min_z),
            "max_z": float(self.max_z),
            "sigma_source": str(self.sigma_source),
            "n_sigma_layers": len(self.sigma_by_layer),
        }
        if self.target_bpw is not None:
            meta["target_bpw"] = float(self.target_bpw)
            meta["router_sigma_target_bpw"] = float(self.target_bpw)
        if self.sigma_source in ("json", "damage_scale"):
            meta["sigma_json"] = Path(self.sigma_json_path).name if self.sigma_json_path else None
        else:
            meta["core_bpw"] = float(self.core_bpw)
            meta["calib_rows"] = int(self.calib_rows)
            meta["noise_mode"] = str(self.noise_mode)
        return meta


def load_router_sigma_json(path: Path | str) -> dict[int, float]:
    """Load per-layer operating router-margin noise sigma_l from JSON or flat {layer: sigma} JSON."""
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"--router-sigma-json {p}: expected JSON object")
    raw = doc.get("sigma_by_layer", doc)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"--router-sigma-json {p}: empty or invalid sigma_by_layer map")
    out: dict[int, float] = {}
    for k, v in raw.items():
        try:
            li = int(str(k).lstrip("Ll"))
            fv = float(v)
        except (TypeError, ValueError) as e:
            raise ValueError(f"--router-sigma-json {p}: invalid entry {k!r}: {v!r}") from e
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"--router-sigma-json {p}: sigma_l for layer {li} must be finite and > 0, got {fv!r}")
        out[li] = fv
    return out


def build_stein_router_config(
    *,
    router_jacobian_mode: str = "off",
    router_sigma_json: Path | str | None = None,
    damage_scale_doc: dict[str, Any] | None = None,
    damage_scale_path: Path | str | None = None,
    router_target_bpw: float | None = None,
    router_core_bpw: float = DEFAULT_ROUTER_CORE_BPW,
    router_calib_rows: int = DEFAULT_ROUTER_CALIB_ROWS,
    router_noise_mode: str = "weight_rms",
    router_stein_min_z: float = DEFAULT_STEIN_MIN_Z,
    router_stein_max_z: float = DEFAULT_STEIN_MAX_Z,
    router_boundary_in: int = DEFAULT_ROUTER_BOUNDARY_IN,
    router_boundary_out: int = DEFAULT_ROUTER_BOUNDARY_OUT,
    router_boundary_norm: str = DEFAULT_ROUTER_BOUNDARY_NORM,
    router_stein_diag_out: Path | str | None = None,
    error_cls: type[Exception] = ValueError,
) -> tuple[SteinRouterConfig, SteinRouterDiagAccumulator | None]:
    """Validate Stein router-flip arguments and resolve ``sigma_l`` precedence.

    Precedence when ``router_jacobian_mode == "stein_rademacher"``:
      1. Explicit ``--router-sigma-json``
      2. ``sigma_by_bpw`` / ``sigma_by_layer`` inside ``--damage-scale`` (multi-node deterministic;
         skips the uniform-bpw inline shadow pass)
      3. Inline shadow auto-calibration (default)
    """
    rjm = str(router_jacobian_mode or "off").strip().lower()
    if rjm not in VALID_ROUTER_JACOBIAN_MODES:
        raise error_cls(f"--router-jacobian-mode must be one of {VALID_ROUTER_JACOBIAN_MODES}, got {router_jacobian_mode!r}")
    if int(router_boundary_in) < 1:
        raise error_cls(f"--router-boundary-in must be >= 1, got {router_boundary_in!r}")
    if int(router_boundary_out) < 1:
        raise error_cls(f"--router-boundary-out must be >= 1, got {router_boundary_out!r}")
    rbn = str(router_boundary_norm or DEFAULT_ROUTER_BOUNDARY_NORM).strip().lower()
    if rbn not in VALID_ROUTER_BOUNDARY_NORMS:
        raise error_cls(f"--router-boundary-norm must be one of {VALID_ROUTER_BOUNDARY_NORMS}, got {router_boundary_norm!r}")
    if rjm != "stein_rademacher":
        return SteinRouterConfig(mode="off"), None

    diag_out = str(router_stein_diag_out) if router_stein_diag_out else None
    if router_sigma_json:
        sigma_map = load_router_sigma_json(router_sigma_json)
        cfg = SteinRouterConfig(
            mode=rjm, sigma_by_layer=sigma_map,
            min_z=float(router_stein_min_z), max_z=float(router_stein_max_z),
            boundary_in=int(router_boundary_in), boundary_out=int(router_boundary_out), boundary_norm=rbn,
            sigma_source="json",
            target_bpw=(float(router_target_bpw) if router_target_bpw is not None else None),
            sigma_json_path=str(router_sigma_json), diag_out=diag_out,
        )
        return cfg, SteinRouterDiagAccumulator(cfg)

    if damage_scale_doc is not None:
        from fitq.budget.damage_scale import DamageScaleError, resolve_damage_scale_sigma

        try:
            ds_sigma, ds_bpw = resolve_damage_scale_sigma(damage_scale_doc, target_bpw=router_target_bpw)
        except DamageScaleError as exc:
            raise error_cls(str(exc)) from None
        if ds_sigma:
            cfg = SteinRouterConfig(
                mode=rjm, sigma_by_layer=ds_sigma,
                min_z=float(router_stein_min_z), max_z=float(router_stein_max_z),
                boundary_in=int(router_boundary_in), boundary_out=int(router_boundary_out), boundary_norm=rbn,
                sigma_source="damage_scale", target_bpw=ds_bpw,
                sigma_json_path=(str(damage_scale_path) if damage_scale_path else None), diag_out=diag_out,
            )
            return cfg, SteinRouterDiagAccumulator(cfg)

    eff_target_bpw = float(DEFAULT_ROUTER_TARGET_BPW if router_target_bpw is None else router_target_bpw)
    cfg = SteinRouterConfig(
        mode=rjm, sigma_by_layer={},
        min_z=float(router_stein_min_z), max_z=float(router_stein_max_z),
        boundary_in=int(router_boundary_in), boundary_out=int(router_boundary_out), boundary_norm=rbn,
        sigma_source="inline_shadow", target_bpw=eff_target_bpw, core_bpw=float(router_core_bpw),
        calib_rows=int(router_calib_rows), noise_mode=str(router_noise_mode), diag_out=diag_out,
    )
    return cfg, SteinRouterDiagAccumulator(cfg)


def append_stein_cli_args(p: argparse.ArgumentParser) -> None:
    """Register Stein-Rademacher router-flip CLI flags on an ArgumentParser."""
    p.add_argument("--router-jacobian-mode", default="off", choices=list(VALID_ROUTER_JACOBIAN_MODES),
                   help="Optional MoE router-flip VJP mode (default: off)")
    p.add_argument("--router-sigma-json", default=None,
                   help="Optional override JSON with per-layer operating margin noise sigma_l (default: damage-scale or inline shadow)")
    p.add_argument("--router-target-bpw", type=float, default=None,
                   help="Target MoE expert bpw for sigma_l lookup or inline shadow calibration (default: single damage-scale bpw or 2.8)")
    p.add_argument("--router-core-bpw", type=float, default=DEFAULT_ROUTER_CORE_BPW,
                   help="Core non-expert linear bpw for inline shadow sigma_l calibration (default: 6.0)")
    p.add_argument("--router-calib-rows", type=int, default=DEFAULT_ROUTER_CALIB_ROWS,
                   help="Stratified canary rows used for inline shadow sigma_l calibration (default: 8)")
    p.add_argument("--router-noise-mode", default="weight_rms", choices=["weight_rms", "output_rms"],
                   help="Noise scaling mode for inline shadow sigma_l calibration (default: weight_rms)")
    p.add_argument("--router-stein-min-z", type=float, default=DEFAULT_STEIN_MIN_Z,
                   help="Lower margin/sigma gate for stein_rademacher (default: 0.15)")
    p.add_argument("--router-stein-max-z", type=float, default=DEFAULT_STEIN_MAX_Z,
                   help="Upper margin/sigma gate for stein_rademacher (default: 3.5)")
    p.add_argument("--router-boundary-in", type=int, default=DEFAULT_ROUTER_BOUNDARY_IN,
                   help="Number of weakest selected boundary experts B_in (default: 1)")
    p.add_argument("--router-boundary-out", type=int, default=DEFAULT_ROUTER_BOUNDARY_OUT,
                   help="Number of strongest unselected runner-up experts B_out (default: 1)")
    p.add_argument("--router-boundary-norm", default=DEFAULT_ROUTER_BOUNDARY_NORM, choices=list(VALID_ROUTER_BOUNDARY_NORMS),
                   help="Multi-boundary pair normalization: auto (1/sqrt(B_in*B_out) marginal budget, 1.0 for 1x1) or none (default: auto)")
    p.add_argument("--router-stein-diag-out", default=None,
                   help="Optional path to write detailed stein_rademacher per-layer diagnostics JSON")


def stein_argv_from_args(a: argparse.Namespace) -> list[str]:
    """Serialize active Stein router-flip flags for multi-GPU shard subprocesses."""
    if getattr(a, "router_jacobian_mode", "off") == "off":
        return []
    av = [
        "--router-jacobian-mode", str(a.router_jacobian_mode),
        "--router-core-bpw", str(a.router_core_bpw),
        "--router-calib-rows", str(a.router_calib_rows),
        "--router-noise-mode", str(a.router_noise_mode),
        "--router-stein-min-z", str(a.router_stein_min_z),
        "--router-stein-max-z", str(a.router_stein_max_z),
        "--router-boundary-in", str(a.router_boundary_in),
        "--router-boundary-out", str(a.router_boundary_out),
        "--router-boundary-norm", str(a.router_boundary_norm),
    ]
    if getattr(a, "router_target_bpw", None) is not None:
        av += ["--router-target-bpw", str(a.router_target_bpw)]
    if getattr(a, "router_sigma_json", None) is not None:
        av += ["--router-sigma-json", str(a.router_sigma_json)]
    return av


def _compute_choice_and_scores_from_gate_input(
    gate: nn.Module,
    arch: Any,
    x_gate_in: torch.Tensor,
    extra_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Compute FP32 ``(choice, scores, mode_tag)`` directly from the router module's actual input tensor.

    ``mode_tag`` identifies the exact analytical derivative ``d(choice) / d(logits)``:
      - ``"sigmoid"``: ``choice = sigmoid(logits) + bias`` -> ``dc/dz = scores * (1 - scores)``
      - ``"linear"``: ``choice = logits + bias`` or ``choice = logits`` -> ``dc/dz = 1``
      - ``"softmax_prob"``: ``choice = softmax(logits)`` -> softmax Jacobian
    """
    x2 = x_gate_in.reshape(-1, gate.weight.shape[1]).float()
    logits = F.linear(x2, gate.weight.float())
    tc = getattr(arch, "tc", None)
    bias_space = getattr(tc, "router_bias_space", None)
    scoring_func = getattr(tc, "scoring_func", None) or getattr(gate, "scoring_func", None)
    use_sigmoid = bool(getattr(tc, "moe_router_use_sigmoid", False))
    bias_t = getattr(gate, "router_biases", None)
    if bias_t is None:
        bias_t = getattr(gate, "e_score_correction_bias", None)
    if bias_t is None and extra_bias is not None and torch.is_tensor(extra_bias):
        bias_t = extra_bias

    if bias_space == "score":
        scores = logits.sigmoid()
        choice = scores + bias_t.float() if bias_t is not None else scores
        mode_tag = "sigmoid"
    elif bias_space == "logit":
        scores = logits.sigmoid()
        choice = logits + bias_t.float() if bias_t is not None else logits
        mode_tag = "linear"
    elif bias_space == "softmax_prob":
        scores = F.softmax(logits, dim=-1)
        choice = scores
        mode_tag = "softmax_prob"
    elif bias_space == "softmax" or (
        bias_space is None
        and (
            scoring_func == "softmax"
            or (scoring_func is None and bias_t is None and not use_sigmoid)
        )
    ):
        scores = F.softmax(logits, dim=-1)
        choice = logits
        mode_tag = "linear"
    elif bias_space is None:
        scores = logits.sigmoid()
        choice = scores + bias_t.float() if bias_t is not None else scores
        mode_tag = "sigmoid"
    else:
        raise ValueError(f"router_stein: unsupported router_bias_space {bias_space!r}")

    n_group = int(getattr(gate, "n_group", 1) or 1)
    topk_group = int(getattr(gate, "topk_group", 1) or 1)
    if n_group > 1 and topk_group < n_group:
        g = choice.view(choice.shape[0], n_group, -1)
        keep = topk_lowest(g.topk(min(2, g.shape[-1]), dim=-1)[0].sum(-1), topk_group)[1]
        gm = torch.zeros(g.shape[:2], dtype=torch.bool, device=g.device).scatter_(1, keep, True)
        choice = choice.masked_fill(~gm.repeat_interleave(g.shape[2], dim=1), float("-inf"))

    return choice, scores, mode_tag


def _compute_router_choice_and_scores(
    lmod: nn.Module,
    arch: Any,
    x_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, nn.Module]:
    """Legacy pointwise helper from layer input ``x_in`` (used for shortcut-MoE / unit tests)."""
    gate = resolve_router_module(lmod, arch)
    if gate is None:
        raise RuntimeError(f"router_stein: could not locate gate module on {type(lmod).__name__}")

    if hasattr(lmod, "shortcut_moe_reader") and hasattr(lmod, "shortcut_moe_pre_norm"):
        routed_in = lmod.shortcut_moe_pre_norm(lmod.shortcut_moe_reader(x_in))
    elif hasattr(lmod, "shortcut_moe_pre_norm"):
        routed_in = lmod.shortcut_moe_pre_norm(x_in)
    else:
        routed_in = x_in

    choice, scores, _mode_tag = _compute_choice_and_scores_from_gate_input(gate, arch, routed_in)
    return choice, scores, gate


def _extract_gate_hook_args(args: tuple[Any, ...]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not args or not torch.is_tensor(args[0]):
        return None, None
    x_in = args[0]
    extra_bias = args[1] if (len(args) >= 2 and torch.is_tensor(args[1]) and args[1].ndim == 1) else None
    return x_in, extra_bias


class InlineShadowSigmaCalibrator:
    """Zero-extra-pass inline operating-noise calibrator for ``sigma_l = RMS(d(choice_K - choice_{K+1}))``.

    Runs on stratified canary rows (default 8) during forward pass while each layer is loaded on GPU.
    Propagates a shadow activation buffer ``x_shadow`` through the real model with zero-mean Gaussian
    quantization noise derived from FITQ's ``FITQ20_LADDER`` distortion table:
      - ``embed_tokens``: ``int8row`` (``8.0 bpw``)
      - Quantized non-expert core linears (excluding exact routers/norms/tiny exact): ``core_bpw``
        (or per-key ``eta_by_linear_key`` when provided by an allocated plan)
      - Routed MoE expert module ``ex_mod``: ``target_bpw`` (or per-layer ``eta_moe_by_layer``)

    Uses a lightweight forward pre-hook on ``arch.router(lmod)`` so both parallel shortcut-MoE blocks
    and sequential Attn+MoE blocks measure the exact router input including same-layer attention drift.
    """

    def __init__(
        self,
        *,
        cal_ids: torch.Tensor,
        cal_vm: torch.Tensor,
        cal_row_lens: list[int],
        fwd_bs: int,
        dev: torch.device,
        dtype: torch.dtype,
        target_bpw: float = DEFAULT_ROUTER_TARGET_BPW,
        core_bpw: float = DEFAULT_ROUTER_CORE_BPW,
        noise_mode: str = "weight_rms",
        seed: int = 0,
        eta_by_linear_key: dict[str, float] | None = None,
        eta_moe_by_layer: dict[int, float] | None = None,
    ) -> None:
        self.cal_ids = cal_ids
        self.cal_vm = cal_vm.to(device=dev, dtype=torch.bool)
        self.cal_row_lens = list(cal_row_lens)
        self.n_cal = int(cal_ids.shape[0])
        self.s_cal = int(cal_ids.shape[1])
        self.fwd_bs = max(1, int(fwd_bs))
        self.dev = dev
        self.dtype = dtype
        self.target_bpw = float(target_bpw)
        self.core_bpw = float(core_bpw)
        self.noise_mode = str(noise_mode)
        self.seed = int(seed)

        self.mse_embed = fitq_nmse_for_bpw(8.0)
        self.mse_core = fitq_nmse_for_bpw(self.core_bpw)
        self.mse_moe = fitq_nmse_for_bpw(self.target_bpw)
        self.eta_embed = math.sqrt(self.mse_embed)
        self.eta_core = math.sqrt(self.mse_core)
        self.eta_moe = math.sqrt(self.mse_moe)
        self.eta_by_linear_key: dict[str, float] | None = (
            {str(k): float(v) for k, v in eta_by_linear_key.items()} if eta_by_linear_key else None
        )
        self.eta_moe_by_layer: dict[int, float] | None = (
            {int(k): float(v) for k, v in eta_moe_by_layer.items()} if eta_moe_by_layer else None
        )

        self.x_shadow: torch.Tensor | None = None
        self.sigma_by_layer: dict[int, float] = {}
        self.layer_diag: dict[int, dict[str, float]] = {}

    def _rng(self, salt: int) -> torch.Generator:
        gen = torch.Generator(device=self.dev)
        gen.manual_seed((self.seed + 2654435761 + salt) & 0x7FFFFFFF)
        return gen

    @staticmethod
    def _perturb_output_rms(y: torch.Tensor, eta: float, gen: torch.Generator) -> torch.Tensor:
        if eta <= 0.0:
            return y
        yf = y.float()
        rms = yf.pow(2).mean(dim=-1, keepdim=True).sqrt()
        noise = torch.randn(yf.shape, device=yf.device, dtype=torch.float32, generator=gen)
        return (yf + noise * (eta * rms)).to(y.dtype)

    @staticmethod
    def _perturb_linear_weight_rms(
        mod: nn.Linear, x_in: torch.Tensor, y: torch.Tensor, eta: float, gen: torch.Generator
    ) -> torch.Tensor:
        """Exact Hadamard-isotropic weight quantization output noise: std(dy_i) = eta * rms(x) * ||W_i||_2."""
        if eta <= 0.0:
            return y
        xf = x_in.float()
        x_rms = xf.pow(2).mean(dim=-1, keepdim=True).sqrt()
        w_row_norm = mod.weight.detach().float().pow(2).sum(dim=-1).sqrt()
        std = (eta * x_rms) * w_row_norm.view(*([1] * (y.ndim - 1)), -1)
        noise = torch.randn(y.shape, device=y.device, dtype=torch.float32, generator=gen)
        return (y.float() + noise * std).to(y.dtype)

    @torch.no_grad()
    def init_from_clean_embed(self, h_clean_0: torch.Tensor) -> None:
        h0 = h_clean_0[: self.n_cal, : self.s_cal].to(device=self.dev, dtype=self.dtype)
        gen = self._rng(0)
        self.x_shadow = self._perturb_output_rms(h0, self.eta_embed, gen)

    @torch.no_grad()
    def step_layer(
        self,
        *,
        arch: Any,
        lmod: nn.Module,
        l_i: int,
        app_idx: int,
        is_looped: bool,
        run_app_fn: Any,
        h_clean_before: torch.Tensor,
        ex_mod: nn.Module | None,
        has_fused_ex: bool,
        quantized_linear_keys: set[str] | None = None,
        layer_prefix: str = "",
        return_clean_next: bool = False,
        precomputed_clean_gates: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    ) -> torch.Tensor | None:
        assert self.x_shadow is not None, "InlineShadowSigmaCalibrator not initialized"
        if getattr(lmod, "_fitq_noop_passthrough", False):
            return h_clean_before[: self.n_cal, : self.s_cal].to(device=self.dev, dtype=self.dtype) if return_clean_next else None

        gate_mod = resolve_router_module(lmod, arch)
        is_moe_layer = bool(has_fused_ex and ex_mod is not None and gate_mod is not None)

        # 1. Capture clean router inputs (via gate_mod pre-hook) on MoE layers, or advance clean buffer if requested
        clean_gate_batches: list[tuple[torch.Tensor, torch.Tensor | None]] = (
            list(precomputed_clean_gates) if precomputed_clean_gates is not None else []
        )
        clean_next: torch.Tensor | None = None
        if (is_moe_layer and precomputed_clean_gates is None) or return_clean_next:
            x_clean_l = h_clean_before[: self.n_cal, : self.s_cal].to(device=self.dev, dtype=self.dtype)
            if return_clean_next:
                clean_next = torch.zeros_like(x_clean_l)
            cl_handles: list[Any] = []
            if is_moe_layer and gate_mod is not None and precomputed_clean_gates is None:
                def _cl_gate_pre(_m, args):
                    xg, eb = _extract_gate_hook_args(args)
                    if xg is not None:
                        clean_gate_batches.append((xg.detach(), eb.detach() if eb is not None else None))
                cl_handles.append(gate_mod.register_forward_pre_hook(_cl_gate_pre))
            try:
                for i in range(0, self.n_cal, self.fwd_bs):
                    j = min(self.n_cal, i + self.fwd_bs)
                    Si = max(self.cal_row_lens[i:j])
                    yb_cl = run_app_fn(arch, lmod, l_i, x_clean_l[i:j, :Si], self.cal_ids[i:j, :Si], app_idx, is_looped)
                    if clean_next is not None:
                        clean_next[i:j, :Si].copy_(yb_cl)
            finally:
                for h in cl_handles:
                    h.remove()

        # 2. Advance x_shadow through lmod with temporary quantization-noise hooks + gate_mod pre-hook
        handles: list[Any] = []
        hook_counter = [0]
        shadow_gate_batches: list[tuple[torch.Tensor, torch.Tensor | None]] = []

        if is_moe_layer and gate_mod is not None:
            def _sh_gate_pre(_m, args):
                xg, eb = _extract_gate_hook_args(args)
                if xg is not None:
                    shadow_gate_batches.append((xg.detach(), eb.detach() if eb is not None else None))
            handles.append(gate_mod.register_forward_pre_hook(_sh_gate_pre))

        def _make_linear_hook(eta: float, mod_salt: int):
            def _fh(mod, args, out):
                if not torch.is_tensor(out):
                    return out
                hook_counter[0] += 1
                gen = self._rng(100003 * (l_i + 1) + 1009 * mod_salt + hook_counter[0])
                if self.noise_mode == "weight_rms" and isinstance(mod, nn.Linear) and args and torch.is_tensor(args[0]):
                    return self._perturb_linear_weight_rms(mod, args[0], out, eta, gen)
                return self._perturb_output_rms(out, eta, gen)
            return _fh

        def _make_ex_hook(eta: float):
            def _fh(_mod, _args, out):
                if not torch.is_tensor(out):
                    return out
                hook_counter[0] += 1
                gen = self._rng(100003 * (l_i + 1) + 99991 + hook_counter[0])
                return self._perturb_output_rms(out, eta, gen)
            return _fh

        pref = layer_prefix.rstrip(".")
        mod_idx = 0
        for name, mod in lmod.named_modules():
            if mod is gate_mod or mod is ex_mod:
                continue
            if isinstance(mod, nn.Linear):
                full_key = f"{pref}.{name}" if pref else name
                if quantized_linear_keys is not None:
                    if full_key not in quantized_linear_keys and f"{full_key}.weight" not in quantized_linear_keys:
                        continue
                eta_lin = self.eta_core
                if self.eta_by_linear_key is not None:
                    eta_lin = self.eta_by_linear_key.get(
                        full_key,
                        self.eta_by_linear_key.get(f"{full_key}.weight", self.eta_by_linear_key.get(name, self.eta_core)),
                    )
                if eta_lin <= 0.0:
                    continue
                mod_idx += 1
                handles.append(mod.register_forward_hook(_make_linear_hook(eta_lin, mod_idx)))
        if has_fused_ex and ex_mod is not None:
            eta_ex = (
                self.eta_moe_by_layer.get(int(l_i), self.eta_moe)
                if self.eta_moe_by_layer is not None
                else self.eta_moe
            )
            if eta_ex > 0.0:
                handles.append(ex_mod.register_forward_hook(_make_ex_hook(eta_ex)))

        try:
            x_next = torch.zeros_like(self.x_shadow)
            for i in range(0, self.n_cal, self.fwd_bs):
                j = min(self.n_cal, i + self.fwd_bs)
                Si = max(self.cal_row_lens[i:j])
                yb = run_app_fn(arch, lmod, l_i, self.x_shadow[i:j, :Si], self.cal_ids[i:j, :Si], app_idx, is_looped)
                x_next[i:j, :Si].copy_(yb)
            self.x_shadow = x_next
        finally:
            for h in handles:
                h.remove()

        # 3. Compute operating margin noise sigma_l from captured clean vs shadow router inputs
        if is_moe_layer and gate_mod is not None and clean_gate_batches and len(clean_gate_batches) == len(shadow_gate_batches):
            K = int(gate_mod.top_k)
            dm_sq_sum = 0.0
            n_tok_tot = 0
            any_flip_cnt = 0
            tot_flips = 0
            b_idx = 0
            for i in range(0, self.n_cal, self.fwd_bs):
                j = min(self.n_cal, i + self.fwd_bs)
                Si = max(self.cal_row_lens[i:j])
                vm_b = self.cal_vm[i:j, :Si].reshape(-1)
                xg_cl, eb_cl = clean_gate_batches[b_idx]
                xg_sh, eb_sh = shadow_gate_batches[b_idx]
                b_idx += 1
                c_cl, _sc_cl, _ = _compute_choice_and_scores_from_gate_input(gate_mod, arch, xg_cl, extra_bias=eb_cl)
                c_sh, _sc_sh, _ = _compute_choice_and_scores_from_gate_input(gate_mod, arch, xg_sh, extra_bias=eb_sh)
                _, top_cl = topk_lowest(c_cl, K + 1)
                _, top_sh = topk_lowest(c_sh, K)
                idx_K = top_cl[:, K - 1]
                idx_K1 = top_cl[:, K]
                m_cl = c_cl.gather(1, idx_K[:, None]).squeeze(-1) - c_cl.gather(1, idx_K1[:, None]).squeeze(-1)
                m_sh = c_sh.gather(1, idx_K[:, None]).squeeze(-1) - c_sh.gather(1, idx_K1[:, None]).squeeze(-1)
                dm = (m_sh - m_cl)[vm_b].double()
                n_v = int(dm.numel())
                if n_v > 0:
                    dm_sq_sum += float((dm * dm).sum().item())
                    n_tok_tot += n_v
                    ids_cl = top_cl[vm_b, :K]
                    ids_sh = top_sh[vm_b, :K]
                    matches = (ids_sh.unsqueeze(2) == ids_cl.unsqueeze(1)).any(dim=2).sum(dim=1)
                    flips = K - matches
                    any_flip_cnt += int((flips > 0).sum().item())
                    tot_flips += int(flips.sum().item())
            if n_tok_tot > 0:
                sigma_l = max(math.sqrt(dm_sq_sum / float(n_tok_tot)), 1e-6)
                self.sigma_by_layer[int(l_i)] = sigma_l
                self.layer_diag[int(l_i)] = {
                    "sigma_l": sigma_l,
                    "n_tokens": float(n_tok_tot),
                    "shadow_any_flip_rate": float(any_flip_cnt) / float(n_tok_tot),
                    "shadow_mean_flips_per_tok": float(tot_flips) / float(n_tok_tot),
                    "shadow_slot_flip_rate": float(tot_flips) / float(n_tok_tot * K),
                }

        return clean_next


class SteinRouterDiagAccumulator:
    """Per-layer streaming diagnostic accumulator for Single- or Multi-Boundary Stein-Rademacher pricing."""

    def __init__(self, cfg: SteinRouterConfig) -> None:
        self.cfg = cfg
        self.layers: dict[int, dict[str, Any]] = {}

    def _rec(self, l_i: int, sigma_l: float) -> dict[str, Any]:
        r = self.layers.get(l_i)
        if r is None:
            r = self.layers[l_i] = {
                "layer": int(l_i),
                "sigma_l": float(sigma_l),
                "valid_tokens": 0.0,
                "active_tokens": 0.0,
                "active_pairs": 0.0,
                "active_expert_evals": 0.0,
                "below_min_z_tokens": 0.0,
                "above_max_z_tokens": 0.0,
                "nonzero_grad_active_tokens": 0.0,
                "pred_flip_kl_sum_gated": 0.0,
                "pred_flip_kl_1x1_sum_gated": 0.0,
                "sum_D_active": 0.0,
                "sum_lam_active": 0.0,
                "max_lam_active": 0.0,
                "max_D_active": 0.0,
                "max_S_top_over_S_new": 1.0,
                "sum_delta_g_sq": 0.0,
                "sum_stock_g_sq": 0.0,
                "sum_total_g_sq": 0.0,
                "sum_cross_g_dot": 0.0,
                "pair_pred_kl_sum": {},
                "pair_active_cnt": {},
            }
        return r

    def add(self, l_i: int, sigma_l: float, stats: dict[str, Any]) -> None:
        r = self._rec(l_i, sigma_l)
        for k, v in stats.items():
            if k in ("pair_pred_kl_sum", "pair_active_cnt") and isinstance(v, dict):
                dst = r[k]
                for pk, pv in v.items():
                    dst[pk] = float(dst.get(pk, 0.0)) + float(pv)
            elif k.startswith("max_"):
                r[k] = max(float(r[k]), float(v))
            elif k in r:
                r[k] = float(r[k]) + float(v)

    def summarize(self, total_scored_tokens: float) -> dict[str, Any]:
        denom_sc = max(1.0, float(total_scored_tokens))
        per_layer: list[dict[str, Any]] = []
        tot_pred_gated = 0.0
        tot_pred_1x1_gated = 0.0
        tot_valid = 0.0
        tot_active = 0.0
        tot_pairs = 0.0
        tot_ex_evals = 0.0
        agg_pair_kl: dict[str, float] = {}
        agg_pair_cnt: dict[str, float] = {}
        for li in sorted(self.layers.keys()):
            r = self.layers[li]
            vt = max(1.0, float(r["valid_tokens"]))
            at = max(1.0, float(r["active_tokens"]))
            ap = max(1.0, float(r["active_pairs"]))
            stock_sq = float(r["sum_stock_g_sq"])
            delta_sq = float(r["sum_delta_g_sq"])
            tot_sq = float(r["sum_total_g_sq"])
            pred_gated_nt = float(r["pred_flip_kl_sum_gated"]) / denom_sc
            pred_1x1_nt = float(r["pred_flip_kl_1x1_sum_gated"]) / denom_sc
            tot_pred_gated += pred_gated_nt
            tot_pred_1x1_gated += pred_1x1_nt
            tot_valid += float(r["valid_tokens"])
            tot_active += float(r["active_tokens"])
            tot_pairs += float(r["active_pairs"])
            tot_ex_evals += float(r["active_expert_evals"])
            pair_kl_nt = {}
            for pk, pv in sorted(r["pair_pred_kl_sum"].items()):
                pair_kl_nt[pk] = float(pv) / denom_sc
                agg_pair_kl[pk] = agg_pair_kl.get(pk, 0.0) + float(pv) / denom_sc
            pair_cnt_i = {}
            for pk, pv in sorted(r["pair_active_cnt"].items()):
                pair_cnt_i[pk] = int(round(float(pv)))
                agg_pair_cnt[pk] = agg_pair_cnt.get(pk, 0.0) + float(pv)
            per_layer.append({
                "layer": int(li),
                "sigma_l": float(r["sigma_l"]),
                "valid_tokens": int(round(float(r["valid_tokens"]))),
                "active_tokens": int(round(float(r["active_tokens"]))),
                "active_pairs": int(round(float(r["active_pairs"]))),
                "active_expert_evals": int(round(float(r["active_expert_evals"]))),
                "active_frac": float(r["active_tokens"]) / vt,
                "active_pairs_per_valid_tok": float(r["active_pairs"]) / vt,
                "active_pairs_per_active_tok": float(r["active_pairs"]) / at if r["active_tokens"] > 0 else 0.0,
                "active_expert_evals_per_valid_tok": float(r["active_expert_evals"]) / vt,
                "below_min_z_frac": float(r["below_min_z_tokens"]) / vt,
                "above_max_z_frac": float(r["above_max_z_tokens"]) / vt,
                "nonzero_grad_active_frac": float(r["nonzero_grad_active_tokens"]) / vt,
                "pred_flip_kl_gated_nats": pred_gated_nt,
                "pred_flip_kl_1x1_gated_nats": pred_1x1_nt,
                "pair_pred_kl_gated_nats": pair_kl_nt,
                "pair_active_counts": pair_cnt_i,
                "mean_D_active": float(r["sum_D_active"]) / ap,
                "max_D_active": float(r["max_D_active"]),
                "mean_lam_active": float(r["sum_lam_active"]) / ap,
                "max_lam_active": float(r["max_lam_active"]),
                "max_S_top_over_S_new": float(r["max_S_top_over_S_new"]),
                "delta_g_norm_over_stock_g_norm": math.sqrt(delta_sq / stock_sq) if stock_sq > 0.0 else 0.0,
                "delta_g_sq_over_stock_g_sq": (delta_sq / stock_sq) if stock_sq > 0.0 else 0.0,
                "total_g_sq_over_stock_g_sq": (tot_sq / stock_sq) if stock_sq > 0.0 else 1.0,
                "cross_cos_delta_stock": (
                    float(r["sum_cross_g_dot"]) / math.sqrt(max(delta_sq * stock_sq, 1e-30))
                    if (delta_sq > 0.0 and stock_sq > 0.0) else 0.0
                ),
            })
        return {
            "config": self.cfg.metadata(),
            "sigma_by_layer": {str(k): float(v) for k, v in sorted(self.cfg.sigma_by_layer.items())},
            "total_scored_tokens": int(round(total_scored_tokens)),
            "mean_active_frac": (tot_active / max(1.0, tot_valid)),
            "mean_active_pairs_per_valid_tok": (tot_pairs / max(1.0, tot_valid)),
            "mean_active_expert_evals_per_valid_tok": (tot_ex_evals / max(1.0, tot_valid)),
            "total_pred_flip_kl_gated_nats": tot_pred_gated,
            "total_pred_flip_kl_1x1_gated_nats": tot_pred_1x1_gated,
            "pair_pred_kl_gated_nats": {k: float(v) for k, v in sorted(agg_pair_kl.items())},
            "pair_active_counts": {k: int(round(v)) for k, v in sorted(agg_pair_cnt.items())},
            "layers": per_layer,
        }


def compute_exact_swap_delta(
    *,
    y_old: torch.Tensor | None,
    y_K: torch.Tensor,
    y_K1: torch.Tensor,
    s_keep_sum: torch.Tensor,
    s_K: torch.Tensor,
    s_K1: torch.Tensor,
    scale: float,
    renorm: bool = True,
) -> torch.Tensor:
    """Exact MoE expert-output swap delta ``y_{a->b} - y_old`` replacing selected expert ``a`` with ``b``."""
    s_keep = s_keep_sum.double()
    sK = s_K.double()
    sK1 = s_K1.double()
    scale_f = float(scale)
    y_K_f = y_K.float()
    y_K1_f = y_K1.float()

    if not renorm:
        return (scale_f * sK1).float().unsqueeze(-1) * y_K1_f - (scale_f * sK).float().unsqueeze(-1) * y_K_f

    if y_old is None:
        raise ValueError("router_stein: y_ex_out is required for exact_renorm swap delta when renorm=True")
    y_old_f = y_old.float()

    S_new = s_keep + sK1
    valid = S_new > 1e-12
    S_new_safe = torch.where(valid, S_new, torch.ones_like(S_new))
    alpha_y = torch.where(valid, (sK - sK1) / S_new_safe, torch.full_like(S_new, -1.0)).float()
    w_K1_new = torch.where(valid, (scale_f * sK1) / S_new_safe, torch.zeros_like(S_new)).float()
    w_K_rem = torch.where(valid, (scale_f * sK) / S_new_safe, torch.zeros_like(S_new)).float()
    return (
        alpha_y.unsqueeze(-1) * y_old_f
        + w_K1_new.unsqueeze(-1) * y_K1_f
        - w_K_rem.unsqueeze(-1) * y_K_f
    )


@torch.no_grad()
def _eval_selected_experts_single(
    ex_mod: nn.Module,
    xh_sel: torch.Tensor,
    exp_idx_sel: torch.Tensor,
) -> torch.Tensor:
    """Evaluate ``E_{exp_idx_sel[m]}(xh_sel[m])`` for ``M`` selected ``(token, expert)`` pairs."""
    M = int(exp_idx_sel.shape[0])
    W_gu = ex_mod.gate_up_proj.data
    W_dn = ex_mod.down_proj.data
    out_dim = int(W_dn.shape[1])
    inter_dim = int(W_dn.shape[2])
    E = int(W_gu.shape[0])
    dev = xh_sel.device
    if M == 0:
        return torch.empty((0, out_dim), dtype=torch.float32, device=dev)

    idx_l = exp_idx_sel.long()
    order = torch.argsort(idx_l, stable=True)
    counts = torch.bincount(idx_l, minlength=E)[:E]

    if W_gu.device == dev and W_dn.device == dev and xh_sel.is_cuda and _can_use_grouped_mm(ex_mod, xh_sel):
        offs = torch.cumsum(counts, 0).to(torch.int32)
        x_ord = xh_sel.index_select(0, order).to(W_gu.dtype)
        gu = F.grouped_mm(x_ord, W_gu.transpose(-2, -1), offs=offs)
        h = apply_expert_gate(ex_mod, gu, inter_dim)
        y_ord = F.grouped_mm(h, W_dn.transpose(-2, -1), offs=offs).float()
        out = torch.empty((M, out_dim), dtype=torch.float32, device=dev)
        out.index_copy_(0, order, y_ord)
        return out

    out = torch.empty((M, out_dim), dtype=torch.float32, device=dev)
    cnt_list = counts.tolist()
    a0 = 0
    for e_i, c in enumerate(cnt_list):
        if c == 0:
            continue
        sl = order[a0 : a0 + c]
        x_e = xh_sel.index_select(0, sl)
        w_gu_e = W_gu[e_i] if W_gu.device == dev else W_gu[e_i].to(dev, x_e.dtype)
        w_dn_e = W_dn[e_i] if W_dn.device == dev else W_dn[e_i].to(dev, x_e.dtype)
        x_e_dt = x_e.to(w_gu_e.dtype)
        h_e = apply_expert_gate(ex_mod, F.linear(x_e_dt, w_gu_e), inter_dim)
        y_e = F.linear(h_e.to(w_dn_e.dtype), w_dn_e).float()
        out.index_copy_(0, sl, y_e)
        a0 += c
    return out


def _eval_and_dot_active_experts(
    *,
    ex_mod: nn.Module,
    xh_act: torch.Tensor,
    g_act: torch.Tensor,
    idx_slots: torch.Tensor,
    need_mask: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Evaluate active ``(token, slot)`` experts in bounded VRAM chunks and dot with ``g_act`` in FP64."""
    n_probes, N_act = int(g_act.shape[0]), int(g_act.shape[1])
    B_s = int(idx_slots.shape[1])
    dev = g_act.device
    dots = torch.zeros((n_probes, N_act, B_s), dtype=torch.float64, device=dev)

    tok_parts: list[torch.Tensor] = []
    slot_parts: list[torch.Tensor] = []
    exp_parts: list[torch.Tensor] = []
    for s_i in range(B_s):
        t_s = torch.nonzero(need_mask[:, s_i], as_tuple=False).squeeze(-1)
        if t_s.numel() == 0:
            continue
        tok_parts.append(t_s)
        slot_parts.append(torch.full_like(t_s, s_i))
        exp_parts.append(idx_slots.index_select(0, t_s)[:, s_i])
    if not tok_parts:
        return dots, 0

    all_tok = torch.cat(tok_parts, dim=0)
    all_slot = torch.cat(slot_parts, dim=0)
    all_exp = torch.cat(exp_parts, dim=0)
    M_tot = int(all_tok.shape[0])

    for c0 in range(0, M_tot, _EXPERT_EVAL_CHUNK):
        c1 = min(M_tot, c0 + _EXPERT_EVAL_CHUNK)
        t_c = all_tok[c0:c1]
        s_c = all_slot[c0:c1]
        e_c = all_exp[c0:c1]
        x_c = xh_act.index_select(0, t_c)
        y_c = _eval_selected_experts_single(ex_mod, x_c, e_c)
        for p_i in range(n_probes):
            d_p = (g_act[p_i].index_select(0, t_c) * y_c).sum(dim=-1, dtype=torch.float64)
            dots[p_i, t_c, s_c] = d_p
        del x_c, y_c
    return dots, M_tot


@torch.no_grad()
def compute_stein_rademacher_gate_grad(
    *,
    arch: Any,
    lmod: nn.Module,
    ex_mod: nn.Module,
    l_i: int,
    x_gate_in: torch.Tensor,
    g_ex_all: torch.Tensor,
    xh: torch.Tensor,
    vm_mb: torch.Tensor,
    sigma_l: float,
    row_global_ids: list[int],
    base_seed: int,
    min_z: float = DEFAULT_STEIN_MIN_Z,
    max_z: float = DEFAULT_STEIN_MAX_Z,
    boundary_in: int = DEFAULT_ROUTER_BOUNDARY_IN,
    boundary_out: int = DEFAULT_ROUTER_BOUNDARY_OUT,
    boundary_norm: str = DEFAULT_ROUTER_BOUNDARY_NORM,
    y_ex_out: torch.Tensor | None = None,
    extra_bias: torch.Tensor | None = None,
    g_ref_mb: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Compute Multi-Boundary Stein-Rademacher router-flip gradient w.r.t. ``x_gate_in``."""
    n_probes, bs_cur, Si = int(g_ex_all.shape[0]), int(g_ex_all.shape[1]), int(g_ex_all.shape[2])
    T_mb = bs_cur * Si
    dev = g_ex_all.device
    sigma_f = float(sigma_l)
    if sigma_f <= 1e-12 or T_mb == 0:
        return None, {}

    gate = resolve_router_module(lmod, arch)
    if gate is None:
        raise RuntimeError(f"router_stein: could not locate gate module on {type(lmod).__name__}")

    K = int(gate.top_k)
    D_gate = int(gate.weight.shape[1])
    vm_flat = vm_mb.reshape(-1).to(device=dev, dtype=torch.bool)

    choice, scores, mode_tag = _compute_choice_and_scores_from_gate_input(
        gate, arch, x_gate_in.detach(), extra_bias=extra_bias
    )
    E = int(choice.shape[-1])
    b_in = min(max(1, int(boundary_in)), K)
    b_out = min(max(1, int(boundary_out)), max(0, E - K))
    if b_in <= 0 or b_out <= 0:
        return None, {}

    scale = float(getattr(gate, "routed_scaling_factor", 1.0))
    renorm = bool(getattr(gate, "norm_topk_prob", True))

    top_vals, top_idx = topk_lowest(choice, K + b_out)
    in_ranks = [K - 1 - i for i in range(b_in)]
    out_ranks = [K + j for j in range(b_out)]
    in_vals = top_vals[:, in_ranks]
    in_idx = top_idx[:, in_ranks]
    out_vals = top_vals[:, out_ranks]
    out_idx = top_idx[:, out_ranks]

    m_pairs = (in_vals.unsqueeze(2) - out_vals.unsqueeze(1)).clamp_min(0.0)
    z_pairs = m_pairs / sigma_f
    pair_active = vm_flat[:, None, None] & (z_pairs > float(min_z)) & (z_pairs < float(max_z))
    tok_active = pair_active.any(dim=(1, 2))

    z_primary = z_pairs[:, 0, 0]
    below_mask = vm_flat & (z_primary <= float(min_z))
    above_mask = vm_flat & (z_primary >= float(max_z))

    act_idx = torch.nonzero(tok_active, as_tuple=False).squeeze(-1)
    N_act = int(act_idx.shape[0])

    ref_sq_t = (
        g_ref_mb.float().pow(2).sum(dim=-1).reshape(n_probes, T_mb)[:, vm_flat].sum(dtype=torch.float64)
        if g_ref_mb is not None
        else torch.zeros((), dtype=torch.float64, device=dev)
    )

    if N_act == 0:
        v_cnt, b_cnt, a_cnt, stock_sq = torch.stack([
            vm_flat.sum(dtype=torch.float64),
            below_mask.sum(dtype=torch.float64),
            above_mask.sum(dtype=torch.float64),
            ref_sq_t,
        ]).tolist()
        if v_cnt == 0.0:
            return None, {}
        pair_zeros = {f"in{i}_out{j}": 0.0 for i in range(b_in) for j in range(b_out)}
        stats: dict[str, Any] = {
            "valid_tokens": float(v_cnt),
            "active_tokens": 0.0,
            "active_pairs": 0.0,
            "active_expert_evals": 0.0,
            "below_min_z_tokens": float(b_cnt),
            "above_max_z_tokens": float(a_cnt),
            "nonzero_grad_active_tokens": 0.0,
            "pred_flip_kl_sum_gated": 0.0,
            "pred_flip_kl_1x1_sum_gated": 0.0,
            "sum_D_active": 0.0,
            "sum_lam_active": 0.0,
            "max_lam_active": 0.0,
            "max_D_active": 0.0,
            "max_S_top_over_S_new": 1.0,
            "sum_delta_g_sq": 0.0,
            "sum_stock_g_sq": float(stock_sq),
            "sum_total_g_sq": float(stock_sq),
            "sum_cross_g_dot": 0.0,
            "pair_pred_kl_sum": dict(pair_zeros),
            "pair_active_cnt": dict(pair_zeros),
        }
        return None, stats

    pa_act = pair_active.index_select(0, act_idx)
    in_idx_act = in_idx.index_select(0, act_idx)
    out_idx_act = out_idx.index_select(0, act_idx)
    need_in = pa_act.any(dim=2)
    need_out = pa_act.any(dim=1)

    xh_flat = xh.reshape(T_mb, -1)
    xh_act = xh_flat.index_select(0, act_idx)
    g_act = g_ex_all.reshape(n_probes, T_mb, -1).index_select(1, act_idx).float()

    scores_act = scores.index_select(0, act_idx)
    scores_topk_act = scores_act.gather(1, top_idx.index_select(0, act_idx)[:, :K]).double()
    s_base_act = scores_topk_act[:, : K - b_in].sum(dim=-1)
    s_in_act = scores_topk_act[:, in_ranks]
    s_out_act = scores_act.gather(1, out_idx_act).double()
    S_top_act = (s_base_act + s_in_act.sum(dim=-1)).clamp_min(1e-12)

    if b_in == 1:
        s_keep_act = s_base_act.unsqueeze(-1)
    else:
        s_keep_cols = []
        for i in range(b_in):
            other_sum = sum(s_in_act[:, k] for k in range(b_in) if k != i)
            s_keep_cols.append(s_base_act + other_sum)
        s_keep_act = torch.stack(s_keep_cols, dim=-1)

    S_new_pairs = s_keep_act.unsqueeze(2) + s_out_act.unsqueeze(1)

    if b_in == 1 and b_out == 1:
        both_x = torch.cat([xh_act, xh_act], dim=0)
        both_e = torch.cat([in_idx_act[:, 0], out_idx_act[:, 0]], dim=0)
        both_y = _eval_selected_experts_single(ex_mod, both_x, both_e)
        y_K_act, y_K1_act = both_y[:N_act], both_y[N_act:]
        y_old_act = (
            y_ex_out.reshape(T_mb, -1).index_select(0, act_idx).float()
            if y_ex_out is not None else None
        )
        dy_exact_act = compute_exact_swap_delta(
            y_old=y_old_act,
            y_K=y_K_act,
            y_K1=y_K1_act,
            s_keep_sum=s_keep_act[:, 0],
            s_K=s_in_act[:, 0],
            s_K1=s_out_act[:, 0],
            scale=scale,
            renorm=renorm,
        )
        dot_p_pairs = (g_act * dy_exact_act.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)[:, :, None, None]
        n_ex_evals = 2 * N_act
        del both_x, both_e, both_y, y_K_act, y_K1_act, dy_exact_act
    else:
        v_in, n_ev_in = _eval_and_dot_active_experts(
            ex_mod=ex_mod, xh_act=xh_act, g_act=g_act, idx_slots=in_idx_act, need_mask=need_in,
        )
        v_out, n_ev_out = _eval_and_dot_active_experts(
            ex_mod=ex_mod, xh_act=xh_act, g_act=g_act, idx_slots=out_idx_act, need_mask=need_out,
        )
        n_ex_evals = n_ev_in + n_ev_out
        if renorm:
            if y_ex_out is None:
                raise ValueError("router_stein: y_ex_out is required for exact_renorm swap delta when renorm=True")
            y_old_act = y_ex_out.reshape(T_mb, -1).index_select(0, act_idx).float()
            u_old = (g_act * y_old_act.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)
            valid_new = S_new_pairs > 1e-12
            S_new_safe = torch.where(valid_new, S_new_pairs, torch.ones_like(S_new_pairs))
            alpha_y = torch.where(
                valid_new, (s_in_act.unsqueeze(2) - s_out_act.unsqueeze(1)) / S_new_safe, torch.full_like(S_new_pairs, -1.0)
            )
            w_out = torch.where(valid_new, (scale * s_out_act.unsqueeze(1)) / S_new_safe, torch.zeros_like(S_new_pairs))
            w_in = torch.where(valid_new, (scale * s_in_act.unsqueeze(2)) / S_new_safe, torch.zeros_like(S_new_pairs))
            dot_p_pairs = (
                alpha_y.unsqueeze(0) * u_old[:, :, None, None]
                + w_out.unsqueeze(0) * v_out[:, :, None, :]
                - w_in.unsqueeze(0) * v_in[:, :, :, None]
            )
        else:
            dot_p_pairs = (
                (scale * s_out_act.unsqueeze(1)).unsqueeze(0) * v_out[:, :, None, :]
                - (scale * s_in_act.unsqueeze(2)).unsqueeze(0) * v_in[:, :, :, None]
            )

    bn = str(boundary_norm or DEFAULT_ROUTER_BOUNDARY_NORM).strip().lower()
    if bn not in VALID_ROUTER_BOUNDARY_NORMS:
        raise ValueError(f"router_stein: boundary_norm must be one of {VALID_ROUTER_BOUNDARY_NORMS}, got {boundary_norm!r}")
    lam_scale = (1.0 / math.sqrt(float(b_in * b_out))) if (bn == "auto" and (b_in * b_out) > 1) else 1.0

    zeros_p = torch.zeros_like(S_new_pairs)
    D_pairs = torch.where(pa_act, 0.5 * (dot_p_pairs ** 2).mean(dim=0), zeros_p)
    m_act = m_pairs.index_select(0, act_idx).double()
    z_act = m_act / sigma_f
    phi_pdf = torch.exp(-0.5 * z_act * z_act) * _INV_SQRT_2PI
    lam_raw = D_pairs * m_act * phi_pdf / (2.0 * (sigma_f ** 3))
    lam_pairs = torch.where(pa_act, (lam_scale * lam_raw) if lam_scale != 1.0 else lam_raw, zeros_p)

    b_act = act_idx // Si
    row_counts = torch.bincount(b_act, minlength=bs_cur).tolist()
    signs = torch.empty((n_probes, N_act, b_in, b_out), dtype=torch.float64, device=dev)
    off = 0
    for r_loc, n_r in enumerate(row_counts):
        if n_r == 0:
            continue
        gid = int(row_global_ids[r_loc])
        rng_seed = (int(base_seed) + 1000003 * (int(l_i) + 1) + 1009 * gid) & 0x7FFFFFFF
        gen = torch.Generator(device=dev).manual_seed(rng_seed)
        if b_in == 1 and b_out == 1:
            s_r = (
                torch.randint(0, 2, (n_probes, n_r), device=dev, generator=gen, dtype=torch.int8).double() * 2.0 - 1.0
            ).view(n_probes, n_r, 1, 1)
        else:
            s_r = (
                torch.randint(0, 2, (n_probes, n_r, b_in, b_out), device=dev, generator=gen, dtype=torch.int8).double() * 2.0
                - 1.0
            )
        signs[:, off : off + n_r, :, :] = s_r
        off += n_r

    coeff_pairs = torch.where(
        pa_act.unsqueeze(0),
        signs * torch.sqrt((2.0 * lam_pairs).clamp_min(0.0)).unsqueeze(0),
        torch.zeros_like(signs),
    )

    g_choice_in = coeff_pairs.sum(dim=-1)
    g_choice_out = -coeff_pairs.sum(dim=-2)
    g_choice_bnd = torch.cat([g_choice_in, g_choice_out], dim=-1).float()
    bnd_idx = torch.cat([in_idx_act, out_idx_act], dim=-1)

    g_choice_full = torch.zeros((n_probes, N_act, E), dtype=torch.float32, device=dev)
    g_choice_full.scatter_(2, bnd_idx.unsqueeze(0).expand(n_probes, -1, -1), g_choice_bnd)
    if mode_tag == "sigmoid":
        g_z_full = g_choice_full * (scores_act * (1.0 - scores_act)).unsqueeze(0)
    elif mode_tag == "linear":
        g_z_full = g_choice_full
    elif mode_tag == "softmax_prob":
        sc_u = scores_act.unsqueeze(0)
        g_z_full = sc_u * (g_choice_full - (g_choice_full * sc_u).sum(dim=-1, keepdim=True))
    else:
        raise ValueError(f"router_stein: unsupported mode_tag {mode_tag!r}")

    delta_g_gate_act = torch.matmul(g_z_full, gate.weight.detach().float())
    del g_choice_full, g_z_full

    delta_g_gate_flat = torch.zeros((n_probes, T_mb, D_gate), dtype=x_gate_in.dtype, device=dev)
    delta_g_gate_flat[:, act_idx, :] = delta_g_gate_act.to(x_gate_in.dtype)
    delta_g_gate = delta_g_gate_flat.reshape(n_probes, *x_gate_in.shape)

    phi_cdf = 0.5 * torch.erfc(z_act * _INV_SQRT_2)
    pred_kl_unnorm = torch.where(pa_act, D_pairs * phi_cdf, zeros_p)
    pred_kl_pairs = (lam_scale * pred_kl_unnorm) if lam_scale != 1.0 else pred_kl_unnorm
    if renorm:
        valid_new = S_new_pairs > 1e-12
        s_ratio_mat = torch.where(
            pa_act & valid_new,
            S_top_act[:, None, None] / torch.where(valid_new, S_new_pairs, torch.ones_like(S_new_pairs)),
            torch.ones_like(S_new_pairs),
        )
        s_ratio_t = s_ratio_mat.max()
    else:
        s_ratio_t = torch.ones((), dtype=torch.float64, device=dev)

    scalar_list: list[torch.Tensor] = [
        torch.isfinite(lam_pairs).all().double(),
        torch.isfinite(delta_g_gate_act).all().double(),
        vm_flat.sum(dtype=torch.float64),
        pa_act.sum(dtype=torch.float64),
        below_mask.sum(dtype=torch.float64),
        above_mask.sum(dtype=torch.float64),
        (D_pairs.sum(dim=(1, 2)) > 0.0).sum(dtype=torch.float64),
        pred_kl_pairs.sum(dtype=torch.float64),
        pred_kl_unnorm[:, 0, 0].sum(dtype=torch.float64),
        D_pairs.sum(dtype=torch.float64),
        D_pairs.max().double(),
        lam_pairs.sum(dtype=torch.float64),
        lam_pairs.max().double(),
        s_ratio_t.double(),
        ref_sq_t,
        delta_g_gate_act.pow(2).sum(dtype=torch.float64),
    ]
    pair_kl_slot = pred_kl_pairs.sum(dim=0).reshape(-1)
    pair_cnt_slot = pa_act.sum(dim=0, dtype=torch.float64).reshape(-1)
    all_vals = torch.cat([torch.stack(scalar_list), pair_kl_slot, pair_cnt_slot]).tolist()

    (
        lam_ok_f, dg_ok_f, v_cnt, n_act_pairs, b_cnt, a_cnt, nz_cnt,
        pred_kl_gated, pred_kl_1x1_gated, sum_D_act, max_D_act,
        sum_lam_act, max_lam_act, max_s_ratio, stock_g_sq_all, delta_sq,
    ) = all_vals[:16]
    n_slots = b_in * b_out
    pair_kl_vals = all_vals[16 : 16 + n_slots]
    pair_cnt_vals = all_vals[16 + n_slots : 16 + 2 * n_slots]

    if lam_ok_f < 0.5:
        raise RuntimeError(f"router_stein: non-finite Stein lambda at layer {l_i}")
    if dg_ok_f < 0.5:
        raise RuntimeError(f"router_stein: non-finite delta_g_gate at layer {l_i}")

    pair_pred_kl_sum: dict[str, float] = {}
    pair_active_cnt: dict[str, float] = {}
    for i in range(b_in):
        for j in range(b_out):
            key = f"in{i}_out{j}"
            idx_flat = i * b_out + j
            pair_pred_kl_sum[key] = float(pair_kl_vals[idx_flat])
            pair_active_cnt[key] = float(pair_cnt_vals[idx_flat])

    stats = {
        "valid_tokens": float(v_cnt),
        "active_tokens": float(N_act),
        "active_pairs": float(n_act_pairs),
        "active_expert_evals": float(n_ex_evals),
        "below_min_z_tokens": float(b_cnt),
        "above_max_z_tokens": float(a_cnt),
        "nonzero_grad_active_tokens": float(nz_cnt),
        "pred_flip_kl_sum_gated": float(pred_kl_gated),
        "pred_flip_kl_1x1_sum_gated": float(pred_kl_1x1_gated),
        "sum_D_active": float(sum_D_act),
        "sum_lam_active": float(sum_lam_act),
        "max_lam_active": float(max_lam_act),
        "max_D_active": float(max_D_act),
        "max_S_top_over_S_new": float(max_s_ratio),
        "sum_delta_g_sq": float(delta_sq),
        "sum_stock_g_sq": float(stock_g_sq_all),
        "sum_total_g_sq": float(stock_g_sq_all),
        "sum_cross_g_dot": 0.0,
        "pair_pred_kl_sum": pair_pred_kl_sum,
        "pair_active_cnt": pair_active_cnt,
    }
    return delta_g_gate, stats


def compute_stein_microbatch_gate_grad(
    *,
    stein_cfg: SteinRouterConfig,
    arch: Any,
    lmod: nn.Module,
    ex_mod: nn.Module,
    l_i: int,
    yb: torch.Tensor,
    ex_out_live: torch.Tensor,
    gate_in_entry: tuple[torch.Tensor, torch.Tensor | None],
    G_mb: torch.Tensor,
    g_ex_all: torch.Tensor,
    xh: torch.Tensor,
    vm_mb: torch.Tensor,
    row_global_ids: list[int],
    base_seed: int,
    y_ex_out: torch.Tensor | None,
    cur_p_box: list[int],
    dev: torch.device,
    prev_det: bool,
    prev_warn: bool,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Run the cheap MoE-tail VJP (never entering attention/experts) and compute ``delta_g_gate``."""
    n_probes, bs_cur, Si = int(G_mb.shape[0]), int(G_mb.shape[1]), int(G_mb.shape[2])
    cur_p_box[0] = -1
    for p_idx in range(n_probes):
        (g_ex_p,) = torch.autograd.grad(
            yb, (ex_out_live,), grad_outputs=G_mb[p_idx], retain_graph=True,
        )
        g_ex_all[p_idx].copy_(g_ex_p.detach().reshape(bs_cur, Si, -1))
        del g_ex_p
    if dev.type == "cuda":
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
    delta_g_gate, stats = compute_stein_rademacher_gate_grad(
        arch=arch, lmod=lmod, ex_mod=ex_mod, l_i=l_i,
        x_gate_in=gate_in_entry[0], g_ex_all=g_ex_all, xh=xh, vm_mb=vm_mb,
        sigma_l=stein_cfg.sigma_by_layer[l_i], row_global_ids=row_global_ids, base_seed=base_seed,
        min_z=stein_cfg.min_z, max_z=stein_cfg.max_z,
        boundary_in=stein_cfg.boundary_in, boundary_out=stein_cfg.boundary_out,
        boundary_norm=stein_cfg.boundary_norm,
        y_ex_out=y_ex_out, extra_bias=gate_in_entry[1], g_ref_mb=G_mb,
    )
    if dev.type == "cuda":
        torch.use_deterministic_algorithms(True, warn_only=False)
    return delta_g_gate, stats


def inject_stein_rademacher_router_vjp(
    *,
    arch: Any,
    lmod: nn.Module,
    ex_mod: nn.Module,
    l_i: int,
    xb: torch.Tensor,
    G_mb: torch.Tensor,
    g_ex_all: torch.Tensor,
    xh: torch.Tensor,
    vm_mb: torch.Tensor,
    sigma_l: float,
    row_global_ids: list[int],
    base_seed: int,
    min_z: float = DEFAULT_STEIN_MIN_Z,
    max_z: float = DEFAULT_STEIN_MAX_Z,
    boundary_in: int = DEFAULT_ROUTER_BOUNDARY_IN,
    boundary_out: int = DEFAULT_ROUTER_BOUNDARY_OUT,
    boundary_norm: str = DEFAULT_ROUTER_BOUNDARY_NORM,
    y_ex_out: torch.Tensor | None = None,
    diag_acc: SteinRouterDiagAccumulator | None = None,
) -> dict[str, Any]:
    """Pointwise shortcut-MoE wrapper adding router-flip VJP directly into ``G_mb`` in-place."""
    n_probes, bs_cur, Si, W_dim = int(G_mb.shape[0]), int(G_mb.shape[1]), int(G_mb.shape[2]), int(G_mb.shape[3])
    T_mb = bs_cur * Si
    if float(sigma_l) <= 1e-12 or T_mb == 0:
        return {}

    with torch.no_grad():
        if hasattr(lmod, "shortcut_moe_reader") and hasattr(lmod, "shortcut_moe_pre_norm"):
            routed_in = lmod.shortcut_moe_pre_norm(lmod.shortcut_moe_reader(xb.detach()))
        elif hasattr(lmod, "shortcut_moe_pre_norm"):
            routed_in = lmod.shortcut_moe_pre_norm(xb.detach())
        else:
            routed_in = xb.detach()

    delta_g_gate, stats = compute_stein_rademacher_gate_grad(
        arch=arch, lmod=lmod, ex_mod=ex_mod, l_i=l_i,
        x_gate_in=routed_in.float(), g_ex_all=g_ex_all, xh=xh, vm_mb=vm_mb,
        sigma_l=sigma_l, row_global_ids=row_global_ids, base_seed=base_seed,
        min_z=min_z, max_z=max_z,
        boundary_in=boundary_in, boundary_out=boundary_out, boundary_norm=boundary_norm,
        y_ex_out=y_ex_out, g_ref_mb=G_mb,
    )
    if delta_g_gate is None:
        if diag_acc is not None and stats:
            diag_acc.add(l_i, float(sigma_l), stats)
        return stats

    xb_f32 = xb.detach().float().requires_grad_(True)
    with torch.enable_grad():
        if hasattr(lmod, "shortcut_moe_reader") and hasattr(lmod, "shortcut_moe_pre_norm"):
            routed_f32 = lmod.shortcut_moe_pre_norm(lmod.shortcut_moe_reader(xb_f32))
        elif hasattr(lmod, "shortcut_moe_pre_norm"):
            routed_f32 = lmod.shortcut_moe_pre_norm(xb_f32)
        else:
            routed_f32 = xb_f32

    delta_g_xb = torch.empty((n_probes, bs_cur, Si, W_dim), dtype=torch.float32, device=G_mb.device)
    for p_idx in range(n_probes):
        (dx_p,) = torch.autograd.grad(
            routed_f32, (xb_f32,), grad_outputs=delta_g_gate[p_idx].float(),
            retain_graph=(p_idx < n_probes - 1),
        )
        delta_g_xb[p_idx].copy_(dx_p.detach())

    with torch.no_grad():
        g_stock_f = G_mb.float()
        delta_sq, cross_dot = torch.stack([
            delta_g_xb.pow(2).sum(dtype=torch.float64),
            (g_stock_f * delta_g_xb).sum(dtype=torch.float64),
        ]).tolist()
        stock_sq = float(stats["sum_stock_g_sq"])
        stats["sum_delta_g_sq"] = float(delta_sq)
        stats["sum_cross_g_dot"] = float(cross_dot)
        stats["sum_total_g_sq"] = float(stock_sq + delta_sq + 2.0 * cross_dot)
        G_mb.copy_((g_stock_f + delta_g_xb).to(G_mb.dtype))

    if diag_acc is not None:
        diag_acc.add(l_i, float(sigma_l), stats)
    return stats

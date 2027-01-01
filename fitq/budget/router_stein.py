# SPDX-License-Identifier: Apache-2.0
"""Calibrated Stein-weight Rademacher router-flip pricing for FITQ 2.0 fisher_sens.

At each MoE layer l with operating router-margin noise sigma_l = RMS(d(choice_K - choice_{K+1}))
(auto-calibrated inline during chunk 1's forward pass via a lightweight shadow forward using
FITQ's measured distortion ladder, or optionally overridden via --router-sigma-json):
for valid tokens inside the boundary band (min_z * sigma_l < m < max_z * sigma_l):
  - Evaluates the boundary pair (E_K(xh), E_{K+1}(xh)) on active_mask tokens only and computes
    the exact renormalized swap delta y_new - y_old:
        dy_exact = ((s_K - s_{K+1}) / S_new) * y_old
                   + (scale / S_new) * (s_{K+1} * E_{K+1}(xh) - s_K * E_K(xh))
        (or scale * (s_{K+1} * E_{K+1} - s_K * E_K) for unnormalized routers)
  - Computes single-swap flip damage in exact nats:
        D = (1 / P) * sum_{p=0}^{P-1} 0.5 * (<g_ex_all[p], dy_exact>)^2
  - Computes the exact Stein marginal weight w.r.t. upstream margin variance sigma_l^2:
        lambda = D * m * phi(m / sigma_l) / (2.0 * sigma_l^3)
  - Draws independent Rademacher signs s_{p, t, l} in {-1, +1} per (probe, token, layer)
  - Propagates delta_g_choice_diff = s * sqrt(2.0 * lambda) through
        v_t = d(choice_K - choice_{K+1}) / d(xb_t)
    into G_mb[p] in-place, so that for every upstream perturbation delta_m = <v_t, delta_xb_t>:
        0.5 * E_s[(a_stock + delta_a)^2] = 0.5 * a_stock^2 + sum_t lambda_t * delta_m_t^2.
"""
from __future__ import annotations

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
DEFAULT_STEIN_MIN_Z: float = 0.15
DEFAULT_STEIN_MAX_Z: float = 3.5
DEFAULT_ROUTER_TARGET_BPW: float = 2.8
DEFAULT_ROUTER_CORE_BPW: float = 6.0
DEFAULT_ROUTER_CALIB_ROWS: int = 8
DEFAULT_ROUTER_NOISE_MODE: str = "weight_rms"
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)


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


@dataclass
class SteinRouterConfig:
    mode: str = "off"
    sigma_by_layer: dict[int, float] = field(default_factory=dict)
    min_z: float = DEFAULT_STEIN_MIN_Z
    max_z: float = DEFAULT_STEIN_MAX_Z
    sigma_source: str = "inline_shadow"  # "inline_shadow" or "json"
    target_bpw: float = DEFAULT_ROUTER_TARGET_BPW
    core_bpw: float = DEFAULT_ROUTER_CORE_BPW
    calib_rows: int = DEFAULT_ROUTER_CALIB_ROWS
    noise_mode: str = DEFAULT_ROUTER_NOISE_MODE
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
            "r": 1,
            "min_z": float(self.min_z),
            "max_z": float(self.max_z),
            "sigma_source": str(self.sigma_source),
            "n_sigma_layers": len(self.sigma_by_layer),
        }
        if self.sigma_source == "json":
            meta["sigma_json"] = str(self.sigma_json_path) if self.sigma_json_path else None
        else:
            meta["target_bpw"] = float(self.target_bpw)
            meta["core_bpw"] = float(self.core_bpw)
            meta["calib_rows"] = int(self.calib_rows)
            meta["noise_mode"] = str(self.noise_mode)
        return meta


def load_router_sigma_json(path: Path | str) -> dict[int, float]:
    """Load per-layer operating router-margin noise ``sigma_l`` from JSON (``sigma_by_layer`` or flat map)."""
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


class InlineShadowSigmaCalibrator:
    """Zero-extra-pass inline operating-noise calibrator for ``sigma_l = RMS(d(choice_K - choice_{K+1}))``.

    Runs on a deterministic stratified canary slice (default 8 rows from the global calibration panel,
    identical across single-GPU and multi-host sharded runs) during chunk 1's forward pass while each
    layer is already resident on GPU. Propagates a shadow activation buffer ``x_shadow`` through the
    real model with zero-mean Gaussian quantization noise derived from ``FITQ20_LADDER``:
      - ``embed_tokens``: ``int8row`` (``8.0 bpw``)
      - Quantized non-expert core linears (excluding exact routers/norms/unquantized projections):
        Hadamard-isotropic weight noise ``std(dy_i) = sqrt(mse(core_bpw)) * rms(x) * ||W_i||_2``
      - Routed MoE expert module ``ex_mod``: output-RMS noise ``sqrt(mse(target_bpw)) * rms(y)``
    Because ``lmod`` executes its real ``gate`` on ``x_shadow``, downstream discrete routing flips
    compound naturally along depth without requiring any pre-existing quantized checkpoint.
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
        noise_mode: str = DEFAULT_ROUTER_NOISE_MODE,
        seed: int = 0,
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
    ) -> None:
        assert self.x_shadow is not None, "InlineShadowSigmaCalibrator not initialized"
        if getattr(lmod, "_fitq_noop_passthrough", False):
            return

        # 1. At MoE layers, measure operating margin noise sigma_l BEFORE advancing x_shadow.
        if has_fused_ex and ex_mod is not None:
            x_clean_l = h_clean_before[: self.n_cal, : self.s_cal].to(device=self.dev, dtype=self.dtype)
            x_sh_l = self.x_shadow
            dm_sq_sum = 0.0
            n_tok_tot = 0
            any_flip_cnt = 0
            tot_flips = 0
            for i in range(0, self.n_cal, self.fwd_bs):
                j = min(self.n_cal, i + self.fwd_bs)
                Si = max(self.cal_row_lens[i:j])
                vm_b = self.cal_vm[i:j, :Si].reshape(-1)
                c_cl, _sc_cl, gate = _compute_router_choice_and_scores(lmod, arch, x_clean_l[i:j, :Si])
                c_sh, _sc_sh, _ = _compute_router_choice_and_scores(lmod, arch, x_sh_l[i:j, :Si])
                K = int(gate.top_k)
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
                }

        # 2. Advance x_shadow through lmod with temporary quantization-noise hooks (removed in finally).
        gate_mod = getattr(lmod, "gate", None)
        if gate_mod is None and hasattr(arch, "router"):
            try:
                gate_mod = arch.router(lmod)
            except Exception:
                gate_mod = None

        handles: list[Any] = []
        hook_counter = [0]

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
                if quantized_linear_keys is not None:
                    full_key = f"{pref}.{name}" if pref else name
                    if full_key not in quantized_linear_keys and f"{full_key}.weight" not in quantized_linear_keys:
                        continue
                mod_idx += 1
                handles.append(mod.register_forward_hook(_make_linear_hook(self.eta_core, mod_idx)))
        if has_fused_ex and ex_mod is not None:
            handles.append(ex_mod.register_forward_hook(_make_ex_hook(self.eta_moe)))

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


class SteinRouterDiagAccumulator:
    """Per-layer streaming diagnostic accumulator for Stein-Rademacher router-flip pricing."""

    def __init__(self, cfg: SteinRouterConfig) -> None:
        self.cfg = cfg
        self.layers: dict[int, dict[str, float]] = {}

    def _rec(self, l_i: int, sigma_l: float) -> dict[str, float]:
        r = self.layers.get(l_i)
        if r is None:
            r = self.layers[l_i] = {
                "layer": int(l_i),
                "sigma_l": float(sigma_l),
                "valid_tokens": 0.0,
                "active_tokens": 0.0,
                "below_min_z_tokens": 0.0,
                "above_max_z_tokens": 0.0,
                "nonzero_grad_active_tokens": 0.0,
                "pred_flip_kl_sum_gated": 0.0,
                "sum_D_active": 0.0,
                "sum_lam_active": 0.0,
                "max_lam_active": 0.0,
                "max_D_active": 0.0,
                "max_S_top_over_S_new": 1.0,
                "sum_delta_g_sq": 0.0,
                "sum_stock_g_sq": 0.0,
                "sum_total_g_sq": 0.0,
                "sum_cross_g_dot": 0.0,
            }
        return r

    def add(self, l_i: int, sigma_l: float, stats: dict[str, float]) -> None:
        r = self._rec(l_i, sigma_l)
        for k, v in stats.items():
            if k.startswith("max_"):
                r[k] = max(r[k], float(v))
            elif k in r:
                r[k] += float(v)

    def summarize(self, total_scored_tokens: float) -> dict[str, Any]:
        denom_sc = max(1.0, float(total_scored_tokens))
        per_layer: list[dict[str, Any]] = []
        tot_pred_gated = 0.0
        tot_valid = 0.0
        tot_active = 0.0
        for li in sorted(self.layers.keys()):
            r = self.layers[li]
            vt = max(1.0, r["valid_tokens"])
            at = max(1.0, r["active_tokens"])
            stock_sq = r["sum_stock_g_sq"]
            delta_sq = r["sum_delta_g_sq"]
            tot_sq = r["sum_total_g_sq"]
            pred_gated_nt = r["pred_flip_kl_sum_gated"] / denom_sc
            tot_pred_gated += pred_gated_nt
            tot_valid += r["valid_tokens"]
            tot_active += r["active_tokens"]
            per_layer.append({
                "layer": int(li),
                "sigma_l": r["sigma_l"],
                "valid_tokens": int(round(r["valid_tokens"])),
                "active_tokens": int(round(r["active_tokens"])),
                "active_frac": r["active_tokens"] / vt,
                "below_min_z_frac": r["below_min_z_tokens"] / vt,
                "above_max_z_frac": r["above_max_z_tokens"] / vt,
                "nonzero_grad_active_frac": r["nonzero_grad_active_tokens"] / vt,
                "pred_flip_kl_gated_nats": pred_gated_nt,
                "mean_D_active": r["sum_D_active"] / at,
                "max_D_active": r["max_D_active"],
                "mean_lam_active": r["sum_lam_active"] / at,
                "max_lam_active": r["max_lam_active"],
                "max_S_top_over_S_new": r["max_S_top_over_S_new"],
                "delta_g_norm_over_stock_g_norm": math.sqrt(delta_sq / stock_sq) if stock_sq > 0.0 else 0.0,
                "delta_g_sq_over_stock_g_sq": (delta_sq / stock_sq) if stock_sq > 0.0 else 0.0,
                "total_g_sq_over_stock_g_sq": (tot_sq / stock_sq) if stock_sq > 0.0 else 1.0,
                "cross_cos_delta_stock": (
                    r["sum_cross_g_dot"] / math.sqrt(max(delta_sq * stock_sq, 1e-30))
                    if (delta_sq > 0.0 and stock_sq > 0.0) else 0.0
                ),
            })
        return {
            "config": self.cfg.metadata(),
            "sigma_by_layer": {str(k): float(v) for k, v in sorted(self.cfg.sigma_by_layer.items())},
            "total_scored_tokens": int(round(total_scored_tokens)),
            "mean_active_frac": (tot_active / max(1.0, tot_valid)),
            "total_pred_flip_kl_gated_nats": tot_pred_gated,
            "layers": per_layer,
        }


def _compute_router_choice_and_scores(
    lmod: nn.Module,
    arch: Any,
    x_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, nn.Module]:
    """Compute FP32 ``(choice, scores, gate_mod)`` pointwise from layer input ``x_in``."""
    gate = getattr(lmod, "gate", None)
    if gate is None and hasattr(arch, "router"):
        gate = arch.router(lmod)
    if gate is None:
        raise RuntimeError(f"router_stein: could not locate gate module on {type(lmod).__name__}")

    if hasattr(lmod, "shortcut_moe_reader") and hasattr(lmod, "shortcut_moe_pre_norm"):
        routed_in = lmod.shortcut_moe_pre_norm(lmod.shortcut_moe_reader(x_in))
    elif hasattr(lmod, "shortcut_moe_pre_norm"):
        routed_in = lmod.shortcut_moe_pre_norm(x_in)
    else:
        routed_in = x_in

    logits = F.linear(routed_in.reshape(-1, routed_in.shape[-1]).float(), gate.weight.float())
    tc = getattr(arch, "tc", None)
    bias_space = getattr(tc, "router_bias_space", None)
    scoring_func = getattr(tc, "scoring_func", None) or getattr(gate, "scoring_func", None)
    bias_t = getattr(gate, "router_biases", None)
    if bias_t is None:
        bias_t = getattr(gate, "e_score_correction_bias", None)

    if bias_space == "score":
        scores = logits.sigmoid()
        choice = scores + bias_t.float() if bias_t is not None else scores
    elif bias_space == "logit":
        scores = logits.sigmoid()
        choice = logits + bias_t.float() if bias_t is not None else logits
    elif bias_space in ("softmax", "softmax_prob") or (
        bias_space is None and (scoring_func == "softmax" or (scoring_func is None and bias_t is None))
    ):
        scores = F.softmax(logits, dim=-1)
        choice = scores if bias_space == "softmax_prob" else logits
    elif bias_space is None:
        scores = logits.sigmoid()
        choice = scores + bias_t.float() if bias_t is not None else scores
    else:
        raise ValueError(f"router_stein: unsupported router_bias_space {bias_space!r}")
    return choice, scores, gate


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
    """Exact MoE expert-output swap delta ``y_new - y_old`` when expert K swaps to expert K+1.

    For renormalized top-K routing (``w_e = scale * s_e / S_top``, ``S_top = s_keep_sum + s_K``,
    ``S_new = s_keep_sum + s_K1``):
        y_new - y_old = ((s_K - s_{K+1}) / S_new) * y_old
                        + (scale / S_new) * (s_{K+1} * E_{K+1} - s_K * E_K).

    Uses FP64 scalar weights to avoid ``(S_top / S_new) - 1`` cancellation when ``s_K ~ s_{K+1}``.
    When ``S_new <= 1e-12``, returns ``-y_old`` cleanly. For unnormalized routing (``renorm=False``),
    returns ``scale * (s_{K+1} * E_{K+1} - s_K * E_K)``.
    """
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
    y_ex_out: torch.Tensor | None = None,
    diag_acc: SteinRouterDiagAccumulator | None = None,
) -> dict[str, float]:
    """Compute Stein-weight Rademacher router-flip VJP (exact renorm swap delta) and add to ``G_mb`` in-place.

    Evaluates boundary experts only on ``active_mask`` tokens (``min_z < m / sigma_l < max_z``)
    and batches finiteness guards and all diagnostic reductions into a single device-to-host sync.
    """
    n_probes, bs_cur, Si, W_dim = int(G_mb.shape[0]), int(G_mb.shape[1]), int(G_mb.shape[2]), int(G_mb.shape[3])
    T_mb = bs_cur * Si
    dev = G_mb.device
    sigma_f = float(sigma_l)
    if sigma_f <= 1e-12 or T_mb == 0:
        return {}

    vm_flat = vm_mb.reshape(-1).to(device=dev, dtype=torch.bool)

    with torch.no_grad():
        choice, scores, gate = _compute_router_choice_and_scores(lmod, arch, xb.detach())
        K = int(gate.top_k)
        scale = float(getattr(gate, "routed_scaling_factor", 1.0))
        renorm = bool(getattr(gate, "norm_topk_prob", True))
        top_vals, top_idx = topk_lowest(choice, K + 1)
        idx_K = top_idx[:, K - 1]
        idx_K1 = top_idx[:, K]
        m = (top_vals[:, K - 1] - top_vals[:, K]).clamp_min(0.0)
        z_norm = m / sigma_f

        active_mask = vm_flat & (z_norm > float(min_z)) & (z_norm < float(max_z))
        below_mask = vm_flat & (z_norm <= float(min_z))
        above_mask = vm_flat & (z_norm >= float(max_z))

        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        N_act = int(act_idx.shape[0])

        if N_act == 0:
            v_cnt, b_cnt, a_cnt, stock_sq = torch.stack([
                vm_flat.sum(dtype=torch.float64),
                below_mask.sum(dtype=torch.float64),
                above_mask.sum(dtype=torch.float64),
                G_mb.float().pow(2).sum(dim=-1).reshape(n_probes, T_mb)[:, vm_flat].sum(dtype=torch.float64),
            ]).tolist()
            if v_cnt == 0.0:
                return {}
            stats: dict[str, float] = {
                "valid_tokens": float(v_cnt),
                "active_tokens": 0.0,
                "below_min_z_tokens": float(b_cnt),
                "above_max_z_tokens": float(a_cnt),
                "nonzero_grad_active_tokens": 0.0,
                "pred_flip_kl_sum_gated": 0.0,
                "sum_D_active": 0.0,
                "sum_lam_active": 0.0,
                "max_lam_active": 0.0,
                "max_D_active": 0.0,
                "max_S_top_over_S_new": 1.0,
                "sum_delta_g_sq": 0.0,
                "sum_stock_g_sq": float(stock_sq),
                "sum_total_g_sq": float(stock_sq),
                "sum_cross_g_dot": 0.0,
            }
            if diag_acc is not None:
                diag_acc.add(l_i, sigma_f, stats)
            return stats

        xh_flat = xh.reshape(T_mb, -1)
        xh_act = xh_flat.index_select(0, act_idx)
        idx_K_act = idx_K.index_select(0, act_idx)
        idx_K1_act = idx_K1.index_select(0, act_idx)
        both_x = torch.cat([xh_act, xh_act], dim=0)
        both_e = torch.cat([idx_K_act, idx_K1_act], dim=0)
        both_y = _eval_selected_experts_single(ex_mod, both_x, both_e)
        y_K_act, y_K1_act = both_y[:N_act], both_y[N_act:]

        scores_act = scores.index_select(0, act_idx)
        scores_topk_act = scores_act.gather(1, top_idx.index_select(0, act_idx)[:, :K]).double()
        s_keep_sum_act = scores_topk_act[:, : K - 1].sum(dim=-1)
        s_K_act = scores_topk_act[:, K - 1]
        s_K1_act = scores_act.gather(1, idx_K1_act[:, None]).squeeze(-1).double()
        S_top_act = (s_keep_sum_act + s_K_act).clamp_min(1e-12)
        S_new_act = s_keep_sum_act + s_K1_act

        y_old_act = (
            y_ex_out.reshape(T_mb, -1).index_select(0, act_idx).float()
            if y_ex_out is not None else None
        )
        dy_exact_act = compute_exact_swap_delta(
            y_old=y_old_act,
            y_K=y_K_act,
            y_K1=y_K1_act,
            s_keep_sum=s_keep_sum_act,
            s_K=s_K_act,
            s_K1=s_K1_act,
            scale=scale,
            renorm=renorm,
        )

        g_act = g_ex_all.reshape(n_probes, T_mb, -1).index_select(1, act_idx).float()
        dot_p_act = (g_act * dy_exact_act.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)
        D_act = 0.5 * (dot_p_act ** 2).mean(dim=0)

        m_act = m.index_select(0, act_idx).double()
        z_act = m_act / sigma_f

        phi_pdf_act = torch.exp(-0.5 * z_act * z_act) * _INV_SQRT_2PI
        lam_act = D_act * m_act * phi_pdf_act / (2.0 * (sigma_f ** 3))

        b_act = act_idx // Si
        s_act_pos = act_idx % Si
        row_counts = torch.bincount(b_act, minlength=bs_cur).tolist()
        signs = torch.empty((n_probes, N_act), dtype=torch.float64, device=dev)
        off = 0
        for r_loc, n_r in enumerate(row_counts):
            if n_r == 0:
                continue
            gid = int(row_global_ids[r_loc])
            rng_seed = (int(base_seed) + 1000003 * (int(l_i) + 1) + 1009 * gid) & 0x7FFFFFFF
            gen = torch.Generator(device=dev).manual_seed(rng_seed)
            s_r = torch.randint(0, 2, (n_probes, n_r), device=dev, generator=gen, dtype=torch.int8).double() * 2.0 - 1.0
            signs[:, off : off + n_r] = s_r
            off += n_r

        coeff = (signs * torch.sqrt((2.0 * lam_act).clamp_min(0.0)).unsqueeze(0)).float()

    xb_act_f32 = xb.reshape(T_mb, W_dim).index_select(0, act_idx).detach().float().requires_grad_(True)
    with torch.enable_grad():
        c_act, _sc_act, _g = _compute_router_choice_and_scores(lmod, arch, xb_act_f32)
        diff_act = (
            c_act.gather(1, idx_K_act[:, None]).squeeze(-1)
            - c_act.gather(1, idx_K1_act[:, None]).squeeze(-1)
        )
        (v_xb_act,) = torch.autograd.grad(diff_act.sum(), (xb_act_f32,))

    with torch.no_grad():
        delta_g_act = coeff.unsqueeze(-1) * v_xb_act.detach().float().unsqueeze(0)
        g_stock_act = G_mb[:, b_act, s_act_pos, :].float()

        phi_cdf_act = 0.5 * torch.erfc(z_act * _INV_SQRT_2)
        if renorm:
            valid_new = S_new_act > 1e-12
            s_ratio_t = torch.where(
                valid_new,
                S_top_act / torch.where(valid_new, S_new_act, torch.ones_like(S_new_act)),
                torch.ones_like(S_new_act),
            ).max()
        else:
            s_ratio_t = torch.ones((), dtype=torch.float64, device=dev)

        (
            lam_ok_f,
            dg_ok_f,
            v_cnt,
            b_cnt,
            a_cnt,
            nz_cnt,
            pred_kl_gated,
            sum_D_act,
            max_D_act,
            sum_lam_act,
            max_lam_act,
            max_s_ratio,
            stock_g_sq_all,
            delta_sq,
            cross_dot,
        ) = torch.stack([
            torch.isfinite(lam_act).all().double(),
            torch.isfinite(delta_g_act).all().double(),
            vm_flat.sum(dtype=torch.float64),
            below_mask.sum(dtype=torch.float64),
            above_mask.sum(dtype=torch.float64),
            (D_act > 0.0).sum(dtype=torch.float64),
            (D_act * phi_cdf_act).sum(dtype=torch.float64),
            D_act.sum(dtype=torch.float64),
            D_act.max().double(),
            lam_act.sum(dtype=torch.float64),
            lam_act.max().double(),
            s_ratio_t.double(),
            G_mb.float().pow(2).sum(dim=-1).reshape(n_probes, T_mb)[:, vm_flat].sum(dtype=torch.float64),
            delta_g_act.pow(2).sum(dtype=torch.float64),
            (g_stock_act * delta_g_act).sum(dtype=torch.float64),
        ]).tolist()

        if lam_ok_f < 0.5:
            raise RuntimeError(f"router_stein: non-finite Stein lambda at layer {l_i}")
        if dg_ok_f < 0.5:
            raise RuntimeError(f"router_stein: non-finite delta_g at layer {l_i}")

        G_mb[:, b_act, s_act_pos, :] = (g_stock_act + delta_g_act).to(G_mb.dtype)

        stats = {
            "valid_tokens": float(v_cnt),
            "active_tokens": float(N_act),
            "below_min_z_tokens": float(b_cnt),
            "above_max_z_tokens": float(a_cnt),
            "nonzero_grad_active_tokens": float(nz_cnt),
            "pred_flip_kl_sum_gated": float(pred_kl_gated),
            "sum_D_active": float(sum_D_act),
            "sum_lam_active": float(sum_lam_act),
            "max_lam_active": float(max_lam_act),
            "max_D_active": float(max_D_act),
            "max_S_top_over_S_new": float(max_s_ratio),
            "sum_delta_g_sq": float(delta_sq),
            "sum_stock_g_sq": float(stock_g_sq_all),
            "sum_total_g_sq": float(stock_g_sq_all + delta_sq + 2.0 * cross_dot),
            "sum_cross_g_dot": float(cross_dot),
        }

    if diag_acc is not None:
        diag_acc.add(l_i, sigma_f, stats)
    return stats

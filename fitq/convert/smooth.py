# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Architecture-guarded SmoothQuant pre-norm scaling (`+0 B` in FITQ 1.0).

Folds per-channel SmoothQuant balance scales ``s_j`` into verified closed-consumer RMSNorm/LayerNorm
weights (``gamma' = gamma / s``) and multiplies all downstream sibling consumers (``W' = W diag(s)``,
including exact routers / shared-expert gates and routed experts) with an upfront forward-equivalence
verification guard so mathematically non-invariant topologies are automatically skipped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SmoothGroup:
    """One verified closed norm -> downstream consumer group inside a decoder block."""

    norm_name: str
    norm_mod: torch.nn.Module
    linear_consumers: list[tuple[str, torch.nn.Linear]] = field(default_factory=list)
    expert_consumers: list[tuple[str, torch.nn.Module, str]] = field(default_factory=list)
    exact_names: set[str] = field(default_factory=set)
    verify_root_name: str | None = None
    verify_root_mod: torch.nn.Module | None = None


_CLOSED_ATTN_IN = frozenset({"q_proj", "k_proj", "v_proj", "qkv_proj"})
_ATTN_OUT_ONLY = frozenset({"o_proj", "out_proj"})
_CLOSED_MLP_SUBMODS = frozenset({
    "gate_proj", "up_proj", "gate_up_proj", "down_proj",
    "gate", "shared_expert_gate", "shared_expert", "experts",
    "act_fn",
})


def _is_clean_norm(mod: torch.nn.Module) -> bool:
    w = getattr(mod, "weight", None)
    b = getattr(mod, "bias", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 1 or int(w.numel()) == 0:
        return False
    # Reject subtractive-mean / offset norms unless pure multiplicative scale is verified below
    if b is not None:
        return False
    return True


def _check_multiplicative_norm(norm_mod: torch.nn.Module, x: torch.Tensor) -> bool:
    """Verify scaling ``norm.weight`` by factor ``alpha`` scales ``norm(x)`` by ``alpha`` identically."""
    w = norm_mod.weight
    orig = w.data.clone()
    try:
        with torch.no_grad():
            y0 = norm_mod(x)
            if isinstance(y0, tuple):
                y0 = y0[0]
            w.data.mul_(2.0)
            y1 = norm_mod(x)
            if isinstance(y1, tuple):
                y1 = y1[0]
        if not bool(torch.isfinite(y0).all()) or not bool(torch.isfinite(y1).all()):
            return False
        ref = y0.float() * 2.0
        err = float((y1.float() - ref).abs().max().item())
        scale = max(1.0, float(ref.abs().max().item()))
        return err <= 1e-3 * scale
    except Exception:
        return False
    finally:
        with torch.no_grad():
            w.data.copy_(orig)


def discover_smooth_groups(layer: torch.nn.Module, st=None) -> list[SmoothGroup]:
    """Identify closed pre-linear norm -> consumer sets within ``layer`` without unsafe side consumers."""
    groups: list[SmoothGroup] = []
    children = dict(layer.named_children())

    # 1. Pre-attention norm -> pure Q/K/V attention (only when no unknown input-reading submodules exist)
    in_norm = children.get("input_layernorm")
    attn_mod = children.get("self_attn")
    if (
        in_norm is not None
        and _is_clean_norm(in_norm)
        and attn_mod is not None
        and "linear_attn" not in children
        and not hasattr(attn_mod, "indexer")
        and not hasattr(attn_mod, "q_a_proj")
        and not hasattr(attn_mod, "kv_a_proj_with_mqa")
    ):
        d_model = int(in_norm.weight.numel())
        attn_children = dict(attn_mod.named_children())
        in_lins = []
        safe_attn = True
        for sub_name, sub_mod in attn_children.items():
            if isinstance(sub_mod, torch.nn.Linear):
                if sub_name in _CLOSED_ATTN_IN and int(sub_mod.in_features) == d_model:
                    in_lins.append((f"self_attn.{sub_name}", sub_mod))
                elif sub_name in _ATTN_OUT_ONLY:
                    continue
                else:
                    safe_attn = False
                    break
        if safe_attn and in_lins:
            groups.append(
                SmoothGroup(
                    norm_name="input_layernorm",
                    norm_mod=in_norm,
                    linear_consumers=in_lins,
                    exact_names={"input_layernorm.weight"},
                )
            )

    # 2. Post-attention norm -> closed dense MLP or MoE MLP (no hyper-connection wrappers)
    post_norm = children.get("post_attention_layernorm") or children.get("pre_feedforward_layernorm")
    post_name = "post_attention_layernorm" if "post_attention_layernorm" in children else (
        "pre_feedforward_layernorm" if "pre_feedforward_layernorm" in children else ""
    )
    mlp_mod = children.get("mlp")
    if (
        post_norm is not None
        and _is_clean_norm(post_norm)
        and mlp_mod is not None
        and not any("hyper_connection" in k for k in children)
    ):
        d_model = int(post_norm.weight.numel())
        mlp_children = dict(mlp_mod.named_children())
        unknown = [k for k in mlp_children if k not in _CLOSED_MLP_SUBMODS]
        if not unknown:
            lins: list[tuple[str, torch.nn.Linear]] = []
            exps: list[tuple[str, torch.nn.Module, str]] = []
            exact_n: set[str] = {f"{post_name}.weight"}

            for k in ("gate_proj", "up_proj", "gate_up_proj"):
                m = mlp_children.get(k)
                if isinstance(m, torch.nn.Linear) and int(m.in_features) == d_model:
                    lins.append((f"mlp.{k}", m))

            # Optional MoE router / shared-expert gates / shared-expert projections
            rtr = mlp_children.get("gate")
            if isinstance(rtr, torch.nn.Linear) and int(rtr.in_features) == d_model:
                lins.append(("mlp.gate", rtr))
                exact_n.add("mlp.gate.weight")
            sgate = mlp_children.get("shared_expert_gate")
            if isinstance(sgate, torch.nn.Linear) and int(sgate.in_features) == d_model:
                lins.append(("mlp.shared_expert_gate", sgate))
                exact_n.add("mlp.shared_expert_gate.weight")
            sh_exp = mlp_children.get("shared_expert")
            if sh_exp is not None:
                for sk, sm in sh_exp.named_children():
                    if sk in ("gate_proj", "up_proj", "gate_up_proj") and isinstance(sm, torch.nn.Linear):
                        if int(sm.in_features) == d_model:
                            lins.append((f"mlp.shared_expert.{sk}", sm))

            ex_mod = mlp_children.get("experts")
            if ex_mod is not None:
                gp = getattr(ex_mod, "gate_up_proj", None)
                if isinstance(gp, torch.Tensor) and gp.dim() == 3 and int(gp.shape[2]) == d_model:
                    exps.append(("mlp.experts.gate_up_proj", ex_mod, "gate_up_proj"))
                elif isinstance(ex_mod, torch.nn.ModuleList):
                    for ei, em in enumerate(ex_mod):
                        for ek in ("gate_proj", "up_proj", "gate_up_proj"):
                            em_lin = getattr(em, ek, None)
                            if isinstance(em_lin, torch.nn.Linear) and int(em_lin.in_features) == d_model:
                                lins.append((f"mlp.experts.{ei}.{ek}", em_lin))

            if lins or exps:
                groups.append(
                    SmoothGroup(
                        norm_name=post_name,
                        norm_mod=post_norm,
                        linear_consumers=lins,
                        expert_consumers=exps,
                        exact_names=exact_n,
                        verify_root_name="mlp",
                        verify_root_mod=mlp_mod,
                    )
                )

    return groups


def compute_smooth_scale(
    act_rms: torch.Tensor,
    weights: list[torch.Tensor],
    *,
    alpha: float = 0.5,
    min_spread: float = 1.25,
    scale_clip: tuple[float, float] = (0.1, 10.0),
) -> torch.Tensor | None:
    """Compute bounded per-channel SmoothQuant vector ``s_j = a_j^alpha / w_j^(1-alpha)`` (normalized mean ~ 1).

    Returns ``None`` when channel outlier spread ``max(s) / min(s) < min_spread``.
    """
    if not weights:
        return None
    d = int(act_rms.numel())
    dev = act_rms.device
    a = act_rms.detach().to(device=dev, dtype=torch.float32).reshape(d).abs().clamp_min(1e-6)
    w_max = torch.full((d,), 1e-6, device=dev, dtype=torch.float32)
    for w in weights:
        wf = w.detach().to(device=dev, dtype=torch.float32)
        if wf.dim() == 2 and int(wf.shape[1]) == d:
            col_m = wf.abs().amax(dim=0)
        elif wf.dim() == 3 and int(wf.shape[2]) == d:
            col_m = wf.abs().amax(dim=(0, 1))
        else:
            continue
        w_max = torch.maximum(w_max, col_m.clamp_min(1e-6))

    s = (a.pow(float(alpha))) / (w_max.pow(1.0 - float(alpha)))
    if not bool(torch.isfinite(s).all()) or bool((s <= 0).any()):
        return None
    # Geometric mean normalization keeps weight/activation dynamic ranges balanced
    s = s / s.log().mean().exp().clamp_min(1e-12)
    s = s.clamp(float(scale_clip[0]), float(scale_clip[1]))
    s = s / s.log().mean().exp().clamp_min(1e-12)
    spread = float((s.max() / s.min().clamp_min(1e-12)).item())
    if spread < float(min_spread):
        return None
    return s


def _verify_mlp_equivalence(
    group: SmoothGroup,
    s: torch.Tensor,
    x_probe: torch.Tensor,
    *,
    tol: float = 5e-3,
) -> bool:
    """Verify exact (up to dtype precision) forward equivalence on ``mlp(norm(x))`` before committing."""
    if group.verify_root_mod is None:
        return _check_multiplicative_norm(group.norm_mod, x_probe)
    norm_mod = group.norm_mod
    mlp_mod = group.verify_root_mod
    saved_norm = norm_mod.weight.data.clone()
    saved_lin = [(m, m.weight.data.clone()) for _, m in group.linear_consumers]
    saved_exp = [(m, attr, getattr(m, attr).data.clone()) for _, m, attr in group.expert_consumers]
    try:
        with torch.no_grad():
            h0 = norm_mod(x_probe)
            y0 = mlp_mod(h0[0] if isinstance(h0, tuple) else h0)
            y0_t = y0[0] if isinstance(y0, tuple) else y0

            _scale_group_inplace(group, s)

            h1 = norm_mod(x_probe)
            y1 = mlp_mod(h1[0] if isinstance(h1, tuple) else h1)
            y1_t = y1[0] if isinstance(y1, tuple) else y1

        if not (bool(torch.isfinite(y0_t).all()) and bool(torch.isfinite(y1_t).all())):
            return False
        diff = float((y1_t.float() - y0_t.float()).abs().max().item())
        ref = max(1.0, float(y0_t.float().abs().max().item()))
        return diff <= tol * ref
    except Exception:
        return False
    finally:
        with torch.no_grad():
            norm_mod.weight.data.copy_(saved_norm)
            for m, orig in saved_lin:
                m.weight.data.copy_(orig)
            for m, attr, orig in saved_exp:
                getattr(m, attr).data.copy_(orig)


def _scale_group_inplace(group: SmoothGroup, s: torch.Tensor) -> None:
    s32 = s.to(device=group.norm_mod.weight.device, dtype=torch.float32)
    with torch.no_grad():
        nw = (group.norm_mod.weight.data.float() / s32).to(group.norm_mod.weight.dtype)
        group.norm_mod.weight.data.copy_(nw)
        for _, m in group.linear_consumers:
            sd = s32.to(device=m.weight.device, dtype=torch.float32)
            m.weight.data.copy_((m.weight.data.float() * sd[None, :]).to(m.weight.dtype))
        for _, ex_mod, attr in group.expert_consumers:
            t = getattr(ex_mod, attr)
            sd = s32.to(device=t.device, dtype=torch.float32)
            t.data.copy_((t.data.float() * sd[None, None, :]).to(t.dtype))


def apply_smooth_to_layer(
    layer: torch.nn.Module,
    pfx: str,
    act_rms_by_norm: dict[str, torch.Tensor],
    *,
    alpha: float = 0.5,
    min_spread: float = 1.25,
    scale_clip: tuple[float, float] = (0.1, 10.0),
    verify_tol: float = 5e-3,
    probe_x: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Apply guarded SmoothQuant norm folding to all verified closed groups of ``layer``.

    Returns ``(scales_by_norm_name, exact_overrides_by_checkpoint_name)``.
    Any group failing multiplicative-norm or end-to-end equivalence verification is safely skipped.
    """
    groups = discover_smooth_groups(layer)
    applied_scales: dict[str, torch.Tensor] = {}
    exact_overrides: dict[str, torch.Tensor] = {}

    for grp in groups:
        rms = act_rms_by_norm.get(grp.norm_name)
        if rms is None:
            continue
        weights = [m.weight for _, m in grp.linear_consumers] + [
            getattr(ex_mod, attr) for _, ex_mod, attr in grp.expert_consumers
        ]
        s = compute_smooth_scale(rms, weights, alpha=alpha, min_spread=min_spread, scale_clip=scale_clip)
        if s is None:
            continue
        x_t = probe_x
        if x_t is None:
            g = torch.Generator(device="cpu").manual_seed(0)
            x_t = torch.randn(
                2, 4, int(grp.norm_mod.weight.numel()), generator=g, dtype=torch.float32
            ).to(device=grp.norm_mod.weight.device, dtype=grp.norm_mod.weight.dtype)
        if not _verify_mlp_equivalence(grp, s, x_t, tol=verify_tol):
            continue
        _scale_group_inplace(grp, s)
        applied_scales[grp.norm_name] = s.detach().cpu().float()
        exact_overrides[f"{pfx}{grp.norm_name}.weight"] = grp.norm_mod.weight.data.detach().cpu().clone()
        for cname, cmod in grp.linear_consumers:
            if f"{cname}.weight" in grp.exact_names:
                exact_overrides[f"{pfx}{cname}.weight"] = cmod.weight.data.detach().cpu().clone()

    return applied_scales, exact_overrides


def apply_saved_smooth_scales(layer: torch.nn.Module, scales_by_norm_name: dict[str, torch.Tensor]) -> None:
    """Deterministically replay saved SmoothQuant scales on a freshly loaded ``layer`` module (worker/resumed sync)."""
    if not scales_by_norm_name:
        return
    for grp in discover_smooth_groups(layer):
        s = scales_by_norm_name.get(grp.norm_name)
        if s is not None:
            _scale_group_inplace(grp, s)


def apply_smooth_post_capture_dense(
    layer: torch.nn.Module,
    pfx: str,
    hres: dict,
    *,
    alpha: float = 0.5,
    min_spread: float = 1.25,
    scale_clip: tuple[float, float] = (0.1, 10.0),
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Guarded SmoothQuant folding using already-captured input Hessians ``H`` (dense linear consumers only).

    Rescales ``norm.weight``, consumer weights, ``hres['H'][leader]`` (and optional ``hres['up'][leader]``),
    returning ``(scales_by_norm_name, exact_overrides)``.
    """
    leader_map = hres.get("leader") or {}
    H_map = hres.get("H") or {}
    up_map = hres.get("up") or {}
    groups = discover_smooth_groups(layer)
    applied_scales: dict[str, torch.Tensor] = {}
    exact_overrides: dict[str, torch.Tensor] = {}

    for grp in groups:
        if grp.expert_consumers:
            continue
        leaders = {leader_map[lname] for lname, _ in grp.linear_consumers if lname in leader_map}
        if len(leaders) != 1:
            continue
        ld = next(iter(leaders))
        H = H_map.get(ld)
        if H is None or H.shape[0] != int(grp.norm_mod.weight.numel()):
            continue
        rms = torch.diagonal(H).float().clamp_min(1e-12).sqrt()
        weights = [m.weight for _, m in grp.linear_consumers]
        s = compute_smooth_scale(rms, weights, alpha=alpha, min_spread=min_spread, scale_clip=scale_clip)
        if s is None:
            continue
        x_t = torch.randn(2, 4, int(rms.numel()), dtype=torch.float32).to(
            device=grp.norm_mod.weight.device, dtype=grp.norm_mod.weight.dtype
        )
        if not _verify_mlp_equivalence(grp, s, x_t):
            continue
        _scale_group_inplace(grp, s)
        s64 = s.to(device=H.device, dtype=H.dtype)
        inv = 1.0 / s64
        H_map[ld] = (H * (inv[:, None] * inv[None, :])).contiguous()
        if ld in up_map and isinstance(up_map[ld], dict):
            up_d = up_map[ld]
            for k in ("G", "H"):
                if isinstance(up_d.get(k), torch.Tensor) and up_d[k].shape == H.shape:
                    up_d[k] = (up_d[k] * (inv[:, None] * inv[None, :])).contiguous()
        applied_scales[grp.norm_name] = s.detach().cpu().float()
        exact_overrides[f"{pfx}{grp.norm_name}.weight"] = grp.norm_mod.weight.data.detach().cpu().clone()
        for cname, cmod in grp.linear_consumers:
            if f"{cname}.weight" in grp.exact_names:
                exact_overrides[f"{pfx}{cname}.weight"] = cmod.weight.data.detach().cpu().clone()

    return applied_scales, exact_overrides

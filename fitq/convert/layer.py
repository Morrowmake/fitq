# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Rounding of one decoder layer: every packed / plain linear and every routed expert through the one rounding module
(fitq.convert.twosided.round_items), returning the stored records (fitq.format.records) and per-tensor statistics.

Missing output statistics, uncalibrated linears, and unknown linears are all hard errors (no silent fallbacks).
"""
from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass, field

import torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap

from fitq.convert.runtime import prof
from fitq.convert.expert_upload import expert_to_device
from fitq.convert.capture import ExpertTap, cover_summary, expert_hessians, load_loop_etap_chunk, shrink_alpha
from fitq.format.hadamard import RHT, Rotations, hadamard_matrix, rotate_hessian, rotate_weight, unrotate_weight
from fitq.convert.dense_row_shard import (
    ROW_SHARD_TR,
    assemble_row_sliced_record,
    detect_hout_block_size,
    plan_row_sharded_dense_tasks,
    resolve_min_row_shard_rows,
)
from fitq.convert.quantizers import Plain8Quantizer
from fitq.format.records import PackedTensor, Plain8Tensor, SignVector
from fitq.convert.roles import OPTIONAL_ROLES, PACKED_ROLES, UnknownRole
from fitq.convert.rounding import HessianError, is_oom_error, proxy_error, proxy_errors
from fitq.convert.runner import wide_fp64_to_host
from fitq.convert.runtime.streamio import calls_on
from fitq.convert.twosided import (
    Item,
    Result,
    blockdiag,
    precompute_twosided_in,
    prepare_hout,
    prepare_hout_blocks,
    proxy2,
    proxy2_blocks,
    round_items,
)

BLK = 128   # expert output-statistic block = output rotation block
# a chunk's gate_up and down experts in one round_items call: independent matrices, so identical results;
# the two kinds' wavefronts share the encoder calls and the concurrent lockstep groups (twosided.PIPE_GROUPS),
# keeping the GPU busy through each kind's short first and last wavefronts. False: one call per kind.
ROUND_KINDS_TOGETHER = True
_GC_EACH_TAP = os.environ.get("FITQ_GC_EACH_TAP", "") not in ("", "0")
_MEM_LOG = os.environ.get("FITQ_MEM_LOG", "") not in ("", "0")


class StatsError(RuntimeError):
    pass


@dataclass
class LayerCtx:
    """Everything that decides how a layer is rounded (all of it in the file signature)."""
    choice: object                  # fitq.format.codes.CodeChoice
    rots: Rotations
    device: str
    damp: float = 0.01
    damp_out: float = 1.0
    lazy: int = 128
    onesided: tuple | None = None   # linears rounded one-sided; None: the settings' rounding.onesided (no settings: none)
    twosided: bool = True           # --rounding: False = REFERENCE basic recipe (every linear and expert one-sided)
    dense_twosided: bool = True     # dense linears two-sided (dense models: recipe dr_t); MoE models: one-sided as
                                    # recipe c ran (policy, CB-Q16); routed experts two-sided unless --rounding
                                    # onesided
    experts_twosided: bool = True   # --moe-experts onesided: False = routed experts one-sided (needs no expert output
                                    # statistics; dense linears follow --moe-dense; the MTP block keeps True)
    moe_eps: float = 0.01
    cover_N: int | None = None      # coverage minimum N (--moe-cover-n; default 2 x d_in(gate/up))
    expert_chunk: int = 16          # experts per lockstep rounding call (memory; does not change the result)
    keep_orig: bool = False         # also return the original-basis fp32 weights (regression fingerprints)
    signs_done: set = field(default_factory=set)
    role_choice: dict = field(default_factory=dict)   # --role-code: trunk role -> CodeChoice / "plain8" / "exact"
    width_choice: dict = field(default_factory=dict)  # --width-map: unit (fitq.convert.widthmap) -> CodeChoice / "plain8" / "exact"
    protect: object = None          # fitq.convert.protect.Protect (--protect; off: decisions only logged); MTP: None
    expert_stats: str = "blend"     # --expert-stats: routed experts' input statistics (capture.expert_hessians)
    up_lambda: float = 0.0          # earlier layers' upstream-error compensation (dense default: 0.5/0.25; 0 = off)
    up_rho: float = 0.0
    up_ridge: float | None = None   # relative ridge of upstream correction (None: damp)
    moe_keep: int = 0               # --moe-keep: routed-expert fq3p5..fq6 keep cap for unmapped experts (0 = off)
    ad_cap: int = 0                 # --ad-cap: routed-expert Ad cap-once-warm token threshold (0 = off)
    fp32_scales: bool = True        # FITQ 2.0: store linear s_row in fp32 (tables remain fp16)

    @property
    def up_on(self) -> bool:
        return self.up_lambda > 0 or self.up_rho > 0
    settings: object = None         # fitq.convert.settings.ModelSettings of the model (linear roles, shared-expert inputs)
    map_expert_parts: bool = False
    expert_names: object = None    # writer namespace when routed parts can be packed before commit

    def __post_init__(self):
        if self.onesided is None:
            self.onesided = tuple(self.settings.onesided) if self.settings is not None else ()

    def choice_of(self, role: str, unit: str | None = None):
        """the CodeChoice of a tensor (unit: its fitq.convert.widthmap name; --width-map, else --role-code, else the file's
        code); "plain8" / "exact" for those tensors. An OPTIONAL role (fitq.convert.roles.OPTIONAL_ROLES: DeltaNet
        in_proj_a / b) is exact unless the width map names its unit (never the file's code)"""
        if unit is not None and unit in self.width_choice:
            return self.width_choice[unit]
        if role in OPTIONAL_ROLES:
            return "exact"
        c = self.role_choice.get(role, self.choice)
        if role == "experts" and self.moe_keep:
            from fitq.convert.widthmap import apply_moe_keep
            return apply_moe_keep(c, self.moe_keep)
        return c


def _neg(r) -> torch.Tensor:
    return (r.signs < 0).cpu()


def _sign_record(ctx: LayerCtx, key: str, U, out: list):
    if U.b <= 1:
        return
    if key not in ctx.signs_done:
        ctx.signs_done.add(key)
        out.append(SignVector(key=key, neg=_neg(U), block=U.b))


def local_name(name: str) -> str:
    """Module name relative to its decoder layer (the MTP block names its layer 'layers.0.')."""
    return name[len("layers.0."):] if name.startswith("layers.0.") else name


def role_of(name: str, st, layer: int | None = None) -> str:
    """role of a linear of a decoder layer / the MTP block by its module name (the model settings' linear_roles; layer:
    the decoder layer's index, -1 = the drafting block, needed where the role depends on the layer type)"""
    return st.linear_role(local_name(name), layer)


def in_key(ctx: LayerCtx, rk: str, name: str, leader: str) -> str:
    if local_name(name) in getattr(ctx.settings, "shared_expert_inputs", ()):
        return f"{rk}.in.{name[:len(name) - len(local_name(name))]}{ctx.settings.experts_module}.gate_up"
    return f"{rk}.in.{leader}"


def upstream_metric(H: torch.Tensor, up: dict, lam: float, rho: float, damp: float, ridge: float | None = None):
    """Rounding metric and target transform for the earlier layers' error eta = x~ - x at a linear's input (Activation
    Denoising, arXiv 2610.07522, Thm 1, with eta the measured error of the compressed stream instead of injected
    noise): min_Q E||Q (x + lam eta) - W (x + rho eta)||^2 + a ||Q - W||^2 has the minimiser W F with
        G0 = H + lam^2 N + lam (C + C^T),  G = G0 + a I,  F = (H + a I + lam C + rho C^T + rho lam N) G^-1,
    H = E[x x^T], C = E[x eta^T], N = E[eta eta^T]; a = ridge * mean diag G0 (ridge None: damp, the rounding's own
    relative damping of the metric; QEP's code: 1.0, the proximity to W that damps the correction). lam = 1, rho = 1 -
    beta: GPTAQ / QEP with strength beta (GPTAQ's code 0.25, QEP's default 0.5);
    lam = rho = 0: F = I, G0 = H (today). The objective E||W x - Q x~||^2 in a Kronecker H_out metric has the same
    minimiser, so two-sided rounding takes W F and G0 unchanged. Returns (G0 fp32, F fp64, record) on H's device."""
    G0 = H.double()
    C = up["C"].to(G0.device, dtype=torch.float64)
    N = up["N"].to(G0.device, dtype=torch.float64)
    if not (bool(torch.isfinite(G0).all()) and bool(torch.isfinite(C).all()) and bool(torch.isfinite(N).all())):
        raise HessianError("upstream_metric: H, C, or N contains NaN or Inf")
    trH = float(torch.diagonal(G0).sum())
    trN = float(torch.diagonal(N).sum())
    M = G0.clone()
    if lam != 0.0:
        M.add_(C, alpha=lam)
    if rho != 0.0:
        M.add_(C.T, alpha=rho)
        if lam != 0.0:
            M.add_(N, alpha=rho * lam)
    if lam != 0.0:
        G0.add_(N, alpha=lam * lam)
        G0.add_(C, alpha=lam)
        G0.add_(C.T, alpha=lam)
    del C, N
    G0 = 0.5 * (G0 + G0.T)
    trG0 = float(torch.diagonal(G0).sum())
    a = (damp if ridge is None else ridge) * (trG0 / G0.shape[0])
    from fitq.convert.syrk import is_gram_psd

    G0_f32 = G0.float()
    keep_g0_f64 = (H.dtype == torch.float64) or (not is_gram_psd(G0_f32, 1e-3, symmetric=True))
    if keep_g0_f64:
        del G0_f32
    G0.diagonal().add_(a)
    M.diagonal().add_(a)
    try:
        L = torch.linalg.cholesky(G0)
        if keep_g0_f64:
            G0.diagonal().sub_(a)
            G0_out = G0
        else:
            del G0
            G0_out = G0_f32
        MT = M.T.contiguous()
        del M
        F = torch.cholesky_solve(MT, L).T.contiguous()   # M G^-1 (G symmetric)
        del MT, L
    except BaseException as e:
        if is_oom_error(e):
            raise
        if isinstance(e, (torch.linalg.LinAlgError, RuntimeError)):
            raise HessianError(f"upstream_metric: Cholesky factorization failed (G not positive definite): {e}") from e
        raise
    if not (bool(torch.isfinite(G0_out).all()) and bool(torch.isfinite(F).all())):
        raise HessianError("upstream_metric: resulting G0 or F contains NaN or Inf")
    rec = dict(lam=lam, rho=rho, ridge=damp if ridge is None else ridge,
               drift=trN / max(trH, 1e-30),
               metric=trG0 / max(trH, 1e-30))
    return G0_out, F, rec


_LARGE_DENSE_DIM = 12288


def _dense_vram_budget_bytes(dev) -> int | None:
    """VRAM budget for batching independent dense linears in ``round_dense`` (None on non-CUDA)."""
    dev_obj = torch.device(dev)
    if dev_obj.type != "cuda":
        return None
    free_b, _ = _cap_mem_get_info(dev_obj)
    cached_free = max(0, int(torch.cuda.memory_reserved(dev_obj)) - int(torch.cuda.memory_allocated(dev_obj)))
    return int(0.40 * (int(free_b) + cached_free))


def _dense_unit_vram_bytes(entries: list[dict]) -> tuple[int, int]:
    """Return ``(steady_bytes, peak_extra_bytes)`` estimated GPU VRAM for one atomic dense rounding unit."""
    steady = 0
    peak_extra = 0
    for e in entries:
        m, n, two = e["m"], e["n"], e["two"]
        if two:
            steady += m * m * 8 + (m * m + n * n + 5 * m * n) * 4
            big = max(m, n)
            peak_extra = max(peak_extra, 4 * big * big * 8)
        else:
            steady += (n * n + 5 * m * n) * 4
            peak_extra = max(peak_extra, 4 * n * n * 8)
    return steady, peak_extra


def _pack_dense_batches(entries: list[dict], budget_bytes: int | None) -> list[list[dict]]:
    """Group dense entries into bit-exact atomic units, then pack units into VRAM-bounded batches.

    Two-sided and plain linears are each independent; one-sided row-separable linears sharing the same
    ``(in_key, code_batch_key)`` stay together in one unit so ``torch.cat`` stacking stays bit-identical.
    """
    if not entries:
        return []
    units: list[list[dict]] = []
    one_groups: dict = {}
    for e in entries:
        if e["two"]:
            units.append([e])
        else:
            c = e["c"]
            bk = e["plain"] if e["plain"] is not None else (
                c.batch_key() if hasattr(c, "batch_key") else (
                    c.describe().get("code"), c.describe().get("effort"), c.describe().get("end"), c.describe().get("kernel")
                )
            )
            gkey = (e["key"], bk)
            grp = one_groups.get(gkey)
            if grp is None:
                grp = [e]
                one_groups[gkey] = grp
                units.append(grp)
            else:
                grp.append(e)
    if budget_bytes is None:
        return [[e for u in units for e in u]]
    batches: list[list[dict]] = []
    cur_batch: list[dict] = []
    cur_steady = 0
    cur_peak = 0
    for u in units:
        u_steady, u_peak = _dense_unit_vram_bytes(u)
        if cur_batch and (cur_steady + u_steady + max(cur_peak, u_peak) > budget_bytes):
            batches.append(cur_batch)
            cur_batch = list(u)
            cur_steady = u_steady
            cur_peak = u_peak
        else:
            cur_batch.extend(u)
            cur_steady += u_steady
            cur_peak = max(cur_peak, u_peak)
    if cur_batch:
        batches.append(cur_batch)
    return batches


def _validate_dense_linears(layer, pfx: str, hres: dict) -> list[str]:
    names = list(hres["leader"])
    lin_names = [n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
    never = [n for n in lin_names if n not in hres["leader"]]
    if never:
        raise StatsError(f"{pfx}: linear(s) {never} never ran during calibration (no input statistics)")
    return names


def _classify_dense_linear(
    layer,
    name: str,
    l: int,
    pfx: str,
    rk: str,
    hres: dict,
    hout: dict | None,
    ctx: LayerCtx,
    n_tok: int,
    ck,
    log,
    *,
    log_floored: bool = True,
) -> tuple[str | None, dict | None, dict | None]:
    """Classify one dense linear identically for ``round_dense`` and ``plan_dense_tasks``.

    Returns ``(unit, entry_or_None, pstat_or_None)``. ``entry`` is ``None`` when the linear is
    skipped (non-quantized role) or kept ``exact`` (explicit/protected/all-zero). ``pstat`` is
    populated for both protected-exact AND protected-floored linears so ``round_dense`` and
    ``plan_dense_tasks`` never diverge on protection metadata.
    """
    role = role_of(name, ctx.settings, l)
    if role not in PACKED_ROLES and role not in OPTIONAL_ROLES:
        return None, None, None
    unit = f"{pfx}{ck(name)}"   # the tensor's checkpoint name without '.weight' (records keep checkpoint names)
    cur = ctx.choice_of(role, unit)
    c = cur
    pstat: dict | None = None
    if ctx.protect is not None and cur != "exact" and role not in OPTIONAL_ROLES:   # an optional role: the plan wins
        w = layer.get_submodule(name).weight
        share = min(1.0, hres["n"][hres["leader"][name]] / n_tok) if n_tok else 0.0
        want, info = ctx.protect.decide(role, cur, share, w.numel() * w.element_size(), w.numel(),
                                        mapped=unit in ctx.width_choice, unit=unit, shape=tuple(w.shape))   # the map's width wins
        if info is not None:
            if ctx.protect.mode == "off":
                ctx.protect.would[unit] = dict(role=role, **info)
                log(f"  would protect {unit}: {info['protect_from']} -> {info['protected']} "
                    f"({info['protect_why']}, share {info['share']:.3f}, +{info['delta_bytes'] / 1e6:.2f} MB)")
            else:
                c = want
                if unit in ctx.width_choice and (c == "exact" or log_floored):
                    log(f"  protect overrides the width map: {unit} {info['protect_from']} -> "
                        f"{info['protected']} ({info['protect_why']})")
                pstat = dict(role=role, shape=list(w.shape), **info)
    if c == "exact":
        return unit, None, pstat
    w_param = layer.get_submodule(name).weight.data
    if float(w_param.abs().max()) == 0.0:
        from fitq.convert.protect import label as protect_label
        pstat = dict(
            role=role,
            shape=list(w_param.shape),
            protected="exact",
            protect_from=protect_label(c),
            protect_why="all_zero",
            delta_bytes=0,
        )
        log(f"  {unit}: all-zero weight matrix -> storing exact")
        return unit, None, pstat
    leader = hres["leader"][name]
    n_in = int(hres["H"][leader].shape[0])
    m_out = int(w_param.shape[0])
    key = in_key(ctx, rk, name, leader)
    plain = c if c == "plain8" else None
    two = not plain and ctx.twosided and ctx.dense_twosided and local_name(name) not in ctx.onesided
    if two and (hout is None or name not in hout):
        raise StatsError(f"{pfx}: no output statistics for {name} (two-sided rounding needs them; no "
                         f"one-sided fallback)")
    return unit, {
        "name": name,
        "role": role,
        "unit": unit,
        "leader": leader,
        "key": key,
        "plain": plain,
        "two": two,
        "c": c,
        "m": m_out,
        "n": n_in,
        "numel": int(w_param.numel()),
    }, pstat


def _slice_quadratic_terms(
    W_sl: torch.Tensor,
    Q_sl: torch.Tensor,
    H: torch.Tensor,
    Ho_blk: torch.Tensor | None = None,
    ho_mean_diag: float | None = None,
) -> dict[str, float]:
    """Compute exact additive numerator/denominator terms for a row-sliced linear (matches full proxy/wmse/proxy2)."""
    Wf = W_sl.float()
    dW = Wf - Q_sl.float()
    Hf = H.float()
    wmse_num = float(dW.double().pow(2).sum().item())
    wmse_den = float(Wf.double().pow(2).sum().item())
    dWH = dW @ Hf
    WH = Wf @ Hf
    proxy_num = float((dWH.double() * dW.double()).sum().item())
    proxy_den = float((WH.double() * Wf.double()).sum().item())
    out = dict(wmse_num=wmse_num, wmse_den=wmse_den, proxy_num=proxy_num, proxy_den=proxy_den)
    if Ho_blk is not None:
        Hob_f = Ho_blk.float()
        denom_d = max(float(ho_mean_diag), 1e-30) if ho_mean_diag is not None else float(
            torch.diagonal(Hob_f, dim1=-2, dim2=-1).mean().clamp_min(1e-30).item()
        )
        Hon_b = Hob_f / denom_d
        nb_s, blk_s, _ = Hon_b.shape
        HodW = torch.bmm(Hon_b, dW.view(nb_s, blk_s, -1)).view_as(dW)
        HoW = torch.bmm(Hon_b, Wf.view(nb_s, blk_s, -1)).view_as(Wf)
        out["proxy2_num"] = float((dWH.double() * HodW.double()).sum().item())
        out["proxy2_den"] = float((WH.double() * HoW.double()).sum().item())
    return out


@torch.no_grad()
def round_dense(layer, l: int, pfx: str, rk: str, hres: dict, hout: dict | None, ctx: LayerCtx, log,
                only: set | None = None, row_slices: dict[str, tuple[int, int]] | None = None):
    """Dense linears of one block: a decoder layer (pfx 'model.language_model.layers.<l>.', rotation keys 'L<l>') or
    the MTP block (pfx 'mtp.', keys 'MTP'). hres: HessianHooks.result(); hout: {linear name: H_out [out, out] or
    3D block-diag [nb, blk, blk]} (needed for every two-sided linear); only: these linears only (--upstream-stages
    input: one input group per call), None = all; row_slices: optional {name: (r0, r1)} for 0-bit exact row-block
    sharding on one-sided or 3D block-diagonal two-sided linears. Returns (records, stats, orig)."""
    dev = ctx.device
    names = _validate_dense_linears(layer, pfx, hres)
    pstats = {}
    n_tok = int(hres.get("n_tok") or max(hres.get("n", {}).values(), default=0))   # actual layer token count
    ck = ctx.settings.checkpoint_local if ctx.settings is not None else (lambda n: n)
    order_entries: list[dict] = []
    for name in names:
        if only is not None and name not in only:
            continue
        unit, entry, pstat = _classify_dense_linear(layer, name, l, pfx, rk, hres, hout, ctx, n_tok, ck, log)
        if unit is not None and pstat is not None:
            pstats[unit] = pstat
        if entry is not None:
            order_entries.append(entry)

    batches = _pack_dense_batches(order_entries, _dense_vram_budget_bytes(dev))
    built_by_name: dict[str, tuple[str, object, object]] = {}
    stats_by_name: dict[str, tuple[str, dict]] = {}
    orig: dict = {}
    n_rounded = 0
    n_twosided = 0
    t_round_tot = 0.0
    is_cuda = torch.device(dev).type == "cuda"

    for batch in batches:
        items: list[Item] = []
        meta_b: dict = {}
        hoq_b: dict = {}
        h_gpu: dict[str, torch.Tensor] = {}
        hq_cache, up_cache = {}, {}
        slim_vram = is_cuda and any(max(e["m"], e["n"]) >= _LARGE_DENSE_DIM for e in batch)

        _ps = prof.start("dense.prep")   # FITQ_CONV_PROF: Hessian rotation, correction metric, output statistics
        for e in batch:
            name = e["name"]
            role, unit, leader, key, plain, two, c = (
                e["role"], e["unit"], e["leader"], e["key"], e["plain"], e["two"], e["c"]
            )
            H_src = hres["H"][leader]
            n_in = int(H_src.shape[0])
            up = ctx.up_on and leader in hres.get("up", {})
            host_metric = up and is_cuda and wide_fp64_to_host(dev, n_in, fp64_matrices=4)
            if host_metric:
                H = H_src.cpu()
            else:
                if leader not in h_gpu:
                    h_gpu[leader] = H_src.to(dev)
                H = h_gpu[leader]
            U = ctx.rots.get(key, n_in)
            if up and leader not in up_cache:
                if host_metric:
                    log(f"  {unit}: solving the {n_in}-wide upstream correction in host RAM")
                up_cache[leader] = upstream_metric(H, hres["up"][leader], ctx.up_lambda, ctx.up_rho, ctx.damp,
                                                   ctx.up_ridge)
            if (leader, key) not in hq_cache:
                metric = up_cache[leader][0].to(dev) if up else H
                hq_cache[(leader, key)] = rotate_hessian(metric, U)
                del metric
            Hq = hq_cache[(leader, key)]
            W = layer.get_submodule(name).weight.data.to(dev, torch.float32)
            m_full = int(W.shape[0])
            V = ctx.rots.get(f"{rk}.out.{name}", m_full)
            rr = row_slices.get(name) if row_slices else None
            if rr is not None:
                r0, r1 = int(rr[0]), int(rr[1])
                if r0 < 0 or r1 <= r0 or r1 > m_full or (r0 % ROW_SHARD_TR) != 0 or ((r1 - r0) % ROW_SHARD_TR) != 0:
                    raise ValueError(
                        f"{unit}: invalid row_slice {(r0, r1)} for m_out={m_full} (must be {ROW_SHARD_TR}-aligned)"
                    )
            else:
                r0, r1 = 0, m_full
            if up:   # the rounding target W F (original basis), rounded in the metric G
                correction = up_cache[leader][1]
                Wt = (W.to(device=correction.device, dtype=torch.float64) @ correction).to(dev, torch.float32)
                del correction
                pstats.setdefault(unit, {})["upstream"] = dict(
                    up_cache[leader][2], corr=float((Wt - W).pow(2).sum() / W.pow(2).sum().clamp_min(1e-30)))
                Wq = rotate_weight(Wt, U, V).contiguous()
                del Wt
            else:
                Wq = rotate_weight(W, U, V).contiguous()

            full = f"{unit}.weight"
            n_cov = int(hres.get("n", {}).get(leader, n_tok))
            use_srow_refit = bool(ctx.fp32_scales and n_cov >= 2048)
            sub_blk_info = None
            if two:
                Ho = hout[name].to(dev)
                if Ho.dim() == 3:
                    nb, blk, blk2 = int(Ho.shape[0]), int(Ho.shape[1]), int(Ho.shape[2])
                    if blk != blk2 or nb * blk != m_full or (blk % ROW_SHARD_TR) != 0:
                        raise ValueError(f"{unit}: invalid 3D block-diag H_out shape {tuple(Ho.shape)} for m={m_full}")
                    if V.b <= 0 or V.b > blk or (blk % V.b) != 0:
                        raise ValueError(
                            f"{unit}: output rotation block {V.b} must divide 3D H_out block size {blk}"
                        )
                    if rr is not None and ((r0 % blk) != 0 or (r1 % blk) != 0):
                        raise ValueError(
                            f"{unit}: 3D block-diag row_slice {(r0, r1)} must be aligned to block size {blk}"
                        )
                    b0, b1 = r0 // blk, r1 // blk
                    Hoq_full = rotate_blocks(Ho, V.signs, v_block=V.b)
                    ho_orig_mean = float(torch.diagonal(Ho.float(), dim1=-2, dim2=-1).mean().clamp_min(1e-30).item())
                    hoq_mean = float(torch.diagonal(Hoq_full.float(), dim1=-2, dim2=-1).mean().clamp_min(1e-30).item())
                    del Ho
                    Hop_full = prepare_hout_blocks(Hoq_full, ctx.damp_out)
                    pre_in = precompute_twosided_in(Hq, ctx.damp, d=16, what=name)
                    sub_names: list[str] = []
                    for bi in range(b0, b1):
                        sn = f"{name}__blk{bi:04d}"
                        sub_names.append(sn)
                        w_b = Wq[bi * blk : (bi + 1) * blk].contiguous()
                        q_b = c.quantizer(full, fp32_scales=ctx.fp32_scales, srow_refit=use_srow_refit)
                        items.append(Item(name=sn, W=w_b, H=Hq, q=q_b, Hop=Hop_full[bi], precomputed_in=pre_in))
                    if ctx.up_on and not slim_vram:
                        hoq_b[name] = Hoq_full[b0:b1].contiguous()
                    del Hoq_full, Hop_full
                    sub_blk_info = (sub_names, b0, b1, blk, ho_orig_mean, hoq_mean)
                    Wq_save = Wq[r0:r1].contiguous() if ctx.up_on else None
                    del Wq
                else:
                    if rr is not None:
                        raise ValueError(
                            f"{unit}: cannot row-shard dense 2D H_out matrix (shape {tuple(Ho.shape)}); must remain atomic"
                        )
                    Hoq = rotate_hessian(Ho, V)
                    del Ho
                    on_host = is_cuda and wide_fp64_to_host(dev, int(Hoq.shape[0]), fp64_matrices=3)
                    if on_host:
                        log(f"  {unit}: preparing and factoring {Hoq.shape[0]} x {Hoq.shape[1]} output Hessian in host RAM")
                    Hop = prepare_hout(Hoq.cpu() if on_host else Hoq, ctx.damp_out)
                    if ctx.up_on and not slim_vram:
                        hoq_b[name] = Hoq
                    else:
                        del Hoq
                    q = c.quantizer(full, fp32_scales=ctx.fp32_scales, srow_refit=use_srow_refit)
                    items.append(Item(name=name, W=Wq, H=Hq, q=q, Hop=Hop, group=None, consume_w=False))
                    Wq_save = None
            else:
                q = (Plain8Quantizer(full, fp32_scales=ctx.fp32_scales) if plain == "plain8"
                     else c.quantizer(full, fp32_scales=ctx.fp32_scales, srow_refit=use_srow_refit))
                if rr is not None:
                    v_aligned = (V.b <= 1) or ((r0 % V.b) == 0 and (r1 % V.b) == 0)
                    Wq_sl = Wq[r0:r1].contiguous()
                    del Wq
                    items.append(Item(name=name, W=Wq_sl, H=Hq, q=q, Hop=None, group=None, consume_w=v_aligned))
                else:
                    items.append(Item(name=name, W=Wq, H=Hq, q=q, Hop=None, group=key, consume_w=True))
                Wq_save = None
            meta_b[name] = (
                role, leader, key, None if slim_vram else W, U, V, plain, c, (m_full, n_in),
                rr, sub_blk_info, Hq if (rr is not None or sub_blk_info is not None) else None, Wq_save,
            )
            if slim_vram:
                del W
        up_cache.clear()
        hq_cache.clear()
        if slim_vram:
            h_gpu.clear()
            torch.cuda.empty_cache()
        prof.stop(_ps)

        t0 = time.time()
        _ps = prof.start("dense.round_items")
        res = round_items(items, damp=ctx.damp, lazy=ctx.lazy)
        prof.stop(_ps)
        t_round_tot += time.time() - t0
        item_by_name = {it.name: it for it in items}
        for it in items:
            it.Hop = None

        for e in batch:
            name = e["name"]
            (
                role, leader, key, W_saved, U, V, plain, c, w_full_shape,
                rr, sub_blk_info, Hq_saved, Wq_save,
            ) = meta_b[name]
            m_full, n_in = w_full_shape
            if sub_blk_info is not None:
                sub_names, b0, b1, blk, ho_orig_mean, hoq_mean = sub_blk_info
                sub_rs = [res[sn] for sn in sub_names]
                r = Result(
                    Q=torch.cat([sr.Q for sr in sub_rs], dim=0),
                    s=torch.cat([sr.s for sr in sub_rs], dim=0),
                    states=torch.cat([sr.states for sr in sub_rs], dim=0),
                    twosided=True,
                    sec=sum(sr.sec for sr in sub_rs),
                )
                it_ref = None
                for sn in sub_names:
                    item_by_name[sn].W = None
                    item_by_name[sn].H = None
            else:
                it_ref = item_by_name[name]
                r = res[name]

            n_rounded += 1
            n_twosided += int(r.twosided)
            unit = f"{pfx}{ck(name)}"
            full = f"{unit}.weight"
            H = hres["H"][leader].to(dev) if leader not in h_gpu else h_gpu[leader]
            dead_in = int((torch.diagonal(H) <= 0).sum())

            if rr is not None:
                r0, r1 = int(rr[0]), int(rr[1])
                rows_sl = r1 - r0
                v_aligned = (V.b <= 1) or ((r0 % V.b) == 0 and (r1 % V.b) == 0)
                Q_sl = None
                if v_aligned:
                    W_full = layer.get_submodule(name).weight.data.to(dev, torch.float32) if W_saved is None else W_saved
                    W_sl = W_full[r0:r1]
                    if V.b <= 1:
                        Q_sl = U.inv(r.Q.double()).to(r.Q.dtype)
                    else:
                        V_sl = RHT.from_signs(_neg(V)[r0:r1], V.b, device=dev)
                        Q_sl = unrotate_weight(r.Q, U, V_sl)
                    if sub_blk_info is not None:
                        _, b0, b1, _, ho_orig_mean, hoq_mean = sub_blk_info
                        if not ctx.up_on:
                            Ho_sl = hout[name][b0:b1].to(dev, torch.float32)
                            qterms = _slice_quadratic_terms(W_sl, Q_sl, H, Ho_sl, ho_mean_diag=ho_orig_mean)
                            del Ho_sl
                        else:
                            qterms = _slice_quadratic_terms(W_sl, Q_sl, H)
                            if name in hoq_b:
                                Hoq_sl = hoq_b.pop(name)
                            else:
                                Ho_sl = hout[name][b0:b1].to(dev)
                                Hoq_sl = rotate_blocks(Ho_sl, V.signs[r0:r1], v_block=V.b)
                                del Ho_sl
                            qterms_r = _slice_quadratic_terms(Wq_save, r.Q, Hq_saved, Hoq_sl, ho_mean_diag=hoq_mean)
                            qterms["proxy2_num"] = qterms_r["proxy2_num"]
                            qterms["proxy2_den"] = qterms_r["proxy2_den"]
                            del Hoq_sl
                    else:
                        qterms = _slice_quadratic_terms(W_sl, Q_sl, H)
                    if slim_vram:
                        del W_full
                else:
                    if getattr(ctx, "keep_orig", False):
                        raise ValueError(
                            f"{unit}: keep_orig with row_slice {(r0, r1)} requires V.b={V.b} to divide slice boundaries"
                        )
                    qterms = _slice_quadratic_terms(it_ref.W, r.Q, Hq_saved)

                sl_wmse = float(qterms["wmse_num"] / max(qterms["wmse_den"], 1e-30))
                sl_proxy = 0.0 if qterms["proxy_den"] <= 0.0 and qterms["proxy_num"] <= 0.0 else (
                    float("inf") if qterms["proxy_den"] <= 0.0 else float(qterms["proxy_num"] / qterms["proxy_den"])
                )
                if not (math.isfinite(sl_proxy) and math.isfinite(sl_wmse)):
                    raise ValueError(
                        f"{unit}[{r0}:{r1}]: non-finite quantization error (wmse={sl_wmse:.4g}, proxy={sl_proxy:.4g})"
                    )
                st = dict(
                    role=role,
                    shape=[rows_sl, n_in],
                    proxy=sl_proxy,
                    wmse=sl_wmse,
                    sec=r.sec,
                    twosided=r.twosided,
                    dead_in=dead_in,
                    _row_slice=dict(row_range=[r0, r1], full_rows=m_full, **qterms),
                )
                if "proxy2_num" in qterms:
                    st["proxy2"] = float(qterms["proxy2_num"] / max(qterms["proxy2_den"], 1e-30))
                st.update(pstats.pop(unit, {}))
                stats_by_name[name] = (unit, st)
                if ctx.keep_orig and Q_sl is not None:
                    orig[name] = Q_sl.cpu()
                del Q_sl
                s_row = (r.s.to(torch.float32) if ctx.fp32_scales else r.s.to(torch.float16)).cpu()
                si_key = key if U.b > 1 else None
                o_neg = _neg(V)[r0:r1].contiguous() if V.b > 1 else None
                w_rec_shape = (rows_sl, n_in)
            else:
                W = layer.get_submodule(name).weight.data.to(dev, torch.float32) if W_saved is None else W_saved
                Q = unrotate_weight(r.Q, U, V)
                if sub_blk_info is not None:
                    p1 = proxy_error(W, Q, H)
                    p2_orig = proxy2_blocks(W, Q, H, hout[name].to(dev)) if not ctx.up_on else None
                else:
                    ho_orig_norm = None
                    if r.twosided and not ctx.up_on:
                        Ho_orig = hout[name].to(dev, torch.float32)
                        ho_orig_norm = Ho_orig / torch.diagonal(Ho_orig).mean().clamp_min(1e-30)
                        del Ho_orig
                    p1, p2_orig = proxy_errors(W, Q, H, ho_orig_norm)
                    del ho_orig_norm
                st = dict(role=role, shape=list(w_full_shape), proxy=p1,
                          wmse=float((W - Q).pow(2).sum() / W.pow(2).sum().clamp_min(1e-30)), sec=r.sec,
                          twosided=r.twosided, dead_in=dead_in)
                if slim_vram:
                    del W, H
                if (not (math.isfinite(st["proxy"]) and math.isfinite(st["wmse"]))
                        or (st["wmse"] > 1.0 and st["proxy"] > 1.0)):
                    raise ValueError(
                        f"{unit}: runaway quantization error "
                        f"(wmse={st['wmse']:.4g}, proxy={st['proxy']:.4g}); refusing to write damaged tensor"
                    )
                if r.twosided:
                    if not ctx.up_on:
                        st["proxy2"] = p2_orig
                    elif sub_blk_info is not None:
                        if name in hoq_b:
                            Hoq = hoq_b.pop(name)
                        else:
                            Ho = hout[name].to(dev)
                            Hoq = rotate_blocks(Ho, V.signs, v_block=V.b)
                            del Ho
                        st["proxy2"] = proxy2_blocks(Wq_save, r.Q, Hq_saved, Hoq)
                        del Hoq
                    else:
                        if name in hoq_b:
                            Hoq = hoq_b.pop(name)
                        else:
                            Ho = hout[name].to(dev)
                            Hoq = rotate_hessian(Ho, V)
                            del Ho
                        st["proxy2"] = proxy2(it_ref.W, r.Q, it_ref.H, Hoq / torch.diagonal(Hoq).mean().clamp_min(1e-30))
                        del Hoq
                st.update(pstats.pop(unit, {}))   # a floored tensor: its protection record
                # Universal per-tensor reconstruction-error guard: catches degenerate matrices
                # (e.g., near-identity joining projections like 0.85*I + small under 128x128 RHT)
                # whose relative weight-space MSE vastly exceeds the codebook's expected error.
                from fitq.convert.protect import bits_of as _protect_bits, check_recon_guard, label as _protect_label
                _rg_triggered, _rg_limit = check_recon_guard(c, st["wmse"])
                if _rg_triggered:
                    _w_orig = layer.get_submodule(name).weight.data
                    _orig_bytes = int(_w_orig.numel() * _w_orig.element_size())
                    _packed_bytes = int(_w_orig.numel() * _protect_bits(c) / 8.0)
                    _delta_b = max(0, _orig_bytes - _packed_bytes)
                    _from_lbl = _protect_label(c)
                    if ctx.protect is not None and ctx.protect.mode == "off":
                        log(
                            f"  WARNING: recon_guard would protect {unit} ({_from_lbl}): "
                            f"wmse={st['wmse']:.4%} > limit={_rg_limit:.2%} (--protect off)"
                        )
                    else:
                        st["protected"] = "exact"
                        st["protect_from"] = _from_lbl
                        st["protect_why"] = "recon_guard"
                        st["recon_guard_limit"] = float(_rg_limit)
                        st["delta_bytes"] = _delta_b
                        log(
                            f"  WARNING: recon_guard: {unit} ({_from_lbl}) wmse={st['wmse']:.4%} "
                            f"> limit={_rg_limit:.2%} -> storing exact (+{_delta_b / 1e6:.2f} MB)"
                        )
                        pstats[unit] = st
                        if getattr(ctx, "keep_orig", False):
                            orig[name] = _w_orig.detach().to(torch.float32).cpu()
                        del Q
                        if it_ref is not None:
                            it_ref.W = None
                            it_ref.H = None
                        continue
                stats_by_name[name] = (unit, st)
                if getattr(ctx, "keep_orig", False):
                    orig[name] = Q.cpu()
                del Q
                s_row = (r.s.to(torch.float32) if ctx.fp32_scales else r.s.to(torch.float16)).cpu()
                si_key = key if U.b > 1 else None
                o_neg = _neg(V) if V.b > 1 else None
                w_rec_shape = w_full_shape

            if plain == "plain8":
                rec = Plain8Tensor(name=full, layer=l, shape=w_rec_shape, u8=r.u8.cpu(), s_row=s_row,
                                   sign_in=si_key, rot_in=U.b, out_neg=o_neg, rot_out=V.b, role=role, stats=st)
            else:
                st_dtype = torch.int64 if getattr(c.pm, "is_split", False) else torch.int32
                rec = PackedTensor(name=full, layer=l, shape=w_rec_shape, code=c.describe(),
                                   states=r.states.to(st_dtype).cpu(), s_row=s_row, sign_in=si_key, rot_in=U.b,
                                   out_neg=o_neg, rot_out=V.b, role=role, stats=st)
            built_by_name[name] = (key, U, rec)
            if it_ref is not None:
                it_ref.W = None
                it_ref.H = None
        del items, res, meta_b, hoq_b, h_gpu
        if slim_vram:
            torch.cuda.empty_cache()

    log(f"  {pfx}: {n_rounded} linears rounded ({n_twosided} two-sided) {t_round_tot:.1f}s")
    records, stats = [], {}
    for e in order_entries:
        name = e["name"]
        if name not in built_by_name:
            continue
        key, U, rec = built_by_name[name]
        unit, st = stats_by_name[name]
        stats[unit] = st
        _sign_record(ctx, key, U, records)
        records.append(rec)
    stats.update(pstats)   # protected exact tensors: their decision (convert.py writes them exact)
    return records, stats, orig


def plan_dense_tasks(layer, l: int, pfx: str, rk: str, hres: dict, hout: dict | set | None, ctx: LayerCtx, log,
                     only: set | None = None, stage: int = 0, *, n_gpus: int = 1,
                     min_row_shard_rows: int | None = None) -> dict:
    """Partition the independent dense linears of one stage into code-aware LPT-ordered, 100% bit-exact tasks.

    Model-agnostic (zero model/projection/shape hardcoding):
      - Full dense 2D two-sided linears (dense H_out [m, m]) stay 100% atomic (NEVER split/approximated)
        and schedule largest-first (LPT) so heavy MLPs start ahead of attention.
      - When ``n_gpus >= 2``, wide one-sided linears and wide 3D block-diagonal two-sided linears
        (``out_rows >= min_row_shard_rows``, default 4096) automatically split into aligned row-block
        slices targeting ``>= 2 * n_gpus`` heavy tasks so 4-8 GPUs stay saturated with 0-bit exact parity.
      - ``hout`` may be a ``{name: Tensor}`` dict, a ``{name: shape_tuple}`` dict, or a ``set[str]`` of
        available dense linear names.
    Returns ``{"tasks": [...], "order": [...], "pstats_exact": {...}, "expected_slices": {...}}``.
    """
    names = _validate_dense_linears(layer, pfx, hres)
    n_tok = int(hres.get("n_tok") or max(hres.get("n", {}).values(), default=0))
    ck = ctx.settings.checkpoint_local if ctx.settings is not None else (lambda n: n)
    min_rows = resolve_min_row_shard_rows(min_row_shard_rows)
    order: list[str] = []
    pstats_exact: dict = {}
    plan_entries: list[dict] = []
    for name in names:
        if only is not None and name not in only:
            continue
        unit, entry, pstat = _classify_dense_linear(
            layer, name, l, pfx, rk, hres, hout, ctx, n_tok, ck, log, log_floored=False,
        )
        if entry is None:
            if unit is not None and pstat is not None:
                pstats_exact[unit] = pstat
            continue
        numel = int(entry["numel"])
        plain = entry["plain"]
        two = bool(entry["two"])
        c = entry["c"]
        cost = max(1, numel * _choice_cost_weight(c) * (2 if two else 1))
        idx = len(order)
        order.append(name)
        bk = plain if plain is not None else (
            c.batch_key() if hasattr(c, "batch_key") else (
                c.describe().get("code"), c.describe().get("effort"), c.describe().get("end"), c.describe().get("kernel")
            )
        )
        hout_blk = detect_hout_block_size(hout, name, int(entry["m"])) if two else None
        plan_entries.append({
            "name": name,
            "unit": unit,
            "leader": entry["leader"],
            "key": entry["key"],
            "batch_key": bk,
            "plain": plain,
            "two": two,
            "m": int(entry["m"]),
            "n": int(entry["n"]),
            "numel": numel,
            "cost": cost,
            "first_idx": idx,
            "hout_blk": hout_blk,
        })
    eff_n_gpus = int(n_gpus)
    if getattr(ctx, "keep_orig", False):
        # Never split a linear whose V.b does not divide slice alignment when keep_orig needs slice-local unrotation
        for pe in plan_entries:
            v_b = ctx.rots.get(f"{rk}.out.{pe['name']}", pe["m"]).b
            if v_b > 128 and (pe["hout_blk"] is None or (pe["hout_blk"] % v_b) != 0):
                pe["m"] = 0
    tasks = plan_row_sharded_dense_tasks(plan_entries, stage=stage, n_gpus=eff_n_gpus, min_rows=min_rows)
    expected_slices: dict[str, int] = {}
    unit_by_name = {pe["name"]: pe["unit"] for pe in plan_entries}
    for t in tasks:
        if t.get("row_range") is not None:
            u = unit_by_name[t["names"][0]]
            expected_slices[u] = int(t["num_slices"])
    return {"tasks": tasks, "order": order, "pstats_exact": pstats_exact, "expected_slices": expected_slices}


def assemble_dense_tasks(order: list[str], parts: list[dict], pfx: str, ctx: LayerCtx,
                         pstats_exact: dict | None = None,
                         expected_slices: dict[str, int] | None = None) -> tuple[list, dict, dict]:
    """Assemble completed dense shard parts (atomic or row-sliced) back into ``(records, stats, orig)``
    in exact ``round_dense`` order.

    Places every ``SignVector`` right before the first tensor record referencing it (deduplicated via
    ``ctx.signs_done``), validates & concatenates row-sliced tensors deterministically, and refuses loudly
    on any missing/corrupt/mismatched slice.
    """
    ck = ctx.settings.checkpoint_local if ctx.settings is not None else (lambda n: n)
    signs_by_key: dict[str, SignVector] = {}
    recs_by_unit: dict[str, list[tuple[object, dict, torch.Tensor | None]]] = {}
    all_stats: dict = {}
    all_orig: dict = {}
    for part in parts:
        p_stats = part["stats"]
        p_orig = part.get("orig") or {}
        for r in part["records"]:
            if isinstance(r, SignVector):
                prev = signs_by_key.get(r.key)
                if prev is not None:
                    if prev.block != r.block or not torch.equal(prev.neg, r.neg):
                        raise ValueError(f"dense shard assembly: sign vector mismatch for {r.key}")
                else:
                    signs_by_key[r.key] = r
            else:
                nm = r.name[:-len(".weight")] if r.name.endswith(".weight") else r.name
                st_r = p_stats.get(nm)
                # Find corresponding orig entry (keyed by local module name)
                orig_r = None
                if p_orig:
                    for oname, ot in p_orig.items():
                        if f"{pfx}{ck(oname)}" == nm:
                            orig_r = ot
                            break
                recs_by_unit.setdefault(nm, []).append((r, st_r, orig_r))
        all_stats.update(p_stats)
        all_orig.update(p_orig)
    records, stats, orig = [], {}, {}
    for name in order:
        unit = f"{pfx}{ck(name)}"
        entries_u = recs_by_unit.get(unit)
        if not entries_u:
            if expected_slices and unit in expected_slices:
                raise ValueError(
                    f"dense row-shard assembly for {unit}: missing all {expected_slices[unit]} expected slices"
                )
            st_u = all_stats.get(unit)
            if isinstance(st_u, dict) and st_u.get("protected") == "exact":
                stats[unit] = st_u
                continue
            raise KeyError(unit)
        is_sliced = (
            len(entries_u) > 1
            or (isinstance(entries_u[0][1], dict) and "_row_slice" in entries_u[0][1])
            or (expected_slices is not None and unit in expected_slices)
        )
        if is_sliced:
            exp_n = (expected_slices or {}).get(unit)
            rec, st_final, orig_final = assemble_row_sliced_record(
                unit, name, entries_u, expected_num_slices=exp_n,
            )
            # Apply the exact same per-tensor reconstruction-error guard to row-sharded dense linears.
            from fitq.convert.protect import check_recon_guard
            _rec_code = (rec.code or {}).get("code") if isinstance(rec, PackedTensor) else "plain8"
            _rg_trig, _rg_lim = check_recon_guard(_rec_code, float(st_final.get("wmse", 0.0)))
            if _rg_trig and (ctx.protect is None or ctx.protect.mode != "off"):
                _shp = st_final.get("shape") or list(rec.shape)
                _numel = int(_shp[0]) * int(_shp[1]) if len(_shp) == 2 else 0
                _orig_b = _numel * 2  # BF16/FP16 checkpoint bytes
                _packed_b = int(_numel * (float((rec.code or {}).get("bits", 8.0)) if isinstance(rec, PackedTensor) else 8.0) / 8.0)
                st_final["protected"] = "exact"
                st_final["protect_from"] = str(_rec_code)
                st_final["protect_why"] = "recon_guard"
                st_final["recon_guard_limit"] = float(_rg_lim)
                st_final["delta_bytes"] = max(0, _orig_b - _packed_b)
                stats[unit] = st_final
                continue
        else:
            rec, st_final, orig_final = entries_u[0]
            if st_final is None:
                st_final = all_stats[unit]
        skey = getattr(rec, "sign_in", None)
        if skey is not None and skey not in ctx.signs_done:
            ctx.signs_done.add(skey)
            records.append(signs_by_key[skey])
        records.append(rec)
        stats[unit] = st_final
        if orig_final is not None:
            orig[name] = orig_final
        elif not is_sliced and name in all_orig:
            orig[name] = all_orig[name]
    if pstats_exact:
        stats.update(pstats_exact)
    return records, stats, orig


# ----------------------------------------------------------------------------------------------------------------------
# routed experts
# ----------------------------------------------------------------------------------------------------------------------
FALLBACKS = ("layer", "diag")


def blend(R: torch.Tensor, gsum: torch.Tensor, n: torch.Tensor, N: float, kind: str,
          A: torch.Tensor | None = None, ntok: int = 0) -> torch.Tensor:
    """Coverage blend of block output statistics -> per-token statistic [E, nb, b, b] fp64 (MoE rounding ers.blend,
    unchanged): alpha * R / gsum + (1 - alpha) * F, alpha = n / (n + N); F = 'layer' (down: the layer-wide all-token
    statistic A / ntok) or 'diag' (gate / up: the diagonal of the expert's own R / gsum; their outputs are private)."""
    assert kind in FALLBACKS, kind
    R = R.double()
    g = gsum.double().view(-1, 1, 1, 1)
    Rn = torch.where(g > 0, R / g.clamp_min(1e-300), torch.zeros_like(R))
    if N <= 0:
        return Rn
    if kind == "layer":
        F = (A.double() / max(int(ntok), 1)).unsqueeze(0)
    else:
        F = torch.diag_embed(torch.diagonal(Rn, dim1=-2, dim2=-1))
    a = (n.double() / (n.double() + N)).view(-1, 1, 1, 1)
    return a * Rn + (1 - a) * F


def rotate_blocks(Hb: torch.Tensor, signs: torch.Tensor, v_block: int | None = None) -> torch.Tensor:
    """V H V^T for block-diagonal H [nb, b, b] and V = blockdiag(Had_{vb}) diag(signs) where vb divides b:
    per block blockdiag(Had_{vb}) diag(s_k) H_kk diag(s_k) blockdiag(Had_{vb}) (fp64; ers.rotate_blocks)."""
    nb, b = Hb.shape[-3], Hb.shape[-1]
    vb = b if v_block is None else int(v_block)
    if vb <= 0 or vb > b or b % vb != 0:
        raise ValueError(f"v_block {vb} must divide block size {b}")
    s = signs.double().view(nb, b).to(Hb.device)
    h = hadamard_matrix(vb, Hb.device, torch.float64)
    X = Hb.double() * s.unsqueeze(-1) * s.unsqueeze(-2)
    if vb == b:
        return h @ X @ h
    m = b // vb
    lead = X.shape[:-2]
    Y = (h @ X.reshape(*lead, m, vb, b)).reshape(*lead, b, b)
    return (Y.reshape(*lead, b, m, vb) @ h).reshape(*lead, b, b)


def expert_out_blocks(hx: dict, es: list[int], p: str, D: int, device=None) -> torch.Tensor:
    """Blended output statistics [E', nb, b, b] (original basis, fp64) of projection p for experts es (MoE rounding
    HoutSource.blocks: down blends toward the layer-wide statistic, gate / up toward their own diagonal)."""
    key = {"gate": "Rg", "up": "Ru", "down": "Rd"}[p]
    if key not in hx:
        raise StatsError(f"output statistics lack {key} (projection {p}): no identity fallback")
    kind = "layer" if p == "down" else "diag"
    R, gsum, n, Ad = hx[key][es], hx["gsum"][es], hx["n"][es], hx.get("Ad")
    if device is not None:
        R, gsum, n = R.to(device), gsum.to(device), n.to(device)
        if Ad is not None:
            Ad = Ad.to(device)
    return blend(R, gsum, n, 2 * D, kind, Ad, hx.get("ntok", 0))


def _cuda_avail_vram_bytes(dev_obj: torch.device) -> int:
    free_b = int(_cap_mem_get_info(dev_obj)[0])
    cached_free = max(0, int(torch.cuda.memory_reserved(dev_obj)) - int(torch.cuda.memory_allocated(dev_obj)))
    return free_b + cached_free


def _max_onesided_expert_batch(I: int, D: int, dev) -> int:
    """Compute the VRAM-safe maximum number of one-sided MoE experts to group into one round_items() call.
    Accounts for peak live per-expert fp32 tensors across prep_sub + ldlq_multi (Ws, Wr, W, Q, capture states, Hq,
    R, Hr, U): (14 * I * D + 4 * D * D + 4 * I * I) * 4 bytes. On CUDA uses 45% of available device memory; on
    non-CUDA uses 1.5 GiB. Clamped to [1, 256]."""
    true_per_exp_b = (14 * I * D + 4 * D * D + 4 * I * I) * 4
    dev_obj = torch.device(dev)
    if dev_obj.type == "cuda":
        vram_budget = int(0.45 * _cuda_avail_vram_bytes(dev_obj))
    else:
        vram_budget = int(1.5 * (1 << 30))
    return max(1, min(256, vram_budget // max(1, true_per_exp_b)))


def _max_twosided_expert_batch(I: int, D: int, dev, min_chunk: int) -> int:
    """Compute the VRAM-safe maximum number of two-sided MoE experts to group into one round_items() call.
    Accounts for peak live per-expert fp32 tensors + block-diagonal output factors across PIPE_GROUPS=2 streams.
    Clamped to [min_chunk, 64]."""
    per_exp_b = (24 * I * D + 6 * D * D + 6 * I * I + (2 * I + D) * BLK * 4) * 4
    dev_obj = torch.device(dev)
    if dev_obj.type == "cuda":
        vram_budget = int(0.35 * _cuda_avail_vram_bytes(dev_obj))
    else:
        vram_budget = int(1.0 * (1 << 30))
    return max(int(min_chunk), min(64, vram_budget // max(1, per_exp_b)))


def _max_shared_down_expert_batch(I: int, D: int, dev) -> int:
    """Compute the VRAM-safe maximum number of routed ``down_proj`` experts to round together when using a
    full ``[D, D]`` shared-expert ``H_out`` factor (FP64 ``Hop`` + FP32 ``UoA`` + Cholesky workspace; separated
    from one-sided ``gate_up`` and without per-expert ``ho_norm``). Uncapped up to ``128`` based on live VRAM."""
    per_exp_b = D * D * 12 + (12 * I * D + 4 * I * I) * 4
    peak_chol_b = 4 * D * D * 8
    dev_obj = torch.device(dev)
    if dev_obj.type == "cuda":
        vram_budget = max(0, int(0.45 * _cuda_avail_vram_bytes(dev_obj)) - peak_chol_b)
    else:
        vram_budget = max(0, int(1.0 * (1 << 30)) - peak_chol_b)
    return max(1, min(128, vram_budget // max(1, per_exp_b)))


# Measured per-code encoder cost table (tenths of ms per 512 tiles at starts=1) as ``(cost_k512, cost_k1024)``.
# Anchored on sm_80 interleaved encoder benchmarks; piecewise-linear in beam ``keep`` and linear in ``starts``.
_CODE_COST_512_1024: dict[str, tuple[int, int]] = {
    # FITQ 2.0-dev codes (V16, V8, V4)
    "fq0p5": (53, 93),
    "fq0p75": (156, 285),
    "fq1": (72, 106),
    "fq1p25": (181, 340),
    "fq1p5": (492, 900),
    "fq1p75": (119, 172),
    "fq2": (134, 209),
    "fq2p5": (186, 323),
    "fq3": (163, 254),
    "fq3p5": (152, 226),
    "fq4": (203, 339),
    "fq4p5": (355, 660),
    "fq5": (177, 300),
    "fq5p5": (158, 240),
    "fq6": (205, 350),
}


def _choice_sort_key(c) -> tuple:
    if isinstance(c, str):
        return (0, c, 0, 0, "", "")
    return (
        1,
        str(c.name),
        int(c.keep),
        int(getattr(c, "starts", 1)),
        str(getattr(c, "end", "")),
        str(getattr(c, "kernel", "")),
    )


def _choice_cost_weight(c) -> int:
    """Deterministic integer cost per tile unit from code family, beam ``keep``, and multi-start ``starts``."""
    if isinstance(c, str):
        return 16
    name = str(c.name)
    keep = max(1, int(c.keep))
    starts = max(1, int(getattr(c, "starts", 1)))
    pair = _CODE_COST_512_1024.get(name)
    if pair is None:
        return max(1, (keep * starts) // 4)
    c512, c1024 = pair
    if keep >= 512:
        base = c512 + ((c1024 - c512) * (keep - 512) + 256) // 512
    else:
        base = max(1, (c512 * keep + 256) // 512)
    return max(1, int(base) * starts)


def plan_expert_tap_chunks(
    E: int,
    tap_chunk: int,
    expert_chunk: int,
    ctx: LayerCtx,
    pfx: str,
    xm: str,
) -> list[tuple[int, list[int], list[str]]]:
    """Partition routed experts into code-homogeneous, LPT cost-ordered tap chunks of size ``<= tap_chunk``.

    Returns ``[(c0_offset, es_tap, sub_keys), ...]`` where each chunk's claim tag is ``t{c0_offset:04d}`` and
    sub-chunk keys are ``e{c0_offset + s0:04d}``. When ``E <= tap_chunk`` or all experts share one code, keys
    match legacy ``0, tap_chunk, ...`` / ``e0000, e0008, ...`` identically. Chunk identities and ordering are
    strictly deterministic from the width map and ``_CODE_COST_512_1024`` so multi-GPU resume never mismatches.
    """
    if E <= 0:
        return []
    tap_c = max(1, int(tap_chunk))
    exp_c = max(1, int(expert_chunk))
    sigs: list[tuple] = []
    costs: list[int] = []
    for e in range(E):
        c_gu = ctx.choice_of("experts", f"{pfx}{xm}.{e}.gate_up")
        c_dn = ctx.choice_of("experts", f"{pfx}{xm}.{e}.down")
        sigs.append((_choice_sort_key(c_gu), _choice_sort_key(c_dn)))
        # gate_up has 2x the tiles of down (2*I x D vs D x I)
        costs.append(2 * _choice_cost_weight(c_gu) + _choice_cost_weight(c_dn))

    if E <= tap_c:
        order = sorted(range(E), key=lambda e: (sigs[e], e))
        keys = [f"e{s0:04d}" for s0 in range(0, E, exp_c)]
        return [(0, order, keys)]

    buckets: dict[tuple, list[int]] = {}
    for e in range(E):
        buckets.setdefault(sigs[e], []).append(e)

    # Single uniform code: preserve exact legacy fixed-stride chunks
    if len(buckets) == 1:
        out: list[tuple[int, list[int], list[str]]] = []
        for c0 in range(0, E, tap_c):
            es = list(range(c0, min(E, c0 + tap_c)))
            keys = [f"e{c0 + s0:04d}" for s0 in range(0, len(es), exp_c)]
            out.append((c0, es, keys))
        return out

    raw_chunks: list[tuple[int, int, list[int], tuple]] = []
    for sig_key, es in buckets.items():
        cdn_key = sig_key[1]
        B = len(es)
        if B <= tap_c:
            tot_cost = sum(costs[e] for e in es)
            raw_chunks.append((tot_cost, es[0], es, cdn_key))
        else:
            n_parts = math.ceil(B / tap_c)
            base_sz, rem = divmod(B, n_parts)
            off = 0
            for pi in range(n_parts):
                sz = base_sz + (1 if pi < rem else 0)
                sub = es[off : off + sz]
                off += sz
                raw_chunks.append((sum(costs[e] for e in sub), sub[0], sub, cdn_key))

    # Coalesce tiny orphan buckets (<= 4 experts when tap_chunk >= 16) so 1-4 expert outliers never
    # waste an entire ExpertTap call pass or starve two-sided down_proj SMs. Prefer merging into a
    # same-c_dn chunk with headroom (keeps down_proj 100% code-homogeneous), then pack remaining tiny ones.
    if tap_c >= 16 and len(raw_chunks) > 1:
        tiny_thresh = min(4, max(1, tap_c // 4))
        kept_chunks: list[tuple[int, int, list[int], tuple]] = []
        tiny_chunks: list[tuple[int, int, list[int], tuple]] = []
        for ch in raw_chunks:
            if len(ch[2]) <= tiny_thresh:
                tiny_chunks.append(ch)
            else:
                kept_chunks.append(ch)
        if tiny_chunks:
            leftover_tiny: list[tuple[int, int, list[int], tuple]] = []
            for t_cost, t_first, t_es, t_cdn in tiny_chunks:
                # Find smallest same-c_dn chunk that can absorb t_es without exceeding tap_c
                best_idx = -1
                best_len = tap_c + 1
                for idx_k, (_kc, _kf, k_es, k_cdn) in enumerate(kept_chunks):
                    if k_cdn == t_cdn and len(k_es) + len(t_es) <= tap_c and len(k_es) < best_len:
                        best_len = len(k_es)
                        best_idx = idx_k
                if best_idx >= 0:
                    kc, kf, k_es, k_cdn = kept_chunks[best_idx]
                    merged_es = k_es + t_es
                    kept_chunks[best_idx] = (kc + t_cost, min(kf, t_first), merged_es, k_cdn)
                else:
                    leftover_tiny.append((t_cost, t_first, t_es, t_cdn))
            if leftover_tiny:
                # Pack any remaining tiny buckets together (grouping by c_dn first) up to tap_c
                leftover_tiny.sort(key=lambda item: (item[3], item[1]))
                cur_es: list[int] = []
                cur_cost = 0
                cur_first = 0
                cur_cdn = leftover_tiny[0][3]
                for t_cost, t_first, t_es, t_cdn in leftover_tiny:
                    if cur_es and len(cur_es) + len(t_es) > tap_c:
                        kept_chunks.append((cur_cost, cur_first, cur_es, cur_cdn))
                        cur_es = list(t_es)
                        cur_cost = t_cost
                        cur_first = t_first
                        cur_cdn = t_cdn
                    else:
                        if not cur_es:
                            cur_first = t_first
                            cur_cdn = t_cdn
                        else:
                            cur_first = min(cur_first, t_first)
                        cur_es.extend(t_es)
                        cur_cost += t_cost
                if cur_es:
                    kept_chunks.append((cur_cost, cur_first, cur_es, cur_cdn))
            raw_chunks = kept_chunks

    # LPT order: heaviest cost chunks first so multi-GPU workers claim slow t2/t2p5 buckets first
    raw_chunks.sort(key=lambda item: (-item[0], item[1]))
    plans: list[tuple[int, list[int], list[str]]] = []
    c0 = 0
    for _cost, _first_e, es, _cdn in raw_chunks:
        keys = [f"e{c0 + s0:04d}" for s0 in range(0, len(es), exp_c)]
        plans.append((c0, es, keys))
        c0 += len(es)
    return plans


_SHARED_INPUT_SUFFIXES = ("gate_proj", "up_proj", ".w1", ".w3", "shared_up_proj")
_SHARED_DOWN_SUFFIXES = ("down_proj", "shared_down_proj", ".w2")


def shared_down_hout_from_dense(
    hout_dense: dict | None,
    D: int,
    settings=None,
    layer: int | None = None,
    kp: str = "",
    triu: dict | None = None,
) -> torch.Tensor | None:
    """Resolve using logical shapes, expanding only the selected shared output."""
    triu = triu or {}
    if not hout_dense or D <= 0:
        return None
    shared_inputs = set(getattr(settings, "shared_expert_inputs", ()) or ())
    preferred: list[tuple[str, torch.Tensor]] = []
    fallback: list[tuple[str, torch.Tensor]] = []
    for k in sorted(hout_dense):
        if kp and not k.startswith(kp):
            continue
        t = hout_dense[k]
        if not isinstance(t, torch.Tensor):
            continue
        if (int(triu[k]) != D if k in triu else tuple(t.shape) != (D, D)):
            continue
        loc = local_name(k)
        if loc in shared_inputs:
            continue
        if settings is not None:
            from fitq.convert.settings import SettingsError
            try:
                role = role_of(k, settings, layer)
            except (UnknownRole, SettingsError):
                lr_map = getattr(settings, "linear_roles", None)
                role = lr_map.get(loc) if isinstance(lr_map, dict) else None
                if role is None:
                    continue
            if role != "shared":
                continue
            if loc.endswith(_SHARED_DOWN_SUFFIXES):
                preferred.append((k, t))
            elif not loc.endswith(_SHARED_INPUT_SUFFIXES):
                fallback.append((k, t))
        else:
            if ("shared_expert" in loc or "shared_down" in loc) and loc.endswith(_SHARED_DOWN_SUFFIXES):
                preferred.append((k, t))
    if not (preferred or fallback):
        return None
    key, t = (preferred or fallback)[0]
    if key in triu:
        from fitq.convert.hout_fast import unpack_sym_triu_fast
        return unpack_sym_triu_fast(t, D)
    return t


def assemble_expert_chunk_outputs(
    outs: dict,
    *,
    E: int,
    I: int,
    I2: int,
    D: int,
    pfx: str,
    rk: str,
    kp: str,
    xm: str,
    expert_chunk: int,
    reordered: bool,
    keep_orig: bool = False,
    gu_sign_rec: SignVector | None = None,
    records: list | None = None,
    orig: dict | None = None,
) -> tuple[list, dict, dict | None]:
    """Assemble per-tap-chunk expert outputs into canonical ``0..E-1`` ``(records, stats, orig)`` order.

    Shared by ``round_experts`` and ``moe_pipe.assemble_saved_moe_parts`` so 0-bit exact record, sign,
    and stat ordering is structurally identical across serial, multi-GPU, and async-commit paths.
    """
    out_records = [] if records is None else list(records)
    if gu_sign_rec is not None:
        out_records.append(gu_sign_rec)
    stats: dict = {}
    if orig is None and keep_orig:
        orig = {"gate_up_proj": torch.empty(E, I2, D), "down_proj": torch.empty(E, D, I)}
    if not reordered:
        for c0 in sorted(outs):
            for got in outs[c0]:
                out_records += got["records"]
                stats.update(got["stats"])
                if orig is not None:
                    for (kind, e), Q in got["orig"].items():
                        orig["down_proj" if kind == "down" else "gate_up_proj"][e] = Q
    else:
        gu_asis_by_e: dict[int, object] = {}
        gu_rec_by_e: dict[int, object] = {}
        dn_pre_by_e: dict[int, object] = {}
        dn_rec_by_e: dict[int, object] = {}
        stats_all: dict = {}
        rec_pfx = f"{pfx}{xm}."
        sign_pfx = f"{rk}.in.{kp}{xm}."
        for c0 in sorted(outs):
            for got in outs[c0]:
                stats_all.update(got["stats"])
                if orig is not None:
                    for (kind, e), Q in got["orig"].items():
                        orig["down_proj" if kind == "down" else "gate_up_proj"][e] = Q
                for rec in got["records"]:
                    is_sign = isinstance(rec, SignVector) or (
                        hasattr(rec, "entry") and isinstance(rec.entry, dict) and rec.entry.get("kind") == "signs"
                    )
                    if is_sign:
                        rkey = rec.key if isinstance(rec, SignVector) else rec.name
                        if rkey.startswith(sign_pfx) and rkey.endswith(".down"):
                            e_idx = int(rkey[len(sign_pfx):-len(".down")])
                            dn_pre_by_e[e_idx] = rec
                        else:
                            out_records.append(rec)
                        continue
                    rname = rec.name
                    if rname.startswith(rec_pfx) and rname.endswith(".gate_up"):
                        e_idx = int(rname[len(rec_pfx):-len(".gate_up")])
                        gu_rec_by_e[e_idx] = rec
                    elif rname.startswith(rec_pfx) and rname.endswith(".down"):
                        e_idx = int(rname[len(rec_pfx):-len(".down")])
                        dn_rec_by_e[e_idx] = rec
                    else:
                        out_records.append(rec)
        for ec0 in range(0, E, expert_chunk):
            es_canon = range(ec0, min(E, ec0 + expert_chunk))
            for e_idx in es_canon:
                if e_idx in gu_asis_by_e:
                    out_records.append(gu_asis_by_e[e_idx])
            for e_idx in es_canon:
                if e_idx in gu_rec_by_e:
                    out_records.append(gu_rec_by_e[e_idx])
            for e_idx in es_canon:
                if e_idx in dn_pre_by_e:
                    out_records.append(dn_pre_by_e[e_idx])
            for e_idx in es_canon:
                if e_idx in dn_rec_by_e:
                    out_records.append(dn_rec_by_e[e_idx])
            for e_idx in es_canon:
                k_g = f"{rec_pfx}{e_idx}.gate_up"
                if k_g in stats_all:
                    stats[k_g] = stats_all.pop(k_g)
            for e_idx in es_canon:
                k_d = f"{rec_pfx}{e_idx}.down"
                if k_d in stats_all:
                    stats[k_d] = stats_all.pop(k_d)
        if stats_all:
            stats.update(stats_all)
    return out_records, stats, orig


@torch.no_grad()
def round_experts(ex, l: int, pfx: str, rk: str, kp: str, rec_calls: list, hx: dict | None, ctx: LayerCtx, log,
                  tap_chunk: int = 64, chunks=None, shared_down_hout: torch.Tensor | None = None,
                  prior_etap=None, prior_etap_sig: str | None = None, prior_etap_apps: list[int] | None = None,
                  should_yield=None, hall_path=None, n_workers_hint: int = 1):
    """All routed experts of one block: Hessians from the recorded calls (chunks of experts), output statistics hx
    (hout 'experts' dict), every expert's stacked gate/up [2I, D] and down [D, I] through round_items. pfx = record
    prefix of the block ('model.language_model.layers.<l>.' / 'mtp.layers.0.'), rk = rotation key prefix ('L<l>' /
    'MTP'), kp = module prefix of the experts inside the block for the keys ('' / 'layers.0.').
    shared_down_hout: optional full [D, D] shared-expert down_proj H_out from hl['dense']; when two-sided mode is
    active (ctx.twosided) and per-expert block H_out is off, routed experts' packed down_proj weights are rounded
    two-sided with shared_down_hout rotated by each expert's own output signs at ctx.damp_out (zero extra capture,
    +0 B file size). Falls back cleanly to one-sided when absent.
    chunks: None, or a store with load(key) -> saved dict | None, before() (budget check; may stop the run, resumable)
    and save(key, dict): every chunk of ctx.expert_chunk experts is saved when done and taken from the store on a
    resumed run. The result is identical either way: a chunk depends only on its experts' Hessian taps, rotations
    (per key), statistics and a fresh quantiser per expert.
    Returns (records, stats, orig_experts or None)."""
    dev = ctx.device
    E, I2, D = ex.gate_up_proj.shape
    I = ex.down_proj.shape[2]
    gated = (I2 == 2 * I)
    xm = ctx.settings.experts_module if ctx.settings is not None else "mlp.experts"   # the record names' experts module
    # Plain experts need no two-sided output statistics.
    two = ctx.twosided and ctx.experts_twosided and any(
        ctx.choice_of("experts", f"{pfx}{xm}.{e}.{k}") != "plain8"
        for e in range(E) for k in ("gate_up", "down"))
    if hx is None and two:
        raise StatsError(f"{pfx}: no expert output statistics (two-sided experts need them)")
    if shared_down_hout is not None and (shared_down_hout.dim() != 2 or tuple(shared_down_hout.shape) != (D, D)):
        raise ValueError(
            f"{pfx}: shared_down_hout shape {tuple(shared_down_hout.shape)} != expected {(D, D)}"
        )
    use_shared_down = bool(
        ctx.twosided
        and not two
        and shared_down_hout is not None
        and any(
            ctx.choice_of("experts", f"{pfx}{xm}.{e}.down") != "plain8"
            for e in range(E)
        )
    )
    from fitq.convert.expert_batch import (
        SharedHoutPrep,
        batch_expert_post_metrics, release_rotated_inputs,
        sort_items_by_code,
        super_tap_limit,
    )
    from fitq.convert.expert_tap_fast import save_shared_hall, try_load_shared_hall

    Ho_shared_dev = shared_down_hout.to(dev) if use_shared_down else None
    Ho_shared_prep = SharedHoutPrep(Ho_shared_dev, ctx.damp_out) if Ho_shared_dev is not None else None
    Ho_shared_norm = (
        Ho_shared_dev.float() / torch.diagonal(Ho_shared_dev.float()).mean().clamp_min(1e-30)
        if Ho_shared_dev is not None
        else None
    )
    covN = 2 * D if ctx.cover_N is None else ctx.cover_N
    records, stats = [], {}
    orig = {"gate_up_proj": torch.empty(E, I2, D), "down_proj": torch.empty(E, D, I)} if ctx.keep_orig else None
    k_gu = f"{rk}.in.{kp}{xm}.gate_up"
    U_gu = ctx.rots.get(k_gu, D)
    _sign_record(ctx, k_gu, U_gu, records)
    outs: dict = {}        # tap-chunk offset -> its sub-chunk results in order (assembled in canonical 0..E-1 order below)
    deferred: dict = {}    # tap chunks another process (a card worker) has claimed: their parts are awaited
    claim = getattr(chunks, "claim", None)

    tap_plans = plan_expert_tap_chunks(E, tap_chunk, ctx.expert_chunk, ctx, pfx, xm)
    tap_by_c0 = {c0: (es_tap, keys) for c0, es_tap, keys in tap_plans}
    flat_order = [e for _, es_tap, _ in tap_plans for e in es_tap]
    reordered = (flat_order != list(range(E))) or any(len(es) != tap_chunk for _, es, _ in tap_plans[:-1])
    queue, qi = [c0 for c0, _, _ in tap_plans], 0
    cached_hall = try_load_shared_hall(hall_path, D, torch.device(dev)) if (hall_path is not None and prior_etap is None) else None
    route_cache: dict = {}
    # General N-GPU super-tap: fuse multiple tap chunks (up to VRAM & fair ceil(E / N) share) into ONE
    # ExpertTap pass and ONE cross-chunk code-grouped round_items batch, cutting redundant multi-GB SpilledCalls
    # passes and boosting CUDA trellis batch width B for any N = 1, 2, 3, 4, 6, 8 GPUs.
    _claimed_done: set[int] = set()
    _can_super_tap = bool(
        prior_etap is None
        and torch.device(dev).type == "cuda"
        and len(tap_plans) > 1
    )
    can_yield = bool(should_yield is not None and chunks is not None and not getattr(chunks, "lead", True))
    did_round_any = False
    yielded_early = False
    release_claim = getattr(chunks, "release_claim", None)
    try:
        while qi < len(queue) or deferred:
            if can_yield and did_round_any and should_yield():
                yielded_early = True
                break
            if qi == len(queue):   # only chunks claimed by other processes are left: poll all deferred without HOL blocking
                poll_fn = getattr(chunks, "poll", None)
                if poll_fn is not None:
                    progressed = False
                    for c0, keys in list(deferred.items()):
                        status, got_all = poll_fn(f"t{c0:04d}", keys)
                        if status == "done":
                            del deferred[c0]
                            outs[c0] = got_all
                            progressed = True
                        elif status == "taken_over":
                            del deferred[c0]
                            _claimed_done.discard(c0)
                            queue.append(c0)
                            progressed = True
                            break   # immediately work the chunk we just claimed instead of blocking on another worker
                    if progressed:
                        continue
                    # None ready or stale yet: let store enforce defer/Pending, budget check, and poll sleep
                    c0_first, keys_first = next(iter(deferred.items()))
                    chunks.wait_tick(f"t{c0_first:04d}", keys_first)
                    continue
                for c0, keys in list(deferred.items()):
                    del deferred[c0]
                    got_all = chunks.wait(f"t{c0:04d}", keys)
                    if got_all is None:            # its claimer stopped: this process took the chunk over
                        _claimed_done.discard(c0)
                        queue.append(c0)
                        break
                    outs[c0] = got_all
                continue
            c0 = queue[qi]
            qi += 1
            if c0 in _claimed_done:
                continue
            es_tap, keys = tap_by_c0[c0]
            starts = list(range(0, len(es_tap), ctx.expert_chunk))
            saved = {e0: (chunks.load(k) if chunks is not None else None) for e0, k in zip(starts, keys)}
            if all(v is not None for v in saved.values()):
                _claimed_done.add(c0)
                outs[c0] = [saved[e0] for e0 in starts]
                continue
            if claim is not None and not claim(f"t{c0:04d}"):
                deferred[c0] = keys
                _claimed_done.add(c0)
                continue
            _claimed_done.add(c0)
            fuse_group: list[tuple[int, list[int], list[str], list[int], dict]] = [(c0, es_tap, keys, starts, saved)]
            if _can_super_tap and qi < len(queue) and not (can_yield and should_yield()):
                max_super_e = super_tap_limit(
                    E,
                    D,
                    I,
                    _cuda_avail_vram_bytes(torch.device(dev)),
                    len(es_tap),
                    n_workers_hint=(1 if claim is None else n_workers_hint),
                )
                cur_e = len(es_tap)
                # Scan forward so adjacent LPT same-code chunks merge into B=64..128 code-pure encoder batches
                # (major CUDA trellis throughput win). In multi-GPU mode, stop fusing once remaining unclaimed
                # chunks drop below n_workers_hint so tail chunks stay spread across idle sibling GPUs.
                nw_hint = 1 if claim is None else max(1, int(n_workers_hint))
                live_open_fn = (
                    getattr(chunks, "is_open", None)
                    if (chunks is not None and claim is not None and nw_hint > 1)
                    else None
                )
                if live_open_fn is not None:
                    rem_unclaimed = sum(
                        1 for k in range(qi, len(queue))
                        if queue[k] not in _claimed_done and live_open_fn(f"t{queue[k]:04d}", tap_by_c0[queue[k]][1])
                    )
                else:
                    rem_unclaimed = sum(1 for k in range(qi, len(queue)) if queue[k] not in _claimed_done)
                for qj in range(qi, len(queue)):
                    nc0 = queue[qj]
                    if nc0 in _claimed_done:
                        continue
                    nes, nkeys = tap_by_c0[nc0]
                    if cur_e + len(nes) > max_super_e:
                        continue
                    if nw_hint > 1 and rem_unclaimed <= nw_hint and len(nes) > 8:
                        break
                    nstarts = list(range(0, len(nes), ctx.expert_chunk))
                    nsaved = {e0: (chunks.load(k) if chunks is not None else None) for e0, k in zip(nstarts, nkeys)}
                    if all(v is not None for v in nsaved.values()):
                        _claimed_done.add(nc0)
                        rem_unclaimed -= 1
                        outs[nc0] = [nsaved[e0] for e0 in nstarts]
                        continue
                    if claim is not None:
                        if not claim(f"t{nc0:04d}"):
                            deferred[nc0] = nkeys
                            _claimed_done.add(nc0)
                            rem_unclaimed -= 1
                            continue
                    _claimed_done.add(nc0)
                    rem_unclaimed -= 1
                    fuse_group.append((nc0, nes, nkeys, nstarts, nsaved))
                    cur_e += len(nes)
                    if cur_e >= max_super_e:
                        break
            _ps = prof.start("experts.tap")   # FITQ_CONV_PROF (off: None)
            if cached_hall is None and hall_path is not None and prior_etap is None:
                cached_hall = try_load_shared_hall(hall_path, D, torch.device(dev))
            tap_ids = [e for _, fes, _, _, _ in fuse_group for e in fes] if len(fuse_group) > 1 else es_tap
            from fitq.convert.expert_tap_fast import PrecomputedExpertGrams
            from fitq.convert.runtime.streamio import DeviceCallCache

            if isinstance(rec_calls, PrecomputedExpertGrams) and prior_etap is None and not rec_calls.has_tail_calls:
                eres = rec_calls.extract_subset(tap_ids, dev, cached_hall=cached_hall)
                if not deferred and all(c in _claimed_done for c in queue[qi:]):  # fused chunks lie ahead of qi
                    rec_calls.release_device_cache()
                tap = None
            else:
                tap = ExpertTap(ex, tap_ids, cached_hall=cached_hall, device=dev, route_cache=route_cache, ad_cap=ctx.ad_cap)
                if isinstance(rec_calls, PrecomputedExpertGrams) and prior_etap is None:
                    rec_calls.load_into_tap(tap)
                    from fitq.convert.capture import CompactTail
                    stream_src = rec_calls.tail_calls
                    if rec_calls.topup_quota is not None:
                        stream_src = route_cache.setdefault("tail", CompactTail(rec_calls))
                else:
                    if prior_etap is not None:
                        chunk_st, hall_st = load_loop_etap_chunk(
                            prior_etap,
                            c0,
                            es_tap,
                            need_hall=(cached_hall is None),
                            sig=prior_etap_sig,
                            expect_apps=prior_etap_apps,
                        )
                        tap.load_state(chunk_st, hall_state=hall_st)
                        del chunk_st, hall_st
                    stream_src = rec_calls
                call_cache = route_cache.get("__call_cache__")
                if call_cache is None:
                    call_cache = DeviceCallCache(dev, enabled=(len(tap_plans) > 1))
                    route_cache["__call_cache__"] = call_cache
                # VRAM-guarded device layer call cache (0-bit identical to calls_on; falls back seamlessly on tight VRAM)
                _t_quota = getattr(rec_calls, "topup_quota", None)
                _t_start = 0 if isinstance(rec_calls, PrecomputedExpertGrams) else getattr(rec_calls, "topup_start", None)
                for ci, (x, idx, w, *pw) in enumerate(call_cache.iter_calls(stream_src)):   # pw: --position-weights
                    _q_eff = _t_quota if (_t_quota is not None and _t_start is not None and ci >= _t_start) else None
                    tap.feed(x, idx.long(), w, pw[0] if pw else None, call_idx=ci, topup_quota=_q_eff, tail_rows=pw[1] if len(pw) > 1 else None)
                if qi >= len(queue) and not deferred:
                    call_cache.clear()
                eres = tap.result()
            if _GC_EACH_TAP:
                # card tensors that are only reachable through reference cycles wait for the cyclic collector, which
                # runs rarely in a long layer: collect once per tap group (frees unreachable objects only)
                gc.collect()
            if _MEM_LOG and torch.cuda.is_available():
                log(f"  mem tap {c0:04d}: allocated {torch.cuda.memory_allocated(dev) / 2 ** 30:.2f} GiB")
            if cached_hall is None:
                cached_hall = eres["Hall"]
                if hall_path is not None and prior_etap is None:
                    save_shared_hall(hall_path, cached_hall)
            del tap
            prof.stop(_ps)
            if two:
                max_batch_exps = _max_twosided_expert_batch(I, D, dev, ctx.expert_chunk)
                max_dn_batch = max_batch_exps
            elif use_shared_down:
                # Separate one-sided gate_up from two-sided down so gate_up batches 64-128+ experts without down's VRAM tax!
                max_batch_exps = _max_onesided_expert_batch(I, D, dev)
                max_dn_batch = _max_shared_down_expert_batch(I, D, dev)
            else:
                max_batch_exps = _max_onesided_expert_batch(I, D, dev)
                max_dn_batch = max_batch_exps
            if ex.gate_up_proj.device != torch.device(dev) or getattr(ex, "_offload_experts", False):
                off_c = getattr(ex, "_offload_expert_chunk", None)
                if off_c is not None and int(off_c) > 0:
                    max_batch_exps = min(max_batch_exps, max(ctx.expert_chunk, int(off_c)))
                    max_dn_batch = min(max_dn_batch, max(ctx.expert_chunk, int(off_c)))
            has_precomputed_gram = bool(
                prior_etap is not None
                or not rec_calls
                or (isinstance(rec_calls, PrecomputedExpertGrams) and not rec_calls.has_tail_calls)
            )
            if can_yield and has_precomputed_gram:
                # When precomputed Grams avoid super-tap re-taps, cap dynamic packing chunks to 16 for
                # near-instant yield responsiveness; when live ExpertTap ran, preserve full super-tap
                # batches so ExpertTap passes never double or drift across batch sizes.
                max_batch_exps = min(max_batch_exps, max(ctx.expert_chunk, 16))
            got_by_chunk: dict[int, dict[int, dict]] = {}
            unsaved_tasks: list[tuple[int, int, str, list[int], list[int]]] = []
            off_f = 0
            for fc0, fes, fkeys, fstarts, fsaved in fuse_group:
                got_by_chunk[fc0] = {e0: fsaved[e0] for e0 in fstarts if fsaved[e0] is not None}
                for e0, fk in zip(fstarts, fkeys):
                    if fsaved[e0] is None:
                        p_loc = list(range(e0, min(len(fes), e0 + ctx.expert_chunk)))
                        pos_sub = [off_f + p for p in p_loc]
                        es_sub = [fes[p] for p in p_loc]
                        unsaved_tasks.append((fc0, e0, fk, pos_sub, es_sub))
                off_f += len(fes)
            if unsaved_tasks:
                total_unsaved = sum(len(t[4]) for t in unsaved_tasks)
                if total_unsaved > max_batch_exps and len(unsaved_tasks) > 1:
                    # Order unsaved sub-chunks by dominant (code, keep) signature when splitting into multiple
                    # VRAM-bounded batches so minority-code experts group together rather than fragmenting.
                    def _sub_code_sig(task):
                        counts: dict[tuple, int] = {}
                        for e in task[4]:
                            for kind in ("gate_up", "down"):
                                c = ctx.choice_of("experts", f"{pfx}{xm}.{e}.{kind}")
                                ck = (c, 0) if isinstance(c, str) else (c.name, int(c.keep))
                                counts[ck] = counts.get(ck, 0) + 1
                        dom = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if counts else ("", 0)
                        return (dom, task[0], task[1])

                    unsaved_tasks = sorted(unsaved_tasks, key=_sub_code_sig)
                run_batches: list[list[tuple[int, int, str, list[int], list[int]]]] = []
                cur_batch: list[tuple[int, int, str, list[int], list[int]]] = []
                cur_exps = 0
                for task in unsaved_tasks:
                    n_e = len(task[4])
                    if cur_batch and cur_exps + n_e > max_batch_exps:
                        run_batches.append(cur_batch)
                        cur_batch = [task]
                        cur_exps = n_e
                    else:
                        cur_batch.append(task)
                        cur_exps += n_e
                if cur_batch:
                    run_batches.append(cur_batch)
            else:
                run_batches = []
            yielded_mid_group = False
            for rbi, run_batch in enumerate(run_batches):
                if can_yield and rbi > 0 and should_yield():
                    yielded_mid_group = True
                    break
                did_round_any = True
                if chunks is not None:
                    chunks.before()
                _pc = prof.start("experts.chunk")

                def prep_sub(down, pos_sub, es_sub, got_sub, *, defer_shared_hop: bool = False):
                    """one sub-chunk's items of one kind (gate_up or down) with what their records need"""
                    projs = ("down",) if down else (("gate", "up") if gated else ("up",))
                    _ps = prof.start("experts.hessians")
                    Hq, R = expert_hessians(eres, pos_sub, down, ctx.moe_eps, covN, dev, mode=ctx.expert_stats, borrow=True)
                    prof.stop(_ps)
                    _ps = prof.start("experts.hout_blocks")
                    hb = {p: expert_out_blocks(hx, es_sub, p, D, device=dev) for p in projs} if two else None
                    prof.stop(_ps)
                    _ps = prof.start("experts.prep")
                    items, aux, srec = [], {}, []
                    shared_dn_items: list[tuple[int, object]] = []
                    for i, e in enumerate(es_sub):
                        kind = "down" if down else "gate_up"
                        full = f"{pfx}{xm}.{e}.{kind}"
                        c = ctx.choice_of("experts", full)
                        k_dn = f"{rk}.in.{kp}{xm}.{e}.down"
                        U = ctx.rots.get(k_dn, I) if down else U_gu
                        if down:
                            _sign_record(ctx, k_dn, U, srec)
                        plain = c if c == "plain8" else None
                        two_e = two and not plain   # plain8 experts: one-sided, as every plain matrix
                        shared_dn_e = down and use_shared_down and not plain
                        Ws, Vs, Hps = [], [], []
                        for p in projs:
                            Wp = expert_to_device((ex.down_proj[e] if down else
                                  (ex.gate_up_proj[e] if not gated else
                                   (ex.gate_up_proj[e, :I] if p == "gate" else ex.gate_up_proj[e, I:]))), dev, torch.float32)
                            Vp = ctx.rots.get(f"{rk}.out.{kp}{xm}.{e}.{p}", Wp.shape[0])
                            if two and (Vp.b <= 0 or Vp.b > BLK or BLK % Vp.b != 0):
                                raise ValueError(f"expert output rotation block {Vp.b} must divide {BLK} (the experts' output "
                                                 f"statistics are {BLK}-blocks: --rot-out-max must be <= {BLK} with "
                                                 f"two-sided experts)")
                            if two:
                                Hp = prepare_hout_blocks(hb[p][i], ctx.damp_out)
                                Hps.append(rotate_blocks(Hp, Vp.signs, v_block=Vp.b))
                            Ws.append(Wp)
                            Vs.append(Vp)
                        Wr = torch.cat([rotate_weight(Wp, U, Vp) for Wp, Vp in zip(Ws, Vs)])
                        Hob = torch.cat(Hps) if two else None
                        hop_item = Hob if two_e else None
                        use_srow_refit = bool(ctx.fp32_scales and int(eres["n"][pos_sub[i]]) >= 2048)
                        q = (Plain8Quantizer(full, fp32_scales=ctx.fp32_scales) if plain == "plain8"
                             else c.quantizer(full, fp32_scales=ctx.fp32_scales, srow_refit=use_srow_refit))
                        need_it_w = bool(hop_item is not None or Hob is not None or shared_dn_e)
                        item_obj = Item(name=full, W=Wr, H=rotate_hessian(Hq[i], U), q=q, Hop=hop_item, consume_w=(not need_it_w))
                        if shared_dn_e and not defer_shared_hop:
                            shared_dn_items.append((len(items), Vs[0]))
                        items.append(item_obj)
                        aux[full] = (i, e, kind, Ws, Vs, U, Hob, plain, c, shared_dn_e)
                    if shared_dn_items and Ho_shared_prep is not None:
                        hops_b = Ho_shared_prep.prepare_batch([v for _, v in shared_dn_items])
                        for (idx_it, _), hop_b in zip(shared_dn_items, hops_b):
                            items[idx_it].Hop = hop_b
                    prof.stop(_ps)
                    return down, Hq, R, items, aux, srec

                def post_sub(down, Hq, R, items, aux, srec, res, pos_sub, got_sub):
                    got_sub["records"].extend(srec)   # the down experts' sign vectors (and asis records) first, as before
                    if not items:
                        return
                    # Unrotate all items and evaluate post metrics in ONE GPU->CPU sync when Hob is None
                    unpacked: list[tuple] = []
                    batched_W, batched_Q, batched_H, batched_R, batched_idx = [], [], [], [], []
                    use_ho_norm = Ho_shared_norm if (down and use_shared_down and Ho_shared_norm is not None) else None
                    for idx_u, it in enumerate(items):
                        r = res[it.name]
                        i, e, kind, Ws, Vs, U, Hob, plain, c, shared_dn_e = aux[it.name]
                        W = torch.cat(Ws)
                        out_neg = torch.cat([_neg(v) for v in Vs]) if Vs[0].b > 1 else None
                        Qparts, r0 = [], 0
                        for Wp, Vp in zip(Ws, Vs):
                            Qparts.append(unrotate_weight(r.Q[r0:r0 + Wp.shape[0]], U, Vp))
                            r0 += Wp.shape[0]
                        Q = torch.cat(Qparts)
                        unpacked.append((it, r, i, e, kind, W, Q, Vs, U, Hob, plain, c, out_neg))
                        if Hob is None:
                            batched_idx.append(idx_u)
                            batched_W.append(W)
                            batched_Q.append(Q)
                            batched_H.append(Hq[i])
                            batched_R.append(R[i])
                    batched_metrics: dict[int, tuple[float, float | None, float, float, float]] = {}
                    if batched_idx:
                        m_list = batch_expert_post_metrics(
                            batched_W, batched_Q, batched_H, batched_R, ho_norm=use_ho_norm
                        )
                        for idx_u, m_val in zip(batched_idx, m_list):
                            batched_metrics[idx_u] = m_val
                    for idx_u, (it, r, i, e, kind, W, Q, Vs, U, Hob, plain, c, out_neg) in enumerate(unpacked):
                        if Hob is not None:
                            p1 = proxy_error(W, Q, Hq[i])
                            p2 = proxy2_blocks(it.W, r.Q, it.H, Hob)
                            err_v = float((((W - Q) @ R[i]) * (W - Q)).sum())
                            w_norm2 = float(W.pow(2).sum())
                            diff_norm2 = float((W - Q).pow(2).sum())
                        else:
                            p1, p2, err_v, w_norm2, diff_norm2 = batched_metrics[idx_u]
                        st = dict(role="experts", shape=list(W.shape), expert=e, kind=kind,
                                  proxy=p1,
                                  proxy2=p2,
                                  err=err_v, n=int(eres["n"][pos_sub[i]]),
                                  alpha=(float(shrink_alpha(eres["n"][pos_sub[i]], covN)) if ctx.expert_stats == "blend"
                                         else 1.0 if ctx.expert_stats == "routed" else 0.0), sec=r.sec)
                        if w_norm2 > 0.0:
                            wmse_e = diff_norm2 / w_norm2
                            if (not (math.isfinite(st["proxy"]) and math.isfinite(wmse_e))
                                    or (wmse_e > 1.0 and st["proxy"] > 1.0)):
                                raise ValueError(
                                    f"{it.name}: runaway quantization error "
                                    f"(wmse={wmse_e:.4g}, proxy={st['proxy']:.4g}); refusing to write damaged tensor"
                                )
                        got_sub["stats"][it.name] = st
                        if orig is not None:
                            got_sub["orig"][(kind, e)] = Q.cpu()
                        si_exp = (f"{rk}.in.{kp}{xm}.{e}.down" if down else k_gu) if U.b > 1 else None
                        s_row_e = (r.s.to(torch.float32) if ctx.fp32_scales else r.s.to(torch.float16)).cpu()
                        common = dict(name=it.name, layer=l, shape=tuple(W.shape), s_row=s_row_e,
                                      sign_in=si_exp,   # this expert's own (or None when rot_in == 1)
                                      rot_in=U.b, out_neg=out_neg, rot_out=Vs[0].b, role="experts", stats=st)
                        if plain == "plain8":
                            got_sub["records"].append(Plain8Tensor(u8=r.u8.cpu(), **common))
                        else:
                            from fitq.format.writer import expert_record
                            got_sub["records"].append(expert_record(r.states, c, common,
                                                                     ctx.expert_names if chunks is not None else None))

                def _round_chunked_shared_down(items_dn: list[Item], aux_dn: dict) -> dict:
                    """Round shared-H_out down items in code-grouped VRAM-safe slices when max_dn_batch < len(items_dn)."""
                    ordered = sort_items_by_code(items_dn)
                    res_dn = {}
                    step = max(1, int(max_dn_batch))
                    for s0 in range(0, len(ordered), step):
                        sl = ordered[s0:s0 + step]
                        sh_sl = [(it, aux_dn[it.name][4][0]) for it in sl if aux_dn[it.name][9]]
                        if sh_sl and Ho_shared_prep is not None:
                            hops_b = Ho_shared_prep.prepare_batch([v for _, v in sh_sl])
                            for (it, _), hop_b in zip(sh_sl, hops_b):
                                it.Hop = hop_b
                        sub_res = round_items(sl, damp=ctx.damp, lazy=ctx.lazy)
                        release_rotated_inputs(sl, aux_dn, sub_res)
                        res_dn.update(sub_res)
                    return res_dn

                sub_entries = []
                for fc0, e0, fk, pos_sub, es_sub in run_batch:
                    got_sub = {"records": [], "stats": {}, "orig": {}}
                    sub_entries.append((pos_sub, es_sub, got_sub))

                slim_shared_down = bool(
                    use_shared_down
                    and sum(len(pos_sub) for pos_sub, _, _ in sub_entries) > max_dn_batch
                )
                from fitq.convert.pipe_accel import multistream_pack_enabled
                n_batch_e = sum(len(pos_sub) for pos_sub, _, _ in sub_entries)
                avail_vram_b = _cuda_avail_vram_bytes(torch.device(dev)) if torch.device(dev).type == "cuda" else 0
                est_both_b = n_batch_e * ((2 * I * D * 12 + D * D * 4) + (D * I * 12 + D * D * 12 + I * I * 8)) + (512 << 20)
                overlap_shared_down = bool(
                    ROUND_KINDS_TOGETHER
                    and use_shared_down
                    and not slim_shared_down
                    and multistream_pack_enabled()
                    and torch.device(dev).type == "cuda"
                    and avail_vram_b >= (6 << 30)
                    and est_both_b <= int(0.45 * avail_vram_b)
                )
                if ROUND_KINDS_TOGETHER and (not use_shared_down or overlap_shared_down):
                    gu_prepped = [
                        (pos_sub, es_sub, got_sub, prep_sub(False, pos_sub, es_sub, got_sub))
                        for pos_sub, es_sub, got_sub in sub_entries
                    ]
                    if can_yield and has_precomputed_gram and should_yield():
                        del gu_prepped
                        yielded_mid_group = True
                    else:
                        prepped = [
                            (pos_sub, es_sub, got_sub, [gu_k, prep_sub(True, pos_sub, es_sub, got_sub)])
                            for pos_sub, es_sub, got_sub, gu_k in gu_prepped
                        ]
                        del gu_prepped
                        _ps = prof.start("experts.round_items")
                        its = [it for _, _, _, kinds in prepped for k in kinds for it in k[3]]
                        res = round_items(its, damp=ctx.damp, lazy=ctx.lazy) if its else {}   # {}: every expert asis
                        for _, _, _, kinds in prepped:
                            for k in kinds:
                                release_rotated_inputs(k[3], k[4], res)
                        prof.stop(_ps)
                        for pos_sub, _es_sub, got_sub, kinds in prepped:
                            for k in kinds:
                                post_sub(*k, res, pos_sub, got_sub)
                        del prepped, res, its
                        kinds = k = it = None
                else:
                    for down in (False, True):
                        if down and can_yield and has_precomputed_gram and should_yield():
                            yielded_mid_group = True
                            break
                        defer_hop = bool(down and slim_shared_down)
                        prepped = [
                            (pos_sub, got_sub, prep_sub(down, pos_sub, es_sub, got_sub, defer_shared_hop=defer_hop))
                            for pos_sub, es_sub, got_sub in sub_entries
                        ]
                        _ps = prof.start("experts.round_items")
                        its = [it for _, _, k in prepped for it in k[3]]
                        if not its:
                            res = {}
                        elif defer_hop:
                            merged_aux = {}
                            for _, _, k in prepped:
                                merged_aux.update(k[4])
                            res = _round_chunked_shared_down(its, merged_aux)
                        else:
                            res = round_items(its, damp=ctx.damp, lazy=ctx.lazy)
                            for _, _, k in prepped:
                                release_rotated_inputs(k[3], k[4], res)
                        prof.stop(_ps)
                        for pos_sub, got_sub, k in prepped:
                            post_sub(*k, res, pos_sub, got_sub)
                        del prepped, res, its
                        k = it = merged_aux = None   # as above: nothing of this kind's batch outlives it
                prof.stop(_pc)
                if yielded_mid_group:
                    break
                if chunks is not None:
                    batch_items = [(fk, got_sub) for (_fc0, _e0, fk, _ps, _es), (_p, _e, got_sub) in zip(run_batch, sub_entries)]
                    if ctx.expert_names is not None:
                        from fitq.format.writer import pack_expert_part
                        for _, part in batch_items:
                            pack_expert_part(part, ctx.expert_names)
                    if len(batch_items) > 1 and hasattr(chunks, "save_batch"):
                        chunks.save_batch(batch_items)
                    else:
                        for key, got_sub in batch_items:
                            chunks.save(key, got_sub)
                for (fc0, e0, _fk, _ps, _es), (_p, _e, got_sub) in zip(run_batch, sub_entries):
                    got_by_chunk[fc0][e0] = got_sub
            if yielded_mid_group:
                # Flush finished sub-chunks cleanly before releasing claims on unfinished chunks
                if chunks is not None and hasattr(chunks, "flush"):
                    chunks.flush()
                for fc0, _fes, _fkeys, fstarts, _fsaved in fuse_group:
                    if all(e0 in got_by_chunk[fc0] for e0 in fstarts):
                        outs[fc0] = [got_by_chunk[fc0][e0] for e0 in fstarts]
                    elif release_claim is not None:
                        release_claim(f"t{fc0:04d}")
                del eres
                yielded_early = True
                break
            for fc0, _fes, _fkeys, fstarts, _fsaved in fuse_group:
                outs[fc0] = [got_by_chunk[fc0][e0] for e0 in fstarts]
            del eres
    finally:
        if chunks is not None and hasattr(chunks, "flush") and getattr(chunks, "lead", True):
            chunks.flush()
        route_cache.clear()
        del Ho_shared_dev, Ho_shared_prep, Ho_shared_norm
    if yielded_early and chunks is not None and not getattr(chunks, "lead", True):
        return [], {}, None
    records, stats, orig = assemble_expert_chunk_outputs(
        outs,
        E=E,
        I=I,
        I2=I2,
        D=D,
        pfx=pfx,
        rk=rk,
        kp=kp,
        xm=xm,
        expert_chunk=ctx.expert_chunk,
        reordered=reordered,
        keep_orig=bool(ctx.keep_orig),
        records=records,
        orig=orig,
    )
    mode_lbl = "two-sided" if two else ("down-two-sided (shared H_out)" if use_shared_down else "one-sided")
    log(f"  {pfx}: {E} experts rounded ({mode_lbl})")
    return records, stats, orig


def coverage_record(n_base, n, N, ntok_base, ntok) -> dict:
    return cover_summary(n_base, n, N, ntok_base, ntok)

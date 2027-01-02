# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Shared-pass multi-output dense & routed-expert rounding with Cholesky reuse and code deduplication."""
from __future__ import annotations

import dataclasses
import math
import time
import weakref
from typing import Any

import torch

from fitq.convert.capture import (
    CompactTail,
    ExpertRouteCache,
    ExpertTap,
    expert_hessians,
    load_loop_etap_chunk,
    shrink_alpha,
)
from fitq.convert import dead_neurons, expert_fired
from fitq.convert.cholesky import precompute_ldlq_cpu_single, should_use_cpu_cholesky
from fitq.convert.expert_batch import (
    SharedHoutPrep,
    batch_expert_fast_wmse,
    batch_expert_post_metrics,
    batch_rotate_weights_and_hessians,
)
from fitq.convert.clean_dead import (
    CleanDeadError,
    apply_zero_rows,
    expert_selection,
    forget_zero_rows,
    note_zero_rows,
)
from fitq.convert.expert_post_fast import (
    _load_expert_proj_weights,
    _note_selection,
    _stats_in_kept_order,
    fast_stats_active,
)
from fitq.convert.expert_tap_fast import PrecomputedExpertGrams
from fitq.convert.layer import (
    BLK,
    LayerCtx,
    StatsError,
    _classify_dense_linear,
    _dense_vram_budget_bytes,
    _neg,
    _pack_dense_batches,
    _sign_record,
    _validate_dense_linears,
    assemble_expert_chunk_outputs,
    expert_out_blocks,
    plan_expert_tap_chunks,
    rotate_blocks,
    upstream_metric,
)
from fitq.convert.protect import (
    bits_of as _protect_bits,
    check_recon_guard,
    label as _protect_label,
)
from fitq.convert.quantizers import Plain8Quantizer
from fitq.convert.rounding import (
    HessianError,
    hinv_chol,
    hinv_chol_batch,
    hinv_mode,
    precompute_ldlq_batch,
    proxy_error,
    proxy_errors,
)
from fitq.convert.runner import wide_fp64_to_host
from fitq.convert.runtime import prof
from fitq.convert.runtime.streamio import DeviceCallCache
from fitq.convert.trellis import energy_preserve_srow_enabled
from fitq.convert.twosided import (
    Item,
    Result,
    _diag_block_inv,
    prepare_hout,
    prepare_hout_blocks,
    proxy2,
    proxy2_blocks,
    round_items,
)
from fitq.format.hadamard import rotate_hessian, rotate_weight, unrotate_weight
from fitq.format.records import PackedTensor, Plain8Tensor
from fitq.format.writer import expert_record

_ORIG_UNROTATE_WEIGHT = unrotate_weight
_LARGE_DENSE_DIM = 12288


def choice_dedup_key(c, ctx: LayerCtx) -> tuple:
    """Canonical value key for deduplicating quantization of the exact same tensor across outputs."""
    if isinstance(c, str):
        return ("str", c, bool(ctx.fp32_scales))
    return (
        "code",
        str(c.name),
        str(c.effort),
        int(c.keep),
        str(c.end),
        str(c.kernel),
        int(getattr(c, "starts", 1)),
        bool(ctx.fp32_scales),
    )


class SharedCholeskyCache:
    """Shares one ``hinv_chol`` factorization per input/output Hessian across one-sided & two-sided outputs.

    Every tensor-identity entry is guarded by a weakref identity check and evicted automatically via a
    ``weakref.ref`` callback holding a weakref to the cache when the tensor is freed, preventing stale
    ``id(tensor)`` reuse across allocations without pinning the cache or cached tensors in VRAM.
    """

    def __init__(self, damp: float):
        self.damp = float(damp)
        self._refs: dict[int, weakref.ReferenceType[torch.Tensor]] = {}
        self._base: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._ubinv: dict[tuple[int, int], torch.Tensor | None] = {}
        self._two_in: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._out_chol: dict[int, torch.Tensor] = {}

    def _evict_tid(self, tid: int, ref: weakref.ReferenceType[torch.Tensor] | None = None) -> None:
        if ref is not None and self._refs.get(tid) is not ref:
            return
        self._refs.pop(tid, None)
        self._base.pop(tid, None)
        self._out_chol.pop(tid, None)
        for k in [k for k in self._ubinv if k[0] == tid]:
            self._ubinv.pop(k, None)
        for k in [k for k in self._two_in if k[0] == tid]:
            self._two_in.pop(k, None)

    def _ensure_live(self, t: torch.Tensor) -> int:
        tid = id(t)
        ref = self._refs.get(tid)
        if ref is not None:
            if ref() is t:
                return tid
            # Recycled object address whose previous callback had not yet run.
            self._evict_tid(tid)
        cache_ref = weakref.ref(self)

        def _on_free(
            dead_ref: weakref.ReferenceType[torch.Tensor],
            _tid: int = tid,
            _cache_ref: weakref.ReferenceType[SharedCholeskyCache] = cache_ref,
        ) -> None:
            cache = _cache_ref()
            if cache is not None:
                cache._evict_tid(_tid, dead_ref)

        self._refs[tid] = weakref.ref(t, _on_free)
        return tid

    def _get_base(self, H: torch.Tensor, what: str) -> tuple[torch.Tensor, torch.Tensor]:
        hid = self._ensure_live(H)
        got = self._base.get(hid)
        if got is not None:
            return got
        if H.device.type == "cuda" and should_use_cpu_cholesky(H.device, int(H.shape[-1])):
            dead, U, _ = precompute_ldlq_cpu_single(H, self.damp, 1, what, mode=hinv_mode(), err_cls=HessianError)
            self._base[hid] = (dead, U)
            return dead, U
        Hc = H.to(dtype=torch.float64, copy=True)
        in_fin = torch.isfinite(Hc).all()
        Hc = (Hc + Hc.T).mul_(0.5)
        diag = torch.diagonal(Hc)
        dead = diag <= 0
        fin_ok, has_dead = torch.stack([in_fin, dead.any()]).tolist()
        if not fin_ok:
            raise HessianError(f"{what}: input Hessian contains NaN or Inf")
        if has_dead:
            Hc[dead, :] = 0.0
            Hc[:, dead] = 0.0
            live = ~dead
            mean_live = diag[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=Hc.dtype, device=Hc.device)
        else:
            mean_live = diag.contiguous().mean() if diag.numel() > 0 else torch.tensor(1.0, dtype=Hc.dtype, device=Hc.device)
        diag.add_(self.damp * mean_live)
        if has_dead:
            Hc[dead, dead] = 1.0
        if not bool(torch.isfinite(Hc).all()):
            raise HessianError(f"{what}: damped Hessian is non-finite")
        U = hinv_chol(Hc, f"{what}: input Hessian", out_dtype=torch.float32, _assume_finite=True)
        del Hc
        self._base[hid] = (dead, U)
        return dead, U

    def precompute_base_batch(self, Hs: list[torch.Tensor], whats: list[str], d: int = 16) -> None:
        """Warm cache in one batched GPU Cholesky call when multiple same-shape CUDA Hessians exist."""
        if len(Hs) < 2 or Hs[0].device.type != "cuda":
            return
        n = int(Hs[0].shape[0])
        hids = [self._ensure_live(h) for h in Hs]
        if any(hid in self._base or tuple(h.shape) != (n, n) for hid, h in zip(hids, Hs)):
            return
        d_eff = d if (d > 1 and n % d == 0) else 1
        pres = precompute_ldlq_batch(Hs, self.damp, d_eff, whats)
        for hid, (dead, U, ubinv) in zip(hids, pres):
            self._base[hid] = (dead, U)
            self._ubinv[(hid, d_eff)] = ubinv

    def get_ldlq(self, H: torch.Tensor, d: int, what: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        dead, U = self._get_base(H, what)
        if d <= 1:
            return dead, U, None
        key = (id(H), int(d))
        ubinv = self._ubinv.get(key)
        if ubinv is None and key not in self._ubinv:
            n_in = int(U.shape[0])
            nb = n_in // d
            Ub = U.view(nb, d, nb, d).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
            eye = torch.eye(d, device=U.device, dtype=U.dtype).expand_as(Ub).contiguous()
            ubinv = torch.linalg.solve_triangular(Ub, eye, upper=True)
            if not bool(torch.isfinite(ubinv).all()):
                raise HessianError(f"{what}: triangular block inverse Ubinv contains NaN or Inf")
            self._ubinv[key] = ubinv
        return dead, U, ubinv

    def get_twosided_in(
        self, H: torch.Tensor, d: int, what: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hid = self._ensure_live(H)
        key = (hid, int(d))
        got = self._two_in.get(key)
        if got is not None:
            return got
        dead, Ui = self._get_base(H, what)
        if d <= 1:
            raise ValueError(f"{what}: two-sided input factor requires d > 1, got {d}")
        n = int(Ui.shape[0])
        if n % d != 0:
            raise ValueError(f"{what}: input width {n} is not divisible by block_cols {d}")
        Uibinv = _diag_block_inv(Ui, d)
        if not torch.isfinite(Uibinv).all():
            raise ValueError(f"{what}: non-finite two-sided input Hessian factor")
        Uibinv_rev = Uibinv.flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
        del Uibinv
        Ui3_rev = Ui.view(n // d, d, n).flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
        res = (dead, Ui, Uibinv_rev, Ui3_rev)
        self._two_in[key] = res
        return res

    def get_out_chol(self, Hop: torch.Tensor, what: str) -> torch.Tensor:
        oid = self._ensure_live(Hop)
        got = self._out_chol.get(oid)
        if got is None:
            got = hinv_chol(Hop, what, out_dtype=torch.float32)
            self._out_chol[oid] = got
        return got

    def clear(self) -> None:
        self._refs.clear()
        self._base.clear()
        self._ubinv.clear()
        self._two_in.clear()
        self._out_chol.clear()


# ----------------------------------------------------------------------------------------------------------------------
# Multi-output dense linear rounding (1x load/rotate/Cholesky, identical-code dedup, hot distinct-code encode)
# ----------------------------------------------------------------------------------------------------------------------
def _postprocess_dense_variant(
    *,
    layer,
    name: str,
    l: int,
    unit: str,
    role: str,
    leader: str,
    key: str,
    plain,
    c,
    r: Result,
    W_saved: torch.Tensor | None,
    H: torch.Tensor,
    U,
    V,
    w_full_shape: tuple[int, int],
    hout: dict | None,
    sub_blk_info,
    hoq_saved: torch.Tensor | None,
    Wq_saved: torch.Tensor | None,
    Hq_saved: torch.Tensor,
    ctx0: LayerCtx,
    protect_off: bool,
    slim_vram: bool,
    dev: str,
    log,
) -> tuple[object | None, dict, torch.Tensor | None]:
    """Post-process one dense variant result identically to ``layer.round_dense``."""
    full = f"{unit}.weight"
    dead_in = int((torch.diagonal(H) <= 0).sum())
    W = layer.get_submodule(name).weight.data.to(dev, torch.float32) if W_saved is None else W_saved
    Q = unrotate_weight(r.Q, U, V)
    if sub_blk_info is not None:
        p1 = proxy_error(W, Q, H)
        p2_orig = proxy2_blocks(W, Q, H, hout[name].to(dev)) if not ctx0.up_on else None
    else:
        ho_orig_norm = None
        if r.twosided and not ctx0.up_on:
            Ho_orig = hout[name].to(dev, torch.float32)
            ho_orig_norm = Ho_orig / torch.diagonal(Ho_orig).mean().clamp_min(1e-30)
            del Ho_orig
        p1, p2_orig = proxy_errors(W, Q, H, ho_orig_norm)
        del ho_orig_norm
    st = dict(
        role=role,
        shape=list(w_full_shape),
        proxy=p1,
        wmse=float((W - Q).pow(2).sum() / W.pow(2).sum().clamp_min(1e-30)),
        sec=r.sec,
        twosided=r.twosided,
        dead_in=dead_in,
    )
    if slim_vram:
        del W
    if (not (math.isfinite(st["proxy"]) and math.isfinite(st["wmse"]))
            or (st["wmse"] > 1.0 and st["proxy"] > 1.0)):
        raise ValueError(
            f"{unit}: runaway quantization error "
            f"(wmse={st['wmse']:.4g}, proxy={st['proxy']:.4g}); refusing to write damaged tensor"
        )
    if r.twosided:
        if not ctx0.up_on:
            st["proxy2"] = p2_orig
        elif sub_blk_info is not None:
            Hoq = hoq_saved if hoq_saved is not None else rotate_blocks(hout[name].to(dev), V.signs, v_block=V.b)
            st["proxy2"] = proxy2_blocks(Wq_saved, r.Q, Hq_saved, Hoq)
            if hoq_saved is None:
                del Hoq
        else:
            Hoq = hoq_saved if hoq_saved is not None else rotate_hessian(hout[name].to(dev), V)
            st["proxy2"] = proxy2(Wq_saved, r.Q, Hq_saved, Hoq / torch.diagonal(Hoq).mean().clamp_min(1e-30))
            if hoq_saved is None:
                del Hoq

    rg_trig, rg_lim = check_recon_guard(c, st["wmse"])
    if rg_trig:
        w_orig = layer.get_submodule(name).weight.data
        orig_bytes = int(w_orig.numel() * w_orig.element_size())
        packed_bytes = int(w_orig.numel() * _protect_bits(c) / 8.0)
        delta_b = max(0, orig_bytes - packed_bytes)
        from_lbl = _protect_label(c)
        if protect_off:
            log(
                f"  WARNING: recon_guard would protect {unit} ({from_lbl}): "
                f"wmse={st['wmse']:.4%} > limit={rg_lim:.2%} (--protect off)"
            )
        else:
            st["protected"] = "exact"
            st["protect_from"] = from_lbl
            st["protect_why"] = "recon_guard"
            st["recon_guard_limit"] = float(rg_lim)
            st["delta_bytes"] = delta_b
            log(
                f"  WARNING: recon_guard: {unit} ({from_lbl}) wmse={st['wmse']:.4%} "
                f"> limit={rg_lim:.2%} -> storing exact (+{delta_b / 1e6:.2f} MB)"
            )
            orig_q = w_orig.detach().to(torch.float32).cpu() if getattr(ctx0, "keep_orig", False) else None
            del Q
            return None, st, orig_q

    orig_q = Q.cpu() if getattr(ctx0, "keep_orig", False) else None
    del Q
    s_row = (r.s.to(torch.float32) if ctx0.fp32_scales else r.s.to(torch.float16)).cpu()
    si_key = key if U.b > 1 else None
    o_neg = _neg(V) if V.b > 1 else None
    if plain == "plain8":
        rec = Plain8Tensor(
            name=full, layer=l, shape=w_full_shape, u8=r.u8.cpu(), s_row=s_row,
            sign_in=si_key, rot_in=U.b, out_neg=o_neg, rot_out=V.b, role=role, stats=st,
        )
    else:
        st_dtype = torch.int64 if getattr(c.pm, "is_split", False) else torch.int32
        rec = PackedTensor(
            name=full, layer=l, shape=w_full_shape, code=c.describe(),
            states=r.states.to(st_dtype).cpu(), s_row=s_row, sign_in=si_key, rot_in=U.b,
            out_neg=o_neg, rot_out=V.b, role=role, stats=st,
        )
    return rec, st, orig_q


@torch.no_grad()
def round_dense_multi(
    layer,
    l: int,
    pfx: str,
    rk: str,
    hres: dict,
    hout: dict | None,
    ctxs: list[LayerCtx],
    log,
    *,
    only: set[str] | None = None,
    stats_acc: dict[str, int] | None = None,
) -> list[tuple[list, dict, dict]]:
    """Quantize dense linears for all outputs in one shared pass with Cholesky reuse & code deduplication."""
    ctx0 = ctxs[0]
    dev = ctx0.device
    is_cuda = torch.device(dev).type == "cuda"
    names = _validate_dense_linears(layer, pfx, hres)
    if only is not None:
        names = [n for n in names if n in only]
    n_tok = int(hres.get("n_tok") or max(hres.get("n", {}).values(), default=0))
    ck = ctx0.settings.checkpoint_local if ctx0.settings is not None else (lambda n: n)
    n_out = len(ctxs)

    per_out_entries: list[list[dict]] = [[] for _ in range(n_out)]
    per_out_by_name: list[dict[str, dict]] = [{} for _ in range(n_out)]
    per_out_pstats: list[dict[str, dict]] = [{} for _ in range(n_out)]

    for name in names:
        for oi, c_i in enumerate(ctxs):
            unit, entry, pstat = _classify_dense_linear(layer, name, l, pfx, rk, hres, hout, c_i, n_tok, ck, log)
            if unit is not None and pstat is not None:
                per_out_pstats[oi][unit] = pstat
            if entry is not None:
                per_out_entries[oi].append(entry)
                per_out_by_name[oi][name] = entry

    budget_b = _dense_vram_budget_bytes(dev)
    prim_batches = _pack_dense_batches(per_out_entries[0], budget_b, prefactored_out=True)
    prim_names = set(per_out_by_name[0].keys())
    sec_only_entries: list[dict] = []
    seen_sec_only: set[str] = set()
    for name in names:
        if name in prim_names or name in seen_sec_only:
            continue
        for oi in range(1, n_out):
            if name in per_out_by_name[oi]:
                sec_only_entries.append(per_out_by_name[oi][name])
                seen_sec_only.add(name)
                break
    all_batches = [(True, b) for b in prim_batches] + [
        (False, b) for b in _pack_dense_batches(sec_only_entries, budget_b, prefactored_out=True)
    ]

    ep_srow_on = energy_preserve_srow_enabled()
    # When energy-preserving s_row is on, one-sided stacked units share a single matrix-level gamma;
    # record per-output sibling tuples so identical sibling groups deduplicate 100% while partial splits stay 0-bit exact.
    sib_groups: list[dict[tuple[str, tuple], tuple[str, ...]]] = [{} for _ in range(n_out)]
    if ep_srow_on:
        for oi, c_i in enumerate(ctxs):
            tmp_g: dict[tuple[str, tuple], list[str]] = {}
            for eo in per_out_entries[oi]:
                if not eo["two"]:
                    tmp_g.setdefault((eo["key"], choice_dedup_key(eo["c"], c_i)), []).append(eo["name"])
            sib_groups[oi] = {k: tuple(v) for k, v in tmp_g.items()}

    variant_cache: dict[tuple, tuple[object | None, dict, torch.Tensor | None]] = {}
    u_by_name: dict[str, tuple[str, Any]] = {}
    n_unique = 0
    n_reused = 0
    t_round_tot = 0.0

    for is_prim_batch, batch in all_batches:
        batch_names = [e["name"] for e in batch]
        slim_vram = is_cuda and any(max(e["m"], e["n"]) >= _LARGE_DENSE_DIM for e in batch)
        chol_cache = SharedCholeskyCache(ctx0.damp)
        h_gpu: dict[str, torch.Tensor] = {}
        hq_cache: dict[tuple[str, str], torch.Tensor] = {}
        up_cache: dict[str, tuple] = {}
        hot: dict[str, dict] = {}

        _ps = prof.start("dense.prep")
        for e0 in batch:
            name = e0["name"]
            role, unit, leader, key = e0["role"], e0["unit"], e0["leader"], e0["key"]
            H_src = hres["H"][leader]
            n_in = int(H_src.shape[0])
            up = ctx0.up_on and leader in hres.get("up", {})
            host_metric = up and is_cuda and wide_fp64_to_host(dev, n_in, fp64_matrices=4)
            if host_metric:
                H = H_src.cpu()
            else:
                if leader not in h_gpu:
                    h_gpu[leader] = H_src.to(dev)
                H = h_gpu[leader]
            U = ctx0.rots.get(key, n_in)
            u_by_name[name] = (key, U)
            if up and leader not in up_cache:
                if host_metric:
                    log(f"  {unit}: solving the {n_in}-wide upstream correction in host RAM")
                up_cache[leader] = upstream_metric(
                    H, hres["up"][leader], ctx0.up_lambda, ctx0.up_rho, ctx0.damp, ctx0.up_ridge
                )
            if (leader, key) not in hq_cache:
                metric = up_cache[leader][0].to(dev) if up else H
                hq_cache[(leader, key)] = rotate_hessian(metric, U)
                del metric
            Hq = hq_cache[(leader, key)]
            W = layer.get_submodule(name).weight.data.to(dev, torch.float32)
            m_full = int(W.shape[0])
            V = ctx0.rots.get(f"{rk}.out.{name}", m_full)
            if up:
                correction = up_cache[leader][1]
                Wt = (W.to(device=correction.device, dtype=torch.float64) @ correction).to(dev, torch.float32)
                del correction
                up_info = dict(
                    up_cache[leader][2],
                    corr=float((Wt - W).pow(2).sum() / W.pow(2).sum().clamp_min(1e-30)),
                )
                for oi in range(n_out):
                    if name in per_out_by_name[oi]:
                        per_out_pstats[oi].setdefault(unit, {})["upstream"] = dict(up_info)
                Wq = rotate_weight(Wt, U, V).contiguous()
                del Wt
            else:
                Wq = rotate_weight(W, U, V).contiguous()

            n_cov = int(hres.get("n", {}).get(leader, n_tok))
            use_srow_refit = bool(ctx0.fp32_scales and n_cov >= 2048)
            any_two = any(per_out_by_name[oi][name]["two"] for oi in range(n_out) if name in per_out_by_name[oi])
            any_one = any(not per_out_by_name[oi][name]["two"] for oi in range(n_out) if name in per_out_by_name[oi])

            sub_blk_info = None
            uo_pre = None
            hop_keep = None
            hoq_saved = None
            pre_in = None
            if any_two:
                Ho = hout[name].to(dev)
                if Ho.dim() == 3:
                    nb, blk, blk2 = int(Ho.shape[0]), int(Ho.shape[1]), int(Ho.shape[2])
                    if blk != blk2 or nb * blk != m_full:
                        raise ValueError(f"{unit}: invalid 3D block-diag H_out shape {tuple(Ho.shape)} for m={m_full}")
                    if V.b <= 0 or V.b > blk or (blk % V.b) != 0:
                        raise ValueError(f"{unit}: output rotation block {V.b} must divide 3D H_out block size {blk}")
                    Hoq_full = rotate_blocks(Ho, V.signs, v_block=V.b)
                    del Ho
                    Hop_full = prepare_hout_blocks(Hoq_full, ctx0.damp_out)
                    pre_in = chol_cache.get_twosided_in(Hq, 16, name)
                    uo_blks = [hinv_chol(Hop_full[bi], f"{name}: output block {bi}", out_dtype=torch.float32) for bi in range(nb)]
                    hop_blks_f32 = [Hop_full[bi].to(dtype=torch.float32) if use_srow_refit else None for bi in range(nb)]
                    if ctx0.up_on and not slim_vram:
                        hoq_saved = Hoq_full
                    del Hoq_full, Hop_full
                    sub_blk_info = (nb, blk, uo_blks, hop_blks_f32)
                else:
                    Hoq = rotate_hessian(Ho, V)
                    del Ho
                    on_host = is_cuda and wide_fp64_to_host(dev, int(Hoq.shape[0]), fp64_matrices=3)
                    if on_host:
                        log(f"  {unit}: preparing and factoring {Hoq.shape[0]} x {Hoq.shape[1]} output Hessian in host RAM")
                    Hop = prepare_hout(Hoq.cpu() if on_host else Hoq, ctx0.damp_out)
                    if ctx0.up_on and not slim_vram:
                        hoq_saved = Hoq
                    else:
                        del Hoq
                    uo_pre = hinv_chol(Hop, f"{name}: output factor", out_dtype=torch.float32)
                    if uo_pre.device != Wq.device:
                        uo_pre = uo_pre.to(Wq.device)
                    hop_keep = Hop.to(device=Wq.device, dtype=torch.float32) if (use_srow_refit and m_full <= 16384) else None
                    del Hop
                    pre_in = chol_cache.get_twosided_in(Hq, 16, name)

            pre_one_by_d: dict[int, tuple] = {}
            if any_one:
                for oi in range(n_out):
                    eo = per_out_by_name[oi].get(name)
                    if eo is not None and not eo["two"]:
                        d_q = 1 if eo["plain"] == "plain8" else 16
                        if d_q not in pre_one_by_d:
                            pre_one_by_d[d_q] = chol_cache.get_ldlq(Hq, d_q, name)

            hot[name] = {
                "role": role,
                "unit": unit,
                "leader": leader,
                "key": key,
                "W_saved": None if slim_vram else W,
                "U": U,
                "V": V,
                "Wq": Wq,
                "Hq": Hq,
                "w_full_shape": (m_full, n_in),
                "use_srow_refit": use_srow_refit,
                "sub_blk_info": sub_blk_info,
                "uo_pre": uo_pre,
                "hop_keep": hop_keep,
                "hoq_saved": hoq_saved,
                "pre_in": pre_in,
                "pre_one_by_d": pre_one_by_d,
            }
            if slim_vram:
                del W
        up_cache.clear()
        hq_cache.clear()
        if slim_vram:
            h_gpu.clear()
            torch.cuda.empty_cache()
        prof.stop(_ps)

        def _vkey(name: str, eo: dict, oi: int, c_i: LayerCtx) -> tuple:
            h = hot[name]
            prot_off = bool(c_i.protect is not None and c_i.protect.mode == "off")
            ckey = choice_dedup_key(eo["c"], c_i)
            sib = (
                sib_groups[oi].get((eo["key"], ckey))
                if (ep_srow_on and not eo["two"] and h["use_srow_refit"] and eo["plain"] != "plain8")
                else None
            )
            return (name, bool(eo["two"]), ckey, h["use_srow_refit"], prot_off, sib)

        # Count distinct variants per linear so shared Wq is never mutated in-place.
        distinct_per_name: dict[str, set[tuple]] = {nm: set() for nm in batch_names}
        for nm in batch_names:
            for oi in range(n_out):
                eo = per_out_by_name[oi].get(nm)
                if eo is not None:
                    distinct_per_name[nm].add(_vkey(nm, eo, oi, ctxs[oi]))

        def _build_items_and_run(work_list: list[tuple[str, dict, tuple, bool]], *, is_primary_pass: bool) -> None:
            nonlocal n_unique, t_round_tot
            if not work_list:
                return
            items: list[Item] = []
            specs: list[tuple] = []
            for idx_w, (nm, eo, vk, prot_off) in enumerate(work_list):
                h = hot[nm]
                full = f"{h['unit']}.weight"
                plain, two, c = eo["plain"], eo["two"], eo["c"]
                shared_w = len(distinct_per_name[nm]) > 1 or ctx0.up_on
                tag_base = nm if is_primary_pass else f"{nm}__v{idx_w}"
                if two:
                    if h["sub_blk_info"] is not None:
                        nb, blk, uo_blks, hop_blks_f32 = h["sub_blk_info"]
                        sub_names: list[str] = []
                        for bi in range(nb):
                            sn = f"{tag_base}__blk{bi:04d}"
                            sub_names.append(sn)
                            w_b = h["Wq"][bi * blk : (bi + 1) * blk].contiguous()
                            q_b = c.quantizer(full, fp32_scales=ctx0.fp32_scales, srow_refit=h["use_srow_refit"])
                            items.append(
                                Item(
                                    name=sn, W=w_b, H=h["Hq"], q=q_b,
                                    Hop=hop_blks_f32[bi], precomputed_in=h["pre_in"], precomputed_out=uo_blks[bi],
                                )
                            )
                        specs.append((nm, eo, vk, prot_off, tag_base, sub_names))
                    else:
                        q = c.quantizer(full, fp32_scales=ctx0.fp32_scales, srow_refit=h["use_srow_refit"])
                        items.append(
                            Item(
                                name=tag_base, W=h["Wq"], H=h["Hq"], q=q,
                                Hop=h["hop_keep"], precomputed_in=h["pre_in"], precomputed_out=h["uo_pre"],
                                group=None, consume_w=False,
                            )
                        )
                        specs.append((nm, eo, vk, prot_off, tag_base, None))
                else:
                    d_q = 1 if plain == "plain8" else 16
                    q = (
                        Plain8Quantizer(full, fp32_scales=ctx0.fp32_scales)
                        if plain == "plain8"
                        else c.quantizer(full, fp32_scales=ctx0.fp32_scales, srow_refit=h["use_srow_refit"])
                    )
                    grp_k = h["key"] if is_primary_pass else (h["key"], vk[2], vk[5])
                    items.append(
                        Item(
                            name=tag_base, W=h["Wq"], H=h["Hq"], q=q, Hop=None,
                            group=grp_k, consume_w=(not shared_w),
                            precomputed_ldlq=h["pre_one_by_d"][d_q],
                        )
                    )
                    specs.append((nm, eo, vk, prot_off, tag_base, None))

            t0 = time.time()
            _ps_r = prof.start("dense.round_items")
            res = round_items(items, damp=ctx0.damp, lazy=ctx0.lazy)
            prof.stop(_ps_r)
            t_round_tot += time.time() - t0
            for it in items:
                it.Hop = None
                it.precomputed_out = None
                it.precomputed_in = None
                it.precomputed_ldlq = None

            for nm, eo, vk, prot_off, tag_base, sub_names in specs:
                h = hot[nm]
                if sub_names is not None:
                    sub_rs = [res[sn] for sn in sub_names]
                    r = Result(
                        Q=torch.cat([sr.Q for sr in sub_rs], dim=0),
                        s=torch.cat([sr.s for sr in sub_rs], dim=0),
                        states=torch.cat([sr.states for sr in sub_rs], dim=0),
                        twosided=True,
                        sec=sum(sr.sec for sr in sub_rs),
                    )
                else:
                    r = res[tag_base]
                H = hres["H"][h["leader"]].to(dev) if h["leader"] not in h_gpu else h_gpu[h["leader"]]
                rec, base_st, orig_q = _postprocess_dense_variant(
                    layer=layer, name=nm, l=l, unit=h["unit"], role=h["role"], leader=h["leader"],
                    key=h["key"], plain=eo["plain"], c=eo["c"], r=r, W_saved=h["W_saved"], H=H,
                    U=h["U"], V=h["V"], w_full_shape=h["w_full_shape"], hout=hout,
                    sub_blk_info=h["sub_blk_info"], hoq_saved=h["hoq_saved"],
                    Wq_saved=(h["Wq"] if ctx0.up_on else None), Hq_saved=h["Hq"],
                    ctx0=ctx0, protect_off=prot_off, slim_vram=slim_vram, dev=dev, log=log,
                )
                if slim_vram and h["leader"] not in h_gpu:
                    del H
                variant_cache[vk] = (rec, base_st, orig_q)
                n_unique += 1
            del items, res

        # Pass 1: primary items (exact standalone batching & order -> 0-bit parity)
        if is_prim_batch:
            prim_work = []
            for e0 in batch:
                nm = e0["name"]
                vk = _vkey(nm, e0, 0, ctx0)
                if vk not in variant_cache:
                    prim_work.append((nm, e0, vk, bool(ctx0.protect is not None and ctx0.protect.mode == "off")))
            _build_items_and_run(prim_work, is_primary_pass=True)

        # Pass 2: deduplicated secondary variants while Wq/Hq/Cholesky/H_out are still hot
        extra_work = []
        scheduled_extra: set[tuple] = set()
        for nm in batch_names:
            for oi in range(1, n_out):
                eo = per_out_by_name[oi].get(nm)
                if eo is None:
                    continue
                vk = _vkey(nm, eo, oi, ctxs[oi])
                if vk in variant_cache or vk in scheduled_extra:
                    n_reused += 1
                    continue
                scheduled_extra.add(vk)
                extra_work.append((nm, eo, vk, bool(ctxs[oi].protect is not None and ctxs[oi].protect.mode == "off")))
        _build_items_and_run(extra_work, is_primary_pass=False)

        hot.clear()
        chol_cache.clear()
        h_gpu.clear()
        if slim_vram:
            torch.cuda.empty_cache()

    if stats_acc is not None:
        stats_acc["dense_unique"] = stats_acc.get("dense_unique", 0) + n_unique
        stats_acc["dense_reused"] = stats_acc.get("dense_reused", 0) + n_reused
    log(
        f"  {pfx}: multi-output dense ({n_out} outputs): "
        f"{n_unique} quantized, {n_reused} reused via dedup ({t_round_tot:.1f}s)"
    )

    out_results: list[tuple[list, dict, dict]] = []
    for oi, c_i in enumerate(ctxs):
        recs_i: list = []
        stats_i: dict = {}
        orig_i: dict = {}
        pstats_i = per_out_pstats[oi]
        for eo in per_out_entries[oi]:
            nm = eo["name"]
            unit = eo["unit"]
            prot_off = bool(c_i.protect is not None and c_i.protect.mode == "off")
            n_cov = int(hres.get("n", {}).get(eo["leader"], n_tok))
            use_sr = bool(c_i.fp32_scales and n_cov >= 2048)
            ckey = choice_dedup_key(eo["c"], c_i)
            sib = (
                sib_groups[oi].get((eo["key"], ckey))
                if (ep_srow_on and not eo["two"] and use_sr and eo["plain"] != "plain8")
                else None
            )
            vk = (nm, bool(eo["two"]), ckey, use_sr, prot_off, sib)
            rec, base_st, orig_q = variant_cache[vk]
            st_i = dict(base_st)
            st_i.update(pstats_i.pop(unit, {}))
            if rec is None:
                stats_i[unit] = st_i
                if orig_q is not None:
                    orig_i[nm] = orig_q
                continue
            key, U = u_by_name[nm]
            _sign_record(c_i, key, U, recs_i)
            recs_i.append(dataclasses.replace(rec, stats=st_i))
            stats_i[unit] = st_i
            if orig_q is not None:
                orig_i[nm] = orig_q
        stats_i.update(pstats_i)
        out_results.append((recs_i, stats_i, orig_i))
    return out_results


# ----------------------------------------------------------------------------------------------------------------------
# Multi-output routed expert rounding (1x ExpertTap/upload/FWHT/Cholesky, dedup + hot distinct-code encode)
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def _postprocess_expert_variants(
    *,
    ex,
    eres: dict,
    ctx0: LayerCtx,
    l: int,
    rk: str,
    kp: str,
    xm: str,
    k_gu: str,
    I: int,
    gated: bool,
    covN: int,
    dev: str,
    down: bool,
    projs: tuple[str, ...],
    Hq: torch.Tensor,
    R: torch.Tensor,
    Ho_shared_norm: torch.Tensor | None,
    work_meta: list[tuple],
    items: list[Item],
    res: dict[str, Result],
    pos_sub: list[int],
    fast_post: bool,
) -> dict[tuple, tuple[object, dict, torch.Tensor | None]]:
    """Post-process rounded expert items into cached ``(record, stat, orig_or_None)`` keyed by variant key."""
    out: dict[tuple, tuple[object, dict, torch.Tensor | None]] = {}
    if not items:
        return out
    for it, meta_m in zip(items, work_meta):   # before any statistic or original-basis copy is taken
        apply_zero_rows(ctx0, meta_m[10], res[it.name], forget=False)

    all_no_hob = all(m[6] is None for m in work_meta)
    if fast_post and all_no_hob:
        Wrs = [it.W for it in items]
        Qrs = [res[it.name].Q for it in items]
        norms = batch_expert_fast_wmse(Wrs, Qrs)
        for it, meta_m, (w_norm2, diff_norm2) in zip(items, work_meta, norms):
            i, e, kind, w_store, Vs, U, _Hob, plain, c, _sh_dn, full, vk = meta_m
            r = res[it.name]
            out_neg = torch.cat([_neg(v) for v in Vs]) if Vs[0].b > 1 else None
            if isinstance(w_store, tuple):
                w_shape = (sum(sh[0] for sh in w_store), int(w_store[0][1]))
                part_rows = [sh[0] for sh in w_store]
            else:
                w_shape = (sum(int(wp.shape[0]) for wp in w_store), int(w_store[0].shape[1]))
                part_rows = [int(wp.shape[0]) for wp in w_store]
            if not (math.isfinite(w_norm2) and math.isfinite(diff_norm2)):
                raise ValueError(f"{full}: runaway quantization error (wmse=nan, proxy=nan); refusing to write damaged tensor")
            wmse_e = (diff_norm2 / w_norm2) if w_norm2 > 0.0 else 0.0
            if not math.isfinite(wmse_e):
                raise ValueError(f"{full}: runaway quantization error (wmse={wmse_e:.4g}, proxy=nan); refusing to write damaged tensor")
            p1 = float(wmse_e)
            if w_norm2 > 0.0 and wmse_e > 1.0:
                Ws_chk = (
                    _load_expert_proj_weights(ex, e, down, gated, I, projs, dev,
                                              expert_selection(ctx0, ex, f"{rk}.{kp}{xm}", e))
                    if isinstance(w_store, tuple) else w_store
                )
                W_chk = torch.cat(Ws_chk)
                Qparts, r0 = [], 0
                for rows_p, Vp in zip(part_rows, Vs):
                    Qparts.append(unrotate_weight(r.Q[r0 : r0 + rows_p], U, Vp))
                    r0 += rows_p
                Q_chk = torch.cat(Qparts)
                p1 = proxy_error(W_chk, Q_chk, Hq[i])
                del W_chk, Q_chk, Qparts
                if (not math.isfinite(p1)) or (wmse_e > 1.0 and p1 > 1.0):
                    raise ValueError(
                        f"{full}: runaway quantization error (wmse={wmse_e:.4g}, proxy={p1:.4g}); refusing to write damaged tensor"
                    )
            st = dict(
                role="experts",
                shape=list(w_shape),
                expert=e,
                kind=kind,
                proxy=p1,
                proxy2=None,
                wmse=float(wmse_e),
                err=None,
                n=int(eres["n"][pos_sub[i]]),
                alpha=(
                    float(shrink_alpha(eres["n"][pos_sub[i]], covN))
                    if ctx0.expert_stats == "blend"
                    else 1.0
                    if ctx0.expert_stats == "routed"
                    else 0.0
                ),
                sec=r.sec,
            )
            _note_selection(st, ctx0, ex, f"{rk}.{kp}{xm}", e, I, down)
            si_exp = (f"{rk}.in.{kp}{xm}.{e}.down" if down else k_gu) if U.b > 1 else None
            s_row_e = (r.s.to(torch.float32) if ctx0.fp32_scales else r.s.to(torch.float16)).cpu()
            common = dict(
                name=full, layer=l, shape=tuple(w_shape), s_row=s_row_e,
                sign_in=si_exp, rot_in=U.b, out_neg=out_neg, rot_out=Vs[0].b, role="experts", stats=st,
            )
            if plain == "plain8":
                rec = Plain8Tensor(u8=r.u8.cpu(), **common)
            else:
                rec = expert_record(r.states, c, common, ctx0.expert_names)
            out[vk] = (rec, st, None)
        return out

    unpacked = []
    b_idx, b_W, b_Q, b_H, b_R = [], [], [], [], []
    use_ho_norm = Ho_shared_norm if (down and Ho_shared_norm is not None) else None
    for idx_u, (it, meta_m) in enumerate(zip(items, work_meta)):
        i, e, kind, w_store, Vs, U, Hob, plain, c, sh_dn, full, vk = meta_m
        r = res[it.name]
        Ws = (
            _load_expert_proj_weights(ex, e, down, gated, I, projs, dev,
                                      expert_selection(ctx0, ex, f"{rk}.{kp}{xm}", e))
            if isinstance(w_store, tuple) else w_store
        )
        W = torch.cat(Ws)
        out_neg = torch.cat([_neg(v) for v in Vs]) if Vs[0].b > 1 else None
        Qparts, r0 = [], 0
        for Wp, Vp in zip(Ws, Vs):
            Qparts.append(unrotate_weight(r.Q[r0 : r0 + Wp.shape[0]], U, Vp))
            r0 += Wp.shape[0]
        Q = torch.cat(Qparts)
        unpacked.append((it, r, i, e, kind, W, Q, Vs, U, Hob, plain, c, sh_dn, out_neg, full, vk))
        if Hob is None:
            b_idx.append(idx_u)
            b_W.append(W)
            b_Q.append(Q)
            b_H.append(Hq[i])
            b_R.append(R[i])
    batched_m: dict[int, tuple] = {}
    if b_idx:
        for idx_u, m_val in zip(b_idx, batch_expert_post_metrics(b_W, b_Q, b_H, b_R, ho_norm=use_ho_norm)):
            batched_m[idx_u] = m_val
    for idx_u, (it, r, i, e, kind, W, Q, Vs, U, Hob, plain, c, sh_dn, out_neg, full, vk) in enumerate(unpacked):
        if Hob is not None:
            p1 = proxy_error(W, Q, Hq[i])
            p2 = proxy2_blocks(it.W, r.Q, it.H, Hob)
            err_v = float((((W - Q) @ R[i]) * (W - Q)).sum())
            w_norm2 = float(W.pow(2).sum())
            diff_norm2 = float((W - Q).pow(2).sum())
        else:
            p1, p2_raw, err_v, w_norm2, diff_norm2 = batched_m[idx_u]
            p2 = p2_raw if sh_dn else None
        if w_norm2 == 0.0 and ctx0.clean_dead != "none":   # an expert without a live neuron: no relative error
            p1, p2 = 0.0, (None if p2 is None else 0.0)
        st = dict(
            role="experts", shape=list(W.shape), expert=e, kind=kind,
            proxy=p1, proxy2=p2, err=err_v,
            n=int(eres["n"][pos_sub[i]]),
            alpha=(
                float(shrink_alpha(eres["n"][pos_sub[i]], covN))
                if ctx0.expert_stats == "blend"
                else 1.0
                if ctx0.expert_stats == "routed"
                else 0.0
            ),
            sec=r.sec,
        )
        _note_selection(st, ctx0, ex, f"{rk}.{kp}{xm}", e, I, down)
        if w_norm2 > 0.0:
            wmse_e = diff_norm2 / w_norm2
            if (not (math.isfinite(st["proxy"]) and math.isfinite(wmse_e))) or (wmse_e > 1.0 and st["proxy"] > 1.0):
                raise ValueError(
                    f"{full}: runaway quantization error (wmse={wmse_e:.4g}, proxy={st['proxy']:.4g}); refusing to write damaged tensor"
                )
        orig_q = Q.cpu() if ctx0.keep_orig else None
        si_exp = (f"{rk}.in.{kp}{xm}.{e}.down" if down else k_gu) if U.b > 1 else None
        s_row_e = (r.s.to(torch.float32) if ctx0.fp32_scales else r.s.to(torch.float16)).cpu()
        common = dict(
            name=full, layer=l, shape=tuple(W.shape), s_row=s_row_e,
            sign_in=si_exp, rot_in=U.b, out_neg=out_neg, rot_out=Vs[0].b, role="experts", stats=st,
        )
        if plain == "plain8":
            rec = Plain8Tensor(u8=r.u8.cpu(), **common)
        else:
            rec = expert_record(r.states, c, common, ctx0.expert_names)
        out[vk] = (rec, st, orig_q)
    return out


@torch.no_grad()
def round_experts_multi(
    ex,
    l: int,
    pfx: str,
    rk: str,
    kp: str,
    rec_calls,
    hx: dict | None,
    ctxs: list[LayerCtx],
    log,
    *,
    tap_chunk: int = 64,
    chunks=None,
    shared_down_hout: torch.Tensor | None = None,
    prior_etap=None,
    prior_etap_sig: str | None = None,
    prior_etap_apps: list[int] | None = None,
    should_yield=None,
    hall_path=None,
    n_workers_hint: int = 1,
    stats_acc: dict[str, int] | None = None,
) -> list[tuple[list, dict, dict | None]]:
    """Quantize routed experts for all outputs in one shared ExpertTap/FWHT/Cholesky pass."""
    ctx0 = ctxs[0]
    dev = ctx0.device
    n_out = len(ctxs)
    E, I2, D = ex.gate_up_proj.shape
    I = ex.down_proj.shape[2]
    gated = (I2 == 2 * I)
    xm = ctx0.settings.experts_module if ctx0.settings is not None else "mlp.experts"

    two_per_out = [
        bool(
            c.twosided
            and c.experts_twosided
            and any(c.choice_of("experts", f"{pfx}{xm}.{e}.{k}") != "plain8" for e in range(E) for k in ("gate_up", "down"))
        )
        for c in ctxs
    ]
    any_two = any(two_per_out)
    if hx is None and any_two:
        raise StatsError(f"{pfx}: no expert output statistics (two-sided experts need them)")
    if shared_down_hout is not None and (shared_down_hout.dim() != 2 or tuple(shared_down_hout.shape) != (D, D)):
        raise ValueError(f"{pfx}: shared_down_hout shape {tuple(shared_down_hout.shape)} != expected {(D, D)}")
    shared_dn_per_out = [
        bool(
            c.twosided
            and not two_per_out[oi]
            and shared_down_hout is not None
            and any(c.choice_of("experts", f"{pfx}{xm}.{e}.down") != "plain8" for e in range(E))
        )
        for oi, c in enumerate(ctxs)
    ]
    any_shared_down = any(shared_dn_per_out)

    Ho_shared_dev = shared_down_hout.to(dev) if any_shared_down else None
    Ho_shared_prep = SharedHoutPrep(Ho_shared_dev, ctx0.damp_out) if Ho_shared_dev is not None else None
    Ho_shared_norm = (
        Ho_shared_dev.float() / torch.diagonal(Ho_shared_dev.float()).mean().clamp_min(1e-30)
        if Ho_shared_dev is not None
        else None
    )
    covN = 2 * D if ctx0.cover_N is None else ctx0.cover_N
    fast_post = fast_stats_active(ctx0) and (unrotate_weight is _ORIG_UNROTATE_WEIGHT)

    records_per_out: list[list] = [[] for _ in range(n_out)]
    orig_per_out = [
        ({"gate_up_proj": torch.empty(E, I2, D), "down_proj": torch.empty(E, D, I)} if c.keep_orig else None)
        for c in ctxs
    ]
    k_gu = f"{rk}.in.{kp}{xm}.gate_up"
    U_gu = ctx0.rots.get(k_gu, D)
    for oi, c_i in enumerate(ctxs):
        _sign_record(c_i, k_gu, U_gu, records_per_out[oi])

    tap_plans = plan_expert_tap_chunks(E, tap_chunk, ctx0.expert_chunk, ctx0, pfx, xm)
    tap_by_c0 = {c0: (es_tap, keys) for c0, es_tap, keys in tap_plans}
    flat_order = [e for _, es_tap, _ in tap_plans for e in es_tap]
    reordered = (flat_order != list(range(E))) or any(len(es) != tap_chunk for _, es, _ in tap_plans[:-1])
    outs_per_out: list[dict[int, list]] = [{} for _ in range(n_out)]

    from fitq.convert.expert_tap_fast import try_load_shared_hall
    cached_hall = (
        try_load_shared_hall(hall_path, D, torch.device(dev))
        if (hall_path is not None and prior_etap is None)
        else None
    )
    route_cache = ExpertRouteCache()
    n_unique = 0
    n_reused = 0
    claim = getattr(chunks, "claim", None)
    release_claim = getattr(chunks, "release_claim", None)
    is_worker_store = bool(chunks is not None and not getattr(chunks, "lead", True))
    can_yield = bool(should_yield is not None and is_worker_store)
    queue, qi = [c0 for c0, _, _ in tap_plans], 0
    deferred: dict[int, list[str]] = {}
    _claimed_done: set[int] = set()
    did_round_any = False
    yielded_early = False

    def _unpack_saved_parts(c0_k: int, parts_list: list[dict]) -> None:
        for oi in range(n_out):
            outs_per_out[oi][c0_k] = [p["multi_outputs"][oi] for p in parts_list]

    try:
        while qi < len(queue) or deferred:
            if can_yield and did_round_any and should_yield():
                yielded_early = True
                break
            if qi == len(queue):
                if is_worker_store:
                    break
                poll_fn = getattr(chunks, "poll", None)
                if poll_fn is not None:
                    progressed = False
                    for dc0, dkeys in list(deferred.items()):
                        status, got_all = poll_fn(f"t{dc0:04d}", dkeys)
                        if status == "done":
                            del deferred[dc0]
                            _unpack_saved_parts(dc0, got_all)
                            progressed = True
                        elif status == "taken_over":
                            del deferred[dc0]
                            _claimed_done.discard(dc0)
                            queue.append(dc0)
                            progressed = True
                            break
                    if progressed:
                        continue
                    c0_first, keys_first = next(iter(deferred.items()))
                    chunks.wait_tick(f"t{c0_first:04d}", keys_first)
                    continue
                for dc0, dkeys in list(deferred.items()):
                    del deferred[dc0]
                    got_all = chunks.wait(f"t{dc0:04d}", dkeys)
                    if got_all is None:
                        _claimed_done.discard(dc0)
                        queue.append(dc0)
                        break
                    _unpack_saved_parts(dc0, got_all)
                continue

            c0 = queue[qi]
            qi += 1
            if c0 in _claimed_done:
                continue
            es_tap, keys = tap_by_c0[c0]
            starts = list(range(0, len(es_tap), ctx0.expert_chunk))
            saved = {e0: (chunks.load(k) if chunks is not None else None) for e0, k in zip(starts, keys)}
            if all(v is not None for v in saved.values()):
                _claimed_done.add(c0)
                if not is_worker_store:
                    _unpack_saved_parts(c0, [saved[e0] for e0 in starts])
                continue
            if claim is not None and not claim(f"t{c0:04d}"):
                if not is_worker_store:
                    deferred[c0] = keys
                _claimed_done.add(c0)
                continue
            _claimed_done.add(c0)
            did_round_any = True

            _ps = prof.start("experts.tap")
            if isinstance(rec_calls, PrecomputedExpertGrams) and prior_etap is None and not rec_calls.has_tail_calls:
                eres = rec_calls.extract_subset(es_tap, dev, cached_hall=cached_hall)
                if qi == len(queue) and not deferred:
                    rec_calls.release_device_cache()
                tap = None
            else:
                tap = ExpertTap(ex, es_tap, cached_hall=cached_hall, device=dev, route_cache=route_cache, ad_cap=ctx0.ad_cap)
                if isinstance(rec_calls, PrecomputedExpertGrams) and prior_etap is None:
                    rec_calls.load_into_tap(tap)
                    stream_src = route_cache.scratch.setdefault("tail", CompactTail(rec_calls)) if rec_calls.topup_quota is not None else rec_calls.tail_calls
                else:
                    if prior_etap is not None:
                        chunk_st, hall_st = load_loop_etap_chunk(
                            prior_etap, c0, es_tap, need_hall=(cached_hall is None),
                            sig=prior_etap_sig, expect_apps=prior_etap_apps,
                        )
                        tap.load_state(chunk_st, hall_state=hall_st)
                        del chunk_st, hall_st
                    stream_src = rec_calls
                call_cache = route_cache.scratch.get("__call_cache__")
                if call_cache is None:
                    call_cache = DeviceCallCache(dev, enabled=(len(tap_plans) > 1))
                    route_cache.scratch["__call_cache__"] = call_cache
                t_quota = getattr(rec_calls, "topup_quota", None)
                t_start = 0 if isinstance(rec_calls, PrecomputedExpertGrams) else getattr(rec_calls, "topup_start", None)
                for ci, (x, idx, w, *pw) in enumerate(call_cache.iter_calls(stream_src)):
                    q_eff = t_quota if (t_quota is not None and t_start is not None and ci >= t_start) else None
                    tap.feed(x, idx.long(), w, pw[0] if pw else None, call_idx=ci, topup_quota=q_eff, tail_rows=pw[1] if len(pw) > 1 else None)
                if qi == len(queue) and not deferred:
                    call_cache.clear()
                eres = tap.result()
            fired_st = tap.fired.state() if tap is not None else expert_fired.rows(rec_calls.fired, es_tap)
            del tap
            if cached_hall is None:
                cached_hall = eres["Hall"]
            expert_fired.keep(ctx0.work, dead_neurons.label(l, kp), ex, es_tap, fired_st)
            prof.stop(_ps)

            chunk_subs_per_out: list[list[dict]] = [[] for _ in range(n_out)]
            batch_save_items: list[tuple[str, dict]] = []
            yielded_mid_chunk = False
            for sub_idx, (e0, part_key) in enumerate(zip(starts, keys)):
                if saved[e0] is not None:
                    for oi in range(n_out):
                        chunk_subs_per_out[oi].append(saved[e0]["multi_outputs"][oi])
                    continue
                if can_yield and sub_idx > 0 and should_yield():
                    yielded_mid_chunk = True
                    break
                if chunks is not None:
                    chunks.before()
                pos_sub = list(range(e0, min(len(es_tap), e0 + ctx0.expert_chunk)))
                es_sub = [es_tap[p] for p in pos_sub]
                n_sub = len(es_sub)
                got_sub_per_out = [{"records": [], "stats": {}, "orig": {}} for _ in range(n_out)]

                for down in (False, True):
                    kind = "down" if down else "gate_up"
                    projs = ("down",) if down else (("gate", "up") if gated else ("up",))
                    Hq, R = expert_hessians(eres, pos_sub, down, ctx0.moe_eps, covN, dev, mode=ctx0.expert_stats, borrow=True)
                    sels = [expert_selection(ctx0, ex, f"{rk}.{kp}{xm}", e) for e in es_sub]
                    if any_two and any(s is not None for s in sels):
                        raise CleanDeadError(f"{pfx}{xm}: --clean-dead needs one-sided routed experts (--moe-experts onesided)")
                    Hq, R = _stats_in_kept_order(Hq, n_sub, sels, down), _stats_in_kept_order(R, n_sub, sels, down)
                    hb = {p: expert_out_blocks(hx, es_sub, p, D, device=dev) for p in projs} if any_two else None

                    W_groups: list[list[torch.Tensor]] = [[] for _ in range(len(projs))]
                    V_groups: list[list] = [[] for _ in range(len(projs))]
                    U_list: list = []
                    meta_e: list[tuple] = []

                    for i, e in enumerate(es_sub):
                        full = f"{pfx}{xm}.{e}.{kind}"
                        k_dn = f"{rk}.in.{kp}{xm}.{e}.down"
                        sel = sels[i]
                        U = ctx0.rots.get(k_dn, I if sel is None else sel[1]) if down else U_gu
                        if down:
                            for oi, c_i in enumerate(ctxs):
                                _sign_record(c_i, k_dn, U, got_sub_per_out[oi]["records"])
                        Ws = _load_expert_proj_weights(ex, e, down, gated, I, projs, dev, sel)
                        Vs, Hps = [], []
                        for pi_p, (p, Wp) in enumerate(zip(projs, Ws)):
                            Vp = ctx0.rots.get(f"{rk}.out.{kp}{xm}.{e}.{p}", Wp.shape[0])
                            if any_two and (Vp.b <= 0 or Vp.b > BLK or BLK % Vp.b != 0):
                                raise ValueError(
                                    f"expert output rotation block {Vp.b} must divide {BLK} "
                                    f"(--rot-out-max must be <= {BLK} with two-sided experts)"
                                )
                            if any_two:
                                Hp = prepare_hout_blocks(hb[p][i], ctx0.damp_out)
                                Hps.append(rotate_blocks(Hp, Vp.signs, v_block=Vp.b))
                            W_groups[pi_p].append(Wp)
                            V_groups[pi_p].append(Vp)
                            Vs.append(Vp)
                        if len(Vs) == 2 and Vs[0].b != Vs[1].b:
                            raise ValueError(f"{full}: fused expert halves disagree on rot_out block size")
                        Hob = torch.cat(Hps) if any_two else None
                        U_list.append(U)
                        meta_e.append((i, e, full, Ws, Vs, U, Hob))

                    Wrs, Hrs = batch_rotate_weights_and_hessians(W_groups, U_list, V_groups, [Hq[i] for i in range(n_sub)])
                    del W_groups, V_groups
                    for m_e, Wr_e in zip(meta_e, Wrs):
                        note_zero_rows(ctx0, m_e[2], Wr_e)
                    drop_raw_w = bool(fast_post and not any_two)
                    w_stores = [
                        (tuple(tuple(int(s) for s in Wp.shape) for Wp in m[3]) if drop_raw_w else m[3])
                        for m in meta_e
                    ]

                    # Resolve per-output choices & variant keys for this sub-chunk
                    per_out_spec: list[list[tuple]] = [[] for _ in range(n_out)]
                    distinct_per_e: list[set[tuple]] = [set() for _ in range(n_sub)]
                    any_need_shared = [False] * n_sub
                    any_need_srow = [False] * n_sub
                    for i, e, full, _Ws, _Vs, _U, _Hob in meta_e:
                        use_sr = bool(ctx0.fp32_scales and int(eres["n"][pos_sub[i]]) >= 2048)
                        for oi, c_i in enumerate(ctxs):
                            c = c_i.choice_of("experts", full)
                            plain = c if c == "plain8" else None
                            two_e = two_per_out[oi] and plain is None
                            sh_dn_e = down and shared_dn_per_out[oi] and plain is None
                            vk = (e, kind, plain, two_e, sh_dn_e, choice_dedup_key(c, c_i), use_sr)
                            per_out_spec[oi].append((c, plain, two_e, sh_dn_e, use_sr, vk))
                            distinct_per_e[i].add(vk)
                            if sh_dn_e:
                                any_need_shared[i] = True
                            if use_sr and plain is None:
                                any_need_srow[i] = True

                    # Precompute input & output Cholesky ONCE per expert in this sub-chunk
                    chol_cache = SharedCholeskyCache(ctx0.damp)
                    chol_cache.precompute_base_batch(Hrs, [m[2] for m in meta_e], d=16)

                    uo_shared_by_i: dict[int, torch.Tensor] = {}
                    hop_shared_f32_by_i: dict[int, torch.Tensor | None] = {}
                    if down and any_shared_down and Ho_shared_prep is not None:
                        sh_idxs = [i for i in range(n_sub) if any_need_shared[i]]
                        if sh_idxs:
                            hops_b = Ho_shared_prep.prepare_batch([meta_e[i][4][0] for i in sh_idxs])
                            if len(hops_b) >= 2 and hops_b[0].is_cuda:
                                uos_b = hinv_chol_batch(
                                    torch.stack(hops_b, dim=0),
                                    [f"{meta_e[i][2]}: output factor" for i in sh_idxs],
                                    out_dtype=torch.float32,
                                )
                                for k_loc, idx_i in enumerate(sh_idxs):
                                    uo_shared_by_i[idx_i] = uos_b[k_loc]
                                    hop_shared_f32_by_i[idx_i] = (
                                        hops_b[k_loc].to(dtype=torch.float32) if (any_need_srow[idx_i] and D <= 16384) else None
                                    )
                            else:
                                for k_loc, idx_i in enumerate(sh_idxs):
                                    uo_shared_by_i[idx_i] = hinv_chol(
                                        hops_b[k_loc], f"{meta_e[idx_i][2]}: output factor", out_dtype=torch.float32
                                    )
                                    hop_shared_f32_by_i[idx_i] = (
                                        hops_b[k_loc].to(dtype=torch.float32) if (any_need_srow[idx_i] and D <= 16384) else None
                                    )
                            del hops_b

                    uo_blk_by_i: dict[int, torch.Tensor] = {}
                    if any_two:
                        for i, _e, full, _Ws, _Vs, _U, Hob in meta_e:
                            if Hob is not None and any(sp[2] for oi in range(n_out) for sp in (per_out_spec[oi][i],)):
                                uo_blk_by_i[i] = hinv_chol(Hob, f"{full}: output factor", out_dtype=torch.float32)

                    variant_cache: dict[tuple, tuple[object, dict, torch.Tensor | None]] = {}

                    def _run_expert_pass(work_rows: list[tuple[int, tuple]], *, is_primary_pass: bool) -> None:
                        nonlocal n_unique
                        if not work_rows:
                            return
                        items: list[Item] = []
                        work_meta: list[tuple] = []
                        for idx_w, (i, sp_row) in enumerate(work_rows):
                            c, plain, two_e, sh_dn_e, use_sr, vk = sp_row
                            _i, e, full, _Ws, Vs, U, Hob = meta_e[i]
                            tag = full if is_primary_pass else f"{full}__v{idx_w}"
                            q = (
                                Plain8Quantizer(full, fp32_scales=ctx0.fp32_scales)
                                if plain == "plain8"
                                else c.quantizer(full, fp32_scales=ctx0.fp32_scales, srow_refit=use_sr)
                            )
                            shared_w = len(distinct_per_e[i]) > 1
                            need_it_w = bool(drop_raw_w or shared_w or two_e or Hob is not None or sh_dn_e)
                            if two_e:
                                pre_in = chol_cache.get_twosided_in(Hrs[i], 16, full)
                                items.append(
                                    Item(
                                        name=tag, W=Wrs[i], H=Hrs[i], q=q, Hop=Hob,
                                        precomputed_in=pre_in, precomputed_out=uo_blk_by_i[i],
                                        consume_w=False,
                                    )
                                )
                            elif sh_dn_e:
                                pre_in = chol_cache.get_twosided_in(Hrs[i], 16, full)
                                items.append(
                                    Item(
                                        name=tag, W=Wrs[i], H=Hrs[i], q=q, Hop=hop_shared_f32_by_i[i],
                                        precomputed_in=pre_in, precomputed_out=uo_shared_by_i[i],
                                        consume_w=False,
                                    )
                                )
                            else:
                                d_q = 1 if plain == "plain8" else 16
                                pre_ld = chol_cache.get_ldlq(Hrs[i], d_q, full)
                                items.append(
                                    Item(
                                        name=tag, W=Wrs[i], H=Hrs[i], q=q, Hop=None,
                                        consume_w=(not need_it_w), precomputed_ldlq=pre_ld,
                                    )
                                )
                            work_meta.append((i, e, kind, w_stores[i], Vs, U, Hob if two_e else None, plain, c, sh_dn_e, full, vk))

                        _ps_r = prof.start("experts.round_items")
                        res = round_items(items, damp=ctx0.damp, lazy=ctx0.lazy)
                        prof.stop(_ps_r)
                        post = _postprocess_expert_variants(
                            ex=ex, eres=eres, ctx0=ctx0, l=l, rk=rk, kp=kp, xm=xm, k_gu=k_gu,
                            I=I, gated=gated, covN=covN, dev=dev, down=down, projs=projs,
                            Hq=Hq, R=R, Ho_shared_norm=Ho_shared_norm, work_meta=work_meta,
                            items=items, res=res, pos_sub=pos_sub, fast_post=fast_post,
                        )
                        variant_cache.update(post)
                        n_unique += len(post)
                        for it in items:
                            it.Hop = None
                            it.precomputed_out = None
                            it.precomputed_in = None
                            it.precomputed_ldlq = None
                        del items, res

                    # Pass 1: primary experts
                    prim_rows = [(i, per_out_spec[0][i]) for i in range(n_sub)]
                    _run_expert_pass(prim_rows, is_primary_pass=True)

                    # Pass 2: deduplicated secondary-only expert variants while hot
                    extra_rows = []
                    seen_extra: set[tuple] = set()
                    for oi in range(1, n_out):
                        for i in range(n_sub):
                            sp_row = per_out_spec[oi][i]
                            vk = sp_row[5]
                            if vk in variant_cache or vk in seen_extra:
                                n_reused += 1
                                continue
                            seen_extra.add(vk)
                            extra_rows.append((i, sp_row))
                    _run_expert_pass(extra_rows, is_primary_pass=False)

                    # Distribute cached expert records/stats to each output
                    for oi in range(n_out):
                        gs = got_sub_per_out[oi]
                        for i in range(n_sub):
                            vk = per_out_spec[oi][i][5]
                            rec, st_e, orig_q = variant_cache[vk]
                            full = meta_e[i][2]
                            e = meta_e[i][1]
                            st_copy = dict(st_e)
                            gs["records"].append(dataclasses.replace(rec, stats=st_copy))
                            gs["stats"][full] = st_copy
                            if orig_q is not None and orig_per_out[oi] is not None:
                                gs["orig"][(kind, e)] = orig_q

                    forget_zero_rows(ctx0, f"{pfx}{xm}.")
                    chol_cache.clear()
                    del Wrs, Hrs, uo_shared_by_i, hop_shared_f32_by_i, uo_blk_by_i, meta_e, Hq, R, hb
                if chunks is not None:
                    if ctx0.expert_names is not None:
                        from fitq.format.writer import pack_expert_part
                        for oi in range(n_out):
                            pack_expert_part(got_sub_per_out[oi], ctxs[oi].expert_names or ctx0.expert_names)
                    batch_save_items.append((part_key, {"multi_outputs": got_sub_per_out}))
                for oi in range(n_out):
                    chunk_subs_per_out[oi].append(got_sub_per_out[oi])
            if chunks is not None and batch_save_items:
                if len(batch_save_items) > 1 and hasattr(chunks, "save_batch"):
                    chunks.save_batch(batch_save_items)
                else:
                    for pk, pobj in batch_save_items:
                        chunks.save(pk, pobj)
            if yielded_mid_chunk:
                if chunks is not None and hasattr(chunks, "flush"):
                    chunks.flush()
                if release_claim is not None:
                    release_claim(f"t{c0:04d}")
                del eres
                yielded_early = True
                break
            if not is_worker_store:
                for oi in range(n_out):
                    outs_per_out[oi][c0] = chunk_subs_per_out[oi]
            del eres
    finally:
        if chunks is not None and hasattr(chunks, "flush") and getattr(chunks, "lead", True):
            chunks.flush()
        route_cache.clear()
        del Ho_shared_dev, Ho_shared_prep, Ho_shared_norm

    if stats_acc is not None:
        stats_acc["experts_unique"] = stats_acc.get("experts_unique", 0) + n_unique
        stats_acc["experts_reused"] = stats_acc.get("experts_reused", 0) + n_reused
    if is_worker_store:
        if not yielded_early and n_unique > 0:
            log(
                f"  {pfx}: worker multi-output experts ({n_out} outputs): "
                f"{n_unique} matrices quantized, {n_reused} reused via dedup"
            )
        return []
    log(
        f"  {pfx}: multi-output experts ({n_out} outputs, {E} experts): "
        f"{n_unique} matrices quantized, {n_reused} reused via dedup"
    )

    assembled: list[tuple[list, dict, dict | None]] = []
    for oi, c_i in enumerate(ctxs):
        recs_i, stats_i, orig_i = assemble_expert_chunk_outputs(
            outs_per_out[oi],
            E=E, I=I, I2=I2, D=D, pfx=pfx, rk=rk, kp=kp, xm=xm,
            expert_chunk=c_i.expert_chunk, reordered=reordered,
            keep_orig=bool(c_i.keep_orig),
            records=records_per_out[oi], orig=orig_per_out[oi],
        )
        assembled.append((recs_i, stats_i, orig_i))
    return assembled

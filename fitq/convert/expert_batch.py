# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Batched GPU expert rounding helpers: shared-H_out prep, batched post-stats, and batched row-scale refit.

All helpers preserve exact numerical parity with the per-expert scalar paths while eliminating per-expert
Python loops and blocking GPU->CPU synchronization stalls.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch

from fitq.format.hadamard import RHT, hadamard_matrix, rotate_hessian


class SharedHoutPrep:
    """Batched shared ``H_out`` ``[D, D]`` preparer for routed ``down_proj`` experts.

    Rotates ``ho_dev`` in its native dtype (matching ``rotate_hessian`` exactly), promotes to FP64,
    symmetrizes, normalizes by diagonal mean, and damps in batched GPU ops with ONE GPU->CPU check per
    slice (zero per-expert syncs). Any slice with non-positive rotated diagonal or non-finite values falls
    back cleanly to exact per-expert ``prepare_hout(rotate_hessian(ho_dev, v), damp_out)``.
    """

    def __init__(self, ho_dev: torch.Tensor, damp_out: float):
        self.ho_dev = ho_dev
        self.damp_out = float(damp_out)
        self._ok = bool(
            ho_dev.dim() == 2
            and ho_dev.shape[0] == ho_dev.shape[1]
            and ho_dev.shape[0] > 0
            and ho_dev.is_cuda
        )

    def prepare_batch(self, vs: Sequence[RHT]) -> list[torch.Tensor]:
        """Return prepared FP64 ``Hop`` matrices ``[D, D]`` for each output rotation ``V`` in ``vs``."""
        from fitq.convert.twosided import prepare_hout

        if not vs:
            return []
        if not self._ok or len(vs) == 1:
            return [prepare_hout(rotate_hessian(self.ho_dev, v), self.damp_out) for v in vs]
        b0 = vs[0].b
        if any(v.b != b0 for v in vs):
            return [prepare_hout(rotate_hessian(self.ho_dev, v), self.damp_out) for v in vs]
        ho = self.ho_dev
        D = int(ho.shape[0])
        out: list[torch.Tensor] = []
        if b0 == 1:
            hop0 = prepare_hout(rotate_hessian(ho, vs[0]), self.damp_out)
            return [hop0.clone() for _ in vs]
        ho64 = ho.to(dtype=torch.float64)
        h_mat = hadamard_matrix(b0, ho.device, torch.float64)
        nb = D // b0
        step = max(1, min(len(vs), (512 << 20) // max(1, D * D * 8 * 2)))
        eye_idx = torch.arange(D, device=ho.device)
        for s0 in range(0, len(vs), step):
            sub_vs = vs[s0 : s0 + step]
            B = len(sub_vs)
            signs = torch.stack([v._signs_for(ho64) for v in sub_vs], dim=0)  # [B, D] fp64
            # Match rotate_hessian(ho, v) = U.fwd(U.fwd(ho.double()).T).T.to(ho.dtype) exactly
            X = ho64.unsqueeze(0) * signs.unsqueeze(1)
            X = (X.view(B, D, nb, b0) @ h_mat).view(B, D, D)
            X.mul_(signs.unsqueeze(2))
            Y = (h_mat @ X.view(B, nb, b0, D)).view(B, D, D)
            del X
            Y = Y.to(dtype=ho.dtype).to(dtype=torch.float64)
            Y = (Y + Y.transpose(-1, -2)).mul_(0.5)
            diags = Y[:, eye_idx, eye_idx]
            diag_ok = (diags > 0).all()
            fin_ok = torch.isfinite(Y).all()
            if all(torch.stack([diag_ok, fin_ok]).tolist()):
                mean_d = diags.mean(dim=-1, keepdim=True).unsqueeze(-1)
                Y.div_(mean_d)
                Y[:, eye_idx, eye_idx] += self.damp_out
                for i in range(B):
                    out.append(Y[i].clone())
                del Y
            else:
                del Y
                for v in sub_vs:
                    out.append(prepare_hout(rotate_hessian(ho, v), self.damp_out))
        return out


@torch.no_grad()
def batch_expert_post_metrics(
    Ws: Sequence[torch.Tensor],
    Qs: Sequence[torch.Tensor],
    Hs: Sequence[torch.Tensor],
    Rs: Sequence[torch.Tensor],
    *,
    ho_norm: torch.Tensor | None = None,
) -> list[tuple[float, float | None, float, float, float]]:
    """Compute ``(proxy, proxy2, err, w_norm2, diff_norm2)`` for a batch of experts with ONE GPU->CPU sync.

    Matches ``rounding.proxy_errors(W, Q, H, ho_norm)`` prescaled FP64 quadratic forms + ``err`` and
    ``w_norm2``/``diff_norm2`` runaway checks without 6 per-expert ``.item()`` sync bubbles.
    """
    B = len(Ws)
    if B == 0:
        return []
    dev = Ws[0].device
    if not Ws[0].is_cuda:
        from fitq.convert.rounding import proxy_errors
        out = []
        for W, Q, H, R in zip(Ws, Qs, Hs, Rs):
            p1, p2 = proxy_errors(W, Q, H, ho_norm)
            dW = W - Q
            err = float(((dW @ R) * dW).sum().item())
            wn2 = float(W.pow(2).sum().item())
            dn2 = float(dW.pow(2).sum().item())
            out.append((p1, p2, err, wn2, dn2))
        return out

    # Pass 1: gather max magnitudes in ONE GPU->CPU sync for exact power-of-two prescaling
    Wfs = [W.float() for W in Ws]
    dWs = [Wf - Q.float() for Wf, Q in zip(Wfs, Qs)]
    Hfs = [H.float() for H in Hs]
    w_max_t = torch.stack([torch.maximum(Wf.abs().amax(), dW.abs().amax()) for Wf, dW in zip(Wfs, dWs)])
    h_max_t = torch.stack([Hf.abs().amax() for Hf in Hfs])
    w_maxs, h_maxs = torch.stack([w_max_t, h_max_t]).tolist()

    # Pass 2: compute all quadratic sums on GPU, then ONE single .tolist() sync
    Hof = ho_norm.float() if ho_norm is not None else None
    scalars: list[torch.Tensor] = []
    valid_flags: list[int] = []  # 0=zero, -1=nonfinite, 1=normal
    for i in range(B):
        wm, hm = float(w_maxs[i]), float(h_maxs[i])
        Wf, dW, Hf, R = Wfs[i], dWs[i], Hfs[i], Rs[i]
        wn2 = Wf.pow(2).sum()
        dn2 = dW.pow(2).sum()
        err_t = ((dW @ R) * dW).sum()
        if wm == 0.0 or hm == 0.0:
            valid_flags.append(0)
            z = torch.zeros((), dtype=torch.float64, device=dev)
            scalars.extend([z, z, z, z, err_t.double(), wn2.double(), dn2.double()])
        elif not (math.isfinite(wm) and math.isfinite(hm)):
            valid_flags.append(-1)
            z = torch.zeros((), dtype=torch.float64, device=dev)
            scalars.extend([z, z, z, z, err_t.double(), wn2.double(), dn2.double()])
        else:
            valid_flags.append(1)
            ws_sc = math.ldexp(1.0, -math.frexp(wm)[1])
            hs_sc = math.ldexp(1.0, -math.frexp(hm)[1])
            Ws_i = Wf * ws_sc
            dWs_i = dW * ws_sc
            Hs_i = Hf * hs_sc
            dWH = dWs_i @ Hs_i
            WH = Ws_i @ Hs_i
            num = (dWH.double() * dWs_i.double()).sum()
            den = (WH.double() * Ws_i.double()).sum()
            if Hof is not None:
                num2 = (dWH.double() * (Hof @ dWs_i).double()).sum()
                den2 = (WH.double() * (Hof @ Ws_i).double()).sum()
            else:
                num2 = torch.zeros((), dtype=torch.float64, device=dev)
                den2 = torch.ones((), dtype=torch.float64, device=dev)
            scalars.extend([num, den, num2, den2, err_t.double(), wn2.double(), dn2.double()])

    vals = torch.stack(scalars).tolist()
    results: list[tuple[float, float | None, float, float, float]] = []
    for i in range(B):
        num, den, num2, den2, err_v, wn2_v, dn2_v = vals[i * 7 : (i + 1) * 7]
        vf = valid_flags[i]
        if vf == 0:
            p1, p2 = 0.0, (0.0 if Hof is not None else None)
        elif vf == -1:
            p1, p2 = float("nan"), (float("nan") if Hof is not None else None)
        else:
            if den <= 0.0:
                p1 = 0.0 if num <= 0.0 else float("inf")
            else:
                p1 = float(num / den)
            p2 = float(num2 / max(den2, 1e-30)) if Hof is not None else None
        results.append((p1, p2, float(err_v), float(wn2_v), float(dn2_v)))
    return results


@torch.no_grad()
def batch_refit_twosided_scales(
    items: Sequence,
    qs_res: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Batched exact FP64 row-scale refit for uniform-shape two-sided ``_TileTrellisQuantizer`` jobs.

    Collapses ``B`` sequential ``Q @ H``, ``Ho @ D_sum``, and ``B`` GPU->CPU syncs into batched ``bmm``
    and ONE GPU->CPU sync, preserving exact near-tie fallback and strict monotonicity. Returns ``[(Q, s), ...]``.
    """
    from fitq.convert.trellis import _TileTrellisQuantizer

    B = len(items)
    if B < 2:
        out = []
        for it, (Q, _st, s) in zip(items, qs_res):
            refit_fn = getattr(it.q, "refit_row_scales", None)
            if callable(refit_fn):
                Q, s = refit_fn(it.W, it.H, Q, s_init=s, H_out=it.Hop)
            out.append((Q, s))
        return out

    # Check eligibility: all CUDA, same shape [M, N], M <= 4096, dense 2D H_out [M, M], unmodified _TileTrellisQuantizer
    it0 = items[0]
    q0 = it0.q
    if not (
        it0.W.is_cuda
        and isinstance(q0, _TileTrellisQuantizer)
        and getattr(q0, "fp32_scales", False)
        and getattr(q0, "srow_refit", False)
        and type(q0).refit_row_scales is _TileTrellisQuantizer.refit_row_scales
        and it0.Hop is not None
        and it0.Hop.dim() == 2
        and int(it0.W.shape[0]) <= 4096
        and int(it0.W.shape[0]) > 0
    ):
        out = []
        for it, (Q, _st, s) in zip(items, qs_res):
            refit_fn = getattr(it.q, "refit_row_scales", None)
            if callable(refit_fn):
                Q, s = refit_fn(it.W, it.H, Q, s_init=s, H_out=it.Hop)
            out.append((Q, s))
        return out

    M, N = int(it0.W.shape[0]), int(it0.W.shape[1])
    dev = it0.W.device
    for it in items[1:]:
        qi = it.q
        if not (
            it.W.device == dev
            and tuple(it.W.shape) == (M, N)
            and isinstance(qi, _TileTrellisQuantizer)
            and getattr(qi, "fp32_scales", False)
            and getattr(qi, "srow_refit", False)
            and type(qi).refit_row_scales is _TileTrellisQuantizer.refit_row_scales
            and it.Hop is not None
            and it.Hop.dim() == 2
            and tuple(it.Hop.shape) == (M, M)
        ):
            out = []
            for it2, (Q, _st, s) in zip(items, qs_res):
                refit_fn = getattr(it2.q, "refit_row_scales", None)
                if callable(refit_fn):
                    Q, s = refit_fn(it2.W, it2.H, Q, s_init=s, H_out=it2.Hop)
                out.append((Q, s))
            return out

    lo, hi = q0.SROW_REFIT_CLAMP
    f32_min = q0.FP32_NORMAL_MIN

    W_b = torch.stack([it.W.to(device=dev, dtype=torch.float32) for it in items], dim=0)         # [B, M, N]
    Q_b = torch.stack([r[0].to(device=dev, dtype=torch.float32) for r in qs_res], dim=0)         # [B, M, N]
    H_b = _symmetric_stack([it.H for it in items], dev)
    s_old = torch.stack([r[2].reshape(M).to(device=dev, dtype=torch.float32) for r in qs_res], dim=0)  # [B, M]

    from fitq.convert.runtime.build import cuda_fast_ops

    ext = cuda_fast_ops(dev)
    QH_b = torch.bmm(Q_b, H_b)  # [B, M, N]
    used_fast = False
    if (
        ext is not None
        and QH_b.dtype == torch.float32
        and QH_b.is_contiguous()
        and W_b.is_contiguous()
        and Q_b.is_contiguous()
        and s_old.is_contiguous()
        and N > 0
    ):
        s_flat, q_flat, dqh_flat, amb = ext.trellis_refit(
            QH_b.view(B * M, N), W_b.view(B * M, N), Q_b.view(B * M, N), s_old.view(B * M),
            float(lo), float(hi), float(f32_min), True,
        )
        if not amb.item():
            s_new = s_flat.view(B, M)
            Q_out = q_flat.view(B, M, N)
            dQH = dqh_flat.view(B, M, N)
            used_fast = True
    if not used_fast:
        # Bounded sub-chunk FP64 reductions to cap peak FP64 VRAM
        num = torch.empty((B, M), dtype=torch.float64, device=dev)
        den = torch.empty((B, M), dtype=torch.float64, device=dev)
        sub_b = max(1, (32 << 20) // max(1, M * N * 8 * 2))
        for b0 in range(0, B, sub_b):
            b1 = min(B, b0 + sub_b)
            qh64 = QH_b[b0:b1].double()
            num[b0:b1] = (qh64 * W_b[b0:b1].double()).sum(dim=2)
            den[b0:b1] = (qh64 * Q_b[b0:b1].double()).sum(dim=2)
            del qh64

        valid = (den > 0.0) & (num > 0.0) & torch.isfinite(num) & torch.isfinite(den)
        alpha_raw = torch.where(valid, num / den.clamp_min(1e-30), torch.ones_like(den))
        alpha_clamped = alpha_raw.clamp(lo, hi)

        s_old64 = s_old.double()
        s_cand32 = (s_old64 * alpha_clamped).float()
        alpha_eff64 = torch.where(
            s_old64 > 0.0,
            s_cand32.double() / s_old64.clamp_min(1e-30),
            torch.ones_like(s_old64),
        )
        delta_e = (alpha_eff64 - 1.0) * ((alpha_eff64 + 1.0) * den - 2.0 * num)
        accept = (
            valid
            & (s_old64 > 0.0)
            & torch.isfinite(s_cand32)
            & (s_cand32 >= f32_min)
            & torch.isfinite(delta_e)
            & (delta_e < 0.0)
        )
        s_new = torch.where(accept, s_cand32, s_old)
        Q_out = torch.empty_like(Q_b)
        for b0 in range(0, B, sub_b):
            b1 = min(B, b0 + sub_b)
            q_sc = (Q_b[b0:b1].double() * alpha_eff64[b0:b1, :, None]).float()
            Q_out[b0:b1] = torch.where(accept[b0:b1, :, None], q_sc, Q_b[b0:b1])
        dalpha = (alpha_eff64 - 1.0).float()
        dQH = torch.where(accept[:, :, None], QH_b * dalpha[:, :, None], torch.zeros_like(QH_b))
    del QH_b

    # Batched 2-sided guard: <Ho (D_old + D_new), dQ H> across all B in chunks
    D_sum = Q_b - W_b
    D_sum.add_(Q_out).sub_(W_b)
    deltas = torch.empty((B,), dtype=torch.float64, device=dev)
    abss = torch.empty((B,), dtype=torch.float64, device=dev)
    ho_step = max(1, (256 << 20) // max(1, M * M * 4))
    for b0 in range(0, B, ho_step):
        b1 = min(B, b0 + ho_step)
        Ho_sub = torch.stack([items[k].Hop.to(device=dev, dtype=torch.float32) for k in range(b0, b1)], dim=0)
        Ho_sub = (Ho_sub + Ho_sub.transpose(-1, -2)).mul_(0.5)
        Ho_Dsum = torch.bmm(Ho_sub, D_sum[b0:b1])
        del Ho_sub
        if (
            ext is not None
            and Ho_Dsum.dtype == torch.float32
            and Ho_Dsum.is_contiguous()
            and dQH.dtype == torch.float32
            and dQH.is_contiguous()
        ):
            d_sub, a_sub = ext.batch_dot_abs_fp64(Ho_Dsum, dQH[b0:b1])
            deltas[b0:b1] = d_sub
            abss[b0:b1] = a_sub
        else:
            for k_loc in range(b1 - b0):
                prod64 = Ho_Dsum[k_loc].double() * dQH[b0 + k_loc].double()
                deltas[b0 + k_loc] = prod64.sum()
                abss[b0 + k_loc] = prod64.abs().sum()
        del Ho_Dsum
    del D_sum, dQH

    # ONE single GPU->CPU sync for all B experts
    delta_l, abs_l = torch.stack([deltas, abss]).tolist()
    results: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(B):
        d2, a2 = float(delta_l[i]), float(abs_l[i])
        if d2 == d2 and a2 > 0.0 and abs(d2) <= 1e-5 * a2:
            # Rare near-tie safety fallback: exact separate quadratic forms
            Ho32 = items[i].Hop.to(device=dev, dtype=torch.float32)
            Ho32 = (Ho32 + Ho32.T).mul_(0.5)
            D_old = Q_b[i] - W_b[i]
            D_new = Q_out[i] - W_b[i]
            e_old = float(((Ho32 @ D_old).double() * (D_old @ H_b[i]).double()).sum().item())
            e_new = float(((Ho32 @ D_new).double() * (D_new @ H_b[i]).double()).sum().item())
            keep_i = bool(e_new < e_old and e_new == e_new)
        else:
            keep_i = bool(d2 < 0.0 and d2 == d2)
        if keep_i:
            results.append((Q_out[i].contiguous(), s_new[i].reshape(qs_res[i][2].shape).contiguous()))
        else:
            results.append((qs_res[i][0], qs_res[i][2]))
    return results


def super_tap_limit(
    n_experts: int,
    d_in: int,
    d_inter: int,
    avail_vram_bytes: int,
    min_experts: int,
    *,
    n_workers_hint: int = 1,
    hard_cap: int = 128,
) -> int:
    """VRAM-safe, fair ``N``-GPU expert cap for a single fused ``ExpertTap`` pass.

    Scales naturally for any ``N = 1, 2, 3, 4, 6, 8, ...`` GPUs without hardcoding any worker count:
    each GPU claims at most ``ceil(E / N)`` experts (and at most ``20%`` of live VRAM / ``hard_cap``),
    eliminating redundant multi-GB ``SpilledCalls`` passes while keeping tail load balanced across GPUs.
    """
    per_e_fp64 = (int(d_in) * int(d_in) + 2 * int(d_inter) * int(d_inter)) * 8
    vram_cap = int(0.20 * max(0, int(avail_vram_bytes))) // max(1, per_e_fp64)
    nw = max(1, int(n_workers_hint))
    fair_share = max(1, (int(n_experts) + nw - 1) // nw)
    return max(int(min_experts), min(int(hard_cap), vram_cap, fair_share))


def sort_items_by_code(items: Sequence) -> list:
    """Group ``Item`` objects by ``(quantizer_type, code_name, keep, shape)`` for maximal batched kernel width."""
    def _key(it) -> tuple:
        q = it.q
        pm = getattr(q, "pm", None)
        cname = getattr(pm, "name", "") if pm is not None else ""
        keep = int(getattr(q, "keep", 0) or 0)
        return (type(q).__name__, cname, keep, tuple(it.W.shape))

    return sorted(items, key=_key)


def _symmetric_stack(inputs, device):
    """Build a contiguous refit batch with a single allocation, preserving FP32 cast order."""
    out = torch.empty((len(inputs), *inputs[0].shape), device=device, dtype=torch.float32)
    seen = {}
    for i, h in enumerate(inputs):
        first = seen.setdefault(id(h), i)
        if first != i:
            out[i].copy_(out[first])
        else:
            v = h.to(device=device, dtype=torch.float32)
            torch.add(v, v.T, out=out[i])
            out[i].mul_(0.5)
            del v
    return out


def release_rotated_inputs(items, aux, results):
    """Drop consumed private rotation buffers after refit, before unrotation."""
    outputs = {t.untyped_storage().data_ptr() for r in results.values()
               for t in (r.Q, r.s, r.states, r.u8) if t is not None}
    for it in items:
        it.Hop = None
        if aux[it.name][6] is not None:  # proxy2_blocks still needs both inputs
            continue
        for field in ("W", "H"):
            t = getattr(it, field)
            if t.dtype == torch.float32 and t.untyped_storage().data_ptr() not in outputs:
                setattr(it, field, None)

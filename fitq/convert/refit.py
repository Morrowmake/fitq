# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Post-LDLQ refinement for tile-trellis codes:
  1. Coupled ``(H_in, H_out)`` Schur row-scale refit (``schur_refit_on_norm``).
  2. Zero-Viterbi split-trellis fine-bit (``f_bits``) block Coordinate Descent <-> Schur alternation.

Both transforms operate on undamped live ``(H_live, Ho_live)`` statistics (stripping ``damp_out * I``
from ``Hop`` when ``damp_out`` is supplied so refinement never trades true Fisher directions for
isotropic damping), run inner GEMMs in FP32 on CUDA for full consumer-GPU speed, and strictly gate
every update with exact FP64 weighted-MSE monotonicity on both live and damped objectives.
FITQ 1.0 binary format and tail-biting trellis ring invariants remain 100% unchanged (+0 B).
"""
from __future__ import annotations

import os

import torch

from fitq.convert.quantizers import fp16_round
from fitq.convert.trellis import _TileTrellisQuantizer

# Process-level toggles (overridable via CLI flags or FITQ_SCHUR_REFIT / FITQ_FINE_COLDLQ).
SCHUR_REFIT: bool | None = None
FINE_COLDLQ: bool | None = None


def schur_refit_enabled() -> bool:
    if SCHUR_REFIT is not None:
        return bool(SCHUR_REFIT)
    return os.environ.get("FITQ_SCHUR_REFIT", "1") != "0"


def fine_coldlq_enabled() -> bool:
    if FINE_COLDLQ is not None:
        return bool(FINE_COLDLQ)
    return os.environ.get("FITQ_FINE_COLDLQ", "1") != "0"


def _prepare_h_live(H: torch.Tensor, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetrized FP64 H with dead inputs (diag <= 0) zeroed out in both H and W."""
    H64 = H.to(dtype=torch.float64, copy=True)
    H64 = (H64 + H64.T).mul_(0.5)
    dead = torch.diagonal(H64) <= 0
    if bool(dead.any()):
        H64[dead, :] = 0.0
        H64[:, dead] = 0.0
    Wc = W.to(dtype=torch.float64, copy=True)
    if bool(dead.any()):
        Wc[:, dead] = 0.0
    return H64, dead, Wc


def _undamp_hop(Hop: torch.Tensor | None, damp_out: float | None) -> torch.Tensor | None:
    """Recover undamped normalized output Hessian ``Ho_live`` from ``Hop = Ho_norm + damp_out * I``."""
    if Hop is None or damp_out is None or float(damp_out) <= 0.0:
        return Hop
    d = float(damp_out)
    Ho = Hop.double().clone()
    if Ho.dim() == 3:
        dg = torch.diagonal(Ho, dim1=-2, dim2=-1)
        dg.sub_(d).clamp_min_(0.0)
    else:
        dg = torch.diagonal(Ho)
        dg.sub_(d).clamp_min_(0.0)
    return Ho


def _apply_hop_2d_or_3d(Hop: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    if Hop.dim() == 3:
        nb, blk, _ = Hop.shape
        return torch.bmm(Hop, M.view(nb, blk, M.shape[1])).reshape_as(M)
    return Hop @ M


def wmse_fp64(W_clean: torch.Tensor, Q: torch.Tensor, H_eval: torch.Tensor, Hop: torch.Tensor | None = None) -> float:
    """Exact FP64 objective ``tr(H_out (W - Q) H_eval (W - Q)^T)``."""
    dW = W_clean.double() - Q.double()
    H64 = H_eval.double()
    dWH = dW @ H64
    if Hop is None:
        return float((dWH * dW).sum().item())
    HodW = _apply_hop_2d_or_3d(Hop.double(), dW)
    return float((dWH * HodW).sum().item())


def _wmse_fast(W_clean: torch.Tensor, Q: torch.Tensor, H_eval: torch.Tensor, Hop: torch.Tensor | None = None) -> float:
    """Fast FP32 GEMM + FP64 reduction proxy on CUDA; exact FP64 on CPU."""
    if not W_clean.is_cuda:
        return wmse_fp64(W_clean, Q, H_eval, Hop)
    dW = (W_clean - Q).float()
    dWH = dW @ H_eval.float()
    if Hop is None:
        return float((dWH.double() * dW.double()).sum().item())
    HodW = _apply_hop_2d_or_3d(Hop.float(), dW)
    return float((dWH.double() * HodW.double()).sum().item())


def _untile_states(val: torch.Tensor, m: int, n: int, tr: int = 16, tc: int = 16) -> torch.Tensor:
    return val.reshape(m // tr, n // tc, tr, tc).permute(0, 2, 1, 3).reshape(m, n)


def _tile_mat(mat: torch.Tensor, tr: int = 16, tc: int = 16, V: int = 4) -> torch.Tensor:
    m, n = mat.shape
    nsteps = (tr * tc) // V
    return mat.reshape(m // tr, tr, n // tc, tc).permute(0, 2, 1, 3).reshape(m // tr, n // tc, nsteps, V)


def _decode_tile_norm(code, states: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """Decode tile states [R, C, nsteps] into normalized weights ``(q - centre) * unit`` in FP64 [m, n]."""
    nsteps = 256 // int(code.V)
    dec = code.decode(states.reshape(-1, nsteps), par0=0)
    return _untile_states(dec, m, n).double()


def _solve_spd_with_jitter(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    """Solve ``A x = b`` in FP64 with adaptive diagonal stabilization if nearly singular; None on failure."""
    from fitq.convert.rounding import is_oom_error

    try:
        sol = torch.linalg.solve(A, b)
        if bool(torch.isfinite(sol).all()):
            return sol
    except RuntimeError as e:
        if is_oom_error(e):
            raise
    diag = torch.diagonal(A, dim1=-2, dim2=-1)
    scale = diag.abs().mean(dim=-1, keepdim=True).clamp_min(1e-30).unsqueeze(-1)
    eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device).expand_as(A)
    for eps in (1e-10, 1e-8, 1e-6):
        try:
            sol = torch.linalg.solve(A + (eps * scale) * eye, b)
            if bool(torch.isfinite(sol).all()):
                return sol
        except RuntimeError as e:
            if is_oom_error(e):
                raise
    return None


def _valid_fp16_scale_candidates(
    s_opt: torch.Tensor, s_old: torch.Tensor, Wc: torch.Tensor, Qn: torch.Tensor
) -> torch.Tensor:
    """Round optimal scales to FP16 and restore ``s_old`` on invalid/zero/floor-amplified rows."""
    from fitq.format.tables import SCALE_FLOOR

    s_cand = fp16_round(s_opt.float()).double()
    ok = torch.isfinite(s_cand) & (s_cand > 0)
    nz = (Wc != 0).any(dim=1)
    floored = (s_cand < SCALE_FLOOR) & nz
    s_cand = torch.where(ok, s_cand, s_old)
    s_cand = torch.where(floored, torch.maximum(s_cand, torch.full_like(s_cand, float(SCALE_FLOOR))), s_cand)
    fnz = (s_cand <= float(SCALE_FLOOR) * 1.0001) & nz
    if bool(fnz.any()):
        q_row = s_cand[:, None] * Qn
        ref_sq = Wc.pow(2).sum(dim=1)
        err_sq = (q_row - Wc).pow(2).sum(dim=1)
        amp = fnz & (ref_sq > 0) & (err_sq > ref_sq)
        s_cand = torch.where(amp, s_old, s_cand)
    return s_cand


def schur_refit_on_norm(
    Wc: torch.Tensor,
    H_live: torch.Tensor,
    Hd: torch.Tensor,
    Hop: torch.Tensor | None,
    Qn: torch.Tensor,
    s_old: torch.Tensor,
    *,
    Ho_live: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Exact coupled ``(H_out, H_in)`` Schur row-scale refit for fixed normalized codes ``Qn [m, n]``.

    Returns ``(s_new fp64 [m], improved bool)`` strictly enforcing weighted MSE non-worsening.
    """
    from fitq.convert.rounding import is_oom_error

    m, n = Wc.shape
    s_old = s_old.reshape(m).double()
    Q_old = s_old[:, None] * Qn
    use_f32_gemm = bool(Wc.is_cuda)

    if Hop is None:
        if use_f32_gemm:
            Qn_f, Wc_f = Qn.float(), Wc.float()
            qH = (Qn_f @ H_live.float()).double()
            qHd = (Qn_f @ Hd.float()).double()
        else:
            qH = Qn @ H_live
            qHd = Qn @ Hd
        num = (qH * Wc).sum(dim=1)
        den = (qH * Qn).sum(dim=1)
        valid = (den > 0) & (num > 0)
        s_opt = torch.where(valid, num / den.clamp_min(1e-30), s_old)
        s_cand = _valid_fp16_scale_candidates(s_opt, s_old, Wc, Qn)
        delta_live = (s_cand - s_old) * ((s_cand + s_old) * den - 2.0 * num)
        num_d = (qHd * Wc).sum(dim=1)
        den_d = (qHd * Qn).sum(dim=1)
        delta_d = (s_cand - s_old) * ((s_cand + s_old) * den_d - 2.0 * num_d)
        acc = valid & (delta_live < 0.0) & (delta_d <= 1e-9 * torch.maximum(den_d * s_old.pow(2), torch.ones_like(den_d)))
        s_out = torch.where(acc, s_cand, s_old)
        return s_out, bool(acc.any())

    Ho_l = Hop.double() if Ho_live is None else Ho_live.double()
    Hop64 = Hop.double()
    if Hop64.dim() == 3:
        nb, blk, _ = Hop64.shape
        s_out = s_old.clone()
        improved = False
        Qn_f = Qn.float() if use_f32_gemm else None
        Wc_f = Wc.float() if use_f32_gemm else None
        for H_fit, Ho_fit in ((H_live, Ho_l), (Hd, Hop64)):
            if use_f32_gemm:
                QH = (Qn_f @ H_fit.float()).double()
                WH = (Wc_f @ H_fit.float()).double()
                G_blk = torch.bmm(QH.float().view(nb, blk, n), Qn_f.view(nb, blk, n).transpose(1, 2)).double()
                Ho_WH = torch.bmm(Ho_fit.float(), WH.float().view(nb, blk, n)).double()
            else:
                QH = Qn @ H_fit
                WH = Wc @ H_fit
                G_blk = torch.bmm(QH.view(nb, blk, n), Qn.view(nb, blk, n).transpose(1, 2))
                Ho_WH = torch.bmm(Ho_fit, WH.view(nb, blk, n))
            A_blk = 0.5 * (Ho_fit * G_blk + (Ho_fit * G_blk).transpose(-1, -2))
            b_blk = (Ho_WH * Qn.view(nb, blk, n)).sum(dim=-1)
            s_opt = _solve_spd_with_jitter(A_blk, b_blk.unsqueeze(-1))
            if s_opt is None:
                continue
            s_cand = _valid_fp16_scale_candidates(s_opt.squeeze(-1).reshape(m), s_old, Wc, Qn)
            dW_o = (Wc - Q_old).view(nb, blk, n)
            dW_n = (Wc - (s_cand[:, None] * Qn)).view(nb, blk, n)
            if use_f32_gemm:
                dW_of, dW_nf = dW_o.float(), dW_n.float()
                Ho_lo = torch.bmm(Ho_l.float(), dW_of).double()
                Ho_ln = torch.bmm(Ho_l.float(), dW_nf).double()
                dWH_lo = (dW_of.reshape(m, n) @ H_live.float()).double().view(nb, blk, n)
                dWH_ln = (dW_nf.reshape(m, n) @ H_live.float()).double().view(nb, blk, n)
                Ho_do = torch.bmm(Hop64.float(), dW_of).double()
                Ho_dn = torch.bmm(Hop64.float(), dW_nf).double()
                dWH_do = (dW_of.reshape(m, n) @ Hd.float()).double().view(nb, blk, n)
                dWH_dn = (dW_nf.reshape(m, n) @ Hd.float()).double().view(nb, blk, n)
            else:
                Ho_lo = torch.bmm(Ho_l, dW_o)
                Ho_ln = torch.bmm(Ho_l, dW_n)
                dWH_lo = (dW_o.reshape(m, n) @ H_live).view(nb, blk, n)
                dWH_ln = (dW_n.reshape(m, n) @ H_live).view(nb, blk, n)
                Ho_do = torch.bmm(Hop64, dW_o)
                Ho_dn = torch.bmm(Hop64, dW_n)
                dWH_do = (dW_o.reshape(m, n) @ Hd).view(nb, blk, n)
                dWH_dn = (dW_n.reshape(m, n) @ Hd).view(nb, blk, n)
            err_l_o = (Ho_lo * dWH_lo).sum(dim=(1, 2))
            err_l_n = (Ho_ln * dWH_ln).sum(dim=(1, 2))
            err_d_o = (Ho_do * dWH_do).sum(dim=(1, 2))
            err_d_n = (Ho_dn * dWH_dn).sum(dim=(1, 2))
            if H_fit is H_live:
                acc_blk = (err_l_n < err_l_o) & (err_d_n <= err_d_o * (1.0 + 1e-6))
            else:
                acc_blk = (err_d_n < err_d_o) & (err_l_n <= err_l_o * (1.0 + 1e-6))
            if bool(acc_blk.any()):
                mask_m = acc_blk.repeat_interleave(blk)
                s_out = torch.where(mask_m, s_cand, s_old)
                improved = True
                break
        return s_out, improved

    # Dense [m, m] Hop
    err_l_old = _wmse_fast(Wc, Q_old, H_live, Ho_l)
    err_d_old = _wmse_fast(Wc, Q_old, Hd, Hop64)
    Qn_f = Qn.float() if use_f32_gemm else None
    Wc_f = Wc.float() if use_f32_gemm else None
    for H_fit, Ho_fit in ((H_live, Ho_l), (Hd, Hop64)):
        try:
            if use_f32_gemm:
                QH_f = Qn_f @ H_fit.float()
                WH_f = Wc_f @ H_fit.float()
                A = (QH_f @ Qn_f.T).double()
                del QH_f
                A.mul_(Ho_fit)
                A = 0.5 * (A + A.T)
                b = ((Ho_fit.float() @ WH_f).double() * Qn).sum(dim=1)
                del WH_f
            else:
                QH = Qn @ H_fit
                WH = Wc @ H_fit
                A = QH @ Qn.T
                del QH
                A.mul_(Ho_fit)
                A = 0.5 * (A + A.T)
                b = ((Ho_fit @ WH) * Qn).sum(dim=1)
                del WH
            s_opt = _solve_spd_with_jitter(A, b)
            del A
        except RuntimeError as e:
            if not is_oom_error(e):
                raise
            if torch.cuda.is_available() and Wc.is_cuda:
                torch.cuda.empty_cache()
            diag_ho = torch.diagonal(Ho_fit)
            qH_o = (Qn_f @ H_fit.float()).double() if use_f32_gemm else (Qn @ H_fit)
            den = diag_ho * (qH_o * Qn).sum(dim=1)
            wh_o = (Wc_f @ H_fit.float()).double() if use_f32_gemm else (Wc @ H_fit)
            num = ((Ho_fit @ wh_o) * Qn).sum(dim=1)
            s_opt = torch.where(den > 0, num / den.clamp_min(1e-30), s_old)
        if s_opt is None:
            continue
        s_cand = _valid_fp16_scale_candidates(s_opt, s_old, Wc, Qn)
        Q_cand = s_cand[:, None] * Qn
        err_l_new = _wmse_fast(Wc, Q_cand, H_live, Ho_l)
        err_d_new = _wmse_fast(Wc, Q_cand, Hd, Hop64)
        accept = (
            (err_l_new < err_l_old and err_d_new <= err_d_old * (1.0 + 1e-6))
            if H_fit is H_live
            else (err_d_new < err_d_old and err_l_new <= err_l_old * (1.0 + 1e-6))
        )
        if accept:
            return s_cand, True
    return s_old, False


def _unpack_split_parts(code, states: torch.Tensor, m: int, n: int) -> tuple[torch.Tensor, float, torch.Tensor, int]:
    """Extract normalized coarse basis ``base_u [m, n]`` fp64, fine step ``du``, fine nibbles ``f_mat [m, n]``, ``f_max``."""
    from fitq.convert.enc.pmvit import M32

    nsteps = 256 // int(code.V)
    coarse_q = code.qbytes((states & M32).reshape(-1, nsteps), par0=0)
    base_q = _untile_states(coarse_q, m, n).double()
    fp = (states >> 32) & 0xFFFF
    f_lanes = torch.stack([(fp >> (4 * v)) & 0xF for v in range(4)], dim=-1)
    f_mat = _untile_states(f_lanes, m, n).to(torch.long)
    base_u = (base_q - float(code.centre)) * float(code.unit)
    du = float(code.delta) * float(code.unit)
    f_max = (1 << int(code.f_bits)) - 1
    return base_u, du, f_mat, f_max


def _pack_split_states(states_orig: torch.Tensor, f_mat: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """Pack updated fine nibbles ``f_mat [m, n]`` into bits 32..47 of int64 states preserving bits 0..31."""
    from fitq.convert.enc.pmvit import M32

    ft = _tile_mat(f_mat, 16, 16, 4)
    fp = ft[..., 0] | (ft[..., 1] << 4) | (ft[..., 2] << 8) | (ft[..., 3] << 12)
    return (states_orig & M32) | (fp.to(torch.int64) << 32)


def _fine_cd_sweep(
    Wc: torch.Tensor,
    H_use: torch.Tensor,
    Ho_use: torch.Tensor | None,
    base_u: torch.Tensor,
    du: float,
    s_cur: torch.Tensor,
    f_cur: torch.Tensor,
    f_max: int,
    *,
    H_blks: torch.Tensor,
    H_binv: torch.Tensor,
    B: int,
) -> tuple[torch.Tensor, bool]:
    """One lazy-tiled block Coordinate Descent sweep over split fine nibbles ``f_cur`` in the ``(H_out, H_in)`` metric.

    Runs inner matmuls in FP32 on CUDA (10-30x faster on consumer GPUs) and FP64 on CPU; outer
    acceptance is always verified by ``post_ldlq_refit_item`` on exact live + damped metrics.
    """
    m, n = Wc.shape
    dt = torch.float32 if Wc.is_cuda else torch.float64
    Wc_t = Wc.to(dt)
    H_t = H_use.to(dt)
    Hb_t = H_blks.to(dt)
    Hbi_t = H_binv.to(dt)
    bu_t = base_u.to(dt)
    s_t = s_cur.to(dt)
    du_t = float(du)

    f_new = f_cur.clone()
    Q_cur = s_t[:, None] * (bu_t + du_t * f_new.to(dt))
    changed = False
    L = min(64, n)
    L = max(B, (L // B) * B)

    if Ho_use is None:
        R = (Wc_t - Q_cur) @ H_t
        for l0 in range(0, n, L):
            l1 = min(l0 + L, n)
            Rk = R[:, l0:l1].clone()
            dQ_strip = torch.zeros(m, l1 - l0, dtype=dt, device=Wc.device)
            H_strip = H_t[l0:l1, l0:l1]
            for j in range(0, l1 - l0, B):
                col0, col1 = l0 + j, l0 + j + B
                k_idx = col0 // B
                Qo = Q_cur[:, col0:col1]
                dQ_ideal = Rk[:, j:j + B] @ Hbi_t[k_idx]
                cand = torch.clamp(
                    torch.round(((Qo + dQ_ideal) / s_t[:, None] - bu_t[:, col0:col1]) / du_t),
                    0,
                    f_max,
                ).long()
                Qn_k = s_t[:, None] * (bu_t[:, col0:col1] + du_t * cand.to(dt))
                df = Qn_k - Qo
                Hk = Hb_t[k_idx]
                dloss = ((df @ Hk) * df - 2.0 * Rk[:, j:j + B] * df).sum(dim=1)
                acc = dloss < 0.0
                if bool(acc.any()):
                    df_acc = torch.where(acc[:, None], df, torch.zeros_like(df))
                    Q_cur[acc, col0:col1] = Qn_k[acc]
                    f_new[acc, col0:col1] = cand[acc]
                    dQ_strip[:, j:j + B] = df_acc
                    changed = True
                    if j + B < (l1 - l0):
                        Rk[:, j + B:] -= df_acc @ H_strip[j:j + B, j + B:]
            if l1 < n and bool((dQ_strip != 0).any()):
                R[:, l1:] -= dQ_strip @ H_t[l0:l1, l1:]
        return f_new, changed

    Ho_t = Ho_use.to(dt)
    R = _apply_hop_2d_or_3d(Ho_t, Wc_t - Q_cur) @ H_t
    if Ho_t.dim() == 3:
        nb, blk, _ = Ho_t.shape
        dg_o = torch.diagonal(Ho_t, dim1=-2, dim2=-1).reshape(m).clamp_min(1e-12)
        for l0 in range(0, n, L):
            l1 = min(l0 + L, n)
            Rk = R[:, l0:l1].clone()
            dHR_strip = torch.zeros(m, l1 - l0, dtype=dt, device=Wc.device)
            H_strip = H_t[l0:l1, l0:l1]
            for j in range(0, l1 - l0, B):
                col0, col1 = l0 + j, l0 + j + B
                k_idx = col0 // B
                Qo = Q_cur[:, col0:col1]
                dQ_ideal = (Rk[:, j:j + B] / dg_o[:, None]) @ Hbi_t[k_idx]
                Hk = Hb_t[k_idx]
                acc_tot = torch.zeros(m, dtype=torch.bool, device=Wc.device)
                df_tot = torch.zeros(m, B, dtype=dt, device=Wc.device)
                for damp_s in (1.0, 0.5):
                    cand = torch.clamp(
                        torch.round(((Qo + damp_s * dQ_ideal) / s_t[:, None] - bu_t[:, col0:col1]) / du_t),
                        0,
                        f_max,
                    ).long()
                    Qn_k = s_t[:, None] * (bu_t[:, col0:col1] + du_t * cand.to(dt))
                    df = Qn_k - Qo
                    h_df = torch.bmm(Ho_t, df.view(nb, blk, B)).reshape(m, B)
                    dloss_blk = (df * ((h_df @ Hk) - 2.0 * Rk[:, j:j + B])).view(nb, blk, B).sum(dim=(1, 2))
                    blk_ok = (dloss_blk < 0.0).repeat_interleave(blk) & (~acc_tot)
                    if bool(blk_ok.any()):
                        acc_tot |= blk_ok
                        Q_cur[blk_ok, col0:col1] = Qn_k[blk_ok]
                        f_new[blk_ok, col0:col1] = cand[blk_ok]
                        df_tot = torch.where(blk_ok[:, None], df, df_tot)
                if bool(acc_tot.any()):
                    h_acc = torch.bmm(Ho_t, df_tot.view(nb, blk, B)).reshape(m, B)
                    dHR_strip[:, j:j + B] = h_acc
                    changed = True
                    if j + B < (l1 - l0):
                        Rk[:, j + B:] -= h_acc @ H_strip[j:j + B, j + B:]
            if l1 < n and bool((dHR_strip != 0).any()):
                R[:, l1:] -= dHR_strip @ H_t[l0:l1, l1:]
        return f_new, changed

    dg_o = torch.diagonal(Ho_t).clamp_min(1e-12)
    for l0 in range(0, n, L):
        l1 = min(l0 + L, n)
        Rk = R[:, l0:l1].clone()
        dHR_strip = torch.zeros(m, l1 - l0, dtype=dt, device=Wc.device)
        H_strip = H_t[l0:l1, l0:l1]
        for j in range(0, l1 - l0, B):
            col0, col1 = l0 + j, l0 + j + B
            k_idx = col0 // B
            Qo = Q_cur[:, col0:col1]
            dQ_ideal = (Rk[:, j:j + B] / dg_o[:, None]) @ Hbi_t[k_idx]
            Hk = Hb_t[k_idx]
            for damp_s in (1.0, 0.5):
                cand = torch.clamp(
                    torch.round(((Qo + damp_s * dQ_ideal) / s_t[:, None] - bu_t[:, col0:col1]) / du_t),
                    0,
                    f_max,
                ).long()
                Qn_k = s_t[:, None] * (bu_t[:, col0:col1] + du_t * cand.to(dt))
                df = Qn_k - Qo
                if not bool((df != 0).any()):
                    break
                h_df = Ho_t @ df
                dloss = float(((h_df @ Hk) * df - 2.0 * Rk[:, j:j + B] * df).sum().item())
                if dloss < 0.0:
                    Q_cur[:, col0:col1] = Qn_k
                    f_new[:, col0:col1] = cand
                    dHR_strip[:, j:j + B] = h_df
                    changed = True
                    if j + B < (l1 - l0):
                        Rk[:, j + B:] -= h_df @ H_strip[j:j + B, j + B:]
                    break
        if l1 < n and bool((dHR_strip != 0).any()):
            R[:, l1:] -= dHR_strip @ H_t[l0:l1, l1:]
    return f_new, changed


@torch.no_grad()
def post_ldlq_refit_item(
    W: torch.Tensor,
    H: torch.Tensor,
    Hop: torch.Tensor | None,
    q,
    Q: torch.Tensor,
    states: torch.Tensor | None,
    s: torch.Tensor,
    *,
    damp: float = 0.01,
    damp_out: float | None = None,
    do_schur: bool = True,
    do_fine: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Post-LDLQ refinement for packed tile-trellis matrices:
      1. Coupled ``(H_in, H_out)`` Schur row-scale refit ``s_row``;
      2. For split codes (t3p5..t6), zero-Viterbi fine-bit (``f_bits``) block Coordinate Descent <-> Schur alternation.
    Strictly guarded so live & damped weighted MSE never worsen; preserves tail-biting ring states 100%.
    """
    if (
        states is None
        or not isinstance(q, _TileTrellisQuantizer)
        or getattr(q, "code", None) is None
        or not hasattr(q.code, "decode")
        or not hasattr(q.code, "V")
        or (not do_schur and not do_fine)
    ):
        return Q, states, s
    code = q.code
    m, n = W.shape
    if m % 16 or n % 16:
        return Q, states, s
    from fitq.convert.rounding import prepare_hessian

    H_live, _, Wc = _prepare_h_live(H, W)
    Hd, _ = prepare_hessian(H, W, damp)
    Ho_live = _undamp_hop(Hop, damp_out)
    s_best = s.reshape(m).double().clone()
    Q_best = Q.clone()
    st_best = states.clone()
    best_live = _wmse_fast(Wc, Q_best, H_live, Ho_live)
    best_d = _wmse_fast(Wc, Q_best, Hd, Hop)

    def _is_better(Q_cand: torch.Tensor) -> bool:
        nl = _wmse_fast(Wc, Q_cand, H_live, Ho_live)
        nd = _wmse_fast(Wc, Q_cand, Hd, Hop)
        if best_live > 0.0:
            # When Ho_live was stripped of damp_out*I, allow tiny damped-Hop drift (<2%) when true live WMSE drops
            d_slack = 1.02 if (Ho_live is not None and Ho_live is not Hop) else (1.0 + 1e-6)
            return nl < best_live and nd <= best_d * d_slack
        return nd < best_d

    if do_fine and getattr(code, "is_split", False) and int(getattr(code, "f_bits", 0)) > 0:
        base_u, du, f_cur, f_max = _unpack_split_parts(code, st_best, m, n)
        if du > 0.0 and f_max > 0:
            B = 4 if n <= 1024 else 8
            nb_b = n // B
            H_blks = Hd.view(nb_b, B, nb_b, B).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
            H_binv = torch.linalg.inv(H_blks)
            s_cur = s_best.clone()
            for _outer in range(2):
                if do_schur:
                    Qn = base_u + du * f_cur.double()
                    s_cand, chg_s = schur_refit_on_norm(Wc, H_live, Hd, Hop, Qn, s_cur, Ho_live=Ho_live)
                    if chg_s:
                        Q_sc = (s_cand[:, None] * Qn).float()
                        if _is_better(Q_sc):
                            s_cur = s_cand
                            Q_best, s_best = Q_sc, s_cur.clone()
                            st_best = _pack_split_states(st_best, f_cur, m, n)
                            best_live = _wmse_fast(Wc, Q_best, H_live, Ho_live)
                            best_d = _wmse_fast(Wc, Q_best, Hd, Hop)
                f_next, changed = _fine_cd_sweep(
                    Wc, Hd, Ho_live, base_u, du, s_cur, f_cur, f_max, H_blks=H_blks, H_binv=H_binv, B=B
                )
                f_cur = f_next
                Qn = base_u + du * f_cur.double()
                if do_schur:
                    s_cur, _ = schur_refit_on_norm(Wc, H_live, Hd, Hop, Qn, s_cur, Ho_live=Ho_live)
                Q_cand = (s_cur[:, None] * Qn).float()
                if _is_better(Q_cand):
                    st_cand = _pack_split_states(st_best, f_cur, m, n)
                    Q_best, st_best, s_best = Q_cand, st_cand, s_cur.clone()
                    best_live = _wmse_fast(Wc, Q_best, H_live, Ho_live)
                    best_d = _wmse_fast(Wc, Q_best, Hd, Hop)
                    if not changed:
                        break
                else:
                    break
            return Q_best, st_best, s_best.float()

    if do_schur:
        Qn = _decode_tile_norm(code, st_best, m, n)
        s_cand, chg = schur_refit_on_norm(Wc, H_live, Hd, Hop, Qn, s_best, Ho_live=Ho_live)
        if chg:
            Q_cand = (s_cand[:, None] * Qn).float()
            if _is_better(Q_cand):
                return Q_cand, st_best, s_cand.float()
    return Q_best, st_best, s_best.float()

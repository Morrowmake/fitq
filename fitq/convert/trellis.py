# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tail-biting bitshift-trellis codes on 16 x 16 tiles: the tile quantiser shared by every packed code (the pm codes of
enc/pmvit.py plug into it).

A row whose fp16 RMS scale is 0 or not finite is a hard error naming the tensor; the encoder's states of every tile are
kept (`last_states`) so the file writer stores the exact searched path.

Trellis: state s in [0, 2^L); each step shifts in kS bits, s' = ((s << kS) | c) mod 2^L; a 16 x 16 tile, flattened
row-major, is n = 256 / V steps of V weights; tail-biting (QTIP Alg. 4): pass 1 on the sequence rolled by
n/2 fixes the overlap group, pass 2 constrains start = end to it.
"""
from __future__ import annotations

from collections import deque
import math
import os

import torch

from fitq.convert.runtime.clock import packing_timer
from fitq.convert.quantizers import BitCount, Quantizer, fp16_round


def _row_rms_fp64(Wg: torch.Tensor, *, max_temp_bytes: int = 16 << 20) -> torch.Tensor:
    """Compute ``Wg.double().pow(2).mean(1, keepdim=True).sqrt().float()`` in bounded row chunks.

    Caps peak temporary FP64 VRAM at ``<= max_temp_bytes`` (16 MiB default, < 30 MiB) instead of
    materializing a full FP64 copy of batched ``Wg``, while remaining 0-bit exact to the unchunked
    expression (each row reduces independently along dim=1).
    """
    m, n = int(Wg.shape[0]), int(Wg.shape[1])
    if m == 0:
        return torch.empty((0, 1), dtype=torch.float32, device=Wg.device)
    chunk = max(1, min(m, int(max_temp_bytes) // max(1, n * 8)))
    if chunk >= m:
        w64 = Wg.double()
        return w64.pow_(2).mean(1, keepdim=True).sqrt().float()
    out = torch.empty((m, 1), dtype=torch.float32, device=Wg.device)
    for r0 in range(0, m, chunk):
        r1 = min(m, r0 + chunk)
        w64 = Wg[r0:r1].double()
        out[r0:r1] = w64.pow_(2).mean(1, keepdim=True).sqrt().float()
        del w64
    return out


def energy_preserve_srow_mode() -> str:
    """Default-ON energy-preserving row-scale mode: ``'h'`` (activation-weighted, default), ``'frob'``, or ``'off'``."""
    v = os.environ.get("FITQ_ENERGY_PRESERVE_SROW", "h").strip().lower()
    if v in ("0", "false", "no", "off"):
        return "off"
    if v in ("frob", "frobenius", "plain"):
        return "frob"
    if v in ("", "1", "true", "yes", "on", "h", "hessian"):
        return "h"
    return "off"


def energy_preserve_srow_enabled() -> bool:
    """True when ``FITQ_ENERGY_PRESERVE_SROW`` enables activation-weighted (``1``/``h``) or plain (``frob``) rescaling."""
    return energy_preserve_srow_mode() != "off"


def _row_sq_sum_fp64(X: torch.Tensor, *, max_temp_bytes: int = 16 << 20) -> torch.Tensor:
    """Per-row FP64 squared L2 norm ``[M]`` on CPU in bounded temporary VRAM (0-bit batch/chunk invariant)."""
    m, n = int(X.shape[0]), int(X.shape[1])
    if m == 0:
        return torch.empty((0,), dtype=torch.float64)
    chunk = max(1, min(m, int(max_temp_bytes) // max(1, n * 8)))
    if chunk >= m:
        return X.double().pow_(2).sum(dim=1).cpu()
    out = torch.empty((m,), dtype=torch.float64)
    for r0 in range(0, m, chunk):
        r1 = min(m, r0 + chunk)
        out[r0:r1] = X[r0:r1].double().pow_(2).sum(dim=1).cpu()
    return out


def _row_h_energy_fp64(
    X: torch.Tensor,
    H32: torch.Tensor,
    *,
    max_temp_bytes: int = 16 << 20,
) -> torch.Tensor:
    """Per-row FP64 activation-weighted output energy ``<(X H)_i, X_i>`` on CPU (0-bit row-shard invariant)."""
    from fitq.convert.dense_row_shard import ROW_GEMM_CHUNK, mm_row_invariant

    m, n = int(X.shape[0]), int(X.shape[1])
    if m == 0:
        return torch.empty((0,), dtype=torch.float64)
    raw_chunk = max(1, int(max_temp_bytes) // max(1, n * 16))
    chunk = max(ROW_GEMM_CHUNK, (raw_chunk // ROW_GEMM_CHUNK) * ROW_GEMM_CHUNK)
    out = torch.empty((m,), dtype=torch.float64)
    for r0 in range(0, m, chunk):
        r1 = min(m, r0 + chunk)
        x32 = X[r0:r1].to(device=H32.device, dtype=torch.float32)
        xh32 = mm_row_invariant(x32, H32)
        out[r0:r1] = (xh32.double() * x32.double()).sum(dim=1).cpu()
    return out


@torch.no_grad()
def apply_energy_preserving_srow(
    W: torch.Tensor,
    Q: torch.Tensor,
    s: torch.Tensor,
    *,
    H: torch.Tensor | None = None,
    h_is_sym: bool = False,
    mode: str | None = None,
    block_rows: int | None = None,
    max_gamma: float = 1.50,
    f32_min: float = 1.1754944e-38,
    max_temp_bytes: int = 16 << 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale FP32 row scales by ``gamma = clamp(sqrt(E_W / E_Q), 1.0, max_gamma)`` to undo least-squares shrink.

    In default activation-weighted mode (``mode='h'`` with ``H`` supplied), uses exact input-Hessian output
    energy ``E_M = tr(M H M^T)`` so anisotropic dense/attention and high-bit matrices never overshoot active
    directions while low-bit matrices restore ``E[||Q x||^2] == E[||W x||^2]``. When ``block_rows`` is set
    (3D block-diagonal ``H_out``), computes ``gamma`` per ``block_rows`` block for 0-bit row-shard invariance.
    """
    m = int(W.shape[0])
    n = int(W.shape[1]) if W.ndim >= 2 else 0
    if m == 0 or n == 0:
        return Q, s
    eff_mode = energy_preserve_srow_mode() if mode is None else str(mode).strip().lower()
    if eff_mode == "h" and H is not None:
        H32 = H.to(device=Q.device, dtype=torch.float32)
        if not h_is_sym:
            H32 = (H32 + H32.T).mul_(0.5)
        w_rsq = _row_h_energy_fp64(W, H32, max_temp_bytes=max_temp_bytes)
        q_rsq = _row_h_energy_fp64(Q, H32, max_temp_bytes=max_temp_bytes)
    else:
        w_rsq = _row_sq_sum_fp64(W, max_temp_bytes=max_temp_bytes)
        q_rsq = _row_sq_sum_fp64(Q, max_temp_bytes=max_temp_bytes)
    if block_rows is not None and int(block_rows) > 0 and m % int(block_rows) == 0:
        bs = int(block_rows)
        nb = m // bs
        w_blk = w_rsq.reshape(nb, bs).sum(dim=1)
        q_blk = q_rsq.reshape(nb, bs).sum(dim=1)
        gammas = torch.ones((nb,), dtype=torch.float64)
        for bi in range(nb):
            ws, qs = float(w_blk[bi].item()), float(q_blk[bi].item())
            if math.isfinite(ws) and math.isfinite(qs) and ws > 0.0 and qs > 0.0:
                g = math.sqrt(ws / qs)
                if math.isfinite(g) and g > 1.0:
                    gammas[bi] = min(float(max_gamma), g)
        if not bool((gammas > 1.0).any()):
            return Q, s
        gamma_row = gammas.repeat_interleave(bs).to(device=Q.device, dtype=torch.float64)
    else:
        ws = float(w_rsq.sum().item())
        qs = float(q_rsq.sum().item())
        if not (math.isfinite(ws) and math.isfinite(qs) and ws > 0.0 and qs > 0.0):
            return Q, s
        g = math.sqrt(ws / qs)
        if not math.isfinite(g) or g <= 1.0:
            return Q, s
        gamma_row = torch.full((m,), min(float(max_gamma), g), device=Q.device, dtype=torch.float64)

    s_flat = s.reshape(m).to(device=Q.device, dtype=torch.float32)
    s_old64 = s_flat.double()
    s_cand32 = (s_old64 * gamma_row).float()
    valid = (
        (gamma_row > 1.0)
        & (s_old64 > 0.0)
        & torch.isfinite(s_cand32)
        & (s_cand32 >= float(f32_min))
    )
    if not bool(valid.any()):
        return Q, s
    s_new = torch.where(valid, s_cand32, s_flat)
    gamma_eff = torch.where(
        valid,
        s_new.double() / s_old64.clamp_min(1e-30),
        torch.ones_like(s_old64),
    )
    chunk = max(1, min(m, int(max_temp_bytes) // max(1, n * 8)))
    if chunk >= m:
        Q_out = torch.where(valid[:, None], (Q.double() * gamma_eff[:, None]).float(), Q.float()).contiguous()
    else:
        Q_out = torch.empty((m, n), dtype=torch.float32, device=Q.device)
        for r0 in range(0, m, chunk):
            r1 = min(m, r0 + chunk)
            q_sl = Q[r0:r1]
            q_sc = (q_sl.double() * gamma_eff[r0:r1, None]).float()
            Q_out[r0:r1] = torch.where(valid[r0:r1, None], q_sc, q_sl.float())
    return Q_out, s_new.reshape(s.shape).contiguous()


def _compute_amp_fp64(Wb: torch.Tensor, q_out: torch.Tensor, fnz: torch.Tensor) -> torch.Tensor:
    """Exact FP64 scale-floor amplification check evaluated ONLY on rows where ``fnz`` is True."""
    amp = torch.zeros_like(fnz)
    idx = fnz.reshape(-1).nonzero(as_tuple=False).reshape(-1)
    if idx.numel() == 0:
        return amp
    w64 = Wb.index_select(0, idx).double()
    q64 = q_out.index_select(0, idx).double()
    ref_sq = w64.pow(2).sum(dim=1)
    err_sq = (q64 - w64).pow(2).sum(dim=1)
    amp.reshape(-1)[idx] = (ref_sq > 0) & (err_sq > ref_sq)
    return amp


class AsyncAmpGuard:
    """Zero-FP64, zero-stall scale-floor amplification guard for two-sided lockstep wavefronts.

    Tracks a single GPU boolean ``ever_gpu`` OR-ed across every ``fit_group`` call. On CUDA, copies that
    1-byte scalar asynchronously to a tiny pinned host ring and polls completed events non-blockingly
    (``event.query()``): when no row is floored (the 99.9999% normal case), zero FP64 casts, zero FP64
    reductions, and zero host-sync bubbles occur. When a floored non-zero row is present, evaluates the
    exact FP64 amplification check and records it into the deferred status context before flush.
    """

    def __init__(self, ctx, device: torch.device, max_pending: int = 4):
        self.ctx = ctx
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.max_pending = max(1, int(max_pending))
        self.ever_gpu: torch.Tensor | None = None
        self.confirmed_floored: bool = False
        self._fits_done: bool = False
        self._all_fits_clean: bool = False
        self._pending: deque = deque()
        if self.is_cuda:
            self._ring_flags = torch.zeros(self.max_pending + 2, dtype=torch.bool, pin_memory=True)
            self._ring_events = [torch.cuda.Event(enable_timing=False) for _ in range(self.max_pending + 2)]
            self._ring_pos = 0
        else:
            self._ring_flags = None
            self._ring_events = None
            self._ring_pos = 0

    def record_fit(self, floored_nz: torch.Tensor) -> None:
        if self.confirmed_floored:
            return
        any_f = floored_nz.any()
        self.ever_gpu = any_f if self.ever_gpu is None else (self.ever_gpu | any_f)

    def mark_fits_done(self) -> None:
        self._fits_done = True
        if self.ever_gpu is None and not self._pending and not self.confirmed_floored:
            self._all_fits_clean = True

    @property
    def all_fits_clean(self) -> bool:
        return self._all_fits_clean

    def _record_entry(self, name_or_segs, Wb: torch.Tensor, q_out: torch.Tensor, fnz: torch.Tensor) -> None:
        amp = _compute_amp_fp64(Wb, q_out, fnz)
        if isinstance(name_or_segs, list):
            self.ctx.record_scale_floor_amp_many(name_or_segs, amp)
        else:
            self.ctx.record_scale_floor_amp(name_or_segs, amp)

    def _poll_ready(self, *, force_oldest: bool = False) -> None:
        while self._pending:
            ev, slot, name_or_segs, Wb, q_out, fnz = self._pending[0]
            if not ev.query():
                if not force_oldest:
                    break
                ev.synchronize()
                force_oldest = False
            self._pending.popleft()
            if self.confirmed_floored or bool(self._ring_flags[slot].item()):
                self.confirmed_floored = True
                self._record_entry(name_or_segs, Wb, q_out, fnz)
        if self._fits_done and not self._pending and not self.confirmed_floored:
            self._all_fits_clean = True

    def check_wavefront(self, name_or_segs, Wb: torch.Tensor, q_out: torch.Tensor, fnz: torch.Tensor) -> None:
        if self._all_fits_clean:
            return
        if not self.is_cuda or not Wb.is_cuda:
            if bool(fnz.any()):
                self.confirmed_floored = True
                self._record_entry(name_or_segs, Wb, q_out, fnz)
            return
        if self.confirmed_floored:
            self._record_entry(name_or_segs, Wb, q_out, fnz)
            return
        self._poll_ready(force_oldest=False)
        if self.confirmed_floored:
            self._record_entry(name_or_segs, Wb, q_out, fnz)
            return
        if self._all_fits_clean:
            return
        flag_gpu = self.ever_gpu if self.ever_gpu is not None else fnz.any()
        while len(self._pending) >= self.max_pending:
            self._poll_ready(force_oldest=True)
            if self.confirmed_floored:
                self._record_entry(name_or_segs, Wb, q_out, fnz)
                return
        slot = self._ring_pos
        self._ring_pos = (self._ring_pos + 1) % len(self._ring_events)
        ev = self._ring_events[slot]
        self._ring_flags[slot : slot + 1].copy_(flag_gpu.reshape(1), non_blocking=True)
        ev.record(torch.cuda.current_stream(self.device))
        self._pending.append((ev, slot, name_or_segs, Wb, q_out, fnz))

    def drain(self) -> None:
        while self._pending:
            self._poll_ready(force_oldest=True)
        if self._fits_done and not self.confirmed_floored:
            self._all_fits_clean = True


class _TileTrellisQuantizer(Quantizer):
    """16 x 16 tiles (row-major flattened, n * V = 256) = one tail-biting trellis sequence each = one lane stream of
    the file; LDLQ block = 16 input columns; fp16 RMS scale per row (one group = the whole row).

    After every quantize() call `last_states` holds the states [ntiles, n] (int64) of the tiles of that call in the
    order of `_tiles` (row-block major), and `s` the row scales used."""

    multi_block = True
    _supports_ldlq_fused = True
    tr = tc = 16
    block_cols = 16
    group = "row"
    row_separable = True

    SROW_REFIT_CLAMP = (0.8, 1.25)

    def __init__(self, tensor_name: str = "?", *, fp32_scales: bool = False, srow_refit: bool = False):
        self.code = None
        self.tensor_name = tensor_name
        self.fp32_scales = bool(fp32_scales)
        self.srow_refit = bool(srow_refit) and self.fp32_scales
        if not self.srow_refit:
            self.refit_row_scales = None
        self.last_states = None
        self.last_diff = None

    def batch_key(self):
        """Canonical value-equality key for lockstep batching across quantizer instances."""
        bk = getattr(self, "_batch_key", None)
        if bk is not None:
            return bk
        code = getattr(self, "code", None)
        if code is not None and all(
            hasattr(code, attr) for attr in ("L", "kS", "V", "mode", "keep", "unit", "centre", "end", "kernel")
        ):
            pm = code
            f2 = getattr(pm, "fitq2", None)
            f2_key = (
                (
                    int(f2["mode_id"]),
                    int(f2["kS_c"]),
                    int(f2["f_bits"]),
                    int(f2["sc"]),
                    int(f2["delta"]),
                    int(f2["max_c"]),
                )
                if isinstance(f2, dict)
                else None
            )
            return (
                "fitq_pm",
                int(pm.L),
                int(pm.kS),
                int(pm.V),
                pm.mode,
                int(pm.keep),
                float(pm.unit),
                float(pm.centre),
                pm.end,
                pm.kernel,
                bool(getattr(self, "fp32_scales", False)),
                int(getattr(pm, "starts", 1)),
                f2_key,
                bool(getattr(self, "srow_refit", False)),
            )
        return (type(self), bool(getattr(self, "fp32_scales", False)), bool(getattr(self, "srow_refit", False)))

    FP32_NORMAL_MIN = 1.1754944e-38

    @torch.no_grad()
    def refit_row_scales(
        self,
        W: torch.Tensor,
        H: torch.Tensor,
        Q: torch.Tensor,
        s_init: torch.Tensor | None = None,
        H_out: torch.Tensor | None = None,
    ):
        """Guarded closed-form FP32 per-row scale refit on fixed trellis codes.

        Computes ``QH = Q32 @ H32`` in strict IEEE FP32 SGEMM (avoiding consumer-GPU 1/64-rate FP64 DGEMM stalls),
        evaluates exact FP64 ``alpha_i = (Q_i^T H_sym W_i) / (Q_i^T H_sym Q_i)`` clamped to ``[0.8, 1.25]``,
        enforces normal non-subnormal FP32 scales, checks exact FP64 factored ``delta_e < 0``, and when ``H_out`` is
        provided guards against increasing the coupled two-sided objective ``tr(H_out (Q - W) H_in (Q - W)^T)``.
        """
        if not (getattr(self, "fp32_scales", False) and getattr(self, "srow_refit", False)):
            return (Q, s_init) if s_init is not None else Q
        s_src = self.s if s_init is None else s_init
        if s_src is None or int(W.shape[0]) == 0:
            return (Q, s_init) if s_init is not None else Q

        dev = Q.device
        M = int(W.shape[0])
        s_old = s_src.reshape(M).to(device=dev, dtype=torch.float32)
        H32 = H.to(device=dev, dtype=torch.float32)
        H32 = (H32 + H32.T).mul_(0.5)
        lo, hi = self.SROW_REFIT_CLAMP
        f32_min = self.FP32_NORMAL_MIN

        row_chunk = 4096 if M > 4096 else M
        sub_chunk = 1024
        Q_in32 = Q.to(device=dev, dtype=torch.float32)
        s_new = torch.empty_like(s_old)
        Q_out = torch.empty_like(Q_in32)
        need_ho = (
            H_out is not None
            and M <= 16384
            and (
                (H_out.ndim == 2 and tuple(H_out.shape) == (M, M))
                or (H_out.ndim == 3 and H_out.shape[1] == H_out.shape[2] and H_out.shape[0] * H_out.shape[1] == M)
            )
        )
        dQH = torch.empty_like(Q_in32) if need_ho else None
        from fitq.convert.dense_row_shard import mm_row_invariant
        from fitq.convert.runtime.build import cuda_fast_ops

        ext = cuda_fast_ops(dev) if dev.type == "cuda" else None
        for r0 in range(0, M, row_chunk):
            r1 = min(r0 + row_chunk, M)
            rc = r1 - r0
            W32 = W[r0:r1].to(device=dev, dtype=torch.float32)
            Q32 = Q_in32[r0:r1]
            QH32 = mm_row_invariant(Q32, H32)
            s_old_c = s_old[r0:r1]
            used_fast = False
            if (
                ext is not None
                and W32.is_contiguous()
                and Q32.is_contiguous()
                and QH32.dtype == torch.float32
                and QH32.is_contiguous()
                and s_old_c.is_contiguous()
                and int(QH32.shape[1]) > 0
            ):
                s_c, q_c, dqh_c, amb = ext.trellis_refit(
                    QH32, W32, Q32, s_old_c, float(lo), float(hi), float(f32_min), bool(need_ho),
                )
                if not amb.item():
                    s_new[r0:r1] = s_c
                    Q_out[r0:r1] = q_c
                    if dQH is not None:
                        dQH[r0:r1] = dqh_c
                    used_fast = True
            if not used_fast:
                if rc <= sub_chunk:
                    QH64 = QH32.double()
                    num = (QH64 * W32.double()).sum(dim=1)
                    den = (QH64 * Q32.double()).sum(dim=1)
                    del QH64
                else:
                    num = torch.empty((rc,), dtype=torch.float64, device=dev)
                    den = torch.empty((rc,), dtype=torch.float64, device=dev)
                    for s0 in range(0, rc, sub_chunk):
                        s1 = min(s0 + sub_chunk, rc)
                        qh64 = QH32[s0:s1].double()
                        num[s0:s1] = (qh64 * W32[s0:s1].double()).sum(dim=1)
                        den[s0:s1] = (qh64 * Q32[s0:s1].double()).sum(dim=1)
                valid = (den > 0.0) & (num > 0.0) & torch.isfinite(num) & torch.isfinite(den)
                alpha_raw = torch.where(valid, num / den.clamp_min(1e-30), torch.ones_like(den))
                alpha_clamped = alpha_raw.clamp(lo, hi)

                s_old64 = s_old_c.double()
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
                s_new[r0:r1] = torch.where(accept, s_cand32, s_old_c)
                if rc <= sub_chunk:
                    Q_scaled = (Q32.double() * alpha_eff64[:, None]).float()
                    Q_out[r0:r1] = torch.where(accept[:, None], Q_scaled, Q32)
                else:
                    for s0 in range(0, rc, sub_chunk):
                        s1 = min(s0 + sub_chunk, rc)
                        q_sc = (Q32[s0:s1].double() * alpha_eff64[s0:s1, None]).float()
                        Q_out[r0 + s0 : r0 + s1] = torch.where(accept[s0:s1, None], q_sc, Q32[s0:s1])
                if dQH is not None:
                    dalpha = (alpha_eff64 - 1.0).float()
                    dQH[r0:r1] = torch.where(accept[:, None], QH32 * dalpha[:, None], torch.zeros_like(QH32))
            del QH32

        if need_ho:
            # Algebraic identity (H_out, H_in symmetric; D_new = D_old + dQ, dQ H = (alpha - 1) * QH):
            #   tr(Ho D_new H D_new^T) - tr(Ho D_old H D_old^T) = <Ho (D_old + D_new), dQ H>
            # Avoids 2 extra (M x N)@(N x N) GEMMs and 1 extra (M x M)@(M x N) GEMM + giant FP64 copies.
            Ho32 = H_out.to(device=dev, dtype=torch.float32)
            Wf = W.to(device=dev, dtype=torch.float32)
            D_sum = Q_in32 - Wf
            D_sum.add_(Q_out).sub_(Wf)
            if Ho32.ndim == 2:
                Ho32 = (Ho32 + Ho32.T).mul_(0.5)
                Ho_Dsum = Ho32 @ D_sum
                del D_sum
                if (
                    ext is not None
                    and Ho_Dsum.dtype == torch.float32
                    and Ho_Dsum.is_contiguous()
                    and dQH is not None
                    and dQH.dtype == torch.float32
                    and dQH.is_contiguous()
                ):
                    d_t, a_t = ext.batch_dot_abs_fp64(Ho_Dsum.unsqueeze(0), dQH.unsqueeze(0))
                    del Ho_Dsum, dQH
                    delta_2s, abs_2s = float(d_t[0].item()), float(a_t[0].item())
                else:
                    acc = torch.zeros((), dtype=torch.float64, device=dev)
                    abs_acc = torch.zeros((), dtype=torch.float64, device=dev)
                    for r0 in range(0, M, sub_chunk):
                        r1 = min(r0 + sub_chunk, M)
                        prod64 = Ho_Dsum[r0:r1].double() * dQH[r0:r1].double()
                        acc.add_(prod64.sum())
                        abs_acc.add_(prod64.abs().sum())
                    del Ho_Dsum, dQH
                    delta_2s, abs_2s = torch.stack([acc, abs_acc]).tolist()
                if delta_2s == delta_2s and abs_2s > 0.0 and abs(delta_2s) <= 1e-5 * abs_2s:
                    # Near-tie safety fallback: evaluate exact separate quadratic forms.
                    D_old = Q_in32 - Wf
                    D_new = Q_out - Wf
                    e_old = float(((Ho32 @ D_old).double() * (D_old @ H32).double()).sum().item())
                    e_new = float(((Ho32 @ D_new).double() * (D_new @ H32).double()).sum().item())
                    keep_refit = bool(e_new < e_old and e_new == e_new)
                else:
                    keep_refit = bool(delta_2s < 0.0 and delta_2s == delta_2s)
                if not keep_refit:
                    s_new = s_old
                    Q_out = Q_in32
            else:
                # 3D block-diagonal H_out [nb_o, bs_o, bs_o]: blocks are decoupled, so guard per block
                # (strictly non-worsening per block AND 0-bit invariant under block row-sharding).
                nb_o, bs_o, _ = Ho32.shape
                Ho32 = (Ho32 + Ho32.mT).mul_(0.5)
                Ho_Dsum = torch.bmm(Ho32, D_sum.reshape(nb_o, bs_o, -1))
                del D_sum
                if (
                    ext is not None
                    and Ho_Dsum.dtype == torch.float32
                    and Ho_Dsum.is_contiguous()
                    and dQH is not None
                    and dQH.dtype == torch.float32
                    and dQH.is_contiguous()
                ):
                    delta_b, abs_b = ext.batch_dot_abs_fp64(Ho_Dsum, dQH.reshape(nb_o, bs_o, -1))
                    del Ho_Dsum, dQH
                else:
                    prod64 = Ho_Dsum.double() * dQH.reshape(nb_o, bs_o, -1).double()
                    delta_b = prod64.sum(dim=(1, 2))
                    abs_b = prod64.abs().sum(dim=(1, 2))
                    del Ho_Dsum, dQH, prod64
                near_tie = (delta_b == delta_b) & (abs_b > 0.0) & (delta_b.abs() <= 1e-5 * abs_b)
                keep_b = (delta_b < 0.0) & (delta_b == delta_b)
                if bool(near_tie.any()):
                    tie_idx = near_tie.nonzero(as_tuple=False).reshape(-1).tolist()
                    for bi in tie_idx:
                        r0_b, r1_b = bi * bs_o, (bi + 1) * bs_o
                        d_old_b = Q_in32[r0_b:r1_b] - Wf[r0_b:r1_b]
                        d_new_b = Q_out[r0_b:r1_b] - Wf[r0_b:r1_b]
                        e_old = float(((Ho32[bi] @ d_old_b).double() * mm_row_invariant(d_old_b, H32).double()).sum().item())
                        e_new = float(((Ho32[bi] @ d_new_b).double() * mm_row_invariant(d_new_b, H32).double()).sum().item())
                        keep_b[bi] = bool(e_new < e_old and e_new == e_new)
                if not bool(keep_b.all()):
                    keep_rows = keep_b.repeat_interleave(bs_o)
                    s_new = torch.where(keep_rows, s_new, s_old)
                    Q_out = torch.where(keep_rows[:, None], Q_out, Q_in32)

        if energy_preserve_srow_enabled():
            blk_r = int(H_out.shape[1]) if (need_ho and H_out is not None and H_out.ndim == 3) else None
            Q_out, s_new = apply_energy_preserving_srow(
                W, Q_out, s_new, H=H32, h_is_sym=True, block_rows=blk_r, f32_min=float(f32_min),
            )

        s_shaped = s_new.reshape(s_src.shape)
        if s_init is None:
            self.s = s_shaped
            return Q_out
        return Q_out, s_shaped

    def _make_code(self, device):
        raise NotImplementedError

    def fit(self, W, H):
        n_out, n_in = W.shape
        if n_out % self.tr or n_in % self.tc:
            raise ValueError(f"{self.tensor_name}: shape {tuple(W.shape)} is not a multiple of 16 x 16 "
                             f"(no padding, no tail shapes)")
        self.code = self._make_code(W.device)
        assert (self.tr * self.tc) % self.code.V == 0
        self.n = self.tr * self.tc // self.code.V

    def fit_group(self, Wg, g0, *, scale_segments: list[tuple[str, int]] | None = None):
        from fitq.convert.enc import pmvit
        from fitq.format.tables import SCALE_FLOOR

        if self.fp32_scales:
            # FP64 reduction keeps FP32 row scales 0-bit invariant across 1-GPU batched vs multi-GPU sharded fit_group
            s_raw = _row_rms_fp64(Wg)
        else:
            rms = Wg.pow(2).mean(1, keepdim=True).sqrt()
            s_raw = fp16_round(rms)
        nz = (Wg != 0).any(dim=1, keepdim=True)
        floored_nz = (s_raw == 0) & nz
        s = torch.where(s_raw == 0, torch.full_like(s_raw, SCALE_FLOOR), s_raw)
        bad = ~torch.isfinite(s) | (s <= 0)
        ctx = pmvit.current_deferred_status()
        if ctx is not None:
            if scale_segments is not None:
                ctx.record_scale_many(scale_segments, bad)
            else:
                ctx.record_scale(self.tensor_name, bad)
            self._has_floored_nz = None
            guard = getattr(self, "_amp_guard", None)
            if guard is not None:
                guard.record_fit(floored_nz)
        else:
            if bool(bad.any()):
                if scale_segments is not None:
                    o = 0
                    for tname, nrows in scale_segments:
                        sub = bad[o:o + nrows]
                        o += nrows
                        if bool(sub.any()):
                            r = sub.flatten().nonzero().flatten()[:8].tolist()
                            raise ValueError(
                                f"{tname}: row scale not representable in fp16 (overflow or non-finite) for "
                                f"{int(sub.sum())} row(s), first rows {r} of this call"
                            )
                r = bad.flatten().nonzero().flatten()[:8].tolist()
                raise ValueError(f"{self.tensor_name}: row scale not representable in fp16 (overflow or non-finite) for "
                                 f"{int(bad.sum())} row(s), first rows {r} of this call")
            self._has_floored_nz = bool(floored_nz.any())
        self.s = s
        self._floored_nz = floored_nz

    def _tiles(self, Wb):  # [out, cols] (cols multiple of tc) -> [ntiles, n, V]
        n_out, c = Wb.shape
        t = Wb.reshape(n_out // self.tr, self.tr, c // self.tc, self.tc).permute(0, 2, 1, 3)
        return t.reshape(-1, self.n, self.code.V)

    def _untile(self, X, n_out, c):
        t = X.reshape(n_out // self.tr, c // self.tc, self.tr, self.tc).permute(0, 2, 1, 3)
        return t.reshape(n_out, c)

    def quantize(self, Wb, b0):
        return type(self).quantize_many([self], [Wb], [b0])[0]

    @classmethod
    def quantize_many(cls, qs, Wbs, b0s, *, loss_factors=None):
        """quantize() of blocks of several matrices (quantisers of this class = one code) in one encoder call over
        all their tiles: each tile is its own sequence, so every block gets the tiles quantize() alone gives it
        (lockstep one-sided LDLQ). Sets every quantiser's last_states (and last_diff when requested)."""
        code, n = qs[0].code, qs[0].n
        tr, tc = qs[0].tr, qs[0].tc
        want_diffs = [bool(getattr(q, "_ldlq_want_diff", False)) for q in qs]
        out_dst = getattr(qs[0], "_ldlq_out_dst", None) if len(qs) == 1 else None
        for q in qs:
            q._ldlq_want_diff = False
            q._ldlq_out_dst = None
            q.last_diff = None

        uniform = (
            len(qs) > 1
            and all(
                Wb.shape == Wbs[0].shape and q.s.shape == qs[0].s.shape and q.tr == tr and q.tc == tc
                for q, Wb in zip(qs, Wbs)
            )
        )
        can_fused = (
            loss_factors is None
            and tr == 16
            and tc == 16
            and n in (16, 32, 64)
            and hasattr(code, "ldlq_fused_ok")
            and all(
                Wb.dim() == 2
                and Wb.shape[1] == 16
                and Wb.dtype == torch.float32
                and q.s.dtype == torch.float32
                for q, Wb in zip(qs, Wbs)
            )
        )
        fused_done = False
        if can_fused:
            if len(qs) == 1:
                Wb0 = Wbs[0]
                if code.ldlq_fused_ok(Wb0):
                    use_dst = (
                        out_dst is not None
                        and out_dst.is_cuda
                        and out_dst.dtype == torch.float32
                        and out_dst.shape == Wb0.shape
                        and out_dst.stride(1) == 1
                    )
                    out_dec = out_dst if use_dst else torch.empty(Wb0.shape, dtype=torch.float32, device=Wb0.device)
                    diff_out = (
                        torch.empty(Wb0.shape, dtype=torch.float32, device=Wb0.device)
                        if want_diffs[0]
                        else None
                    )
                    with packing_timer(Wb0.device):
                        sts = code.encode_ldlq_fused(Wb0, qs[0].s, out_dec=out_dec, diff_out=diff_out)
                    qs[0].last_states = sts
                    qs[0].last_diff = diff_out
                    res = [out_dec]
                    fused_done = True
            elif uniform:
                B = len(qs)
                m, c = Wbs[0].shape
                Wb_b = torch.stack(Wbs, dim=0)
                Wb_2d = Wb_b.view(B * m, c)
                if code.ldlq_fused_ok(Wb_2d):
                    s_b = torch.stack([q.s for q in qs], dim=0).view(B * m)
                    out_b = torch.empty_like(Wb_b)
                    diff_b = torch.empty_like(Wb_b) if any(want_diffs) else None
                    with packing_timer(Wb_b.device):
                        sts = code.encode_ldlq_fused(
                            Wb_2d,
                            s_b,
                            out_dec=out_b.view(B * m, c),
                            diff_out=None if diff_b is None else diff_b.view(B * m, c),
                        )
                    t_per = m // 16
                    sts_b = sts.view(B, t_per, n)
                    res = []
                    for k, q in enumerate(qs):
                        q.last_states = sts_b[k]
                        q.last_diff = None if (diff_b is None or not want_diffs[k]) else diff_b[k]
                        res.append(out_b[k])
                    fused_done = True
            else:
                Wb_cat = torch.cat(Wbs, dim=0)
                if code.ldlq_fused_ok(Wb_cat):
                    s_cat = torch.cat([q.s for q in qs], dim=0).view(-1)
                    out_cat = torch.empty_like(Wb_cat)
                    diff_cat = torch.empty_like(Wb_cat) if any(want_diffs) else None
                    with packing_timer(Wb_cat.device):
                        sts = code.encode_ldlq_fused(Wb_cat, s_cat, out_dec=out_cat, diff_out=diff_cat)
                    res, ro, to = [], 0, 0
                    for k, (q, Wb) in enumerate(zip(qs, Wbs)):
                        mk = Wb.shape[0]
                        tk = mk // 16
                        q.last_states = sts[to:to + tk]
                        q.last_diff = None if (diff_cat is None or not want_diffs[k]) else diff_cat[ro:ro + mk]
                        res.append(out_cat[ro:ro + mk])
                        ro += mk
                        to += tk
                    fused_done = True

        if not fused_done:
            if uniform:
                B = len(qs)
                m, c = Wbs[0].shape
                Wb_b = torch.stack(Wbs, dim=0)
                s_b = torch.stack([q.s for q in qs], dim=0)
                t_per = (m // tr) * (c // tc)
                X = (
                    (Wb_b / s_b)
                    .reshape(B, m // tr, tr, c // tc, tc)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(B * t_per, n, code.V)
                )
            else:
                Xs = [q._tiles(Wb / q.s) for q, Wb in zip(qs, Wbs)]
                X = torch.cat(Xs) if len(Xs) > 1 else Xs[0]
            # sequences per Viterbi call: persistent-CTA O(nres) fused kernels use O(sm_count) backtrack
            # scratch regardless of B, so size chunks by per-sequence I/O (~4 KiB/seq) instead of legacy O(B*n*K) bt
            if hasattr(code, "uses_bounded_bt") and code.uses_bounded_bt(X):
                bs = max(1, (2 << 30) // max(1, n * 64))
            else:
                bs = max(1, (2 << 30) // code.bp_bytes_per_seq(n))
            use_enc_dec = hasattr(code, "encode_and_decode")
            if loss_factors is not None:
                with packing_timer(X.device):
                    batches = []
                    for i in range(0, len(X), bs):
                        tiles = X[i:i + bs]
                        factors = tuple(f[i:i + bs] for f in loss_factors)
                        batches.append(code.encode_adaptive(tiles, retry_tiles=len(tiles) // 4, loss_factors=factors))
                    sts = torch.cat(batches).long()
                    out = code.decode(sts).to(X.dtype)
            elif X.shape[0] <= bs:
                with packing_timer(X.device):   # the conversion clock's 'packing' phase
                    if use_enc_dec:
                        sts, out = code.encode_and_decode(X, True)
                    else:
                        sts = code.encode(X, True)
                        out = None
                if sts.dtype != torch.int64:
                    sts = sts.to(torch.int64)
                if out is None:
                    out = code.decode(sts)
                if out.dtype != X.dtype:
                    out = out.to(X.dtype)
            else:
                out = torch.empty_like(X)
                sts = torch.empty(X.shape[0], X.shape[1], dtype=torch.int64, device=X.device)
                for i in range(0, X.shape[0], bs):
                    with packing_timer(X.device):   # the conversion clock's 'packing' phase
                        if use_enc_dec:
                            st, dec = code.encode_and_decode(X[i:i + bs], True)
                        else:
                            st = code.encode(X[i:i + bs], True)
                            dec = None
                    sts[i:i + bs] = st
                    out[i:i + bs] = dec if dec is not None else code.decode(st)
            if uniform:
                out_b = (
                    out.reshape(B, m // tr, c // tc, tr, tc)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(B, m, c)
                    * s_b
                )
                sts_b = sts.view(B, t_per, n)
                res = []
                for k, q in enumerate(qs):
                    q.last_states = sts_b[k]
                    res.append(out_b[k])
            else:
                res, o = [], 0
                for q, Wb, Xq in zip(qs, Wbs, Xs):
                    t = Xq.shape[0]
                    q.last_states = sts[o:o + t]
                    res.append(q._untile(out[o:o + t], *Wb.shape) * q.s)
                    o += t

        from fitq.convert.enc import pmvit
        from fitq.format.tables import SCALE_FLOOR

        ctx = pmvit.current_deferred_status()
        fnz_list = []
        for q in qs:
            fnz = getattr(q, "_floored_nz", None)
            fnz_list.append(fnz if (fnz is not None and fnz.shape == q.s.shape) else None)
        if ctx is not None:
            # Deferred path: NEVER run FP64 casts/reductions unless a row is actually scale-floored.
            guard = getattr(qs[0], "_amp_guard", None) if len(qs) == 1 else None
            if guard is not None:
                fnz0 = fnz_list[0]
                if fnz0 is not None and getattr(qs[0], "_has_floored_nz", None) is not False:
                    segs = getattr(qs[0], "_amp_segments", None)
                    guard.check_wavefront(segs if segs is not None else qs[0].tensor_name, Wbs[0], res[0], fnz0)
            else:
                chk = [
                    (q, Wb, q_out, fnz)
                    for q, Wb, q_out, fnz in zip(qs, Wbs, res, fnz_list)
                    if fnz is not None and getattr(q, "_has_floored_nz", None) is not False
                ]
                if chk:
                    # One-sided / direct deferred path: check floored_nz once per batch (1 scalar check per fit_group);
                    # all remaining column blocks skip completely with zero FP64 casts and zero syncs.
                    unknown = [(q, fnz) for q, _, _, fnz in chk if getattr(q, "_has_floored_nz", None) is None]
                    if unknown:
                        any_fnz = (
                            bool(unknown[0][1].any())
                            if len(unknown) == 1
                            else bool(torch.cat([f.reshape(-1) for _, f in unknown]).any())
                        )
                        if not any_fnz:
                            for q_u, _ in unknown:
                                q_u._has_floored_nz = False
                        else:
                            for q_u, fnz_u in unknown:
                                q_u._has_floored_nz = bool(fnz_u.any())
                        chk = [x for x in chk if getattr(x[0], "_has_floored_nz", None) is not False]
                    if chk:
                        if len(chk) == 1:
                            q0, wb0, qo0, fnz0 = chk[0]
                            ctx.record_scale_floor_amp(q0.tensor_name, _compute_amp_fp64(wb0, qo0, fnz0))
                        elif all(x[1].shape[1] == chk[0][1].shape[1] for x in chk):
                            wb_all = torch.cat([x[1] for x in chk], dim=0)
                            qo_all = torch.cat([x[2] for x in chk], dim=0)
                            fnz_all = torch.cat([x[3] for x in chk], dim=0)
                            amp_all = _compute_amp_fp64(wb_all, qo_all, fnz_all)
                            ctx.record_scale_floor_amp_many([(x[0].tensor_name, x[1].shape[0]) for x in chk], amp_all)
                        else:
                            for q, Wb, q_out, fnz in chk:
                                ctx.record_scale_floor_amp(q.tensor_name, _compute_amp_fp64(Wb, q_out, fnz))
        else:
            for q, Wb, q_out, fnz in zip(qs, Wbs, res, fnz_list):
                if fnz is None:
                    continue
                has_fnz = getattr(q, "_has_floored_nz", None)
                if has_fnz is False:
                    continue
                if has_fnz is None and not bool(fnz.any()):
                    q._has_floored_nz = False
                    continue
                amp = _compute_amp_fp64(Wb, q_out, fnz)
                if bool(amp.any()):
                    rows = amp.flatten().nonzero().flatten()[:8].tolist()
                    raise ValueError(
                        f"{q.tensor_name}: fp16 scale-floor (SCALE_FLOOR={SCALE_FLOOR:g}) amplified tiny non-zero "
                        f"row(s) to relative L2 error > 1.0 for {int(amp.sum())} row(s), first rows {rows} of this call"
                    )
        return res

    def bits(self, n_out, n_in):
        """Stored bits: the streams (kS bits per step) + one fp16 or fp32 scale per row."""
        return BitCount(n_out * n_in * self.code.kS // self.code.V, (32 if self.fp32_scales else 16) * n_out)

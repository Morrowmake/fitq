# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Quantiser protocol and plain 8-bit / 6-bit per-row quantisers.

Lifecycle for one matrix (driven by the rounding module):
    q.fit(W, H); per scale group q.fit_group(W_cur[:, g0:g0+G], g0); per block Q = q.quantize(W_cur[:, b0:b0+d], b0)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from fitq.convert.enc import pmvit
from fitq.convert.rounding import HessianError
from fitq.format.tables import SCALE_FLOOR


@dataclass
class BitCount:
    code_bits: int = 0
    side_bits: int = 0

    @property
    def total(self):
        return self.code_bits + self.side_bits

    def __add__(self, o):
        return BitCount(self.code_bits + o.code_bits, self.side_bits + o.side_bits)


def fp16_round(x: torch.Tensor) -> torch.Tensor:
    """Simulate storage as fp16 (scales)."""
    return x.to(torch.float16).to(x.dtype)


class Quantizer:
    """Base class; see module docstring."""

    block_cols: int = 1
    group = "row"
    row_separable = False

    def group_cols(self, n_in: int) -> int:
        return n_in

    def fit(self, W: torch.Tensor, H: torch.Tensor | None) -> None:
        pass

    def fit_group(self, Wg: torch.Tensor, g0: int) -> None:
        pass

    def quantize(self, Wb: torch.Tensor, b0: int) -> torch.Tensor:
        raise NotImplementedError

    def bits(self, n_out: int, n_in: int) -> BitCount:
        raise NotImplementedError


class Plain8Quantizer(Quantizer):
    """Plain 8-bit: u = round(W / s) + 128 clamped to symmetric 1..255 (q = u - 128 in [-127, 127]),
    one fp16 scale per row. Starts with symmetric absmax / 127 (eliminating the asymmetric -128 code) and refits
    row scales post-LDLQ via closed-form Hessian-weighted s_row = fp16((q H w) / (q H q)) on fixed u8 codes
    (strictly non-worsening weighted MSE, zero format change). `last_u` holds the u8 codes of the last quantize()."""

    multi_block = True
    block_cols = 1
    row_separable = True
    kind = "plain8"

    def __init__(self, tensor_name: str = "?", *, fp32_scales: bool = False):
        self.tensor_name = tensor_name
        self.fp32_scales = bool(fp32_scales)
        self.k, self.minq, self.maxq = 8, 1, 255
        self.headroom_q = 127.0
        self.last_u = None
        self._u8: torch.Tensor | None = None

    def fit(self, W: torch.Tensor, H: torch.Tensor | None) -> None:
        self._u8 = torch.empty(W.shape, dtype=torch.uint8, device=W.device)

    def fit_group(self, Wg, g0):
        if not bool(torch.isfinite(Wg).all()):
            raise HessianError(f"{self.tensor_name}: non-finite values in {self.kind} fit_group input")
        amax = Wg.abs().amax(1, keepdim=True)
        s = (amax / self.headroom_q).float() if self.fp32_scales else fp16_round(amax / self.headroom_q)
        s = torch.where(s == 0, torch.full_like(s, SCALE_FLOOR), s)
        bad = ~torch.isfinite(s) | (s <= 0)
        if bool(bad.any()):
            dt_name = "fp32" if self.fp32_scales else "fp16"
            raise ValueError(f"{self.tensor_name}: plain 8-bit row scale not representable in {dt_name} for "
                             f"{int(bad.sum())} row(s) (overflow or non-finite rows)")
        self.s = s
        self.z = torch.full_like(s, 128.0)

    def quantize(self, Wb, b0):
        ctx = pmvit.current_deferred_status()
        fin_in = torch.isfinite(Wb).all()
        if ctx is not None:
            ctx.record_nonfinite(fin_in, f"{self.tensor_name}: non-finite values in {self.kind} quantize input (NaN/Inf)")
        elif not bool(fin_in):
            raise HessianError(f"{self.tensor_name}: non-finite values in {self.kind} quantize input (NaN/Inf)")
        u = torch.clamp(torch.round(Wb / self.s) + self.z, self.minq, self.maxq)
        Q = self.s * (u - self.z)
        fin_out = torch.isfinite(Q).all()
        if ctx is not None:
            ctx.record_nonfinite(fin_out, f"{self.tensor_name}: non-finite values in {self.kind} quantize output")
        elif not bool(fin_out):
            raise HessianError(f"{self.tensor_name}: non-finite values in {self.kind} quantize output")
        self.last_u = u
        if self._u8 is not None:
            self._u8[:, b0:b0 + Wb.shape[1]] = u.to(torch.uint8)
        return Q

    SROW_REFIT_CLAMP = (0.8, 1.25)
    FP32_NORMAL_MIN = 1.1754944e-38

    @torch.no_grad()
    def refit_row_scales(self, W: torch.Tensor, H: torch.Tensor, Q: torch.Tensor,
                         s_init: torch.Tensor | None = None, H_out: torch.Tensor | None = None):
        """Closed-form Hessian-weighted row-scale refit on fixed u8 codes (clamped to [0.8, 1.25] for FP32,
        monotonicity-guarded, and optionally guarded against the coupled two-sided objective when H_out is given)."""
        if self._u8 is None:
            return (Q, s_init) if s_init is not None else Q
        Wf = W.float()
        Hf = H.to(device=W.device, dtype=torch.float32)
        Hf = (Hf + Hf.T).mul_(0.5)
        q = self._u8.to(device=W.device, dtype=torch.float32) - self.z
        from fitq.convert.dense_row_shard import mm_row_invariant
        qH = mm_row_invariant(q, Hf)
        M_h = int(W.shape[0])
        sub = 1024
        if M_h <= sub:
            qH64 = qH.double()
            num = (qH64 * Wf.double()).sum(dim=1, keepdim=True)
            den = (qH64 * q.double()).sum(dim=1, keepdim=True)
            del qH64
        else:
            num = torch.empty((M_h, 1), dtype=torch.float64, device=W.device)
            den = torch.empty((M_h, 1), dtype=torch.float64, device=W.device)
            for r0 in range(0, M_h, sub):
                r1 = min(r0 + sub, M_h)
                qh64 = qH[r0:r1].double()
                num[r0:r1] = (qh64 * Wf[r0:r1].double()).sum(dim=1, keepdim=True)
                den[r0:r1] = (qh64 * q[r0:r1].double()).sum(dim=1, keepdim=True)
        s_src = self.s if s_init is None else s_init
        s_old = s_src.to(device=W.device, dtype=torch.float32)
        valid = (den > 0) & (num > 0)
        raw_cand = torch.where(valid, (num / den.clamp_min(1e-30)).float(), s_old)
        if self.fp32_scales:
            lo, hi = self.SROW_REFIT_CLAMP
            raw_cand = torch.where(s_old > 0, (s_old * (raw_cand / s_old.clamp_min(1e-30)).clamp(lo, hi)), s_old)
            s_cand = raw_cand
            min_s = self.FP32_NORMAL_MIN
        else:
            s_cand = fp16_round(raw_cand)
            min_s = 0.0
        ok = valid & torch.isfinite(s_cand) & (s_cand > min_s if min_s == 0.0 else (s_cand >= min_s))
        s_old64 = s_old.double()
        s_cand64 = s_cand.double()
        delta_mse = (s_cand64 - s_old64) * ((s_cand64 + s_old64) * den - 2.0 * num)
        s_refit = torch.where(ok & (delta_mse <= 0.0), s_cand, s_old)
        Q_new = s_refit * q
        if H_out is not None and M_h <= 16384:
            Ho32 = H_out.to(device=W.device, dtype=torch.float32)
            Q_old32 = Q.to(device=W.device, dtype=torch.float32)
            D_sum = Q_old32 - Wf
            D_sum.add_(Q_new).sub_(Wf)
            ds = (s_refit - s_old).reshape(M_h, 1)
            dQH = qH * ds
            Ho_Dsum = None
            if Ho32.ndim == 2 and tuple(Ho32.shape) == (M_h, M_h):
                Ho32 = (Ho32 + Ho32.T).mul_(0.5)
                Ho_Dsum = Ho32 @ D_sum
            elif Ho32.ndim == 3 and Ho32.shape[1] == Ho32.shape[2] and Ho32.shape[0] * Ho32.shape[1] == M_h:
                nb_o, bs_o, _ = Ho32.shape
                Ho32 = (Ho32 + Ho32.mT).mul_(0.5)
                Ho_Dsum = torch.bmm(Ho32, D_sum.reshape(nb_o, bs_o, -1)).reshape(M_h, -1)
            del D_sum
            if Ho_Dsum is not None:
                acc = torch.zeros((), dtype=torch.float64, device=W.device)
                abs_acc = torch.zeros((), dtype=torch.float64, device=W.device)
                for r0 in range(0, M_h, sub):
                    r1 = min(r0 + sub, M_h)
                    prod64 = Ho_Dsum[r0:r1].double() * dQH[r0:r1].double()
                    acc.add_(prod64.sum())
                    abs_acc.add_(prod64.abs().sum())
                del Ho_Dsum, dQH
                delta_2s, abs_2s = torch.stack([acc, abs_acc]).tolist()
                if delta_2s == delta_2s and abs_2s > 0.0 and abs(delta_2s) <= 1e-5 * abs_2s:
                    D_old = Q_old32 - Wf
                    D_new = Q_new - Wf
                    if Ho32.ndim == 2:
                        e_old = float(((Ho32 @ D_old).double() * (D_old @ Hf).double()).sum().item())
                        e_new = float(((Ho32 @ D_new).double() * (D_new @ Hf).double()).sum().item())
                    else:
                        nb_o, bs_o, _ = Ho32.shape
                        hd_old = torch.bmm(Ho32, D_old.reshape(nb_o, bs_o, -1)).reshape(M_h, -1)
                        hd_new = torch.bmm(Ho32, D_new.reshape(nb_o, bs_o, -1)).reshape(M_h, -1)
                        e_old = float((hd_old.double() * (D_old @ Hf).double()).sum().item())
                        e_new = float((hd_new.double() * (D_new @ Hf).double()).sum().item())
                    keep_refit = bool(e_new <= e_old and e_new == e_new)
                else:
                    keep_refit = bool(delta_2s <= 0.0 and delta_2s == delta_2s)
                if not keep_refit:
                    s_refit = s_old
                    Q_new = Q_old32
        if s_init is None:
            self.s = s_refit
            return Q_new
        return Q_new, s_refit

    def bits(self, n_out, n_in):
        return BitCount(n_out * n_in * 8, n_out * (32 if self.fp32_scales else 16))

    def describe(self) -> dict:
        return dict(kind="plain8", scale="fp16 refit (q H w)/(q H q) per row", centre=128)


class Plain6Quantizer(Plain8Quantizer):
    """Plain 6-bit (SPEC §5.8): u = round(W / s) + 32 clamped to 0..63 (every code legal, q = u - 32), one
    fp16 scale per row s = fp16(absmax / 31) (the int6row rule on the rotated matrix). `last_u` holds the u6 values."""

    kind = "plain6"
    refit_row_scales = None

    def __init__(self, tensor_name: str = "?"):
        super().__init__(tensor_name)
        self.k, self.minq, self.maxq = 6, 0, 63
        self.headroom_q = 31.0

    def fit_group(self, Wg, g0):
        if not bool(torch.isfinite(Wg).all()):
            raise HessianError(f"{self.tensor_name}: non-finite values in {self.kind} fit_group input")
        amax = Wg.abs().amax(1, keepdim=True).clamp_min(1e-12)
        s = fp16_round(amax / 31)
        bad = ~torch.isfinite(s) | (s <= 0)
        if bool(bad.any()):
            raise ValueError(f"{self.tensor_name}: plain 6-bit row scale not representable in fp16 for "
                             f"{int(bad.sum())} row(s) (all-zero or huge rows)")
        self.s = s
        self.z = torch.full_like(s, 32.0)

    def bits(self, n_out, n_in):
        return BitCount(n_out * n_in * 6, n_out * 16)

    def describe(self) -> dict:
        return dict(kind="plain6", scale="fp16 absmax/31 per row", centre=32)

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
    kind = "plain8"

    def __init__(self, tensor_name: str = "?"):
        self.tensor_name = tensor_name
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
        s = fp16_round(amax / self.headroom_q)
        s = torch.where(s == 0, torch.full_like(s, SCALE_FLOOR), s)
        bad = ~torch.isfinite(s) | (s <= 0)
        if bool(bad.any()):
            raise ValueError(f"{self.tensor_name}: plain 8-bit row scale not representable in fp16 for "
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

    @torch.no_grad()
    def refit_row_scales(self, W: torch.Tensor, H: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
        """Closed-form Hessian-weighted row-scale refit on fixed u8 codes:
        s_row = fp16((q H w) / (q H q)) per row, keeping the initial scale whenever non-finite, non-positive,
        or if fp16 rounding would not reduce weighted MSE."""
        if self._u8 is None:
            return Q
        Wf = W.float()
        Hf = H.to(device=W.device, dtype=torch.float32)
        q = self._u8.to(device=W.device, dtype=torch.float32) - self.z
        qH = 0.5 * (q @ Hf + q @ Hf.T)
        del Hf
        if Wf.numel() >= 16_000_000:
            num = torch.empty((Wf.shape[0], 1), dtype=torch.float64, device=W.device)
            den = torch.empty((Wf.shape[0], 1), dtype=torch.float64, device=W.device)
            for r0 in range(0, Wf.shape[0], 1024):
                r1 = min(Wf.shape[0], r0 + 1024)
                qh_d = qH[r0:r1].double()
                num[r0:r1] = (qh_d * Wf[r0:r1].double()).sum(dim=1, keepdim=True)
                den[r0:r1] = (qh_d * q[r0:r1].double()).sum(dim=1, keepdim=True)
                del qh_d
        else:
            num = (qH.double() * Wf.double()).sum(dim=1, keepdim=True)
            den = (qH.double() * q.double()).sum(dim=1, keepdim=True)
        del qH, Wf
        s_old = self.s.to(device=W.device, dtype=torch.float32)
        valid = (den > 0) & (num > 0)
        s_cand = fp16_round(torch.where(valid, (num / den.clamp_min(1e-30)).float(), s_old))
        ok = valid & torch.isfinite(s_cand) & (s_cand > 0)
        # Factored delta weighted MSE(s_cand) - MSE(s_old) in fp64 (no catastrophic cancellation):
        # (s_cand - s_old) * ((s_cand + s_old) * den - 2 * num) <= 0
        s_old64 = s_old.double()
        s_cand64 = s_cand.double()
        delta_mse = (s_cand64 - s_old64) * ((s_cand64 + s_old64) * den - 2.0 * num)
        s_refit = torch.where(ok & (delta_mse <= 0.0), s_cand, s_old)
        self.s = s_refit
        return s_refit * q

    def bits(self, n_out, n_in):
        return BitCount(n_out * n_in * 8, n_out * 16)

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

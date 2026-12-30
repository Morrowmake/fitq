# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Core rounding module of the converter: block LDLQ, two-sided where an output factor is given, one-sided otherwise.
Dense linears, attention, DeltaNet, shared experts, routed experts and the output layer all go through `round_items`.

Objective, W, Q [m, n] (rotated basis), Delta = W - Q:   f = tr(H_out Delta H_in Delta^T) (YAQA's Kronecker form).
With H_in^-1 = U_i^T U_i and H_out^-1 = U_o^T U_o (upper Cholesky factors): f = sum_tiles || E_rc ||^2,
Delta = U_o^T E U_i, and E_rc depends only on tiles (s, k) with s <= r, k <= c. Tile (r, c) of tr x d weights is
quantised against X_rc = W_rc - F_rc, F_rc = sum_{(s,k) != (r,c), s<=r, k<=c} U_o[s,r]^T E_sk U_i[k,c]; tiles of one
anti-diagonal r + c = const are independent and quantised in one batch (wavefront). Scale groups follow GPTQ
semantics (fitted on the current target of the whole group when its first tile is reached).

Every result carries the stored form: the tile states (packed codes) or u8 codes (plain 8-bit) and the fp16 row
scales actually used, so the file writer stores exactly what the rounding chose.
"""
from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass, field, replace

import torch

from fitq.convert.cholesky import (
    AsyncCholeskyPrefetcher,
    CholeskyPrefetcher,
    copy_to_cpu_pinned,
    copy_to_gpu_pinned,
    should_use_cpu_cholesky,
)
from fitq.convert.rounding import (
    HessianError,
    _cuda_avail_bytes,
    _cuda_batch_chunk_size,
    _prepare_hessians_batch_fp64,
    hinv_chol,
    hinv_chol_batch,
    is_oom_error,
    ldlq,
    ldlq_multi,
    precompute_ldlq,
    prepare_hessian,
)


def _diag_block_inv(U: torch.Tensor, b: int) -> torch.Tensor:
    """Inverses of the b x b diagonal blocks of the upper-triangular U -> [n/b, b, b]."""
    n = U.shape[0]
    nb = n // b
    Ub = U.view(nb, b, nb, b).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    return torch.linalg.solve_triangular(Ub, torch.eye(b, device=U.device, dtype=U.dtype).expand_as(Ub).contiguous(),
                                         upper=True)


def _diag_block_inv_3d(U_blk: torch.Tensor, b: int) -> torch.Tensor:
    """Batched inverses of the b x b diagonal blocks across [nb_out, blk, blk] upper-triangular blocks -> [nb_out*(blk/b), b, b]."""
    # Batched 3D diagonal inverse and strided wavefront bmm below adapted from mattbelli's Apache-2.0 upstream speedup patch.
    nb_out, blk, _ = U_blk.shape
    br = blk // b
    Ub = U_blk.view(nb_out, br, b, br, b).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).reshape(nb_out * br, b, b)
    eye = torch.eye(b, device=U_blk.device, dtype=U_blk.dtype).expand_as(Ub).contiguous()
    return torch.linalg.solve_triangular(Ub, eye, upper=True)


def _hout_finite(h: torch.Tensor) -> torch.Tensor:
    # CPU aminmax propagates NaNs and captures both infinities without a matrix-sized mask.
    if h.device.type == "cpu" and h.numel() >= (1 << 20) and h.is_contiguous() and not h.is_neg():
        return torch.isfinite(torch.stack(torch.aminmax(h.detach()))).all()
    return torch.isfinite(h).all()


def prepare_hout(Ho: torch.Tensor, damp_out: float) -> torch.Tensor:
    """Dense output factor: symmetrised, dead outputs (diag <= 0) decoupled, normalised to mean diagonal 1 over
    LIVE outputs FIRST (matching prepare_hessian so dead channels never wash out small live Fisher entries), then
    dead diagonals set to 1.0, plus damp_out * I (fp64)."""
    # Only the new symmetric matrix is modified below.
    Ho = Ho.to(dtype=torch.float64)
    in_fin = _hout_finite(Ho)
    Ho = (Ho + Ho.T).mul_(0.5)
    diag = torch.diagonal(Ho)
    dead = diag <= 0
    fin_ok, has_dead = torch.stack([in_fin, dead.any()]).tolist()
    if not fin_ok:
        raise HessianError("prepare_hout: output Hessian contains NaN or Inf")
    if has_dead:
        Ho[dead, :] = 0.0
        Ho[:, dead] = 0.0
        live = ~dead
        if bool(live.any()):
            Ho /= diag[live].mean()
        Ho[dead, dead] = 1.0
    elif diag.numel() > 0:
        Ho /= diag.contiguous().mean()
    diag.add_(damp_out)
    if not bool(_hout_finite(Ho)):
        raise HessianError("prepare_hout: prepared output Hessian is non-finite")
    return Ho


def prepare_hout_blocks(Hb: torch.Tensor, damp_out: float) -> torch.Tensor:
    """Block-diagonal output statistics Hb [nb, b, b] of one matrix (routed experts: 128-row blocks): symmetrised,
    dead outputs decoupled, normalised to mean diagonal 1 over LIVE outputs FIRST, then dead diagonals set to 1.0,
    plus damp_out * I (fp64)."""
    Hb64 = Hb.double()
    in_fin = torch.isfinite(Hb64).all()
    H = (Hb64 + Hb64.transpose(-1, -2)).mul_(0.5)
    del Hb64
    dg = torch.diagonal(H, dim1=-2, dim2=-1)                      # [nb, b]
    dead = dg <= 0
    fin_ok, has_dead = torch.stack([in_fin, dead.any()]).tolist()
    if not fin_ok:
        raise HessianError("prepare_hout_blocks: output Hessian blocks contain NaN or Inf")
    if has_dead:
        live = ~dead
        keep = live.double()
        H = H * keep.unsqueeze(-1) * keep.unsqueeze(-2)
        if bool(live.any()):
            H = H / dg[live].mean()
        H = H + torch.diag_embed(dead.double())
    elif dg.numel() > 0:
        H = H / dg.contiguous().mean()
    out = H + damp_out * torch.eye(H.shape[-1], dtype=H.dtype, device=H.device)
    if not bool(torch.isfinite(out).all()):
        raise HessianError("prepare_hout_blocks: prepared output Hessian blocks are non-finite")
    return out


def blockdiag(Hb: torch.Tensor) -> torch.Tensor:
    """[nb, b, b] -> dense [nb b, nb b] (zeros off the blocks)."""
    nb, b, _ = Hb.shape
    out = Hb.new_zeros(nb, b, nb, b)
    idx = torch.arange(nb, device=Hb.device)
    out[idx, :, idx, :] = Hb
    return out.reshape(nb * b, nb * b)


def _dev_index(vals: list, dev) -> torch.Tensor:
    """int64 index tensor of host ints on `dev` without a host-device synchronisation (pinned staging, asynchronous
    copy); the same values as torch.tensor(vals, device=dev)."""
    t = torch.tensor(vals, dtype=torch.int64)
    if torch.device(dev).type != "cuda":
        return t.to(dev)
    return t.pin_memory().to(dev, non_blocking=True)


_STATE_ATTRS = ("s", "_floored_nz")  # per-row scale + scale-floor state set by fit_group


def precompute_twosided_in(
    H: torch.Tensor, damp: float, d: int = 16, what: str = "Hessian"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute shared input-side two-sided LDLQ factors ``(dead, Ui, Uibinv_rev, Ui3_rev)`` once for an input
    Hessian ``H`` shared across multiple two-sided projections (0-bit identical to per-job ``_Job.__init__``)."""
    # Only the new symmetric matrix is modified below.
    Hc = H.to(dtype=torch.float64)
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
    diag.add_(damp * mean_live)
    if has_dead:
        Hc[dead, dead] = 1.0
    if not bool(torch.isfinite(Hc).all()):
        raise HessianError(f"{what}: damped Hessian is non-finite")
    Ui = hinv_chol(Hc, f"{what}: input Hessian", out_dtype=torch.float32, _assume_finite=True)
    del Hc
    n = int(Ui.shape[0])
    if n % d != 0:
        raise ValueError(f"{what}: input width {n} is not divisible by block_cols {d}")
    Uibinv = _diag_block_inv(Ui, d)
    if not torch.isfinite(Uibinv).all():
        raise ValueError(f"{what}: non-finite two-sided input Hessian factor")
    Uibinv_rev = Uibinv.flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
    del Uibinv
    Ui3_rev = Ui.view(n // d, d, n).flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
    return dead, Ui, Uibinv_rev, Ui3_rev


def _precompute_twosided_in_chunk_try(
    Hs: list[torch.Tensor], damp: float, d: int, labels: list[str]
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run batched two-sided input prep + Cholesky + block inversion for one memory-bounded chunk."""
    B = len(Hs)
    Hc, dead = _prepare_hessians_batch_fp64(Hs, damp, labels)
    Us = hinv_chol_batch(Hc, [f"{w}: input Hessian" for w in labels], out_dtype=torch.float32, _assume_finite=True)
    del Hc
    n = int(Us.shape[1])
    if n % d != 0:
        raise ValueError(f"{labels[0]}: input width {n} is not divisible by block_cols {d}")
    nb = n // d
    Ub = Us.view(B, nb, d, nb, d).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
    eye_d = torch.eye(d, device=Us.device, dtype=Us.dtype).expand(B, nb, d, d).contiguous()
    Uibinv_all = torch.linalg.solve_triangular(Ub, eye_d, upper=True)
    del Ub, eye_d
    if not bool(torch.isfinite(Uibinv_all).all()):
        for i in range(B):
            if not bool(torch.isfinite(Uibinv_all[i]).all()):
                raise ValueError(f"{labels[i]}: non-finite two-sided input Hessian factor")
    out = []
    for i in range(B):
        Ui = Us[i].clone()
        Uibinv_rev = Uibinv_all[i].flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
        Ui3_rev = Ui.view(nb, d, n).flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
        out.append((dead[i].clone(), Ui, Uibinv_rev, Ui3_rev))
    del Uibinv_all, Us
    return out


def precompute_twosided_in_batch(
    Hs: list[torch.Tensor], damp: float, d: int = 16, whats: list[str] | None = None
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Memory-chunked batched equivalent of ``precompute_twosided_in`` for same-shape CUDA input Hessians."""
    B = len(Hs)
    if whats is None:
        labels = [f"Hessian[{i}]" for i in range(B)]
    else:
        if len(whats) != B:
            raise ValueError(f"precompute_twosided_in_batch: len(whats)={len(whats)} != batch size {B}")
        labels = list(whats)
    if B == 0:
        return []
    if B == 1 or Hs[0].device.type != "cuda":
        return [precompute_twosided_in(H, damp, d=d, what=w) for H, w in zip(Hs, labels)]
    dev = Hs[0].device
    n = int(Hs[0].shape[0])
    # Persistent FP32 outputs per matrix: Ui + Ui3_rev (~2 * n^2 * 4 bytes)
    out_bytes = B * n * n * 8
    chunk_b = _cuda_batch_chunk_size(dev, B, n, extra_mult=5.5, out_bytes_total=out_bytes)
    results: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for s0 in range(0, B, chunk_b):
        s1 = min(B, s0 + chunk_b)
        sub_h = Hs[s0:s1]
        sub_l = labels[s0:s1]
        if s1 - s0 == 1:
            results.append(precompute_twosided_in(sub_h[0], damp, d=d, what=sub_l[0]))
            continue
        oom = False
        chunk_res = None
        try:
            chunk_res = _precompute_twosided_in_chunk_try(sub_h, damp, d, sub_l)
        except BaseException as e:
            if is_oom_error(e):
                oom = True
            else:
                raise
        if oom:
            print(
                f"  [precompute_twosided_in_batch] GPU OOM on chunk {s1 - s0}x({n},{n}); "
                f"falling back to per-item precompute_twosided_in",
                flush=True,
            )
            torch.cuda.empty_cache()
            for H_i, w_i in zip(sub_h, sub_l):
                results.append(precompute_twosided_in(H_i, damp, d=d, what=w_i))
        else:
            assert chunk_res is not None
            results.extend(chunk_res)
    return results


class _Job:
    """One matrix of a two-sided LDLQ run: precomputation, per-wavefront targets (prepare) and feedback (finish)."""

    def __init__(
        self, W, H, Hop, q, damp, tr, what, precomputed_in=None, precomputed_out=None, pending=None,
        *, defer_uoa: bool = False,
    ):
        W = W.float()
        m, n = W.shape
        q.fit(W, H)
        pre_uibinv_rev = None
        pre_ui3_rev = None
        if precomputed_in is not None:
            if len(precomputed_in) == 4:
                dead, Ui, pre_uibinv_rev, pre_ui3_rev = precomputed_in
            elif len(precomputed_in) == 2:
                dead, Ui = precomputed_in
            else:
                raise ValueError(f"{what}: precomputed_in must be a 2-tuple or 4-tuple, got len {len(precomputed_in)}")
            weight_ok = torch.isfinite(W).all()
            if pending is not None:
                pending.append((what, [weight_ok]))
            elif not bool(weight_ok):
                raise ValueError(f"{what}: weight matrix contains non-finite values")
            if tuple(dead.shape) != (n,) or tuple(Ui.shape) != (n, n):
                raise ValueError(
                    f"{what}: precomputed_in shapes {(tuple(dead.shape), tuple(Ui.shape))} != expected {((n,), (n, n))}"
                )
            W = W.clone()
            W[:, dead.to(device=W.device, dtype=torch.bool)] = 0
            Ui = Ui.to(device=W.device, dtype=torch.float32)
        else:
            Hd, W = prepare_hessian(H, W, damp)
            Ui = hinv_chol(Hd, f"{what}: input Hessian", out_dtype=torch.float32, _assume_finite=True)
            del Hd
        self.blk_size: int | None = None
        out_ref = precomputed_out if precomputed_out is not None else Hop
        if out_ref is None:
            raise ValueError(f"{what}: two-sided rounding requires Hop or precomputed_out")
        if out_ref.dim() == 3:
            nb, blk, blk2 = out_ref.shape
            if nb * blk != m or blk != blk2:
                raise ValueError(f"{what}: block-diagonal output factor shape {tuple(out_ref.shape)} != {m}x{m}")
            Uo_blk = (
                precomputed_out.to(device=W.device, dtype=torch.float32)
                if precomputed_out is not None
                else hinv_chol(Hop, f"{what}: output factor", out_dtype=torch.float32)
            )
            if blk % tr == 0:
                self.blk_size = blk
                self.b_r = blk // tr
                # Compute diagonal block inverses across all [nb, blk, blk] blocks in one batched solve_triangular
                self.Uobinv_T = _diag_block_inv_3d(Uo_blk, tr).transpose(1, 2).contiguous()
                Uo = None
            else:
                Uo = blockdiag(Uo_blk)
                del Uo_blk
        else:
            Uo = (
                precomputed_out.to(device=W.device, dtype=torch.float32)
                if precomputed_out is not None
                else hinv_chol(Hop, f"{what}: output factor", out_dtype=torch.float32)
            )
            if Uo.device != W.device:
                Uo = Uo.to(W.device)
        d = q.block_cols
        if d != 16:
            raise ValueError(f"{what}: two-sided rounding needs a 16 x 16 tile code (block_cols {d})")
        G = q.group_cols(n)
        assert n % d == 0 and G % d == 0 and n % G == 0 and m % tr == 0, (m, n, d, G, tr)
        self.q, self.W, self.m, self.n, self.d, self.tr, self.G = q, W, m, n, d, tr, G
        self.R, self.C = m // tr, n // d
        self.ng, self.gt = n // G, G // d  # scale groups per row, tiles per group
        self.steps = self.R + self.C - 1
        s0_w, s1_w = W.stride()
        self._w_row_major = (s1_w == 1 and s0_w == n)
        self._w_col_major = (s0_w == 1 and s1_w == m and not self._w_row_major)
        self._w_tile_stride = (tr * self.C - 1) * d
        self._w_row_stride = self.C * d
        self._w_col_tile_stride = d * m - tr
        if self.blk_size is None:
            self.Uobinv_T = _diag_block_inv(Uo, tr).transpose(1, 2).contiguous()  # U_o[r,r]^-T
            uo_fin = torch.isfinite(Uo).all()
        else:
            uo_fin = torch.isfinite(Uo_blk).all()
        if pre_uibinv_rev is not None and pre_ui3_rev is not None:
            if tuple(pre_uibinv_rev.shape) != (self.C, d, d) or tuple(pre_ui3_rev.shape) != (self.C, d, n):
                raise ValueError(
                    f"{what}: precomputed_in reversed factor shapes "
                    f"{(tuple(pre_uibinv_rev.shape), tuple(pre_ui3_rev.shape))} != expected {((self.C, d, d), (self.C, d, n))}"
                )
            if pending is not None:
                pending[-1][1].extend((uo_fin, torch.isfinite(self.Uobinv_T).all(), torch.isfinite(Ui).all(),
                                       torch.isfinite(pre_uibinv_rev).all(), torch.isfinite(pre_ui3_rev).all()))
            elif not (uo_fin and torch.isfinite(self.Uobinv_T).all() and torch.isfinite(Ui).all()
                    and torch.isfinite(pre_uibinv_rev).all() and torch.isfinite(pre_ui3_rev).all()):
                raise ValueError(f"{what}: non-finite two-sided Hessian factor")
            self.Uibinv_rev = pre_uibinv_rev if pre_uibinv_rev.device == W.device else pre_uibinv_rev.to(W.device)
            self.Ui3_rev = pre_ui3_rev if pre_ui3_rev.device == W.device else pre_ui3_rev.to(W.device)
        else:
            Uibinv = _diag_block_inv(Ui, d)
            if not (
                torch.isfinite(Ui).all()
                and uo_fin
                and torch.isfinite(Uibinv).all()
                and torch.isfinite(self.Uobinv_T).all()
            ):
                raise ValueError(f"{what}: non-finite two-sided Hessian factor")
            # Win #4: pre-reverse along block-col axis while preserving column-major inner strides
            # (d*d, 1, d) and (d*n, 1, d) so finish() uses zero-copy slices AND cuBLAS executes CUBLAS_OP_N
            # (100% bit-identical to Uibinv[c] / Ui3[c, :, n_lo:] with 0 ULP divergence).
            self.Uibinv_rev = Uibinv.flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
            del Uibinv
            self.Ui3_rev = Ui.view(self.C, d, n).flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
        del Ui
        self.Gm = torch.zeros(m, n, device=W.device)
        self.Q = torch.empty_like(W)
        self.W4 = W.view(self.R, tr, self.C, d)
        self.Q4 = self.Q.view(self.R, tr, self.C, d)
        self._Uo_raw: torch.Tensor | None = None
        if self.blk_size is not None:
            # Sparse block-diagonal path: keep [R, tr, blk] (32x smaller than dense [R, tr, m], zero off-block FLOPs)
            nb, blk = Uo_blk.shape[0], self.blk_size
            uo_b = Uo_blk.view(nb, blk, self.b_r, tr).permute(0, 2, 3, 1).reshape(self.R, tr, blk)
            self.UoA_blk = uo_b.transpose(-1, -2).contiguous().transpose(-1, -2)
            self.UoA_blk_rev = (
                self.UoA_blk.view(nb, self.b_r, tr, blk)
                .flip(1)
                .transpose(-1, -2)
                .contiguous()
                .transpose(-1, -2)
            )
            self.UoA_all_rev = None
            del Uo_blk, uo_b
        elif defer_uoa:
            # Defer UoA_all_rev packing so batched lockstep packs straight from Uo -> [R, B, tr, m] without a per-job copy.
            self._Uo_raw = Uo
            self.UoA_all_rev = None
            self.UoA_blk = None
            self.UoA_blk_rev = None
            del Uo
        else:
            # Pre-reverse Uo along block-row axis while preserving exact inner strides of UoA = Uo.view(m, R, tr)[:kmax, a_sl, :].permute(1, 2, 0)
            # so prepare() computes bmm(UoA_rev, Gc_asc).flip(0) with zero-copy Gc_asc (eliminates ~500 GB/linear of Gm[:, c, :] copies, 0 ULP diff).
            col_major = Uo.stride(0) == 1
            uo_p = Uo.view(m, self.R, tr).permute(1, 2, 0).flip(0)
            del Uo
            if col_major:
                self.UoA_all_rev = uo_p.contiguous()
            else:
                self.UoA_all_rev = uo_p.transpose(-1, -2).contiguous().transpose(-1, -2)
            self.UoA_blk = None
            self.UoA_blk_rev = None
            del uo_p
        self.state = {}
        need_ar = (self.ng > 1) or (not self._w_row_major and not self._w_col_major)
        self.ar = torch.arange(tr, device=W.device) if need_ar else None
        self.ar_R = torch.arange(self.R, device=W.device) if need_ar else None
        self.states = None
        self._upd_buf: torch.Tensor | None = None
        self._ts_ext = None
        self._ts_uoa_cm: bool = False
        self._gm_col: torch.Tensor | None = None

    def _ensure_uoa(self) -> None:
        """Materialize ``UoA_all_rev`` lazily when falling back from batched lockstep to scalar ``_Job``."""
        if self.blk_size is not None or self.UoA_all_rev is not None or self._Uo_raw is None:
            return
        Uo = self._Uo_raw
        self._Uo_raw = None
        col_major = Uo.stride(0) == 1
        uo_p = Uo.view(self.m, self.R, self.tr).permute(1, 2, 0).flip(0)
        del Uo
        if col_major:
            self.UoA_all_rev = uo_p.contiguous()
        else:
            self.UoA_all_rev = uo_p.transpose(-1, -2).contiguous().transpose(-1, -2)
        del uo_p

    def _enable_cuda_ts(self) -> None:
        """Enable fused deterministic CUDA wavefront kernels on scalar ``_Job`` when eligible.

        Guarantees 0-bit identical FP32 accumulation between mixed-shape / solo ``_Job`` lockstep
        and homogeneous ``run_batched_lockstep`` across 1-GPU vs multi-GPU and VRAM batching splits.
        """
        if (
            self._ts_ext is not None
            or self.blk_size is not None
            or self.ng != 1
            or self.d != 16
            or self.tr != 16
            or not self._w_row_major
            or not self.W.is_cuda
            or self.R > 65535
            or self.C > 65535
        ):
            return
        from fitq.convert.twosided_batched import _cuda_twosided_ops

        ts_ext = _cuda_twosided_ops(self.W.device)
        if ts_ext is None:
            return
        self._ensure_uoa()
        self._ts_ext = ts_ext
        self._ts_uoa_cm = self.UoA_all_rev.stride(-2) == 1
        # Zero-copy reinterpretation of zero-initialized contiguous [m, n] Gm as [C, 1, m, d] Gm_col.
        self._gm_col = self.Gm.view(self.C, 1, self.m, self.d)

    def _blk_bmm_groups(self, a_indices: list[int], g_indices: list[int], ng: int, G: int) -> torch.Tensor:
        """Compute [len(a_indices), tr, G] block-diagonal Uo @ Gm for scale-group fits using only <= blk rows per tile."""
        blk = self.blk_size
        b_r = self.b_r
        Gm_g = self.Gm.view(self.m, ng, G)
        outs = []
        for ai, gi in zip(a_indices, g_indices):
            b0 = (ai // b_r) * blk
            k_loc = (ai % b_r + 1) * self.tr
            uo_tile = self.UoA_blk[ai : ai + 1, :, :k_loc]  # [1, tr, k_loc]
            gm_tile = Gm_g[b0 : b0 + k_loc, gi, :].unsqueeze(0)  # [1, k_loc, G]
            outs.append(torch.bmm(uo_tile, gm_tile))
        return torch.cat(outs, dim=0)

    def _blk_bmm_wavefront(self, a0: int, a1: int, s: int) -> torch.Tensor:
        """Compute [T, tr, d] block-diagonal Uo @ Gm across wavefront tiles a0..a1 (ascending a), grouped by 128-row block.
        Collapses all full 128-row blocks into one zero-copy strided batched matmul (bit-identical to per-block bmm)."""
        blk = self.blk_size
        b_r = self.b_r
        Gm_c = self.Gm.view(self.m, self.C, self.d)
        parts = []
        cur = a0
        # Leading partial block (if a0 does not start on a block boundary)
        if cur % b_r != 0:
            bid = cur // b_r
            end = min(a1, (bid + 1) * b_r - 1)
            b0 = bid * blk
            k_loc = (end % b_r + 1) * self.tr
            c_hi_b = s - cur
            c_lo_b = s - end
            uo_rev = self.UoA_blk[cur : end + 1, :, :k_loc].flip(0)
            gm_asc = Gm_c[b0 : b0 + k_loc, c_lo_b : c_hi_b + 1, :].permute(1, 0, 2)
            parts.append(torch.bmm(uo_rev, gm_asc).flip(0))
            cur = end + 1
        # Middle full blocks: one batched strided matmul across all full blocks
        if cur <= a1 and (a1 - cur + 1) >= b_r:
            fb0 = cur // b_r
            nf = (a1 - cur + 1) // b_r
            d = self.d
            c_start = s - fb0 * b_r - (b_r - 1)
            gm_full = torch.as_strided(
                self.Gm,
                size=(nf, b_r, blk, d),
                stride=((blk * self.C - b_r) * d, d, self.C * d, 1),
                storage_offset=(fb0 * blk * self.C + c_start) * d,
            )
            uo_full = self.UoA_blk_rev[fb0 : fb0 + nf]
            parts.append(torch.matmul(uo_full, gm_full).flip(1).reshape(nf * b_r, self.tr, d))
            cur += nf * b_r
        # Trailing partial block (if a1 ends mid-block)
        if cur <= a1:
            bid = cur // b_r
            end = a1
            b0 = bid * blk
            k_loc = (end % b_r + 1) * self.tr
            c_hi_b = s - cur
            c_lo_b = s - end
            uo_rev = self.UoA_blk[cur : end + 1, :, :k_loc].flip(0)
            gm_asc = Gm_c[b0 : b0 + k_loc, c_lo_b : c_hi_b + 1, :].permute(1, 0, 2)
            parts.append(torch.bmm(uo_rev, gm_asc).flip(0))
        return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]

    def _wavefront_target(self, a0: int, a1: int, c_hi: int, c_lo: int, s: int, use_blk: bool,
                          UoA_rev: torch.Tensor | None, kmax: int) -> torch.Tensor:
        """Compute X = W_diag - UoA @ Gm preserving exact per-tile memory strides of W4[a, :, c, :] - bmm(...)
        for both row-major and column-major rotated weights (0-ULP cuBLAS parity, zero index_kernel gather)."""
        T, tr, d, C, m = a1 + 1 - a0, self.tr, self.d, self.C, self.m
        if self._w_row_major:
            W_diag = torch.as_strided(
                self.W,
                size=(T, tr, d),
                stride=(self._w_tile_stride, self._w_row_stride, 1),
                storage_offset=(a0 * tr * C + c_hi) * d,
            )
            bmm_out = (
                self._blk_bmm_wavefront(a0, a1, s)
                if use_blk
                else torch.bmm(UoA_rev, self.Gm[:kmax].view(kmax, C, d)[:, c_lo:c_hi + 1, :].permute(1, 0, 2)).flip(0)
            )
            return torch.sub(W_diag, bmm_out, out=bmm_out)
        if self._w_col_major:
            W_diag_rev = torch.as_strided(
                self.W,
                size=(T, tr, d),
                stride=(self._w_col_tile_stride, 1, m),
                storage_offset=a1 * tr + c_lo * d * m,
            )
            X_buf = torch.empty((T, d, tr), device=self.W.device, dtype=self.W.dtype).transpose(1, 2)
            if use_blk:
                bmm_out = self._blk_bmm_wavefront(a0, a1, s)
                torch.sub(W_diag_rev.flip(0), bmm_out, out=X_buf)
                return X_buf
            bmm_raw = torch.bmm(UoA_rev, self.Gm[:kmax].view(kmax, C, d)[:, c_lo:c_hi + 1, :].permute(1, 0, 2))
            torch.sub(W_diag_rev, bmm_raw, out=X_buf)
            return X_buf.transpose(1, 2).flip(0).transpose(1, 2)
        a = self.ar_R[a0:a1 + 1]
        c = s - a
        bmm_out = (
            self._blk_bmm_wavefront(a0, a1, s)
            if use_blk
            else torch.bmm(UoA_rev, self.Gm[:kmax].view(kmax, C, d)[:, c_lo:c_hi + 1, :].permute(1, 0, 2)).flip(0)
        )
        return self.W4[a, :, c, :] - bmm_out

    def _prepare_ng1(self, s: int, *, defer_fit: bool = False):
        """Fast path for row-grouped codes (ng == 1): zero gidx/rows/c allocations, zero-copy W diagonal view,
        and optional deferred fit_group target Xg so _lockstep can batch fit_group across all active jobs."""
        R, C, tr, d = self.R, self.C, self.tr, self.d
        a0, a1 = max(0, s - (C - 1)), min(R - 1, s)
        c_hi = s - a0
        c_lo = s - a1
        a_sl = slice(a0, a1 + 1)
        use_blk = self.blk_size is not None
        ts_ext = self._ts_ext
        UoA_rev = None
        kmax = 0
        if not use_blk and ts_ext is None:
            a_rev_sl = slice(R - 1 - a1, R - a0)
            kmax = (a1 + 1) * tr  # U_o[:, r] is zero below row block r
            UoA_rev = self.UoA_all_rev[a_rev_sl, :, :kmax]  # [T, tr, kmax] in reversed a order (a1..a0), zero-copy!
        Xg_defer = None
        if s < R:
            r_start = s * tr
            if use_blk:
                Fg = self._blk_bmm_groups([s], [0], 1, self.n)
                Xg = (self.W[r_start:r_start + tr].unsqueeze(0) - Fg).reshape(-1, self.n)
            elif ts_ext is not None:
                if s == 0:
                    Xg = self.W[:tr]
                else:
                    Xg = ts_ext.twosided_step1_fg(
                        self.W[r_start:r_start + tr].unsqueeze(0),
                        self.UoA_all_rev[R - 1 - s].unsqueeze(0),
                        self._gm_col,
                        r_start,
                        self._ts_uoa_cm,
                    ).reshape(tr, self.n)
            else:
                Fg = torch.bmm(UoA_rev[0:1], self.Gm[:kmax].unsqueeze(0))  # [1, tr, n]
                Xg = (self.W[r_start:r_start + tr].unsqueeze(0) - Fg).reshape(-1, self.n)
            if defer_fit:
                Xg_defer = Xg
            else:
                q = self.q
                q.fit_group(Xg, 0)
                dev = self.W.device
                for k in _STATE_ATTRS:
                    v = getattr(q, k, None)
                    if isinstance(v, torch.Tensor) and v.dim() == 2 and v.shape[0] == tr:
                        if k not in self.state:
                            self.state[k] = torch.zeros(self.m, 1, device=dev, dtype=v.dtype)
                        self.state[k][r_start:r_start + tr, 0] = v[:, 0]
        if ts_ext is not None:
            X = ts_ext.twosided_step2_wavefront(
                self.W.view(R, 1, tr, self.n),
                self.UoA_all_rev.unsqueeze(1),
                self._gm_col,
                a0,
                c_hi,
                a1 + 1 - a0,
                self._ts_uoa_cm,
            ).squeeze(1)
        else:
            X = self._wavefront_target(a0, a1, c_hi, c_lo, s, use_blk, UoA_rev, kmax)
        c_rev_sl = slice(C - 1 - c_hi, C - c_lo)
        self.cur = (s, a0, a1, c_hi, c_lo, a_sl, c_rev_sl)
        if defer_fit:
            return X, Xg_defer
        row_sl = slice(a0 * tr, (a1 + 1) * tr)
        st = {k: v[row_sl] for k, v in self.state.items()}
        return X, st

    def prepare(self, s):
        """Targets of wavefront s: X [T, tr, d] and the per-row quantiser state {attr: [T*tr, 1]}."""
        if self.ng == 1:
            return self._prepare_ng1(s, defer_fit=False)
        R, C, tr, d, G, ng, gt, q = self.R, self.C, self.tr, self.d, self.G, self.ng, self.gt, self.q
        dev = self.W.device
        a0, a1 = max(0, s - (C - 1)), min(R - 1, s)
        a_sl = slice(a0, a1 + 1)
        a = self.ar_R[a_sl]
        c = s - a
        T = a1 + 1 - a0
        c_l = [s - x for x in range(a0, a1 + 1)]   # = c on the host (no device read: Search4bit)
        rows = (a.unsqueeze(1) * tr + self.ar).flatten()  # [T*tr]
        use_blk = self.blk_size is not None
        UoA_rev = None
        kmax = 0
        if not use_blk:
            a_rev_sl = slice(R - 1 - a1, R - a0)
            kmax = (a1 + 1) * tr  # U_o[:, r] is zero below row block r
            UoA_rev = self.UoA_all_rev[a_rev_sl, :, :kmax]  # [T, tr, kmax] in reversed a order (a1..a0), zero-copy!
        # scale groups starting at these tiles: fitted on the current target of the whole group
        gs = [i for i, cc in enumerate(c_l) if cc % gt == 0]
        if gs:
            gi_l = [c_l[i] // gt for i in gs]
            if len(gs) == 1:
                # A3-A4: fast path skipping per-wavefront pin_memory() + H2D index staging (bit-exact!)
                i0, g0 = gs[0], gi_l[0]
                if use_blk:
                    Fg = self._blk_bmm_groups([a0 + i0], [g0], ng, G)
                else:
                    rev_i0 = T - 1 - i0
                    Gg = self.Gm[:kmax].view(kmax, ng, G)[:, g0, :].unsqueeze(0)  # [1, kmax, G]
                    Fg = torch.bmm(UoA_rev[rev_i0:rev_i0 + 1], Gg)  # [1, tr, G]
                Wg = self.W.view(R, tr, ng, G)[a0 + i0:a0 + i0 + 1, :, g0, :]
                Xg = (Wg - Fg).reshape(-1, G)
                q.fit_group(Xg, g0 * G)
                r_start = (a0 + i0) * tr
                for k in _STATE_ATTRS:
                    v = getattr(q, k, None)
                    if isinstance(v, torch.Tensor) and v.dim() == 2 and v.shape[0] == Xg.shape[0]:
                        if k not in self.state:
                            self.state[k] = torch.zeros(self.m, ng, device=dev, dtype=v.dtype)
                        self.state[k][r_start:r_start + tr, g0] = v[:, 0]
            else:
                gi = _dev_index(gi_l, dev)
                sel = _dev_index(gs, dev)
                if use_blk:
                    Fg = self._blk_bmm_groups([a0 + i for i in gs], gi_l, ng, G)
                else:
                    sel_rev = _dev_index([T - 1 - i for i in gs], dev)
                    Gg = self.Gm[:kmax].view(kmax, ng, G)[:, gi, :].permute(1, 0, 2)  # [Tg, kmax, G]
                    Fg = torch.bmm(UoA_rev[sel_rev], Gg)  # [Tg, tr, G]
                Wg = self.W.view(R, tr, ng, G)[a[sel], :, gi, :]
                Xg = (Wg - Fg).reshape(-1, G)
                q.fit_group(Xg, gi_l[0] * G)
                grow = rows.view(T, tr)[sel].flatten()
                for k in _STATE_ATTRS:
                    v = getattr(q, k, None)
                    if isinstance(v, torch.Tensor) and v.dim() == 2 and v.shape[0] == Xg.shape[0]:
                        if k not in self.state:
                            self.state[k] = torch.zeros(self.m, ng, device=dev, dtype=v.dtype)
                        self.state[k][grow, gi.repeat_interleave(tr)] = v[:, 0]
        c_hi = s - a0
        c_lo = s - a1
        X = self._wavefront_target(a0, a1, c_hi, c_lo, s, use_blk, UoA_rev, kmax)
        gidx = (c // gt).repeat_interleave(tr)
        st = {k: v[rows, gidx].unsqueeze(1) for k, v in self.state.items()}
        c_rev_sl = slice(C - 1 - c_hi, C - c_lo)
        self.cur = (s, a0, a1, c_hi, c_lo, a_sl, c_rev_sl)
        return X, st

    def finish(self, X, Qt, states, diff=None):
        s, a0, a1, c_hi, c_min, a_sl, c_rev_sl = self.cur
        T = a1 + 1 - a0
        if self._w_row_major:
            torch.as_strided(
                self.Q,
                size=(T, self.tr, self.d),
                stride=(self._w_tile_stride, self._w_row_stride, 1),
                storage_offset=(a0 * self.tr * self.C + c_hi) * self.d,
            ).copy_(Qt)
        elif self._w_col_major:
            torch.as_strided(
                self.Q,
                size=(T, self.tr, self.d),
                stride=(self._w_col_tile_stride, 1, self.m),
                storage_offset=a1 * self.tr + c_min * self.d * self.m,
            ).copy_(Qt.flip(0))
        else:
            a = self.ar_R[a_sl]
            self.Q4[a, :, s - a, :] = Qt
        nsteps = states.shape[1]
        if self.states is None:
            self.states = torch.empty(self.R, self.C, nsteps, dtype=torch.int64, device=states.device)
        torch.as_strided(
            self.states,
            size=(T, nsteps),
            stride=((self.C - 1) * nsteps, 1),
            storage_offset=(a0 * self.C + c_hi) * nsteps,
        ).copy_(states)
        if s == self.steps - 1:
            return
        # Preserve exact col-major cuBLAS strides when X is col-major; reuse fused row-major diff when contiguous.
        err = diff if (diff is not None and X.is_contiguous()) else (X - Qt)
        if self._ts_ext is not None:
            c_rev0 = self.C - 1 - c_hi
            E = self._ts_ext.twosided_step5_compute_e(
                self.Uobinv_T.unsqueeze(1),
                err.contiguous(),
                self.Uibinv_rev.unsqueeze(1),
                a0,
                c_rev0,
                T,
            )
            self._ts_ext.twosided_step5_feedback(E, self.Ui3_rev[c_rev_sl], self._gm_col, a0, c_hi, T)
            return
        E = torch.bmm(torch.bmm(self.Uobinv_T[a_sl], err), self.Uibinv_rev[c_rev_sl])  # [T, tr, d]
        n_lo = c_min * self.d
        Gm_v = self.Gm.view(self.R, self.tr, self.n)
        if _ENABLE_TRI_FINISH and T >= 64 and (self.n - n_lo) >= 2048:
            # Upper-triangular Ui3_rev[c, :, :c*d] == 0: split wavefront into P sub-chunks with tighter n_lo_k.
            # Keeps K=16 and col-major inner strides (1, d) unchanged -> 0-bit identical to unchunked bmm.
            P = 16 if T >= 256 else (8 if T >= 128 else 4)
            max_chunk_t = (T + P - 1) // P
            if self._upd_buf is None or self._upd_buf.shape[0] < max_chunk_t:
                self._upd_buf = torch.empty((max_chunk_t, self.tr, self.n), dtype=self.W.dtype, device=self.W.device)
            c_rev0 = self.C - 1 - c_hi
            for k in range(P):
                t0 = (T * k) // P
                t1 = (T * (k + 1)) // P
                if t0 >= t1:
                    continue
                n_lo_k = (c_hi - (t1 - 1)) * self.d
                out_k = self._upd_buf[: t1 - t0, :, : self.n - n_lo_k]
                torch.bmm(E[t0:t1], self.Ui3_rev[c_rev0 + t0 : c_rev0 + t1, :, n_lo_k:], out=out_k)
                Gm_v[a0 + t0 : a0 + t1, :, n_lo_k:].add_(out_k)
        else:
            upd = torch.bmm(E, self.Ui3_rev[c_rev_sl, :, n_lo:])  # [T, tr, n - n_lo] (zero-copy view!)
            Gm_v[a_sl, :, n_lo:] += upd


_ENABLE_TRI_FINISH = True
_ENABLE_BATCHED_2S = True


# Keep the full lockstep batch together on one CUDA stream so fused trellis encoders and batched wavefront
# GEMMs saturate all SMs without halving batch sizes.
PIPE_GROUPS = 1


def _lockstep(jobs, tr: int, *, in_pipelined: bool = False):
    """wavefronts of `jobs` in lockstep: wavefront s of every matrix quantised in one call of jobs[0]'s quantiser"""
    from fitq.convert.enc import pmvit
    from fitq.convert.trellis import AsyncAmpGuard, _TileTrellisQuantizer
    from fitq.convert.twosided_batched import can_batch_twosided_jobs, run_batched_lockstep

    if _ENABLE_BATCHED_2S and can_batch_twosided_jobs(jobs):
        run_batched_lockstep(jobs, tr, in_pipelined=in_pipelined)
        return
    for j in jobs:
        if hasattr(j, "_ensure_uoa"):
            j._ensure_uoa()
        if hasattr(j, "_enable_cuda_ts"):
            j._enable_cuda_ts()

    q0 = jobs[0].q
    d = jobs[0].d
    is_tile = type(q0).fit_group is _TileTrellisQuantizer.fit_group
    can_batch_fit = (
        len(jobs) > 1
        and is_tile
        and all(j.ng == 1 and type(j.q).fit_group is _TileTrellisQuantizer.fit_group for j in jobs)
    )
    if can_batch_fit:
        for j in jobs:
            dev = j.W.device
            if "s" not in j.state:
                j.state["s"] = torch.zeros(j.m, 1, device=dev, dtype=torch.float32)
            if "_floored_nz" not in j.state:
                j.state["_floored_nz"] = torch.zeros(j.m, 1, device=dev, dtype=torch.bool)
    max_R = max(j.R for j in jobs)
    with pmvit.deferred_status(every=32, allow_split_microbatch=(len(jobs) == 1 and not in_pipelined)) as dctx:
        guard = AsyncAmpGuard(dctx, jobs[0].W.device) if is_tile else None
        if guard is not None:
            for j in jobs:
                j.q._amp_guard = guard
        try:
            for s in range(max(j.steps for j in jobs)):
                if guard is not None and s == max_R:
                    guard.mark_fits_done()
                act = [j for j in jobs if s < j.steps]
                if can_batch_fit:
                    Xs = []
                    by_width: dict[int, list[tuple[_Job, torch.Tensor]]] = {}
                    for j in act:
                        Xj, Xg = j._prepare_ng1(s, defer_fit=True)
                        Xs.append(Xj)
                        if Xg is not None:
                            by_width.setdefault(Xg.shape[1], []).append((j, Xg))
                    for grp in by_width.values():
                        if len(grp) == 1:
                            jg, Xg = grp[0]
                            jg.q.fit_group(Xg, 0)
                            r0 = s * tr
                            jg.state["s"][r0:r0 + tr, 0] = jg.q.s[:, 0]
                            jg.state["_floored_nz"][r0:r0 + tr, 0] = jg.q._floored_nz[:, 0]
                        else:
                            Xg_all = torch.cat([xg for _, xg in grp], dim=0)
                            segs = [(jg.q.tensor_name, tr) for jg, _ in grp]
                            q0.fit_group(Xg_all, 0, scale_segments=segs)
                            s_all = q0.s[:, 0]
                            fnz_all = q0._floored_nz[:, 0]
                            r0 = s * tr
                            off = 0
                            for jg, _ in grp:
                                jg.state["s"][r0:r0 + tr, 0] = s_all[off:off + tr]
                                jg.state["_floored_nz"][r0:r0 + tr, 0] = fnz_all[off:off + tr]
                                off += tr
                    X = torch.cat(Xs) if len(Xs) > 1 else Xs[0]
                    if len(act) == 1:
                        j0 = act[0]
                        a0, a1 = j0.cur[1], j0.cur[2]
                        rsl = slice(a0 * tr, (a1 + 1) * tr)
                        q0.s = j0.state["s"][rsl]
                        q0._floored_nz = j0.state["_floored_nz"][rsl]
                        if guard is not None:
                            q0._amp_segments = j0.q.tensor_name
                    else:
                        q0.s = torch.cat([j.state["s"][j.cur[1] * tr:(j.cur[2] + 1) * tr] for j in act])
                        q0._floored_nz = torch.cat([j.state["_floored_nz"][j.cur[1] * tr:(j.cur[2] + 1) * tr] for j in act])
                        if guard is not None:
                            q0._amp_segments = [(j.q.tensor_name, (j.cur[2] - j.cur[1] + 1) * tr) for j in act]
                    q0._has_floored_nz = False if (guard is not None and guard.all_fits_clean) else None
                else:
                    parts = [j.prepare(s) for j in act]
                    Xs = [p[0] for p in parts]
                    X = torch.cat(Xs) if len(Xs) > 1 else Xs[0]
                    if len(parts) == 1:
                        for k, v in parts[0][1].items():
                            setattr(q0, k, v)
                        if guard is not None:
                            q0._amp_segments = act[0].q.tensor_name
                    else:
                        keys = set(parts[0][1])
                        assert all(set(p[1]) == keys for p in parts), "quantiser state differs between matrices"
                        for k in keys:
                            setattr(q0, k, torch.cat([p[1][k] for p in parts]))
                        if guard is not None:
                            q0._amp_segments = [(j.q.tensor_name, p[0].shape[0] * tr) for j, p in zip(act, parts)]
                    if hasattr(q0, "_has_floored_nz"):
                        q0._has_floored_nz = False if (guard is not None and guard.all_fits_clean) else None
                T = X.shape[0]
                use_fused_diff = bool(
                    getattr(q0, "_supports_ldlq_fused", False)
                    and X.is_cuda
                    and any(s < j.steps - 1 and Xj.is_contiguous() for j, Xj in zip(act, Xs))
                )
                if use_fused_diff:
                    q0._ldlq_want_diff = True
                Qt = q0.quantize(X.reshape(T * tr, d), 0).view(T, tr, d)
                diff_all = getattr(q0, "last_diff", None) if use_fused_diff else None
                if use_fused_diff:
                    q0.last_diff = None
                if diff_all is not None:
                    diff_all = diff_all.view(T, tr, d)
                sts = q0.last_states
                o = 0
                for j, Xj in zip(act, Xs):
                    t = Xj.shape[0]
                    dj = None if (diff_all is None or not Xj.is_contiguous()) else diff_all[o:o + t]
                    j.finish(Xj, Qt[o:o + t], sts[o:o + t], diff=dj)
                    o += t
            if guard is not None:
                guard.mark_fits_done()
                guard.drain()
        finally:
            if guard is not None:
                for j in jobs:
                    j.q._amp_guard = None
                q0._amp_segments = None


def _quantizer_group_key(q):
    """Canonical value-equality grouping key for lockstep batching (independent of CodeChoice object identity)."""
    fn = getattr(q, "batch_key", None)
    if callable(fn):
        return fn()
    return type(q)


def _contiguous_stack_view(tensors: list[torch.Tensor]) -> torch.Tensor | None:
    """Return a zero-copy ``[B, D, D]`` view when ``tensors`` are already contiguous slices of one backing buffer."""
    B = len(tensors)
    if B == 0:
        return None
    t0 = tensors[0]
    if t0.dim() != 2 or not t0.is_contiguous():
        return None
    m, n = int(t0.shape[0]), int(t0.shape[1])
    if m == 0 or n == 0:
        return None
    stride_b = m * n
    elem_b = t0.element_size()
    base_ptr = t0.data_ptr()
    stor_ptr = t0.untyped_storage().data_ptr()
    dev, dt = t0.device, t0.dtype
    for i in range(1, B):
        ti = tensors[i]
        if (
            ti.device != dev
            or ti.dtype != dt
            or ti.shape != (m, n)
            or not ti.is_contiguous()
            or ti.untyped_storage().data_ptr() != stor_ptr
            or ti.data_ptr() != base_ptr + i * stride_b * elem_b
        ):
            return None
    return torch.as_strided(t0, size=(B, m, n), stride=(stride_b, n, 1))


def _batch_hinv_out2_chunk_try(entries: list[tuple[int, torch.Tensor, str]]) -> list[tuple[int, torch.Tensor]]:
    mats = [e[1] for e in entries]
    stacked = _contiguous_stack_view(mats)
    if stacked is None:
        stacked = torch.stack(mats, dim=0)
    Uos = hinv_chol_batch(stacked, [e[2] for e in entries], out_dtype=torch.float32)
    del stacked
    m = int(Uos.shape[1])
    # Zero-copy slice handoff when Uos already carries col-major inner stride (1, m).
    if Uos.stride(-2) == 1 and (m <= 1 or Uos.stride(-1) == m):
        return [(oid, Uos[i]) for i, (oid, _, _) in enumerate(entries)]
    cm_buf = torch.empty(Uos.shape, dtype=Uos.dtype, device=Uos.device).transpose(-1, -2)
    cm_buf.copy_(Uos)
    del Uos
    return [(oid, cm_buf[i]) for i, (oid, _, _) in enumerate(entries)]


def _batch_hinv_out3_chunk_try(
    entries: list[tuple[int, torch.Tensor, str]], nb_o: int, blk_o: int
) -> list[tuple[int, torch.Tensor]]:
    stacked = torch.cat([e[1] for e in entries], dim=0)
    labels = [e[2] for e in entries for _ in range(nb_o)]
    Uos = hinv_chol_batch(stacked, labels, out_dtype=torch.float32).view(len(entries), nb_o, blk_o, blk_o)
    del stacked
    res = [(oid, Uos[i].clone()) for i, (oid, _, _) in enumerate(entries)]
    del Uos
    return res


def _batch_precompute_ldlq2_multi(
    specs_list: list, damp: float
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], dict[int, torch.Tensor]]:
    """Batch same-shape CUDA input/output Cholesky factors in an isolated frame so temporaries release immediately."""
    batched_in: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    batched_out: dict[int, torch.Tensor] = {}
    if len(specs_list) <= 1:
        return batched_in, batched_out
    in_groups: dict[tuple, list[tuple[int, torch.Tensor, str]]] = {}
    seen_in: set[int] = set()
    out2_groups: dict[tuple, list[tuple[int, torch.Tensor, str]]] = {}
    out3_groups: dict[tuple, list[tuple[int, torch.Tensor, str]]] = {}
    seen_out: set[int] = set()
    for sp in specs_list:
        W_sp, H_sp, Hop_sp, q_sp, what_sp = sp[0], sp[1], sp[2], sp[3], sp[4]
        pin = sp[5] if len(sp) > 5 else None
        pout = sp[6] if len(sp) > 6 else None
        d_sp = getattr(q_sp, "block_cols", 16)
        if pin is None and id(H_sp) not in seen_in:
            seen_in.add(id(H_sp))
            if (
                H_sp.device.type == "cuda"
                and H_sp.dim() == 2
                and H_sp.shape[0] == H_sp.shape[1]
                and H_sp.shape[0] == W_sp.shape[1]
                and H_sp.shape[0] % d_sp == 0
            ):
                in_groups.setdefault((H_sp.device, int(H_sp.shape[0]), d_sp), []).append((id(H_sp), H_sp, what_sp))
        if pout is None and Hop_sp is not None and id(Hop_sp) not in seen_out:
            seen_out.add(id(Hop_sp))
            if Hop_sp.device.type == "cuda":
                if Hop_sp.dim() == 2 and Hop_sp.shape[0] == Hop_sp.shape[1] == W_sp.shape[0]:
                    out2_groups.setdefault((Hop_sp.device, int(Hop_sp.shape[0])), []).append(
                        (id(Hop_sp), Hop_sp, f"{what_sp}: output factor")
                    )
                elif (
                    Hop_sp.dim() == 3
                    and Hop_sp.shape[1] == Hop_sp.shape[2]
                    and Hop_sp.shape[0] * Hop_sp.shape[1] == W_sp.shape[0]
                ):
                    out3_groups.setdefault(
                        (Hop_sp.device, int(Hop_sp.shape[0]), int(Hop_sp.shape[1])), []
                    ).append((id(Hop_sp), Hop_sp, f"{what_sp}: output factor"))
    for (_, _, d_sp), entries in in_groups.items():
        if len(entries) >= 2:
            pres = precompute_twosided_in_batch(
                [e[1] for e in entries], damp, d=d_sp, whats=[e[2] for e in entries]
            )
            for (hid, _, _), pre in zip(entries, pres):
                batched_in[hid] = pre
    for (dev_o, m_o), entries in out2_groups.items():
        if len(entries) >= 2:
            out_bytes = len(entries) * m_o * m_o * 4
            chunk_b = _cuda_batch_chunk_size(dev_o, len(entries), m_o, extra_mult=4.5, out_bytes_total=out_bytes)
            for s0 in range(0, len(entries), chunk_b):
                sub = entries[s0:s0 + chunk_b]
                if len(sub) == 1:
                    oid, hop_i, lbl_i = sub[0]
                    batched_out[oid] = hinv_chol(hop_i, lbl_i, out_dtype=torch.float32)
                    continue
                oom = False
                chunk_res = None
                try:
                    chunk_res = _batch_hinv_out2_chunk_try(sub)
                except BaseException as e:
                    if is_oom_error(e):
                        oom = True
                    else:
                        raise
                if oom:
                    print(
                        f"  [ldlq2_multi] GPU OOM batching {len(sub)}x({m_o},{m_o}) output factors; "
                        f"falling back to per-item hinv_chol",
                        flush=True,
                    )
                    torch.cuda.empty_cache()
                    for oid, hop_i, lbl_i in sub:
                        batched_out[oid] = hinv_chol(hop_i, lbl_i, out_dtype=torch.float32)
                else:
                    assert chunk_res is not None
                    for oid, u_i in chunk_res:
                        batched_out[oid] = u_i
    for (dev_o, nb_o, blk_o), entries in out3_groups.items():
        if len(entries) >= 2:
            out_bytes = len(entries) * nb_o * blk_o * blk_o * 4
            # Effective per-entry FP64 budget is nb_o blocks of size blk_o x blk_o
            mat_b = max(1, nb_o * blk_o * blk_o * 8)
            avail_b = _cuda_avail_bytes(dev_o)
            usable = max(0, int(0.65 * avail_b) - out_bytes)
            chunk_b = max(1, min(len(entries), usable // max(1, int(4.5 * mat_b))))
            for s0 in range(0, len(entries), chunk_b):
                sub = entries[s0:s0 + chunk_b]
                if len(sub) == 1:
                    oid, hop_i, lbl_i = sub[0]
                    batched_out[oid] = hinv_chol(hop_i, lbl_i, out_dtype=torch.float32)
                    continue
                oom = False
                chunk_res = None
                try:
                    chunk_res = _batch_hinv_out3_chunk_try(sub, nb_o, blk_o)
                except BaseException as e:
                    if is_oom_error(e):
                        oom = True
                    else:
                        raise
                if oom:
                    print(
                        f"  [ldlq2_multi] GPU OOM batching {len(sub)}x({nb_o},{blk_o},{blk_o}) block output factors; "
                        f"falling back to per-item hinv_chol",
                        flush=True,
                    )
                    torch.cuda.empty_cache()
                    for oid, hop_i, lbl_i in sub:
                        batched_out[oid] = hinv_chol(hop_i, lbl_i, out_dtype=torch.float32)
                else:
                    assert chunk_res is not None
                    for oid, u_i in chunk_res:
                        batched_out[oid] = u_i
    return batched_in, batched_out


def _can_batch_validation(specs, inputs, outputs):
    if len(specs) < 2 or not specs[0][0].is_cuda:
        return False
    from fitq.convert.trellis import _TileTrellisQuantizer
    w, _, hop, q = specs[0][:4]
    out0 = specs[0][6] if (len(specs[0]) > 6 and specs[0][6] is not None) else outputs.get(id(hop))
    if out0 is None:
        return False
    for sp in specs:
        factors = inputs.get(id(sp[1]))
        out = sp[6] if (len(sp) > 6 and sp[6] is not None) else outputs.get(id(sp[2]))
        if ((len(sp) > 5 and sp[5] is not None) or factors is None or len(factors) != 4
                or out is None or sp[0].shape != w.shape or out.shape != out0.shape
                or type(sp[3]) is not type(q) or type(q).__module__ != "fitq.format.codes"
                or not isinstance(q, _TileTrellisQuantizer)
                or any(t is None or t.device != w.device for t in (sp[0], sp[1], *factors, out))):
            return False
    return True


def _check_pending(pending):
    if not pending:
        return
    # Construction can throw after the weight check but before factor checks.
    flags = torch.stack([torch.stack(row + [row[0]] * (6 - len(row))) for _, row in pending]).cpu().tolist()
    for (what, _), row in zip(pending, flags):
        if not row[0]:
            raise ValueError(f"{what}: weight matrix contains non-finite values")
        if not all(row[1:]):
            raise ValueError(f"{what}: non-finite two-sided Hessian factor")


def _downcast_or_drop_hop_for_refit(items: list) -> None:
    """Downcast FP64 ``Hop`` -> FP32 (or drop when ``srow_refit`` is off) after FP64 Cholesky finishes.

    ``refit_row_scales`` and ``batch_refit_twosided_scales`` immediately cast ``H_out`` to FP32, so
    releasing FP64 ``Hop`` before ``_lockstep`` halves live ``Hop`` VRAM with 0-bit parity.
    """
    for it in items:
        hop = it.Hop
        if hop is None:
            continue
        q = it.q
        need_refit = bool(getattr(q, "fp32_scales", False) and getattr(q, "srow_refit", False))
        if not need_refit:
            it.Hop = None
        elif hop.dtype == torch.float64 and hop.dim() == 2 and hop.shape[0] <= 16384:
            it.Hop = hop.to(dtype=torch.float32)
        elif hop.dtype == torch.float64 and hop.dim() == 2 and hop.shape[0] > 16384:
            it.Hop = None


def ldlq2_multi(specs, damp: float, tr: int = 16, *, _in_multistream: bool = False, _release_hop_items=None):
    """Two-sided block LDLQ of several matrices in lockstep: wavefront s of every matrix is quantised in one call of
    one quantiser (same code; per-row scale state passed along). specs: list of (W, H_in, H_out prepared
    (fp64, see prepare_hout / prepare_hout_blocks), q, what[, precomputed_in[, precomputed_out]]). Returns per matrix
    (Q fp32, states [R, C, nsteps] int64, row scales [m] fp32)."""
    specs_list = list(specs)
    batched_in, batched_out = _batch_precompute_ldlq2_multi(specs_list, damp)

    jobs = []
    pending = [] if _can_batch_validation(specs_list, batched_in, batched_out) else None
    defer_uoa = bool(specs_list and specs_list[0][0].is_cuda)
    try:
        for i in range(len(specs_list)):
            sp = specs_list[i]
            specs_list[i] = None
            pin = sp[5] if (len(sp) > 5 and sp[5] is not None) else batched_in.get(id(sp[1]))
            pout = sp[6] if (len(sp) > 6 and sp[6] is not None) else (batched_out.get(id(sp[2])) if sp[2] is not None else None)
            jobs.append(
                _Job(
                    sp[0], sp[1], sp[2], sp[3], damp, tr, sp[4],
                    precomputed_in=pin, precomputed_out=pout, pending=pending, defer_uoa=defer_uoa,
                )
            )
            del sp, pin, pout
    finally:
        _check_pending(pending)
    batched_in.clear()
    batched_out.clear()
    del specs_list
    if _release_hop_items is not None:
        _downcast_or_drop_hop_for_refit(_release_hop_items)
    k0 = _quantizer_group_key(jobs[0].q)
    for j in jobs[1:]:
        assert _quantizer_group_key(j.q) == k0 and j.d == jobs[0].d
    _lockstep(jobs, tr, in_pipelined=_in_multistream)
    return [(j.Q, j.states, j.state["s"][:, 0].clone()) for j in jobs]


def proxy2(W, Q, H, Ho) -> float:
    """Relative two-sided error tr(H_o dW H dW^T) / tr(H_o W H W^T) (undamped H; scale-invariant in H_o)."""
    dW = (W - Q).float()
    Hf, Hof = H.float(), Ho.float()
    num = ((dW @ Hf) * (Hof @ dW)).sum()
    den = ((W.float() @ Hf) * (Hof @ W.float())).sum()
    return float(num / den.clamp_min(1e-30))


def proxy2_blocks(W, Q, H, Hob) -> float:
    """Relative two-sided error for block-diagonal H_o [nb, b, b] (normalised to mean diagonal 1, matching proxy2)."""
    dW = (W - Q).float()
    Wf, Hf = W.float(), H.float()
    Hob_f = Hob.float()
    Hon_b = Hob_f / torch.diagonal(Hob_f, dim1=-2, dim2=-1).mean().clamp_min(1e-30)
    nb, b, _ = Hon_b.shape
    n = Wf.shape[1]
    HodW = torch.bmm(Hon_b, dW.view(nb, b, n)).view_as(dW)
    HoW = torch.bmm(Hon_b, Wf.view(nb, b, n)).view_as(Wf)
    num = ((dW @ Hf) * HodW).sum()
    den = ((Wf @ Hf) * HoW).sum()
    return float(num / den.clamp_min(1e-30))


# ----------------------------------------------------------------------------------------------------------------------
# the one entry point
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Item:
    """One matrix to round. W, H: rotated weight [m, n] and rotated input Hessian [n, n] (undamped); Hop: prepared,
    rotated output factor [m, m] fp64 (two-sided) or None (one-sided); q: a fresh quantiser; group: items with the same
    group and H are rounded as one stacked matrix when one-sided and the quantiser is row-separable (identical result,
    fewer calls; legacy model.quantize_layer's rule)."""
    name: str
    W: torch.Tensor
    H: torch.Tensor
    q: object
    Hop: torch.Tensor | None = None
    group: str | None = None
    precomputed_in: tuple[torch.Tensor, ...] | None = None
    consume_w: bool = False
    precomputed_out: torch.Tensor | None = None
    precomputed_ldlq: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None


@dataclass
class Result:
    Q: torch.Tensor                     # dequantised, rotated basis, fp32 [m, n]
    s: torch.Tensor                     # row scales actually used, fp32 [m] (fp16-exact)
    states: torch.Tensor | None = None  # packed codes: tile states [m/16, n/16, nsteps] int64
    u8: torch.Tensor | None = None      # plain 8-bit: codes [m, n] uint8
    twosided: bool = False
    sec: float = 0.0
    info: dict = field(default_factory=dict)


class _Capture:
    """Wraps a quantiser's quantize() during one-sided LDLQ to record the stored form per column block (`record`: the
    same for a block quantised in a lockstep call)."""

    def __init__(self, q, m, n):
        self.q, self.m, self.n = q, m, n
        self.states = None
        self.u8 = None
        orig = q.quantize
        self._previous = {key: vars(q)[key] for key in ("quantize", "_capture") if key in vars(q)}

        def quantize(Wb, b0):
            out = orig(Wb, b0)
            self.record(Wb, b0)
            return out

        quantize._fitq_capture_wrap = orig
        q.quantize = quantize
        q._capture = self

    def close(self):
        if self._previous is None:
            return
        for key in ("quantize", "_capture"):
            if key in self._previous:
                setattr(self.q, key, self._previous[key])
            else:
                vars(self.q).pop(key, None)
        self._previous = None
        self.states = self.u8 = self.q = None

    def record(self, Wb, b0):
        q, m, n = self.q, self.m, self.n
        st = getattr(q, "last_states", None)
        if st is not None:
            if self.states is None:
                self.states = torch.empty(m // 16, n // 16, st.shape[1], dtype=torch.int64, device=st.device)
            self.states[:, b0 // 16] = st.view(m // 16, Wb.shape[1] // 16, -1)[:, 0] if Wb.shape[1] == 16 \
                else _bad_width(Wb)
        u = getattr(q, "last_u", None)
        if u is not None:
            if self.u8 is None:
                self.u8 = torch.empty(m, n, dtype=torch.uint8, device=u.device)
            self.u8[:, b0:b0 + Wb.shape[1]] = u.to(torch.uint8)


def _bad_width(Wb):
    raise AssertionError(f"tile quantiser called on {Wb.shape[1]} columns (expected 16)")


def _row_scales(q, m):
    s = q.s
    if s.numel() != m:
        raise AssertionError(f"row scale state of shape {tuple(s.shape)} for {m} rows")
    return s.reshape(m).float().clone()


@torch.no_grad()
def round_items(items: list[Item], damp: float, lazy: int = 128, log=None) -> dict[str, Result]:
    """Rounds every item in storage order: the two-sided ones (Hop given) in lockstep (one quantiser call per
    wavefront), then the one-sided ones (stacked per group when row-separable). Returns {name: Result}."""
    out: dict[str, Result] = {}
    two = [it for it in items if it.Hop is not None or it.precomputed_out is not None]
    one = [it for it in items if it.Hop is None and it.precomputed_out is None]
    # Deduplicate input-side Cholesky + reversed block inverses across two-sided projections sharing the same H tensor
    # (e.g. q/k/v or gate/up sharing rotated Hq in round_dense): 0-bit identical and reduces peak VRAM.
    h_counts: dict[int, int] = {}
    for it in two:
        if it.precomputed_in is None:
            hid = id(it.H)
            h_counts[hid] = h_counts.get(hid, 0) + 1
    pre_in_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    # lockstep groups by canonical encoder value key (never fragile CodeChoice object identity)
    by_code: dict = {}
    for it in two:
        by_code.setdefault(_quantizer_group_key(it.q), []).append(it)
    parts = list(by_code.values())

    units: list[list[Item]] = []
    for it in one:
        it_key = _quantizer_group_key(it.q)
        grp = next((u for u in units if it.group is not None and u[0].group == it.group
                    and getattr(it.q, "row_separable", False) and getattr(u[0].q, "row_separable", False)
                    and _quantizer_group_key(u[0].q) == it_key),
                   None)
        if grp is None:
            units.append([it])
        else:
            grp.append(it)
    # rows are independent given H for a row-separable quantiser: a unit of several items = one stacked matrix,
    # identical result. Units sharing the same canonical encoder value key run in lockstep: one encoder call per
    # column block over all of them to maximise GPU utilisation; the others one by one
    batches: list[list[list[Item]]] = []
    batch_by_key: dict = {}
    for u in units:
        q0 = u[0].q
        if hasattr(type(q0), "quantize_many"):
            gkey = _quantizer_group_key(q0)
            b = batch_by_key.get(gkey)
            if b is None:
                b = [u]
                batch_by_key[gkey] = b
                batches.append(b)
            else:
                b.append(u)
        else:
            batches.append([u])

    # Multi-stream concurrent dispatch for independent under-saturated by_code groups and two/one overlap
    # (0-bit identical: every group runs the exact same arithmetic on its own persistent CUDA stream).
    from fitq.convert.pipe_accel import (
        estimate_one_batch_metrics,
        estimate_two_part_metrics,
        multistream_pack_enabled,
        plan_multistream_waves,
        run_multistream_wave,
    )

    n_groups_total = len(parts) + len(batches)
    use_ms = False
    ms_waves: list[list[dict]] = []
    ms_dev: torch.device | None = None
    if n_groups_total >= 2 and multistream_pack_enabled() and items and items[0].W.is_cuda:
        dev0 = items[0].W.device
        if all(it.W.device == dev0 for it in items):
            sm_cnt = max(1, int(torch.cuda.get_device_properties(dev0).multi_processor_count))
            max_grid = 4 * sm_cnt
            ms_tasks: list[dict] = []
            for pi, part in enumerate(parts):
                pt, ev = estimate_two_part_metrics(part)
                for it_p in part:
                    if it_p.Hop is None and it_p.precomputed_out is not None:
                        ev += int(it_p.precomputed_out.numel()) * 4
                ms_tasks.append({"kind": "two", "idx": pi, "part": part, "peak_tiles": pt, "est_vram": ev})
            for bi, b in enumerate(batches):
                pt, ev = estimate_one_batch_metrics(b)
                ms_tasks.append({"kind": "one", "idx": bi, "batch": b, "peak_tiles": pt, "est_vram": ev})
            ms_waves = plan_multistream_waves(
                ms_tasks,
                max_grid=max_grid,
                avail_vram_bytes=_cuda_avail_bytes(dev0),
            )
            if any(len(w) >= 2 for w in ms_waves):
                use_ms = True
                ms_dev = dev0

    if use_ms and ms_dev is not None:
        # Precompute shared two-sided input Cholesky factors on the main stream so side streams read them safely.
        for it in two:
            if it.precomputed_in is None:
                hid = id(it.H)
                if h_counts.get(hid, 0) >= 2 and hid not in pre_in_cache:
                    d_it = getattr(it.q, "block_cols", 16)
                    if d_it == 16 and it.H.dim() == 2 and it.H.shape[0] % d_it == 0:
                        pre_in_cache[hid] = precompute_twosided_in(it.H, damp, d=d_it, what=it.name)
        global_w_ptrs: dict[int, int] = {}
        for it in items:
            p = it.W.data_ptr()
            global_w_ptrs[p] = global_w_ptrs.get(p, 0) + 1

        def _exec_ms_task(task: dict, *, in_ms: bool) -> dict[str, Result]:
            t0 = time.time()
            local_out: dict[str, Result] = {}
            if task["kind"] == "two":
                part = task["part"]
                specs = []
                for it in part:
                    pin = it.precomputed_in if it.precomputed_in is not None else pre_in_cache.get(id(it.H))
                    specs.append((it.W, it.H, it.Hop, it.q, it.name, pin, it.precomputed_out))
                res_t = ldlq2_multi(specs, damp=damp, _in_multistream=in_ms, _release_hop_items=part)
                dt = time.time() - t0
                ntot = sum(it.W.numel() for it in part)
                from fitq.convert.expert_batch import batch_refit_twosided_scales

                refit_out = batch_refit_twosided_scales(part, res_t)
                for it, (_Q0, states, _s0), (Q, s) in zip(part, res_t, refit_out):
                    it.Hop = None
                    it.precomputed_out = None
                    local_out[it.name] = Result(Q=Q, s=s, states=states, twosided=True, sec=dt * it.W.numel() / ntot)
                return local_out

            b = task["batch"]
            with ExitStack() as stack:
                jobs, caps, job_inplace = [], [], []
                for u in b:
                    if len(u) == 1:
                        W = u[0].W
                        can_inplace = bool(u[0].consume_w) and global_w_ptrs.get(W.data_ptr(), 0) == 1
                    else:
                        W = torch.cat([it.W for it in u])
                        can_inplace = True
                    caps.append(_Capture(u[0].q, *W.shape))
                    stack.callback(caps[-1].close)
                    jobs.append((W, u[0].H, u[0].q, "+".join(it.name for it in u)))
                    job_inplace.append(can_inplace)
                if len(jobs) == 1:
                    W, H, q, what = jobs[0]
                    pre_one_ms = b[0][0].precomputed_ldlq
                    Qs = [ldlq(W, H, q, damp=damp, lazy=lazy, what=what, precomputed=pre_one_ms, inplace=job_inplace[0])]
                else:
                    cls = type(jobs[0][2])
                    cap_of = {id(c.q): c for c in caps}

                    def quantize_many(qs, wbs, cols):
                        outs = cls.quantize_many(qs, wbs, cols)
                        for q, wb, col in zip(qs, wbs, cols):
                            cap_of[id(q)].record(wb, col)
                        return outs

                    quantize_many._fitq_default_capture = cap_of
                    pre_map_ms = {
                        (id(u[0].H), getattr(u[0].q, "block_cols", 1)): u[0].precomputed_ldlq
                        for u in b if u[0].precomputed_ldlq is not None
                    }
                    Qs = ldlq_multi(
                        jobs, quantize_many, damp=damp, lazy=lazy, inplace=job_inplace,
                        precomputed_by_id=(pre_map_ms or None),
                    )
                dt = time.time() - t0
                ntot = sum(j[0].numel() for j in jobs)
                for u, (W, _, q, _), cap, Q in zip(b, jobs, caps, Qs):
                    m, n = W.shape
                    s_all = _row_scales(q, m)
                    r0 = 0
                    for it in u:
                        mi = it.W.shape[0]
                        local_out[it.name] = Result(
                            Q=Q[r0:r0 + mi],
                            s=s_all[r0:r0 + mi],
                            states=None if cap.states is None else cap.states[r0 // 16:(r0 + mi) // 16],
                            u8=None if cap.u8 is None else cap.u8[r0:r0 + mi],
                            sec=dt * mi * n / ntot,
                        )
                        r0 += mi
            return local_out

        def _ms_inputs(task: dict) -> list[torch.Tensor]:
            ts: list[torch.Tensor] = []
            if task["kind"] == "two":
                for it in task["part"]:
                    ts.extend([it.W, it.H])
                    if it.Hop is not None:
                        ts.append(it.Hop)
                    if it.precomputed_out is not None:
                        ts.append(it.precomputed_out)
                    pin = it.precomputed_in if it.precomputed_in is not None else pre_in_cache.get(id(it.H))
                    if pin is not None:
                        ts.extend(pin)
            else:
                for u in task["batch"]:
                    for it in u:
                        ts.extend([it.W, it.H])
            return ts

        def _ms_outputs(res_d: dict[str, Result]) -> list[torch.Tensor]:
            ts: list[torch.Tensor] = []
            for r in res_d.values():
                for t in (r.Q, r.s, r.states, r.u8):
                    if t is not None:
                        ts.append(t)
            return ts

        all_res: dict[str, Result] = {}
        try:
            for wave in ms_waves:
                if len(wave) == 1:
                    all_res.update(_exec_ms_task(wave[0], in_ms=False))
                else:
                    all_res.update(
                        run_multistream_wave(
                            wave,
                            ms_dev,
                            lambda t: _exec_ms_task(t, in_ms=True),
                            _ms_inputs,
                            _ms_outputs,
                        )
                    )
        finally:
            pre_in_cache.clear()
        for part in parts:
            for it in part:
                out[it.name] = all_res[it.name]
        for u in units:
            for it in u:
                out[it.name] = all_res[it.name]
        return out

    prefetcher: AsyncCholeskyPrefetcher | None = None
    prefetched_hids: set[int] = set()
    prefetched_oids: set[int] = set()

    def _submit_prefetch_for_part(next_part: list[Item]) -> None:
        nonlocal prefetcher
        for nit in next_part:
            if nit.precomputed_in is None:
                nhid = id(nit.H)
                if nhid not in pre_in_cache and nhid not in prefetched_hids:
                    d_n = getattr(nit.q, "block_cols", 16)
                    if (
                        d_n == 16
                        and nit.H.device.type == "cuda"
                        and nit.H.dim() == 2
                        and nit.H.shape[0] % d_n == 0
                        and should_use_cpu_cholesky(nit.H.device, int(nit.H.shape[0]), for_async_prefetch=True)
                    ):
                        if prefetcher is None:
                            prefetcher = AsyncCholeskyPrefetcher(max_workers=1, max_inflight=2, device=nit.H.device)
                        est_in_b = int(nit.H.numel()) * 4
                        if prefetcher.can_prefetch(est_in_b, device=nit.H.device):
                            h_cpu = copy_to_cpu_pinned(nit.H.detach())
                            if prefetcher.submit(
                                ("in", nhid), precompute_twosided_in, h_cpu, damp, d_n, nit.name,
                                est_vram_bytes=est_in_b, device=nit.H.device,
                            ):
                                prefetched_hids.add(nhid)
            if nit.precomputed_out is None and nit.Hop is not None and nit.Hop.dim() == 2:
                noid = id(nit.Hop)
                if (
                    noid not in prefetched_oids
                    and nit.Hop.device.type == "cuda"
                    and should_use_cpu_cholesky(nit.Hop.device, int(nit.Hop.shape[0]), for_async_prefetch=True)
                ):
                    if prefetcher is None:
                        prefetcher = AsyncCholeskyPrefetcher(max_workers=1, max_inflight=2, device=nit.Hop.device)
                    if prefetcher.submit_dense_hinv(
                        ("out", noid), nit.Hop, what=f"{nit.name}: output factor",
                        out_dtype=torch.float32, target_device=nit.Hop.device, err_cls=HessianError,
                    ):
                        prefetched_oids.add(noid)

    try:
        for pi, part in enumerate(parts):
            t0 = time.time()
            specs = []
            for it in part:
                pin = it.precomputed_in
                if pin is None:
                    hid = id(it.H)
                    if hid in pre_in_cache:
                        pin = pre_in_cache[hid]
                    elif hid in prefetched_hids and prefetcher is not None:
                        dead_c, ui_c, uib_c, _ui3_c = prefetcher.get(("in", hid))
                        prefetched_hids.discard(hid)
                        dev_h = it.H.device
                        ui_d = copy_to_gpu_pinned(ui_c, dev_h, col_major=True)
                        d_i = getattr(it.q, "block_cols", 16)
                        nb_i = int(ui_d.shape[0]) // d_i
                        uib_d = copy_to_gpu_pinned(uib_c, dev_h, col_major=True)
                        ui3_d = ui_d.view(nb_i, d_i, int(ui_d.shape[0])).flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
                        pin = (dead_c.to(dev_h), ui_d, uib_d, ui3_d)
                        if h_counts.get(hid, 0) >= 2:
                            pre_in_cache[hid] = pin
                    elif h_counts.get(hid, 0) >= 2:
                        d_it = getattr(it.q, "block_cols", 16)
                        if d_it == 16 and it.H.dim() == 2 and it.H.shape[0] % d_it == 0:
                            pre_in_cache[hid] = precompute_twosided_in(it.H, damp, d=d_it, what=it.name)
                        pin = pre_in_cache.get(hid)
                pout = it.precomputed_out
                if pout is None and it.Hop is not None:
                    oid = id(it.Hop)
                    if oid in prefetched_oids and prefetcher is not None:
                        pout = prefetcher.get(("out", oid))
                        prefetched_oids.discard(oid)
                specs.append((it.W, it.H, it.Hop, it.q, it.name, pin, pout))
            if pi + 1 < len(parts):
                _submit_prefetch_for_part(parts[pi + 1])
            res = ldlq2_multi(specs, damp=damp, _release_hop_items=part)
            dt = time.time() - t0
            ntot = sum(it.W.numel() for it in part)
            from fitq.convert.expert_batch import batch_refit_twosided_scales

            refit_out = batch_refit_twosided_scales(part, res)
            for it, (_Q0, states, _s0), (Q, s) in zip(part, res, refit_out):
                it.Hop = None
                it.precomputed_out = None
                out[it.name] = Result(Q=Q, s=s, states=states, twosided=True, sec=dt * it.W.numel() / ntot)
    finally:
        if prefetcher is not None:
            prefetcher.close()
        pre_in_cache.clear()
    res: dict[str, Result] = {}
    one_prefetcher: AsyncCholeskyPrefetcher | None = None
    one_prefetched: set[int] = set()

    def _submit_one_prefetch(next_idx: int) -> None:
        nonlocal one_prefetcher
        if next_idx >= len(batches) or next_idx in one_prefetched:
            return
        nb_next = batches[next_idx]
        if len(nb_next) != 1:
            return
        u0 = nb_next[0][0]
        H_next = u0.H
        d_next = getattr(u0.q, "block_cols", 1)
        if (
            H_next.device.type == "cuda"
            and H_next.dim() == 2
            and H_next.shape[0] == H_next.shape[1]
            and H_next.shape[0] % d_next == 0
            and should_use_cpu_cholesky(H_next.device, int(H_next.shape[0]), for_async_prefetch=True)
        ):
            if one_prefetcher is None:
                one_prefetcher = AsyncCholeskyPrefetcher(max_workers=1, max_inflight=1, device=H_next.device)
            lbl = "+".join(it.name for it in nb_next[0])
            if one_prefetcher.submit_dense_ldlq(
                next_idx, H_next, damp, d_next, lbl, target_device=H_next.device, err_cls=HessianError,
            ):
                one_prefetched.add(next_idx)

    global_one_w_ptrs: dict[int, int] = {}
    for it in items:
        p = it.W.data_ptr()
        global_one_w_ptrs[p] = global_one_w_ptrs.get(p, 0) + 1
    try:
        for bi, b in enumerate(batches):
            t0 = time.time()
            with ExitStack() as stack:
                jobs, caps, job_inplace = [], [], []
                for u in b:
                    if len(u) == 1:
                        W = u[0].W
                        can_inplace = bool(u[0].consume_w) and global_one_w_ptrs.get(W.data_ptr(), 0) == 1
                    else:
                        W = torch.cat([it.W for it in u])
                        can_inplace = True
                    caps.append(_Capture(u[0].q, *W.shape))
                    stack.callback(caps[-1].close)
                    jobs.append((W, u[0].H, u[0].q, "+".join(it.name for it in u)))
                    job_inplace.append(can_inplace)
                # Never mutate in-place if two jobs in the same lockstep batch alias the same storage.
                if len(jobs) > 1:
                    ptr_counts: dict[int, int] = {}
                    for jW, _, _, _ in jobs:
                        p = jW.data_ptr()
                        ptr_counts[p] = ptr_counts.get(p, 0) + 1
                    job_inplace = [
                        flag and ptr_counts.get(jW.data_ptr(), 0) == 1
                        for flag, (jW, _, _, _) in zip(job_inplace, jobs)
                    ]
                pre_one = b[0][0].precomputed_ldlq if len(jobs) == 1 else None
                if pre_one is None and len(jobs) == 1 and bi in one_prefetched and one_prefetcher is not None:
                    pre_one = one_prefetcher.get(bi)
                    one_prefetched.discard(bi)
                if bi + 1 < len(batches):
                    _submit_one_prefetch(bi + 1)
                if len(jobs) == 1:
                    W, H, q, what = jobs[0]
                    Qs = [ldlq(W, H, q, damp=damp, lazy=lazy, what=what, precomputed=pre_one, inplace=job_inplace[0])]
                else:
                    cls = type(jobs[0][2])
                    cap_of = {id(c.q): c for c in caps}

                    def quantize_many(qs, wbs, cols):
                        outs = cls.quantize_many(qs, wbs, cols)
                        for q, wb, col in zip(qs, wbs, cols):
                            cap_of[id(q)].record(wb, col)
                        return outs

                    quantize_many._fitq_default_capture = cap_of
                    pre_map = {
                        (id(u[0].H), getattr(u[0].q, "block_cols", 1)): u[0].precomputed_ldlq
                        for u in b if u[0].precomputed_ldlq is not None
                    }
                    Qs = ldlq_multi(
                        jobs, quantize_many, damp=damp, lazy=lazy, inplace=job_inplace,
                        precomputed_by_id=(pre_map or None),
                    )
                dt = time.time() - t0
                ntot = sum(j[0].numel() for j in jobs)
                for u, (W, _, q, _), cap, Q in zip(b, jobs, caps, Qs):
                    m, n = W.shape
                    s_all = _row_scales(q, m)
                    r0 = 0
                    for it in u:
                        mi = it.W.shape[0]
                        res[it.name] = Result(Q=Q[r0:r0 + mi], s=s_all[r0:r0 + mi],
                                              states=None if cap.states is None else cap.states[r0 // 16:(r0 + mi) // 16],
                                              u8=None if cap.u8 is None else cap.u8[r0:r0 + mi], sec=dt * mi * n / ntot)
                        r0 += mi
    finally:
        if one_prefetcher is not None:
            one_prefetcher.close()
    for u in units:   # the items' order (callers write records in it)
        for it in u:
            out[it.name] = res[it.name]
    return out

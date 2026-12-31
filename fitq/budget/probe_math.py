# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Pure-math rotated stand-in quantization, FITQ 2.0 width MSE helpers, and domain-curve combination."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

from fitq.budget.rules import HEAD_SENSITIVITY_ALLOWED, WIDTH_MSE, WIDTH_ORDER
from fitq.budget.sens_io import (
    AutoSensitivityError,
    _resolve_sens_max_rows,
    _sens_kl_mask_tiers,
)

__all__ = [
    "AutoSensitivityError",
    "HEAD_ALLOWED_20",
    "HEAD_STANDIN_CALIB_20",
    "PROBE_SPECS_20",
    "TRUNK_PROBE_BITS",
    "_combine_domain_curves",
    "_resolve_sens_max_rows",
    "_rotated_standin_2d",
    "_rotated_standin_2d_multi",
    "_rotated_standin_3d",
    "_rotated_standin_3d_multi",
    "_rotated_standin_multi_detail",
    "_sens_kl_mask_tiers",
    "width_mse_map",
    "width_order_for",
]

TRUNK_PROBE_BITS = 5

# Calibrated FITQ 2.0 Gaussian-sigma clipped rotated stand-in probe specs: name -> (qmax, clip_sigma)
PROBE_SPECS_20: dict[str, tuple[float, float]] = {
    "fq0p5_eq": (1.0, 2.68),   # realized Gaussian rel_mse ~ 0.5521 (matches fq0p5  = 0.55206)
    "fq0p75_eq": (1.0, 2.17),  # realized Gaussian rel_mse ~ 0.3865 (matches fq0p75 = 0.38617)
    "fq1_eq": (1.0, 1.82),     # realized Gaussian rel_mse ~ 0.2819 (matches fq1    = 0.28281)
    "fq1p25_eq": (1.0, 1.33),  # realized Gaussian rel_mse ~ 0.1936 (matches fq1p25 = 0.19335)
    "fq1p5_eq": (2.0, 2.57),   # realized Gaussian rel_mse ~ 0.1385 (matches fq1p5  = 0.13897)
    "fq1p75_eq": (2.0, 2.14),  # realized Gaussian rel_mse ~ 0.1004 (matches fq1p75 = 0.10022)
    "fq2_eq": (3.0, 2.74),     # realized Gaussian rel_mse ~ 0.0700 (matches fq2    = 0.06990)
    "fq2p5_eq": (4.0, 2.55),   # realized Gaussian rel_mse ~ 0.0355 (matches fq2p5  = 0.03554)
    "fq3_eq": (6.0, 2.75),     # realized Gaussian rel_mse ~ 0.0184 (matches fq3    = 0.01838)
    "fq3p5_eq": (10.0, 3.30),  # realized Gaussian rel_mse ~ 0.0092 (matches fq3p5  = 0.00919)
    "fq4_eq": (15.0, 3.47),    # realized Gaussian rel_mse ~ 0.0045 (matches fq4    = 0.00451)
    "fq4p5_eq": (22.0, 3.65),  # realized Gaussian rel_mse ~ 0.0023 (matches fq4p5  = 0.00231)
    "fq5_eq": (31.0, 3.62),    # realized Gaussian rel_mse ~ 0.00116 (matches fq5   = 0.00116)
    "fq5p5_eq": (45.0, 3.24),  # realized Gaussian rel_mse ~ 0.00060 (matches fq5p5 = 0.00060)
    "fq6_eq": (66.0, 3.87),    # realized Gaussian rel_mse ~ 0.00030 (matches fq6   = 0.00030)
}

# lm_head uses the same 1.0x rotated-stand-in scale as trunk projections (measured on Qwen4-35B-A3B
# 3.5 bpw: the old 0.5x factor starved lm_head to fq5, whereas fq5->BF16 saved -1.11% KL (p=2.7e-15)
# and fq5->fq6 (~-0.83% KL for +63 MB) beats spending those bytes on experts).
HEAD_STANDIN_CALIB_20 = 1.0
HEAD_ALLOWED_20: tuple[str, ...] = HEAD_SENSITIVITY_ALLOWED

_WIDTH_SORT_ORDER: dict[str, float] = {
    "fq0p5": 0.5, "fq0p75": 0.75, "fq1": 1.0, "fq1p25": 1.25, "fq1p5": 1.5, "fq1p75": 1.75,
    "fq2": 2.0, "fq2p5": 2.5, "fq3": 3.0, "fq3p5": 3.5, "fq4": 4.0, "fq4p5": 4.5,
    "fq5": 5.0, "fq5p5": 5.5, "fq6": 6.0, "8": 8.0,
}


def width_mse_map(fmt: str = "2.0") -> dict[str, float]:
    """Return normalized Gaussian MSE lookup map for FITQ 2.0."""
    if fmt in ("2.0", "2.0-dev"):
        return dict(WIDTH_MSE)
    raise ValueError(f"unsupported FITQ format {fmt!r}; expected '2.0' or '2.0-dev'")


def width_order_for(fmt: str = "2.0") -> tuple[str, ...]:
    """Return canonical ordered width keys for FITQ 2.0."""
    if fmt in ("2.0", "2.0-dev"):
        return WIDTH_ORDER
    raise ValueError(f"unsupported FITQ format {fmt!r}; expected '2.0' or '2.0-dev'")


def _rht_signs_batched(count: int, dim: int, seed_base: int, seed_stride: int, device: torch.device) -> torch.Tensor:
    rows = [
        torch.randint(
            0, 2, (dim,), generator=torch.Generator().manual_seed(int(seed_base + i * seed_stride)), dtype=torch.int8
        ) * 2 - 1
        for i in range(count)
    ]
    return torch.stack(rows, dim=0).to(device=device, dtype=torch.float32)


def _standin_scale_from_stats(
    row_amax: torch.Tensor,
    row_std: torch.Tensor | None,
    eff_qmax: float,
    clip_sigma: float | None,
) -> torch.Tensor:
    if clip_sigma is not None:
        assert row_std is not None
        clip_val = torch.where(row_std > 1e-12, float(clip_sigma) * row_std, row_amax)
    else:
        clip_val = row_amax
    return (clip_val / float(eff_qmax)).half().float().clamp_min(1e-30)


def _standin_scale(Wr: torch.Tensor, eff_qmax: float, clip_sigma: float | None) -> torch.Tensor:
    row_amax = Wr.abs().amax(dim=-1, keepdim=True)
    row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if clip_sigma is not None else None
    return _standin_scale_from_stats(row_amax, row_std, eff_qmax, clip_sigma)


def _rotated_standin_2d_multi(
    W2: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    rot_in_max: int | None = None,
    chunk_rows: int = 8192,
) -> list[tuple[torch.Tensor, float, float]]:
    """Fused multi-spec 2D rotated stand-in: runs forward RHT, stats, and norm ONCE across all ``specs``."""
    N, K = int(W2.shape[0]), int(W2.shape[1])
    orig_dtype, dev = W2.dtype, W2.device
    from fitq.format.hadamard import RHT
    Ui = RHT(K, seed, rot_in_max, device=dev) if (K >= 16 and K % 16 == 0) else None
    Uo = RHT(N, seed + 1, 128, device=dev) if (bool(rot_out) and N >= 16 and N % 16 == 0) else None
    b_out = int(Uo.b) if Uo is not None else 1
    step = max(b_out, (int(chunk_rows) // b_out) * b_out) if Uo is not None else max(1, int(chunk_rows))
    need_std = any(cs is not None for _qm, cs in specs)
    M = len(specs)
    err_accs = [torch.zeros((), dtype=torch.float64, device=dev) for _ in range(M)]
    norm_acc = torch.zeros((), dtype=torch.float64, device=dev)
    outs = [torch.empty_like(W2) for _ in range(M)]
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        Wf = W2[r0:r1].float()
        Wr_in = Ui.fwd(Wf) if Ui is not None else Wf
        Uo_c = None if Uo is None else (Uo if (r0 == 0 and r1 == N) else RHT.from_signs(Uo.signs[r0:r1] < 0, b_out, device=dev))
        # Pack the CPU transpose while it is still 2D, before RHT splits it into blocks.
        pack = dev.type == "cpu" and not W2.requires_grad and Uo_c is not None and r1 - r0 > b_out
        Wr = Wr_in
        if Uo_c is not None:
            Wr = Uo_c.fwd(Wr_in.T.contiguous() if pack else Wr_in.T).T.contiguous()
            Wr_in = None
        norm_acc += Wf.pow(2).sum(dtype=torch.float64)
        row_amax = Wr.abs().amax(dim=-1, keepdim=True)
        row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if need_std else None
        for j, (eff_qmax, clip_sigma) in enumerate(specs):
            scale = _standin_scale_from_stats(row_amax, row_std, float(eff_qmax), clip_sigma)
            Qr = (Wr / scale).round().clamp(-float(eff_qmax), float(eff_qmax)) * scale
            Q_in = Qr
            if Uo_c is not None:
                Q_in = Uo_c.inv(Qr.T.contiguous() if pack else Qr.T).T
            Q = Ui.inv(Q_in) if Ui is not None else Q_in
            err_accs[j] += (Q - Wf).pow(2).sum(dtype=torch.float64)
            outs[j][r0:r1] = Q.to(orig_dtype)
            del scale, Qr, Q_in, Q
        del Wf, Wr_in, Wr, row_amax, row_std
    vals = torch.stack([norm_acc, *err_accs]).cpu().tolist()
    norm_sq = float(vals[0])
    return [(outs[j], float(vals[j + 1]), norm_sq) for j in range(M)]


def _rotated_standin_2d(
    W2: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True,
    rot_in_max: int | None = None, chunk_rows: int = 8192,
    qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Rotated-basis uniform stand-in quantization on 2D ``[N, K]`` (supports Gaussian-sigma clipping or amax RTN)."""
    eff_qmax = float(qmax) if qmax is not None else float((1 << (int(bits) - 1)) - 1)
    return _rotated_standin_2d_multi(
        W2, [(eff_qmax, clip_sigma)], seed=seed, rot_out=rot_out, rot_in_max=rot_in_max, chunk_rows=chunk_rows,
    )[0]


def _parse_standin_expert_batch_env() -> int | None:
    """Parse optional ``FITQ_STANDIN_EXPERT_BATCH`` env cap (raises loudly on non-int or ``<= 0``)."""
    raw = os.environ.get("FITQ_STANDIN_EXPERT_BATCH")
    if raw is None:
        return None
    try:
        limit = int(raw)
        if limit < 1:
            raise ValueError
    except ValueError:
        raise ValueError("FITQ_STANDIN_EXPERT_BATCH must be a positive integer") from None
    return limit


def _resolve_standin_expert_batch(N: int, K: int, expert_batch: int, dev: torch.device) -> int:
    """Resolve effective 3D MoE stand-in batch size: honors ``FITQ_STANDIN_EXPERT_BATCH`` and auto-clamps on tight VRAM (<= 20 GiB free)."""
    step = max(1, int(expert_batch))
    env_limit = _parse_standin_expert_batch_env()
    if env_limit is not None:
        step = min(step, env_limit)
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, total_b = _cap_mem_get_info(dev)
            cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
        except Exception:
            free_b, total_b, cached_free = 0, 0, 0
        avail_b = int(free_b) + cached_free
        if int(total_b) > 0 and avail_b <= (20 << 30):
            # Transient FP32 RHT scratch is ~8x [N, K] fp32 per expert; keep proportional headroom above it.
            headroom_b = min(4 << 30, max(1 << 30, int(total_b * 0.15)))
            usable_b = max(0, avail_b - headroom_b)
            per_expert_b = max(1, 8 * 4 * int(N) * int(K))
            auto_step = max(1, usable_b // per_expert_b)
            step = min(step, auto_step)
    return step


class _ExpertTransfers:
    """Two bounded host slots. Fence both directions before reuse or publication."""

    def __init__(self, source, dev, step, single):
        self.dev = dev
        self.slots = []
        self.pending = {}
        self.native = False
        if (source.device.type != "cpu" or dev.type != "cuda" or source.dtype != torch.bfloat16
                or not source.is_contiguous() or torch.version.hip or torch.cuda.get_device_capability(dev)[0] < 8):
            return
        tile = source[:step]
        size = tile.numel() * tile.element_size()
        free, _ = _cap_mem_get_info(dev)
        if not size or free < (1 << 30) + 18 * size:
            return
        self.native = True
        from fitq.convert.runtime.compat import is_unified_memory_device
        if not single or len(source) <= step or size > (128 << 20) or is_unified_memory_device(dev):
            return
        from fitq.convert.runner import available_host_ram_bytes
        if (available_host_ram_bytes(fallback=0) or 0) < (2 << 30) + 4 * size * torch.cuda.device_count():
            return
        if os.name != "posix":
            return
        import resource
        limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        if limit != resource.RLIM_INFINITY and limit < 4 * size:
            return
        try:
            self.slots = [(torch.empty_like(tile, pin_memory=True), torch.empty_like(tile, pin_memory=True))
                          for _ in range(2)]
        except torch.OutOfMemoryError:
            self.slots = []
            return
        self.upload = torch.cuda.Stream(device=dev)
        self.download = torch.cuda.Stream(device=dev)

    def drain(self, slot):
        if slot in self.pending:
            event, dst = self.pending.pop(slot)
            event.synchronize()
            dst.copy_(self.slots[slot][1][:len(dst)])

    def load(self, slot, src):
        if not self.native:
            return src.to(self.dev, dtype=torch.float32)
        if self.slots:
            self.drain(slot)
            src = self.slots[slot][0][:len(src)].copy_(src)
            compute = torch.cuda.current_stream(self.dev)
            with torch.cuda.stream(self.upload):
                native = src.to(self.dev, non_blocking=True)
            compute.wait_stream(self.upload)
            native.record_stream(compute)
            return native.float()
        return src.to(self.dev).float()

    def store(self, slot, dst, q):
        if self.slots:
            self.download.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(self.download):
                self.slots[slot][1][:len(dst)].copy_(q, non_blocking=True)
                q.record_stream(self.download)
                self.pending[slot] = (self.download.record_event(), dst)
        else:
            dst.copy_(q.to(dst.device, dtype=dst.dtype))


def _expert_weights(W, specs, **kwargs):
    return _rotated_standin_3d_multi(W, specs, weights_only=True, **kwargs)


def _rotated_standin_3d_multi(
    W3: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    rot_in_max: int | None = None,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
    inplace: bool | str = False,
    destination: torch.Tensor | None = None,
    weights_only: bool = False,
    out_dev: torch.device | None = None,
    strict_batch: bool = False,
) -> list[tuple[torch.Tensor, float, float, list[float]]] | list[torch.Tensor]:
    """Fused multi-spec batched 3D MoE rotated stand-in: runs sign RNG, forward RHT, and norm ONCE.

    ``inplace`` (single spec only): ``True`` writes the stand-in into ``W3`` chunk by chunk after each chunk's
    original values are read (no full-size output buffer); ``"auto"`` does so only when the full-size output would
    otherwise spill to CPU for lack of VRAM. The caller must be able to restore ``W3``.
    """
    E, N, K = int(W3.shape[0]), int(W3.shape[1]), int(W3.shape[2])
    orig_dtype = W3.dtype
    out_dev = W3.device if out_dev is None else torch.device(out_dev)
    dev = compute_dev if (compute_dev is not None and compute_dev.type == "cuda") else W3.device
    # Validate env override up front before any allocations so invalid values fail loudly immediately.
    _parse_standin_expert_batch_env()
    use_rot_in, use_rot_out = (K >= 16 and K % 16 == 0), (bool(rot_out) and N >= 16 and N % 16 == 0)
    from fitq.format.hadamard import hadamard_matrix, pow2_block
    b_in, b_out = (pow2_block(K, rot_in_max) if use_rot_in else 1), (pow2_block(N, 128) if use_rot_out else 1)
    H_in = hadamard_matrix(b_in, dev, torch.float32) if use_rot_in else None
    H_out = hadamard_matrix(b_out, dev, torch.float32) if use_rot_out else None
    M = len(specs)
    out_storage_dev = out_dev
    if out_dev.type == "cuda":
        need_b = M * int(W3.numel()) * int(W3.element_size())
        try:
            free_b, total_b = _cap_mem_get_info(out_dev)
            flush_res_b = min(6 << 30, int(total_b * 0.12)) if total_b > 0 else (6 << 30)
            fallback_res_b = min(4 << 30, int(total_b * 0.08)) if total_b > 0 else (4 << 30)
            if free_b < need_b + flush_res_b:
                torch.cuda.empty_cache()
                free_b, _ = _cap_mem_get_info(out_dev)
            if free_b < need_b + fallback_res_b:
                out_storage_dev = torch.device("cpu")
        except Exception:
            pass
    need_std = any(cs is not None for _qm, cs in specs)
    if inplace and M != 1:
        raise ValueError("_rotated_standin_3d_multi: inplace needs exactly one spec")
    write_inplace = bool(inplace is True or (inplace == "auto" and out_dev.type == "cuda" and out_storage_dev.type == "cpu"))
    if destination is not None:
        if (inplace or M != 1 or destination.device.type != "cpu" or out_dev.type != "cpu"
                or destination.shape != W3.shape or destination.dtype != orig_dtype
                or not destination.is_contiguous() or destination.requires_grad
                or destination.untyped_storage().data_ptr() == W3.untyped_storage().data_ptr()):
            raise ValueError("expected separate contiguous CPU destination for one expert spec")
        outs = [destination]
    elif write_inplace:
        out_storage_dev = out_dev
        outs = [W3]
    else:
        outs = [torch.empty(W3.shape, dtype=orig_dtype, device=out_storage_dev) for _ in range(M)]
    if not weights_only:
        err_mat = torch.empty((M, E), dtype=torch.float64, device=dev)
        norm_vec = torch.empty(E, dtype=torch.float64, device=dev)
    step = _resolve_standin_expert_batch(N, K, expert_batch, dev)
    if strict_batch and step < (req := min(E, max(1, int(expert_batch)))):
        raise RuntimeError(
            f"stand-in batch shrank from {req} to {step} under memory pressure; "
            f"set FITQ_STANDIN_EXPERT_BATCH={step} or FITQ_FISHER_STREAM_EXPERT_STANDINS=0"
        )
    bulk = weights_only and 0 < E and E * (N + K) * 4 <= (32 << 20)
    if weights_only:
        transfers = _ExpertTransfers(W3, dev, step, M == 1)
        finite = torch.ones((), device=dev, dtype=torch.bool)
        if bulk and dev.type == "cuda":
            bulk = _cap_mem_get_info(dev)[0] > (1 << 30) + 36 * min(E, step) * N * K
    signs_in = _rht_signs_batched(E, K, seed, 31, dev) if bulk and use_rot_in else None
    signs_out = _rht_signs_batched(E, N, seed + 1, 31, dev) if bulk and use_rot_out else None
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        Be = e1 - e0
        slot = (e0 // step) % 2
        if weights_only:
            Wf = transfers.load(slot, W3[e0:e1])
            finite.logical_and_(torch.isfinite(torch.stack(torch.aminmax(Wf))).all())
        else:
            Wf = W3[e0:e1].to(dev, dtype=torch.float32)
        si = signs_in[e0:e1] if signs_in is not None else _rht_signs_batched(Be, K, seed + e0 * 31, 31, dev) if use_rot_in else None
        Wr_in = ((Wf * si[:, None, :]).reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) if use_rot_in else Wf
        so = signs_out[e0:e1] if signs_out is not None else _rht_signs_batched(Be, N, seed + e0 * 31 + 1, 31, dev) if use_rot_out else None
        Wr = (((Wr_in.transpose(-2, -1) * so[:, None, :]).reshape(Be, K, N // b_out, b_out) @ H_out)
              .reshape(Be, K, N).transpose(-2, -1).contiguous()) if use_rot_out else Wr_in
        if use_rot_out:
            Wr_in = None
        if not weights_only:
            norm_vec[e0:e1] = Wf.pow(2).sum(dim=(-2, -1), dtype=torch.float64)
        row_amax = Wr.abs().amax(dim=-1, keepdim=True)
        row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if need_std else None
        for j, (eff_qmax, clip_sigma) in enumerate(specs):
            scale = _standin_scale_from_stats(row_amax, row_std, float(eff_qmax), clip_sigma)
            Qr = (Wr / scale).round().clamp(-float(eff_qmax), float(eff_qmax)) * scale
            Q_in = (((Qr.transpose(-2, -1).reshape(Be, K, N // b_out, b_out) @ H_out).reshape(Be, K, N) * so[:, None, :])
                    .transpose(-2, -1)) if use_rot_out else Qr
            Q = ((Q_in.reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) * si[:, None, :]) if use_rot_in else Q_in
            if weights_only:
                stored = Q.bfloat16() if transfers.native else Q
                bounds = torch.stack(torch.aminmax(stored)).to(orig_dtype)
                finite.logical_and_(torch.isfinite(bounds).all())
                transfers.store(slot, outs[j][e0:e1], stored)
                del stored
            else:
                err_mat[j, e0:e1] = (Q - Wf).pow(2).sum(dim=(-2, -1), dtype=torch.float64)
                outs[j][e0:e1] = Q.to(out_storage_dev, dtype=orig_dtype)
            del scale, Qr, Q_in, Q
        del Wf, Wr_in, Wr, row_amax, row_std, si, so
    if weights_only:
        for slot in list(transfers.pending):
            transfers.drain(slot)
        if not bool(finite):
            raise ValueError("non-finite expert stand-in input or output")
        return outs
    stacked_cpu = torch.cat([norm_vec.unsqueeze(0), err_mat], dim=0).cpu().tolist()
    norm_list = stacked_cpu[0]
    norm_sum = float(sum(norm_list))
    results: list[tuple[torch.Tensor, float, float, list[float]]] = []
    for j in range(M):
        err_list = stacked_cpu[j + 1]
        results.append((
            outs[j],
            float(sum(err_list)),
            norm_sum,
            [round(er / max(nr, 1e-30), 10) for er, nr in zip(err_list, norm_list)],
        ))
    return results


def _rotated_standin_3d(
    W3: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True,
    rot_in_max: int | None = None, expert_batch: int = 32,
    compute_dev: torch.device | None = None, qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float, list[float]]:
    """Batched 3D MoE rotated-basis stand-in quantization with single-sync per-expert error reduction."""
    eff_qmax = float(qmax) if qmax is not None else float((1 << (int(bits) - 1)) - 1)
    return _rotated_standin_3d_multi(
        W3, [(eff_qmax, clip_sigma)], seed=seed, rot_out=rot_out, rot_in_max=rot_in_max,
        expert_batch=expert_batch, compute_dev=compute_dev,
    )[0]


def _rotated_standin_multi_detail(
    W: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    rot_in_max: int | None = None,
    chunk_rows: int = 8192,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
    destination: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, float, float, list[float] | None]]:
    """Fused multi-spec stand-in quantization sharing forward RHT + sign RNG across ``specs``."""
    if destination is not None and W.ndim != 3:
        raise ValueError("stand-in destination requires expert weights")
    if W.ndim == 3:
        return [
            (q3, er, nr, pe)
            for q3, er, nr, pe in _rotated_standin_3d_multi(
                W, specs, seed=seed, rot_out=rot_out, rot_in_max=rot_in_max,
                expert_batch=expert_batch, compute_dev=compute_dev, destination=destination,
            )
        ]
    if W.ndim == 2:
        return [
            (q2, er, nr, None)
            for q2, er, nr in _rotated_standin_2d_multi(
                W, specs, seed=seed, rot_out=rot_out, rot_in_max=rot_in_max, chunk_rows=chunk_rows,
            )
        ]
    return [(W.clone(), 0.0, 0.0, None) for _ in specs]


def _median_pos(vals: list[float]) -> float:
    pos = sorted(v for v in vals if v > 0.0)
    if not pos:
        return 1.0
    m = len(pos) // 2
    return pos[m] if len(pos) % 2 == 1 else 0.5 * (pos[m - 1] + pos[m])


def _sorted_width_keys(keys) -> list[str]:
    return sorted(keys, key=lambda k: (_WIDTH_SORT_ORDER.get(str(k), 99.0), str(k)))


def _combine_domain_curves(
    domain_curves: dict[str, dict[str, dict[str, float]]], all_uids: list[str], *,
    max_weight: float = 0.3, outlier_cap_mult: float = 2.5,
) -> dict[str, dict[str, float]]:
    """Combine median-normalized per-domain curves via ``max_weight*max + (1-max_weight)*mean`` with >=3-domain spike winsorization."""
    if not (0.0 <= max_weight <= 1.0):
        raise ValueError(f"max_weight must be in [0, 1], got {max_weight}")
    doms = sorted(domain_curves.keys())
    if not doms:
        return {}
    if len(doms) == 1:
        return {
            uid: {w: domain_curves[doms[0]][uid][w] for w in _sorted_width_keys(domain_curves[doms[0]][uid])}
            for uid in all_uids if uid in domain_curves[doms[0]]
        }
    dom_scales = {
        d: _median_pos([
            float(c.get("fq4", c.get("fq6", 0.0)))
            for uid, c in domain_curves[d].items()
            if uid != "head"
        ])
        for d in doms
    }
    global_scale = _median_pos(list(dom_scales.values()))
    combined: dict[str, dict[str, float]] = {}
    for uid in all_uids:
        present = [d for d in doms if uid in domain_curves[d]]
        if not present:
            continue
        w_keys = _sorted_width_keys(domain_curves[present[0]][uid].keys())
        curve: dict[str, float] = {}
        for w in w_keys:
            norm_vals = [float(domain_curves[d][uid][w]) / max(dom_scales[d], 1e-12) for d in present if w in domain_curves[d][uid]]
            if outlier_cap_mult > 0.0 and len(norm_vals) >= 3:
                med_v = _median_pos(norm_vals)
                if med_v > 0.0:
                    cap_v = float(outlier_cap_mult) * med_v
                    norm_vals = [min(v, cap_v) for v in norm_vals]
            mean_v = sum(norm_vals) / float(max(1, len(norm_vals)))
            max_v = max(norm_vals) if norm_vals else 0.0
            curve[w] = round((max_weight * max_v + (1.0 - max_weight) * mean_v) * global_scale, 10)
        run = None
        for w in w_keys:
            run = curve[w] if run is None else min(run, curve[w])
            curve[w] = run
        combined[uid] = curve
    return combined

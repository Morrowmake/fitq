# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""One-sided block LDLQ (GPTQ with d-column blocks) and its Hessian preparation.

A Hessian that is not positive definite after the stated damping is a hard error (no silent damping retries).

With Hinv = H^-1 = U^T U (U upper triangular), after quantising column block b the optimal (OBS) update of all later
columns is  W[:, rest] -= E_b U_{b,rest},  E_b = (W_b - Q_b) U_bb^-1  (QuIP# LDLQ; QTIP with trellis tiles as blocks).
Updates are applied lazily in batches of `lazy` columns. Per-group scales are fitted on the current, error-updated
weights just before the group's first column (GPTQ semantics).
"""
from __future__ import annotations

import math
import os

import torch


class HessianError(RuntimeError):
    pass


def _oom_error_types() -> tuple[type[BaseException], ...]:
    seen: list[type[BaseException]] = []
    for cls in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)):
        if isinstance(cls, type) and cls not in seen:
            seen.append(cls)
    return tuple(seen)


_OOM_ERRORS = _oom_error_types()
_CPU_FALLBACK_MIN_BYTES = 256 << 20   # only check GPU headroom for >= 256 MiB FP64 Hessians


def is_oom_error(exc: BaseException) -> bool:
    """True if ``exc`` is a PyTorch/CUDA out-of-memory error (never a Cholesky non-PD failure)."""
    if _OOM_ERRORS and isinstance(exc, _OOM_ERRORS):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


HINV_MODES = ("auto", "fp64", "stock")


def hinv_mode() -> str:
    raw = os.environ.get("FITQ_HINV_MODE", "auto").strip().lower()
    if raw not in HINV_MODES:
        raise ValueError(f"FITQ_HINV_MODE={raw!r}: expected one of {HINV_MODES}")
    return raw


def _hinv_onepass_fp64(H: torch.Tensor) -> torch.Tensor:
    """Single-pass reverse Cholesky + triangular solve in FP64: U = J @ inv(chol(J H J)) @ J.

    Mathematically identical to upper-Cholesky of H^-1 (2.0x-2.2x faster than 3-pass
    chol -> cholesky_inverse -> chol(upper=True) with ~1e-13 relative error in FP64).
    Frees each FP64 intermediate immediately to keep peak memory bounded.
    """
    Hd = H.double()
    n = Hd.shape[-1]
    dev = Hd.device
    Hrev = Hd.flip(-2, -1)
    if Hd is not H:
        del Hd
    Lrev = torch.linalg.cholesky(Hrev)
    del Hrev
    eye = torch.eye(n, dtype=torch.float64, device=dev).expand_as(Lrev)
    Urev = torch.linalg.solve_triangular(Lrev, eye, upper=False)
    del Lrev, eye
    U = Urev.flip(-2, -1)
    del Urev
    return U


def _hinv_chol_impl(H: torch.Tensor, m: str) -> torch.Tensor:
    if m == "stock":
        Hd = H.double()
        L = torch.linalg.cholesky(Hd)
        if Hd is not H:
            del Hd
        Hinv = torch.cholesky_inverse(L)
        del L
        U = torch.linalg.cholesky(Hinv, upper=True)
        del Hinv
        return U
    if m in ("auto", "fp64"):
        return _hinv_onepass_fp64(H)
    raise ValueError(f"Unhandled mode {m!r}")


def _cuda_avail_bytes(dev: torch.device) -> int:
    free_b, _ = torch.cuda.mem_get_info(dev)
    cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
    return int(free_b) + cached_free


def _lazy_size(n_in: int, d: int, G: int, lazy: int) -> int:
    """Lazy batch width: multiple of d, and either a multiple of G (G <= lazy) or a divisor of G."""
    lazy = max(lazy, d)
    lazy = (lazy // d) * d
    if G <= lazy:
        lazy = math.ceil(lazy / G) * G
    else:
        while G % lazy:
            lazy -= d
            assert lazy > 0
    return min(lazy, n_in)


def prepare_hessian(H: torch.Tensor, W: torch.Tensor, damp: float):
    """Dead-input handling (diag <= 0: the input never fires, its weight column is zeroed and H gets 1 there; standard
    GPTQ; counted in the layer stats as dead_in) + relative diagonal damping damp * mean(diag H over live inputs)."""
    if not bool(torch.isfinite(H).all()):
        raise HessianError("prepare_hessian: input Hessian contains NaN or Inf")
    if not bool(torch.isfinite(W).all()):
        raise HessianError("prepare_hessian: weight matrix contains NaN or Inf")
    H = H.to(dtype=torch.float64, copy=True)
    H = (H + H.T).mul_(0.5)
    dead = torch.diagonal(H) <= 0
    live = ~dead
    if bool(dead.any()):
        H[dead, :] = 0.0
        H[:, dead] = 0.0
    W = W.clone()
    W[:, dead] = 0
    mean_live = torch.diagonal(H)[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=H.dtype, device=H.device)
    H.diagonal().add_(damp * mean_live)
    if bool(dead.any()):
        H[dead, dead] = 1.0
    if not bool(torch.isfinite(H).all()):
        raise HessianError("prepare_hessian: damped Hessian is non-finite")
    return H, W


def hinv_chol(
    H: torch.Tensor,
    what: str = "Hessian",
    *,
    mode: str | None = None,
) -> torch.Tensor:
    """Upper Cholesky factor U of H^-1 in exact FP64. Not positive definite: HessianError (no hidden extra damping).

    Modes (env ``FITQ_HINV_MODE``, default ``auto``):
      - ``auto`` / ``fp64``: exact single-pass FP64 reverse Cholesky + triangular solve
        (2.0x-2.2x faster than legacy 3-pass ``stock`` with ~1e-13 relative error in FP64).
      - ``stock``: legacy 3-pass FP64 (chol -> cholesky_inverse -> chol(upper=True)).
    """
    if not bool(torch.isfinite(H).all()):
        raise HessianError(f"{what}: Hessian contains NaN or Inf before Cholesky")
    m = hinv_mode() if mode is None else mode
    if m not in HINV_MODES:
        raise ValueError(f"{what}: invalid hinv_chol mode {m!r} (expected one of {HINV_MODES})")
    orig_dev = H.device
    use_cpu_fallback = False
    if orig_dev.type == "cuda":
        mat_bytes = int(H.numel()) * 8
        if mat_bytes >= _CPU_FALLBACK_MIN_BYTES:
            # Working overhead beyond H: 3x FP64 matrices (+1x if H needs cast to FP64) + cuSOLVER workspace
            extra_mult = 3.5 if H.dtype == torch.float64 else 4.5
            need_bytes = int(extra_mult * mat_bytes)
            avail_b = _cuda_avail_bytes(orig_dev)
            if need_bytes > int(0.85 * avail_b):
                torch.cuda.empty_cache()
                avail_b = _cuda_avail_bytes(orig_dev)
            if need_bytes > int(0.85 * avail_b):
                use_cpu_fallback = True
                print(
                    f"  [hinv_chol] {what}: FP64 Cholesky {tuple(H.shape)} (need ~{need_bytes / (1 << 30):.2f} GiB) "
                    f"exceeds free GPU VRAM ({avail_b / (1 << 30):.2f} GiB); running exact FP64 CPU Cholesky",
                    flush=True,
                )
    try:
        if use_cpu_fallback:
            U_cpu = _hinv_chol_impl(H.detach().cpu(), m)
            U = U_cpu.to(orig_dev)
            del U_cpu
        else:
            U = _hinv_chol_impl(H, m)
    except BaseException as e:
        if is_oom_error(e):
            raise
        if isinstance(e, (torch.linalg.LinAlgError, RuntimeError)):
            raise HessianError(
                f"{what} is not positive definite after the stated damping (no silent retry; raise the "
                f"damping explicitly or check the statistics): {e}"
            ) from e
        raise
    if not bool(torch.isfinite(U).all()):
        raise HessianError(f"{what}: Cholesky inverse factor U contains NaN or Inf")
    return U


def precompute_ldlq(H: torch.Tensor, damp: float, d: int, what: str = "Hessian") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Precompute ``(dead_mask, U, Ubinv)`` once for a shared input Hessian ``H`` (e.g. ``lm_head`` chunks).

    Bit-identical to calling ``prepare_hessian`` + ``hinv_chol`` + ``solve_triangular`` inside ``_ldlq_steps``.
    """
    if not bool(torch.isfinite(H).all()):
        raise HessianError(f"{what}: input Hessian contains NaN or Inf")
    Hc = H.to(dtype=torch.float64, copy=True)
    Hc = (Hc + Hc.T).mul_(0.5)
    dead = torch.diagonal(Hc) <= 0
    live = ~dead
    if bool(dead.any()):
        Hc[dead, :] = 0.0
        Hc[:, dead] = 0.0
    mean_live = torch.diagonal(Hc)[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=Hc.dtype, device=Hc.device)
    Hc.diagonal().add_(damp * mean_live)
    if bool(dead.any()):
        Hc[dead, dead] = 1.0
    U64 = hinv_chol(Hc, f"{what}: input Hessian")
    del Hc
    U = U64.float()
    del U64
    if not bool(torch.isfinite(U).all()):
        raise HessianError(f"{what}: fp32 Cholesky factor U contains NaN or Inf")
    n_in = int(U.shape[0])
    Ubinv = None
    if d > 1:
        nb = n_in // d
        Ub = U.view(nb, d, nb, d).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        Ubinv = torch.linalg.solve_triangular(Ub, torch.eye(d, device=U.device, dtype=U.dtype).expand_as(Ub).contiguous(), upper=True)
        if not bool(torch.isfinite(Ubinv).all()):
            raise HessianError(f"{what}: triangular block inverse Ubinv contains NaN or Inf")
    return dead, U, Ubinv


def ldlq(
    W: torch.Tensor,
    H: torch.Tensor,
    q,
    damp: float = 0.01,
    lazy: int = 128,
    what: str = "?",
    *,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Block LDLQ (block_cols d). Returns the dequantised weight [out, in] (fp32)."""
    from fitq.convert.enc import pmvit

    with pmvit.deferred_status(every=32, allow_split_microbatch=True):
        steps = _ldlq_steps(W, H, q, damp, lazy, what, precomputed=precomputed)
        try:
            wb, col = next(steps)
            while True:
                wb, col = steps.send(q.quantize(wb, col))
        except StopIteration as done:
            return done.value


def ldlq_multi(jobs, quantize_many, damp: float = 0.01, lazy: int = 128) -> list[torch.Tensor]:
    """Block LDLQ of several matrices in lockstep: column block s of every matrix that has one is quantised
    in one `quantize_many(qs, blocks, cols)` call (one encoder call over all their tiles; each tile is its own
    sequence, so every matrix gets the blocks `ldlq` alone gives it). Each matrix's arithmetic is `ldlq`'s, in the same
    order. jobs: list of (W, H, q, what). Returns the dequantised weights in job order."""
    from fitq.convert.enc import pmvit

    with pmvit.deferred_status(every=32, allow_split_microbatch=True):
        steps = [_ldlq_steps(W, H, q, damp, lazy, what) for (W, H, q, what) in jobs]
        qs = [j[2] for j in jobs]
        out: list[torch.Tensor | None] = [None] * len(jobs)
        live = {i: next(g) for i, g in enumerate(steps)}   # i -> (wb, col) awaiting its quantised block
        while live:
            idx = list(live)
            qbs = quantize_many([qs[i] for i in idx], [live[i][0] for i in idx], [live[i][1] for i in idx])
            for i, qb in zip(idx, qbs):
                try:
                    live[i] = steps[i].send(qb)
                except StopIteration as done:
                    out[i] = done.value
                    del live[i]
        return out


def _ldlq_steps(
    W: torch.Tensor,
    H: torch.Tensor,
    q,
    damp: float,
    lazy: int,
    what: str,
    *,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
):
    """`ldlq`'s body as a generator: yields (block, first column) for every quantisation and receives the dequantised
    block; returns Q (fp32 [out, in])."""
    W = W.float()
    n_out, n_in = W.shape
    q.fit(W, H)
    d = q.block_cols
    if precomputed is not None:
        if not torch.isfinite(W).all():
            raise ValueError(f"{what}: weight matrix contains non-finite values")
        dead, U, Ubinv = precomputed
        if not torch.isfinite(U).all() or (Ubinv is not None and not torch.isfinite(Ubinv).all()):
            raise ValueError(f"{what}: non-finite precomputed Hessian factor")
        W = W.clone()
        W[:, dead] = 0
        refit_fn = getattr(q, "refit_row_scales", None)
        W_ref = W.clone() if callable(refit_fn) else None
    else:
        Hd, W = prepare_hessian(H, W, damp)
        refit_fn = getattr(q, "refit_row_scales", None)
        W_ref = W.clone() if callable(refit_fn) else None
        U64 = hinv_chol(Hd, f"{what}: input Hessian")
        del Hd
        U = U64.float()
        del U64
        Ubinv = None
        if d > 1:
            nb = n_in // d
            Ub = U.view(nb, d, nb, d).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
            Ubinv = torch.linalg.solve_triangular(Ub, torch.eye(d, device=W.device, dtype=U.dtype).expand_as(Ub).contiguous(), upper=True)
        if not torch.isfinite(U).all() or (Ubinv is not None and not torch.isfinite(Ubinv).all()):
            raise ValueError(f"{what}: non-finite Hessian inverse factor")
    G = q.group_cols(n_in)
    assert G % d == 0 and n_in % d == 0, (G, d, n_in)
    B = _lazy_size(n_in, d, G, lazy)
    Q = torch.empty_like(W)
    for i1 in range(0, n_in, B):
        i2 = min(i1 + B, n_in)
        if i1 % G == 0 and G > B:
            q.fit_group(W[:, i1:i1 + G], i1)  # all earlier feedback already applied to W[:, i1:]
        W1 = W[:, i1:i2].clone()
        E1 = torch.empty_like(W1)
        U1 = U[i1:i2, i1:i2]
        for j in range(0, i2 - i1, d):
            col = i1 + j
            if col % G == 0 and G <= B:
                q.fit_group(W1[:, j:j + G], col)
            wb = W1[:, j:j + d]
            qb = yield wb, col
            Q[:, col:col + d] = qb
            if d == 1:
                e = (wb - qb) / U1[j, j]
            else:
                e = (wb - qb) @ Ubinv[col // d]
            W1[:, j + d:] -= e @ U1[j:j + d, j + d:]
            E1[:, j:j + d] = e
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    del U, Ubinv, W
    if W_ref is not None:
        Q = refit_fn(W_ref, H, Q)
    return Q


def proxy_error(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> float:
    """Relative Hessian-weighted error tr(dW H dW^T) / tr(W H W^T).

    Prescales operands by exact powers of two before forming quadratic sums in fp64 so
    large-magnitude weights/Hessians cannot overflow fp32 into inf/inf = NaN.
    """
    Wf = W.float()
    dW = Wf - Q.float()
    Hf = H.float()
    w_max = float(torch.maximum(Wf.abs().amax(), dW.abs().amax()).item())
    h_max = float(Hf.abs().amax().item())
    if w_max == 0.0 or h_max == 0.0:
        return 0.0
    if not (math.isfinite(w_max) and math.isfinite(h_max)):
        return float("nan")
    w_scale = math.ldexp(1.0, -math.frexp(w_max)[1])
    h_scale = math.ldexp(1.0, -math.frexp(h_max)[1])
    Ws = Wf * w_scale
    dWs = dW * w_scale
    if Wf.numel() >= 16_000_000:
        dWH = (dWs @ Hf) * h_scale
        WH = (Ws @ Hf) * h_scale
        num = torch.zeros((), dtype=torch.float64, device=W.device)
        den = torch.zeros((), dtype=torch.float64, device=W.device)
        for r0 in range(0, Wf.shape[0], 1024):
            r1 = min(Wf.shape[0], r0 + 1024)
            num += (dWH[r0:r1].double() * dWs[r0:r1].double()).sum()
            den += (WH[r0:r1].double() * Ws[r0:r1].double()).sum()
        del dWH, WH
    else:
        Hs = Hf * h_scale
        num = ((dWs @ Hs).double() * dWs.double()).sum()
        den = ((Ws @ Hs).double() * Ws.double()).sum()
    if float(den.item()) <= 0.0:
        return 0.0 if float(num.item()) <= 0.0 else float("inf")
    return float((num / den).item())

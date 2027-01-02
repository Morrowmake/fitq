# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Input statistics (H_in) of one decoder layer: dense linears (E[x x^T] per distinct input tensor) and routed experts
(EXL3 affinity weighting with the coverage blend).

Statistics are computed from BF16 activations of the unquantised model (non-sequential capture) and never cached across
runs.
"""
from __future__ import annotations

import hashlib
import io
import os
import queue
import shutil
import sys
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


from fitq.convert import clean_dead_shares as _cds
from fitq.convert.expert_fired import FiredAccum
from fitq.convert.expert_upload import expert_to_device
from fitq.convert.runner import wide_fp64_to_host
from fitq.convert.runtime.compat import mm_f32


def _mm32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [N, in] @ w[out, in]^T with fp32 output (bf16 inputs: exact products, fp32 accumulation). Uses fused
    ``out_dtype=torch.float32`` on PyTorch >= 2.8 CUDA and cleanly falls back to ``mm(x.float(), w.T.float())`` on
    PyTorch < 2.8."""
    if x.dtype == torch.float32:
        return x @ w.T
    return mm_f32(x, w.T)


def _resolve_projection_valid_mask(
    valid_mask: torch.Tensor | None,
    x: torch.Tensor,
    X: torch.Tensor,
    *,
    caller: str,
    name: str,
) -> torch.Tensor | None:
    """Align a token-level ``valid_mask`` with a linear input ``x`` (exact, repeated, or sequence-compressed)."""
    if valid_mask is None:
        return None
    vm = valid_mask.reshape(-1).to(dtype=torch.bool)
    if vm.numel() == X.shape[0]:
        return vm
    k = X.shape[0] // max(vm.numel(), 1)
    if x.dim() >= 3 and x.shape[0] * x.shape[1] == vm.numel() and k * vm.numel() == X.shape[0]:
        return vm.repeat_interleave(k)
    # Sequence-compressed projections (e.g. DeepSeek-V4.1 indexer wk with stride-r pooling):
    # input is [B, S // r, D] while valid_mask has B * S tokens.
    r = vm.numel() // max(X.shape[0], 1)
    if (
        x.dim() >= 3
        and r > 1
        and r * X.shape[0] == vm.numel()
        and x.shape[0] * x.shape[1] == X.shape[0]
        and (valid_mask.dim() < 2 or valid_mask.shape[0] == x.shape[0])
    ):
        return vm.reshape(X.shape[0], r).any(dim=-1)
    raise RuntimeError(f"{caller}: {name}: input {tuple(x.shape)}, {vm.numel()} valid_mask tokens")


_ALWAYS_EXACT_SKIP_SUFFIXES = (".gate", ".shared_expert_gate", ".block_inject_weight", ".sparse_indexer_w")
_ALWAYS_EXACT_SKIP_ROOTS = frozenset({"gate", "shared_expert_gate", "block_inject_weight", "sparse_indexer_w"})


def _argv_may_quantize_optional_linear_gate() -> bool:
    """True when CLI argv explicitly requests width-map or optional linear_gate quantization."""
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok == "--width-map" or tok.startswith("--width-map="):
            return True
        if tok.startswith("--role-code=") and "linear_gate" in tok:
            return True
        if tok == "--role-code" and i + 1 < len(argv) and "linear_gate" in argv[i + 1]:
            return True
    return False


def _is_default_exact_skip_linear(name: str, *, skip_weights_proj: bool) -> bool:
    if name in _ALWAYS_EXACT_SKIP_ROOTS or name.endswith(_ALWAYS_EXACT_SKIP_SUFFIXES):
        return True
    if skip_weights_proj and (name == "weights_proj" or name.endswith(".weights_proj")):
        return True
    return False


def _detect_repeated_block_mult(X: torch.Tensor, *, expected_m: int | None = None) -> int | None:
    """Return ``m in (4, 2)`` when ``X [N, m*d]`` consists of ``m`` identical repeated ``d``-wide blocks.

    Exploits ``(1_m x_0)^T (1_m x_0) = 1_{m x m} (x) (X_0^T X_0)`` (exact Block-Kronecker Gram,
    16x fewer FP64 FLOPs for 4x-repeated L0 hyper-connection streams).
    """
    N, D = int(X.shape[0]), int(X.shape[1])
    if N == 0 or D < 16:
        return None
    candidates = (expected_m,) if expected_m is not None else (4, 2)
    for m in candidates:
        if m is None or D % m != 0:
            continue
        d = D // m
        xb = X.view(N, m, d)
        # Fast 1-row reject (< 5 us) before scanning all N rows.
        if not bool(torch.equal(xb[0, 0], xb[0, 1])):
            continue
        if bool((xb[:, 1:] == xb[:, :1]).all().item()):
            return m
    return None


def _add_kronecker_block_(dst: torch.Tensor, h_small: torch.Tensor, m: int) -> None:
    """In-place ``dst += 1_{m x m} (x) h_small`` transferring ``h_small`` once if devices differ."""
    d = int(h_small.shape[0])
    src = h_small.to(device=dst.device, dtype=dst.dtype) if (h_small.device != dst.device or h_small.dtype != dst.dtype) else h_small
    for bi in range(m):
        r0, r1 = bi * d, (bi + 1) * d
        for bj in range(m):
            c0, c1 = bj * d, (bj + 1) * d
            dst[r0:r1, c0:c1].add_(src)


class HessianHooks:
    """Accumulates E[x x^T] for every distinct linear input of a layer. Linears consuming the same input tensor (q/k/v,
    gate/up, DeltaNet in_proj_*) share one Hessian keyed by the first linear's name ('leader').

    A linear shares the statistics of the previous linear of the same forward call if and only if it receives THE SAME
    TENSOR OBJECT (any modules: Flash-Next's self_attn.indexer.index_qk_proj leads q/k/v). Every input seen in a call
    is held alive until the next call starts (reset_call), so no address can be reused inside a call. Only the previous
    input is compared: a later linear reading an earlier tensor again keeps its own group with an identical Hessian,
    preserving deterministic groups and rotation keys. Holding inputs alive prevents a freed tensor's address from being
    reused by a later module inside the same forward call. Hard check: the leader map must be identical in every forward
    call."""

    def __init__(
        self,
        layer: nn.Module,
        *,
        skip_gram_names: Iterable[str] | None = None,
        skip_exact_gram: bool = True,
    ):
        self.lin = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        if skip_gram_names is not None:
            self._skip_gram: set[str] = set(skip_gram_names)
        elif skip_exact_gram:
            skip_wp = not _argv_may_quantize_optional_linear_gate()
            self._skip_gram = {n for n in self.lin if _is_default_exact_skip_linear(n, skip_weights_proj=skip_wp)}
        else:
            self._skip_gram = set()
        self.leader: dict[str, str] = {}
        self.H: dict[str, torch.Tensor] = {}
        self.n: dict[str, int] = {}
        self.n_tok: int = 0
        self._call_tok_3d: int = 0
        self._call_tok_2d: int = 0
        self._seen: list[tuple[torch.Tensor, str]] = []   # this call's inputs (held alive) and their leaders
        self._call: dict[str, str] = {}
        self._psd_checked: set[str] = set()
        self._force_fp64: set[str] = set()
        self._kronecker_m: dict[str, int] = {}
        self._vm_cache_id: int | None = None
        self._vm_act_n: int = 0
        self._vm_dev_cache: dict[tuple, torch.Tensor] = {}
        # --position-weights (fitq.convert.posw): sqrt of the per-token weights of the current call, flattened in the input's
        # row order [batch * seq]; None = unweighted (the decided recipe, unchanged arithmetic)
        self.w: torch.Tensor | None = None
        # Optional bool[B, S] (or [B*S]) valid-token mask for right-padded single-doc calibration; None = all valid
        self.valid_mask: torch.Tensor | None = None
        self.on = True   # False: a forward call the statistics must not see (the fused correction pass on x~)
        self.handles = [m.register_forward_hook(self._hook(n)) for n, m in self.lin.items()]

    def _resolve_valid_mask(self, x: torch.Tensor, X: torch.Tensor, name: str) -> torch.Tensor | None:
        return _resolve_projection_valid_mask(self.valid_mask, x, X, caller="HessianHooks", name=name)

    def _valid_mask_active_count(self) -> int:
        vm = self.valid_mask
        if vm is None:
            return 0
        vid = id(vm)
        if self._vm_cache_id != vid:
            self._vm_cache_id = vid
            self._vm_act_n = int(vm.reshape(-1).bool().sum().item())
            self._vm_dev_cache.clear()
        return self._vm_act_n

    def _set(self, name: str, lead: str):
        if name in self._call or (name in self.leader and self.leader[name] != lead):
            raise RuntimeError(f"HessianHooks: {name}: leader {lead} differs from {self.leader.get(name)} of an "
                               f"earlier call, or the linear ran twice in one call: refused (statistics identity)")
        self._call[name] = lead
        self.leader[name] = lead

    def _hook(self, name):
        def f(mod, inp, out):
            if not self.on:
                return
            x = inp[0]
            if self.valid_mask is not None:
                n_act = self._valid_mask_active_count()
                if x.dim() >= 3:
                    self._call_tok_3d = max(self._call_tok_3d, n_act)
                elif x.dim() == 2:
                    self._call_tok_2d = max(self._call_tok_2d, n_act)
            elif x.dim() >= 3:
                self._call_tok_3d = max(self._call_tok_3d, int(x.shape[0] * x.shape[1]))
            elif x.dim() == 2:
                self._call_tok_2d = max(self._call_tok_2d, int(x.shape[0]))
            if self._seen and self._seen[-1][0] is x:
                self._set(name, self._seen[-1][1])
                return
            if name in self._skip_gram:
                # Unshared exact linear (router / weights_proj / block_inject): record leader & active token
                # count without shadowing subsequent quantized linears or running wasted syrk_gram FLOPs.
                self._set(name, name)
                X_ex = x.reshape(-1, x.shape[-1])
                vm_ex = self._resolve_valid_mask(x, X_ex, name)
                n_rows = int(vm_ex.sum().item()) if vm_ex is not None else int(X_ex.shape[0])
                if name not in self.H:
                    self.H[name] = torch.ones((1, 1), dtype=torch.float64, device="cpu")
                    self.n[name] = 0
                self.n[name] += n_rows
                return
            self._seen.append((x, name))
            self._set(name, name)
            X = x.reshape(-1, x.shape[-1])
            vm = self._resolve_valid_mask(x, X, name)
            w = self.w
            if w is not None and w.numel() != X.shape[0]:
                # several rows per token in token-major order (an input [B, S, k, d] whose first two dims are the
                # call's rows and positions, e.g. hyper-connection streams): every row of token t weighs w_t
                k = X.shape[0] // max(w.numel(), 1)
                if x.dim() < 3 or x.shape[0] * x.shape[1] != w.numel() or k * w.numel() != X.shape[0]:
                    raise RuntimeError(f"HessianHooks: {name}: input {tuple(x.shape)}, {w.numel()} position "
                                       f"weights (a linear whose input is not rows of tokens)")
                w = w.repeat_interleave(k)
            if vm is not None:
                vm_key = (id(self.valid_mask), int(X.shape[0]), X.device)
                vm_dev = self._vm_dev_cache.get(vm_key)
                if vm_dev is None:
                    vm_dev = vm.to(X.device)
                    self._vm_dev_cache[vm_key] = vm_dev
                X = X[vm_dev]
                if w is not None:
                    w = w[vm.to(w.device)]
                if X.shape[0] == 0:
                    if name not in self.H:
                        self.H[name] = torch.zeros((x.shape[-1], x.shape[-1]), dtype=torch.float64, device=x.device)
                        self.n[name] = 0
                    return
            if w is not None:
                X = X.float() * w.to(X.device, torch.float32)[:, None]
            from fitq.convert.syrk import syrk_gram

            kron_m = self._kronecker_m.get(name)
            if kron_m is not None:
                if _detect_repeated_block_mult(X, expected_m=kron_m) is None:
                    self._kronecker_m.pop(name, None)
                    kron_m = None
            elif name not in self._psd_checked or name in self._force_fp64:
                kron_m = _detect_repeated_block_mult(X)
                if kron_m is not None:
                    self._kronecker_m[name] = kron_m
                    self._force_fp64.add(name)
                    self._psd_checked.add(name)

            if kron_m is not None:
                D_full = int(X.shape[1])
                d_sub = D_full // kron_m
                h_small = syrk_gram(X[:, :d_sub].contiguous(), psd_tol=None, out_dtype=torch.float64)
                if name not in self.H:
                    acc_dev = (
                        torch.device("cpu")
                        if wide_fp64_to_host(h_small.device, D_full, fp64_matrices=1)
                        else h_small.device
                    )
                    self.H[name] = torch.zeros((D_full, D_full), dtype=torch.float64, device=acc_dev)
                    self.n[name] = 0
                _add_kronecker_block_(self.H[name], h_small, kron_m)
                del h_small
                self.n[name] += X.shape[0]
                return

            if name in self._force_fp64:
                h = syrk_gram(X, psd_tol=None, out_dtype=torch.float64)
            elif name in self._psd_checked:
                h = syrk_gram(X, psd_tol=None)
            else:
                h = syrk_gram(X)
                self._psd_checked.add(name)
                if h.dtype == torch.float64 and X.dtype != torch.float64:
                    self._force_fp64.add(name)
            if name not in self.H:
                acc_dev = (
                    torch.device("cpu")
                    if wide_fp64_to_host(h.device, int(h.shape[0]), fp64_matrices=1)
                    else h.device
                )
                self.H[name] = torch.zeros(h.shape, dtype=torch.float64, device=acc_dev)
                self.n[name] = 0
            if self.H[name].device != h.device:
                self.H[name].add_(h.to(self.H[name].device))
            else:
                self.H[name].add_(h)
            del h
            self.n[name] += X.shape[0]

        return f

    def reset_call(self):
        if self._call and self.leader and set(self._call) != set(self.leader):
            raise RuntimeError(f"HessianHooks: linears seen differ between calls: {sorted(set(self.leader) ^ set(self._call))}")
        self.n_tok += self._call_tok_3d if self._call_tok_3d > 0 else self._call_tok_2d
        self._call_tok_3d = 0
        self._call_tok_2d = 0
        self._seen = []
        self._call = {}
        self._vm_cache_id = None
        self._vm_dev_cache.clear()

    def total_tokens(self) -> int:
        return self.n_tok + (self._call_tok_3d if self._call_tok_3d > 0 else self._call_tok_2d)

    def remove(self):
        for h in self.handles:
            h.remove()
        self._seen = []          # the last call's held inputs
        self._vm_cache_id = None
        self._vm_dev_cache.clear()

    def result(self) -> dict:
        from fitq.convert.syrk import is_gram_psd

        out_H = {}
        for k, v in self.H.items():
            h64 = v / max(1, self.n[k])
            h32 = h64.float()
            out_H[k] = (h32 if is_gram_psd(h32, 1e-3) else h64).cpu()
        return {"H": out_H, "leader": dict(self.leader), "n": dict(self.n), "n_tok": self.total_tokens()}


def merge_results(parts: list) -> dict:
    """HessianHooks results of several forwards of ONE weight set (a looped layer's applications, fitq.convert.families.inkling2), as
    one result: per linear, the token-weighted sum of its applications' statistics, i.e. E[x x^T] over every token
    that reached it. Linears keep a shared group (one leader, one Hessian) only where they shared their input in EVERY
    application and ran in the same applications (an application may group q/k/v that another feeds separately); the
    leader is the group's first linear in order of first appearance, which is also the result's linear order."""
    histories: dict[str, list[tuple[int, str]]] = {}
    n_tok = 0
    for app, h in enumerate(parts):
        n_tok += int(h.get("n_tok") or max(h.get("n", {}).values(), default=0))
        for name, ld in h["leader"].items():
            histories.setdefault(name, []).append((app, ld))

    # The application indices distinguish linears that ran in different passes.
    # Iterating in first-seen order preserves the canonical leader of each group.
    group_leaders: dict[tuple, str] = {}
    leader = {}
    for name, history in histories.items():
        leader[name] = group_leaders.setdefault(tuple(history), name)

    from fitq.convert.syrk import is_gram_psd

    out_H, counts = {}, {}
    for history, name in group_leaders.items():
        first_app, first_lead = history[0]
        total = torch.zeros_like(parts[first_app]["H"][first_lead], dtype=torch.float64)
        count = 0
        for app, ld in history:
            h = parts[app]
            total += h["H"][ld].double() * h["n"][ld]
            count += h["n"][ld]
        h64 = total / count
        del total
        h32 = h64.float()
        out_H[name] = h32 if is_gram_psd(h32, 1e-3) else h64
        del h64, h32
        counts[name] = count
    return {"H": out_H, "leader": leader, "n": counts, "n_tok": n_tok}


class _StopForward(Exception):
    """Internal early-exit signal raised by UpstreamTap once all target leaders in a pass are captured (A3-A2)."""


class _TapState(str, Enum):
    IDLE = "idle"
    PASS_X = "x"
    PASS_XT = "xt"
    REMOVED = "removed"


class UpstreamTap:
    """--upstream-lambda / --upstream-rho (study option, off by default): the earlier layers' error at every distinct
    dense linear input of a layer. The ORIGINAL layer runs twice on the same rows: on the original model's hidden states
    x (pass 'x') and on the compressed model's x~ (pass 'xt'); per leader (HessianHooks' grouping, given) with
    eta = x~ - x at the linear's input:
        C = E[x eta^T],   N = E[eta eta^T]
    (eta in the activations' dtype, products accumulated in fp32 per call and fp64 across calls, as HessianHooks).
    The error is that of the earlier layers only (layer granularity: the layer's own linears are original in both
    passes). Used by layer.round_dense (Activation Denoising, arXiv 2610.07522, Thm 1, with eta the measured error)."""

    def __init__(
        self,
        layer: nn.Module,
        leader: dict,
        layer_t: nn.Module | None = None,
        *,
        force_fp64: set[str] | None = None,
    ):
        """layer_t (--upstream-stages input): the module the 'xt' pass runs (the layer with its already rounded
        linears decoded in); None: `layer` itself (the layer's own linears original in both passes)"""
        self.leaders = sorted(set(leader.values()))
        self._force_fp64: set[str] = force_fp64 if force_fp64 is not None else set()
        self.handles = []
        for mod in (layer,) if layer_t is None or layer_t is layer else (layer, layer_t):
            lin = {n: m for n, m in mod.named_modules() if isinstance(m, nn.Linear)}
            missing = [n for n in self.leaders if n not in lin]
            if missing:
                raise RuntimeError(f"UpstreamTap: leaders {missing} are not linears of the layer")
            self.handles += [lin[n].register_forward_pre_hook(self._hook(n)) for n in self.leaders]
        self._state = _TapState.IDLE
        self._allow_stop = False
        self.X: dict[str, torch.Tensor] = {}
        self.C: dict[str, torch.Tensor] = {}
        self.N: dict[str, torch.Tensor] = {}
        self.n: dict[str, int] = {}
        self.valid_mask: torch.Tensor | None = None

    @property
    def mode(self) -> str | None:
        return None if self._state in (_TapState.IDLE, _TapState.REMOVED) else self._state.value

    def _hook(self, name):
        def f(mod, inp):
            x = inp[0]
            X = x.reshape(-1, x.shape[-1])
            vm = _resolve_projection_valid_mask(self.valid_mask, x, X, caller="UpstreamTap", name=name)
            if vm is not None:
                X = X[vm.to(X.device)]
            if self._state == _TapState.PASS_X:
                if name in self.X:
                    raise RuntimeError(f"UpstreamTap: {name} ran twice in one call")
                self.X[name] = X
                if self._allow_stop and len(self.X) == len(self.leaders):
                    raise _StopForward()
                return
            if self._state != _TapState.PASS_XT:
                raise RuntimeError(f"UpstreamTap: {name} ran outside a pass (state={self._state.value!r})")
            X0 = self.X.pop(name)
            if X.shape[0] == 0:
                if self._allow_stop and not self.X:
                    raise _StopForward()
                return
            E = (X.float() - X0.float()).to(X.dtype)
            Et = E.T.contiguous()
            if name not in self.C:
                width = int(X.shape[1])
                acc_dev = torch.device("cpu") if wide_fp64_to_host(X.device, width, fp64_matrices=2) else X.device
                self.C[name] = torch.zeros((width, width), dtype=torch.float64, device=acc_dev)
                self.N[name] = torch.zeros_like(self.C[name])
                self.n[name] = 0
            # Transfer each product separately so accumulation stays FP64 in call order
            # without keeping two wide GPU products live simultaneously.
            if name in self._force_fp64:
                x0_64 = X0.double()
                e_64 = (X.double() - x0_64)
                c = x0_64.T @ e_64
                self.C[name].add_(c.to(self.C[name].device))
                del c, x0_64
                nn_ = e_64.T @ e_64
                self.N[name].add_(nn_.to(self.N[name].device))
                del nn_, e_64, Et, E, X0
            else:
                c = _mm32(X0.T.contiguous(), Et)
                self.C[name].add_(c.to(self.C[name].device))
                del c
                nn_ = _mm32(Et, Et)
                self.N[name].add_(nn_.to(self.N[name].device))
                del nn_, Et, E, X0
            self.n[name] += X.shape[0]
            if self._allow_stop and not self.X:
                raise _StopForward()

        return f

    @torch.no_grad()
    def pair(self, run, x: torch.Tensor, xt: torch.Tensor, run_t=None):
        """run(x) = the original layer's forward on hidden states x; run_t (default run) = layer_t's on xt; x, xt: the
        same rows' original / compressed"""
        if self._state != _TapState.IDLE:
            raise RuntimeError(f"UpstreamTap.pair() in state {self._state.value!r} (expected 'idle')")
        self._state = _TapState.PASS_X
        self._allow_stop = True
        try:
            run(x)
        except _StopForward:
            pass
        except BaseException:
            self._state = _TapState.IDLE
            self.X.clear()
            raise
        finally:
            self._allow_stop = False
        self.second(run_t or run, xt)

    def first(self):
        """the next forward call is the 'x' pass (convert's capture runs it as its own base forward: one forward of
        the original layer on x serves the statistics and the correction, the same tensors as a separate pass)"""
        if self._state != _TapState.IDLE:
            raise RuntimeError(f"UpstreamTap.first() in state {self._state.value!r} (expected 'idle')")
        self._state = _TapState.PASS_X
        self._allow_stop = False

    @torch.no_grad()
    def second(self, run_t, xt: torch.Tensor):
        """after the 'x' pass: run_t(xt) = the 'xt' pass of the same rows"""
        if self._state != _TapState.PASS_X or sorted(self.X) != self.leaders:
            self._state = _TapState.IDLE if self._state != _TapState.REMOVED else _TapState.REMOVED
            seen = sorted(self.X)
            self.X.clear()
            raise RuntimeError(f"UpstreamTap: leaders seen {seen} != {self.leaders}")
        self._state = _TapState.PASS_XT
        self._allow_stop = True
        try:
            run_t(xt)
        except _StopForward:
            pass
        except BaseException:
            self.X.clear()
            raise
        finally:
            self._allow_stop = False
            self._state = _TapState.IDLE
        if self.X:
            left = sorted(self.X)
            self.X.clear()
            raise RuntimeError(f"UpstreamTap: leaders {left} not seen in the compressed pass")

    def remove(self):
        if self._state == _TapState.REMOVED:
            return
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.X.clear()
        self._state = _TapState.REMOVED

    def result(self, h_n: dict | None = None, *, keep_fp64: set[str] | None = None) -> dict:
        out = {}
        for k in self.C:
            denom = max(1, int(self.n[k]), int(h_n.get(k, 0)) if h_n else 0)
            c64 = self.C[k] / denom
            n64 = self.N[k] / denom
            if keep_fp64 and k in keep_fp64:
                out[k] = {"C": c64.cpu(), "N": n64.cpu()}
            else:
                out[k] = {"C": c64.float().cpu(), "N": n64.float().cpu()}
        return out


def _select_valid_rows(tensor: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Keep boolean indexing's shape check for malformed inputs. Integer indices alone
    # would silently accept a longer tensor when all selected indices are in bounds.
    if tensor.ndim == 0 or tensor.shape[0] != mask.numel() or tensor.layout != torch.strided:
        return tensor[mask.to(tensor.device)]
    return tensor.index_select(0, rows.to(tensor.device))


class _RecordedCallList(list):
    """In-memory recorded expert call list carrying optional MoE coverage top-up metadata."""

    topup_start: int | None = None
    topup_quota: int | None = None


class ExpertRecorder:
    """Records the routed experts' input and routing of every forward call on the host. `counts` = routed tokens per
    expert so far; `stop_at` = N (coverage top-up): a call is recorded only while some expert has fewer than N.
    inputs=False (a layer that is only forwarded, `convert --layers`): the routing only, (None, idx, None) per call:
    counts, ntok and the coverage record are the same, no expert input is copied to the host.
    w (--position-weights, fitq.convert.posw): the per-token weights [tokens] of the next call(s), recorded as a 4th element
    of each recorded call (x, idx, weights, w); None (the decided recipe): 3-element calls, as before.
    spill (--capture-spill; OFF by default = None: the calls are a list on the host, as before): a new, empty directory;
    each recorded call is written there as one shard at once (SpilledCalls) and only the shard list stays on the host.
    per_call: every recorded call's routed tokens per expert (the coverage file's counts without reading the calls
    back: a spilled layer's base calls were re-read from the disk for them)."""

    def __init__(
        self,
        ex,
        inputs: bool = True,
        spill: Path | None = None,
        *,
        online: bool | None = None,
        ad_cap: int = 0,
        shares: bool = False,
    ):
        from fitq.convert.expert_tap_fast import OnlineExpertTap, should_enable_online_etap

        ad_cap_i = int(ad_cap)
        if ad_cap_i < 0:
            raise ValueError(f"ExpertRecorder: ad_cap must be >= 0, got {ad_cap!r}")
        self.ex, self.calls = ex, (_RecordedCallList() if spill is None else SpilledCalls(spill))
        self.ad_cap = ad_cap_i
        self.w: torch.Tensor | None = None
        self.valid_mask: torch.Tensor | None = None
        E = ex.gate_up_proj.shape[0]
        self.counts, self.ntok, self._stop_at = torch.zeros(E, dtype=torch.long), 0, None
        self.topup_start: int | None = None
        self.per_call: list[torch.Tensor] = []
        self.on = True   # False: a forward call that is not recorded (the fused correction pass on x~)
        self._online_spill = spill
        self._in_capshard = False
        self._spill_this_call = False
        self._spill_counts_lb: torch.Tensor | None = None
        self._replay_pool = False
        self._on_stop_at_cb = None
        self._online = (
            OnlineExpertTap(ex, ad_cap=ad_cap_i, shares=shares)   # shares: --clean-dead empirical (clean_dead_shares)
            if should_enable_online_etap(ex, inputs=inputs, spill=spill, online=online)
            else None
        )
        fwd = ex.forward

        def _valid_call(hs, idx, wt, *, skip_empty=False):
            w = self.w
            if self.valid_mask is None:
                return hs, idx, wt, w
            vm = self.valid_mask.reshape(-1).to(dtype=torch.bool)
            if vm.numel() != hs.shape[0]:
                raise RuntimeError(f"ExpertRecorder: {hs.shape[0]} expert-input tokens, "
                                   f"{vm.numel()} valid_mask entries")
            # Find the valid rows once on the mask's device. Share the index across
            # activations and routes, and use the original for host position weights.
            rows = vm.nonzero(as_tuple=True)[0]
            if skip_empty and rows.numel() == 0:
                return None
            rows_dev = rows.to(hs.device)
            hs_use = _select_valid_rows(hs, rows_dev, vm)
            idx = _select_valid_rows(idx, rows_dev, vm)
            wt = _select_valid_rows(wt, rows_dev, vm)
            if w is not None:
                if w.numel() != hs.shape[0]:
                    raise RuntimeError(f"ExpertRecorder: {hs.shape[0]} expert-input tokens, "
                                       f"{w.numel()} position weights")
                w = _select_valid_rows(w, rows, vm)
            return hs_use, idx, wt, w

        def _append_raw_call(hs_use, idx_use, wt_use, w_use) -> torch.Tensor:
            idx = idx_use.detach().to(torch.int32).cpu()
            if not inputs:
                call, src = (None, idx, None), (None, idx_use, None)
            elif w_use is None:
                call = (hs_use.detach().cpu(), idx, wt_use.detach().cpu())
                src = (hs_use, idx_use, wt_use)
            else:
                if w_use.numel() != hs_use.shape[0]:
                    raise RuntimeError(f"ExpertRecorder: {hs_use.shape[0]} expert-input tokens, "
                                       f"{w_use.numel()} position weights")
                call = (hs_use.detach().cpu(), idx, wt_use.detach().cpu(),
                        w_use.detach().to(torch.float32).cpu())
                src = (hs_use, idx_use, wt_use, w_use)
            if isinstance(self.calls, SpilledCalls):
                # a host copy of its own (a card's tensors): the shard is written behind the forward; an element
                # that IS the caller's tensor (a CPU run) is written at once, before the caller can change it
                self.calls.append(call, behind=not any(c is not None and c.data_ptr() == s.data_ptr()
                                                       for c, s in zip(call, src)))
            else:
                self.calls.append(call)
            return torch.bincount(idx.reshape(-1).long(), minlength=E)[:E]

        def f(hidden_states, top_k_index, top_k_weights, *args, **kw):
            if self.on and (self._stop_at is None or int(self.counts.min()) < self._stop_at):
                is_topup = self._stop_at is not None
                topup_mask = (
                    (self.counts < int(self._stop_at))
                    if (is_topup and not self._in_capshard)
                    else None
                )
                if self._online is not None and not (is_topup and self._replay_pool):
                    hook_res: dict = {"called": False, "n_e": None}

                    def _tap_hook(hs_in, x_r, h_r, tok, wts, counts_t, offs):
                        hook_res["called"] = True
                        hook_res["n_e"] = self._online.feed_from_dispatch(
                            hs_in, x_r, h_r, tok, wts, counts_t, offs,
                            pw=self.w, valid_mask=self.valid_mask,
                            topup_mask=topup_mask, topup_only=is_topup,
                        )

                    ex._fitq_online_tap_hook = _tap_hook
                    try:
                        out = fwd(hidden_states, top_k_index, top_k_weights, *args, **kw)
                    finally:
                        ex._fitq_online_tap_hook = None

                    call = _valid_call(hidden_states, top_k_index, top_k_weights, skip_empty=True)
                    if call is None:
                        return out
                    hs_use, idx_use, wt_use, w_use = call

                    if hook_res["called"]:
                        n_e = hook_res["n_e"]
                    else:
                        n_e = self._online.feed_fallback(
                            hs_use, idx_use.long(), wt_use, pw=w_use,
                            topup_mask=topup_mask, topup_only=is_topup,
                        )
                    if self._spill_this_call:
                        # Compact pool spills BEFORE D2H & disk write: keep only rows routed to experts
                        # whose verified lower-bound count is still < stop_at (slashes pool NVMe writes 5-10x).
                        spilled_compact = False
                        if (
                            inputs
                            and is_topup
                            and self._stop_at is not None
                            and isinstance(self.calls, SpilledCalls)
                            and hs_use.shape[0] > 0
                        ):
                            lb = self._spill_counts_lb if self._spill_counts_lb is not None else self.counts
                            elig_dev = (lb < int(self._stop_at)).to(device=idx_use.device)
                            used_dev = elig_dev[idx_use.long()].any(dim=1)
                            if not bool(used_dev.all().item()):
                                x_c = hs_use[used_dev].detach().cpu()
                                idx_c = idx_use.detach().to(torch.int32).cpu()
                                wt_c = wt_use.detach().cpu()
                                used_c = used_dev.detach().to(device="cpu", dtype=torch.bool)
                                if w_use is None:
                                    pw_c = None
                                    behind = not any(
                                        c.data_ptr() == s.data_ptr()
                                        for c, s in ((x_c, hs_use), (idx_c, idx_use), (wt_c, wt_use))
                                    )
                                else:
                                    if w_use.numel() != hs_use.shape[0]:
                                        raise RuntimeError(
                                            f"ExpertRecorder: {hs_use.shape[0]} expert-input tokens, "
                                            f"{w_use.numel()} position weights"
                                        )
                                    pw_c = w_use.detach().to(torch.float32).cpu()
                                    behind = not any(
                                        c.data_ptr() == s.data_ptr()
                                        for c, s in ((x_c, hs_use), (idx_c, idx_use), (wt_c, wt_use), (pw_c, w_use))
                                    )
                                self.calls.append_compact(x_c, idx_c, wt_c, pw_c, used_c, behind=behind)
                                spilled_compact = True
                        if not spilled_compact:
                            _append_raw_call(hs_use, idx_use, wt_use, w_use)
                    self.per_call.append(n_e)
                    self.counts += n_e
                    self.ntok += int(hs_use.shape[0])
                    return out

                hs_use, idx_use, wt_use, w_use = _valid_call(hidden_states, top_k_index, top_k_weights)
                if self.valid_mask is not None and hs_use.shape[0] == 0:
                    return fwd(hidden_states, top_k_index, top_k_weights, *args, **kw)
                n_e = _append_raw_call(hs_use, idx_use, wt_use, w_use)
                if topup_mask is not None:
                    n_e = n_e * topup_mask.to(dtype=n_e.dtype)
                self.per_call.append(n_e)
                self.counts += n_e
                self.ntok += hs_use.shape[0]
            return fwd(hidden_states, top_k_index, top_k_weights, *args, **kw)

        self._fwd = fwd
        ex.forward = f

    @property
    def stop_at(self):
        return self._stop_at

    @stop_at.setter
    def stop_at(self, val):
        if val is not None and self.topup_start is None:
            self.topup_start = len(self.per_call)
        self._stop_at = val
        if val is not None and hasattr(self.calls, "topup_quota"):
            self.calls.topup_start = self.topup_start
            self.calls.topup_quota = int(val)
        cb = self._on_stop_at_cb
        if cb is not None and val is not None:
            cb(val)

    def remove(self):
        self.ex.forward = self._fwd
        if hasattr(self.ex, "_fitq_online_tap_hook"):
            self.ex._fitq_online_tap_hook = None
        if self._online is not None and not self._in_capshard:
            self.calls = self._online.to_precomputed(n_calls=len(self.per_call), spill_dir=self._online_spill)
            self._online = None


SPILL_FORMAT = "fitq.calls-spill/2"   # the calls file (<transient>/capture/L###.calls.pt) as a shard index
#                                         (/1: sha256 per shard, read on every pass; /2: xxh3_128)


def _default_shard_digest_algo() -> str:
    try:
        import xxhash as _xx  # noqa: F401
        return "xxh3_128"
    except ImportError:
        return "blake2b_128"


def shard_digest(data, *, algo: str | None = None) -> str:
    """Fast 128-bit integrity digest for spilled capture shards.

    Uses ``xxhash.xxh3_128`` when ``xxhash`` is installed, or stdlib ``hashlib.blake2b(digest_size=16)``
    when ``xxhash`` is absent so conversion never fails late in ``convert`` on a missing optional package.
    """
    if algo == "blake2b_128":
        return hashlib.blake2b(data, digest_size=16).hexdigest()
    try:
        import xxhash
        return xxhash.xxh3_128_hexdigest(data)
    except ImportError:
        if algo == "xxh3_128":
            raise RuntimeError("spilled shard was indexed with xxh3_128 but 'xxhash' is not installed") from None
        return hashlib.blake2b(data, digest_size=16).hexdigest()


class _SpillState(str, Enum):
    OPEN = "open"
    FLUSHED = "flushed"
    FAILED = "failed"


_VERIFIED_SHARDS: dict[tuple[str, str, int, str, str], tuple[int, int, int, int]] = {}
_VERIFIED_SHARDS_MAX = 16384


class SpilledCalls:
    """--capture-spill: the recorded expert calls of one layer as shard files (one torch.save'd call tuple each, the
    same tensors, dtypes and strides the in-memory list holds) in `dir`, in call order. append() writes a shard and
    keeps only its entry (file, bytes, xxh3_128, element shapes / dtypes); iteration reads one shard at a time
    (concurrent large reads, fitq.convert.runtime.streamio.read_file), checks its size, check sum and shapes, and yields the call
    tuple (its tensors map the shard file: torch.load mmap): the same calls in the same order as the list, any number
    of passes (round_experts reads them once per tap chunk; streamio.calls_on loads them ahead of the tap).
    append(call, behind=True) (the recorder, for a call whose tensors are host copies of its own): the shard is
    serialised, written and hashed by a writer thread while the caller goes on (at most WRITE_AHEAD calls queued),
    in call order, the same bytes; `shards`, len(), iteration and write_index() first wait for every queued shard
    (flush: a writer error is raised there or by the next append)."""

    WRITE_AHEAD = 2

    def __init__(self, dir: Path, shards: list | None = None, *, topup_start: int | None = None, topup_quota: int | None = None):
        self.dir = Path(dir)
        self._shards = [] if shards is None else shards
        self._n = len(self._shards)    # calls appended (queued ones included): the next shard's number
        self._q: queue.Queue | None = None
        self._th: threading.Thread | None = None
        self._err: BaseException | None = None
        self._state = _SpillState.OPEN
        self._verified: set[str] = set()
        self.topup_start: int | None = topup_start
        self.topup_quota: int | None = topup_quota

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        self.flush(raise_on_error=(et is None))

    @property
    def shards(self) -> list:
        self.flush()
        return self._shards

    def _write(self, name: str, call: tuple, extra_meta: dict | None = None) -> None:
        from fitq.convert.runtime.atomic import atomic_write_bytes, evict_page_cache

        buf = io.BytesIO()
        torch.save(call, buf)
        data = buf.getbuffer()
        out_p = self.dir / name
        atomic_write_bytes(out_p, data)
        evict_page_cache(out_p, sync=True)
        alg = _default_shard_digest_algo()
        entry = {"file": name, "bytes": data.nbytes, alg: shard_digest(data, algo=alg), "parts": _parts(call)}
        if extra_meta:
            entry.update(extra_meta)
        self._shards.append(entry)
        del data, buf

    def _writer(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                if self._err is None:
                    self._write(*item)
            except BaseException as e:   # noqa: BLE001 - raised by flush / the next append
                self._err = e
                self._state = _SpillState.FAILED
            finally:
                self._q.task_done()

    def _raise(self) -> None:
        if self._err is not None:
            self._state = _SpillState.FAILED
            raise RuntimeError(f"{self.dir}: writing a spilled expert call failed") from self._err

    def _enqueue_write(self, call: tuple, *, behind: bool = False, extra_meta: dict | None = None) -> None:
        self._raise()
        self._state = _SpillState.OPEN
        name = f"c{self._n:06d}.pt"
        self._n += 1
        if not behind:
            self.flush()
            self._write(name, call, extra_meta)
            return
        if self._th is None:
            self._q = queue.Queue(maxsize=self.WRITE_AHEAD)
            self._th = threading.Thread(target=self._writer, name="spillwriter", daemon=True)
            self._th.start()
        self._q.put((name, call, extra_meta))

    def append(self, call: tuple, behind: bool = False) -> None:
        self._enqueue_write(call, behind=behind, extra_meta=None)

    def append_compact(
        self,
        x_compact: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        pw: torch.Tensor | None,
        used_mask: torch.Tensor,
        *,
        behind: bool = False,
    ) -> None:
        """Spill a row-compacted pool call storing only ``x[used_mask]`` plus ``used_mask`` on disk."""
        call = (x_compact, idx, weights, used_mask) if pw is None else (x_compact, idx, weights, pw, used_mask)
        meta = {"compact_rows": int(idx.shape[0]), "compact_has_pw": pw is not None}
        self._enqueue_write(call, behind=behind, extra_meta=meta)

    def flush(self, *, raise_on_error: bool = True) -> None:
        """every queued shard written and in the list (the writer thread ends; a later append starts another)"""
        if self._th is not None:
            self._q.put(None)
            self._th.join()
            self._q = self._th = None
        if self._err is not None:
            self._state = _SpillState.FAILED
            if raise_on_error:
                self._raise()
        else:
            self._state = _SpillState.FLUSHED

    def __len__(self) -> int:
        return len(self.shards)

    def iter_compact(self):
        """Yield ``(raw_call, is_compact, compact_has_pw)`` with full shard integrity verification and zero expansion."""
        from fitq.convert.runtime.atomic import evict_page_cache
        from fitq.convert.runtime.streamio import read_file
        scratch: list = []
        dir_key = str(self.dir.resolve())
        for s in self.shards:
            fname = s["file"]
            p = self.dir / fname
            alg = "blake2b_128" if "blake2b_128" in s else "xxh3_128"
            cache_key = (dir_key, fname, int(s["bytes"]), alg, str(s.get(alg, "")))
            st_info = p.stat()
            stat_sig = (st_info.st_ino, st_info.st_size, st_info.st_mtime_ns, st_info.st_ctime_ns)
            if _VERIFIED_SHARDS.get(cache_key) == stat_sig:
                self._verified.add(fname)
            elif fname in self._verified:
                self._verified.discard(fname)
            if fname not in self._verified:
                data = read_file(p, scratch)
                evict_page_cache(p)
                if len(data) != s["bytes"] or alg not in s or shard_digest(data, algo=alg) != s[alg]:
                    raise RuntimeError(f"{p}: spilled expert call differs from its index entry (size / {alg})")
                call = torch.load(io.BytesIO(data), weights_only=False)
                del data
                self._verified.add(fname)
                if len(_VERIFIED_SHARDS) >= _VERIFIED_SHARDS_MAX:
                    _VERIFIED_SHARDS.clear()
                _VERIFIED_SHARDS[cache_key] = stat_sig
            else:
                call = torch.load(p, mmap=True, weights_only=False)
            if _parts(call) != s["parts"]:
                raise RuntimeError(f"{p}: spilled expert call's shapes / dtypes differ from its index entry")
            yield call, ("compact_rows" in s), bool(s.get("compact_has_pw", False))
            del call
            evict_page_cache(p)

    def __iter__(self):
        for call, is_compact, has_pw in self.iter_compact():
            if not is_compact:
                yield call
                continue
            if has_pw:
                x_c, idx, weights, pw, used = call
            else:
                x_c, idx, weights, used = call
                pw = None
            T = int(idx.shape[0])
            x_full = torch.zeros((T, int(x_c.shape[1])), dtype=x_c.dtype)
            if int(x_c.shape[0]) > 0:
                x_full[used] = x_c
            yield (x_full, idx, weights) if pw is None else (x_full, idx, weights, pw)

    def write_index(self, p: Path) -> None:
        """the calls file p as this shard list's index (atomic; the shard directory named relative to p's)"""
        idx = {
            "format": SPILL_FORMAT,
            "dir": os.path.relpath(self.dir, p.parent),
            "calls": len(self.shards),
            "shards": self.shards,
        }
        if self.topup_start is not None:
            idx["topup_start"] = int(self.topup_start)
        if self.topup_quota is not None:
            idx["topup_quota"] = int(self.topup_quota)
        from fitq.convert.runtime.atomic import tmp_tag
        tmp = p.with_name(f"{p.name}.{tmp_tag()}.tmp")
        try:
            torch.save(idx, tmp)
            os.replace(tmp, p)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def _parts(call: tuple) -> list:
    return [None if t is None else [list(t.shape), str(t.dtype)] for t in call]


def load_calls(p: Path):
    """A calls file (<transient>/capture/L###.calls.pt): the list of recorded calls, (--capture-spill) its shard
    index as a SpilledCalls, or (online ExpertTap) PrecomputedExpertGrams. A shard/binary missing or of another size:
    FileNotFoundError (the layer was finished and its shards deleted after the index was read)."""
    from fitq.convert.expert_tap_fast import ONLINE_GRAM_FORMAT, PrecomputedExpertGrams

    obj = torch.load(p, weights_only=False)
    if not isinstance(obj, dict):
        return obj
    if obj.get("format") == ONLINE_GRAM_FORMAT:
        return PrecomputedExpertGrams.from_index(obj, Path(p).parent)
    if obj.get("format") != SPILL_FORMAT:   # reject legacy or incompatible shard index formats
        raise RuntimeError(f"{p}: shard index format {obj.get('format')!r}, this converter reads {SPILL_FORMAT!r}")
    d = Path(p).parent / obj["dir"]
    for s in obj["shards"]:
        if (d / s["file"]).stat().st_size != s["bytes"]:
            raise FileNotFoundError(f"{d / s['file']}: {s['bytes']} bytes indexed, another size on disk")
    return SpilledCalls(
        d, obj["shards"],
        topup_start=obj.get("topup_start"),
        topup_quota=obj.get("topup_quota"),
    )


def spill_dir(cap: Path, name: str) -> Path:
    """a new, empty shard directory of step `name` ('L###' / 'MTP') under the capture directory: a recapture (resumed
    lead) never writes into the shards an earlier index names (a card worker may be reading them)"""
    from fitq.convert.runtime.atomic import host_tag, multi_host_enabled
    tag = f"{host_tag()}.{os.getpid()}" if multi_host_enabled() else str(os.getpid())
    d = Path(cap) / f"{name}.spill.{tag}.{time.time_ns()}"
    d.mkdir(parents=True)
    return d


def drop_spill(cap: Path, name: str) -> None:
    """every shard directory of step `name` (the step is assembled; its calls file is deleted first)"""
    from fitq.convert.expert_tap_fast import cleanup_etap_shm_loc

    for d in Path(cap).glob(f"{name}.spill.*"):
        cleanup_etap_shm_loc(d)
        shutil.rmtree(d, ignore_errors=True)


def _gram(X: torch.Tensor) -> torch.Tensor:
    from fitq.convert.syrk import syrk_gram

    return syrk_gram(X, psd_tol=None)


def _gram_add_lower(H: torch.Tensor, X: torch.Tensor) -> bool:
    from fitq.convert.syrk import gram_lower_add_

    return gram_lower_add_(H, X)


def down_input(ex, x: torch.Tensor, e: int, *, w_gu: torch.Tensor | None = None) -> torch.Tensor:
    """a = act(gate_e x, up_e x) in the input's dtype (as the HF forward computes it; Qwen3.5 experts: no bias,
    gate rows first in gate_up_proj)."""
    w = w_gu if w_gu is not None else ex.gate_up_proj[e]
    if w.device != x.device:
        w = expert_to_device(w, x.device, non_blocking=True)
    gu = F.linear(x, expert_to_device(w, x.device))
    if hasattr(ex, "_apply_gate"):
        return ex._apply_gate(gu)
    g, u = gu.chunk(2, -1)
    return ex.act_fn(g) * u


def _slice_experts(t: torch.Tensor, ids: list[int]) -> torch.Tensor:
    """Zero-copy slice ``t[e0:e1]`` when ``ids`` is a contiguous range, else gather ``t[ids]``."""
    if ids and ids[-1] - ids[0] + 1 == len(ids) and all(ids[k] == ids[0] + k for k in range(len(ids))):
        return t[ids[0] : ids[-1] + 1]
    return t[ids]


class CompactTail:
    """After the spill reader verifies a call, transfer only rows needed by any eligible expert.

    Reads write-time compacted shards directly (zero expansion back to [T, D]) while validating
    fail-closed that every runtime-eligible token row was preserved at write time.
    """

    def __init__(self, source):
        self.source = source

    def __iter__(self):
        counts = self.source.n.clone()
        tc = self.source.tail_calls
        if hasattr(tc, "iter_compact"):
            raw_it = tc.iter_compact()
        else:
            raw_it = ((c, False, False) for c in tc)
        for call, is_compact, has_pw in raw_it:
            if is_compact:
                if has_pw:
                    x_c, idx, weights, pw, write_used = call
                else:
                    x_c, idx, weights, write_used = call
                    pw = None
                if idx.ndim != 2 or idx.shape != weights.shape or write_used.shape != (idx.shape[0],):
                    raise RuntimeError("invalid compact tail routing shape")
                ids = idx.long()
                if ((ids < 0) | (ids >= len(counts))).any():
                    raise RuntimeError("invalid tail expert index")
                eligible = counts < self.source.topup_quota
                used = eligible[ids].any(1)
                if (used & ~write_used).any():
                    raise RuntimeError("compact pool shard missing required eligible row")
                counts.add_(torch.bincount(ids.flatten(), minlength=len(counts)) * eligible)
                mapping = used.long().cumsum(0) - 1
                x_out = x_c if torch.equal(used, write_used) else x_c[used[write_used]]
                yield x_out, idx, weights, pw, mapping
            else:
                x, idx, weights, *position = call
                if idx.ndim != 2 or idx.shape[0] != x.shape[0] or idx.shape != weights.shape:
                    raise RuntimeError("invalid tail routing shape")
                ids = idx.long()
                if ((ids < 0) | (ids >= len(counts))).any():
                    raise RuntimeError("invalid tail expert index")
                eligible = counts < self.source.topup_quota
                used = eligible[ids].any(1)
                counts.add_(torch.bincount(ids.flatten(), minlength=len(counts)) * eligible)
                # Preserve original token ordinals, slot order and unmodified position weights.
                mapping = used.long().cumsum(0) - 1
                yield x[used], idx, weights, position[0] if position else None, mapping


_ROUTE_CACHE_DEVICE_BYTES = 128 << 20


def _stage_route(groups, device_bytes: int, route_bytes: int):
    # Spill indices and weights to the host when the device cache is full.
    if device_bytes + route_bytes <= _ROUTE_CACHE_DEVICE_BYTES:
        return groups
    tok, weights, counts, offsets = groups
    return tok.cpu(), weights.cpu(), counts, offsets


class ExpertRouteCache:
    """Layer-local routes and replay metadata shared by expert tap chunks."""

    def __init__(self):
        self.scratch: dict = {}
        self._routes: dict = {}
        self._device_bytes: dict[torch.device, int] = {}

    def get(self, call_idx: int):
        return self._routes.get(call_idx)

    def store_new(self, call_idx: int, groups, device: torch.device) -> None:
        route_bytes = groups[0].nbytes + groups[1].nbytes
        src_device = groups[0].device
        stored = _stage_route(groups, self._device_bytes.get(src_device, 0), route_bytes)
        self._routes[call_idx] = stored
        # Count the tensors on their storage device, including CPU spill.
        storage_device = stored[0].device
        self._device_bytes[storage_device] = self._device_bytes.get(storage_device, 0) + route_bytes

    def clear(self) -> None:
        self.scratch.clear()
        self._routes.clear()
        self._device_bytes.clear()


class ExpertTap:
    """Expert Hessian ingredients over the recorded calls:
    Hall = E_t[x x^T], R_e = (1/N) sum_t g_te x x^T, Ad_e = E_t[a_e a_e^T], Rd_e = (1/N) sum_t g_te a_e a_e^T, gbar_e,
    n_e (routed tokens). subset: only these experts (memory: chunks of experts).
    Position weights (--position-weights, fitq.convert.posw; calls recorded with a 4th element pw [tokens]): every token's
    terms times pw_t (x, a scaled by sqrt(pw_t), g_te pw_t in R_e / Rd_e / gsum_e) and the means over sum_t pw_t; n_e
    stays the routed-token count. Calls without weights take the unchanged arithmetic; a mix is refused."""

    def __init__(self, ex, subset: list[int], *, cached_hall: torch.Tensor | None = None, device=None,
                 route_cache: ExpertRouteCache | dict | None = None, ad_cap: int = 0):
        ad_cap_i = int(ad_cap)
        if ad_cap_i < 0:
            raise ValueError(f"ExpertTap: ad_cap must be >= 0, got {ad_cap!r}")
        self.ex = ex
        self.ids = [int(e) for e in subset]
        self._route_cache = route_cache
        self.ad_cap = ad_cap_i
        E, D = len(self.ids), ex.gate_up_proj.shape[2]
        gated = getattr(ex, "_experts_gated", True)
        I = ex.down_proj.shape[2] if hasattr(ex, "down_proj") else (ex.gate_up_proj.shape[1] // (2 if gated else 1))
        dev = torch.device(device) if device is not None else ex.gate_up_proj.device
        self.dev = dev
        self.R = torch.zeros(E, D, D, device=dev, dtype=torch.float64)
        self.Rd = torch.zeros(E, I, I, device=dev, dtype=torch.float64)
        self.Ad = torch.zeros(E, I, I, device=dev, dtype=torch.float64)
        self._cached_hall = cached_hall
        self.Hall = None if cached_hall is not None else torch.zeros(D, D, device=dev, dtype=torch.float64)
        self.gsum = torch.zeros(E, device=dev, dtype=torch.float64)
        self.n = torch.zeros(E, device=dev, dtype=torch.long)
        self.app_n = torch.zeros(E, device=dev, dtype=torch.long)   # application-local counts (independent of load_state for looped models)
        self.fired = FiredAccum(E, I, D)   # which neurons were non-zero on a token of their expert (expert_fired)
        self.ad_tok = torch.zeros(E, dtype=torch.long)
        self.ad_wsum: torch.Tensor | None = None
        self._has_ad_counts: bool = ad_cap_i > 0
        self._ad_eligible: list[bool] | None = None
        self.N = 0
        self.Wsum = None      # sum of the position weights fed (None: unweighted calls)
        self._offloaded = (ex.gate_up_proj.device != dev)
        self._gu_sub: torch.Tensor | None = None
        self._gu_chunk = max(1, E)
        from fitq.convert.expert_tap_fast import BufferedGramAccum, can_batch_down_input

        self._can_batch_dn = bool(dev.type == "cuda" and can_batch_down_input(ex))
        self._r_buf = BufferedGramAccum(E, D) if (dev.type == "cuda" and E > 0 and D >= 512) else None
        self._rd_buf = BufferedGramAccum(E, I) if (dev.type == "cuda" and E > 0 and I >= 256) else None
        # a share sink on the experts module (clean_dead_shares, --clean-dead empirical): each neuron's largest share
        # of its expert's output, from the activations this tap computes for Rd; without a sink nothing is allocated
        self._share_sink = _cds.sink_of(ex)
        self._shares = _cds.accum_for(ex, E, I, dev, self.ids)
        if self._offloaded and E > 0:
            single_gu_b = int(ex.gate_up_proj[0].numel()) * int(ex.gate_up_proj.element_size())
            chunk_budget = min(2 << 30, int(getattr(ex, "_offload_chunk_budget_bytes", 4 << 30)))
            explicit = getattr(ex, "_offload_expert_chunk", None)
            if explicit is not None and int(explicit) > 0:
                max_stage = max(1, int(explicit))
            else:
                max_stage = max(1, chunk_budget // max(1, single_gu_b))
            if E <= max_stage:
                self._gu_sub = expert_to_device(_slice_experts(ex.gate_up_proj, self.ids), dev, non_blocking=True)
                self._gu_chunk = E
            else:
                self._gu_chunk = max(1, max_stage)

    def _route_groups(self, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        """Group routed slots by expert in one stable sort + bincount (exact same per-expert token order as
        torch.where(top_k_index == e), 1 GPU->CPU sync instead of len(self.ids))."""
        K = top_k_index.shape[1]
        E_tot = self.ex.gate_up_proj.shape[0]
        flat = top_k_index.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E_tot).tolist()
        tok_all = torch.div(order, K, rounding_mode="floor")
        w_all = top_k_weights.reshape(-1)[order].float()
        offs = [0] * (E_tot + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs[e + 1] = acc
        return tok_all, w_all, counts, offs

    def _route_groups_cached(self, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, call_idx: int | None):
        cache = self._route_cache
        if cache is None or call_idx is None:
            return self._route_groups(top_k_index, top_k_weights)
        cached = cache.get(call_idx)
        if cached is not None:
            tok_all, w_all, counts, offs = cached
            if tok_all.device != self.dev:
                tok_all = tok_all.to(self.dev, non_blocking=True)
                w_all = w_all.to(self.dev, non_blocking=True)
            return tok_all, w_all, counts, offs
        groups = self._route_groups(top_k_index, top_k_weights)
        if isinstance(cache, ExpertRouteCache):
            cache.store_new(call_idx, groups, self.dev)
        else:
            # A caller-owned dict may have been prefilled or modified between taps.
            src_device = groups[0].device
            cur_bytes = sum(t[0].nbytes + t[1].nbytes for t in cache.values()
                            if isinstance(t, tuple) and t[0].device == src_device)
            cache[call_idx] = _stage_route(groups, cur_bytes, groups[0].nbytes + groups[1].nbytes)
        return groups

    def _feed_group(self, x, tok_all, w_all, counts, offs, j0: int, j1: int, gu_src, *, pw=None, sp=None, pw_sum: float | None = None, topup_quota: int | None = None):
        """Process experts ``j0..j1`` using batched ``down_input`` and buffered FP32 Gram updates when on CUDA."""
        from fitq.convert.expert_tap_fast import batched_down_inputs, down_group_size

        is_topup = topup_quota is not None
        n_grp = j1 - j0
        if self._can_batch_dn and n_grp >= 2 and not is_topup:
            i2 = int(self.ex.gate_up_proj.shape[1])
            g_step = down_group_size(int(x.shape[0]), i2, n_grp)
        else:
            g_step = 1
        r_buf, rd_buf = self._r_buf, self._rd_buf
        n_tok_x = int(x.shape[0])
        ad_elig = self._ad_eligible if (not is_topup and self.ad_cap > 0) else None

        def _accum_r(j: int, xr: torch.Tensor) -> None:
            if r_buf is not None:
                r_buf.add(j, xr, self.R)
            else:
                self.R[j].add_(_gram(xr))

        def _accum_rd(j: int, a: torch.Tensor, sw: torch.Tensor) -> None:
            self.fired.note(j, a, routed=not is_topup)   # the activations as computed, before cast and weights
            if self._shares is not None and not is_topup:
                self._shares.note(j, a)
            ar = a.float() * sw
            if rd_buf is not None:
                rd_buf.add(j, ar, self.Rd)
            else:
                self.Rd[j].add_(_gram(ar))

        for b0 in range(0, n_grp, g_step):
            b1 = min(n_grp, b0 + g_step)
            jb0, jb1 = j0 + b0, j0 + b1
            all_want_ad = ad_elig is None or all(ad_elig[j] for j in range(jb0, jb1))
            if g_step > 1 and (b1 - b0) >= 2 and all_want_ad:
                if gu_src is not None:
                    w_grp = gu_src[b0:b1]
                else:
                    w_grp = _slice_experts(self.ex.gate_up_proj, self.ids[jb0:jb1])
                a_grp = batched_down_inputs(self.ex, x, w_grp)
            else:
                a_grp = None
            for k_loc, j in enumerate(range(jb0, jb1)):
                e = self.ids[j]
                if is_topup and not self._eligible[j]:
                    continue
                c = counts[e]
                tk = sw = None
                if c:
                    s0 = offs[e]
                    tk = tok_all[s0:s0 + c]
                    w = w_all[s0:s0 + c] if pw is None else (w_all[s0:s0 + c] * pw[tk])
                    sw = w.sqrt()[:, None]
                    if self._tail_rows is not None:
                        tk = self._tail_rows[tk]
                    _accum_r(j, x[tk].float() * sw)
                    self.gsum[j] += w.sum().double()
                    self.n[j] += c
                    self.app_n[j] += c
                if not is_topup:
                    want_ad = ad_elig is None or ad_elig[j]
                    if want_ad:
                        a = a_grp[k_loc] if a_grp is not None else down_input(
                            self.ex, x, e, w_gu=(gu_src[b0 + k_loc] if gu_src is not None else None)
                        )
                        if _gram_add_lower(self._ad[j], a if sp is None else (a.float() * sp)) is not False:
                            self._ad_stale = True
                        if self._has_ad_counts:
                            self.ad_tok[j] += n_tok_x
                            if pw_sum is not None:
                                if self.ad_wsum is None:
                                    self.ad_wsum = torch.zeros(len(self.ids), dtype=torch.float64)
                                self.ad_wsum[j] += pw_sum
                        if c:
                            _accum_rd(j, a[tk], sw)
                    elif c:
                        a_routed = down_input(
                            self.ex, x[tk], e, w_gu=(gu_src[b0 + k_loc] if gu_src is not None else None)
                        )
                        _accum_rd(j, a_routed, sw)
                elif c:
                    a_routed = down_input(
                        self.ex, x[tk], e, w_gu=(gu_src[b0 + k_loc] if gu_src is not None else None)
                    )
                    _accum_rd(j, a_routed, sw)
            del a_grp

    @torch.no_grad()
    def feed(self, x, top_k_index, top_k_weights, pw=None, *, call_idx: int | None = None, valid_mask: torch.Tensor | None = None, topup_quota: int | None = None, tail_rows=None):
        self._tail_rows = tail_rows
        if tail_rows is not None and (valid_mask is not None or topup_quota is None or len(tail_rows) != len(top_k_index)):
            raise RuntimeError("incompatible compact tail")
        if topup_quota is not None:
            self._eligible = (self.app_n < int(topup_quota)).tolist()
        if valid_mask is not None:
            vm = valid_mask.reshape(-1).to(dtype=torch.bool)
            if vm.numel() != x.shape[0]:
                raise RuntimeError(f"ExpertTap: {x.shape[0]} tokens, {vm.numel()} valid_mask entries")
            rows = vm.nonzero(as_tuple=True)[0]
            rows_dev = rows.to(x.device)
            x = _select_valid_rows(x, rows_dev, vm)
            top_k_index = _select_valid_rows(top_k_index, rows_dev, vm)
            top_k_weights = _select_valid_rows(top_k_weights, rows_dev, vm)
            if pw is not None:
                pw = _select_valid_rows(pw, rows, vm)
            if x.shape[0] == 0:
                return
        is_topup = topup_quota is not None
        if not is_topup and (pw is None) != (self.Wsum is None) and self.N:
            raise RuntimeError("ExpertTap: calls with and without position weights mixed")
        self._ad_eligible = (self.n < self.ad_cap).cpu().tolist() if (not is_topup and self.ad_cap > 0) else None
        if pw is not None:
            return self._feed_w(x, top_k_index, top_k_weights, pw, call_idx=call_idx, topup_quota=topup_quota)
        if not is_topup:
            self.N += x.shape[0]
            if self.Hall is not None:
                self.Hall.add_(_gram(x))
        tok_all, w_all, counts, offs = self._route_groups_cached(top_k_index, top_k_weights, call_idx)
        if not self._offloaded or self._gu_sub is not None:
            self._feed_group(x, tok_all, w_all, counts, offs, 0, len(self.ids), self._gu_sub, topup_quota=topup_quota)
            return
        for j0 in range(0, len(self.ids), self._gu_chunk):
            j1 = min(len(self.ids), j0 + self._gu_chunk)
            gu_c = expert_to_device(_slice_experts(self.ex.gate_up_proj, self.ids[j0:j1]), self.dev, non_blocking=True)
            self._feed_group(x, tok_all, w_all, counts, offs, j0, j1, gu_c, topup_quota=topup_quota)
            del gu_c

    def _feed_w(self, x, top_k_index, top_k_weights, pw, *, call_idx: int | None = None, topup_quota: int | None = None):
        if pw.numel() != top_k_index.shape[0]:
            raise RuntimeError(f"ExpertTap: {top_k_index.shape[0]} tokens, {pw.numel()} position weights")
        is_topup = topup_quota is not None
        pw = pw.float()
        sp = pw.sqrt()[:, None]
        pw_sum: float | None = None
        if not is_topup:
            self.N += x.shape[0]
            pw_sum = float(pw.double().sum())
            self.Wsum = (self.Wsum or 0.0) + pw_sum
            if self.Hall is not None:
                self.Hall.add_(_gram(x.float() * sp))
        tok_all, w_all, counts, offs = self._route_groups_cached(top_k_index, top_k_weights, call_idx)
        if not self._offloaded or self._gu_sub is not None:
            self._feed_group(x, tok_all, w_all, counts, offs, 0, len(self.ids), self._gu_sub, pw=pw, sp=sp, pw_sum=pw_sum, topup_quota=topup_quota)
            return
        for j0 in range(0, len(self.ids), self._gu_chunk):
            j1 = min(len(self.ids), j0 + self._gu_chunk)
            gu_c = expert_to_device(_slice_experts(self.ex.gate_up_proj, self.ids[j0:j1]), self.dev, non_blocking=True)
            self._feed_group(x, tok_all, w_all, counts, offs, j0, j1, gu_c, pw=pw, sp=sp, pw_sum=pw_sum, topup_quota=topup_quota)
            del gu_c

    def _flush_gram_buffers(self) -> None:
        if self._r_buf is not None:
            self._r_buf.flush_all(self.R)
        if self._rd_buf is not None:
            self._rd_buf.flush_all(self.Rd)

    def result(self) -> dict:
        if self.R is None:
            raise RuntimeError("ExpertTap.result() already consumed")
        self._flush_gram_buffers()
        self._r_buf = None
        self._rd_buf = None
        self._gu_sub = None
        N = max(self.N, 1) if self.Wsum is None else self.Wsum
        if self._cached_hall is not None:
            hall_out = self._cached_hall
            self.Hall = None
        else:
            hall_out = self.Hall.div_(N).float()
            self.Hall = None
        R_out = self.R.div_(N).float()
        self.R = None
        Rd_out = self.Rd.div_(N).float()
        self.Rd = None
        if self._has_ad_counts:
            if self.Wsum is None:
                ad_denom = self.ad_tok.to(device=self.dev, dtype=torch.float64).clamp_min(1.0).view(-1, 1, 1)
            else:
                ws = self.ad_wsum if self.ad_wsum is not None else torch.full((len(self.ids),), float(self.Wsum), dtype=torch.float64)
                ad_denom = ws.to(device=self.dev, dtype=torch.float64).clamp_min(1e-30).view(-1, 1, 1)
            Ad_out = self.Ad.div_(ad_denom).float()
        else:
            Ad_out = self.Ad.div_(N).float()
        self.Ad = None
        gbar_out = self.gsum.div_(N).float()
        self.gsum = None
        if self._shares is not None:
            self._share_sink.deposit(self.ids, self._shares.state())
            self._shares = None
        return {"Hall": hall_out, "R": R_out, "Rd": Rd_out,
                "Ad": Ad_out, "gbar": gbar_out, "n": self.n.cpu(), "ntok": self.N,
                "experts": self.ids}

    def load_state(self, state: dict, *, hall_state: dict | None = None) -> None:
        """Restore exact FP64 accumulators saved from earlier passes of a looped layer before feeding new calls."""
        if self.N != 0 or self.Wsum is not None:
            raise RuntimeError("ExpertTap.load_state must be called on a fresh tap before feeding calls")
        if state.get("format") != ETAP_ACCUM_FORMAT:
            raise ValueError(f"ExpertTap.load_state: unexpected format {state.get('format')!r}")
        if list(state.get("experts", ())) != self.ids:
            raise ValueError("ExpertTap.load_state: expert ids mismatch")
        D, I = int(self.R.shape[-1]), int(self.Rd.shape[-1])
        if int(state["D"]) != D or int(state["I"]) != I:
            raise ValueError(f"ExpertTap.load_state: dims ({state['D']}, {state['I']}) != ({D}, {I})")
        packed = bool(state.get("packed_triu", False))
        self.R.copy_(unpack_sym_f64(state["R"], D, device=self.dev) if packed else state["R"].to(self.dev, torch.float64))
        self.Rd.copy_(unpack_sym_f64(state["Rd"], I, device=self.dev) if packed else state["Rd"].to(self.dev, torch.float64))
        self.Ad.copy_(unpack_sym_f64(state["Ad"], I, device=self.dev) if packed else state["Ad"].to(self.dev, torch.float64))
        self.gsum.copy_(state["gsum"].to(self.dev, torch.float64))
        self.n.copy_(state["n"].to(self.dev, torch.long))
        if state.get("ad_tok") is not None:
            self.ad_tok.copy_(state["ad_tok"].to(dtype=torch.long))
            self._has_ad_counts = True
        if state.get("ad_wsum") is not None:
            self.ad_wsum = state["ad_wsum"].to(dtype=torch.float64).clone()
            self._has_ad_counts = True
        self.N = int(state["N"])
        self.Wsum = None if state.get("Wsum") is None else float(state["Wsum"])
        self.fired.load(state.get("fired"))   # a state saved without flags: these experts are not recorded
        if self._shares is not None:
            if state.get("shares") is None:
                self._share_sink.no_shares("the saved expert sums of a looped layer's earlier applications")
            self._shares.load(state["shares"], what="ExpertTap.load_state")
        if self.Hall is not None:
            hsrc = hall_state if hall_state is not None else state
            if hsrc.get("Hall") is None:
                raise ValueError("ExpertTap.load_state: missing Hall accumulator")
            if int(hsrc["D"]) != D or int(hsrc["N"]) != self.N:
                raise ValueError("ExpertTap.load_state: Hall dims or token count mismatch")
            h_packed = bool(hsrc.get("packed_triu", packed))
            self.Hall.copy_(
                unpack_sym_f64(hsrc["Hall"], D, device=self.dev) if h_packed else hsrc["Hall"].to(self.dev, torch.float64)
            )

    @property
    def Ad(self) -> torch.Tensor | None:
        """Activation Gram sums [E, I, I] in FP64. A call adds to the lower triangle only; reading completes the upper one.
        A tensor or view kept from an earlier read is stale above the diagonal after the next feed: read ``tap.Ad`` again."""
        if self._ad_stale:
            from fitq.convert.syrk import mirror_lower_

            for a in self._ad:
                mirror_lower_(a)
            self._ad_stale = False
        return self._ad

    @Ad.setter
    def Ad(self, value: torch.Tensor | None) -> None:
        self._ad, self._ad_stale = value, False

    def save_state(self, *, packed_triu: bool = True, include_hall: bool = True, meta: dict | None = None) -> dict:
        """Snapshot exact FP64 accumulators to CPU (upper-triangle packed by default for 2x smaller storage)."""
        self._flush_gram_buffers()
        out = {
            "format": ETAP_ACCUM_FORMAT,
            "experts": list(self.ids),
            "D": int(self.R.shape[-1]),
            "I": int(self.Rd.shape[-1]),
            "packed_triu": bool(packed_triu),
            "Hall": (
                (_packed_snapshot(self.Hall) if packed_triu else self.Hall.cpu().clone())
                if (include_hall and self.Hall is not None)
                else None
            ),
            "R": _packed_snapshot(self.R) if packed_triu else self.R.cpu().clone(),
            "Rd": _packed_snapshot(self.Rd) if packed_triu else self.Rd.cpu().clone(),
            "Ad": _packed_snapshot(self.Ad) if packed_triu else self.Ad.cpu().clone(),
            "gsum": self.gsum.cpu().clone(),
            "n": self.n.cpu().clone(),
            "N": int(self.N),
            "Wsum": self.Wsum,
            "fired": self.fired.state(),
        }
        if self._has_ad_counts:
            out["ad_tok"] = self.ad_tok.cpu().clone()
            if self.ad_wsum is not None:
                out["ad_wsum"] = self.ad_wsum.cpu().clone()
        if self._shares is not None:
            out["shares"] = self._shares.state()
        if meta:
            out.update(meta)
        return out

    def save_hall_state(self, *, packed_triu: bool = True, meta: dict | None = None) -> dict:
        """Snapshot only the layer-shared FP64 ``Hall`` accumulator to CPU."""
        if self.Hall is None:
            raise RuntimeError("ExpertTap.save_hall_state: Hall is not tracked on this tap")
        out = {
            "format": ETAP_ACCUM_FORMAT,
            "D": int(self.Hall.shape[-1]),
            "packed_triu": bool(packed_triu),
            "Hall": _packed_snapshot(self.Hall) if packed_triu else self.Hall.cpu().clone(),
            "N": int(self.N),
            "Wsum": self.Wsum,
        }
        if self._has_ad_counts:
            out["ad_tok"] = self.ad_tok.cpu().clone()
            if self.ad_wsum is not None:
                out["ad_wsum"] = self.ad_wsum.cpu().clone()
        if meta:
            out.update(meta)
        return out


ETAP_ACCUM_FORMAT = "fitq-etap-accum/1"


def _packed_snapshot(x):
    if not x.is_cuda:
        return pack_sym_f64(x)
    from fitq.convert.hout_fast import pack_sym_triu_fast
    n = x.shape[-1]
    out = torch.empty((*x.shape[:-2], n*(n+1)//2), dtype=torch.float64)
    for dst, src in zip(out.view(-1, out.shape[-1]), x.view(-1, n, n)):
        dst.copy_(pack_sym_triu_fast(src))
    return out


def _tap_identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _read_tap(path, identity):
    if _tap_identity(path) != identity:
        raise RuntimeError(f"{path}: loop ExpertTap changed during accumulation")
    with path.open("rb") as f:
        zipped = f.read(4) == b"PK\x03\x04"
    obj = torch.load(path, weights_only=False, map_location="cpu", mmap=zipped)
    if _tap_identity(path) != identity:
        raise RuntimeError(f"{path}: loop ExpertTap replaced while reading")
    return obj


def pack_sym_f64(m: torch.Tensor) -> torch.Tensor:
    """Pack symmetric ``[..., n, n]`` FP64 tensor(s) into upper-triangle ``[..., n*(n+1)//2]`` FP64."""
    n = int(m.shape[-1])
    if m.dim() < 2 or int(m.shape[-2]) != n:
        raise ValueError(f"pack_sym_f64: expected [..., n, n], got {tuple(m.shape)}")
    r, c = torch.triu_indices(n, n, device=m.device)
    return m[..., r, c].to(dtype=torch.float64).contiguous()


def unpack_sym_f64(triu: torch.Tensor, n: int, device=None) -> torch.Tensor:
    """Unpack upper-triangle ``[..., n*(n+1)//2]`` FP64 into symmetric ``[..., n, n]`` FP64 on ``device``."""
    n = int(n)
    expected = n * (n + 1) // 2
    if triu.dim() < 1 or int(triu.shape[-1]) != expected:
        raise ValueError(f"unpack_sym_f64: expected trailing dim {expected} for n={n}, got {tuple(triu.shape)}")
    dst_dev = torch.device(device) if device is not None else triu.device
    src = triu.to(device=dst_dev, dtype=torch.float64)
    out = torch.empty((*src.shape[:-1], n, n), dtype=torch.float64, device=dst_dev)
    r, c = torch.triu_indices(n, n, device=dst_dev)
    out[..., r, c] = src
    out[..., c, r] = src
    return out


def _estimate_etap_chunk_bytes(ex, n_experts_chunk: int) -> int:
    """Estimate GPU/host memory footprint of one ``ExpertTap`` chunk (R, Rd, Ad FP64 + buffers)."""
    c = max(1, int(n_experts_chunk))
    d = int(ex.gate_up_proj.shape[2])
    gated = getattr(ex, "_experts_gated", True)
    inter = int(ex.down_proj.shape[2]) if hasattr(ex, "down_proj") else (int(ex.gate_up_proj.shape[1]) // (2 if gated else 1))
    # R [C, D, D] + Rd [C, I, I] + Ad [C, I, I] in FP64 (8B) plus ~25% headroom for BufferedGramAccum & staging.
    return int(c * (d * d + 2 * inter * inter) * 10)


def _etap_group_budget_bytes(dev: torch.device, *, free_vram_override: int | None = None) -> int:
    """Memory budget for grouping multiple ``ExpertTap`` chunks into a single pass over spilled calls."""
    env_raw = os.environ.get("FITQ_LOOP_ETAP_GROUP_GIB", "").strip()
    if env_raw:
        try:
            return max(0, int(float(env_raw) * (1 << 30)))
        except ValueError:
            pass
    if dev.type != "cuda":
        return 2 << 30
    if free_vram_override is not None:
        free_v = max(0, int(free_vram_override))
    else:
        try:
            free_v = int(torch.cuda.mem_get_info(dev)[0])
        except Exception:
            free_v = 8 << 30
    return min(14 << 30, max(1 << 30, int(free_v * 0.45)))


def accumulate_loop_etap(
    ex,
    rec_calls,
    etap_dir: Path,
    tap_plans: list[tuple[int, list[int], list[str]]],
    *,
    device,
    sig: str,
    prev_apps: list[int],
    app_idx: int,
    packed_triu: bool = True,
    ad_cap: int = 0,
) -> int:
    """Run ``ExpertTap`` online over one looped pass's calls and atomically accumulate FP64 stats per tap chunk.

    Groups as many pending tap chunks as fit safely in VRAM so spilled call shards are streamed from disk
    and over PCIe once per group instead of once per chunk (0-bit identical FP64 accumulators).
    Crash-resume idempotent: if ``hall.pt`` or ``t{c0:04d}.pt`` already records ``prev_apps + [app_idx]`` with
    matching ``sig`` and ``experts``, that chunk is skipped; any other state raises ``RuntimeError``.
    Returns total bytes stored across ``etap_dir``.
    """
    from concurrent.futures import ThreadPoolExecutor
    from fitq.convert.runtime.atomic import atomic_torch_save
    from fitq.convert.runtime.streamio import calls_on

    etap_dir = Path(etap_dir)
    etap_dir.mkdir(parents=True, exist_ok=True)
    want_apps = list(prev_apps) + [int(app_idx)]
    hall_p = etap_dir / "hall.pt"
    hall_done = False
    prev_hall = None
    if hall_p.is_file():
        h_obj = torch.load(hall_p, weights_only=False)
        if h_obj.get("format") != ETAP_ACCUM_FORMAT or h_obj.get("sig") != sig:
            raise RuntimeError(f"{hall_p}: incompatible loop ExpertTap accumulator (sig/format mismatch)")
        if h_obj.get("apps") == want_apps:
            hall_done = True
        elif h_obj.get("apps") == list(prev_apps):
            prev_hall = h_obj
        else:
            raise RuntimeError(f"{hall_p}: expected apps {prev_apps} or {want_apps}, got {h_obj.get('apps')}")
    elif prev_apps:
        raise RuntimeError(f"{hall_p}: missing prior loop ExpertTap Hall accumulator for apps {prev_apps}")

    # Validate existing chunks and collect only pending chunks to accumulate.
    pending: list[tuple[int, list[int], Path, tuple | None]] = []
    for c0, es_tap, _keys in tap_plans:
        tp = etap_dir / f"t{c0:04d}.pt"
        prev_chunk = None
        if tp.is_file():
            identity = _tap_identity(tp)
            c_obj = _read_tap(tp, identity)
            if (
                c_obj.get("format") != ETAP_ACCUM_FORMAT
                or c_obj.get("sig") != sig
                or list(c_obj.get("experts", ())) != list(es_tap)
            ):
                raise RuntimeError(f"{tp}: incompatible loop ExpertTap chunk (sig/format/experts mismatch)")
            if c_obj.get("apps") == want_apps:
                del c_obj
                continue
            if c_obj.get("apps") != list(prev_apps):
                raise RuntimeError(f"{tp}: expected apps {prev_apps} or {want_apps}, got {c_obj.get('apps')}")
            prev_chunk = identity
            del c_obj
        elif prev_apps:
            raise RuntimeError(f"{tp}: missing prior loop ExpertTap chunk for apps {prev_apps}")
        pending.append((c0, es_tap, tp, prev_chunk))

    dev = torch.device(device)
    budget_b = _etap_group_budget_bytes(dev)
    groups: list[list[tuple[int, list[int], Path, tuple | None]]] = []
    cur_grp: list[tuple[int, list[int], Path, tuple | None]] = []
    cur_b = 0
    for item in pending:
        est_b = _estimate_etap_chunk_bytes(ex, len(item[1]))
        if cur_grp and cur_b + est_b > budget_b:
            groups.append(cur_grp)
            cur_grp = []
            cur_b = 0
        cur_grp.append(item)
        cur_b += est_b
    if cur_grp:
        groups.append(cur_grp)

    route_cache = ExpertRouteCache()
    dummy_hall = torch.empty(0, device=device)
    meta = {"sig": sig, "apps": want_apps}
    _t_quota = getattr(rec_calls, "topup_quota", None)
    _t_start = getattr(rec_calls, "topup_start", None)

    for grp in groups:
        taps: list[tuple[ExpertTap, Path, bool]] = []
        for c0, es_tap, tp, prev_chunk in grp:
            need_hall = not hall_done and not any(nh for _, _, nh in taps)
            tap = ExpertTap(
                ex,
                es_tap,
                cached_hall=(None if need_hall else dummy_hall),
                device=device,
                route_cache=route_cache,
                ad_cap=ad_cap,
            )
            if prev_chunk is not None:
                tap.load_state(_read_tap(tp, prev_chunk), hall_state=(prev_hall if need_hall else None))
            taps.append((tap, tp, need_hall))

        for ci, (x, idx, w, *pw) in enumerate(calls_on(rec_calls, device)):
            idx_l = idx.long()
            pw0 = pw[0] if pw else None
            _q_eff = _t_quota if (_t_quota is not None and _t_start is not None and ci >= _t_start) else None
            for tap, _tp, _nh in taps:
                tap.feed(x, idx_l, w, pw0, call_idx=ci, topup_quota=_q_eff)

        # Save hall.pt synchronously BEFORE any t{c0}.pt so a crash between the two never duplicates Hall.
        for tap, _tp, need_hall in taps:
            if need_hall:
                atomic_torch_save(tap.save_hall_state(packed_triu=packed_triu, meta=meta), hall_p)
                hall_done = True

        with ThreadPoolExecutor(max_workers=min(2, max(1, len(taps))), thread_name_prefix="fitq-etap-save") as pool:
            futs = []
            for tap, tp, _nh in taps:
                st_cpu = tap.save_state(packed_triu=packed_triu, include_hall=False, meta=meta)
                futs.append(pool.submit(atomic_torch_save, st_cpu, tp))
                del tap, st_cpu
                if len(futs) >= 2:
                    futs.pop(0).result()
            for f in futs:
                f.result()
        taps.clear()
        del grp[:]
        if dev.type == "cuda" and len(groups) > 1:
            torch.cuda.empty_cache()

    route_cache.clear()
    return sum(p.stat().st_size for p in etap_dir.glob("*.pt"))


def load_loop_etap_chunk(
    etap_dir: Path,
    c0: int,
    es_tap: list[int],
    *,
    need_hall: bool,
    sig: str | None = None,
    expect_apps: list[int] | None = None,
) -> tuple[dict, dict | None]:
    """Load and validate one tap chunk's accumulated FP64 state (and optional ``hall.pt``) from ``etap_dir``."""
    etap_dir = Path(etap_dir)
    tp = etap_dir / f"t{c0:04d}.pt"
    if not tp.is_file():
        raise FileNotFoundError(f"{tp}: missing accumulated loop ExpertTap chunk")
    chunk_st = torch.load(tp, weights_only=False)
    if chunk_st.get("format") != ETAP_ACCUM_FORMAT:
        raise RuntimeError(f"{tp}: unexpected ExpertTap accumulator format {chunk_st.get('format')!r}")
    if sig is not None and chunk_st.get("sig") != sig:
        raise RuntimeError(f"{tp}: loop ExpertTap signature mismatch")
    if expect_apps is not None and chunk_st.get("apps") != list(expect_apps):
        raise RuntimeError(f"{tp}: loop ExpertTap apps {chunk_st.get('apps')} != expected {list(expect_apps)}")
    if list(chunk_st.get("experts", ())) != list(es_tap):
        raise RuntimeError(f"{tp}: loop ExpertTap experts mismatch")
    hall_st = None
    if need_hall:
        hp = etap_dir / "hall.pt"
        if not hp.is_file():
            raise FileNotFoundError(f"{hp}: missing accumulated loop ExpertTap Hall")
        hall_st = torch.load(hp, weights_only=False)
        if hall_st.get("format") != ETAP_ACCUM_FORMAT:
            raise RuntimeError(f"{hp}: unexpected ExpertTap Hall format {hall_st.get('format')!r}")
        if sig is not None and hall_st.get("sig") != sig:
            raise RuntimeError(f"{hp}: loop ExpertTap Hall signature mismatch")
        if expect_apps is not None and hall_st.get("apps") != list(expect_apps):
            raise RuntimeError(f"{hp}: loop ExpertTap Hall apps {hall_st.get('apps')} != expected {list(expect_apps)}")
    return chunk_st, hall_st


def shrink_alpha(n: torch.Tensor, N: int) -> torch.Tensor:
    """alpha = n / (n + N) (fp32; 0 at n = 0, 1/2 at n = N)."""
    n = torch.as_tensor(n).double()
    return (n / (n + N).clamp_min(1)).float()


EXPERT_STATS = ("blend", "routed", "all")


def _read_stats(src, pos, device, borrow):
    if (borrow and pos and src.is_contiguous() and src.device == torch.device(device)
            and pos[0] >= 0 and pos[-1] < len(src) and list(pos) == list(range(pos[0], pos[0]+len(pos)))):
        view = src.narrow(0, pos[0], len(pos))
        if view.data_ptr() % 256 == 0:
            return view
    return src[pos].to(device)


def expert_hessians(eres: dict, pos: list[int], down: bool, eps: float, N: int, device, mode: str = "blend", *, borrow=False):
    """(quantisation H_e, routed metric R_e) for the experts at positions `pos` of the tap result, [C, n, n] fp32:
    blend (default): H_e = alpha R_e / gbar_e + (1 - alpha + eps) A, alpha = n_e / (n_e + N) (coverage blend;
    A = Hall, for down Ad_e: every token of the layer through expert e); routed (--expert-stats routed): alpha = 1,
    H_e = R_e / gbar_e + eps A (the expert's routed tokens; eps A keeps an expert without tokens rounded on A); all
    (EXL3's way): alpha = 0, H_e = (1 + eps) A."""
    if mode not in EXPERT_STATS:
        raise ValueError(f"expert statistics {mode!r}: one of {EXPERT_STATS}")
    R = _read_stats(eres["Rd"] if down else eres["R"], pos, device, borrow)
    A = _read_stats(eres["Ad"], pos, device, borrow) if down else eres["Hall"].to(device).expand(len(pos), -1, -1)
    gbar = eres["gbar"][pos].to(device).view(-1, 1, 1)
    Rg = R / gbar.clamp_min(1e-30)
    Rg.masked_fill_(~(gbar > 0), 0.0)   # = torch.where(gbar > 0, R / gbar, 0) (also for NaN gbar), no extra temporaries
    if mode == "blend":
        alpha = shrink_alpha(eres["n"][pos], N).to(device).view(-1, 1, 1)
    else:
        alpha = torch.full((len(pos), 1, 1), 1.0 if mode == "routed" else 0.0, device=device)
    # in place, same roundings as alpha * Rg + (1 - alpha + eps) * A: Rg is not read after this and the second term is
    # formed one expert at a time, so no [C, n, n] temporary sits next to Rg, R and A (A may be a view of Hall: read only)
    beta = 1 - alpha + eps
    Rg.mul_(alpha)
    for j in range(Rg.shape[0]):
        Rg[j].add_(A[j] * beta[j])
    return Rg, R


def cover_summary(n_base: torch.Tensor, n: torch.Tensor, N: int, ntok_base: int, ntok: int) -> dict:
    return {"N": int(N), "experts": int(n.numel()), "below_before": int((n_base < N).sum()),
            "below_after": int((n < N).sum()), "zero_after": int((n == 0).sum()), "min_n": int(n.min()),
            "tokens_base": int(ntok_base), "tokens_topup": int(ntok - ntok_base)}


def format_coverage_warning(cs: dict, layer_label: str) -> str | None:
    """Return an explicit warning when experts remain below the token floor after coverage scanning (D2)."""
    below = int(cs.get("below_after", 0))
    if below <= 0:
        return None
    total = int(cs.get("experts", 0))
    floor = int(cs.get("N", 0))
    min_n = int(cs.get("min_n", 0))
    zero = int(cs.get("zero_after", 0))
    return (
        f"WARNING: layer {layer_label}: {below} of {total} experts saw < {floor} tokens "
        f"(min={min_n}, zero={zero}); shrinkage fallback applied"
    )

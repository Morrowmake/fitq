# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Output-side statistics of every decoder linear for two-sided rounding (the ONE builder; layer-streamed).

Fisher with targets sampled from the model's own predictions (YAQA sketch A, unweighted):

    H_out = sum_t d_t d_t^T,   d_t = dL/dy_t,   L = sum_t CE(logits_t, y~_t),   y~_t ~ p_model(. | x_<=t)

y~ is drawn per text row r with a generator seeded `seed * 1000003 + r` (one torch.multinomial over the row's
[S, V] softmax); dL/dlogits = softmax - onehot cast to the logits dtype (BtRounding's hout.py, which ran the whole
model in memory with autograd). The model never has to fit a card: weights come one decoder layer at a time from
the safetensors (`fitq.convert.arch.Qwen35Arch`):

  1. forward  layer 0 .. L-1 over all rows, every layer's input hidden states stored on the hard disk (file-backed,
     model dtype; layer 0's input is the embedding and is recomputed);
  2. head     final norm + head (`arch.head_weight()`, the tied embedding for Qwen3.5-2B): sampled labels, the
     gradient at the head's input (model dtype, as autograd hands it to the last layer);
 2b. MTP     (checkpoints with an MTP block, `arch.build_mtp()` / `arch.run_mtp()`): the block's OWN sampled-label
     Fisher: input = the head's input h_t (trunk detached, no gradient into the trunk) and token t+1, logits =
     head(MTP output) at positions 0..S-2 (predicting t+2), labels from the MTP's own softmax with generator seed
     `seed * 1000003 + r + 500000007`; same hooks as below over the block (names relative to it: 'fc',
     'layers.0.self_attn.q_proj', ...; routed experts of a MoE MTP layer as below);
  3. backward layer L-1 .. 0: the layer is rebuilt, re-run on its stored input with autograd and back-propagated with
     the incoming gradient; the input gradient goes to the next lower layer. Hooks accumulate
       dense:   every nn.Linear of the layer (attention q/k/v/o, DeltaNet in_proj_qkv/z/a/b and out_proj, dense MLP,
                shared expert gate/up/down, shared_expert_gate): H_out = sum_t g_t g_t^T, fp32 [out, out];
       experts: (routed experts of a MoE layer; pinned router of arch.py; MoE rounding hout_moe.py definitions) per
                expert e over its routed tokens t with routing weight g, d = gradient of the MoE block output (hook),
                dh = W_down,e^T d, a / b = gate / up pre-activations (model arithmetic):
                  Rd[e] = sum g d d^T,  Rg[e] = sum g (dh b silu'(a))(.)^T,  Ru[e] = sum g (dh silu(a))(.)^T
                in diagonal blocks of 128 outputs ([E, out/128, 128, 128] fp32), Ad = sum_t d d^T over all tokens
                ([D/128, 128, 128]), gsum[e] = sum g (fp64), n[e] = routed tokens, ntok = tokens.
                Clamped SwiGLU (text config `swiglu_limit` L, GLM-5.3: silu(min(a, L)) * clamp(b, -L, L); the expert
                module's own `swiglu_limit` must agree): b -> clamp(b, -L, L) and a -> min(a, L) above, the Rg term
                times [a < L], the Ru term times [-L < b < L] (torch.clamp's gradient with number bounds, as
                transformers calls it: passed strictly inside, zero AT a bound; measured on torch 2.15, pinned by
                tests/test_hout_clamp.py). No limit (absent / None, Qwen): the plain silu sums, same code and bits.
                Dense MLP / shared-expert sums need no rule: they hook the linears' output gradients through the
                model's own (clamped) forward.
    The recomputed layer sees bit-identical inputs and incoming gradients, so the statistics equal those of one
    autograd pass over the whole model (same per-row operations; tests/test_hout.py proves it on the CPU).
  K label draws (`labels` / --hout-labels K, default 1): steps 2, 2b and 3 run once per draw k = 0..K-1 on the stored
     hidden states (the forward runs once; every layer's input stays on the disk until the last draw), draw k's labels
     from generator seed `seed * 1000003 + r + k * 2147483647` (MTP: `... + 500000007 + k * 2147483647`; k = 0 = the
     single-draw labels). Every statistic is the mean over the draws: the per-draw fp32 sums (exactly those of a
     single-draw build with draw k's labels) added in draw order in fp32 (an accumulator file per statistics file in
     the work dir), divided by K once at the end; gsum / n / ntok do not depend on the labels (equal in every draw,
     checked). K = 1 is the single-draw build itself (same files, same manifest keys); K > 1 adds `labels_k`.
  Position weights (`posw` / --position-weights, fitq/convert/posw.py; OFF by default): the head's sampled-label gradient at
     position t is scaled by sqrt(w_t) (the Fisher of sum_t w_t CE_t: cross terms vanish in expectation), so every
     layer's dense and expert statistics carry the weights; the MTP block stays unweighted. A row block (--block) takes
     its rows of the whole text's weights; the record (`position_weights`, manifest and signature) is the whole text's,
     equal in every block (merge checks it). Unweighted builds record no key (existing results stay valid).

Arithmetic: every fp32 matmul / convolution of the build is IEEE (no TF32 anywhere: cuBLAS and cuDNN fp32_precision
'ieee' for the build, checked in every statistics hook, the caller's settings restored after): the model in its
dtype (bf16), the dense sums g^T g and the expert sums in IEEE fp32. (hout.py / rm_hout.py ran with allow_tf32 = True,
which also put the model's own fp32 matmuls in TF32; results/hout/README.md measures what that changed.) Rows run one
at a time (row results do not depend on a batch). The build runs under
torch.use_deterministic_algorithms(True) (on the card: CUBLAS_WORKSPACE_CONFIG=:4096:8, set by the CLI, else a hard
error): the default attention backward accumulates dq with atomics, so without it two runs of the same build differ
(measured on Qwen3.5-2B: up to 1.8 % relative Frobenius in layer 0, results/hout/README.md); with it a rerun gives
the same bits.

Output: <out>/layer###.pt = {'dense': {linear name relative to the layer: fp32 [out, out]}, 'experts': {Rg, Ru, Rd,
Ad, gsum, n, ntok}} ('experts' only for MoE layers), <out>/mtp.pt (same form, MTP block) and <out>/manifest.json
(builder, version, model identity, text, rows, seq_len, seed, label rules, converter commit(s) from fitq.convert.runtime.version,
code sha256, sha256 of every statistics file, seconds per step). No machine paths. Resumable at step boundaries
(state in the work dir); `budget_min` stops before a step that would not finish in time, or inside a step at the
budget (the step is redone), with `Budget` (CLI exit 3 = resume). Hard errors (`HoutError`): non-finite gradient or
statistic, a linear that got no gradient, a missing / altered statistics file, a work dir or output of another run.

    python -m fitq.convert.hout --model DIR (--text DIR | --text-legacy FILE) --out DIR [--rows N] [--seed 0] [--work DIR]
                          [--hout-labels K] [--max-minutes 45] [--sampletext-root DIR] [--block K/N | --merge DIR ...]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.sources import file_sha256, ids_sha256, pathfree
from fitq.convert.runtime.streamio import (
    CACHE_SHARE as _STREAMIO_CACHE_SHARE,
    RowReader,
    RowWriter,
    _mem_available as _streamio_mem_available,
)
from fitq.convert.runtime.version import version

BUILDER = "fitq.convert.hout"
VERSION = 2                     # 2: no TF32 anywhere (1 summed the dense statistics in TF32)
BLK = 128                       # output block of the routed experts' statistics (= the output rotation's block)
MTP_SEED_ADD = 500000007        # the MTP block's own labels: generator seed * SEED_MUL + r + MTP_SEED_ADD
LABEL_DRAW_ADD = 2147483647     # label draw k (prime 2^31 - 1): generator seed ... + k * LABEL_DRAW_ADD (k = 0: 1 draw)
EXPERT_PEND = 32768             # tokens per expert-statistics call (hout_moe.py's grouping)
SEED_MUL = 1000003              # label generator of row r: seed * SEED_MUL + r (hout.py)
GRAD_BLOCK = 4096               # tokens per softmax / multinomial block of the sampled-label gradient (see sampled_grad)
PKG = Path(__file__).resolve().parent
DATA_KEYS = ("builder", "version", "model", "text", "rows", "seq_len", "seed", "rows_sha256",
             "labels_k",         # what a result is of (labels_k: only K > 1 records it; absent = one draw)
             "position_weights",   # --position-weights (fitq.convert.posw): recorded only when given; absent = unweighted
             "arith",              # arith_record(): --experts grouped / fast DeltaNet kernels; absent = today's arithmetic
             "width_map_sha256")   # --width-map: recorded only when given; absent = all dense linears captured
EXPERT_SUMS = ("Rg", "Ru", "Rd", "Ad")   # label-dependent expert sums (averaged over draws); gsum / n / ntok are not
CODE_FILES = ("hout.py", "arch.py", "ckpt.py")   # + the model's code-path file (code_sha256)
_clock = time.time              # one clock for budgets and step times (tests replace it)


class Budget(Exception):
    """The job's time budget ends: state is saved at the last step boundary; call build() again to resume."""


class HoutPhase(str, Enum):
    """Explicit state-machine phases of the streaming H_out builder."""
    FWD = "fwd"
    HEAD = "head"
    MTP = "mtp"
    BWD = "bwd"
    FINAL = "final"


def _next_hout_step(
    phase: str | HoutPhase,
    *,
    cur_next: int,
    gpar: int,
    draw: int,
    chunk: int,
    A: int,
    K: int,
    nchunks: int,
    mtp: bool,
    seg_end: int | None = None,
    seg_start: int | None = None,
    ce_acc: list[float] | None = None,
    ce_mtp_acc: list[float] | None = None,
) -> dict:
    """Single pure transition function for the H_out builder state machine (used by fwd/head/mtp/bwd and seg_fwd/seg_bwd)."""
    ph = HoutPhase(phase)
    last_chunk = (chunk == nchunks - 1)
    if ph == HoutPhase.FWD:
        nxt = seg_end if seg_end is not None else (cur_next + 1)
        if nxt < A:
            return {"next": nxt}
        return {"phase": HoutPhase.HEAD.value, "next": A}
    if ph == HoutPhase.HEAD:
        if mtp:
            return {"phase": HoutPhase.MTP.value}
        return {"phase": HoutPhase.BWD.value, "next": A - 1, "gpar": 0}
    if ph == HoutPhase.MTP:
        return {"phase": HoutPhase.BWD.value, "next": A - 1, "gpar": 0}
    if ph == HoutPhase.BWD:
        floor_idx = seg_start if seg_start is not None else cur_next
        if floor_idx > 0:
            return {"next": floor_idx - 1, "gpar": 1 - gpar}
        if draw + 1 < K:
            return {"phase": HoutPhase.HEAD.value, "next": A, "draw": draw + 1}
        if last_chunk:
            return {"phase": HoutPhase.FINAL.value, "next": -1}
        return {
            "phase": HoutPhase.FWD.value,
            "next": 0,
            "gpar": 0,
            "draw": 0,
            "chunk": chunk + 1,
            "ce_acc0": list(ce_acc or []),
            "ce_mtp_acc0": list(ce_mtp_acc or []),
        }
    raise HoutError(f"_next_hout_step: cannot advance from terminal phase {ph.value!r}")


class HoutError(RuntimeError):
    """Hard error of the output-statistics build (no fallback)."""


# ----------------------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------------------
def code_sha256(st) -> dict:
    """sha256 of the code a build runs: CODE_FILES and the source file of the model's code path (settings st)"""
    out = {}
    for f in dict.fromkeys(CODE_FILES + (st.code_file,)):
        p = PKG / f
        if not p.exists():
            p = PKG / "families" / f
        out[f] = file_sha256(p)
    return out


def converter_commit() -> str:
    """The converter commit (fitq.convert.runtime.version: the deploy record of a deployed copy, git in the repo); '+dirty' when the
    package differs from that commit."""
    v = version()
    return v["commit"] + ("+dirty" if v["dirty"] else "")


def _atomic_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


def _finite(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


class _FiniteRows:
    """Finiteness of each row's tensor of a layer step without waiting for the card per row: the flags stay on the card
    and are read once by check() at the step's end (before its files are closed and the step is recorded)."""

    def __init__(self, msg: str):
        self.msg, self.rows, self.flags = msg, [], []

    def add(self, i: int, t: torch.Tensor) -> None:
        self.rows.append(i)
        self.flags.append(torch.isfinite(t).all())

    def check(self) -> None:
        if self.flags:
            ok = torch.stack(self.flags).cpu().tolist()
            bad = [i for i, f in zip(self.rows, ok) if not f]
            if bad:
                raise HoutError(self.msg.format(i=bad[0]))
        self.rows, self.flags = [], []



def _sig_diff(a: dict, b: dict) -> str:
    keys = sorted(set(a) | set(b))
    return "; ".join(f"{k}: {a.get(k)!r} vs {b.get(k)!r}" for k in keys if a.get(k) != b.get(k))


class _Rows:
    """File-backed [N, S, D] array of the model dtype, one row at a time, backed by ``streamio.RowReader`` /
    ``streamio.RowWriter`` (parallel preads, reused pinned host buffers, copy-stream overlap, buffered pwrites with
    optional write-behind ``POSIX_FADV_DONTNEED``, and ZERO per-row ``msync`` stalls). Same exact bytes on disk as
    the legacy memmap path."""

    _INT = {2: (np.int16, torch.int16), 4: (np.int32, torch.int32)}

    def __init__(self, path: Path, shape, dtype: torch.dtype, create: bool, dev=None, *, drop: bool | None = None):
        isz = torch.empty((), dtype=dtype).element_size()
        if isz not in self._INT:
            raise HoutError(f"hidden-state dtype {dtype} is not storable ({isz}-byte)")
        self.shape = tuple(int(s) for s in shape)
        self.dtype, self.path, self.n = dtype, Path(path), self.shape[0]
        self.create = bool(create)
        nbytes = int(math.prod(self.shape)) * isz
        self.row_bytes = nbytes // self.n
        self.drop = (nbytes > _STREAMIO_CACHE_SHARE * _streamio_mem_available()) if drop is None else bool(drop)
        self._reader: RowReader | None = None
        self._writer: RowWriter | None = None
        if not self.create:
            if not self.path.exists():
                raise HoutError(f"{self.path}: work file missing (the work dir was altered; delete it and the output "
                                f"to restart)")
            if self.path.stat().st_size != nbytes:
                raise HoutError(f"{self.path}: {self.path.stat().st_size} bytes, expected {nbytes}")
        else:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
            try:
                if os.fstat(fd).st_size != nbytes:
                    os.ftruncate(fd, nbytes)
            finally:
                os.close(fd)
            if dev is not None:
                self._writer = RowWriter(self.path, self.shape, self.dtype, bs=1, dev=dev)

    def rows(self, dev):
        """Rows 0 .. N-1 on dev via ``streamio.RowReader`` (parallel pread + overlapped copy stream)."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        rd = RowReader(self.path, self.shape, self.dtype, bs=1, dev=dev, drop=self.drop)
        self._reader = rd
        try:
            for _i0, _i1, x, _h in rd:
                yield x
        finally:
            if self._reader is rd:
                self._reader = None
            rd.close()

    def put(self, i: int, t: torch.Tensor) -> None:
        t = t.detach()
        if self._writer is None:
            self._writer = RowWriter(self.path, self.shape, self.dtype, bs=1, dev=t.device)
        self._writer.put(i, t)

    def close(self) -> None:
        err: BaseException | None = None
        if self._writer is not None:
            w, self._writer = self._writer, None
            try:
                w.close()
            except BaseException as e:
                err = e
        if self._reader is not None:
            r, self._reader = self._reader, None
            r.close()
        if err is not None:
            raise err

    def abort(self) -> None:
        if self._writer is not None:
            w, self._writer = self._writer, None
            try:
                w.__exit__(RuntimeError, None, None)
            except Exception:
                pass
        if self._reader is not None:
            r, self._reader = self._reader, None
            try:
                r.close()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.abort()
        except Exception:
            pass


def _seg_grad_window(arch, n_layers_seg: int, seq_len: int, dev, max_window: int | None = None) -> int:
    """Layers in a ``--segment`` backward whose autograd graphs stay live simultaneously for one row (B=1).
    Returns ``n_layers_seg`` whenever VRAM headroom suffices (single-forward ``seg_bwd``, ZERO redundant
    ``no_grad`` forwards), and shrinks deterministically down to 1 only when VRAM is tight."""
    m = max(1, int(n_layers_seg))
    if max_window is not None:
        return max(1, min(m, int(max_window)))
    d = torch.device(dev)
    if d.type != "cuda" or not torch.cuda.is_available():
        return m
    try:
        free_vram, _ = torch.cuda.mem_get_info(d)
        cached_free = max(0, int(torch.cuda.memory_reserved(d)) - int(torch.cuda.memory_allocated(d)))
    except Exception:
        return m
    avail = int(free_vram) + cached_free
    item = torch.empty((), dtype=arch.dtype).element_size()
    cw = int(getattr(arch, "W", getattr(arch, "D", 1024)))
    tc = getattr(arch, "tc", None)
    i_dense = int(getattr(tc, "intermediate_size", 0) or 0) if tc is not None else 0
    i_moe = (int(getattr(tc, "moe_intermediate_size", 0) or 0)
             * max(1, int(getattr(tc, "num_experts_per_tok", 1) or 1))) if tc is not None else 0
    i_eff = max(i_dense, i_moe, 4 * cw)
    est_per_layer = max(64 << 20, int(seq_len) * (10 * cw + 6 * i_eff) * item)
    budget = min(int(avail * 0.50), max(0, avail - (2 << 30)))
    return max(1, min(m, budget // est_per_layer))


# ----------------------------------------------------------------------------------------------------------------------
# statistics of one layer
# ----------------------------------------------------------------------------------------------------------------------
SUM_MODES = ("ieee", "bf16", "split")


def _tc_ok(*ts: torch.Tensor) -> bool:
    """bf16 GEMMs with an fp32 result (torch's out_dtype variants) exist on the card only"""
    return all(t.is_cuda for t in ts)


def _hilo(X: torch.Tensor, sums: str):
    """X (any float dtype) as bf16 parts for the tensor cores: (hi, lo) with X ~ hi + lo ('split'; lo None when X is
    exactly bf16, e.g. a bf16 gradient: then hi = X and every product is exact) or (hi, None) ('bf16': X rounded to
    bf16 once)."""
    if X.dtype == torch.bfloat16:
        return X, None
    hi = X.to(torch.bfloat16)
    if sums == "bf16":
        return hi, None
    return hi, (X.float() - hi.float()).to(torch.bfloat16)


def _gram_add(acc: torch.Tensor, X: torch.Tensor, sums: str) -> None:
    """acc [m, m] fp32 += X^T X for X [T, m]. 'ieee': fp32 IEEE SGEMM (today's: X in fp32, the card's SIMT path).
    'bf16' / 'split': tensor-core bf16 GEMMs with fp32 accumulation and result (_hilo; split: hi^T hi + C + C^T with
    C = hi^T lo, the lo^T lo term (~2^-16 relative) left out). A bf16 X gives the same exact products in every mode;
    only the fp32 summation order differs from 'ieee'."""
    if sums == "ieee" or not _tc_ok(X):
        Xf = X.float()
        if Xf.is_cuda:
            from fitq.convert.syrk import _use_triton_for, syrk_mode, triton_syrk
            if _use_triton_for(Xf, syrk_mode()):
                acc += triton_syrk(Xf, layout="sym")
                return
        acc.addmm_(Xf.T, Xf)
        return
    hi, lo = _hilo(X, sums)
    from fitq.convert.runtime.compat import mm_f32
    from fitq.convert.syrk import syrk_gram
    acc += syrk_gram(hi)
    if lo is not None:
        c = mm_f32(hi.T, lo)
        acc += c
        acc += c.T


def _blocks(X: torch.Tensor, b: int = BLK, sums: str = "ieee") -> torch.Tensor:
    """sum_t of the diagonal b x b blocks of x_t x_t^T for X [T, m] -> [m/b, b, b] fp32 (sums: as _gram_add)."""
    T, m = X.shape
    if sums == "ieee" or not _tc_ok(X):
        Xb = X.float().view(T, m // b, b).transpose(0, 1)
        return torch.bmm(Xb.transpose(1, 2), Xb)
    from fitq.convert.runtime.compat import bmm_f32
    hi, lo = _hilo(X, sums)
    hb = hi.reshape(T, m // b, b).transpose(0, 1)
    out = bmm_f32(hb.transpose(1, 2), hb)
    if lo is not None:
        c = bmm_f32(hb.transpose(1, 2), lo.reshape(T, m // b, b).transpose(0, 1))
        out += c
        out += c.transpose(1, 2)
    return out


def _mm32(a: torch.Tensor, b: torch.Tensor, sums: str) -> torch.Tensor:
    """a @ b in fp32 for bf16 a, b: 'ieee' upcasts and runs the fp32 SGEMM (today's); otherwise one bf16 tensor-core
    GEMM with an fp32 result (the products of bf16 values are exact in fp32 either way)."""
    if sums == "ieee" or not _tc_ok(a, b):
        return a.float() @ b.float()
    from fitq.convert.runtime.compat import mm_f32
    return mm_f32(a.to(torch.bfloat16), b.to(torch.bfloat16))


def _silu_grad(a: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(a)
    return s * (1 + a * (1 - s))


def _swiglu_limit(arch, ex):
    """The routed experts' clamp limit L (None = plain silu): the text config's `swiglu_limit`, which the expert
    module's own attribute (GLM: Glm5NextTextExperts.swiglu_limit, used by its _apply_gate) must equal."""
    lim = getattr(arch.tc, "swiglu_limit", None)
    own = getattr(ex, "swiglu_limit", None)
    if own != lim:
        raise HoutError(f"expert module swiglu_limit {own!r} != text config swiglu_limit {lim!r}")
    if lim is not None and not (isinstance(lim, (int, float)) and not isinstance(lim, bool) and lim > 0):
        raise HoutError(f"swiglu_limit {lim!r}: expected a positive number or None")
    return None if lim is None else float(lim)


# ----------------------------------------------------------------------------------------------------------------------
# routed experts as one grouped computation (--experts grouped)
# ----------------------------------------------------------------------------------------------------------------------
EXPERT_MODES = ("off", "loop", "grouped", "grouped_seq")


def _gmm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Rows of a sorted by group (group g = rows offs[g-1] .. offs[g]-1) times b[g] ([G, K, N]) -> [rows, N]: one
    F.grouped_mm on the card (bf16; autograd through it), a loop over the groups elsewhere (processor tests)."""
    if (a.is_cuda and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
            and hasattr(F, "grouped_mm") and a.shape[0] > 0
            and a.shape[-1] % 8 == 0 and b.shape[-1] % 8 == 0):
        return F.grouped_mm(a, b, offs=offs)
    parts, s = [], 0
    for g, e in enumerate(offs.tolist()):
        parts.append(a[s:e] @ b[g])
        s = e
    return torch.cat(parts) if parts else torch.empty((0, b.shape[-1]), dtype=a.dtype, device=a.device)


class _OffloadedGroupedExpertsFn(torch.autograd.Function):
    """Differentiable chunk-streamed version of ``experts_grouped_forward`` for CPU-offloaded MoE experts.

    Reproduces ``experts_grouped_forward`` (both ``seq=True`` and ``seq=False``) without retaining
    expert weight chunks on GPU between forward and backward.
    """

    @staticmethod
    def forward(ctx, hidden_states, top_k_index, top_k_weights, ex, chunk_size: int, seq: bool):
        from fitq.convert.arch import _apply_expert_gate

        T, K = top_k_index.shape
        if T == 0 or top_k_index.numel() == 0:
            ctx.empty = True
            return torch.zeros_like(hidden_states)
        ctx.empty = False
        dev = hidden_states.device
        E = int(ex.num_experts)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts_t = torch.bincount(flat, minlength=E)[:E]
        counts = counts_t.tolist()
        offs_all = [0] * (E + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs_all[e + 1] = acc
        tok = order // K
        wts = top_k_weights.reshape(-1).index_select(0, order)
        y_dtype = torch.promote_types(hidden_states.dtype, top_k_weights.dtype)
        y_all = torch.empty((T * K, hidden_states.shape[-1]), dtype=y_dtype, device=dev)
        with torch.no_grad():
            for c0 in range(0, E, chunk_size):
                c1 = min(E, c0 + chunk_size)
                s0, s1 = offs_all[c0], offs_all[c1]
                if s0 == s1:
                    continue
                gu_c = ex.gate_up_proj[c0:c1].to(dev, non_blocking=True)
                dn_c = ex.down_proj[c0:c1].to(dev, non_blocking=True)
                offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
                x_c = hidden_states.index_select(0, tok[s0:s1])
                gu_out = _gmm(x_c, gu_c.transpose(-2, -1), offs_c)
                h_c = _apply_expert_gate(ex, gu_out)
                y_all[s0:s1] = _gmm(h_c, dn_c.transpose(-2, -1), offs_c) * wts[s0:s1, None]
                del gu_c, dn_c, offs_c, x_c, gu_out, h_c
            if not seq:
                y_view = y_all.index_select(0, torch.argsort(order)).view(T, K, -1)
                out = y_view.sum(1, dtype=torch.float32).to(hidden_states.dtype)
            else:
                pos = torch.argsort(order).view(T, K).gather(1, torch.argsort(top_k_index, dim=1))
                out = torch.zeros(T, y_all.shape[-1], dtype=hidden_states.dtype, device=dev)
                for j in range(K):
                    out = out + y_all.index_select(0, pos[:, j])
                out = out.to(hidden_states.dtype)
        del y_all
        ctx.ex = ex
        ctx.chunk_size = chunk_size
        ctx.seq = seq
        ctx.offs_all = offs_all
        ctx.save_for_backward(hidden_states, top_k_index, top_k_weights, order, counts_t)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        from fitq.convert.arch import _apply_expert_gate

        if ctx.empty:
            gx = torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None
            return gx, None, None, None, None, None
        hidden_states, top_k_index, top_k_weights, order, counts_t = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[2]
        if not (need_x or need_w):
            return None, None, None, None, None, None
        ex = ctx.ex
        chunk_size = ctx.chunk_size
        seq = ctx.seq
        offs_all = ctx.offs_all
        dev = hidden_states.device
        E = int(ex.num_experts)
        T, K = top_k_index.shape
        tok = order // K
        wts = top_k_weights.reshape(-1).index_select(0, order)
        y_dtype = torch.promote_types(hidden_states.dtype, top_k_weights.dtype)
        grad_y = grad_output.to(y_dtype)
        gx_slots = torch.empty((T * K, hidden_states.shape[-1]), dtype=hidden_states.dtype, device=dev) if need_x else None
        gw_slots = torch.empty((T * K,), dtype=top_k_weights.dtype, device=dev) if need_w else None
        for c0 in range(0, E, chunk_size):
            c1 = min(E, c0 + chunk_size)
            s0, s1 = offs_all[c0], offs_all[c1]
            if s0 == s1:
                continue
            gu_c = ex.gate_up_proj[c0:c1].to(dev, non_blocking=True)
            dn_c = ex.down_proj[c0:c1].to(dev, non_blocking=True)
            offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
            x_c = hidden_states.index_select(0, tok[s0:s1]).detach().requires_grad_(need_x)
            w_c = wts[s0:s1].detach().requires_grad_(need_w)
            gy_c = grad_y.index_select(0, tok[s0:s1])
            with torch.enable_grad():
                gu_out = _gmm(x_c, gu_c.transpose(-2, -1), offs_c)
                h_c = _apply_expert_gate(ex, gu_out)
                y_c = _gmm(h_c, dn_c.transpose(-2, -1), offs_c) * w_c[:, None]
                req = [inp for inp, flag in ((x_c, need_x), (w_c, need_w)) if flag]
                grads = torch.autograd.grad(y_c, req, gy_c)
            gi = 0
            if need_x:
                gx_slots[s0:s1] = grads[gi].to(gx_slots.dtype)
                gi += 1
            if need_w:
                gw_slots[s0:s1] = grads[gi].to(gw_slots.dtype)
            del gu_c, dn_c, offs_c, x_c, w_c, gy_c, gu_out, h_c, y_c, grads
        inv_order = torch.argsort(order)
        if need_x:
            if seq:
                pos = inv_order.view(T, K).gather(1, torch.argsort(top_k_index, dim=1))
                grad_x = gx_slots.index_select(0, pos[:, K - 1])
                for j in range(K - 2, -1, -1):
                    grad_x = grad_x + gx_slots.index_select(0, pos[:, j])
            else:
                grad_x = gx_slots.index_select(0, inv_order).view(T, K, -1).sum(1, dtype=torch.float32).to(hidden_states.dtype)
        else:
            grad_x = None
        grad_w = gw_slots.index_select(0, inv_order).view(T, K) if need_w else None
        return grad_x, None, grad_w, None, None, None


def experts_grouped_forward(self, hidden_states, top_k_index, top_k_weights):
    """The routed experts of a MoE block as one grouped computation (same function as fitq.convert.arch's
    grouped_experts_forward, other arithmetic): the token slots sorted by expert once, gate_up and down as ONE grouped
    matrix multiply each over all experts, the gating and the routing weight on all slots at once, a token's K expert
    outputs summed in fp32 and rounded once (the loop adds them in the model dtype, expert by expert). No per-expert
    Python loop, no per-expert sync, zero-fill or index_add: a few dozen card operations per call (forward and
    autograd backward) instead of ~25 per expert. Differs from the loop at rounding level (GEMM tiling, summation)."""
    if (
        self.gate_up_proj.device != hidden_states.device
        or self.down_proj.device != hidden_states.device
        or getattr(self, "_offload_experts", False)
    ):
        from fitq.convert.arch import _offload_chunk_size

        seq = getattr(self, "_seq_sum", False)
        chunk_size = _offload_chunk_size(self, int(self.num_experts))
        if torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
            return _OffloadedGroupedExpertsFn.apply(hidden_states, top_k_index, top_k_weights, self, chunk_size, seq)
        # No-grad forward path (Phase 1 fwd)
        from fitq.convert.arch import _apply_expert_gate

        T, K = top_k_index.shape
        if T == 0 or top_k_index.numel() == 0:
            return torch.zeros_like(hidden_states)
        dev = hidden_states.device
        E = int(self.num_experts)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts_t = torch.bincount(flat, minlength=E)[:E]
        counts = counts_t.tolist()
        offs_all = [0] * (E + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs_all[e + 1] = acc
        tok = order // K
        wts = top_k_weights.reshape(-1).index_select(0, order)
        y_dtype = torch.promote_types(hidden_states.dtype, top_k_weights.dtype)
        y_all = torch.empty((T * K, hidden_states.shape[-1]), dtype=y_dtype, device=dev)
        for c0 in range(0, E, chunk_size):
            c1 = min(E, c0 + chunk_size)
            s0, s1 = offs_all[c0], offs_all[c1]
            if s0 == s1:
                continue
            gu_c = self.gate_up_proj[c0:c1].to(dev, non_blocking=True)
            dn_c = self.down_proj[c0:c1].to(dev, non_blocking=True)
            offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
            x_c = hidden_states.index_select(0, tok[s0:s1])
            gu_out = _gmm(x_c, gu_c.transpose(-2, -1), offs_c)
            h_c = _apply_expert_gate(self, gu_out)
            y_all[s0:s1] = _gmm(h_c, dn_c.transpose(-2, -1), offs_c) * wts[s0:s1, None]
            del gu_c, dn_c, offs_c, x_c, gu_out, h_c
        if not seq:
            y_view = y_all.index_select(0, torch.argsort(order)).view(T, K, -1)
            return y_view.sum(1, dtype=torch.float32).to(hidden_states.dtype)
        pos = torch.argsort(order).view(T, K).gather(1, torch.argsort(top_k_index, dim=1))
        out = torch.zeros(T, y_all.shape[-1], dtype=hidden_states.dtype, device=dev)
        for j in range(K):
            out = out + y_all.index_select(0, pos[:, j])
        return out.to(hidden_states.dtype)
    T, K = top_k_index.shape
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    offs = torch.cumsum(torch.bincount(flat, minlength=self.num_experts)[: self.num_experts], 0).to(torch.int32)
    seq = getattr(self, "_seq_sum", False)
    if seq:   # pos[t, j]: the sorted slot of token t's j-th expert in ascending expert order (a token's are distinct)
        pos = torch.argsort(order).view(T, K).gather(1, torch.argsort(top_k_index, dim=1))
        x = _GatherSeq.apply(hidden_states, order // K, pos)
    else:
        x = hidden_states.index_select(0, order // K)
    gu = _gmm(x, self.gate_up_proj.transpose(-2, -1), offs)
    if hasattr(self, "_apply_gate"):
        h = self._apply_gate(gu)
    else:
        g, u = gu.chunk(2, dim=-1)
        h = self.act_fn(g) * u
    y = _gmm(h, self.down_proj.transpose(-2, -1), offs) * top_k_weights.reshape(-1).index_select(0, order)[:, None]
    if not seq:
        y = y.index_select(0, torch.argsort(order)).view(T, K, -1)
        return y.sum(1, dtype=torch.float32).to(hidden_states.dtype)
    # 'grouped_seq': a token's K outputs added in the model dtype one at a time in ascending expert order, from
    # zero, as the loop's per-expert index_add does
    out = torch.zeros(T, y.shape[-1], dtype=hidden_states.dtype, device=y.device)
    for j in range(K):
        out = out + y.index_select(0, pos[:, j])
    return out.to(hidden_states.dtype)


class _GatherSeq(torch.autograd.Function):
    """x.index_select(0, src) whose backward sums a token's K slot gradients as the loop's autograd does: in the
    model dtype one at a time, last expert first (the loop's per-expert x[t] backward nodes run in reverse creation
    order and their gradients are added as they arrive), instead of index_add's fp32 accumulation."""

    @staticmethod
    def forward(ctx, x, src, pos):
        ctx.save_for_backward(pos)
        return x.index_select(0, src)

    @staticmethod
    def backward(ctx, g):
        (pos,) = ctx.saved_tensors
        K = pos.shape[1]
        gx = g.index_select(0, pos[:, K - 1])
        for j in range(K - 2, -1, -1):
            gx = gx + g.index_select(0, pos[:, j])
        return gx, None, None


def _set_experts(arch, block, mode: str) -> None:
    """mode 'grouped' / 'grouped_seq': the block's routed experts run experts_grouped_forward ('grouped_seq': a
    token's expert outputs added as the loop adds them; 'loop': as built, fitq.convert.arch).
    Under mode 'off' on CUDA BF16, still install experts_grouped_forward (_seq_sum=True) so MoE forward/backward
    runs F.grouped_mm (3x-6x faster) instead of a per-expert Python loop while keeping CPU/non-grouped untouched."""
    ex = arch.experts(block)
    if ex is None or getattr(ex, "_custom_forward", False):
        return
    if mode in ("grouped", "grouped_seq"):
        ex._seq_sum = mode == "grouped_seq"
        ex.forward = experts_grouped_forward.__get__(ex)
    elif mode == "loop":
        ex._force_loop = True
    elif mode == "off" and torch.device(arch.dev).type == "cuda" and arch.dtype == torch.bfloat16 and hasattr(F, "grouped_mm"):
        if (hasattr(ex, "gate_up_proj") and hasattr(ex, "down_proj")
                and ex.gate_up_proj.shape[1] % 8 == 0 and ex.gate_up_proj.shape[2] % 8 == 0
                and ex.down_proj.shape[1] % 8 == 0 and ex.down_proj.shape[2] % 8 == 0):
            ex._seq_sum = True
            ex.forward = experts_grouped_forward.__get__(ex)


FAST_KERNELS = (("fla", "fla.ops.gated_delta_rule", "chunk_gated_delta_rule", "flash-linear-attention"),
                ("causal_conv1d", "causal_conv1d", "causal_conv1d_fn", "causal-conv1d"))


def arith_record(experts: str, sums: str = "ieee") -> dict:
    """What the statistics' arithmetic depends on beyond torch / transformers (recorded only when not today's):
    'experts' = the routed-experts form when not the loop; 'sums' = the statistics' product / sum arithmetic when not
    IEEE fp32 (SUM_MODES); 'fla' / 'causal_conv1d' = versions of the fast DeltaNet kernels when their function
    resolves as transformers resolves it (integrations/hub_kernels.py: the package's function replaces the reference
    PyTorch path at import of the modeling module)."""
    import importlib
    import importlib.metadata
    rec = {}
    if experts != "loop":
        rec["experts"] = experts
    if sums != "ieee":
        rec["sums"] = sums
    for key, mod, fn, dist in FAST_KERNELS:
        try:
            ok = getattr(importlib.import_module(mod), fn, None) is not None
        except Exception:
            ok = False
        if ok:
            try:
                rec[key] = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                rec[key] = "unknown version"
    return rec


class _Ieee:
    """fp32 precision of every matmul / convolution the build runs: IEEE (no TF32 anywhere). Set for
    the build (cuBLAS, cuDNN conv and RNN, through PyTorch's fp32_precision API on >= 2.9 or allow_tf32
    on < 2.9), checked in every statistics hook, the caller's settings restored at the end."""

    def __init__(self):
        from fitq.convert.runtime.compat import save_fp32_state, set_ieee_fp32
        self.saved = save_fp32_state()
        set_ieee_fp32(set_=True)
        self.check()

    def check(self) -> None:
        from fitq.convert.runtime.compat import set_ieee_fp32
        rec = set_ieee_fp32(set_=False)
        bad = [f"{n}={v}" for n, v in rec.items() if v != "ieee"]
        if bad:
            raise HoutError(f"fp32 precision changed during the build ({', '.join(bad)}): the statistics are IEEE only")

    def restore(self) -> None:
        from fitq.convert.runtime.compat import restore_fp32_state
        restore_fp32_state(self.saved)


class _ExpertStats:
    """hout_moe.py's LayerStats (without the study extras): device accumulators of one MoE layer. gate (settings
    architecture.experts.gate_grad 'module'): the expert module's own elementwise gating of [gate; up] (its
    _apply_gate, e.g. Inkling's softcapped SwiGLU), whose partial derivatives d h / d gate and d h / d up are taken by
    autograd in fp32 in place of the silu formulas (for silu(a) * b they are b silu'(a) and silu(a), the same terms);
    None: the silu / clamped-silu formulas below."""

    def __init__(self, ex, dev, limit: float | None = None, sums: str = "ieee", gate=None):
        E, I2, D = ex.gate_up_proj.shape
        I = ex.down_proj.shape[2]
        if I % BLK or D % BLK:
            raise HoutError(f"expert widths I={I}, D={D} are not multiples of the {BLK}-row block")
        self.E, self.limit, self.sums, self.gate = E, limit, sums, gate
        self.gated = (I2 == 2 * I)
        self.Rg = torch.zeros(E, I // BLK, BLK, BLK, device=dev)
        self.Ru = torch.zeros_like(self.Rg)
        self.Rd = torch.zeros(E, D // BLK, BLK, BLK, device=dev)
        self.Ad = torch.zeros(D // BLK, BLK, BLK, device=dev)
        self.gsum = torch.zeros(E, dtype=torch.float64, device=dev)
        self.n = torch.zeros(E, dtype=torch.long, device=dev)
        self.ntok = 0

    @torch.no_grad()
    def add(self, ex, x, idx, w, dz):
        """x [T, D] MoE input (model dtype), idx [T, k], w [T, k] routing, dz [T, D] gradient of the MoE output."""
        if hasattr(ex, "post_expert_norm"):
            raise NotImplementedError(
                "two-sided expert output statistics (--moe-experts twosided) are not supported on architectures "
                "with post_expert_norm (e.g. Ergo); use --moe-experts onesided"
            )
        S = self.sums
        dzf = dz.float()
        self.Ad += _blocks(dz if S != "ieee" else dzf, sums=S)
        self.ntok += x.shape[0]
        T, k = idx.shape
        flat = idx.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.E)[: self.E].tolist()
        tok = order // k
        wts = w.reshape(-1)[order].float()

        def _accum_expert(e: int, t: torch.Tensor, g: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor) -> None:
            gu = F.linear(x[t], w_gu).float()       # pre-activations in the model's arithmetic
            De = dzf[t]
            dh = (De @ w_dn.float() if S == "ieee"                      # dL/d(expert intermediate) / g
                  else _mm32(dz[t], w_dn, S))
            sw = g.sqrt()[:, None]
            if not self.gated:
                with torch.enable_grad():
                    ug = gu.detach().requires_grad_(True)
                    fn = self.gate if self.gate is not None else (lambda z: F.relu(z).square())
                    (du,) = torch.autograd.grad(fn(ug).sum(), (ug,))
                self.Ru[e] += _blocks(dh * du * sw, sums=S)
            elif self.gate is not None:                            # the module's own gating: partials by autograd
                a, b = gu.chunk(2, dim=-1)
                with torch.enable_grad():
                    ag, bg = a.detach().requires_grad_(True), b.detach().requires_grad_(True)
                    da, db = torch.autograd.grad(self.gate(torch.cat([ag, bg], dim=-1)).sum(), (ag, bg))
                self.Rg[e] += _blocks(dh * da * sw, sums=S)
                self.Ru[e] += _blocks(dh * db * sw, sums=S)
            elif self.limit is None:
                a, b = gu.chunk(2, dim=-1)
                self.Rg[e] += _blocks(dh * b * _silu_grad(a) * sw, sums=S)
                self.Ru[e] += _blocks(dh * F.silu(a) * sw, sums=S)
            else:                                                  # clamped SwiGLU (module docstring)
                a, b = gu.chunk(2, dim=-1)
                L = self.limit
                ac, bc = a.clamp(max=L), b.clamp(-L, L)
                self.Rg[e] += _blocks(dh * bc * (_silu_grad(ac) * (a < L)) * sw, sums=S)
                self.Ru[e] += _blocks(dh * (F.silu(ac) * ((b > -L) & (b < L))) * sw, sums=S)
            self.Rd[e] += _blocks(De * sw, sums=S)
            self.gsum[e] += g.double().sum()
            self.n[e] += int(t.shape[0])

        offloaded = (ex.gate_up_proj.device != x.device) or (ex.down_proj.device != x.device)
        if not offloaded:
            a0 = 0
            for e, c in enumerate(counts):
                if not c:
                    continue
                _accum_expert(e, tok[a0:a0 + c], wts[a0:a0 + c], ex.gate_up_proj[e], ex.down_proj[e])
                a0 += c
            return
        from fitq.convert.arch import _offload_chunk_size

        offs_all = [0] * (self.E + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs_all[e + 1] = acc
        chunk = _offload_chunk_size(ex, self.E)
        dev = x.device
        for c0 in range(0, self.E, chunk):
            c1 = min(self.E, c0 + chunk)
            if offs_all[c0] == offs_all[c1]:
                continue
            gu_c = ex.gate_up_proj[c0:c1].to(dev, non_blocking=True)
            dn_c = ex.down_proj[c0:c1].to(dev, non_blocking=True)
            for e in range(c0, c1):
                s0, s1 = offs_all[e], offs_all[e + 1]
                if s0 == s1:
                    continue
                _accum_expert(e, tok[s0:s1], wts[s0:s1], gu_c[e - c0], dn_c[e - c0])
            del gu_c, dn_c

    def result(self) -> dict:
        d = {k: getattr(self, k).cpu() for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n")}
        d["ntok"] = self.ntok
        return d


def _layer_skip_dense(arch, layer_idx: int, module: nn.Module, wm_groups: dict | None) -> set[str]:
    """Dense linears in decoder layer ``layer_idx`` that ``round_dense`` will never round two-sided given ``wm_groups``.

    Skips non-packed/non-optional roles (``exact_misc``, ``router``), ``onesided`` linears, optional roles absent from
    the map, and any linear mapped to ``'8'`` (plain8), ``'6'`` (plain6), or ``'exact'``. ``layer.py`` still raises
    ``StatsError`` if any two-sided linear is missing from ``hout`` (no silent fallback).
    """
    if wm_groups is None:
        return set()
    from fitq.convert.roles import OPTIONAL_ROLES, PACKED_ROLES
    st = arch.st
    pfx = arch.layer_prefix(layer_idx)
    onesided = set(getattr(st, "onesided", ()) or ())
    skip: set[str] = set()
    for n, m in module.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        loc = n[len("layers.0."):] if n.startswith("layers.0.") else n
        role = st.linear_role(loc, layer_idx)
        if role not in PACKED_ROLES and role not in OPTIONAL_ROLES:
            skip.add(n)
            continue
        if loc in onesided:
            skip.add(n)
            continue
        unit = f"{pfx}{st.checkpoint_local(n)}"
        w = wm_groups.get(unit)
        if w in ("8", "6", "exact") or (role in OPTIONAL_ROLES and w is None):
            skip.add(n)
    return skip


def _all_dense_skipped(arch, wm_groups: dict) -> bool:
    """Return True iff every decoder layer has zero dense linears needing two-sided H_out under ``wm_groups``."""
    no_grad = tuple(getattr(arch, "no_grad_linears", ()))
    try:
        for l in range(int(arch.n_layers)):
            with torch.device("meta"):
                lay = arch.new_layer(l)
            sk = _layer_skip_dense(arch, l, lay, wm_groups)
            need = [
                n for n, m in lay.named_modules()
                if isinstance(m, nn.Linear)
                and not any(n == s or n.endswith("." + s) for s in no_grad)
                and n not in sk
            ]
            if need:
                return False
        return True
    except Exception:
        return False


class _Capture:
    """Hooks of one rebuilt block (a decoder layer, or the MTP block): dense nn.Linear output-gradient sums (names
    relative to `module`), and for a MoE `moe_layer` the routed experts' tap (input, routing) and the gradient of the
    MoE block's output, both per call, for the expert statistics. Rows may be in flight together (_run_rows): the
    thread that runs a row's forward names it first (set_row); the tap and the MoE output gradient are kept per row."""

    def __init__(self, arch, module, moe_layer, prec: _Ieee, dev, what: str, init: dict | None = None,
                 sums: str = "ieee", experts_hout: bool = True, skip_dense: set[str] | frozenset[str] = frozenset()):
        """init: state() of the same block's capture over the earlier rows (a row-chunked build): the sums continue
        from it, in row order, as if those rows had run in this capture (same bits). sums: arithmetic of the
        statistics' products and sums (SUM_MODES, _gram_add; 'ieee' = today's). experts_hout: False skips routed-expert
        H_out (dense / attention / shared H_out still captured identically). skip_dense: optional set of linear names
        already known to be one-sided/plain/exact from --width-map."""
        self.prec, self.what, self.sums = prec, what, sums
        self.dense: dict[str, torch.Tensor] = {}
        # Hy4's dense Gram matrices can occupy several GiB beside the rebuilt block.
        # Keep inactive accumulators on the host and retain GPU accumulation order.
        self.host_dense = getattr(arch, "model_type", None) == "hy_v4_flash" and torch.device(dev).type == "cuda"
        # linears whose output reaches the loss only through an index selection (Flash-Next's QSA indexer projection:
        # bool mask from a top-k) get no gradient by design: no output statistics (rounded one-sided)
        skip = tuple(getattr(arch, "no_grad_linears", ()))
        lin = [(n, m) for n, m in module.named_modules() if isinstance(m, nn.Linear)
               and n not in skip_dense
               and not any(n == s or n.endswith("." + s) for s in skip)]
        self.names = [n for n, _ in lin]
        self.handles = [m.register_forward_hook(self._fwd(n)) for n, m in lin]
        self.ex = arch.experts(moe_layer) if experts_hout else None
        self.rec: dict = {}            # row -> expert tap calls of its forward [(x, idx, w)]
        self.dz: dict = {}             # row -> gradients of its MoE block output
        self._row = threading.local()  # the row whose forward runs on this thread
        self.pend: list = []
        if self.ex is not None:
            st_arch = getattr(getattr(arch, "st", None), "arch", None) or {}
            if (st_arch.get("experts") or {}).get("gate_grad") == "module":   # the module's own gating
                self.stats = _ExpertStats(self.ex, dev, None, sums, gate=self.ex._apply_gate)
            else:
                if arch.tc.hidden_act != "silu":
                    raise HoutError(f"expert activation {arch.tc.hidden_act!r}: the expert statistics are defined for "
                                    f"silu (or the settings' architecture.experts.gate_grad 'module')")
                self.stats = _ExpertStats(self.ex, dev, _swiglu_limit(arch, self.ex), sums)
            self._ex_fwd = fwd = self.ex.forward

            if init is not None and init.get("stats") is not None:
                for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
                    getattr(self.stats, k).copy_(init["stats"][k])
                self.stats.ntok = init["stats"]["ntok"]
                self.pend = [tuple(t.to(dev) for t in p) for p in init["pend"]]

            def tapped(hidden_states, top_k_index, top_k_weights):
                if torch.is_grad_enabled():   # a no-grad forward (--segment's recomputed inputs) is not a captured row
                    self.rec.setdefault(self._row.i, []).append(
                        (hidden_states.detach(), top_k_index.detach(), top_k_weights.detach()))
                return fwd(hidden_states, top_k_index, top_k_weights)

            self.ex.forward = tapped

            def moe_out(mod, inp, out):
                if not torch.is_tensor(out):
                    raise HoutError(f"{what}: MoE block output is a {type(out).__name__}, expected a tensor")
                if not out.requires_grad:     # no-grad forward: nothing flows back through it
                    return
                r = self._row.i
                out.register_hook(lambda g: self.dz.setdefault(r, []).append(g.detach().reshape(-1, g.shape[-1])))

            self.handles.append(arch.moe_block(moe_layer).register_forward_hook(moe_out))
        if init is not None:
            self.dense = {n: t.to("cpu" if self.host_dense else dev) for n, t in init["dense"].items()}

    def _fwd(self, name):
        def f(mod, inp, out):
            if out.requires_grad:
                out.register_hook(self._bwd(name))
        return f

    def _bwd(self, name):
        def h(g):
            g2 = g.reshape(-1, g.shape[-1])
            acc = self.dense.get(name)
            if acc is None:
                acc = torch.zeros(g2.shape[1], g2.shape[1], device=g2.device)
            elif self.host_dense:
                acc = acc.to(g2.device)
            self.prec.check()
            _gram_add(acc, g2, self.sums)
            self.dense[name] = acc.cpu() if self.host_dense else acc
        return h

    def set_row(self, i: int) -> None:
        """The row whose forward runs next on the calling thread (keys its expert tap and MoE output gradient)."""
        self._row.i = i

    def row_done(self, i: int) -> None:
        """After a row's backward: the expert tap's record and the MoE output gradient go to the stats (row order)."""
        if self.ex is None:
            return
        rec, dz = self.rec.pop(i, []), self.dz.pop(i, [])
        if len(rec) != 1 or len(dz) != 1:
            raise HoutError(f"{self.what} row {i}: {len(rec)} expert calls / {len(dz)} MoE output gradients "
                            f"recorded, expected 1 / 1")
        xm, idx, w = rec[0]
        self.pend.append((xm, idx, w, dz[0]))
        if sum(p[0].shape[0] for p in self.pend) >= EXPERT_PEND:
            self.flush()

    def flush(self) -> None:
        if self.ex is not None and self.pend:
            self.stats.add(self.ex, *[torch.cat([p[j] for p in self.pend]) for j in range(4)])
            self.pend = []

    def state(self) -> dict:
        """The running sums after this capture's rows, to continue in the next row chunk (no flush: the pending expert
        calls go along, so the expert sums group their calls as one build over all rows does)."""
        for h in self.handles:
            h.remove()
        if self.rec or self.dz:
            raise HoutError(f"{self.what}: expert taps / MoE output gradients of rows {sorted(set(self.rec) | set(self.dz))} "
                            f"were never taken (row_done missing)")
        st = {"dense": {n: t.cpu() for n, t in self.dense.items()}, "stats": None, "pend": []}
        if self.ex is not None:
            st["stats"] = self.stats.result()
            st["pend"] = [tuple(t.cpu() for t in p) for p in self.pend]
            self.ex.forward = self._ex_fwd
        return st

    def result(self) -> dict:
        self.flush()
        for h in self.handles:
            h.remove()
        if self.rec or self.dz:
            raise HoutError(f"{self.what}: expert taps / MoE output gradients of rows {sorted(set(self.rec) | set(self.dz))} "
                            f"were never taken (row_done missing)")
        missing = [n for n in self.names if n not in self.dense]
        if missing:
            raise HoutError(f"{self.what}: no gradient reached linear(s) {missing}")
        out = {"dense": {n: self.dense[n].cpu() for n in self.names}}
        if self.ex is not None:
            out["experts"] = self.stats.result()
            self.ex.forward = self._ex_fwd
        for kind, d in (("dense", out["dense"]), ("experts", out.get("experts", {}))):
            for k, v in d.items():
                if torch.is_tensor(v) and v.is_floating_point() and not _finite(v):
                    raise HoutError(f"{self.what}: non-finite {kind} statistic {k}")
        return out


def _draw_name(name: str, k: int) -> str:
    """layer003.pt -> layer003.d1.pt (--keep-draws: label draw k's own statistics)"""
    stem, ext = name.rsplit(".", 1)
    return f"{stem}.d{k}.{ext}"


def _add_draw(acc: dict, res: dict, what: str) -> dict:
    """Statistics of draws 0..k-1 (acc) plus draw k (res): the label-dependent fp32 sums added (dense, EXPERT_SUMS);
    gsum / n / ntok are forward quantities, equal in every draw (checked, acc's kept)."""
    if sorted(acc["dense"]) != sorted(res["dense"]) or ("experts" in acc) != ("experts" in res):
        raise HoutError(f"{what}: the label draws captured different statistics")
    out = {"dense": {n: acc["dense"][n] + res["dense"][n] for n in acc["dense"]}}
    if "experts" in acc:
        ea, eb = acc["experts"], res["experts"]
        for k in ("gsum", "n", "ntok"):
            if not (torch.equal(ea[k], eb[k]) if torch.is_tensor(ea[k]) else ea[k] == eb[k]):
                raise HoutError(f"{what}: expert {k} differs between label draws (the forward is not deterministic)")
        out["experts"] = dict(ea, **{k: ea[k] + eb[k] for k in EXPERT_SUMS})
    return out


def _mean_draws(acc: dict, K: int) -> dict:
    """Sum over the K draws -> mean (the label-dependent sums divided by K once, in fp32)."""
    out = {"dense": {n: v / K for n, v in acc["dense"].items()}}
    if "experts" in acc:
        out["experts"] = dict(acc["experts"], **{k: acc["experts"][k] / K for k in EXPERT_SUMS})
    return out


class _LayerReads:
    """The next layer step's weights read from the checkpoint on a background thread while this step runs (same
    bytes as arch.read_layer when the step starts)."""

    def __init__(self, arch, read_threads: int = 4):
        self.arch, self.fut = arch, {}
        self.io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hout-layer-read")
        self._own_pool = getattr(arch, "read_pool", None) is None and read_threads > 1
        if self._own_pool:
            arch.read_pool = ThreadPoolExecutor(max_workers=read_threads, thread_name_prefix="hout-ck-read")

    def build(self, l: int, nxt: int | None):
        f = self.fut.pop(l, None)
        raw = f.result() if f is not None else None
        for k in list(self.fut):          # a read for another layer than wanted (resumed elsewhere) is dropped
            self.fut.pop(k).cancel()
        if nxt is not None:
            self.fut[nxt] = self.io.submit(self.arch.read_layer, nxt, getattr(self.arch, "read_pool", None))
        return self.arch.build_layer(l, raw)

    def close(self) -> None:
        for f in self.fut.values():
            f.cancel()
        self.fut = {}
        self.io.shutdown(wait=True)
        if self._own_pool and getattr(self.arch, "read_pool", None) is not None:
            self.arch.read_pool.shutdown(wait=True)
            self.arch.read_pool = None


# ----------------------------------------------------------------------------------------------------------------------
# rows in flight
# ----------------------------------------------------------------------------------------------------------------------

def _run_rows(items, fwd, done, threads: int, guard, back=None) -> None:
    """One layer step over its rows: fwd(i, item) -> out, then back(i, out) (the step's backward, if any), then
    done(i, out) (host copies, row_done), every row exactly as the serial loop runs it.

    threads = 1: the serial loop in the calling thread. threads = n > 1: the PROCESSOR side runs in parallel, the card
    side does not change: the forwards of up to n rows (n - 1 with a backward) run on their own threads, the rows'
    backwards on ONE more thread strictly one after another in row order (a row's backward starts after the previous
    row's done()), done() on the calling thread in row order. Every thread issues to the same (default) stream, so
    each kernel sees exactly the inputs it sees in the serial loop and every accumulation (the dense hooks' g^T g, the
    expert sums of row_done) happens in the serial order: the statistics are bit-identical, only the one processor
    core that issued all of it (Python, dispatcher, launches) is no longer the
    limit. The step's first row runs entirely on the calling thread before any other thread starts (one-time lazy
    initialisations inside torch are not thread-safe, e.g. concurrent first solve_triangular calls). guard() runs before
    each row is started (budget); on any error the rows
    in flight end before it is raised."""
    items = iter(items)
    for i, it in enumerate(items):
        guard()
        out = fwd(i, it)
        if back is not None:
            back(i, out)
        done(i, out)
        if threads > 1:
            break
    else:
        return
    cdev = torch.cuda.current_device() if torch.cuda.is_initialized() else None

    def bind():   # a new thread's current card is card 0: the calling thread's card instead
        if cdev is not None:
            torch.cuda.set_device(cdev)

    nf = max(1, threads - 1) if back is not None else threads
    fx = ThreadPoolExecutor(nf, thread_name_prefix="hout-fwd", initializer=bind)
    bx = ThreadPoolExecutor(1, thread_name_prefix="hout-bwd", initializer=bind) if back is not None else None
    q: deque = deque()          # (row, future of its forward), row order
    last = None                 # (row, out, future of its backward): the row whose backward runs

    def settle():
        nonlocal last
        if last is not None:
            i, out, f = last
            last = None
            f.result()
            done(i, out)

    def take():
        nonlocal last
        i, f = q.popleft()
        out = f.result()
        if bx is None:
            done(i, out)
            return
        settle()                # the previous row's backward ended and its done() ran: this row's backward may start
        last = (i, out, bx.submit(back, i, out))

    try:
        for i, it in enumerate(items, start=1):
            guard()
            q.append((i, fx.submit(fwd, i, it)))
            if len(q) >= nf + 1:
                take()
        while q:
            take()
        settle()
    finally:
        for _, f in q:
            f.cancel()
        fx.shutdown(wait=True, cancel_futures=True)
        if bx is not None:
            bx.shutdown(wait=True)


# ----------------------------------------------------------------------------------------------------------------------
# the build
# ----------------------------------------------------------------------------------------------------------------------
def _device_name(dev) -> str:
    d = torch.device(dev)
    return torch.cuda.get_device_name(d) if d.type == "cuda" else d.type


def build(arch, ids: torch.Tensor, out_dir, seed: int = 0, text: dict | None = None, work_dir=None,
          budget_min: float | None = None, log=print, row0: int = 0, labels: int = 1, posw: dict | None = None,
          row_threads: int = 1, experts: str = "loop", row_chunk: int | None = None, chunk_dir=None,
          sums: str = "ieee", segment: int = 1, grad_dir=None, keep_draws: bool = False,
          keep_work: bool = False, width_map: tuple[dict, str] | None = None) -> Path:
    """Output statistics of every decoder layer of `arch` (fitq.convert.arch.Qwen35Arch) on the token rows `ids` [rows, S]
    into out_dir (see the module docstring). text = {text_id, ids_sha256 (of the text), rows (= the rows used), and
    optionally base_ids_sha256 (of the rows used; checked)}: stored as given in the manifest, next to the sha256 of the
    rows used (`rows_sha256`). work_dir (default <out>/work, hard disk): hidden states, gradients, state. budget_min:
    minutes this call may run; at the budget `Budget` is raised (resume with the same arguments). row0: index of the
    first row in the whole text (a row block of a statistics build split over cards, see merge(): the label generator
    of row i is seeded with row0 + i, as in one build over all rows). labels: K label draws per position, the
    statistics averaged over them (module docstring; 1 = the single-draw build). posw (--position-weights,
    fitq.convert.posw): {'sqrt': float32 [rows, S] square roots of THESE rows' per-token weights, 'rec': the weights' record
    (of the whole text)}: the head's sampled-label gradient at position t is scaled by sqrt(w_t) (the Fisher of the
    loss sum_t w_t CE_t), so every layer's statistics, dense and routed experts, carry the weights; the MTP block's
    statistics stay unweighted; None = the unweighted build, unchanged. row_threads (--row-threads): processor threads
    that issue the rows of a layer step (_run_rows; 1 = the serial loop); the statistics are bit-identical for every
    value, so it is not part of the result's signature (a build may resume with another value). experts (--experts):
    'loop' = the routed experts as built (fitq.convert.arch, today's statistics), 'grouped_seq' = experts_grouped_forward
    with the loop's summation order, 'grouped' = the same summed in
    fp32 (not for statistics); recorded with the fast DeltaNet kernels in `arith` when not default (arith_record;
    absent = default arithmetic, existing results stay valid). row_chunk (--row-chunk): rows per chunk; the build runs
    forward, head, MTP and backward on rows 0..C-1, then C..2C-1, ..., every statistic's sums carried from chunk to
    chunk in row order (_Capture.state / init; the pending expert calls too), so the files are bit-identical to one
    pass over all rows (None or >= rows: one pass, as before); only one chunk's hidden states and gradients exist at a
    time, in chunk_dir (e.g. /dev/shm: host memory instead of the disk; default the work dir). Not part of the
    signature; a resumed build keeps the chunk size and chunk dir it began with (state; a build begun before row
    chunks resumes as one pass); a budget stop inside a chunk resumes there (step boundaries, as before; the chunk's
    work files must still be in chunk_dir, e.g. /dev/shm until a reboot). segment (--segment N): the
    layers run N at a time (all N layers' weights and, in the backward, their N captures on the card at once): the
    forward stores only every N-th layer's input (checkpoints x<c>.bin, c = 0, N, 2N, ..., and the head's input); the
    backward of a segment recomputes each row's inputs of its other layers from the checkpoint on the card (one more
    no-grad forward per layer) and passes the gradient between its layers in memory, so only the segment boundaries'
    gradients go to the disk. Every layer's statistics see the same rows, inputs, incoming gradients and order as one
    layer at a time (same bits: the recomputed forward is the stored one); the hidden-state disk traffic falls ~N-fold
    (Flash-Next: 2 GB per row for all layers at N = 1). One pass only (no row chunks), --row-threads 1; not part of
    the signature; a resumed build keeps the segment it began with. grad_dir: where the gradient files go (default
    the work dir; e.g. a fast disk while the checkpoints stay on a big one). Returns out_dir."""
    t0 = _clock()
    deadline = None if budget_min is None else t0 + 60.0 * budget_min
    out = Path(out_dir)
    work = Path(work_dir) if work_dir is not None else out / "work"
    if not (torch.is_tensor(ids) and ids.dim() == 2 and ids.dtype == torch.int64):
        raise HoutError(f"ids must be an int64 [rows, seq_len] tensor, got {getattr(ids, 'dtype', type(ids))} "
                        f"{tuple(getattr(ids, 'shape', ()))}")
    ids = ids.cpu().contiguous()
    N, S = ids.shape
    rows_sha = ids_sha256(ids)
    if not text or not {"text_id", "ids_sha256", "rows"} <= set(text):
        raise HoutError(f"text must give text_id, ids_sha256 and rows, got {text!r}")
    if text["rows"] != N:
        raise HoutError(f"text {text['text_id']}: the text dict says {text['rows']} rows, {N} token rows passed in")
    if text.get("base_ids_sha256", rows_sha) != rows_sha:
        raise HoutError(f"text {text['text_id']}: base_ids_sha256 of the text dict does not match the token rows")
    if isinstance(labels, bool) or not isinstance(labels, int) or labels < 1:
        raise HoutError(f"labels (label draws per position) must be an int >= 1, got {labels!r}")
    K = labels
    if keep_draws and K < 2:
        raise HoutError("keep_draws (--keep-draws) needs --hout-labels >= 2")
    if isinstance(row_threads, bool) or not isinstance(row_threads, int) or row_threads < 1:
        raise HoutError(f"row_threads must be an int >= 1, got {row_threads!r}")
    if experts not in EXPERT_MODES:
        raise HoutError(f"experts must be one of {EXPERT_MODES}, got {experts!r}")
    if sums not in SUM_MODES:
        raise HoutError(f"sums must be one of {SUM_MODES}, got {sums!r}")
    if isinstance(segment, bool) or not isinstance(segment, int) or segment < 1:
        raise HoutError(f"segment (layers per step) must be an int >= 1, got {segment!r}")
    if segment > 1 and row_threads > 1:
        raise HoutError("--segment > 1 runs its rows one at a time: use --row-threads 1")
    commit = converter_commit()
    dev = arch.dev
    sig = dict(builder=BUILDER, version=VERSION, model=arch.identity(), text=dict(text), rows=N, seq_len=S, seed=seed,
               rows_sha256=rows_sha, dtype=str(arch.dtype), device=_device_name(dev), code_sha256=code_sha256(arch.st),
               torch=torch.__version__, transformers=__import__("transformers").__version__)
    if row0:
        sig["row0"] = row0
    if K > 1:
        sig["labels_k"] = K     # one draw records nothing (existing single-draw results stay valid)
    if keep_draws:
        sig["keep_draws"] = True    # not a DATA_KEY: the layer files are the same; the state refuses a resume with the switch changed
    if posw is not None:
        if tuple(posw["sqrt"].shape) != (N, S) or posw["sqrt"].dtype != torch.float32:
            raise HoutError(f"position weights {tuple(posw['sqrt'].shape)} {posw['sqrt'].dtype} for token rows {(N, S)}")
        sig["position_weights"] = json.loads(json.dumps(posw["rec"]))   # unweighted builds record nothing
    wm_groups: dict | None = None
    wm_sha: str | None = None
    if width_map is not None:
        wm_groups, wm_sha = width_map
        sig["width_map_sha256"] = wm_sha
    arith = arith_record(experts, sums)
    if arith:
        sig["arith"] = arith    # today's arithmetic records nothing (existing results stay valid)
    if row_threads > 1 and "fla" in arith:
        # Triton's autotuner keeps each call's arguments on the shared kernel object (concurrent fla calls
        # are not thread-safe and a pre_hook can touch another row's tensors)
        raise HoutError("--row-threads > 1 with fla's Triton kernels: they are not thread-safe; use --row-threads 1 "
                        "(with --experts grouped the rows gain nothing from threads)")
    L, CW = arch.n_layers, arch.W   # CW: width of the hidden states between layers (Flash-Next: 4 x 2560)
    names = [f"layer{l:03d}.pt" for l in range(L)]
    mtp = bool(arch.has_mtp)
    all_files = names + (["mtp.pt"] if mtp else [])
    if keep_draws:      # every draw's own file beside the mean (--keep-draws): listed, hashed, merged like the others
        all_files += [_draw_name(n, k) for n in list(all_files) for k in range(K)]
    # looped layers (fitq.convert.families.inkling2): the forward and the backward run the schedule's APPLICATIONS (layer, pass); a
    # layer's sums are carried from application to application in the backward (work/loop_<file>.a<j>: the sums after
    # application j, so a resumed step starts again from the file of the step before it) and its file is written after
    # its first application, the last one the backward reaches. Without a loop (every other family): application =
    # layer, the same steps, files and states as before.
    sched = list(getattr(arch, "schedule", None) or [(j, 0) for j in range(L)])
    looped = [j for j, _ in sched] != list(range(L))
    has_history = _has_history(arch)
    compact_history = looped or has_history
    A = len(sched)
    app_kw = (lambda a: {"app": a}) if looped else (lambda a: {})
    if looped and (K > 1 or segment > 1 or (row_chunk is not None and row_chunk < N)):
        raise HoutError(f"looped layers ({A} applications of {L} layers): one label draw, one layer step at a time and "
                        f"one row chunk only (--hout-labels 1, --segment 1, no --row-chunk)")
    if compact_history and segment > 1:
        raise HoutError(f"history-carried architecture ({L} layers): one layer step at a time (--segment 1)")

    man_p = out / "manifest.json"
    if man_p.exists():
        # a finished result is valid for the same data (the code that made it is recorded, not required to match)
        man = json.loads(man_p.read_text())
        want = {k: pathfree(sig.get(k)) for k in DATA_KEYS}
        have = {k: pathfree(man.get("signature", {}).get(k)) for k in DATA_KEYS}
        if want != have:
            raise HoutError(f"{out}: holds the statistics of another run ({_sig_diff(have, want)})")
        if sorted(man.get("files", {})) != sorted(all_files):
            raise HoutError(f"{man_p}: lists {sorted(man.get('files', {}))[:3]}... ({len(man.get('files', {}))} files), "
                            f"the model needs {len(all_files)} ({'with' if mtp else 'without'} MTP)")
        for n in all_files:
            if not (out / n).exists():
                raise HoutError(f"{out}/{n}: statistics file missing (the manifest lists it)")
        log(f"hout: {out} complete (manifest matches)")
        return out

    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    st_p = work / "state.json"
    if st_p.exists():
        st = json.loads(st_p.read_text())
        if pathfree(st["sig"]) != pathfree(sig):
            raise HoutError(f"{work}: state of another run ({_sig_diff(st['sig'], sig)}); delete {work} and the layer "
                            f"files in {out} to restart")
    else:
        stale = [n for n in all_files if (out / n).exists()]
        if stale:
            raise HoutError(f"{out}: statistics files without a state ({stale[:3]}...): output of another run")
        st = dict(sig=sig, phase="fwd", next=0, gpar=0, files={}, secs={k: [] for k in ("fwd", "head", "mtp", "bwd")},
                  ce=None, ce_mtp=None, jobs=[])
    st.setdefault("draw", 0)            # label draw of the head / MTP / backward steps (0 .. K-1)
    st.setdefault("acc", {})            # K > 1: sha256 of the work dir's draw accumulators
    st.setdefault("ce_draws", [])
    st.setdefault("ce_mtp_draws", [])
    C = N if row_chunk is None or row_chunk >= N else int(row_chunk)
    if C < 1:
        raise HoutError(f"row_chunk must be >= 1, got {row_chunk!r}")
    if st_p.exists() and "chunk_rows" not in st:   # a build started before row chunks: it goes on as it began
        C, chunk_dir = N, None
        log(f"hout: {work} began as one pass; it resumes so (row chunks only for new builds)")
    if st.setdefault("chunk_rows", C) != C:   # a resumed build keeps its chunks (auto sizes vary with free memory)
        log(f"hout: {work} runs in row chunks of {st['chunk_rows']} (asked {C}): it resumes with its own")
        C = st["chunk_rows"]
    st.setdefault("chunk", 0)           # current row chunk: rows chunk * C .. min(N, (chunk + 1) * C) - 1
    st.setdefault("ce_acc", [0.0] * K)  # row-chunked: the head's / MTP's CE sums of the finished chunks, per draw
    st.setdefault("ce_mtp_acc", [0.0] * K)
    st.setdefault("ce_acc0", [0.0] * K)  # ... as they were when the current chunk began (a restarted chunk)
    st.setdefault("ce_mtp_acc0", [0.0] * K)
    st.setdefault("carry", {})          # row-chunked: sha256 of the carried sums (work/carry/c<chunk>_k<k>_<file>)
    nchunks = -(-N // C)
    wdir = Path(st.setdefault("chunk_dir", str(chunk_dir) if chunk_dir is not None else None) or work)
    wdir.mkdir(parents=True, exist_ok=True)
    if st_p.exists() and "grad_dir" not in st:   # a build started before grad_dir: its gradients are in the work dir
        grad_dir = None
    gdir = Path(st.setdefault("grad_dir", str(grad_dir) if grad_dir is not None else None) or wdir)
    gdir.mkdir(parents=True, exist_ok=True)
    if st_p.exists() and "segment" not in st:   # a build started before segments: it goes on one layer at a time
        segment = 1
    if st.setdefault("segment", segment) != segment:
        log(f"hout: {work} runs in segments of {st['segment']} layers (asked {segment}): it resumes with its own")
    SEG = st["segment"]
    if SEG > 1 and nchunks > 1:
        raise HoutError(f"--segment {SEG} with row chunks ({nchunks} chunks of {C} rows): segments are one pass only")
    if SEG > 1 and compact_history:
        raise HoutError(f"--segment {SEG} with history-carried architecture: one layer step at a time (--segment 1)")
    if nchunks > 1 and st["phase"] in (HoutPhase.FWD.value, HoutPhase.HEAD.value, HoutPhase.MTP.value, HoutPhase.BWD.value):
        ph_cur = HoutPhase(st["phase"])
        need_files: list[Path] = []
        if ph_cur == HoutPhase.FWD and st["next"] > 0:
            if compact_history:
                need_files.extend(
                    wdir / f"x{j:03d}.bin"
                    for j in sorted({j for js in arch.history_refs(st["next"]).values() for j in js if j > 0})
                )
            else:
                need_files.append(wdir / f"x{st['next']:03d}.bin")
        elif ph_cur in (HoutPhase.HEAD, HoutPhase.MTP):
            if compact_history:
                need_files.extend(
                    wdir / f"x{j:03d}.bin"
                    for j in sorted({j for js in arch.history_refs(A).values() for j in js if j > 0})
                )
            else:
                need_files.append(wdir / f"x{A:03d}.bin")
        elif ph_cur == HoutPhase.BWD:
            need_files.append(gdir / f"g{st['gpar']}.bin")
            if st["next"] > 0:
                if compact_history:
                    need_files.extend(
                        wdir / f"x{j:03d}.bin"
                        for j in sorted({j for js in arch.history_refs(st["next"]).values() for j in js if j > 0})
                    )
                else:
                    need_files.append(wdir / f"x{st['next']:03d}.bin")
        missing_ephemeral = [p for p in need_files if not p.exists()]
        if missing_ephemeral:
            if K > 1 and st["draw"] > 0:
                raise HoutError(
                    f"hout: chunk {st['chunk'] + 1}/{nchunks} lost ephemeral work files "
                    f"{[str(p) for p in missing_ephemeral]} mid-multi-draw (draw {st['draw']}/{K}); "
                    f"cannot safely restart draw 0 after prior draw accumulators were advanced; "
                    f"use a persistent --chunk-dir or restart in a fresh --work directory"
                )
            # the chunk's work files went (host memory after a reboot): the chunk starts again from its carried sums
            log(f"hout: chunk {st['chunk'] + 1}/{nchunks}: work files {[p.name for p in missing_ephemeral]} in {wdir} are gone; restarting chunk")
            st.update(phase=HoutPhase.FWD.value, next=0, gpar=0, draw=0,
                      ce_acc=list(st["ce_acc0"]), ce_mtp_acc=list(st["ce_mtp_acc0"]))
    st["jobs"].append(dict(commit=commit, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    _atomic_json(st_p, st)

    def span() -> tuple[int, int]:
        """(first row, rows) of the current chunk"""
        r0 = st["chunk"] * C
        return r0, min(N, r0 + C) - r0

    def last_chunk() -> bool:
        return st["chunk"] == nchunks - 1

    def ctag() -> str:
        r0, n = span()
        return f" [rows {r0}-{r0 + n - 1}, chunk {st['chunk'] + 1}/{nchunks}]" if nchunks > 1 else ""

    def X(l: int, create=False) -> _Rows:
        # history-carried layers (looped or unlooped AttnRes): x<j> holds only history entry j
        # (application j-1's output hidden state, width D); every application's input state is
        # rebuilt from the history (arch.history_refs / history_pack), not stored at full width CW.
        return _Rows(wdir / f"x{l:03d}.bin", (span()[1], S, arch.D if compact_history else CW), arch.dtype, create, dev=dev)

    def G(par: int, create=False) -> _Rows:
        return _Rows(gdir / f"g{par}.bin", (span()[1], S, CW), arch.dtype, create, dev=dev)

    def carry_in(name: str, k: int) -> dict | None:
        """the sums of `name` (draw k) over the earlier chunks, None in the first chunk"""
        if st["chunk"] == 0:
            return None
        p = work / "carry" / f"c{st['chunk'] - 1}_k{k}_{name}"
        if not p.exists() or file_sha256(p) != st["carry"].get(p.name):
            raise HoutError(f"{p}: carried sums missing or altered; delete {work} and the output to restart")
        return torch.load(p, map_location="cpu", weights_only=False)

    def carry_out(name: str, k: int, state: dict) -> Path:
        p = work / "carry" / f"c{st['chunk']}_k{k}_{name}"
        p.parent.mkdir(exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        torch.save(state, tmp)
        st["carry"][p.name] = file_sha256(tmp)
        os.replace(tmp, p)
        return p

    def loop_in(l: int, j: int) -> dict:
        """looped layer l: its sums after the backward of its application j (the step before this one)"""
        p = work / "loop" / f"{names[l]}.a{j:03d}"
        if not p.exists() or file_sha256(p) != st.get("loop", {}).get(p.name):
            raise HoutError(f"{p}: sums of an earlier application missing or altered; delete {work} and the output "
                            f"to restart")
        return torch.load(p, map_location="cpu", weights_only=False)

    def loop_out(l: int, j: int, state: dict) -> Path:
        p = work / "loop" / f"{names[l]}.a{j:03d}"
        p.parent.mkdir(exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        torch.save(state, tmp)
        st.setdefault("loop", {})[p.name] = file_sha256(tmp)
        os.replace(tmp, p)
        return p

    def loop_drop(l: int, j: int) -> None:
        """after the step that read it is recorded: application j's sums are in the next file (or the layer's)"""
        p = work / "loop" / f"{names[l]}.a{j:03d}"
        p.unlink(missing_ok=True)
        if st.get("loop", {}).pop(p.name, None) is not None:
            _atomic_json(st_p, st)

    def guard(kind: str, what: str) -> None:
        if deadline is None:
            return
        est = max(st["secs"][kind][-3:]) if st["secs"][kind] else 0.0
        if _clock() + est > deadline:
            raise Budget(f"budget: {what} (about {est:.0f}s) does not fit; stopped at a step boundary (resumable)")

    def row_guard(what: str) -> None:
        prec.check()
        if deadline is not None and _clock() > deadline:
            raise Budget(f"budget reached inside {what}; the step is redone on resume")

    def done_step(kind: str, ts: float, **upd) -> None:
        st["secs"][kind] = (st["secs"][kind] + [_clock() - ts])[-8:]
        st.update(upd)
        _atomic_json(st_p, st)

    def free():
        # a dropped layer's modules sit in reference cycles (patched forwards = bound methods of their own module):
        # ~5 GB of Flash-Next weights per layer stayed on the card until a cyclic collection (CUDA OOM at layer 11)
        gc.collect()
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()

    def _hash_torch_save(obj, tmp_path: Path) -> str:
        """Write ``torch.save`` while hashing bytes in-memory (eliminates re-reading the file from disk to SHA-256 it)."""
        h = hashlib.sha256()

        class _HashWriter:
            def __init__(self, fh):
                self._f = fh
            def write(self, b):
                h.update(b)
                return self._f.write(b)
            def flush(self):
                return self._f.flush()
            def tell(self):
                return self._f.tell()

        with open(tmp_path, "wb") as fh:
            torch.save(obj, _HashWriter(fh))
        return h.hexdigest()

    def save(name: str, res: dict) -> Path:
        p = out / name
        tmp = p.with_name(p.name + ".tmp")
        st["files"][name] = _hash_torch_save(res, tmp)
        os.replace(tmp, p)
        return p

    def store(name: str, res: dict, k: int) -> Path:
        """A step's statistics of label draw k: the output file (K = 1: as is; last draw: the mean over the draws) or
        draw k's accumulator in the work dir (acc<k>_<name>: the sum of draws 0..k)."""
        if K == 1:
            return save(name, res)
        if keep_draws:      # this draw's own statistics (before it is added to the earlier draws)
            save(_draw_name(name, k), res)
        if k:
            prev = work / f"acc{k - 1}_{name}"
            if not prev.exists() or file_sha256(prev) != st["acc"].get(prev.name):
                raise HoutError(f"{prev}: label-draw accumulator missing or altered; delete {work} and the output to "
                                f"restart")
            res = _add_draw(torch.load(prev, map_location="cpu"), res, f"{name} draw {k}")
            st["acc"].pop(prev.name)        # persisted with the step (the file goes after it: drop_acc)

        if k == K - 1:
            return save(name, _mean_draws(res, K))
        p = work / f"acc{k}_{name}"
        tmp = p.with_name(p.name + ".tmp")
        torch.save(res, tmp)
        st["acc"][p.name] = file_sha256(tmp)
        os.replace(tmp, p)
        return p

    def drop_acc(name: str, k: int) -> None:
        """After draw k's step is recorded: draw k-1's accumulator is not needed any more."""
        if K > 1 and k:
            (work / f"acc{k - 1}_{name}").unlink(missing_ok=True)

    def sampled_grad(logits: torch.Tensor, gen_seed: int, scale: torch.Tensor | None = None):
        """dL/dlogits = softmax - onehot of labels drawn from the softmax (one multinomial over the [T, V] rows), in
        the logits dtype (hout.py); also the summed CE of the drawn labels. scale: per-token factors [T] applied to the
        gradient (--position-weights; float product, back to the logits dtype). Rows of more than GRAD_BLOCK tokens
        (long-row texts such as 16,384 x 248,320 floats = 16 GB per copy) go through
        in blocks of GRAD_BLOCK tokens with ONE generator advanced block after block; rows up to GRAD_BLOCK tokens
        (today's 2,048) take the one-call path, bit for bit as before."""
        with torch.no_grad():
            T = logits.shape[0]
            gen = torch.Generator(device=dev).manual_seed(gen_seed)
            out = torch.empty_like(logits)
            ce = 0.0
            for b0 in range(0, T, GRAD_BLOCK):
                b1 = min(T, b0 + GRAD_BLOCK)
                probs = torch.softmax(logits[b0:b1].float(), dim=-1)
                y = torch.multinomial(probs, 1, generator=gen)[:, 0]
                ar = torch.arange(probs.shape[0], device=dev)
                ce += -float(torch.log(probs[ar, y].clamp_min(1e-30)).sum())
                probs[ar, y] -= 1.0
                blk = probs.to(logits.dtype)
                if scale is not None:
                    blk = (blk.float() * scale[b0:b1].to(dev)[:, None]).to(blk.dtype)
                out[b0:b1] = blk
                del probs, blk
            return out, ce

    def inputs(src, a: int):
        """Application (= layer without a loop) a's input rows of the current chunk: the embedding (the first,
        recomputed) or the stored hidden states (read ahead); history-carried layers: rebuilt from the history."""
        r0, n = span()
        if compact_history:
            return state_rows(a)
        return (arch.embed(ids[r0 + i:r0 + i + 1]) for i in range(n)) if a == 0 else src.rows(dev)

    def state_rows(a: int):
        """looped layers: application a's input state per row, from the history files it refers to (x<j>, j >= 1) and
        the recomputed embedding (j = 0)"""
        r0, n = span()
        need = sorted({j for js in arch.history_refs(a).values() for j in js})
        readers = {j: X(j) for j in need if j > 0}
        its = {j: rd.rows(dev) for j, rd in readers.items()}
        try:
            for i in range(n):
                with torch.no_grad():
                    hist = {j: next(it) for j, it in its.items()}
                    if 0 in need:
                        hist[0] = arch.history_out(arch.embed(ids[r0 + i:r0 + i + 1]))
                    packed = arch.history_pack(a, hist)
                yield packed
        finally:
            for rd in readers.values():
                rd.close()

    def seg_layers(seq: list, after: int | None) -> dict:
        """the layers of `seq` built on the card in that order, the next one's read started as each is built (after the
        last: layer `after`, the next step's first)"""
        lay = {}
        for j, l in enumerate(seq):
            lay[l] = reads.build(l, seq[j + 1] if j + 1 < len(seq) else after)
            _set_experts(arch, lay[l], experts)
        return lay

    def seg_fwd() -> None:
        """forward of segment c..e-1 (--segment): each row through its layers on the card, only x<e> stored"""
        c = st["next"]
        e = min(L, c + SEG)
        guard("fwd", f"forward layers {c}-{e - 1}")
        ts, w0 = _clock(), time.time()
        lay = seg_layers(list(range(c, e)), e if e < L else None)
        w1 = time.time()
        src = X(c) if c else None
        dst = X(e, create=True)
        fins = {l: _FiniteRows(f"forward layer {l} row {{i}}: non-finite hidden states") for l in range(c, e)}

        def fwd(i, x):
            r = span()[0] + i
            with torch.no_grad():
                for l in range(c, e):
                    x = arch.run_layer(lay[l], l, x, ids[r:r + 1])
                    fins[l].add(i, x)
            return x

        r0, n = span()
        with torch.no_grad(), arch.ple_cache(range(c, e), ids[r0:r0 + n]):
            _run_rows(inputs(src, c), fwd, lambda i, y: dst.put(i, y), 1,
                      lambda: row_guard(f"forward layers {c}-{e - 1}"))
        for f in fins.values():
            f.check()
        w2 = time.time()
        dst.close()
        if src is not None:
            src.close()
        w3 = time.time()
        lay.clear()
        del src, dst
        free()
        done_step("fwd", ts, **_next_hout_step(
            HoutPhase.FWD, cur_next=c, gpar=st["gpar"], draw=st["draw"], chunk=st["chunk"],
            A=L, K=K, nchunks=nchunks, mtp=mtp, seg_end=e,
        ))
        log(f"hout: forward layers {c}-{e - 1}/{L} {st['secs']['fwd'][-1]:.0f}s (layer read {w1 - w0:.1f}s, rows "
            f"{w2 - w1:.1f}s, files closed {w3 - w2:.1f}s)")

    def seg_bwd() -> None:
        """backward of segment c..top (--segment): per row, the inputs of layers c+1..top recomputed from x<c> without
        gradients, then layers top..c each re-run with autograd from its input and backward from the gradient the layer
        above gave (in memory), exactly as one layer at a time would see them from the files; only x<c>'s gradient is
        stored. The layers' statistics are saved at the end of the segment (top first, as one layer at a time saves them)."""
        top = st["next"]
        c = top // SEG * SEG
        k = st["draw"]
        dtag = f" (label draw {k + 1}/{K})" if K > 1 else ""
        guard("bwd", f"backward layers {top}-{c}")
        ts, w0 = _clock(), time.time()
        lay = seg_layers(list(range(top, c - 1, -1)), c - 1 if c else None)
        caps = {l: _Capture(arch, lay[l], lay[l], prec, dev, f"layer {l}", sums=sums,
                            experts_hout=(experts != "off"),
                            skip_dense=_layer_skip_dense(arch, l, lay[l], wm_groups)) for l in range(top, c - 1, -1)}
        w1 = time.time()
        src = X(c) if c else None
        gin = G(st["gpar"])
        gout = G(1 - st["gpar"], create=True) if c else None
        fins = {l: _FiniteRows(f"backward layer {l} row {{i}}: non-finite input gradient") for l in range(c, top + 1)}

        n_seg = top - c + 1
        grad_win = _seg_grad_window(arch, n_seg, S, dev)
        sub_wins = [(w0_l, min(top + 1, w0_l + grad_win)) for w0_l in range(c, top + 1, grad_win)]

        def row(i, xg):
            x, g = xg
            r = span()[0] + i
            ckpts = [x]
            if len(sub_wins) > 1:
                x_run = x
                with torch.no_grad():
                    for w_lo, w_hi in sub_wins[:-1]:
                        for l in range(w_lo, w_hi):
                            x_run = arch.run_layer(lay[l], l, x_run, ids[r:r + 1]).contiguous()
                        ckpts.append(x_run)
                del x_run
            for w_idx in range(len(sub_wins) - 1, -1, -1):
                w_lo, w_hi = sub_wins[w_idx]
                x_cur = ckpts[w_idx]
                ckpts[w_idx] = None
                pairs = []
                for l in range(w_lo, w_hi):
                    xl = x_cur.detach().requires_grad_(True)
                    caps[l].set_row(i)
                    with torch.enable_grad():
                        y = arch.run_layer(lay[l], l, xl, ids[r:r + 1])
                    pairs.append((l, xl, y))
                    if l + 1 < w_hi:
                        x_cur = y.detach().contiguous()
                del x_cur
                while pairs:
                    l, xl, y = pairs.pop()
                    y.backward(g)
                    del y
                    g = xl.grad.contiguous()
                    fins[l].add(i, g)
                    caps[l].row_done(i)
                    del xl
            return g

        def done(i, g):
            if gout is not None:
                gout.put(i, g)

        r0, n = span()
        with arch.ple_cache(range(c, top + 1), ids[r0:r0 + n]):
            _run_rows(zip(inputs(src, c), gin.rows(dev)), row, done, 1, lambda: row_guard(f"backward layers {top}-{c}"))
        for f in fins.values():
            f.check()
        w2 = time.time()
        if gout is not None:
            gout.close()
        gin.close()
        if src is not None:
            src.close()
        w3 = time.time()
        p = None
        for l in range(top, c - 1, -1):   # one layer's sums at a time in host memory
            p = store(names[l], caps.pop(l).result(), k)
        w4 = time.time()
        lay.clear()
        del src, gin, gout
        free()
        nxt = _next_hout_step(
            HoutPhase.BWD, cur_next=top, gpar=st["gpar"], draw=k, chunk=st["chunk"],
            A=L, K=K, nchunks=nchunks, mtp=mtp, seg_start=c,
            ce_acc=st["ce_acc"], ce_mtp_acc=st["ce_mtp_acc"],
        )
        done_step("bwd", ts, **nxt)
        for l in range(top, c - 1, -1):
            drop_acc(names[l], k)
        if c and k == K - 1:
            (wdir / f"x{c:03d}.bin").unlink(missing_ok=True)
        log(f"hout: backward layers {top}-{c}{dtag} {st['secs']['bwd'][-1]:.0f}s (layer read {w1 - w0:.1f}s, rows "
            f"{w2 - w1:.1f}s, files closed {w3 - w2:.1f}s, statistics + saved {w4 - w3:.1f}s) -> {p}")

    if torch.device(dev).type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise HoutError("deterministic statistics need CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment before CUDA "
                        "starts (the CLI sets it; a caller that starts CUDA itself must set it first)")
    det = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(True)
    prec = _Ieee()
    reads = _LayerReads(arch)
    try:
        if (wm_groups is not None and experts == "off" and not mtp
                and st["phase"] == "fwd" and st["next"] == 0 and _all_dense_skipped(arch, wm_groups)):
            for l in range(L):
                empty_res = {"dense": {}}
                save(names[l], empty_res)
                if keep_draws:
                    for k in range(K):
                        save(_draw_name(names[l], k), empty_res)
            st["phase"] = HoutPhase.FINAL.value
            st["next"] = -1
            if K > 1:
                st["ce_draws"] = [0.0] * K
            _atomic_json(st_p, st)
            log(f"hout: width map leaves 0 two-sided dense linears with --experts off (no MTP); wrote empty layer statistics")
        while st["phase"] in ("fwd", "head", "mtp", "bwd"):   # row chunk by row chunk (one pass: one chunk)
            # 1. forward ---------------------------------------------------------------------------------------------------
            while st["phase"] == "fwd":
                if SEG > 1:
                    seg_fwd()
                    continue
                a = st["next"]                        # application (= layer without a loop)
                l = sched[a][0]
                tag = f"layer {l}" + (f" (application {a}/{A})" if looped else "")
                guard("fwd", f"forward {tag}")
                ts, w0 = _clock(), time.time()
                layer = reads.build(l, sched[a + 1][0] if a + 1 < A else None)
                _set_experts(arch, layer, experts)
                w1 = time.time()
                src = X(a) if a else None
                dst = X(a + 1, create=True)

                def fwd(i, x):
                    r = span()[0] + i
                    with torch.no_grad():
                        return arch.run_layer(layer, l, x, ids[r:r + 1], **app_kw(a))

                fin = _FiniteRows(f"forward {tag} row {{i}}: non-finite hidden states")

                def done(i, y):
                    fin.add(i, y)
                    dst.put(i, arch.history_out(y) if compact_history else y)

                r0, n = span()
                with torch.no_grad(), arch.ple_cache([l], ids[r0:r0 + n]):
                    _run_rows(inputs(src, a), fwd, done, row_threads, lambda: row_guard(f"forward {tag}"))
                fin.check()
                w2 = time.time()
                dst.close()
                if src is not None:
                    src.close()
                w3 = time.time()
                del layer, src, dst
                free()
                nxt = _next_hout_step(
                    HoutPhase.FWD, cur_next=a, gpar=st["gpar"], draw=st["draw"], chunk=st["chunk"],
                    A=A, K=K, nchunks=nchunks, mtp=mtp,
                )
                done_step("fwd", ts, **nxt)
                log(f"hout: forward {tag}/{L}{ctag()} {st['secs']['fwd'][-1]:.0f}s (layer read {w1 - w0:.1f}s, rows "
                    f"{w2 - w1:.1f}s, files closed {w3 - w2:.1f}s)")

            while st["phase"] in ("head", "mtp", "bwd"):     # one pass per label draw k = 0 .. K-1
                # 2. head (label draw k) -----------------------------------------------------------------------------------
                if st["phase"] == "head":
                    guard("head", "head gradient")
                    ts = _clock()
                    k = st["draw"]
                    dtag = f" (label draw {k + 1}/{K})" if K > 1 else ""
                    W = arch.head_weight().to(dev, arch.dtype)
                    src, g0 = X(A), G(0, create=True)
                    ce = st["ce_acc"][k] if st["chunk"] else 0.0   # the earlier chunks' sum: one sum in row order
                    r0 = span()[0]
                    fin_h = _FiniteRows("head row {i}: non-finite gradient at the head's input")
                    for i, x in enumerate(state_rows(A) if compact_history else src.rows(dev)):
                        row_guard("head gradient")
                        x = x.detach().requires_grad_(True)
                        with torch.enable_grad():
                            logits = arch.logits(arch.final(x), W)[0]       # [S, V] model dtype, as the HF head
                        grad, c = sampled_grad(logits, seed * SEED_MUL + row0 + r0 + i + k * LABEL_DRAW_ADD,
                                               None if posw is None else posw["sqrt"][r0 + i])
                        ce += c
                        logits.backward(grad)
                        fin_h.add(r0 + i, x.grad)
                        g0.put(i, x.grad)
                        del x, logits, grad
                    fin_h.check()
                    g0.close()
                    src.close()
                    del W, src, g0
                    free()
                    ce_upd = (dict(ce=ce / (N * S), ce_draws=st["ce_draws"][:k] + [ce / (N * S)]) if last_chunk() else
                              dict(ce_acc=st["ce_acc"][:k] + [ce] + st["ce_acc"][k + 1:]))
                    done_step("head", ts, **_next_hout_step(
                        HoutPhase.HEAD, cur_next=A, gpar=st["gpar"], draw=k, chunk=st["chunk"],
                        A=A, K=K, nchunks=nchunks, mtp=mtp,
                    ), **ce_upd)
                    if not mtp and k == K - 1:
                        (wdir / f"x{A:03d}.bin").unlink(missing_ok=True)
                    log(f"hout: head{dtag}{ctag()} {st['secs']['head'][-1]:.0f}s"
                        + (f", mean CE of the sampled labels {st['ce']:.4f}" if last_chunk() else ""))

                # 2b. MTP block: its own sampled-label Fisher (labels from its own softmax), gradient through the block only
                if st["phase"] == "mtp":
                    guard("mtp", "MTP statistics")
                    ts = _clock()
                    k = st["draw"]
                    dtag = f" (label draw {k + 1}/{K})" if K > 1 else ""
                    m = arch.build_mtp()
                    _set_experts(arch, arch.mtp_layer(m), experts)
                    cap = _Capture(arch, m, arch.mtp_layer(m), prec, dev, "MTP", init=carry_in("mtp.pt", k), sums=sums,
                                   experts_hout=(experts != "off"))
                    W = arch.head_weight().to(dev, arch.dtype)
                    src = X(A)
                    ce = st["ce_mtp_acc"][k] if st["chunk"] else 0.0
                    r0 = span()[0]
                    fin_m = _FiniteRows("MTP row {i}: non-finite gradient")
                    for i, h in enumerate(state_rows(A) if compact_history else src.rows(dev)):
                        row_guard("MTP statistics")
                        with torch.no_grad():
                            hf = arch.mtp_input(h)                           # the MTP's trunk input (no gradient)
                        hf.requires_grad_(True)
                        cap.set_row(i)
                        with torch.enable_grad():
                            logits = arch.logits(arch.run_mtp(m, hf, ids[r0 + i:r0 + i + 1]), W)[0]  # [S-1, V]: t -> t+2
                        grad, c = sampled_grad(logits, seed * SEED_MUL + row0 + r0 + i + MTP_SEED_ADD + k * LABEL_DRAW_ADD)
                        ce += c
                        logits.backward(grad)
                        fin_m.add(r0 + i, hf.grad)
                        cap.row_done(i)
                        del h, hf, logits, grad
                    fin_m.check()
                    p = store("mtp.pt", cap.result(), k) if last_chunk() else carry_out("mtp.pt", k, cap.state())
                    src.close()
                    del m, cap, W, src
                    free()
                    ce_upd = (dict(ce_mtp=ce / (N * (S - 1)), ce_mtp_draws=st["ce_mtp_draws"][:k] + [ce / (N * (S - 1))])
                              if last_chunk() else dict(ce_mtp_acc=st["ce_mtp_acc"][:k] + [ce] + st["ce_mtp_acc"][k + 1:]))
                    done_step("mtp", ts, **_next_hout_step(
                        HoutPhase.MTP, cur_next=A, gpar=st["gpar"], draw=k, chunk=st["chunk"],
                        A=A, K=K, nchunks=nchunks, mtp=mtp,
                    ), **ce_upd)
                    if last_chunk():
                        drop_acc("mtp.pt", k)
                    if k == K - 1:
                        (wdir / f"x{A:03d}.bin").unlink(missing_ok=True)
                    log(f"hout: MTP{dtag}{ctag()} {st['secs']['mtp'][-1]:.0f}s"
                        + (f", mean CE of its sampled labels {st['ce_mtp']:.4f}" if last_chunk() else "") + f" -> {p}")

                # 3. backward --------------------------------------------------------------------------------------------
                while st["phase"] == "bwd":
                    if SEG > 1:
                        seg_bwd()
                        continue
                    a = st["next"]                        # application (= layer without a loop)
                    l = sched[a][0]
                    lapps = [j for j, (m, _) in enumerate(sched) if m == l]
                    later = [j for j in lapps if j > a]   # l's applications the backward has done (looped)
                    first_app = a == lapps[0]             # the backward's last step of layer l: its file is written
                    ltag = f"layer {l}" + (f" (application {a}/{A})" if looped else "")
                    guard("bwd", f"backward {ltag}")
                    ts, w0 = _clock(), time.time()
                    k = st["draw"]
                    dtag = f" (label draw {k + 1}/{K})" if K > 1 else ""
                    layer = reads.build(l, sched[a - 1][0] if a else None)
                    _set_experts(arch, layer, experts)
                    init = loop_in(l, min(later)) if later else carry_in(names[l], k)
                    cap = _Capture(arch, layer, layer, prec, dev, f"layer {l}", init=init, sums=sums,
                                   experts_hout=(experts != "off"),
                                   skip_dense=_layer_skip_dense(arch, l, layer, wm_groups))
                    w1 = time.time()
                    src = X(a) if a else None
                    gin = G(st["gpar"])
                    gout = G(1 - st["gpar"], create=True) if a else None

                    def fwd(i, xd):
                        x, dn = xd
                        r = span()[0] + i
                        x = x.detach().requires_grad_(True)
                        cap.set_row(i)
                        with torch.enable_grad():
                            y = arch.run_layer(layer, l, x, ids[r:r + 1], **app_kw(a))
                        return [x, y, dn]

                    def back(i, r):
                        r[1].backward(r[2])
                        r[1] = r[2] = None          # the row's output and incoming gradient go with its graph

                    fin = _FiniteRows(f"backward {ltag} row {{i}}: non-finite input gradient")

                    def done(i, r):
                        x = r[0]
                        fin.add(i, x.grad)
                        if gout is not None:
                            gout.put(i, x.grad)
                        cap.row_done(i)
                        r.clear()

                    r0, n = span()
                    with arch.ple_cache([l], ids[r0:r0 + n]):
                        _run_rows(zip(inputs(src, a), gin.rows(dev)), fwd, done, row_threads,
                                  lambda: row_guard(f"backward {ltag}"), back=back)
                    fin.check()
                    w2 = time.time()
                    res = cap.result() if last_chunk() and first_app else cap.state()
                    w3 = time.time()
                    if gout is not None:
                        gout.close()
                    gin.close()
                    if src is not None:
                        src.close()
                    w4 = time.time()
                    del layer, cap, src, gin, gout
                    p = (store(names[l], res, k) if last_chunk() and first_app else
                         loop_out(l, a, res) if not first_app else carry_out(names[l], k, res))
                    w5 = time.time()
                    del res
                    free()
                    nxt = _next_hout_step(
                        HoutPhase.BWD, cur_next=a, gpar=st["gpar"], draw=k, chunk=st["chunk"],
                        A=A, K=K, nchunks=nchunks, mtp=mtp,
                        ce_acc=st["ce_acc"], ce_mtp_acc=st["ce_mtp_acc"],
                    )
                    tag, was_last = ctag(), last_chunk()
                    done_step("bwd", ts, **nxt)
                    if was_last and first_app:
                        drop_acc(names[l], k)
                    if later:   # the sums of l's later application are in this step's file now
                        loop_drop(l, min(later))
                    if a and k == K - 1:
                        (wdir / f"x{a:03d}.bin").unlink(missing_ok=True)
                    if nxt.get("phase") == "fwd":   # the next chunk starts: this chunk's gradients and the sums before it go
                        for f in ("g0.bin", "g1.bin"):
                            (gdir / f).unlink(missing_ok=True)
                        old = f"c{st['chunk'] - 2}_"
                        for n in [n for n in st["carry"] if n.startswith(old)]:
                            (work / "carry" / n).unlink(missing_ok=True)
                            st["carry"].pop(n)
                        _atomic_json(st_p, st)
                    log(f"hout: backward {ltag}{dtag}{tag} {st['secs']['bwd'][-1]:.0f}s (layer read {w1 - w0:.1f}s, "
                        f"rows {w2 - w1:.1f}s, statistics {w3 - w2:.1f}s, files closed {w4 - w3:.1f}s, saved "
                        f"{w5 - w4:.1f}s) -> {p}")

        # 4. manifest ----------------------------------------------------------------------------------------------------
        if st["phase"] == "final":
            # no re-hash here (it read ~118 GB per Flash-Next block on the hard disk with the card held idle, ~20 min):
            # every file's sha256 was taken right after it was written (save()), and every reader checks it again
            # (fitq.convert.sources HoutSource per file read; merge() per block file) before using a byte of it
            files = {}
            for n in all_files:
                p = out / n
                if not p.exists() or n not in st["files"]:
                    raise HoutError(f"{p}: statistics file missing")
                files[n] = st["files"][n]
            man = dict(builder=BUILDER, version=VERSION, model=sig["model"], text=sig["text"], rows=N, seq_len=S,
                       seed=seed, rows_sha256=rows_sha, files=files, commit=commit, row0=row0,
                       commits=sorted({j["commit"] for j in st["jobs"]}), seconds=st["secs"],
                       jobs=st["jobs"], code_sha256=sig["code_sha256"], ce_sampled=st["ce"], ce_sampled_mtp=st["ce_mtp"],
                       labels={"trunk": f"row r: torch.multinomial over the head's softmax [S, V], generator seed "
                                        f"seed * {SEED_MUL} + r",
                               "mtp": (f"row r: torch.multinomial over the MTP's own softmax [S-1, V], generator seed "
                                       f"seed * {SEED_MUL} + r + {MTP_SEED_ADD}") if mtp else None},
                       arithmetic="model in its dtype; every fp32 matmul / convolution IEEE (no TF32): dense and "
                                  "expert sums IEEE fp32; deterministic algorithms",
                       signature=sig)
            if posw is not None:
                man["position_weights"] = sig["position_weights"]
            if wm_sha is not None:
                man["width_map_sha256"] = wm_sha
                man["arithmetic"] += "; plain/exact dense linears skipped per --width-map"
            if arith:
                man["arith"] = arith
                if "experts" in arith:
                    if arith["experts"] == "off":
                        man["arithmetic"] += "; routed experts output statistics omitted (--experts off; dense layers only)"
                    else:
                        man["arithmetic"] += ("; routed experts as ONE grouped computation (experts_grouped_forward: "
                                              "grouped GEMMs, " + ("a token's expert outputs added in the model dtype in "
                                              "the loop's order)" if arith["experts"] == "grouped_seq" else
                                              "a token's expert outputs summed in fp32)"))
                if "sums" in arith:
                    man["arithmetic"] += (f"; statistics' products and sums on the tensor cores ({arith['sums']}: bf16 "
                                          f"GEMMs with fp32 accumulation, _gram_add)")
                fast = {k: v for k, v in arith.items() if k not in ("experts", "sums")}
                if fast:
                    man["arithmetic"] += f"; fast DeltaNet kernels {fast}"
            if K > 1:
                d0 = (f"; draws k = 0..{K - 1}: + k * {LABEL_DRAW_ADD} (draw 0 = the single-draw labels); every "
                      f"statistic is the mean over the {K} draws")
                man.update(labels_k=K, ce_sampled=sum(st["ce_draws"]) / K, ce_sampled_draws=st["ce_draws"],
                           ce_sampled_mtp=sum(st["ce_mtp_draws"]) / K if mtp else None,
                           ce_sampled_mtp_draws=st["ce_mtp_draws"] if mtp else None,
                           labels={kk: v + d0 if v else v for kk, v in man["labels"].items()},
                           arithmetic=man["arithmetic"] + f"; mean over {K} label draws: the per-draw fp32 sums added "
                                                          f"in draw order in fp32, divided by {K} (gsum / n / ntok: "
                                                          f"equal in every draw)")
            if nchunks > 1:
                man["row_chunk"] = C   # how it ran (not part of the result: the files equal one pass's)
            if SEG > 1:
                man["segment"] = SEG   # how it ran (not part of the result: the files equal one layer at a time)
            _atomic_json(man_p, man)
            # Verify manifest written and every declared file exists before touching any work files
            if not man_p.is_file() or any(not (out / n).is_file() for n in all_files):
                raise HoutError(f"{out}: post-write manifest verification failed; work dir {work} retained")
            if keep_work:
                log(f"hout: done -> {man_p} (work dir {work} kept via --keep-work)")
            else:
                for f in [f"x{k:03d}.bin" for k in range(A + 1)]:
                    (wdir / f).unlink(missing_ok=True)
                for f in ("g0.bin", "g1.bin"):
                    (gdir / f).unlink(missing_ok=True)
                for f in ["state.json"] + [p.name for p in work.glob("acc*")]:
                    (work / f).unlink(missing_ok=True)
                for sub in ("carry", "loop"):
                    if (work / sub).exists():
                        for p in (work / sub).iterdir():
                            p.unlink()
                        (work / sub).rmdir()
                for d in (gdir, wdir, work):
                    if d.exists() and not any(d.iterdir()):
                        d.rmdir()
                log(f"hout: done -> {man_p}")
    finally:
        reads.close()
        prec.restore()
        torch.use_deterministic_algorithms(det[0], warn_only=det[1])
    return out


def _check_blocks(parts: list, mans: list, ids: torch.Tensor, text: dict, seed: int, labels: int) -> None:
    """the finished blocks tile the rows 0..N-1 of `ids` in order, with one model / seed / label rule / file list"""
    N, S = ids.shape
    r0 = 0
    for p, m in zip(parts, mans):
        if m.get("row0", 0) != r0 or m["seq_len"] != S or m["seed"] != seed or m["builder"] != BUILDER \
                or m["version"] != VERSION or pathfree(m["model"]) != pathfree(mans[0]["model"]) \
                or m.get("labels_k", 1) != labels:
            raise HoutError(f"{p}: block starts at row {m.get('row0', 0)} (expected {r0}) or differs in seq_len / seed / "
                            f"builder / model from the first block, or was built with {m.get('labels_k', 1)} label "
                            f"draws ({labels} expected)")
        if m["rows_sha256"] != ids_sha256(ids[r0:r0 + m["rows"]]):
            raise HoutError(f"{p}: its rows are not rows {r0}..{r0 + m['rows'] - 1} of the text")
        if sorted(m["files"]) != sorted(mans[0]["files"]):
            raise HoutError(f"{p}: other statistics files than the first block")
        if m.get("arith") != mans[0].get("arith"):
            raise HoutError(f"{p}: arithmetic {m.get('arith')!r} differs from the first block's {mans[0].get('arith')!r} "
                            f"(--experts / DeltaNet kernels: every block of a build the same)")
        if m.get("position_weights") != mans[0].get("position_weights"):
            raise HoutError(f"{p}: position weights {m.get('position_weights')!r} differ from the first block's "
                            f"{mans[0].get('position_weights')!r} (every block of a build takes the same weights file)")
        if m.get("width_map_sha256") != mans[0].get("width_map_sha256"):
            raise HoutError(f"{p}: width_map_sha256 {m.get('width_map_sha256')!r} differs from the first block's "
                            f"{mans[0].get('width_map_sha256')!r}")
        r0 += m["rows"]
    if r0 != N:
        raise HoutError(f"blocks cover rows 0..{r0 - 1}, the text has {N}")
    if text.get("rows") != N or text.get("base_ids_sha256", ids_sha256(ids)) != ids_sha256(ids):
        raise HoutError(f"text dict {text!r} does not describe the {N} rows passed in")


def _load_verified_torch(fp: Path, expected_sha: str) -> dict:
    """Read a statistics shard ONCE into memory, verify its SHA-256, and deserialize via ``io.BytesIO``."""
    import io
    raw = fp.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise HoutError(f"{fp}: sha256 differs from its manifest")
    return torch.load(io.BytesIO(raw), map_location="cpu")


def _sum_file(n: str, parts: list, shas: list) -> dict:
    """statistics file n summed over the blocks in block order (dense / expert sums fp32, gsum fp64, counts integer);
    every block file is verified against its sha256 in a single disk read"""
    acc = None
    for p, sha in zip(parts, shas):
        fp = Path(p) / n
        d = _load_verified_torch(fp, sha)
        if acc is None:
            acc = d
            continue
        for k, v in d["dense"].items():
            acc["dense"][k] = acc["dense"][k] + v
        if "experts" in d:
            ea, eb = acc["experts"], d["experts"]
            for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
                ea[k] = ea[k] + eb[k]
            ea["ntok"] += eb["ntok"]
    return acc


def _save_merged(out: Path, n: str, acc: dict) -> str:
    tmp = out / (n + ".tmp")
    h = hashlib.sha256()

    class _HashWriter:
        def __init__(self, fh):
            self._f = fh
        def write(self, b):
            h.update(b)
            return self._f.write(b)
        def flush(self):
            return self._f.flush()
        def tell(self):
            return self._f.tell()

    with open(tmp, "wb") as fh:
        torch.save(acc, _HashWriter(fh))
    sha = h.hexdigest()
    os.replace(tmp, out / n)
    return sha


def _merge_one(job: tuple) -> tuple:
    """one statistics file summed over the blocks and saved (a merge worker process: spawned, its own torch)"""
    out, n, parts, shas, threads = job
    torch.set_num_threads(threads)
    return n, _save_merged(Path(out), n, _sum_file(n, parts, shas))


def _merge_files(out: Path, jobs: list, procs: int, done) -> None:
    """jobs [(name, block dirs, block sha256s)]: each file summed (_sum_file) and saved (_save_merged), done(name,
    sha256) called in this process as each file lands. procs > 1: that many spawned processes, one file each at a time
    (a file's bytes are a function of its own blocks only, so they are the same as the serial loop's; the host holds
    ~2 x one file per process, Flash-Next ~5 GB)."""
    if procs <= 1 or len(jobs) <= 1:
        for n, parts, shas in jobs:
            done(n, _save_merged(out, n, _sum_file(n, parts, shas)))
        return
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    threads = max(1, torch.get_num_threads() // procs)
    with ProcessPoolExecutor(min(procs, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_merge_one, (str(out), n, [str(p) for p in parts], list(shas), threads))
                for n, parts, shas in jobs]
        try:
            for f in as_completed(futs):
                done(*f.result())
        except BaseException:
            for f in futs:
                f.cancel()
            raise


def _merged_manifest(out: Path, mans: list, files: dict, ids: torch.Tensor, text: dict, seed: int, labels: int) -> None:
    N, S = ids.shape
    sig = {k: mans[0]["signature"][k] for k in ("builder", "version", "model", "seq_len", "seed")}
    sig.update(text=dict(text), rows=N, rows_sha256=ids_sha256(ids))
    man = dict(builder=BUILDER, version=VERSION, model=mans[0]["model"], text=dict(text), rows=N, seq_len=S, seed=seed,
               rows_sha256=ids_sha256(ids), files=files, row0=0,
               blocks=[{"row0": m.get("row0", 0), "rows": m["rows"], "files": m["files"], "commit": m["commit"],
                        "seconds": m["seconds"]} for m in mans],
               labels=mans[0]["labels"], arithmetic=mans[0]["arithmetic"] + "; blocks summed in order (merge)",
               code_sha256=mans[0]["code_sha256"], signature=sig)
    if labels > 1:
        sig["labels_k"] = man["labels_k"] = labels
    if mans[0].get("position_weights") is not None:   # unweighted blocks: no key (as before)
        sig["position_weights"] = man["position_weights"] = mans[0]["position_weights"]
    if mans[0].get("arith"):                          # today's arithmetic: no key (as before)
        sig["arith"] = man["arith"] = mans[0]["arith"]
    if mans[0].get("width_map_sha256") is not None:
        sig["width_map_sha256"] = man["width_map_sha256"] = mans[0]["width_map_sha256"]
    _atomic_json(out / "manifest.json", man)


def merge(parts: list, out_dir, ids: torch.Tensor, text: dict, seed: int = 0, log=print, labels: int = 1,
          procs: int = 1) -> Path:
    """Output statistics of all rows from K finished row-block builds (build(..., row0=...) on row blocks that tile
    0..rows-1 in order; one block per card): every statistic is the sum of the blocks' statistics in block order
    (dense / expert sums fp32, gsum fp64, counts integer). The result is a function of the blocks, so it is the same
    whichever cards built them; one card building the same blocks gives the same bits (one build over all rows sums in
    another order: the block split is part of what the manifest records: `blocks`, one entry per block). ids / text:
    the whole rows, as for build(); labels: the label draws every block must have been built with (each block holds
    its draw mean); procs: files merged at once in that many processes (_merge_files; the same bytes for any value)."""
    out = Path(out_dir)
    ids = ids.cpu().contiguous()
    N = ids.shape[0]
    mans = []
    for p in parts:
        mp = Path(p) / "manifest.json"
        if not mp.exists():
            raise HoutError(f"{p}: not a finished statistics build (no manifest.json)")
        mans.append(json.loads(mp.read_text()))
    _check_blocks(parts, mans, ids, text, seed, labels)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    _merge_files(out, [(n, parts, [m["files"][n] for m in mans]) for n in sorted(mans[0]["files"])], procs,
                 lambda n, sha: files.__setitem__(n, sha))
    files = {n: files[n] for n in sorted(files)}
    _merged_manifest(out, mans, files, ids, text, seed, labels)
    log(f"hout: merged {len(parts)} row blocks ({N} rows) -> {out}")
    return out


STUB_TAG = b'{"consumed_by": "fitq.convert.hout merge-follow"'


def _block_files(p: Path, work: Path) -> dict:
    """name -> sha256 of a row block's finished statistics files: its manifest once the block is done, before that its
    work state (a file enters the state only after its step is recorded, so it is complete)"""
    for f, key in ((p / "manifest.json", None), (work / "state.json", "files")):
        if f.exists():
            try:
                d = json.loads(f.read_text())
            except json.JSONDecodeError:   # written atomically; a reader racing a rename retries next round
                return {}
            return dict(d["files"]) if key is None else dict(d.get(key, {}))
    return {}


def _is_stub(fp: Path) -> bool:
    if not fp.exists() or fp.stat().st_size > 4096:
        return False
    with open(fp, "rb") as f:
        return f.read(len(STUB_TAG)) == STUB_TAG


def merge_follow(parts: list, out_dir, ids: torch.Tensor, text: dict, seed: int = 0, log=print, labels: int = 1,
                 works: list | None = None, consume: bool = False, poll_sec: float = 60.0,
                 budget_min: float | None = None, stop_file=None, procs: int = 1) -> Path:
    """merge() while the row blocks are still being built (a wide build on many cards without N full statistics sets
    on the disk at once): every statistics file is summed (merge()'s arithmetic, block order) as soon as EVERY block
    has recorded it (the backward writes layer L-1 first), written to out_dir, and with `consume` each block's copy is
    then replaced by a small stub (the block's own build only checks that its files exist), so the disk holds the
    merged set plus the files in flight. The manifest (identical to merge()'s) is written once every block has
    finished and passes merge()'s checks; until then out_dir has no manifest and the converter refuses it.
    Resumable: out_dir/follow.json records the merged files and the block sha256 used; rerun the same call.
    works: the blocks' work dirs (default <block>/work). Budget (budget_min, wall clock) / stop_file: return early
    (Budget raised / None returned); the merged files so far stay. procs: as merge() (the files ready in one round)."""
    out = Path(out_dir)
    parts = [Path(p) for p in parts]
    works = [Path(w) for w in works] if works else [p / "work" for p in parts]
    if len(works) != len(parts):
        raise HoutError(f"{len(works)} block work dirs for {len(parts)} blocks")
    ids = ids.cpu().contiguous()
    out.mkdir(parents=True, exist_ok=True)
    fp_ = out / "follow.json"
    fol = json.loads(fp_.read_text()) if fp_.exists() else {"merged": {}, "used": {}}
    t0 = time.time()

    verified_now: set[tuple[Path, str]] = set()

    def stub_done():
        if not consume:
            return
        for n, shas in fol["used"].items():
            for p, sha in zip(parts, shas):
                f = p / n
                if f.exists() and not _is_stub(f):
                    if (f, sha) not in verified_now and file_sha256(f) != sha:
                        raise HoutError(f"{f}: changed after it was merged (sha256 differs from follow.json)")
                    tmp = f.with_name(f.name + ".stub.tmp")
                    tmp.write_bytes(STUB_TAG + b', "sha256": "' + sha.encode() + b'", "merged_into": "'
                                    + str(out.name).encode() + b'"}')
                    os.replace(tmp, f)

    stub_done()   # a job stopped between follow.json and the stubs
    while True:
        have = [_block_files(p, w) for p, w in zip(parts, works)]
        ready = sorted(set.intersection(*[set(h) for h in have]) - set(fol["merged"]), reverse=True) if have else []
        def landed(n, sha):
            fol["merged"][n] = sha
            fol["used"][n] = shas_of[n]
            for p, psha in zip(parts, shas_of[n]):
                verified_now.add((p / n, psha))
            _atomic_json(fp_, fol)
            stub_done()
            log(f"hout follow: {n} merged from {len(parts)} blocks")

        shas_of = {n: [h[n] for h in have] for n in ready}
        _merge_files(out, [(n, parts, shas_of[n]) for n in ready], procs, landed)
        mans = [json.loads((p / "manifest.json").read_text()) if (p / "manifest.json").exists() else None
                for p in parts]
        if all(m is not None for m in mans):
            _check_blocks(parts, mans, ids, text, seed, labels)
            missing = sorted(set(mans[0]["files"]) - set(fol["merged"]))
            if missing:
                continue   # recorded in the manifests since the last round: merge them first
            for n in mans[0]["files"]:
                if fol["used"][n] != [m["files"][n] for m in mans]:
                    raise HoutError(f"{n}: merged from block files whose sha256 differ from the blocks' manifests")
            files = {n: fol["merged"][n] for n in sorted(mans[0]["files"])}
            _merged_manifest(out, mans, files, ids, text, seed, labels)
            log(f"hout follow: merged {len(parts)} row blocks ({ids.shape[0]} rows) -> {out}")
            return out
        if stop_file is not None and Path(stop_file).exists():
            log(f"hout follow: stop file {stop_file}: {len(fol['merged'])} files merged so far")
            return None
        if budget_min is not None and (time.time() - t0) / 60 + poll_sec / 60 > budget_min:
            raise Budget(f"hout follow: budget reached, {len(fol['merged'])} files merged so far")
        time.sleep(poll_sec)


# ----------------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------------
def text_rows(text_dir, legacy, model_dir, rows: int | None, sampletext_root, row_len: int | None = None
              ) -> tuple[torch.Tensor, dict]:
    """The first `rows` rows of a sampletext text dir (accepted by corpus-builder's checker) or of a bare legacy token file
    (reference runs), read by fitq.convert.sources.load_text, and the text dict exactly as convert.py builds it (so convert
    --hout accepts the result). row_len: the plan's row length; a text with other rows is refused."""
    from fitq.convert.sources import load_text
    ids, text = load_text(None if text_dir is None else str(text_dir), None if legacy is None else str(legacy),
                          str(model_dir), None if sampletext_root is None else Path(sampletext_root), row_len=row_len)
    n = ids.shape[0] if rows is None else rows
    if not 1 <= n <= ids.shape[0]:
        raise HoutError(f"{text_dir or legacy}: --rows {n}, the text has {ids.shape[0]} rows")
    base = ids[:n].contiguous()
    return base, {"text_id": text.get("text_id"), "ids_sha256": text["ids_sha256"], "rows": n,
                  "base_ids_sha256": ids_sha256(base)}


def _mem_available() -> int | None:
    """MemAvailable of /proc/meminfo in bytes (None elsewhere)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _is_looped(arch) -> bool:
    L = arch.n_layers
    sched = list(getattr(arch, "schedule", None) or [(j, 0) for j in range(L)])
    return [j for j, _ in sched] != list(range(L))


def _has_history(arch) -> bool:
    return all(callable(getattr(arch, fn, None)) for fn in ("history_refs", "history_pack", "history_out"))


def chunk_plan(a, arch, n_rows: int, seq_len: int, log=print) -> tuple[int | None, Path | None]:
    """(rows per chunk, chunk work dir) of the CLI's --row-chunk / --chunk-mem-gib / --chunk-dir: a chunk's work files
    are its rows' hidden states at every layer boundary (L + 1) and two gradient files, rows x S x W x itemsize each;
    'auto' takes as many rows as fit in the portable memory budget (default a quarter of MemAvailable, capped to
    3/4 of /dev/shm free space when /dev/shm is used), falling back gracefully to one pass ('off') if /proc/meminfo
    is unavailable, 1 row does not fit, the model is looped, or an explicit --segment > 1 was requested. 'off' -> (None, None)."""
    if a.row_chunk == "off":
        return None, None
    seg_raw = str(getattr(a, "segment", "1"))
    if a.row_chunk == "auto":
        if _is_looped(arch):
            log("hout: looped model architecture: --row-chunk auto falling back to one pass (off)")
            return None, None
        if seg_raw != "auto":
            try:
                if int(seg_raw) > 1:
                    log(f"hout: --segment {seg_raw} requested: --row-chunk auto falling back to one pass (off)")
                    return None, None
            except ValueError:
                pass
    item = torch.empty((), dtype=arch.dtype).element_size()
    if _has_history(arch):
        per_row = (arch.n_layers * arch.D + 2 * arch.W) * seq_len * item
    else:
        per_row = (arch.n_layers + 3) * seq_len * arch.W * item
    if a.row_chunk == "auto":
        avail = _mem_available()
        mem_div = max(1, int(getattr(a, "mem_divisor", 1) or 1))
        if a.chunk_mem_gib is not None:
            budget = (a.chunk_mem_gib * 2 ** 30) / mem_div
        elif avail:
            budget = (avail // 4) // mem_div
            if a.chunk_dir is None and Path("/dev/shm").is_dir():
                try:
                    shm_free = shutil.disk_usage("/dev/shm").free
                    budget = min(budget, ((shm_free * 3) // 4) // mem_div)
                except OSError:
                    pass
        else:
            budget = None
        if budget is None:
            log("hout: no memory figure (no /proc/meminfo, no --chunk-mem-gib): one pass, work files in --work")
            return None, None
        rows = int(budget // per_row)
        if rows < 1:
            if a.chunk_mem_gib is None:
                log(f"hout: available chunk budget {budget / 2 ** 30:.2f} GiB holds < 1 row "
                    f"({per_row / 2 ** 30:.2f} GiB/row): falling back to one pass, work files in --work")
                return None, None
            raise HoutError(f"--chunk-mem-gib {a.chunk_mem_gib:.2f} GiB holds no row "
                            f"({per_row / 2 ** 30:.2f} GiB per row); give --row-chunk off or more memory")
    else:
        rows = int(a.row_chunk)
        if rows < 1:
            raise HoutError(f"--row-chunk {a.row_chunk}: a number >= 1, 'auto' or 'off'")
    rows = min(rows, n_rows)
    if a.chunk_dir is not None:
        cdir = Path(a.chunk_dir)
    elif Path("/dev/shm").is_dir():
        wk = Path(a.work) if a.work is not None else Path(a.out) / "work"
        cdir = Path("/dev/shm") / f"hout-{hashlib.sha256(str(wk.resolve()).encode()).hexdigest()[:12]}"
    else:
        cdir = None
    log(f"hout: row chunks of {rows} of {n_rows} rows ({-(-n_rows // rows)} chunks), {rows * per_row / 2 ** 30:.1f} GiB "
        f"of work files per chunk in {cdir or 'the work dir'}")
    return rows, cdir


def segment_plan(a, arch, chunk_rows: int | None, n_rows: int, log=print) -> int:
    """Resolve --segment (positive int or 'auto'). When 'auto': returns 1 if row-chunking is active, the model is
    looped, or no CUDA device is used; otherwise sizes N portably from torch.cuda.mem_get_info() with a conservative
    safety margin (at most 70% of free VRAM, 2.5x single-layer parameter bytes per segment layer)."""
    raw = str(getattr(a, "segment", "1"))
    if raw != "auto":
        try:
            seg = int(raw)
        except ValueError:
            raise HoutError(f"--segment {raw!r}: expected an integer >= 1 or 'auto'") from None
        if seg < 1:
            raise HoutError(f"--segment {seg}: must be >= 1")
        return seg
    chunk_active = chunk_rows is not None and chunk_rows < n_rows
    if chunk_active:
        log("hout: --segment auto -> 1 (row-chunking is active)")
        return 1
    if _is_looped(arch) or _has_history(arch):
        log("hout: --segment auto -> 1 (looped / history-carried architecture)")
        return 1
    if getattr(arch, "offload_experts", "auto") == "always":
        log("hout: --segment auto -> 1 (--offload-experts always)")
        return 1
    dev = torch.device(arch.dev)
    if dev.type != "cuda" or not torch.cuda.is_available():
        log("hout: --segment auto -> 1 (non-CUDA device)")
        return 1
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    item = torch.empty((), dtype=arch.dtype).element_size()
    st_obj = getattr(arch, "st", None)
    layer_bytes = 0
    if hasattr(arch, "ck") and hasattr(arch, "layer_names"):
        try:
            for l in range(int(arch.n_layers)):
                lb = 0
                for k in arch.layer_names(l):
                    if st_obj is not None and hasattr(st_obj, "host_side") and st_obj.host_side(k):
                        continue
                    info = arch.ck.info(k)
                    sh = info.get("shape")
                    if sh:
                        lb += int(math.prod(int(x) for x in sh)) * item
                    else:
                        offs = info.get("data_offsets")
                        if isinstance(offs, (list, tuple)) and len(offs) == 2:
                            lb += max(0, int(offs[1]) - int(offs[0]))
                if lb > layer_bytes:
                    layer_bytes = lb
        except Exception:
            layer_bytes = 0
    if layer_bytes <= 0:
        layer_bytes = max(1, int(arch.D) * int(arch.D) * 12 * item)
    per_layer_est = max(1, int(layer_bytes * 2.5))
    usable = int(free_bytes * 0.70)
    seg = max(1, min(int(arch.n_layers), usable // per_layer_est))
    log(f"hout: --segment auto -> {seg} layers (free VRAM {free_bytes / 2 ** 30:.1f} GiB, "
        f"est {per_layer_est / 2 ** 30:.2f} GiB/layer)")
    return seg



def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--model-settings", default=None, help="the model's settings file (default: matched by model_type)")
    p.add_argument("--text", default=None, help="sampletext text dir (tokens.pt + manifest.json)")
    p.add_argument("--text-legacy", default=None, help="REFERENCE: bare int64 [rows, S] token file (as convert.py)")
    p.add_argument("--sampletext-root", default=None,
                   help="directory that contains corpus-builder's `sampletext` package (default: site config "
                        "roots.sampletext_pkg)")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=None, help="first N rows of the text (default all)")
    p.add_argument("--row-len", type=int, default=None,
                   help="the plan's calibration row length (tokens): a text whose rows have another length is refused")
    p.add_argument("--seed", type=int, default=0, help="label sampling seed")
    p.add_argument("--hout-labels", type=int, default=1,
                   help="K label draws per position, the statistics averaged over them (default 1)")
    p.add_argument("--work", default=None,
                   help="work dir (default OUT/work): the state, the K-draw accumulators (acc<k>_*: a whole statistics "
                        "set per draw, tens of GB for Flash-Next), the carried sums of row chunks, and, without row "
                        "chunks, every hidden-state and gradient file; keep it on a disk, not in /dev/shm")
    p.add_argument("--max-minutes", type=float, default=45.0,
                   help="job budget in minutes; 0 = unlimited; exit 3 at budget (resume)")
    p.add_argument("--mem-divisor", type=int, default=1,
                   help="divide auto row-chunk MemAvailable / /dev/shm budget by N (for N concurrent multi-GPU shards)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--row-threads", type=int, default=1,
                   help="processor threads issuing a layer step's rows (1 = serial; n > 1: n rows in flight, their "
                        "backwards one at a time in row order); the statistics are bit-identical for every value")
    p.add_argument("--row-chunk", default="auto",
                   help="rows per chunk (the build runs forward / head / MTP / backward chunk by chunk, the sums carried "
                        "over in row order: the same files, bit for bit); 'auto' (default) = as many rows as fit in "
                        "--chunk-mem-gib (or 1/4 MemAvailable, falling back cleanly to 'off' if unavailable); "
                        "'off' = one pass over all rows with the work files in --work")
    p.add_argument("--chunk-mem-gib", type=float, default=None,
                   help="host memory for one chunk's hidden states and gradients (default: a quarter of the memory "
                        "available at the start, capped to /dev/shm free space when /dev/shm is used)")
    p.add_argument("--chunk-dir", default=None,
                   help="where a chunk's hidden-state and gradient files go (default /dev/shm/hout-<work dir id>: host "
                        "memory, at most --chunk-mem-gib); the state, the K-draw accumulators and the carried sums stay "
                        "in --work")
    p.add_argument("--experts", choices=("off", "on", "loop", "grouped_seq"), default="off",
                   help="routed-expert H_out: off (default, skips routed-expert H_out; dense / attention / shared "
                        "H_out unchanged); on / loop = compute routed-expert H_out in loop order; grouped_seq = "
                        "grouped computation with loop summation order. Recorded in `arith`")
    p.add_argument("--segment", default="1",
                   help="layers per step (build segment): positive integer N or 'auto'. With 'auto' and --row-chunk off, "
                        "sizes N portably from torch.cuda.mem_get_info() with conservative VRAM headroom (stays 1 when "
                        "row-chunking is active). One pass (no --row-chunk), --row-threads 1")
    p.add_argument("--keep-draws", action="store_true",
                   help="--hout-labels K > 1: also keep each label draw's own statistics as layer<L>.d<k>.pt / mtp.d<k>.pt "
                        "(K x the output size: listed in the manifest, merged and read like the others; the "
                        "layer<L>.pt files stay the mean over the draws, bit for bit what the build without this switch "
                        "writes). Noise of the statistics measured on the text itself; consumers read the layer files only")
    p.add_argument("--keep-work", action="store_true",
                   help="retain temporary work files/directories after verified completion (default: clean up transient "
                        "work files after manifest verification succeeds; with --merge --follow, disables default "
                        "block-file stubbing unless --consume is also passed). Work is NEVER deleted on budget exit 3 or error")
    p.add_argument("--grad-dir", default=None,
                   help="optional directory override for the two gradient files g0.bin / g1.bin (default: the chunk dir "
                        "when row-chunking is active, else --work)")
    p.add_argument("--sums", choices=SUM_MODES, default="ieee",
                   help="the statistics' products and sums: ieee = fp32 IEEE SGEMMs (today's statistics); bf16 = "
                        "tensor-core bf16 GEMMs with fp32 accumulation (exact products for bf16 operands: every dense "
                        "sum; fp32 operands rounded to bf16); split = the same with fp32 operands as hi + lo bf16 parts. "
                        "Recorded in the manifest's `arith`")
    p.add_argument("--block", default=None, help="K/N: build only row block K of N (0-based; one per card), into --out; "
                                                 "then --merge the N block dirs")
    p.add_argument("--row-range", default=None, help="r0:r1: build only half-open row slice [r0, r1) (0-based), into --out; "
                                                     "then --merge the slice dirs")
    p.add_argument("--merge", nargs="+", default=None, help="block dirs (in block order) to sum into --out")
    p.add_argument("--follow", action="store_true",
                   help="with --merge: merge while the blocks are still building (merge_follow; exit 3 at "
                        "--max-minutes, rerun)")
    p.add_argument("--consume", action="store_true", default=None,
                   help="with --follow: replace each block's copy of a merged file by a small stub once verified "
                        "(default: enabled unless --keep-work is given)")
    p.add_argument("--block-work", nargs="+", default=None, help="with --follow: the blocks' work dirs (default "
                                                                  "<block>/work)")
    p.add_argument("--merge-procs", type=int, default=4,
                   help="with --merge: statistics files merged at once, one spawned process each (default: 4; "
                        "byte-identical output for any value; 1 = serial)")
    p.add_argument("--poll-sec", type=float, default=60.0)
    p.add_argument("--width-map", default=None,
                   help="optional qf-widthmap/1 JSON file: skip dense H_out capture for linears assigned plain8/plain6/exact")
    p.add_argument("--stop-file", default=None, help="with --follow: stop (exit 0, resumable) when this file exists")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"],
                   help="within-layer MoE expert CPU offload: auto (default) | always | never")
    p.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N",
                   help="experts per GPU transfer chunk when --offload-experts is active (default: auto <= 4 GiB/chunk)")
    a = p.parse_args(argv)
    if a.offload_expert_chunk is not None and a.offload_expert_chunk < 1:
        p.error(f"--offload-expert-chunk {a.offload_expert_chunk}: must be >= 1")
    if a.experts == "on":
        a.experts = "loop"
    if a.hout_labels < 1:
        p.error(f"--hout-labels {a.hout_labels}: must be >= 1")
    t0 = _clock()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # before CUDA starts: deterministic cuBLAS
    torch.set_num_threads(a.threads)

    def log(m):
        print(f"[{_clock() - t0:7.1f}s] {m}", flush=True)

    from fitq.convert.arch import load_arch
    from fitq.convert.runtime.version import sampletext_root
    a.sampletext_root = sampletext_root(a.sampletext_root)   # given, else deployed / installed fitq.text package
    if a.sampletext_root is None and a.text is not None:
        from fitq.site import SiteError, value
        try:
            a.sampletext_root = value("roots", "sampletext_pkg")
        except SiteError:
            a.sampletext_root = None
    ids, text = text_rows(a.text, a.text_legacy, a.model, a.rows, a.sampletext_root, a.row_len)

    max_min = None if (a.max_minutes is None or a.max_minutes <= 0) else a.max_minutes
    if a.merge and a.follow:
        consume = bool(a.consume) if a.consume is not None else (not a.keep_work)
        try:
            merge_follow([Path(x) for x in a.merge], a.out, ids, text, a.seed, log, labels=a.hout_labels,
                         works=a.block_work, consume=consume, poll_sec=a.poll_sec, budget_min=max_min,
                         stop_file=a.stop_file, procs=a.merge_procs)
        except Budget as e:
            log(str(e))
            return 3
        return 0   # finished, or stopped by the stop file (no manifest yet: rerun)
    if a.follow or a.consume or a.block_work:
        p.error("--follow / --consume / --block-work need --merge")
    if a.merge:
        merge([Path(x) for x in a.merge], a.out, ids, text, a.seed, log, labels=a.hout_labels, procs=a.merge_procs)
        return 0
    row0 = 0
    if a.block and a.row_range:
        raise HoutError("--block and --row-range are exclusive")
    if a.block:
        k, nb = (int(x) for x in a.block.split("/"))
        if not 0 <= k < nb <= ids.shape[0]:
            raise HoutError(f"--block {a.block}: K must be in 0..N-1 and N <= {ids.shape[0]} rows")
        row0, r1 = k * ids.shape[0] // nb, (k + 1) * ids.shape[0] // nb
        ids = ids[row0:r1].contiguous()
        text = dict(text, rows=int(ids.shape[0]), base_ids_sha256=ids_sha256(ids))
    elif a.row_range:
        parts = str(a.row_range).split(":")
        if len(parts) != 2:
            raise HoutError(f"--row-range {a.row_range!r}: expected r0:r1 (half-open 0-based row slice)")
        try:
            r0, r1 = int(parts[0]), int(parts[1])
        except ValueError:
            raise HoutError(f"--row-range {a.row_range!r}: r0 and r1 must be integers") from None
        if not 0 <= r0 < r1 <= ids.shape[0]:
            raise HoutError(f"--row-range {a.row_range}: must satisfy 0 <= r0 < r1 <= {ids.shape[0]} rows")
        row0 = r0
        ids = ids[r0:r1].contiguous()
        text = dict(text, rows=int(ids.shape[0]), base_ids_sha256=ids_sha256(ids))
    wm = None
    if a.width_map:
        from fitq.convert import widthmap as _wm
        wm = _wm.load(a.width_map)
    arch = load_arch(
        a.model,
        a.device,
        settings=a.model_settings,
        offload_experts=a.offload_experts,
        offload_expert_chunk=a.offload_expert_chunk,
    )
    arch.offload_log = log
    log(f"hout: {arch.model_type} {arch.n_layers} layers, text {text['text_id']} rows {text['rows']}x{ids.shape[1]}, "
        f"seed {a.seed}{f', rows from {row0}' if row0 else ''}"
        f"{f', {a.hout_labels} label draws' if a.hout_labels > 1 else ''}"
        f" -> {a.out}")
    budget = None if max_min is None else max_min - (_clock() - t0) / 60.0
    try:
        chunk, cdir = chunk_plan(a, arch, int(ids.shape[0]), int(ids.shape[1]), log)
        seg = segment_plan(a, arch, chunk, int(ids.shape[0]), log)
        build(arch, ids, a.out, a.seed, text, a.work, budget, log, row0=row0, labels=a.hout_labels,
              row_threads=a.row_threads, experts=a.experts, row_chunk=chunk, chunk_dir=cdir, sums=a.sums,
              segment=seg, grad_dir=a.grad_dir, keep_draws=a.keep_draws, keep_work=a.keep_work, width_map=wm)
    except Budget as e:
        log(str(e))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

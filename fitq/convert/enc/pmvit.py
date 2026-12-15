# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Long-state (L <= 32) hash trellis codes with group-pruned beam Viterbi: the encoder of the FITQ 1.0 pm codes
(unified V=4 low-bit SyAv codes t2 / t2p5 / t3 in value mode 5 on pmfast32 / pm_viterbi, and unified V=4 zero-dp4a
split-trellis codes t3p5 / t4 / t5 / t6 in value mode 8 on pmsplit).

Tail-biting (QTIP Alg. 4): pass 1 on the sequence rolled by n/2 (free start / end), o = the group at the rolled
position n/2; pass 2 with start = end = o: constrained end (beam forced to reach o) or widened closure.
"""
from __future__ import annotations

import contextlib
import copy
import math
import os
import sys
import threading
import time

import torch

from fitq.convert.enc import metal as _metal
from fitq.convert.runtime.build import is_hip, load
from fitq.convert.runtime.compat import max_smem_optin

M32 = 0xFFFFFFFF
END_RULES = ("constrained", "widened")
KERNELS = ("auto", "generic")
# Dynamic shared memory required by the reference FITQ 2.0-dev encoder (fitq2_viterbi.cu::smem_bytes()).
FITQ2_REF_SMEM_BYTES = 93248
# Upper bound on dynamic shared memory used by compact fused FITQ 2.0-dev encoders (<= 48 KiB, fits ROCm 64 KiB LDS).
FITQ2_FUSED_MAX_SMEM_BYTES = 49152
# fitq.convert.driver --trunc-rerun (recorded in the recipe): "off" (default) = a fast kernel's candidate buffer
# truncated under ties stays a hard error (_check_status); "pm_viterbi" = those sequences are re-run on pm_viterbi (the
# reference the fast kernels equal whenever neither truncates), counted in PMCode.stats['trunc_reruns'] and logged
TRUNC_RERUN_MODES = ("off", "pm_viterbi")
TRUNC_RERUN = "off"
# process-wide counts over every PMCode (fitq.convert.driver reads the difference around each saved part: per-layer counts)
COUNTS = {"seqs": 0, "trunc_reruns": 0, "spot_checked": 0, "spot_mismatch": 0}
_STATE_LOCK = threading.Lock()
_ENCODE_TLS = threading.local()
_SPLIT_STREAMS: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}


def _use_metal_backend(dev: torch.device | None = None) -> bool:
    """True when encoding should dispatch to the Apple Silicon Metal backend."""
    if dev is not None:
        return dev.type == "mps"
    return (not torch.cuda.is_available()) and _metal.is_mps_available()


def _load_enc(name: str, dev: torch.device | None = None):
    """Load encoder extension ``name`` for CUDA or Apple Silicon Metal based on tensor/host device."""
    if _use_metal_backend(dev):
        return _metal.load_metal(name)
    return load(name)


def _check_fitq2_ref_smem(dev: torch.device | int | None, code_name: str = "fitq2_enc") -> None:
    """Hard-refuse launching fitq2_viterbi.cu (93,248 B dynamic SMEM) if the device limit is too small."""
    limit = max_smem_optin(dev)
    if limit < FITQ2_REF_SMEM_BYTES:
        raise RuntimeError(
            f"{code_name}: reference FITQ 2.0-dev encoder (fitq2_enc) requires {FITQ2_REF_SMEM_BYTES} B "
            f"dynamic shared memory, exceeding device limit ({limit} B); use the compact fused encoder "
            f"(kernel='auto', <= {FITQ2_FUSED_MAX_SMEM_BYTES} B SMEM) or a GPU with >= {FITQ2_REF_SMEM_BYTES} B "
            f"shared memory per block"
        )


def clear_workspaces() -> int:
    """Release persistent per-stream CUDA/Metal spill buffers on any already-loaded encoder extensions
    (``hx_pmfast32``, ``hx_pmsplit``, ``hx_pmsplit_sm12x``, ``hx_pmsplit_q2_fused``, ``hx_syav_fused``,
    and Metal equivalents). Guarded with ``hasattr``; never builds or imports new extensions."""
    from fitq.convert.runtime import build as _build

    cleared = 0
    with _build._LOAD_LOCK:
        loaded = list(_build._LOADED.values())
    for ext in loaded:
        if hasattr(ext, "clear_workspace") and callable(ext.clear_workspace):
            ext.clear_workspace()
            cleared += 1
    cleared += _metal.clear_workspaces()
    return cleared


def _get_split_streams(dev: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
    """Lazily create and cache one (st_a, st_b) CUDA stream pair per device."""
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    streams = _SPLIT_STREAMS.get(dev_idx)
    if streams is None:
        with _STATE_LOCK:
            streams = _SPLIT_STREAMS.get(dev_idx)
            if streams is None:
                streams = (torch.cuda.Stream(dev), torch.cuda.Stream(dev))
                _SPLIT_STREAMS[dev_idx] = streams
    return streams


class _DeferredStatusCtx:
    """Thread-local batched status accumulator (Win #2): avoids per-wavefront/per-step CUDA host syncs by
    OR-ing status/scale/non-finite fault flags on device and syncing periodically + unconditionally on exit.
    Raises the exact same ``ValueError`` / ``HessianError`` / ``KernelStatusError`` on any fault (zero silent fallback)."""

    def __init__(self, every: int = 32, *, allow_split_microbatch: bool = False, nonfinite_every: int = 128):
        self.every = max(1, int(every))
        self.nonfinite_every = max(1, int(nonfinite_every))
        self.allow_split_microbatch = bool(allow_split_microbatch)
        self._pending_enc: list[tuple[str, str, torch.Tensor, torch.Tensor]] = []
        self._pending_scale: list[tuple[str | list[tuple[str, int]], torch.Tensor]] = []
        self._pending_amp: list[tuple[str | list[tuple[str, int]], torch.Tensor]] = []
        self._bad_gpu: torch.Tensor | None = None
        self._acc_gpu: torch.Tensor | None = None
        self._acc_meta: tuple[str, str] | None = None
        self._nf_pending: list[tuple[torch.Tensor, str, object]] = []
        self._nf_bad_gpu: torch.Tensor | None = None
        self.flushes = 0

    def status_acc_for(self, device: torch.device, name: str, end: str) -> torch.Tensor:
        """Return a reusable device int32[1] status bitmask accumulator (zero per-step syncs, zero [B] status alloc)."""
        dev = torch.device(device)
        if self._acc_gpu is not None and self._acc_gpu.device != dev:
            self.flush()
        if self._acc_gpu is None:
            self._acc_gpu = torch.zeros(1, dtype=torch.int32, device=dev)
        if self._acc_meta is None:
            self._acc_meta = (name, end)
        return self._acc_gpu

    def _aux_cap(self) -> int:
        return max(256, self.every * 8)

    def record_enc(self, name: str, end: str, s1: torch.Tensor, s2: torch.Tensor) -> None:
        b = (s1 | s2).any()
        if self._bad_gpu is not None and self._bad_gpu.device != b.device:
            self.flush()
        self._bad_gpu = b if self._bad_gpu is None else (self._bad_gpu | b)
        self._pending_enc.append((name, end, s1, s2))
        if len(self._pending_enc) >= self.every:
            self.flush()

    def record_scale(self, tensor_name: str, bad: torch.Tensor) -> None:
        b = bad.any()
        if self._bad_gpu is not None and self._bad_gpu.device != b.device:
            self.flush()
        self._bad_gpu = b if self._bad_gpu is None else (self._bad_gpu | b)
        self._pending_scale.append((tensor_name, bad))
        if len(self._pending_scale) + len(self._pending_amp) >= self._aux_cap():
            self.flush()

    def record_scale_many(self, segments: list[tuple[str, int]], bad: torch.Tensor) -> None:
        b = bad.any()
        if self._bad_gpu is not None and self._bad_gpu.device != b.device:
            self.flush()
        self._bad_gpu = b if self._bad_gpu is None else (self._bad_gpu | b)
        self._pending_scale.append((segments, bad))
        if len(self._pending_scale) + len(self._pending_amp) >= self._aux_cap():
            self.flush()

    def record_scale_floor_amp(self, tensor_name: str, amp: torch.Tensor) -> None:
        b = amp.any()
        if self._bad_gpu is not None and self._bad_gpu.device != b.device:
            self.flush()
        self._bad_gpu = b if self._bad_gpu is None else (self._bad_gpu | b)
        self._pending_amp.append((tensor_name, amp))
        if len(self._pending_scale) + len(self._pending_amp) >= self._aux_cap():
            self.flush()

    def record_scale_floor_amp_many(self, segments: list[tuple[str, int]], amp: torch.Tensor) -> None:
        b = amp.any()
        if self._bad_gpu is not None and self._bad_gpu.device != b.device:
            self.flush()
        self._bad_gpu = b if self._bad_gpu is None else (self._bad_gpu | b)
        self._pending_amp.append((segments, amp))
        if len(self._pending_scale) + len(self._pending_amp) >= self._aux_cap():
            self.flush()

    def record_nonfinite(self, is_finite: torch.Tensor, err_msg: str, exc_cls=None) -> None:
        b = (~is_finite) if is_finite.ndim == 0 else (~is_finite).any()
        if self._nf_bad_gpu is not None and self._nf_bad_gpu.device != b.device:
            self.flush()
        self._nf_bad_gpu = b if self._nf_bad_gpu is None else (self._nf_bad_gpu | b)
        self._nf_pending.append((b, err_msg, exc_cls))
        if len(self._nf_pending) >= self.nonfinite_every:
            self.flush()

    def flush(self) -> None:
        if self._bad_gpu is None and self._nf_bad_gpu is None and self._acc_gpu is None:
            self._pending_enc.clear()
            self._pending_scale.clear()
            self._pending_amp.clear()
            self._nf_pending.clear()
            self._acc_meta = None
            return
        self.flushes += 1
        any_bad = bool(self._bad_gpu) if self._bad_gpu is not None else False
        any_nf = bool(self._nf_bad_gpu) if self._nf_bad_gpu is not None else False
        acc_bits = int(self._acc_gpu.item()) if self._acc_gpu is not None else 0
        penc = self._pending_enc
        psc = self._pending_scale
        pamp = self._pending_amp
        pnf = self._nf_pending
        acc_meta = self._acc_meta
        self._pending_enc = []
        self._pending_scale = []
        self._pending_amp = []
        self._nf_pending = []
        self._bad_gpu = None
        self._nf_bad_gpu = None
        self._acc_gpu = None
        self._acc_meta = None
        if not any_bad and not any_nf and not acc_bits:
            return
        if any_bad:
            for meta, bad in psc:
                if bool(bad.any()):
                    if isinstance(meta, list):
                        o = 0
                        for tname, nrows in meta:
                            sub = bad[o:o + nrows]
                            o += nrows
                            if bool(sub.any()):
                                r = sub.flatten().nonzero().flatten()[:8].tolist()
                                raise ValueError(
                                    f"{tname}: row scale not representable in fp16 (zero or overflow) for "
                                    f"{int(sub.sum())} row(s), first rows {r} of this call (all-zero or huge rows)"
                                )
                    else:
                        r = bad.flatten().nonzero().flatten()[:8].tolist()
                        raise ValueError(
                            f"{meta}: row scale not representable in fp16 (zero or overflow) for "
                            f"{int(bad.sum())} row(s), first rows {r} of this call (all-zero or huge rows)"
                        )
            if pamp:
                from fitq.format.tables import SCALE_FLOOR

                for meta, amp in pamp:
                    if bool(amp.any()):
                        if isinstance(meta, list):
                            o = 0
                            for tname, nrows in meta:
                                sub = amp[o:o + nrows]
                                o += nrows
                                if bool(sub.any()):
                                    r = sub.flatten().nonzero().flatten()[:8].tolist()
                                    raise ValueError(
                                        f"{tname}: fp16 scale-floor (SCALE_FLOOR={SCALE_FLOOR:g}) amplified tiny non-zero "
                                        f"row(s) to relative L2 error > 1.0 for {int(sub.sum())} row(s), first rows {r} of this call"
                                    )
                        else:
                            r = amp.flatten().nonzero().flatten()[:8].tolist()
                            raise ValueError(
                                f"{meta}: fp16 scale-floor (SCALE_FLOOR={SCALE_FLOOR:g}) amplified tiny non-zero "
                                f"row(s) to relative L2 error > 1.0 for {int(amp.sum())} row(s), first rows {r} of this call"
                            )
        if any_nf:
            from fitq.convert.rounding import HessianError

            for b, msg, exc_cls in pnf:
                if bool(b):
                    raise (exc_cls or HessianError)(msg)
        if any_bad:
            for name, end, s1, s2 in penc:
                _check_status(s1, f"{name} pass 1")
                _check_status(s2, f"{name} pass 2 ({end})")
        if acc_bits:
            name, end = acc_meta or ("pm", "constrained")
            if acc_bits & 1:
                raise KernelStatusError(f"{name}: non-finite targets (NaN / inf) in deferred fused batch")
            if acc_bits & 4:
                raise KernelStatusError(f"{name}: non-standard fv constants in deferred fused batch")
            raise KernelStatusError(
                f"{name} pass 2 ({end}): sequence(s) lost every candidate: NaN / inf targets or an unreachable end constraint"
            )


def current_deferred_status() -> _DeferredStatusCtx | None:
    return getattr(_ENCODE_TLS, "ctx", None)


@contextlib.contextmanager
def deferred_status(every: int = 32, *, allow_split_microbatch: bool = False, nonfinite_every: int = 128):
    """Enable batched status-check flushing every ``every`` steps (+ unconditional flush on normal exit)."""
    prev = getattr(_ENCODE_TLS, "ctx", None)
    ctx = _DeferredStatusCtx(every=every, allow_split_microbatch=allow_split_microbatch, nonfinite_every=nonfinite_every)
    _ENCODE_TLS.ctx = ctx
    try:
        yield ctx
    except BaseException:
        _ENCODE_TLS.ctx = prev
        raise
    else:
        _ENCODE_TLS.ctx = prev
        ctx.flush()
# Optional fast-path flags for widened-end and SyAv kernels (reserved for kernel A/B testing).
PRUNE_RAW = True
PRUNE_SY = False
SYAV_FUSED_KERNEL = True
# Multi-arch (sm >= 80) fused 2-pass + histogram top-K encoder for Q2 split-trellis code t3p5 (L=24, kS_c=6,
# K in 512..2048, bit-identical states; retry tiles fall back cleanly to pmsplit.cu). False = pmsplit everywhere.
Q2_FUSED_KERNEL = True
# Ampere+ (sm_80 and newer): constrained tail-biting encodes of the Q3 split codes (t4 / t5 / t6) at
# K in SM12X_MIN_K..2048 run on pmsplit_sm12x.cu (bit-identical states; tiles it hands back go through pmsplit;
# K < SM12X_MIN_K stays on pmsplit.cu where it is faster). False = pmsplit everywhere.
SM12X_KERNEL = True
SM12X_ARCHS = ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1))
SM12X_MIN_K = 512
# Standing spot-check of the fast kernels: every SPOT_CALLS-th call of a code (from a seeded offset)
# re-encodes a seeded sample of up to SPOT_SEQS sequences on the reference kernel; 0 = off (tests only).
SPOT_CALLS = 512
SPOT_SEQS = 128
SPOT_SEED = 20261114
# fitq.convert.driver --spot-rule: "calls" (default) = the rule above; "seqhash" =
# a sequence is checked when an order-free hash of its own targets is 0 mod SPOT_EVERY, so the checked set is the same
# whatever the batching (lockstep one-sided rounding, rounding calls per tap chunk), the split over cards or the call
# sizes; recorded in the recipe (deviations) when not "calls". SPOT_LOG: optional file, one line per checked sequence
# (its hash), for the proof that two builds check the same sequences.
SPOT_RULES = ("calls", "seqhash")
SPOT_RULE = "calls"
SPOT_EVERY = 140
SPOT_LOG = None
_HASH_W: dict = {}


def seq_hash(X: torch.Tensor) -> torch.Tensor:
    """int64 [B]: hash of each sequence's target bits (fp32 words x fixed odd weights, summed: order-free integer
    arithmetic, the same value on any device and in any batch), then mixed."""
    B = X.shape[0]
    w32 = X.reshape(B, -1).float().contiguous().view(torch.int32).to(torch.int64)
    m = w32.shape[1]
    key = (m, str(X.device))
    if key not in _HASH_W:
        g = torch.Generator().manual_seed(SPOT_SEED)
        _HASH_W[key] = (torch.randint(0, 2 ** 62, (m,), generator=g, dtype=torch.int64) * 2 + 1).to(X.device)
    h = (w32 * _HASH_W[key]).sum(1)
    h = h ^ (h >> 29)
    h = h * 0x5851F42D4C957F2D
    h = h ^ (h >> 32)
    return h & 0x7FFFFFFFFFFFFFFF


class KernelStatusError(RuntimeError):
    pass


def _check_status(status: torch.Tensor, what: str):
    bad = status != 0
    if not bool(bad.any()):
        return
    s = status[bad]
    first = int(bad.nonzero()[0, 0])
    nonfin = s == -999999
    if bool(nonfin.any()):
        raise KernelStatusError(
            f"{what}: non-finite targets (NaN / inf) in {int(nonfin.sum())} sequence(s) (first sequence {first})"
        )
    trunc = s <= -100000
    if bool(trunc.any()):
        raise KernelStatusError(f"{what}: {int(trunc.sum())} sequence(s) had their candidate buffer truncated under "
                                f"ties (first sequence {first}, step {int(-100000 - s[trunc][0])}): the beam would "
                                f"continue with an arbitrary subset (kernel-review 7)")
    raise KernelStatusError(f"{what}: {int(bad.sum())} sequence(s) lost every candidate (first sequence {first}, "
                            f"status {int(s[0])}): NaN / inf targets or an unreachable end constraint")


class PMCode:
    V = 4

    def __init__(self, L, kS, C0, C1, XR, em, x17, centre, unit, keep, name="pm", esh=0, xre=0, oadd=0, oam=M32, V=4,
                 end="constrained", kernel="auto", starts=1):
        self.L, self.kS, self.C0, self.C1, self.XR, self.em, self.x17 = int(L), int(kS), C0, C1, int(XR), em, int(x17)
        self.esh, self.xre, self.oadd, self.oam = int(esh), int(xre), int(oadd), int(oam)   # odd addend ((s>>oadd)&oam)*C0
        self.fields = None   # field-sum kinds (Climb4 K4) archived
        self.fv = torch.tensor([], dtype=torch.int64)
        self.is_split = False
        self.split = None
        self.is_fitq2 = False
        self.fitq2 = None
        self.starts = int(starts)
        self.kS_c = self.kS
        self.f_bits = 0
        self.is_q2 = 0
        self.sc = 1
        self.delta = 0
        self.centre, self.unit, self.keep, self.name = float(centre), float(unit), int(keep), name
        if end not in END_RULES:
            raise ValueError(f"end rule {end!r}: one of {END_RULES}")
        if kernel not in KERNELS:
            raise ValueError(f"kernel {kernel!r}: one of {KERNELS}")
        self.end, self.kernel = end, kernel
        # V < 4 (mode 4: V = 2): the kernels work on 4-value steps; the unused bytes decode to the pad byte and the
        # targets are padded with that byte's own value (same fp32 ops as the kernel: zero error)
        self.V = int(V)
        self.pad = int(math.floor(self.centre))
        self.xpad = float((torch.tensor(float(self.pad)) - torch.tensor(self.centre)) * torch.tensor(self.unit))
        if (self.x17 & 0xFF) in (4, 7):
            self.x17 = (self.x17 & ~0xFF00) | (self.pad << 8)
        assert self.V == 4 or (self.x17 & 0xFF) in (4, 7, 9), "V != 4 only for nibble-sum (4/7) or FITQ 2.0-dev (9)"
        self.k = self.kS / self.V
        self.LG = self.L - self.kS
        self.maskL = (1 << self.L) - 1
        self.maskG = (1 << self.LG) - 1
        # free start needs the first (even) step's value to depend on the group u only
        self.free_ok = self.esh == 0 and self.em <= self.maskG
        self.stats = dict(calls=0, seqs=0, prune_reruns=0, trunc_reruns=0, spot_checked=0, spot_mismatch=0)
        self._ref = None   # this code on the reference kernels (spot-check), made on first use

    @property
    def mode(self) -> int:
        return self.x17 & 0xFF

    @property
    def phases(self) -> int:
        """Step phase period of the value function: 4 for modes 5 / 8 / 9, else 2."""

        return 4 if self.mode in (5, 8, 9) else 2

    @classmethod
    def from_spec(cls, spec, rate, keep, unit, centre, end="constrained", kernel="auto", starts=1):
        """Load a FITQ 1.0 or FITQ 2.0-dev code from spec.SPLIT[rate] (mode 8), spec.FITQ2[rate] (mode 9), or
        spec.ES5[rate] (mode 5). `keep`, `unit` and `centre` come from fitq.format.codes."""
        name = getattr(spec, "NAME", "pm")
        rate = float(rate)
        starts = int(starts)
        if starts not in (1, 2, 4):
            raise ValueError(f"{name}: starts must be 1, 2, or 4, got {starts!r}")
        # FITQ 2.0-dev unified u8 trellis (mode 9): all 15 fq0p5..fq6 codes route uniformly through
        # the fused family encoders (fitq2_v16/v8/v4_fused, or reference fitq2_enc when kernel='generic'),
        # ensuring faster encoding than pmsplit and strict per-tile non-regression across starts in {1, 2, 4}.
        if hasattr(spec, "FITQ2") and rate in spec.FITQ2:
            h = spec.FITQ2[rate]
            L, kS_c, f_bits, kS, V = int(h["L"]), int(h["kS_c"]), int(h["f_bits"]), int(h["kS"]), int(h["V"])
            sc, delta, max_c, mode_id = int(h["sc"]), int(h["delta"]), int(h["max_c"]), int(h["mode_id"])
            coarse_kind = str(h["coarse_kind"])
            K0 = [int(x) & M32 for x in h["K0"]]
            K1 = [int(x) & M32 for x in h["K1"]]
            if V not in (4, 8, 16) or kS != kS_c + V * f_bits or f_bits not in (0, 1, 2, 3, 4) or not (1 <= kS_c <= 12):
                raise ValueError(f"{name}: invalid FITQ2 geometry {h!r}")
            if f_bits > 0 and V != 4:
                raise ValueError(f"{name}: FITQ2 fine bits require V == 4 (got V={V}, f_bits={f_bits})")
            if len(K0) != 4 or len(K1) != 4:
                raise ValueError(f"{name}: invalid FITQ2 constants {h!r}")
            code = cls(L, kS, K0[0], K1[0], 0, 0, 9, centre, unit, keep, name=f"{name}_k{rate:g}", V=V, end=end,
                       kernel=kernel, starts=starts)
            code.is_fitq2 = True
            code.is_split = (f_bits > 0)
            code.kS_c, code.f_bits, code.sc, code.delta = kS_c, f_bits, sc, delta
            code.is_q2 = 1 if coarse_kind == "Q2" else 0
            code.LG = L - kS_c
            code.maskG = (1 << code.LG) - 1
            code.free_ok = False
            code.fitq2 = dict(
                coarse_kind=coarse_kind, mode_id=mode_id, L=L, kS_c=kS_c, f_bits=f_bits,
                sc=sc, delta=delta, max_c=max_c, K0=K0, K1=K1,
            )
            code.fv = torch.tensor(K0 + K1, dtype=torch.int64)
            return code
        # FITQ 1.0 Option-2 unified V=4 split-trellis (mode 8, pmsplit.cu / fused CUDA kernels).
        if starts == 1 and hasattr(spec, "SPLIT") and rate in spec.SPLIT:
            h = spec.SPLIT[rate]
            L, kS_c, f_bits, kS, V = int(h["L"]), int(h["kS_c"]), int(h["f_bits"]), int(h["kS"]), int(h["V"])
            is_q2, sc, delta = int(h["is_q2"]), int(h["sc"]), int(h["delta"])
            K0 = [int(x) & M32 for x in h["K0"]]
            K1 = [int(x) & M32 for x in h["K1"]]
            if V != 4 or kS != kS_c + 4 * f_bits or f_bits not in (2, 3, 4) or L not in (24, 32) or kS_c not in (6, 8):
                raise ValueError(f"{name}: invalid SPLIT geometry {h!r}")
            if len(K0) != 4 or len(K1) != 4 or is_q2 not in (0, 1):
                raise ValueError(f"{name}: invalid SPLIT constants/kind {h!r}")
            code = cls(L, kS, K0[0], K1[0], 0, 0, 8, centre, unit, keep, name=f"{name}_k{rate:g}", V=V, end=end,
                       kernel=kernel, starts=starts)
            code.is_split = True
            code.kS_c, code.f_bits, code.is_q2, code.sc, code.delta = kS_c, f_bits, is_q2, sc, delta
            code.LG = L - kS_c
            code.maskG = (1 << code.LG) - 1
            code.free_ok = False
            code.split = dict(L=L, kS_c=kS_c, f_bits=f_bits, is_q2=is_q2, sc=sc, delta=delta, K0=K0, K1=K1)
            code.fv = torch.tensor(K0 + K1, dtype=torch.int64)
            return code
        if starts != 1:
            raise ValueError(f"{name}: cyclic multi-start (starts={starts}) requires a FITQ 2.0-dev spec")
        if hasattr(spec, "NIB4") and rate in spec.NIB4:
            h = spec.NIB4[rate]
            ysel, nbm = int(h["YSEL"]), int(h["NBM"])
            if not (0 <= ysel < (1 << 16) and all(((ysel >> (4 * k)) & 0xF) <= 4 for k in range(4))):
                raise ValueError(f"{name}: PRMT selector {ysel:#x}: every nibble must be <= 4 (byte 0-3 or zero) and "
                                 f"the selector < 2^16 (kernel-review 9)")
            if not 0 < nbm < 16:
                raise ValueError(f"{name}: nibble byte mask {nbm:#x} must be in 1..15 (kernel-review 9)")
            x17 = 4 | (ysel << 16) | (nbm << 32)
            return cls(h["L"], h["kS"], h["C"][0], h["C"][1], 0, 0, x17, centre, unit, keep,
                       name=f"{name}_k{rate:g}", V=2, end=end, kernel=kernel)
        if hasattr(spec, "PDF") and rate in spec.PDF:   # value mode 7 (Code56 'pdf', SPEC 6.5b), V = 2
            h = spec.PDF[rate]
            prm = int(h["PRM"])
            if not (0 <= prm < (1 << 13) and (prm & 3) != 3):
                raise ValueError(f"{name}: pdf parameters {prm:#x}: 13 bits, pre-mix kind 0..2 (pm_viterbi pdf_word)")
            return cls(h["L"], h["kS"], h["C"][0], h["C"][1], 0, 0, 7 | (prm << 16), centre, unit, keep,
                       name=f"{name}_k{rate:g}", V=2, end=end, kernel=kernel)
        if hasattr(spec, "ES5") and rate in spec.ES5:
            h = spec.ES5[rate]
            K = [int(k) for k in h["K"]]
            code = cls(h["L"], h["kS"], K[0], K[1], 0, 0, 5, centre, unit, keep, name=f"{name}_k{rate:g}", end=end,
                       kernel=kernel)
            # ADD = "r1" (SyAv codes): the word's addend is r1 instead of r2
            # (kernels: fv[5] bit 8; pmfast32 runs it as its own instantiation, kernel MODE 6)
            a1 = h.get("ADD", "r2")
            if a1 not in ("r1", "r2"):
                raise ValueError(f"{name}: ES5 ADD {a1!r}: 'r1' or 'r2'")
            if not 0 <= int(h["R"]) <= 31:
                raise ValueError(f"{name}: ES5 rotation R {h['R']} not in 0..31")
            code.es5 = dict(K=K, C2=int(h["C2"]), M1=int(h["M1"]), M2=int(h["M2"]), R=int(h["R"]), A1=a1 == "r1")
            code.fv = torch.tensor([K[2], K[3], int(h["C2"]), int(h["M1"]), int(h["M2"]),
                                    int(h["R"]) | (256 if a1 == "r1" else 0)], dtype=torch.int64)
            return code
        if hasattr(spec, "_FAM") and rate in spec._FAM:   # CodeUnify family
            kS = spec._cfg(rate)["kS"]
            h = spec._FAM[rate]
            w0, w1 = h["W"]
            sh = h["sh"][0]
            # W = (w, w), w < 32, no addend: both parities see the low w bits = an L = w code
            Lw = w0 if (w0 == w1 and w0 < 32 and not h.get("ADD")) else 32
            assert (w1 == 32 or Lw == w1) and h["sh"][1] == sh, f"_FAM widths / shapes {h['W']} {h['sh']}"
            xr = 0
            if sh == "x":
                mode = 1
            elif sh == "u":
                mode = 0
            elif sh[0] == "r":                   # x17(p ^ rotl(p, k)) on both parities
                mode, xr = 1, int(sh[1:])
            elif sh[0] in "an":                  # nibble sum (p & 0x0F0F0F0F) + (rotl(p, k) & 0x0F0F0F0F)
                mode = 2 | (int(sh[1:]) << 8)
            else:
                raise ValueError(f"_FAM shape {sh} not supported")
            return cls(Lw, kS, h["C"][0], h["C"][1], xr, (1 << w0) - 1, mode, centre, unit, keep,
                       name=f"{name}_k{rate:g}", xre=1, oadd=kS if h.get("ADD") else 0, oam=(1 << w0) - 1, end=end,
                       kernel=kernel)
        raise ValueError(f"{name}: no _FAM / NIB4 / PDF / ES5 entry for rate {rate} (other spec shapes are archived)")

    def _args(self):
        return (self.C0, self.C1, self.em, self.esh, self.oadd | ((self.oam & M32) << 8), self.XR, self.xre, self.x17,
                self.fv)

    def _x4(self, X):
        """targets [B, n, V] -> fp32 [B, n, 4] for the kernels (V < 4: padded with the pad byte's value)"""
        X = X.float()
        if X.shape[-1] == 4:
            return X.contiguous()
        assert X.shape[-1] == self.V
        return torch.cat([X, X.new_full(X.shape[:-1] + (4 - self.V,), self.xpad)], -1).contiguous()

    def fast32_ok(self, device: torch.device | None = None) -> bool:
        """pmfast32 covers: hash codes whose state product splits into group + symbol shares, and modes 4 / 5;
        kS >= 8, mode 4 also kS 7 (Metal pmfast32_mps covers mode 5 / L=32 / kS>=8 SyAv codes)."""
        if _use_metal_backend(device):
            return (
                self.mode == 5
                and self.L == 32
                and self.kS >= 8
                and self.esh == 0
                and self.oadd in (0, self.kS)
                and self.L - self.kS <= 24
                and self.L - 2 * self.kS <= 12
                and float(256 * self.centre).is_integer()
                and self.fv.numel() >= 6
                and int(self.fv[2]) == 0
                and int(self.fv[4]) == 0
                and (int(self.fv[5]) & 31) == 0
                and ((int(self.fv[5]) >> 8) & 1) == 1
            )
        R1 = (1 << self.kS) - 1
        m3 = self.mode in (4, 5)   # value modes that see the whole state (the kernel sets em itself)
        return (self.esh == 0 and ((self.em & R1) == R1 or m3) and self.oadd in (0, self.kS)
                and (self.kS >= 8 or (self.mode == 4 and self.kS == 7))
                and 2 * self.kS <= self.L <= 32 and self.L - self.kS <= 24 and float(256 * self.centre).is_integer())

    def tab4_ok(self) -> bool:
        """pmfast32's L3 table rule: mode 4, no sign-replicating selector nibble,
        every state bit above the successor group's bits ([kS + LB, L)) reaches only byte 3 of PRMT(s') C for both
        constants, and the nibble bytes are all four or bytes 1-3 with both constants' low byte zero"""
        if self.mode != 4:
            return False
        ys, nbm = (self.x17 >> 16) & 0xFFFF, (self.x17 >> 32) & 0xF
        if ys & 0x8888 or not (nbm == 0xF or (nbm == 0xE and self.C0 & 0xFF == 0 and self.C1 & 0xFF == 0)):
            return False

        def prmt(x):
            return sum(((x >> (8 * s)) & 255 if s < 4 else 0) << (8 * k)
                       for k, s in enumerate((ys >> (4 * k)) & 7 for k in range(4)))
        LB = self.LG - self.kS
        return all((prmt(1 << j) * C) & 0xFFFFFF == 0 for j in range(self.kS + LB, self.L) for C in (self.C0, self.C1))

    def syav_fast_ok(self) -> bool:
        """pmfast32's specialized multi-arch SyAv path (syav_fast::run_syav_fast, ~78 KiB SMEM at K=2048):
        mode 5, ADD='r1' (A1), M2 == 0, C2 == 0, R == 0, L == 32, kS in (8, 10, 12)."""
        es5 = getattr(self, "es5", None)
        return (
            self.mode == 5
            and isinstance(es5, dict)
            and bool(es5.get("A1"))
            and int(es5.get("M2", -1)) == 0
            and int(es5.get("C2", -1)) == 0
            and int(es5.get("R", -1)) == 0
            and self.L == 32
            and self.kS in (8, 10, 12)
        )

    def fast32_max(self, device: torch.device | None = None) -> int:
        """the largest keep pmfast32 runs: 512 on Apple Silicon Metal (larger keeps route bit-identically to
        pm_viterbi); 4096 for CUDA mode 4 with the L3 table and a compact layout (u16 groups, LG <= 16, LB <= 8;
        or u32 groups and 17-bit u, LG 17, LB <= 10); 2048 for syav_fast-eligible FITQ 1.0 SyAv codes (t2/t2p5/t3,
        ~78 KiB SMEM at K=2048) on >= 80 KiB opt-in SMEM GPUs (including 99 KiB consumer GPUs sm_86/sm_89/sm_120);
        else 2048 on >= 115 KiB opt-in SMEM GPUs (sm_80/sm_90) or 1024 on smaller opt-in SMEM GPUs (legacy K=2048
        plain layout needs ~104-112 KiB, so K=2048 routes cleanly and bit-identically to pm_viterbi)."""
        if _use_metal_backend(device):
            return 512
        LB = self.LG - self.kS
        cw = (self.LG <= 16 and LB <= 8) or (self.LG == 17 and LB <= 10)
        if self.tab4_ok() and cw:
            return 4096
        if torch.cuda.is_available():
            optin = max_smem_optin()
            min_optin = 80000 if self.syav_fast_ok() else 115000
            if optin < min_optin:
                return 1024
        return 2048

    def prune_ok(self, K) -> bool:
        """Retired pre-1.0 pruned-beam path (unused by FITQ t2..t6)."""
        return False

    def _fitq2_fused_ext(self, K_eff: int, n: int) -> str | None:
        """Return the compact (<= 48 KiB SMEM) fused CUDA/ROCm extension for this FITQ 2.0-dev code, or None."""
        if not self.is_fitq2 or self.kernel != "auto":
            return None
        if not (1 <= int(K_eff) <= 2048 and 4 <= int(n) <= 64 and (int(n) % 4 == 0)):
            return None
        mode_id = int(self.fitq2["mode_id"])
        if self.V == 16 and mode_id in (17, 19):
            return "fitq2_v16_fused"
        if self.V == 8 and mode_id in (1, 16):
            return "fitq2_v8_fused"
        if self.V == 4 and mode_id in (1, 2, 3):
            return "fitq2_v4_fused"
        return None

    def pass_kernel(self, K=None, *, device: torch.device | None = None) -> str:
        """Kernel of a constrained / pass-1 beam pass at keep K."""
        K = self.keep if K is None else int(K)
        if self.is_fitq2:
            if _use_metal_backend(device):
                return "fitq2_metal"
            if self.kernel == "generic" or not (1 <= K <= 2048):
                return "fitq2_ref"
            return "fitq2_fused"
        if self.is_split:
            return "pmsplit_ref" if self.kernel == "generic" else "pmsplit"
        if self.kernel == "generic" or not (self.fast32_ok(device) and K <= self.fast32_max(device)):
            return "pm_viterbi"
        return "pmfast32"

    def close_ok(self, K=None) -> bool:
        """The card closure (pm_viterbi.cu close_widen) covers this shape: J = ceil(LG / kS) = 2, step n-3 free,
        step n-2 fixing c1 = min(kS, LG - kS) > 0 symbol bits, step n-2's top-k keeping every reachable group."""
        K = K or self.keep
        LB = self.LG - self.kS
        if not (1 <= LB <= 12 and -(-self.LG // self.kS) == 2 and self.LG - 2 * self.kS <= 0):
            return False
        c1 = min(self.kS, LB)
        return min(K << self.kS, 1 << self.LG) >= 1 << (LB + self.kS - c1)

    def close_widen_smem(self, K=None) -> int:
        """The dynamic shared memory close_widen requests for this shape at keep K (mirrors pm_viterbi.cu's
        formula exactly; the kernel has no shrink knob)."""
        K = K or self.keep
        LB = self.LG - self.kS
        c1 = min(self.kS, LB)
        NI = 1 << (LB + self.kS - c1)
        NSL = min(K, 1 << LB)
        return (8 * (NI + 1) + 4 * NI + 4 * 3 * K + 4 * (NSL + 1) + 4 * NSL + 4 * (1 << LB)
                + 4 * (256 + 16) + 4 * 12 + 4 * 256 + 8 * ((1 << LB) + 1) + 4 * 1024)

    def close_card_fits(self, K=None) -> bool:
        """True when close_widen's shared memory fits the device's opt-in limit. ROCm's 64 KiB LDS is the
        binding case (some widened shapes need ~65-67 KiB); the torch widened closure computes the same
        states, so widen_kernel routes those to it on ROCm. CUDA keeps the card closure unconditionally
        (its opt-in limits are 99-227 KiB and the C++ check stays the hard error there)."""
        if not is_hip():
            return True
        return self.close_widen_smem(K) <= max_smem_optin()

    def widen_kernel(self, K=None, *, device: torch.device | None = None) -> str:
        """Kernels of the widened pass 2: 'auto' = pmfast32 encode_raw + card closure; 'generic' = pm_viterbi + torch."""
        K = K or self.keep
        if self.kernel == "generic" or not self.close_ok(K) or not self.close_card_fits(K):
            return "pm_viterbi + torch widened closure"
        part = "pmfast32 (raw)" if self.fast32_ok(device) and K <= self.fast32_max(device) else "pm_viterbi"
        return f"{part} + card widened closure"

    def kernel_plan(self) -> dict:
        p1 = self.pass_kernel()
        return {"pass1": p1, "pass2": p1 if self.end == "constrained" else self.widen_kernel()}

    def syav_fused_ok(self, X, K=None) -> bool:
        """syav_fused.cu runs both tail-biting passes asynchronously in one stream: sm_80+ CUDA GPU, FITQ 1.0
        standard low-bit SyAv (t2/t2p5/t3: L=32, kS in {8, 10, 12}) with constrained end, keep in 1..2048,
        n in 8..64 multiple of 8."""
        K = K or self.keep
        if (
            not SYAV_FUSED_KERNEL
            or self.kernel == "generic"
            or self.end != "constrained"
            or not self.free_ok
            or not self.syav_fast_ok()
            or not self.fast32_ok()
            or not (1 <= K <= 2048 and K <= self.fast32_max())
            or not (math.isfinite(self.unit) and self.unit > 0.0)
            or not X.is_cuda
            or X.shape[0] <= 0
        ):
            return False
        es5 = self.es5
        if (
            int(es5.get("M1", -1)) != 0x87878787
            or [int(k) & M32 for k in es5.get("K", ())] != [0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED]
        ):
            return False
        n = X.shape[1]
        if not (8 <= n <= 64 and (n & 7) == 0):
            return False
        if getattr(torch.version, "hip", None):
            return False
        if torch.cuda.get_device_capability(X.device)[0] < 8:
            return False
        return True

    def _encode_syav_fused(self, X, K, out_dec=None, status_acc=None):
        """Both tail-biting passes asynchronously on syav_fused.cu -> (states, status, status).
        Zero host cudaStreamSynchronize: |x| > 1e15 or rare non-convergent tiles are handled on-stream by
        syav_retry_kern; non-finite targets report status = -999999 for deferred/immediate _check_status."""
        X = self._x4(X)
        st, status = load("hx_syav_fused").encode_tiles(
            X, self.kS, K, self.C0, self.C1, self.fv, self.centre, self.unit, out_dec, status_acc
        )
        if status_acc is not None:
            return st, None, None
        return st, status, status

    def q2_fused_ok(self, X, K=None) -> bool:
        """pmsplit_q2_fused.cu runs this encode: any sm >= 80 CUDA GPU, Q2 split-trellis code (t3p5: L=24, kS_c=6)
        on the fast plan with constrained end, K in 512..2048, and 8..64 steps in a multiple of 8. The plan
        (`kernel_plan`) stays 'pmsplit': states are 0-bit identical, and retry tiles fall back to pmsplit.cu."""
        K = K or self.keep
        n = X.shape[1]
        return (
            Q2_FUSED_KERNEL
            and self.is_split
            and not self.is_fitq2
            and self.kernel != "generic"
            and self.end == "constrained"
            and bool(self.is_q2)
            and self.L == 24
            and self.kS_c == 6
            and 512 <= K <= 2048
            and 8 <= n <= 64
            and n % 8 == 0
            and X.is_cuda
            and not getattr(torch.version, "hip", None)
            and torch.cuda.get_device_capability(X.device)[0] >= 8
        )

    def _encode_q2_fused(self, X, K, out_dec=None, status_acc=None):
        """Both tail-biting passes on pmsplit_q2_fused.cu -> (states, status, status).
        Fully asynchronous (zero per-launch CPU-GPU sync): non-finite tiles set status[b] = -999999 in-kernel,
        and any rare retry tiles (|x| > 1e15, non-convergence, non-standard fv) are resolved on-stream by the
        conditional exact retry kernel."""
        X = self._x4(X)
        st, status = load("hx_pmsplit_q2_fused").encode_tiles(
            X, self.f_bits, self.sc, self.delta, K, self.fv, self.centre, self.unit, out_dec, status_acc
        )
        if status_acc is not None:
            return st, None, None
        return st, status, status

    def sm12x_ok(self, X, K=None) -> bool:
        """pmsplit_sm12x.cu runs this encode: an sm_80+ card, a Q3 split code (L 32, kS_c 8) on the fast plan with
        the constrained end, keep in 512..2048 (K < 512 stays on pmsplit.cu), 8..64 steps in a multiple of 8. The plan
        (`kernel_plan`) stays 'pmsplit': same states, and rare edge tiles resolve on-stream via exact retry."""
        K = K or self.keep
        n = X.shape[1]
        if not (SM12X_KERNEL and self.is_split and not self.is_fitq2 and self.kernel != "generic" and self.end == "constrained"
                and not self.is_q2 and self.L == 32 and self.kS_c == 8 and SM12X_MIN_K <= K <= 2048
                and 8 <= n <= 64 and n % 8 == 0 and X.is_cuda):
            return False
        if getattr(torch.version, "hip", None):
            return False
        cap = tuple(torch.cuda.get_device_capability(X.device))
        return cap in SM12X_ARCHS or cap[0] >= 8

    def _encode_sm12x(self, X, K, out_dec=None, status_acc=None):
        """Both tail-biting passes on pmsplit_sm12x.cu -> (states, status, status).
        Fully asynchronous (zero per-launch CPU-GPU sync): non-finite tiles set status[b] = -999999 in-kernel,
        and any rare retry tiles (|x| > 1e15, non-convergence, non-standard fv) are resolved on-stream by the
        conditional exact retry kernel."""
        X = self._x4(X)
        st, status = load("hx_pmsplit_sm12x").encode_tiles(
            X, self.f_bits, self.sc, self.delta, K, self.fv, self.centre, self.unit, out_dec, status_acc
        )
        if status_acc is not None:
            return st, None, None
        return st, status, status

    def uses_bounded_bt(self, X, keep=None) -> bool:
        """True when tail-biting encode(X) executes on a persistent-CTA O(nres) fused kernel
        (syav_fused / pmsplit_q2_fused / pmsplit_sm12x), whose device backtrack pool is O(sm_count)
        rather than O(B * n * K)."""
        if not X.is_cuda:
            return False
        if self.syav_fused_ok(X, keep):
            return True
        if self.is_split and (self.q2_fused_ok(X, keep) or self.sm12x_ok(X, keep)):
            return True
        return False

    def ldlq_fused_ok(self, X_raw, keep=None) -> bool:
        """True when row-major 16x16 LDLQ fused scale/encode/dequant/diff kernel can run directly on ``X_raw``."""
        if not (X_raw.is_cuda and X_raw.dtype == torch.float32):
            return False
        if self.is_fitq2:
            if self.kernel != "auto":
                return False
            if max_smem_optin(X_raw.device) < FITQ2_FUSED_MAX_SMEM_BYTES:
                return False
            if X_raw.dim() != 2 or X_raw.shape[1] != 16 or X_raw.shape[0] <= 0 or (X_raw.shape[0] % 16) != 0:
                return False
            K_eff = self.keep if keep is None else int(keep)
            if not (1 <= K_eff <= 2048) or int(self.starts) not in (1, 2, 4):
                return False
            mode_id = int(self.fitq2["mode_id"])
            if self.V == 4 and mode_id in (1, 2, 3):
                return True
            if self.V == 8 and mode_id in (1, 16) and int(self.L) == 32 and int(self.f_bits) == 0:
                return True
            if self.V == 16 and mode_id in (17, 19) and int(self.L) == 32 and int(self.f_bits) == 0:
                return True
            return False
        if self.V != 4:
            return False
        if X_raw.dim() == 2:
            if X_raw.shape[1] != 16 or X_raw.shape[0] <= 0 or (X_raw.shape[0] % 16) != 0:
                return False
            B = X_raw.shape[0] // 16
        elif X_raw.dim() == 3:
            if X_raw.shape[0] <= 0 or X_raw.shape[1] != 16 or X_raw.shape[2] != 16:
                return False
            B = X_raw.shape[0]
        else:
            return False
        # Reuse existing dispatch guards on a zero-cost shape proxy (n=64)
        class _ShapeProxy:
            is_cuda = True
            is_mps = False
            shape = (B, 64, 4)
            device = X_raw.device
        proxy = _ShapeProxy()
        if self._remote_eligible(proxy, keep):
            return False
        return self.uses_bounded_bt(proxy, keep)

    def encode_ldlq_fused(
        self,
        X_raw: torch.Tensor,
        s_row: torch.Tensor,
        *,
        out_dec: torch.Tensor | None = None,
        diff_out: torch.Tensor | None = None,
        keep: int | None = None,
    ) -> torch.Tensor:
        """Fused row-major 16x16 LDLQ scale (``__fdiv_rn``), 2-pass trellis encode, scaled dequant
        (``__fmul_rn`` into ``out_dec``), optional fused ``diff_out`` (``__fsub_rn(X_raw, out_dec)``),
        and 1-sync device ``status_acc`` across all 7 FITQ 1.0 codes. Preserves standing spot-checks."""
        K = keep or self.keep
        B = (X_raw.shape[0] // 16) if X_raw.dim() == 2 else X_raw.shape[0]
        n_steps = 256 // self.V
        ctx = current_deferred_status()
        acc = ctx.status_acc_for(X_raw.device, self.name, self.end) if ctx is not None else None
        if self.is_fitq2:
            f2 = self.fitq2
            mode_id = int(f2["mode_id"])
            ext_name = (
                "fitq2_v4_fused" if self.V == 4 else
                ("fitq2_v8_fused" if self.V == 8 else "fitq2_v16_fused")
            )
            st, status = load(ext_name).encode_tiles_ldlq(
                X_raw, s_row, int(K), int(self.starts),
                mode_id, int(self.V), int(self.L), int(self.kS_c),
                int(self.f_bits), int(self.sc), int(self.delta), int(f2["max_c"]),
                float(self.centre), float(self.unit),
                out_dec, diff_out, acc,
            )
        elif not self.is_split:
            st, status = load("hx_syav_fused").encode_tiles_ldlq(
                X_raw, s_row, self.kS, K, self.C0, self.C1, self.fv, self.centre, self.unit,
                out_dec, diff_out, acc,
            )
        elif self.is_q2:
            st, status = load("hx_pmsplit_q2_fused").encode_tiles_ldlq(
                X_raw, s_row, self.f_bits, self.sc, self.delta, K, self.fv, self.centre, self.unit,
                out_dec, diff_out, acc,
            )
        else:
            st, status = load("hx_pmsplit_sm12x").encode_tiles_ldlq(
                X_raw, s_row, self.f_bits, self.sc, self.delta, K, self.fv, self.centre, self.unit,
                out_dec, diff_out, acc,
            )
        if acc is None and bool((status != 0).any()):
            _check_status(status, f"{self.name} pass 2 ({self.end})")

        with _STATE_LOCK:
            c = self.stats["calls"]
        spot_may_run = (
            (SPOT_RULE == "seqhash" and bool(SPOT_EVERY))
            or (SPOT_RULE != "seqhash" and bool(SPOT_CALLS) and ((c + SPOT_SEED) % SPOT_CALLS == 0))
        )
        i = None
        X_scaled = None
        if spot_may_run and self._spot_eligible_cached(X_raw.device):
            if SPOT_RULE == "seqhash":
                X_scaled = (X_raw.reshape(B, 16, 16) / s_row.reshape(B, 16, 1)).reshape(B, n_steps, self.V)
                i = self._spot_check_indices(X_scaled, c)
            else:
                gen = torch.Generator().manual_seed(SPOT_SEED + c)
                i = torch.randperm(B, generator=gen)[:SPOT_SEQS].to(X_raw.device)
        if i is not None:
            if X_scaled is None:
                Xr3 = X_raw.reshape(B, 16, 16)
                sr3 = s_row.reshape(B, 16, 1)
                Xi = (Xr3[i] / sr3[i]).reshape(-1, n_steps, self.V)
            else:
                Xi = X_scaled[i]
            ref = self._reference()._encode(Xi, keep, None)
            with _STATE_LOCK:
                self.stats["spot_checked"] += int(i.numel())
                COUNTS["spot_checked"] += int(i.numel())
            if not torch.equal(ref, st[i]):
                with _STATE_LOCK:
                    self.stats["spot_mismatch"] += 1
                    COUNTS["spot_mismatch"] += 1
                    call_n = self.stats["calls"]
                print(f"{self.name}: SPOT-CHECK MISMATCH in call {call_n} ({B} sequences): the whole call "
                      f"re-encoded on the reference kernels", file=sys.stderr, flush=True)
                if X_scaled is None:
                    X_scaled = (X_raw.reshape(B, 16, 16) / s_row.reshape(B, 16, 1)).reshape(B, n_steps, self.V)
                st = self._reference()._encode(X_scaled, keep, None)
                dec_s = self.decode(st).reshape(B, 16, 16) * s_row.reshape(B, 16, 1)
                if out_dec is not None:
                    out_dec.copy_(dec_s.reshape_as(out_dec))
                if diff_out is not None:
                    diff_out.copy_((X_raw.reshape(B, 16, 16) - dec_s).reshape_as(diff_out))
        with _STATE_LOCK:
            self.stats["calls"] += 1
            self.stats["seqs"] += B
            COUNTS["seqs"] += B
        return st

    def forward(self, X, start=None, end=None, par0=0, keep=None):
        """one beam pass: X [B, n, 4] -> (states [B, n] int64, status [B] int32)"""
        X = self._x4(X)
        B, n, _ = X.shape
        K = keep or self.keep
        e = torch.empty(0, dtype=torch.int32, device=X.device)
        cs = e if start is None else (start if (start.dtype == torch.int32 and start.is_contiguous()) else start.to(torch.int32).contiguous())
        ce = e if end is None else (end if (end.dtype == torch.int32 and end.is_contiguous()) else end.to(torch.int32).contiguous())
        if start is None:
            # free start = states s = u (top kS bits zero) for every group u, the value of that very state: valid for
            # any value function. free_ok marks the codes that use it by default
            assert par0 % 2 == 0, "free start needs an even first step"
        kern = self.pass_kernel(K, device=X.device)
        if kern in ("pmsplit", "pmsplit_ref"):
            ext = _load_enc("hx_pmsplit", X.device)
            fn = ext.encode_pass_ref if kern == "pmsplit_ref" else ext.encode_pass
            return fn(X, cs, ce, self.L, self.kS_c, self.f_bits, self.is_q2, self.sc, self.delta, K, par0,
                      self.fv, self.centre, self.unit)
        if kern == "pmfast32":
            st, status = _load_enc("hx_pmfast32", X.device).encode_pass(
                X, cs, ce, self.L, self.kS, K, par0, self.C0, self.C1,
                self.em, self.esh, self.oadd | ((self.oam & M32) << 8),
                self.XR, self.xre, self.x17, self.centre, self.unit, self.fv)
            return self._trunc_rerun(X, cs, ce, K, par0, st, status)
        return self._forward_generic(X, cs, ce, K, par0)

    def forward_pass1_overlap(self, X, start=None, h=None, par0=0, keep=None):
        """Pass-1 overlap-only beam pass (zero [B, n, K] backtrack table, zero Pass-1 fine-bit decode):
        X [B, n, 4] -> (overlap [B] int32 == us[h - 1], status [B] int32)."""
        X = self._x4(X)
        B, n, _ = X.shape
        h = (n // 2) if h is None else int(h)
        if not (1 <= h < n):
            raise ValueError(f"{self.name}: pass1 overlap requires 1 <= h < n (got h={h}, n={n})")
        K = keep or self.keep
        if not X.is_cuda:
            # Metal MPS extensions expose encode_pass / forward (no separate overlap-only entrypoint);
            # fall back cleanly to standard Pass-1 forward and extract the identical midpoint group.
            st1, s1 = self.forward(X, start=start, end=None, par0=par0, keep=K)
            ks_step = self.kS_c if self.is_split else self.kS
            ov = (((st1[:, h] & M32) >> ks_step) & self.maskG).to(torch.int32).contiguous()
            return ov, s1
        e = torch.empty(0, dtype=torch.int32, device=X.device)
        cs = e if start is None else (start if (start.dtype == torch.int32 and start.is_contiguous()) else start.to(torch.int32).contiguous())
        if start is None:
            assert par0 % 2 == 0, "free start needs an even first step"
        kern = self.pass_kernel(K)
        if kern in ("pmsplit", "pmsplit_ref"):
            ext = load("hx_pmsplit")
            fn = ext.encode_pass1_overlap_ref if kern == "pmsplit_ref" else ext.encode_pass1_overlap
            return fn(X, cs, h, self.L, self.kS_c, self.f_bits, self.is_q2, self.sc, self.delta, K, par0,
                      self.fv, self.centre, self.unit)
        if kern == "pmfast32":
            ov, status = load("hx_pmfast32").encode_pass1_overlap(
                X, cs, h, self.L, self.kS, K, par0, self.C0, self.C1,
                self.em, self.esh, self.oadd | ((self.oam & M32) << 8),
                self.XR, self.xre, self.x17, self.centre, self.unit, self.fv,
            )
            return self._trunc_rerun_overlap(X, cs, h, K, par0, ov, status)
        return self._forward_generic_pass1_overlap(X, cs, h, K, par0)

    def _trunc_rerun_overlap(self, X, cs, h, K, par0, ov, status):
        """Re-run truncated sequences on pm_viterbi's overlap-only Pass-1 kernel when --trunc-rerun pm_viterbi is set."""
        i = self._trunc_rows(status, "beam pass")
        if i is not None:
            ov[i], status[i] = self._forward_generic_pass1_overlap(
                X[i].contiguous(), cs[i].contiguous() if cs.numel() else cs, h, K, par0
            )
        return ov, status

    def _forward_generic_pass1_overlap(self, X, cs, h, K, par0):
        """pm_viterbi's Pass-1 overlap-only anc[K] forward -> (overlap [B] int32, status [B] int32)."""
        return load("hx_pmvit").forward_pass1_overlap(
            X.float().contiguous(), cs, h, self.L, self.kS, K, par0,
            *self._args(), self.centre, self.unit, 4.0,
        )

    def _trunc_rows(self, status, what: str):
        """Indices of a fast kernel's sequences with a truncated candidate buffer (status <= -100000: pathological ties
        at the threshold after its 24 candidate passes) to re-run on pm_viterbi, or None (none, or --trunc-rerun off:
        the status stays and _check_status raises)."""
        if TRUNC_RERUN != "pm_viterbi":
            return None
        bad = (status <= -100000) & (status != -999999)
        if not bool(bad.any()):
            return None
        i = bad.nonzero().flatten()
        n_r = int(i.numel())
        with _STATE_LOCK:
            self.stats["trunc_reruns"] += n_r
            COUNTS["trunc_reruns"] += n_r
            tot_r = self.stats["trunc_reruns"]
        print(f"pmvit: {self.name} {what}: {n_r} sequence(s) truncated under ties, re-run on pm_viterbi "
              f"(--trunc-rerun pm_viterbi; {tot_r} in this process)", file=sys.stderr, flush=True)
        return i

    def _trunc_rerun(self, X, cs, ce, K, par0, st, status):
        """A fast kernel's truncated sequences (_trunc_rows) re-run through pm_viterbi, the reference those kernels
        equal bit for bit whenever neither truncates (its own pass schedule). A truncation there too
        stays a hard error (_check_status)."""
        i = self._trunc_rows(status, "beam pass")
        if i is not None:
            st[i], status[i] = self._forward_generic(X[i].contiguous(), cs[i].contiguous() if cs.numel() else cs,
                                                     ce[i].contiguous() if ce.numel() else ce, K, par0)
        return st, status

    def _forward_generic(self, X, cs, ce, K, par0):
        """pm_viterbi's pass + backtrack -> (states [B, n] int64, status [B] int32)"""
        gl, gp, status, _ = _load_enc("hx_pmvit", X.device).forward(X.float().contiguous(), cs, ce, self.L, self.kS, K,
                                                                    par0, *self._args(), self.centre, self.unit, 4.0)
        return self._backtrack(gl, gp, cs, X.shape[1]), status

    def _backtrack(self, gl, gp, cs, n):
        """states [B, n] int64 of the best path from a pass's kept groups gl and parents gp (pm_viterbi's layout)"""
        B = gl.shape[0]
        j = torch.zeros(B, dtype=torch.long, device=gl.device)
        ar = torch.arange(B, device=gl.device)
        us = torch.empty(B, n, dtype=torch.long, device=gl.device)
        for t in range(n - 1, -1, -1):
            us[:, t] = gl[ar, t, j].long() & M32
            j = gp[ar, t, j].long() & 0xFFFF
        # free start: s_0 = u_0 (top bits zero), i.e. predecessor group u_0 >> kS; constrained: the start group
        g0 = (cs.long() & self.maskG) if cs.numel() else (us[:, 0] >> self.kS)
        prev = torch.cat([g0[:, None], us[:, :-1]], 1)
        return ((prev << self.kS) | (us & ((1 << self.kS) - 1))) & self.maskL

    def forward_widen(self, X, g, par0=0, keep=None):
        """pass 2 with CodeUnify's widened closure (codeunify/pq_fam.py): start group g, path ends in group g; at step
        n-1-j only symbols whose low c_j = min(kS, LG - j kS) bits equal bits [j kS, j kS + c_j) of g, and before such a
        step keep keep << c_j groups (equal expansions). The kernel runs steps 0 .. T-1 (T = n-1-J, J = ceil(LG / kS)),
        returning its kept groups and path costs; the J + 1 closure steps follow torch's rule (_forward_widen_torch,
        the reference) or, where close_ok, the same rule on the GPU (close_widen; bit-identical states).
        Returns (states [B, n] int64, status)."""
        K = keep or self.keep
        plan = self.widen_kernel(K, device=X.device)
        if plan.endswith("torch widened closure"):
            return self._forward_widen_torch(X, g, par0, keep)
        X = self._x4(X)
        n = X.shape[1]
        J = -(-self.LG // self.kS)
        T = n - 1 - J
        assert T >= 1, "sequence too short for the closure"
        Xf = X.float().contiguous()
        g32 = g.to(torch.int32).contiguous()
        e0 = torch.empty(0, dtype=torch.int32, device=X.device)
        if plan.startswith("pmfast32"):
            gl, gp, status, gc = _load_enc("hx_pmfast32", X.device).encode_raw(
                Xf[:, :T].contiguous(), g32, e0, self.L, self.kS, K,
                par0, self.C0, self.C1, self.em, self.esh,
                self.oadd | ((self.oam & M32) << 8), self.XR,
                self.xre, self.x17, self.centre, self.unit, self.fv)
            i = self._trunc_rows(status, "widened closure")   # as _trunc_rerun (same raw outputs)
            if i is not None:
                gl[i], gp[i], status[i], gc[i] = _load_enc("hx_pmvit", X.device).forward(
                    Xf[i, :T].contiguous(), g32[i].contiguous(), e0, self.L, self.kS, K, par0, *self._args(),
                    self.centre, self.unit, 4.0)
        else:
            gl, gp, status, gc = _load_enc("hx_pmvit", X.device).forward(
                Xf[:, :T].contiguous(), g32, e0, self.L, self.kS, K, par0,
                *self._args(), self.centre, self.unit, 4.0)
        _check_status(status, f"{self.name} widened closure, kernel part")
        st, s2 = _load_enc("hx_pmvit", X.device).close_widen(
            Xf, g32, gl, gp, gc, self.L, self.kS, K, par0, *self._args(),
            self.centre, self.unit)
        if bool((s2 != 0).any()):
            raise KernelStatusError(f"{self.name} widened closure: no finite path ends in the start group")
        return st, s2

    def _forward_widen_torch(self, X, g, par0=0, keep=None):
        """the reference widened pass 2: pm_viterbi for steps 0 .. T-1, the J + 1 closure steps dense over the 2^LG
        groups in torch."""
        X = self._x4(X)
        B, n, _ = X.shape
        K = keep or self.keep
        kS, LG, dev = self.kS, self.LG, X.device
        J = -(-LG // kS)
        T = n - 1 - J
        assert T >= 1, "sequence too short for the closure"
        Xf = X.float().contiguous()
        e0 = torch.empty(0, dtype=torch.int32, device=dev)
        ext = _load_enc("hx_pmvit", dev)
        gl, gp, status, gc = ext.forward(Xf[:, :T].contiguous(), g.to(torch.int32).contiguous(), e0, self.L, kS, K,
                                         par0, *self._args(), self.centre, self.unit, 4.0)
        _check_status(status, f"{self.name} widened closure, kernel part")
        tail = torch.empty(B, J + 1, dtype=torch.long, device=dev)   # states at steps T .. n-1
        kT = torch.empty(B, dtype=torch.long, device=dev)            # kernel kept index (step T-1) the path leaves
        R, NG = 1 << kS, 1 << LG
        bc = max(1, min(B, (1 << 24) // max(K << kS, NG)))
        for b0 in range(0, B, bc):
            sl = slice(b0, min(B, b0 + bc))
            nb = sl.stop - b0
            kM = gc[sl]
            kg = torch.where(torch.isfinite(kM), gl[sl, T - 1].long() & M32, torch.zeros_like(kM, dtype=torch.long))
            ge = g[sl].long() & self.maskG
            hist = []
            for t in range(T, n):
                j = n - 1 - t
                c = min(kS, LG - j * kS)
                if c > 0:
                    hi = torch.arange(1 << (kS - c), device=dev)
                    sym = (hi[None] << c) | ((ge >> (j * kS)) & ((1 << c) - 1))[:, None]       # [nb, ns]
                else:
                    sym = torch.arange(R, device=dev)[None].expand(nb, R)
                ns = sym.shape[1]
                s = (((kg[:, :, None] << kS) | sym[:, None, :]) & self.maskL).reshape(nb, -1)   # [nb, kc * ns]
                q = ext.decode(s.reshape(-1, 1).contiguous(), (t + par0) & 3, *self._args())
                v = (q.float() - self.centre) * self.unit
                err = ((Xf[sl, t][:, None, :] - v.view(nb, -1, 4)) ** 2).sum(-1)
                cost = (kM[:, :, None] + err.view(nb, -1, ns)).view(nb, -1)
                h = s & self.maskG
                D = torch.full((nb, NG), math.inf, device=dev)
                D.scatter_reduce_(1, h, cost, "amin")
                m = cost.shape[1]
                fl = torch.arange(m, device=dev).expand(nb, m)
                P = torch.full((nb, NG), m - 1, dtype=torch.long, device=dev)
                P.scatter_reduce_(1, h, torch.where(cost == D.gather(1, h), fl, m - 1), "amin")   # ties: first
                if j == 0:
                    best = P.gather(1, ge[:, None])
                    if not bool(torch.isfinite(D.gather(1, ge[:, None])).all()):
                        raise KernelStatusError(f"{self.name} widened closure: no finite path ends in the start group")
                    tail[sl, J] = s.gather(1, best)[:, 0]
                    k = best[:, 0] // ns
                    break
                cn = max(0, min(kS, LG - (j - 1) * kS))      # constrained bits of the next step: widen by 2^cn
                Mv, idx = torch.topk(D, min(K << cn, NG), dim=1, largest=False, sorted=True)
                pf = P.gather(1, idx)
                hist.append((s.gather(1, pf), pf // ns))
                kg, kM = idx, Mv
            for i in range(J - 1, -1, -1):
                sts, par = hist[i]
                tail[sl, i] = sts.gather(1, k[:, None])[:, 0]
                k = par.gather(1, k[:, None])[:, 0]
            kT[sl] = k
        ar = torch.arange(B, device=dev)
        us = torch.empty(B, T, dtype=torch.long, device=dev)
        j = kT
        for t in range(T - 1, -1, -1):
            us[:, t] = gl[ar, t, j].long() & M32
            j = gp[ar, t, j].long() & 0xFFFF
        prev = torch.cat([(g.long() & self.maskG)[:, None], us[:, :-1]], 1)
        st = torch.cat([((prev << kS) | (us & (R - 1))) & self.maskL, tail], 1)
        return st, status

    def _spot_eligible_cached(self, device: torch.device) -> bool:
        if self.kernel == "generic":
            return False
        key = (device.type, device.index, self.kernel)
        cache = getattr(self, "_spot_ok_cache", None)
        if cache is None:
            cache = {}
            self._spot_ok_cache = cache
        res = cache.get(key)
        if res is not None:
            return res
        ok = self.kernel_plan() != self._reference().kernel_plan()
        if ok and self.is_fitq2 and device.type == "cuda" and max_smem_optin(device) < FITQ2_REF_SMEM_BYTES:
            ok = False
        cache[key] = ok
        return ok

    def _spot_check_indices(self, X, call_n: int):
        if not self._spot_eligible_cached(X.device):
            return None
        if SPOT_RULE == "seqhash":
            if SPOT_EVERY:
                h = seq_hash(X)
                i = (h % SPOT_EVERY == 0).nonzero().flatten()
                if SPOT_LOG and i.numel():
                    with _STATE_LOCK:
                        with open(SPOT_LOG, "a") as f:
                            f.write("".join(f"{v}\n" for v in h[i].tolist()))
                if i.numel():
                    return i
            return None
        if SPOT_CALLS and (call_n + SPOT_SEED) % SPOT_CALLS == 0:
            gen = torch.Generator().manual_seed(SPOT_SEED + call_n)
            return torch.randperm(X.shape[0], generator=gen)[:SPOT_SEQS].to(X.device)
        return None

    def _finish_encode_spot_check(self, X, st, keep, info):
        """Run standing spot-check on a completed encode; returns (states, reencoded_on_ref)."""
        with _STATE_LOCK:
            c = self.stats["calls"]
        i = self._spot_check_indices(X, c)
        reencoded = False
        if i is not None:
            B = X.shape[0]
            ref = self._reference()._encode(X[i], keep, None)
            with _STATE_LOCK:
                self.stats["spot_checked"] += int(i.numel())
                COUNTS["spot_checked"] += int(i.numel())
            if not torch.equal(ref, st[i]):
                with _STATE_LOCK:
                    self.stats["spot_mismatch"] += 1
                    COUNTS["spot_mismatch"] += 1
                    call_n = self.stats["calls"]
                print(f"{self.name}: SPOT-CHECK MISMATCH in call {call_n} ({B} sequences): the whole call "
                      f"re-encoded on the reference kernels", file=sys.stderr, flush=True)
                st = self._reference()._encode(X, keep, info)
                reencoded = True
        with _STATE_LOCK:
            self.stats["calls"] += 1
            self.stats["seqs"] += X.shape[0]
            COUNTS["seqs"] += X.shape[0]
        return st, reencoded

    def encode(self, X, tailbite=True, keep=None, info=None):
        """tail-biting encode: pass 1 on the sequence rolled by n/2 (free start when the first (even) value depends
        on the group only, else from group 0), overlap = the group at the rolled position n/2; pass 2 with start =
        end = overlap under self.end ('constrained' beam end or 'widened' closure).

        Standing spot-check of the fast kernels: every SPOT_CALLS-th call, a seeded sample
        of up to SPOT_SEQS sequences is re-encoded on the reference kernels (kernel 'generic': pm_viterbi + the torch
        widened closure) and compared state for state; a mismatch re-encodes the whole call on the reference, is
        logged on stderr and counted (stats / COUNTS spot_checked, spot_mismatch: per layer in the file meta)."""
        if not tailbite:
            raise ValueError("the file format stores tail-biting streams only")
        st = self._encode(X, keep, info)
        st, _ = self._finish_encode_spot_check(X, st, keep, info)
        return st

    def _remote_eligible(self, X, keep=None) -> bool:
        """True when opt-in remote worker offload is configured and eligible for this call."""
        if self.is_fitq2:
            return False
        if (
            X.shape[0] < 32
            or not (X.is_mps or X.is_cuda)
            or not (os.environ.get("FITQ_REMOTE_CONF", "").strip() or os.environ.get("FITQ_REMOTE_PMSPLIT", "").strip())
        ):
            return False
        K_eff = self.keep if keep is None else int(keep)
        if K_eff <= 0:
            raise ValueError(f"{self.name}: keep must be positive, got {K_eff}")
        if not (
            (self.is_split and self.end == "constrained" and self.kernel != "generic")
            or (
                (not self.is_split)
                and self.syav_fast_ok()
                and self.pass_kernel(K_eff, device=X.device) == "pmfast32"
                and K_eff <= 2048
                and X.shape[1] <= 2048
            )
        ):
            return False
        from fitq.convert.enc.remote_pmsplit import get_eligible_specs

        return bool(get_eligible_specs(self, K_eff))

    def encode_and_decode(self, X, tailbite=True, keep=None, info=None):
        """Tail-biting encode returning ``(states, decoded)`` in one fused kernel pass across all 7 FITQ 1.0
        codes (``syav_fused``, ``pmsplit_q2_fused``, ``pmsplit_sm12x``) without launching a separate
        ``decode(states)`` kernel. Preserves standing spot-check fallback and falls back cleanly to
        ``self.decode(states)`` on non-fused paths."""
        if not tailbite:
            raise ValueError("the file format stores tail-biting streams only")
        out_dec = None
        if info is None and self.uses_bounded_bt(X, keep) and not self._remote_eligible(X, keep):
            Xf = self._x4(X)
            out_dec = torch.empty_like(Xf)
            st = self._encode(Xf, keep, None, out_dec=out_dec)
            st, reencoded = self._finish_encode_spot_check(X, st, keep, None)
            if reencoded:
                out_dec = self.decode(st)
            elif self.V < 4:
                out_dec = out_dec[..., :self.V]
            if out_dec.dtype != X.dtype:
                out_dec = out_dec.to(X.dtype)
            return st, out_dec
        st = self.encode(X, tailbite=True, keep=keep, info=info)
        out = self.decode(st)
        if out.dtype != X.dtype:
            out = out.to(X.dtype)
        return st, out

    def _reference(self):
        """this code on the reference kernels (kernel 'generic'), made once (thread-safe)"""
        ref = self._ref
        if ref is None:
            with _STATE_LOCK:
                ref = self._ref
                if ref is None:
                    ref = copy.copy(self)
                    ref.kernel = "generic"
                    ref.stats = dict(self.stats)
                    ref._spot_ok_cache = {}
                    ref._fitq2_smem_ok_cache = {}
                    ref._ref = ref
                    self._ref = ref
        return ref

    def _encode(self, X, keep, info, out_dec=None, _allow_remote=True):
        ctx = current_deferred_status()
        n = X.shape[1]
        if self.is_fitq2:
            if n < self.phases or (n % self.phases):
                raise ValueError(f"{self.name}: ring length {n} steps must be a positive multiple of phase period {self.phases}")
        else:
            h = n // 2
            if h % self.phases:
                raise ValueError(f"{self.name}: roll by {h} steps would change the step phase (period {self.phases})")
        K_eff = self.keep if keep is None else int(keep)
        if K_eff <= 0:
            raise ValueError(f"{self.name}: keep must be positive, got {K_eff}")
        if self.is_fitq2:
            f2 = self.fitq2
            mode_id = int(f2["mode_id"])
            if X.is_mps:
                st, status = _load_enc("fitq2_enc", X.device).encode_tiles(
                    X.float().contiguous(),
                    int(K_eff),
                    int(self.starts),
                    mode_id,
                    int(self.V),
                    int(self.L),
                    int(self.kS_c),
                    int(self.f_bits),
                    int(self.sc),
                    int(self.delta),
                    int(f2["max_c"]),
                    float(self.centre),
                    float(self.unit),
                )
            elif X.is_cuda:
                ext_name = self._fitq2_fused_ext(K_eff, n) or "fitq2_enc"
                smem_cache = getattr(self, "_fitq2_smem_ok_cache", None)
                if smem_cache is None:
                    smem_cache = {}
                    self._fitq2_smem_ok_cache = smem_cache
                smem_key = (X.device.index, ext_name)
                if not smem_cache.get(smem_key):
                    if ext_name == "fitq2_enc":
                        _check_fitq2_ref_smem(X.device, self.name)
                    elif max_smem_optin(X.device) < FITQ2_FUSED_MAX_SMEM_BYTES:
                        raise RuntimeError(
                            f"{self.name}: compact fused FITQ 2.0-dev encoder ({ext_name}) requires up to "
                            f"{FITQ2_FUSED_MAX_SMEM_BYTES} B dynamic shared memory, exceeding device limit "
                            f"({max_smem_optin(X.device)} B)"
                        )
                    smem_cache[smem_key] = True
                st, status = load(ext_name).encode_tiles(
                    X.float().contiguous(),
                    int(K_eff),
                    int(self.starts),
                    mode_id,
                    int(self.V),
                    int(self.L),
                    int(self.kS_c),
                    int(self.f_bits),
                    int(self.sc),
                    int(self.delta),
                    int(f2["max_c"]),
                    float(self.centre),
                    float(self.unit),
                )
            else:
                raise RuntimeError(f"{self.name}: FITQ 2.0-dev encoder requires a CUDA, ROCm, or Apple Silicon MPS device")
            if ctx is not None:
                ctx.record_enc(self.name, self.end, status, status)
            elif bool((status != 0).any()):
                _check_status(status, f"{self.name} pass 2 ({self.end})")
            return st
        if _allow_remote and info is None and out_dec is None and self._remote_eligible(X, K_eff):
            from fitq.convert.enc.remote_pmsplit import (
                RPC_TIMEOUT_S,
                submit_remote_multi,
                update_adaptive_frac_multi,
            )

            X4 = self._x4(X).contiguous()
            if not bool(torch.isfinite(X4).all()):
                return self._encode(X4, keep, None, out_dec=None, _allow_remote=False)
            mid0, rem_tasks = submit_remote_multi(X4, self, K_eff)
            if rem_tasks:
                t_loc0 = time.perf_counter()
                st_l = self._encode(X4[:mid0].contiguous(), keep, None, out_dec=None, _allow_remote=False)
                if X.is_mps:
                    torch.mps.synchronize()
                elif X.is_cuda:
                    torch.cuda.synchronize(X.device)
                t_loc = time.perf_counter() - t_loc0
                st_parts = [st_l]
                rem_stats = []
                all_ok = True
                wait_timeout = RPC_TIMEOUT_S + 30.0
                for s_lo, s_hi, fut in rem_tasks:
                    try:
                        res = fut.result(timeout=wait_timeout) if fut is not None else None
                    except Exception:
                        res = None
                    if res is not None:
                        st_r, s1_r, s2_r, rpc_dt = res
                        if bool(((s1_r != 0) | (s2_r != 0)).any()):
                            all_ok = False
                            st_r = self._encode(X4[s_lo:s_hi].contiguous(), keep, None, out_dec=None, _allow_remote=False)
                        else:
                            st_r = st_r.to(X.device)
                            rem_stats.append((getattr(fut, "_rem_addr", "?"), s_hi - s_lo, rpc_dt))
                    else:
                        all_ok = False
                        st_r = self._encode(X4[s_lo:s_hi].contiguous(), keep, None, out_dec=None, _allow_remote=False)
                    st_parts.append(st_r)
                if all_ok and rem_stats and mid0 > 0:
                    update_adaptive_frac_multi(self.name, K_eff, mid0, t_loc, rem_stats)
                return torch.cat(st_parts, dim=0)
        if info is None and self.syav_fused_ok(X, keep):
            acc = ctx.status_acc_for(X.device, self.name, self.end) if ctx is not None else None
            st, s1, s2 = self._encode_syav_fused(X, K_eff, out_dec=out_dec, status_acc=acc)
            if s1 is not None:
                if ctx is not None:
                    ctx.record_enc(self.name, self.end, s1, s2)
                elif bool((s1 | s2).any()):
                    _check_status(s1, f"{self.name} pass 1")
                    _check_status(s2, f"{self.name} pass 2 ({self.end})")
            return st
        in_kernel_fin = (
            X.is_cuda
            and (
                self.is_split
                or (
                    self.syav_fast_ok()
                    and self.pass_kernel(K_eff, device=X.device) == "pmfast32"
                    and K_eff <= 2048
                    and X.shape[1] <= 2048
                )
            )
        )
        if not in_kernel_fin:
            fin_x = torch.isfinite(X).all()
            if ctx is not None:
                ctx.record_nonfinite(
                    fin_x,
                    f"{self.name}: non-finite targets (NaN / inf) in this call",
                    exc_cls=KernelStatusError,
                )
            elif not bool(fin_x):
                raise KernelStatusError(f"{self.name}: non-finite targets (NaN / inf) in this call")
        ks_step = self.kS_c if self.is_split else self.kS
        if info is None and self.is_split and self.q2_fused_ok(X, keep):
            acc = ctx.status_acc_for(X.device, self.name, self.end) if ctx is not None else None
            st, s1, s2 = self._encode_q2_fused(X, keep or self.keep, out_dec=out_dec, status_acc=acc)
        elif info is None and self.is_split and self.sm12x_ok(X, keep):
            acc = ctx.status_acc_for(X.device, self.name, self.end) if ctx is not None else None
            st, s1, s2 = self._encode_sm12x(X, keep or self.keep, out_dec=out_dec, status_acc=acc)
        # Win #2: 2-stream micro-batch Pass-1/Pass-2 pipelining (B/2 + B/2) on solo CUDA split calls (B >= 256)
        # hides Wave-4 tail bubbles while keeping 100% bit-exact independent sequence outputs!
        elif (
            self.is_split
            and X.is_cuda
            and X.shape[0] >= 256
            and info is None
            and h >= 1
            and ctx is not None
            and ctx.allow_split_microbatch
        ):
            dev = X.device
            mid = X.shape[0] // 2
            X0, X1 = X[:mid], X[mid:]
            cur = torch.cuda.current_stream(dev)
            st_a, st_b = _get_split_streams(dev)
            st_a.wait_stream(cur)
            st_b.wait_stream(cur)
            X0.record_stream(st_a)
            X1.record_stream(st_b)
            with torch.cuda.stream(st_a):
                z0 = None if self.free_ok else torch.zeros(mid, dtype=torch.int32, device=dev)
                o0, err1_0 = self.forward_pass1_overlap(torch.roll(X0, h, dims=1), z0, h, keep=keep)
            with torch.cuda.stream(st_b):
                z1 = None if self.free_ok else torch.zeros(X.shape[0] - mid, dtype=torch.int32, device=dev)
                o1, err1_1 = self.forward_pass1_overlap(torch.roll(X1, h, dims=1), z1, h, keep=keep)
            with torch.cuda.stream(st_a):
                st_0, err2_0 = (
                    self.forward_widen(X0, o0, keep=keep)
                    if self.end == "widened"
                    else self.forward(X0, o0, o0, keep=keep)
                )
            with torch.cuda.stream(st_b):
                st_1, err2_1 = (
                    self.forward_widen(X1, o1, keep=keep)
                    if self.end == "widened"
                    else self.forward(X1, o1, o1, keep=keep)
                )
            cur.wait_stream(st_a)
            cur.wait_stream(st_b)
            for _t in (st_0, err1_0, err2_0, st_1, err1_1, err2_1):
                _t.record_stream(cur)
            st = torch.cat((st_0, st_1), dim=0)
            s1 = torch.cat((err1_0, err1_1), dim=0)
            s2 = torch.cat((err2_0, err2_1), dim=0)
        else:
            if info is None and h >= 1 and X.is_cuda:
                z = None if self.free_ok else torch.zeros(X.shape[0], dtype=torch.int32, device=X.device)
                o, s1 = self.forward_pass1_overlap(torch.roll(X, h, dims=1), z, h, keep=keep)
                if not self.is_split and ctx is None:
                    _check_status(s1, f"{self.name} pass 1")
                o_in = o
            else:
                z_dt = torch.int32 if self.is_split else torch.long
                z = None if self.free_ok else torch.zeros(X.shape[0], dtype=z_dt, device=X.device)
                st1, s1 = self.forward(torch.roll(X, h, dims=1), z, keep=keep)
                if not self.is_split and ctx is None:
                    _check_status(s1, f"{self.name} pass 1")
                o = ((st1[:, h] & M32) >> ks_step) & self.maskG
                o_in = o.to(torch.int32) if (self.is_split and info is None) else o
            if self.end == "widened":
                st, s2 = self.forward_widen(X, o_in, keep=keep)
            else:
                st, s2 = self.forward(X, o_in, o_in, keep=keep)
        if s1 is not None:
            if ctx is not None:
                ctx.record_enc(self.name, self.end, s1, s2)
            elif bool((s1 | s2).any()):
                _check_status(s1, f"{self.name} pass 1")
                _check_status(s2, f"{self.name} pass 2 ({self.end})")
        if info is not None:
            info.update(o=o, pass1=st1)
        return st

    def qbytes(self, st, par0=0):
        if self.is_fitq2:
            f2 = self.fitq2
            if st.is_cuda or st.is_mps:
                return _load_enc("fitq2_enc", st.device).decode(
                    st.contiguous(), int(par0), int(f2["mode_id"]), int(self.V),
                    int(self.f_bits), int(self.sc), int(self.delta),
                ).long()
            n = st.shape[-1]
            out = torch.empty(*st.shape, self.V, dtype=torch.long, device=st.device)
            for ph in range(4):
                idx = torch.arange(ph, n, 4, device=st.device)
                out[..., idx, :] = qbytes_ref(st[..., idx], (ph + par0) & 3, self)
            return out
        if self.is_split:
            if st.is_cuda or st.is_mps:
                return _load_enc("hx_pmsplit", st.device).decode(
                    st.contiguous(), par0, self.is_q2, self.sc, self.delta, self.fv).long()
            n = st.shape[-1]
            out = torch.empty(*st.shape, 4, dtype=torch.long, device=st.device)
            for ph in range(4):
                idx = torch.arange(ph, n, 4, device=st.device)
                out[..., idx, :] = qbytes_ref(st[..., idx], (ph + par0) & 3, self)
            return out
        return _load_enc("hx_pmvit", st.device).decode(st.contiguous(), par0, *self._args()).long()[..., :self.V]

    def decode(self, st, par0=0):
        return (self.qbytes(st, par0).float() - self.centre) * self.unit

    def bp_bytes_per_seq(self, n):
        return n * self.keep * 6 + n * 32

    def describe(self) -> dict:
        return dict(kind="pm", name=self.name, mode=self.mode, L=self.L, kS=self.kS, V=self.V, keep=self.keep,
                    centre=self.centre, unit=self.unit, end=self.end, kernel=self.kernel, plan=self.kernel_plan())

    class _CheckTailbiting:
        """Descriptor allowing both ``PMCode.check_tailbiting(states, kS, L)`` and ``pm.check_tailbiting(states, ...)``.
        Handles FITQ 1.0 split-trellis (mode 8) automatically by masking low 32 bits (coarse state) and shifting by ``kS_c``."""

        def __get__(self, inst, owner=None):
            def _check(states, kS=None, L=None, *, is_split: bool | None = None):
                split = bool(getattr(inst, "is_split", False) or getattr(inst, "is_fitq2", False)) if is_split is None else bool(is_split)
                if split:
                    use_kS = inst.kS_c if (inst is not None and (kS is None or kS == inst.kS)) else kS
                    use_L = inst.L if (inst is not None and L is None) else L
                    s = states & M32
                else:
                    use_kS = inst.kS if (inst is not None and kS is None) else kS
                    use_L = inst.L if (inst is not None and L is None) else L
                    s = states
                LG = use_L - use_kS
                prev = torch.roll(s, 1, dims=1)
                return bool(((s >> use_kS) == (prev & ((1 << LG) - 1))).all())
            return _check

    check_tailbiting = _CheckTailbiting()


# ------------------------------------------------------------------------------------------------ references (torch)
def mul32(x, C):
    lo, hi = x & 0xFFFF, x >> 16
    return (lo * C + ((hi * C) & 0xFFFF) * 65536) & M32


def word_ref(s, odd, code):
    """The 32-bit value word of states s (int64 tensor) at step phase `odd` (modes 5 / 8: t mod 4; else t mod 2)."""
    if code.mode == 8:   # FITQ 1.0 Option-2 V=4 split-trellis: low 32 bits = coarse state x, bits 32..47 = fine nibbles
        sp = code.split
        ph = int(odd) & 3
        x = s & M32
        fp = (s >> 32) & 0xFFFF
        A = mul32(x, sp["K0"][ph])
        c = ((A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)) & M32
        if not sp["is_q2"]:
            B = mul32(x, sp["K1"][ph])
            c = (c + (B & 0x0F0F0F0F)) & M32
        f = (fp & 0xF) | ((fp & 0xF0) << 4) | ((fp & 0xF00) << 8) | ((fp & 0xF000) << 12)
        return (sp["sc"] * c + sp["delta"] * f) & M32
    if code.mode == 5:
        e = code.es5
        r1, r2 = mul32(s, e["K"][int(odd) & 3]), mul32(s, e["C2"])
        m2 = r2 & e["M2"]
        rot = ((m2 << e["R"]) | (m2 >> (32 - e["R"]))) & M32 if e["R"] else m2
        return (mul32((rot + (r1 & e["M1"])) & M32, 0x11) + (r1 if e.get("A1") else r2)) & M32
    if code.mode == 7:   # pdf (SPEC 6.5b for pdf6 / pdf5): pm_viterbi.cu pdf_word
        prm = (code.x17 >> 16) & 0xFFFF
        kind, r, fsh = prm & 3, (prm >> 2) & 31, (prm >> 7) & 31
        y = s if kind == 0 else (((s << r) | (s >> (32 - r))) & M32 if r else s) if kind == 1 else s ^ (s >> r)
        p = mul32(y, code.C1 if int(odd) & 1 else code.C0)
        f = s >> fsh
        nb, fb, fm = (0x7, 8, 7) if (prm >> 12) & 1 else (0xF, 4, 3)
        w0 = fb * sum((p >> (8 * i)) & nb for i in range(4)) + (f & fm)
        w1 = fb * sum((p >> (8 * i + 4)) & nb for i in range(4)) + ((f >> 8) & fm)
        return w0 | (w1 << 8) | (code.pad << 16) | (code.pad << 24)
    odd = int(odd) & 1
    p = mul32(s, code.C1) if odd else mul32((s >> code.esh) & code.em, code.C0)
    if odd and code.oadd:
        p = (p + mul32((s >> code.oadd) & code.oam, code.C0)) & M32
    if code.XR and (odd or code.xre):
        p = ((p << code.XR) | (p >> (32 - code.XR))) & M32 ^ p
    mode = code.mode
    if mode == 4:   # y = PRMT(s, 0, ysel) (selector nibble 4: zero byte), P = y C_parity, nibble sums
        ysel, nbm = (code.x17 >> 16) & 0xFFFF, (code.x17 >> 32) & 0xF
        y = torch.zeros_like(s)
        for k in range(4):
            b = (ysel >> (4 * k)) & 7
            if b < 4:
                y = y | (((s >> (8 * b)) & 255) << (8 * k))
        p = mul32(y, code.C1 if odd else code.C0)
        w0 = sum((p >> (8 * i)) & 15 for i in range(4) if (nbm >> i) & 1)
        w1 = sum((p >> (8 * i + 4)) & 15 for i in range(4) if (nbm >> i) & 1)
        return w0 | (w1 << 8) | (code.pad << 16) | (code.pad << 24)
    if mode == 2:
        k = (code.x17 >> 8) & 31
        return ((p & 0x0F0F0F0F) + ((((p << k) | (p >> (32 - k))) & M32 if k else p) & 0x0F0F0F0F)) & M32
    return ((p & 0x77777777) * 0x11) & M32 if mode else p


def qbytes_ref(s, odd, code):
    """u8 values [.., V] of states s at phase `odd` (pure torch, CPU: the file reader's decoder)."""
    if code.mode == 9:   # FITQ 2.0-dev unified u8 trellis (V in {4, 8, 16}, f_bits in 0..4)
        f2 = code.fitq2
        ph = int(odd) & 3
        x = s & M32
        fp = (s >> 32) & 0xFFFF
        mode_id = int(f2["mode_id"])
        k0, k1 = int(f2["K0"][ph]), int(f2["K1"][ph])
        sc, delta, f_bits = int(f2["sc"]), int(f2["delta"]), int(f2["f_bits"])
        nq = code.V // 4
        lanes = []
        for q in range(nq):
            if mode_id == 1:       # MODE_Q2 (V=4 or V=8)
                A = mul32(x, k0 if q == 0 else k1)
                cw = (A - 15 * ((A >> 4) & 0x0F0F0F0F)) & M32
            elif mode_id == 2:     # MODE_Q3 (V=4)
                A = mul32(x, k0)
                B = mul32(x, k1)
                cw = ((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B & 0x0F0F0F0F)) & M32
            elif mode_id == 3:     # MODE_Q4 (V=4)
                A = mul32(x, k0)
                B = mul32(x, k1)
                cw = ((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B - 15 * ((B >> 4) & 0x0F0F0F0F))) & M32
            elif mode_id == 16:    # MODE_U4_V8 (V=8)
                A = mul32(x, k0)
                cw = (A & 0x0F0F0F0F) if q == 0 else ((A >> 4) & 0x0F0F0F0F)
            elif mode_id == 17:    # MODE_V16_TERN (V=16)
                A = mul32(x, k0)
                S = (A - ((A >> 1) & 0x55555555)) & M32
                cw = (S >> (2 * q)) & 0x03030303
            elif mode_id == 19:    # MODE_V16_LIN (V=16)
                A = mul32(x, k0)
                cw = (A >> (2 * q)) & 0x03030303
            else:
                raise ValueError(f"{code.name}: unsupported FITQ2 coarse mode_id {mode_id}")
            for e in range(4):
                v = 4 * q + e
                cv = (cw >> (8 * e)) & 255
                if f_bits > 0 and v < 4:
                    fv = (fp >> (4 * v)) & 0xF
                    lanes.append(sc * cv + delta * fv)
                else:
                    lanes.append(sc * cv)
        return torch.stack(lanes, -1)
    r = word_ref(s, odd, code)
    return torch.stack([(r >> (8 * v)) & 255 for v in range(code.V)], -1)


def values_ref(s, odd, code):
    r = word_ref(s, odd, code)
    q = torch.stack([(r >> (8 * v)) & 255 for v in range(4)], -1).double()
    return (q - code.centre) * code.unit


def beam_ref(code, X, K, start=None, end=None, par0=0):
    """float64 dense-group reference of the kernel's rule (top-K successor groups by (cost, u), end forced reachable
    at n - 2); returns (states, cost). Memory 2^LG per sequence per step: fine for LG <= 20 and a few sequences."""
    B, n, _ = X.shape
    orig_dev = X.device
    if orig_dev.type == "mps":
        X = X.cpu()
        if start is not None:
            start = start.cpu()
        if end is not None:
            end = end.cpu()
    dev = X.device
    kS, LG = code.kS, code.LG
    NG, R = 1 << LG, 1 << kS
    c_all = torch.arange(R, device=dev)
    states = torch.zeros(B, n, dtype=torch.long, device=dev)
    costs = torch.zeros(B, dtype=torch.float64, device=dev)
    for b in range(B):
        x = X[b].double()
        if start is None:
            kept = None
        else:
            kept, Mk = (torch.tensor([int(start[b]) & code.maskG], device=dev),
                        torch.zeros(1, dtype=torch.float64, device=dev))
        hist = []
        for t in range(n):
            odd = (t + par0) & (code.phases - 1)   # mode 5: the step phase t mod 4 (kernel-review, b2396c0)
            if kept is None:
                u = torch.arange(NG, device=dev)
                cost = ((x[t] - values_ref(u, odd, code)) ** 2).sum(-1)
                par = torch.zeros(NG, dtype=torch.long, device=dev)
            else:
                s = ((kept[:, None] << kS) | c_all[None]) & code.maskL                   # [K, R]
                uu = s & code.maskG
                cst = Mk[:, None] + ((x[t] - values_ref(s, odd, code)) ** 2).sum(-1)
                dense = torch.full((NG,), math.inf, dtype=torch.float64, device=dev)
                # lexicographic (cost, beam index): process beam indices in descending order, strict < keeps smallest j
                par = torch.zeros(NG, dtype=torch.long, device=dev)
                for j in range(len(kept) - 1, -1, -1):
                    better = cst[j] <= dense[uu[j]]
                    dense[uu[j][better]] = cst[j][better]
                    par[uu[j][better]] = j
                cost, u = dense, torch.arange(NG, device=dev)
            if end is not None and t == n - 1:
                cost = torch.where(u == int(end[b]), cost, torch.full_like(cost, math.inf))
            dd = n - 1 - t   # end reachability: low LG - dd kS bits of u = end >> (dd kS)  (dd >= 1)
            if end is not None and dd >= 1 and code.LG - dd * kS > 0:
                cm = (1 << (code.LG - dd * kS)) - 1
                cost = torch.where((u & cm) == ((int(end[b]) >> (dd * kS)) & cm), cost, torch.full_like(cost, math.inf))
            fin = torch.isfinite(cost)
            order = torch.argsort(cost[fin], stable=True)   # ties: smaller u first (u ascending)
            idx = u[fin][order][:K]
            hist.append((idx, par[idx]))
            kept, Mk = idx, cost[idx]
        j = 0
        us = []
        for t in range(n - 1, -1, -1):
            idx, pr = hist[t]
            us.append(int(idx[j]))
            j = int(pr[j])
        us = us[::-1]
        g = (int(start[b]) & code.maskG) if start is not None else (us[0] >> kS)
        for t in range(n):
            states[b, t] = ((g << kS) | (us[t] & (R - 1))) & code.maskL
            g = us[t]
        costs[b] = float(Mk[0])
    return states.to(orig_dev), costs.to(orig_dev if orig_dev.type != "mps" else "cpu")


def path_cost(code, X, st, par0=0):
    n = X.shape[1]
    pm = code.phases - 1   # mode 5: the step phase t mod 4 (kernel-review 13-11, b2396c0)
    x_ref = X.cpu() if X.is_mps else X
    st_ref = st.cpu() if st.is_mps else st
    v = torch.stack([values_ref(st_ref[:, t], (t + par0) & pm, code) for t in range(n)], 1)
    return ((x_ref.double() - v[..., :x_ref.shape[-1]]) ** 2).sum((1, 2))

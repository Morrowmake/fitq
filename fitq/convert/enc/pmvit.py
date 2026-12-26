# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 unified tail-biting hash trellis encoder & decoder (group-pruned beam Viterbi).

Covers all FITQ 2.0 codes (V in {4, 8, 16}, f_bits in 0..4, cyclic multi-start starts in {1, 2, 4}):
  - Compact fused CUDA / ROCm kernels (<= 48 KiB SMEM): ``fitq2_v16_fused``, ``fitq2_v8_fused``, ``fitq2_v4_fused``
  - Reference CUDA / ROCm encoder/decoder (93,248 B SMEM): ``fitq2_enc`` (``fitq2_viterbi.cu``)
  - Apple Silicon Metal (PyTorch MPS) unified encoder/decoder: ``fitq2_enc`` (``fitq2_viterbi_mps.mm``)
"""
from __future__ import annotations

import contextlib
import copy
import sys
import threading
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch
from fitq.convert.enc import metal as _metal
from fitq.convert.runtime.build import load
from fitq.convert.runtime.compat import max_smem_optin

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

M32 = 0xFFFFFFFF
END_RULES = ("constrained",)
KERNELS = ("auto", "generic")
# Dynamic shared memory required by the reference FITQ 2.0 encoder (fitq2_viterbi.cu::smem_bytes()).
FITQ2_REF_SMEM_BYTES = 93248
# Upper bound on dynamic shared memory used by compact fused FITQ 2.0 encoders (<= 48 KiB, fits ROCm 64 KiB LDS).
FITQ2_FUSED_MAX_SMEM_BYTES = 49152
TRUNC_RERUN_MODES = ("off",)
TRUNC_RERUN = "off"
# Process-wide counts over every PMCode (fitq.convert.driver_workers diffs around each saved part).
COUNTS = {"seqs": 0, "trunc_reruns": 0, "spot_checked": 0, "spot_mismatch": 0}
_STATE_LOCK = threading.Lock()
_ENCODE_TLS = threading.local()

# Standing spot-check of the fast fused kernels against the reference encoder (kernel='generic'):
# every SPOT_CALLS-th call (or seqhash % SPOT_EVERY == 0), re-encodes a seeded sample on fitq2_enc;
# 0 = off (tests only).
SPOT_CALLS = 8192
SPOT_SEQS = 128
SPOT_SEED = 20261114
SPOT_RULES = ("calls", "seqhash")
SPOT_RULE = "calls"
SPOT_EVERY = 140
SPOT_LOG = None
_HASH_W: dict = {}


def is_fitq2_code(code) -> bool:
    """Return True when ``code`` is a FITQ 2.0 trellis encoder instance."""
    return bool(getattr(code, "is_fitq2", False))


def _use_metal_backend(dev: torch.device | None = None) -> bool:
    """True when encoding should dispatch to the Apple Silicon Metal backend."""
    if dev is not None:
        return dev.type == "mps"
    return (not torch.cuda.is_available()) and _metal.is_mps_available()


def _load_enc(name: str, dev: torch.device | None = None):
    """Load encoder extension ``name`` for CUDA/ROCm or Apple Silicon Metal based on tensor/host device."""
    if _use_metal_backend(dev):
        return _metal.load_metal(name)
    return load(name)


def _check_fitq2_ref_smem(dev: torch.device | int | None, code_name: str = "fitq2_enc") -> None:
    """Hard-refuse launching fitq2_viterbi.cu (93,248 B dynamic SMEM) if the device limit is too small."""
    limit = max_smem_optin(dev)
    if limit < FITQ2_REF_SMEM_BYTES:
        raise RuntimeError(
            f"{code_name}: reference FITQ 2.0 encoder (fitq2_enc) requires {FITQ2_REF_SMEM_BYTES} B "
            f"dynamic shared memory, exceeding device limit ({limit} B); use the compact fused encoder "
            f"(kernel='auto', <= {FITQ2_FUSED_MAX_SMEM_BYTES} B SMEM) or a GPU with >= {FITQ2_REF_SMEM_BYTES} B "
            f"shared memory per block"
        )


def clear_workspaces() -> int:
    """Release persistent per-stream CUDA/ROCm/Metal workspace buffers on any already-loaded encoder extensions.
    Guarded with ``hasattr``; never builds or imports new extensions."""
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


class _DeferredStatusCtx:
    """Thread-local batched status accumulator: avoids per-wavefront/per-step CUDA host syncs by OR-ing
    status/scale/non-finite fault flags on device and syncing periodically + unconditionally on exit.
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


def seq_hash(X: torch.Tensor) -> torch.Tensor:
    """int64 [B]: order-free hash of each sequence's target bits (fp32 words x fixed odd weights, summed), then mixed."""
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
        raise KernelStatusError(
            f"{what}: {int(trunc.sum())} sequence(s) had their candidate buffer truncated under "
            f"ties (first sequence {first}, step {int(-100000 - s[trunc][0])}): the beam would "
            f"continue with an arbitrary subset"
        )
    raise KernelStatusError(
        f"{what}: {int(bad.sum())} sequence(s) lost every candidate (first sequence {first}, "
        f"status {int(s[0])}): NaN / inf targets or an unreachable end constraint"
    )


def _tile_loss(residual, left, right):
    weighted = torch.bmm(torch.bmm(left, residual.reshape(-1, 16, 16)), right)
    return weighted.square().sum(dim=(1, 2))


class PMCode:
    """FITQ 2.0 unified tail-biting hash trellis encoder (mode 9, V in {4, 8, 16}, starts in {1, 2, 4})."""

    V = 4

    def __init__(self, L, kS, C0, C1, XR, em, x17, centre, unit, keep, name="pm", esh=0, xre=0, oadd=0, oam=M32, V=4,
                 end="constrained", kernel="auto", starts=1):
        self.L, self.kS, self.C0, self.C1, self.XR, self.em, self.x17 = int(L), int(kS), C0, C1, int(XR), em, int(x17)
        self.esh, self.xre, self.oadd, self.oam = int(esh), int(xre), int(oadd), int(oam)
        self._fv_vals: list[int] = []
        self._fv_tensor: Any = None
        self.is_split = False
        self.is_fitq2 = True
        self.fitq2: dict | None = None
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
        self.V = int(V)
        if self.V not in (4, 8, 16):
            raise ValueError(f"{name}: FITQ 2.0 requires V in (4, 8, 16), got {self.V}")
        self.k = self.kS / self.V
        self.LG = self.L - self.kS
        self.maskL = (1 << self.L) - 1
        self.maskG = (1 << self.LG) - 1
        self.stats = dict(calls=0, seqs=0, prune_reruns=0, trunc_reruns=0, spot_checked=0, spot_mismatch=0)
        self._ref = None

    @property
    def fv(self):
        if self._fv_tensor is None:
            self._fv_tensor = torch.tensor(self._fv_vals, dtype=torch.int64)
        return self._fv_tensor

    @fv.setter
    def fv(self, val) -> None:
        self._fv_tensor = val

    @property
    def mode(self) -> int:
        return self.x17 & 0xFF

    @property
    def phases(self) -> int:
        """Step phase period of the value function (always 4 for FITQ 2.0 mode 9)."""
        return 4

    @classmethod
    def from_spec(cls, spec, rate, keep, unit, centre, end="constrained", kernel="auto", starts=1):
        """Load a FITQ 2.0 code from ``spec.FITQ2[rate]`` (mode 9). ``keep``, ``unit``, and ``centre`` come from
        ``fitq.format.codes``."""
        name = getattr(spec, "NAME", "pm")
        rate = float(rate)
        starts = int(starts)
        if starts not in (1, 2, 4):
            raise ValueError(f"{name}: starts must be 1, 2, or 4, got {starts!r}")
        if not (hasattr(spec, "FITQ2") and rate in spec.FITQ2):
            raise ValueError(f"{name}: no FITQ2 entry for rate {rate}")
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
        code.fitq2 = dict(
            coarse_kind=coarse_kind, mode_id=mode_id, L=L, kS_c=kS_c, f_bits=f_bits,
            sc=sc, delta=delta, max_c=max_c, K0=K0, K1=K1,
        )
        code._fv_vals = list(K0) + list(K1)
        code._fv_tensor = None
        return code

    def _fitq2_fused_ext(self, K_eff: int, n: int) -> str | None:
        """Return the compact (<= 48 KiB SMEM) fused CUDA/ROCm extension for this FITQ 2.0 code, or None."""
        if not self.is_fitq2 or self.fitq2 is None or self.kernel != "auto":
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
        """Kernel of a tail-biting beam pass at keep K."""
        K = self.keep if K is None else int(K)
        if _use_metal_backend(device):
            return "fitq2_metal"
        if self.kernel == "generic" or not (1 <= K <= 2048):
            return "fitq2_ref"
        return "fitq2_fused"

    def kernel_plan(self) -> dict:
        p1 = self.pass_kernel()
        return {"pass1": p1, "pass2": p1}

    def uses_bounded_bt(self, X, keep=None) -> bool:
        """FITQ 2.0 tile chunk sizing uses standard bp_bytes_per_seq budgets."""
        return False

    def ldlq_fused_ok(self, X_raw, keep=None) -> bool:
        """True when row-major 16x16 LDLQ fused scale/encode/dequant/diff kernel can run directly on ``X_raw``."""
        if not (X_raw.is_cuda and X_raw.dtype == torch.float32):
            return False
        if not self.is_fitq2 or self.fitq2 is None or self.kernel != "auto":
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

    def encode_ldlq_fused(
        self,
        X_raw: torch.Tensor,
        s_row: torch.Tensor,
        *,
        out_dec: torch.Tensor | None = None,
        diff_out: torch.Tensor | None = None,
        keep: int | None = None,
    ) -> torch.Tensor:
        """Fused row-major 16x16 LDLQ scale, tail-biting trellis encode (with multi-start), scaled dequant
        into ``out_dec``, optional fused ``diff_out`` (``X_raw - out_dec``), and 1-sync device ``status_acc``.
        Preserves standing spot-checks against the reference encoder."""
        K = keep or self.keep
        B = (X_raw.shape[0] // 16) if X_raw.dim() == 2 else X_raw.shape[0]
        n_steps = 256 // self.V
        ctx = current_deferred_status()
        acc = ctx.status_acc_for(X_raw.device, self.name, self.end) if ctx is not None else None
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
                print(
                    f"{self.name}: SPOT-CHECK MISMATCH in call {call_n} ({B} sequences): the whole call "
                    f"re-encoded on the reference kernels",
                    file=sys.stderr,
                    flush=True,
                )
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
        if ok and device.type == "cuda" and max_smem_optin(device) < FITQ2_REF_SMEM_BYTES:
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
                print(
                    f"{self.name}: SPOT-CHECK MISMATCH in call {call_n} ({B} sequences): the whole call "
                    f"re-encoded on the reference kernels",
                    file=sys.stderr,
                    flush=True,
                )
                st = self._reference()._encode(X, keep, info)
                reencoded = True
        with _STATE_LOCK:
            self.stats["calls"] += 1
            self.stats["seqs"] += X.shape[0]
            COUNTS["seqs"] += X.shape[0]
        return st, reencoded

    def encode(self, X, tailbite=True, keep=None, info=None):
        """Tail-biting FITQ 2.0 encode with optional cyclic multi-start (``self.starts`` in {1, 2, 4}) and
        standing spot-check against the reference encoder (``kernel='generic'``)."""
        if not tailbite:
            raise ValueError("the file format stores tail-biting streams only")
        st = self._encode(X, keep, info)
        st, _ = self._finish_encode_spot_check(X, st, keep, info)
        return st

    def encode_adaptive(self, X, *, retry_tiles: int, keep=None, loss_factors=None):
        """Experimental selective second start for a batch of normalized 256-weight tiles.

        Rank tiles by squared error around the cyclic seam. Re-encode only the
        requested number from the opposite phase-aligned start, retaining the
        original states on ties. The budget and ranking are local to this batch,
        so changing batch boundaries can change which tiles receive a retry.
        For example, with a single-start CodeChoice and [B, 256 // V, V] input:

            states = choice.pm.encode_adaptive(X, retry_tiles=len(X) // 4)

        Optional loss_factors=(left, right) are finite float32 [B, 16, 16]
        tensors on X.device in the same tile order. Score a normalized residual
        R by ||left @ R @ right||_F^2, including for seam ranking (zero the
        interior first). For two-sided rounding use U_o[r,r]^-T @ diag(scales)
        and U_i[c,c]^-1 from the current wavefront. This measures the local
        feedback error, not the effect on later targets or model predictions.
        Omitting the factors preserves normalized squared error.
        """
        if self.starts != 1:
            raise ValueError("adaptive search requires starts=1")
        if X.ndim != 3 or X.shape[1:] != (256 // self.V, self.V):
            raise ValueError(f"expected [batch, {256 // self.V}, {self.V}] full tiles")
        if type(retry_tiles) is not int or not 0 <= retry_tiles <= X.shape[0]:
            raise ValueError("retry_tiles must be an integer between zero and the batch size")
        if loss_factors is not None:
            if not isinstance(loss_factors, tuple) or len(loss_factors) != 2 or any(
                not isinstance(f, torch.Tensor) or f.shape != (len(X), 16, 16)
                or f.device != X.device or f.dtype != torch.float32 for f in loss_factors
            ):
                raise ValueError("loss_factors must be two float32 [batch, 16, 16] tensors on X.device")
            left, right = loss_factors
        states = self.encode(X, keep=keep)
        if not retry_tiles:
            return states

        # The cyclic constraint joins the last and first steps. Score one
        # complete phase period on either side, breaking ties by input order.
        residual = X.float() - self.decode(states)
        edge = self.phases
        if loss_factors is None:
            error = residual.square().sum(dim=2)
            del residual
            score = error[:, :edge].sum(1) + error[:, -edge:].sum(1)
        else:
            seam = residual.clone()
            seam[:, edge:-edge] = 0
            score = _tile_loss(seam, left, right)
            del seam
        indices = torch.argsort(score, descending=True, stable=True)[:retry_tiles]
        tiles = X.index_select(0, indices)

        # Full rings have 16, 32 or 64 steps. A half turn preserves all four
        # decoder phases and visits only the second start of starts=2.
        shift = X.shape[1] // 2
        other = self.encode(tiles.roll(-shift, dims=1), keep=keep).roll(shift, dims=1)
        alternate = tiles.float() - self.decode(other)
        if loss_factors is None:
            first_loss = error.index_select(0, indices).sum(dim=1)
            other_loss = alternate.square().sum(dim=2).sum(dim=1)
        else:
            l_sel = left.index_select(0, indices)
            r_sel = right.index_select(0, indices)
            first_loss = _tile_loss(residual.index_select(0, indices), l_sel, r_sel)
            other_loss = _tile_loss(alternate, l_sel, r_sel)
        improved = other_loss < first_loss
        chosen = torch.where(improved[:, None], other, states.index_select(0, indices))
        return states.index_copy(0, indices, chosen)

    def encode_and_decode(self, X, tailbite=True, keep=None, info=None):
        """Tail-biting encode returning ``(states, decoded)``."""
        if not tailbite:
            raise ValueError("the file format stores tail-biting streams only")
        st = self.encode(X, tailbite=True, keep=keep, info=info)
        out = self.decode(st)
        if out.dtype != X.dtype:
            out = out.to(X.dtype)
        return st, out

    def _reference(self):
        """This code on the reference encoder (``kernel='generic'``), made once (thread-safe)."""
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

    def _encode(self, X, keep, info, out_dec=None):
        ctx = current_deferred_status()
        n = X.shape[1]
        if n < self.phases or (n % self.phases):
            raise ValueError(f"{self.name}: ring length {n} steps must be a positive multiple of phase period {self.phases}")
        K_eff = self.keep if keep is None else int(keep)
        if K_eff <= 0:
            raise ValueError(f"{self.name}: keep must be positive, got {K_eff}")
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
                        f"{self.name}: compact fused FITQ 2.0 encoder ({ext_name}) requires up to "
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
            raise RuntimeError(f"{self.name}: FITQ 2.0 encoder requires a CUDA, ROCm, or Apple Silicon MPS device")
        if ctx is not None:
            ctx.record_enc(self.name, self.end, status, status)
        elif bool((status != 0).any()):
            _check_status(status, f"{self.name} pass 2 ({self.end})")
        return st

    def qbytes(self, st, par0=0):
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

    def decode(self, st, par0=0):
        if (self.is_fitq2 and self.V in (4, 8, 16) and st.is_cuda and st.ndim >= 1 and st.shape[-1] > 0
                and self.kernel == "auto"):
            from fitq.convert.runtime.build import cuda_fast_ops

            ext = cuda_fast_ops(st.device)
            if ext is not None:
                return ext.decode_norm(
                    st.contiguous(), int(par0) & 3, int(self.fitq2["mode_id"]), int(self.V),
                    int(self.f_bits), int(self.sc), int(self.delta) if self.f_bits else 0,
                    float(self.centre), float(self.unit),
                )
        return (self.qbytes(st, par0).float() - self.centre) * self.unit

    def bp_bytes_per_seq(self, n):
        return n * self.keep * 6 + n * 32

    def describe(self) -> dict:
        return dict(
            kind="pm", name=self.name, mode=self.mode, L=self.L, kS=self.kS, V=self.V, keep=self.keep,
            centre=self.centre, unit=self.unit, end=self.end, kernel=self.kernel, plan=self.kernel_plan(),
        )

    class _CheckTailbiting:
        """Descriptor allowing both ``PMCode.check_tailbiting(states, kS, L)`` and ``pm.check_tailbiting(states, ...)``.
        Masks low 32 bits (coarse state) and shifts by ``kS_c`` for FITQ 2.0 codes."""

        def __get__(self, inst, owner=None):
            def _check(states, kS=None, L=None, *, is_split: bool | None = None):
                use_kS = inst.kS_c if (inst is not None and (kS is None or kS == inst.kS)) else kS
                use_L = inst.L if (inst is not None and L is None) else L
                s = states & M32
                LG = use_L - use_kS
                prev = torch.roll(s, 1, dims=1)
                return bool(((s >> use_kS) == (prev & ((1 << LG) - 1))).all())
            return _check

    check_tailbiting = _CheckTailbiting()


# ------------------------------------------------------------------------------------------------ references (torch)
def mul32(x, C):
    lo, hi = x & 0xFFFF, x >> 16
    return (lo * C + ((hi * C) & 0xFFFF) * 65536) & M32


def qbytes_ref(s, odd, code):
    """u8 values [..., V] of FITQ 2.0 states ``s`` at phase ``odd`` (pure torch, CPU: file reader's decoder)."""
    f2 = code.fitq2
    if f2 is None or code.mode != 9:
        raise ValueError(f"{code.name}: qbytes_ref requires a FITQ 2.0 code (mode 9)")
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

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""User-facing runtime UX helpers: pre-flight summary card, rolling ETA/RAM/disk readout, and SIGINT/SIGTERM /dev/shm cleanup."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time
from typing import Any, Callable, Iterable

RESUME_HINT = "Interrupted cleanly — re-run the same command to resume from your saved checkpoint."

_SHM_LOCK = threading.Lock()
_SHM_ENTRIES: dict[Path, Callable[[], None] | None] = {}
_SHM_BASE_PREFIX = "fitq-"

_LINEAR_ATTN_KEYS: tuple[str, ...] = (
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
)
_SSM_KEYS: tuple[str, ...] = (
    "state_size",
    "ssm_state_size",
    "d_state",
    "mamba_d_inner",
    "ssm_d_inner",
)
_CONV1D_KEYS: tuple[str, ...] = (
    "conv_kernel",
    "d_conv",
    "conv_kernel_size",
    "short_conv_kernel_size",
    "linear_conv_kernel_dim",
)
_RECURRENT_KEY_TOKENS: tuple[str, ...] = ("linear_attn", "gated_delta", "mamba")
_RECURRENT_LAYER_TOKENS: tuple[str, ...] = ("linear", "recurrent", "ssm", "mamba", "deltanet", "gated_delta", "kda")


def host_ram_status_bytes(*args: Any, **kwargs: Any) -> tuple[int | None, int | None, int | None]:
    """Lazy wrapper around ``fitq.convert.runner.host_ram_status_bytes`` so ``ux`` stays torch-free."""
    from fitq.convert.runner import host_ram_status_bytes as _fn

    return _fn(*args, **kwargs)


def _module_spec_present(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError):
        return False


def _is_truthy_config_val(val: Any) -> bool:
    if val is None or val is False:
        return False
    if isinstance(val, (int, float)) and val == 0:
        return False
    return True


def format_fast_kernel_speedup_tip(st: Any = None, cfg_json: dict | None = None) -> str | None:
    """Return a friendly 1-line speedup tip if a linear-attention/SSM/short-conv model lacks ``fla`` or ``causal_conv1d``."""
    mem = (getattr(st, "memory", None) if st is not None else None) or {}
    arch = (getattr(st, "arch", None) if st is not None else None) or {}
    extra_rec_lt = frozenset(str(x).lower() for x in (mem.get("recurrent_layer_types") or ()))

    def _is_rec_lt(lt: Any) -> bool:
        s = str(lt).lower()
        return s in extra_rec_lt or any(tok in s for tok in _RECURRENT_LAYER_TOKENS)

    needs_fla = False
    needs_cc1d = False

    if isinstance(cfg_json, dict):
        tc_key = arch.get("text_config")
        if tc_key and isinstance(cfg_json.get(tc_key), dict):
            tc = cfg_json[tc_key]
        else:
            tc = next(
                (cfg_json[k] for k in ("text_config", "llm_config", "language_config") if isinstance(cfg_json.get(k), dict)),
                cfg_json,
            )
        if isinstance(tc, dict):
            ltypes = tc.get("layer_types")
            if isinstance(ltypes, list) and any(_is_rec_lt(lt) for lt in ltypes):
                needs_fla = needs_cc1d = True
            if any(tc.get(k) is not None for k in (*_LINEAR_ATTN_KEYS, *_SSM_KEYS)):
                needs_fla = needs_cc1d = True
            for k, v in tc.items():
                kl = str(k).lower()
                if not _is_truthy_config_val(v):
                    continue
                if any(tok in kl for tok in _RECURRENT_KEY_TOKENS):
                    needs_fla = needs_cc1d = True
                if kl in _CONV1D_KEYS:
                    needs_cc1d = True

    if st is not None:
        arch_lt = arch.get("layer_types") or {}
        if any(_is_rec_lt(k) for k in arch_lt) or extra_rec_lt:
            needs_fla = needs_cc1d = True
        if arch.get("conv_mask"):
            needs_cc1d = True

    if not needs_fla and not needs_cc1d:
        return None
    missing: list[str] = []
    if needs_fla and not _module_spec_present("fla"):
        missing.append("flash-linear-attention")
    if needs_cc1d and not _module_spec_present("causal_conv1d"):
        missing.append("causal-conv1d")
    if not missing:
        return None
    missing_str = " and ".join(missing)
    if needs_fla:
        return (
            f"Tip: this model uses linear-attention / recurrent (DeltaNet/KDA/Mamba) layers and optional fast-kernel "
            f"package(s) ({missing_str}) are not installed — PyTorch fallback works but is significantly slower; "
            f"installing `pip install flash-linear-attention causal-conv1d` speeds up linear-attention calibration "
            f"~5-6x and cuts VRAM ~45%."
        )
    return (
        f"Tip: this model uses causal 1D short-convolution / SSM layers and optional fast-kernel package "
        f"({missing_str}) is not installed — PyTorch fallback works but is slower; "
        f"installing `pip install causal-conv1d` speeds up calibration and evaluation."
    )


def format_duration(seconds: float) -> str:
    """Format a non-negative duration in seconds concisely (e.g. ``42s``, ``4m18s``, ``1h12m``)."""
    s = max(0, int(round(float(seconds))))
    if s < 60:
        return f"{s}s"
    m, rem_s = divmod(s, 60)
    if m < 60:
        return f"{m}m{rem_s:02d}s"
    h, rem_m = divmod(m, 60)
    return f"{h}h{rem_m:02d}m"


def _probe_free_disk_bytes(path: str | Path | None) -> int | None:
    if path is None:
        return None
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return int(shutil.disk_usage(p).free)
    except OSError:
        return None


class RollingProgress:
    """Rolling recent-step pace, honest ETA (starts only after >= 2 steps), and live host RAM / disk readout."""

    def __init__(
        self,
        total: int,
        *,
        window: int = 8,
        disk_path: str | Path | None = None,
        unit: str = "layer",
        min_samples_for_eta: int = 2,
    ) -> None:
        self.total = max(0, int(total))
        self.unit = str(unit)
        self.disk_path = Path(disk_path) if disk_path is not None else None
        self.min_samples_for_eta = max(2, int(min_samples_for_eta))
        self._durations: deque[float] = deque(maxlen=max(2, int(window)))
        self._done = 0
        self._last_t: float | None = None

    def record(self, step_sec: float, *, done: int | None = None) -> None:
        """Record one completed step duration in seconds."""
        if step_sec >= 0.0:
            self._durations.append(float(step_sec))
        self._done = (self._done + 1) if done is None else max(0, int(done))

    def mark(self, done: int, *, now: float | None = None) -> None:
        """Update progress from cumulative ``done`` count using wall-clock deltas."""
        t = time.monotonic() if now is None else float(now)
        d = max(0, int(done))
        if self._last_t is not None and d > self._done:
            per_step = max(0.0, (t - self._last_t) / float(d - self._done))
            for _ in range(min(d - self._done, self._durations.maxlen or 8)):
                self._durations.append(per_step)
        self._last_t = t
        self._done = d

    def pace_seconds(self) -> float | None:
        if len(self._durations) < self.min_samples_for_eta:
            return None
        return sum(self._durations) / float(len(self._durations))

    def eta_seconds(self, done: int | None = None) -> float | None:
        pace = self.pace_seconds()
        if pace is None or self.total <= 0:
            return None
        cur = self._done if done is None else max(0, int(done))
        rem = max(0, self.total - cur)
        return pace * float(rem)

    def format_status(self, done: int | None = None) -> str:
        """Return compact live status: rolling pace, ETA (after >= 2 steps), host RAM, and target disk free."""
        parts: list[str] = []
        pace = self.pace_seconds()
        if pace is not None:
            parts.append(f"{pace:.1f}s/{self.unit}")
            eta = self.eta_seconds(done)
            if eta is not None:
                parts.append(f"ETA {format_duration(eta)}")
        used_b, tot_b, avail_b = host_ram_status_bytes()
        if used_b is not None and tot_b is not None and avail_b is not None:
            parts.append(
                f"RAM {used_b / (1 << 30):.1f}/{tot_b / (1 << 30):.1f} GiB ({avail_b / (1 << 30):.1f} GiB free)"
            )
        elif avail_b is not None:
            parts.append(f"RAM {avail_b / (1 << 30):.1f} GiB free")
        disk_b = _probe_free_disk_bytes(self.disk_path)
        if disk_b is not None:
            parts.append(f"disk {disk_b / (1 << 30):.1f} GiB free")
        return ", ".join(parts)


def format_preflight_summary(
    plan: dict[str, Any],
    *,
    info: dict[str, Any] | None = None,
    smi_gpus: dict[str, tuple[int, tuple[int, int]]] | None = None,
    expert_source: str = "auto",
    offload_experts: str = "auto",
    pack_mode: str = "pack",
    stream_wave_size: str = "auto",
    clean_shard: str = "auto",
    shm_root: Path = Path("/dev/shm"),
) -> str:
    """Build a crisp 5-line plain-English pre-flight summary card printed before Stage 0 starts."""
    info = info or {}
    model_name = Path(str(plan.get("model") or "model")).name
    n_layers = int(info.get("n_layers") or 0)
    arch_bits: list[str] = []
    if n_layers > 0:
        arch_bits.append(f"{n_layers} layers")
    if plan.get("moe"):
        n_exp = int(info.get("n_experts") or 0)
        arch_bits.append(f"MoE {n_exp}E" if n_exp > 0 else "MoE")
    if plan.get("looped"):
        arch_bits.append("looped")
    arch_str = f" ({', '.join(arch_bits)})" if arch_bits else ""

    sizing = plan.get("sizing") or {}
    est_gb = sizing.get("predicted_gb")
    if est_gb is None and plan.get("total_params"):
        bpw = float(sizing.get("predicted_bpw") or sizing.get("target_bpw") or sizing.get("bits") or 4.0)
        est_gb = float(plan["total_params"]) * (bpw / 8.0) * 1.04 / 1e9
    est_str = f"~{float(est_gb):.1f} GB" if est_gb is not None else "unknown size"
    bpw_val = sizing.get("predicted_bpw") or sizing.get("target_bpw") or sizing.get("bits")
    tgt_str = f"{float(bpw_val):.2f} bpw, {est_str}" if bpw_val is not None else est_str
    line1 = f"[fitq preflight] Model: {model_name}{arch_str} | target: {tgt_str} | quality={plan.get('quality', 'max')}"

    gpus = [str(g) for g in (plan.get("gpus") or ())]
    if gpus and smi_gpus:
        vrams = [smi_gpus[g][0] for g in gpus if g in smi_gpus]
        vram_tag = f" ({min(vrams) / (1 << 30):.0f} GiB VRAM)" if vrams else ""
        hw_gpu = f"{len(gpus)}x GPU [{','.join(gpus)}]{vram_tag}"
    elif gpus:
        hw_gpu = f"{len(gpus)}x GPU [{','.join(gpus)}]"
    elif smi_gpus:
        first_k = sorted(smi_gpus.keys(), key=lambda x: int(x) if x.isdigit() else 0)[0]
        hw_gpu = f"1x GPU ({smi_gpus[first_k][0] / (1 << 30):.0f} GiB VRAM)"
    else:
        hw_gpu = "CPU / default device"

    _u_b, tot_b, avail_b = host_ram_status_bytes()
    if avail_b is not None and tot_b is not None:
        ram_str = f"{avail_b / (1 << 30):.1f}/{tot_b / (1 << 30):.1f} GiB free"
    elif avail_b is not None:
        ram_str = f"{avail_b / (1 << 30):.1f} GiB free"
    else:
        ram_str = "unknown"
    out_dir = Path(str(plan.get("out") or "."))
    work_dir = Path(str(plan.get("work") or "."))
    disk_b = _probe_free_disk_bytes(out_dir)
    disk_str = f"{disk_b / 1e9:.1f} GB free" if disk_b is not None else "unknown"
    line2 = f"[fitq preflight] Hardware: {hw_gpu} | host RAM: {ram_str} | target disk: {disk_str}"

    modes: list[str] = []
    stage_names = [str(s.get("name")) for s in (plan.get("stages") or ())]
    if "sensitivity" in stage_names:
        modes.append(f"sens=wave({stream_wave_size},clean-shard={clean_shard})")
    if plan.get("moe"):
        eff_es = "mmap(auto)" if (expert_source == "auto" and os.name == "posix") else expert_source
        modes.append(f"experts={eff_es}/offload={offload_experts}")
    shm_free = _probe_free_disk_bytes(shm_root) if (shm_root.is_dir() and os.access(shm_root, os.W_OK | os.X_OK)) else None
    modes.append(f"/dev/shm={'auto (' + f'{shm_free / (1 << 30):.1f} GiB free)' if shm_free is not None else 'off'}")
    if "ingest" in stage_names:
        modes.append(f"pack={pack_mode}")
    modes.append("disk=low-disk" if plan.get("low_disk") else "disk=normal")
    line3 = f"[fitq preflight] Modes: {', '.join(modes)}"

    line4 = f"[fitq preflight] Pipeline: {' -> '.join(stage_names)} | out={out_dir} | work={work_dir}"

    if disk_b is not None and est_gb is not None and float(est_gb) > 0:
        est_bytes = float(est_gb) * 1e9
        rec_mult = 1.15 if plan.get("low_disk") else 2.25
        rec_bytes = est_bytes * rec_mult
        if disk_b < rec_bytes:
            advice = (
                "free space or move --work to another drive"
                if (plan.get("low_disk") or plan.get("keep_work"))
                else "pass --low-disk or move --work to another drive"
            )
            line5 = (
                f"[fitq preflight] Disk WARNING: {disk_b / 1e9:.1f} GB free < ~{rec_bytes / 1e9:.1f} GB recommended "
                f"for ~{float(est_gb):.1f} GB model.fitq — {advice} before starting."
            )
        else:
            line5 = (
                f"[fitq preflight] Disk check: OK ({disk_b / 1e9:.1f} GB free >= ~{rec_bytes / 1e9:.1f} GB recommended)"
            )
    else:
        line5 = f"[fitq preflight] Disk check: target free {disk_str}"

    return "\n".join((line1, line2, line3, line4, line5))


def _is_fitq_shm_dir(p: Path) -> bool:
    return p.name.startswith(_SHM_BASE_PREFIX)


def register_shm_cleanup_path(path: Path, cleanup_cb: Callable[[], None] | None = None) -> None:
    """Register a temporary ``/dev/shm/fitq-*`` directory for immediate unlink on SIGINT/SIGTERM."""
    p = Path(path)
    if not _is_fitq_shm_dir(p):
        return
    with _SHM_LOCK:
        _SHM_ENTRIES[p] = cleanup_cb


def unregister_shm_cleanup_path(path: Path) -> None:
    with _SHM_LOCK:
        _SHM_ENTRIES.pop(Path(path), None)


def cleanup_registered_shm_paths() -> list[Path]:
    """Run callbacks and unlink every registered ``fitq-*`` temporary directory immediately."""
    with _SHM_LOCK:
        items = list(_SHM_ENTRIES.items())
        _SHM_ENTRIES.clear()
    removed: list[Path] = []
    for p, cb in items:
        if cb is not None:
            try:
                cb()
            except Exception:
                pass
        if _is_fitq_shm_dir(p) and p.exists():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p)
    return removed


@contextmanager
def shm_signal_guard(
    paths: Iterable[Path | str] = (),
    cleanup_cb: Callable[[], None] | None = None,
    *,
    stream=None,
    show_resume_hint: bool = True,
):
    """Install SIGINT/SIGTERM handlers that immediately unlink registered ``/dev/shm/fitq-*`` dirs and print resume hint."""
    reg_paths: list[Path] = []
    for raw in paths:
        if raw is None:
            continue
        p = Path(raw)
        if _is_fitq_shm_dir(p):
            register_shm_cleanup_path(p, cleanup_cb)
            reg_paths.append(p)

    can_signal = threading.current_thread() is threading.main_thread()
    prev_int = prev_term = None
    handled = [False]

    def _on_signal(signum: int, _frame: Any) -> None:
        if handled[0]:
            return
        handled[0] = True
        cleanup_registered_shm_paths()
        if show_resume_hint:
            out_s = sys.stderr if stream is None else stream
            try:
                print(f"\n{RESUME_HINT}", file=out_s, flush=True)
            except Exception:
                pass
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + int(signum))

    if can_signal:
        try:
            prev_int = signal.getsignal(signal.SIGINT)
            prev_term = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _on_signal)
            signal.signal(signal.SIGTERM, _on_signal)
        except (ValueError, OSError):
            can_signal = False
    try:
        yield
    finally:
        if can_signal:
            try:
                if prev_int is not None:
                    signal.signal(signal.SIGINT, prev_int)
                if prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)
            except (ValueError, OSError):
                pass
        for p in reg_paths:
            unregister_shm_cleanup_path(p)

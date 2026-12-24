# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Chunk sizing, CPU-staged ``G_cur`` policy, and atomic mid-shard crash-resume checkpoints for Fisher sensitivity."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch

CHUNK_CKPT_SCHEMA = "fitq-fisher-chunk-ckpt/1"

_HIGH_VRAM_DISCRETE_BYTES = 80 << 30
_HIGH_VRAM_GCUR_GPU_CAP_BYTES = 12 << 30
_DEFAULT_ACT_SPILL_SLICE_BYTES = 256 << 20


def _readinto_full(fh, mv: memoryview) -> int:
    """Read into ``mv`` until full or EOF; returns exact number of bytes read."""
    total = 0
    n = len(mv)
    while total < n:
        got = fh.readinto(mv[total:])
        if not got:
            break
        total += got
    return total


class DiskActSpill:
    """Raw binary NVMe spill for per-application forward activations (0-bit exact, bounded row-slice streaming)."""

    def __init__(self, spill_dir: Path, *, slice_bytes: int = _DEFAULT_ACT_SPILL_SLICE_BYTES):
        self.dir = Path(spill_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._slice_bytes = max(1, int(slice_bytes))
        self._meta: dict[int, tuple[Path, tuple[int, ...], torch.dtype]] = {}

    def _slice_rows(self, shape: tuple[int, ...], elem_size: int) -> tuple[int, int]:
        row_elems = math.prod(int(s) for s in shape[1:]) if len(shape) > 1 else 1
        row_bytes = max(1, row_elems * max(1, int(elem_size)))
        slice_rows = max(1, self._slice_bytes // row_bytes)
        return row_bytes, slice_rows

    def put(self, app_idx: int, t: torch.Tensor) -> None:
        p = self.dir / f"app_{int(app_idx):04d}.bin"
        shape = tuple(int(s) for s in t.shape)
        dt = t.dtype
        n_elems = int(t.numel())
        try:
            with open(p, "wb") as fh:
                if n_elems == 0:
                    pass
                elif t.ndim == 0:
                    chunk = t.detach().to("cpu").contiguous()
                    raw = chunk.reshape(-1).view(torch.uint8).numpy()
                    fh.write(memoryview(raw))
                    del chunk, raw
                else:
                    n_rows = int(shape[0])
                    _row_bytes, slice_rows = self._slice_rows(shape, int(t.element_size()))
                    for r0 in range(0, n_rows, slice_rows):
                        r1 = min(n_rows, r0 + slice_rows)
                        sl = t[r0:r1].detach()
                        chunk = sl if (sl.device.type == "cpu" and sl.is_contiguous()) else sl.to("cpu").contiguous()
                        raw = chunk.reshape(-1).view(torch.uint8).numpy()
                        fh.write(memoryview(raw))
                        del sl, chunk, raw
        except Exception:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._meta[int(app_idx)] = (p, shape, dt)

    def pop(self, app_idx: int, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        p, shape, saved_dt = self._meta.pop(int(app_idx))
        dev = torch.device(dev)
        n_elems = math.prod(shape) if shape else 1
        elem_size = int(torch.empty((), dtype=saved_dt).element_size())
        try:
            if n_elems == 0:
                return torch.empty(shape, dtype=dtype, device=dev)
            if not shape:
                buf_u8 = torch.empty(elem_size, dtype=torch.uint8, device="cpu")
                with open(p, "rb") as fh:
                    n_read = _readinto_full(fh, memoryview(buf_u8.numpy()))
                if n_read != elem_size:
                    raise EOFError(
                        f"truncated activation spill {p}: expected {elem_size} bytes, got {n_read}"
                    )
                t = buf_u8.view(saved_dt).reshape(shape)
                return t.to(dev, dtype)

            n_rows = int(shape[0])
            row_bytes, slice_rows = self._slice_rows(shape, elem_size)

            if dev.type == "cpu" and dtype == saved_dt:
                out = torch.empty(shape, dtype=dtype, device=dev)
                out_u8 = out.reshape(-1).view(torch.uint8).numpy()
                with open(p, "rb") as fh:
                    for r0 in range(0, n_rows, slice_rows):
                        r1 = min(n_rows, r0 + slice_rows)
                        b0, b1 = r0 * row_bytes, r1 * row_bytes
                        n_read = _readinto_full(fh, memoryview(out_u8[b0:b1]))
                        if n_read != (b1 - b0):
                            raise EOFError(
                                f"truncated activation spill {p}: expected {b1 - b0} bytes for rows {r0}:{r1}, got {n_read}"
                            )
                return out

            out = torch.empty(shape, dtype=dtype, device=dev)
            buf_rows = min(n_rows, slice_rows)
            stage_u8 = torch.empty(buf_rows * row_bytes, dtype=torch.uint8, device="cpu")
            stage_np = stage_u8.numpy()
            with open(p, "rb") as fh:
                for r0 in range(0, n_rows, slice_rows):
                    r1 = min(n_rows, r0 + slice_rows)
                    rc = r1 - r0
                    need_b = rc * row_bytes
                    n_read = _readinto_full(fh, memoryview(stage_np[:need_b]))
                    if n_read != need_b:
                        raise EOFError(
                            f"truncated activation spill {p}: expected {need_b} bytes for rows {r0}:{r1}, got {n_read}"
                        )
                    chunk_t = stage_u8[:need_b].view(saved_dt).reshape((rc, *shape[1:]))
                    if dtype == saved_dt:
                        out[r0:r1].copy_(chunk_t, non_blocking=False)
                    else:
                        out[r0:r1].copy_(chunk_t.to(dtype), non_blocking=False)
            del stage_u8, stage_np
            return out
        finally:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def cleanup(self) -> None:
        self._meta.clear()
        shutil.rmtree(self.dir, ignore_errors=True)


def remove_stale_act_spills(out_path: Path) -> None:
    """Delete activation spills in ``out_path`` whose process is gone."""
    from fitq.convert.runtime.ux import _is_pid_live_owner

    for stale_sp in out_path.glob(".act_spill_*"):
        if not stale_sp.is_dir():
            continue
        tail = stale_sp.name[len(".act_spill_"):]
        if tail.isdigit() and not _is_pid_live_owner(int(tail)):
            shutil.rmtree(stale_sp, ignore_errors=True)


def _resolve_vram_and_unified(
    dev: torch.device,
    *,
    vram_total_bytes: int | None = None,
    unified_override: bool | None = None,
) -> tuple[int | None, bool]:
    vram_tot = vram_total_bytes
    if vram_tot is None and dev.type == "cuda" and torch.cuda.is_available():
        try:
            vram_tot = int(torch.cuda.get_device_properties(dev).total_memory)
        except Exception:
            vram_tot = None
    is_uni = unified_override
    if is_uni is None and dev.type == "cuda":
        try:
            from fitq.convert.runtime.compat import is_unified_memory_device

            is_uni = bool(is_unified_memory_device(dev))
        except Exception:
            is_uni = False
    return vram_tot, bool(is_uni)


def _resolve_avail_host_ram(
    *,
    avail_host_ram_bytes: int | None = None,
    max_host_ram_bytes: int | None = None,
) -> int | None:
    avail_ram = avail_host_ram_bytes
    if avail_ram is None:
        from fitq.convert.runner import available_host_ram_bytes

        avail_ram = available_host_ram_bytes(fallback=None)
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        avail_ram = int(max_host_ram_bytes) if avail_ram is None else min(int(avail_ram), int(max_host_ram_bytes))
    return None if avail_ram is None else int(avail_ram)


def _high_vram_tight_host_ram(
    vram_tot: int | None,
    avail_ram: int | None,
    *,
    sh_num: int = 1,
) -> bool:
    """True on >= 80 GiB discrete GPUs whose per-shard available host/cgroup RAM is <= 1.5x VRAM."""
    if vram_tot is None or vram_tot < _HIGH_VRAM_DISCRETE_BYTES:
        return False
    if avail_ram is None or avail_ram < 0:
        return False
    per_sh_ram = int(avail_ram) // max(1, int(sh_num))
    return per_sh_ram <= int(vram_tot * 1.5)


def _high_vram_gcur_gpu_budget_bytes(vram_tot: int) -> int:
    return min(_HIGH_VRAM_GCUR_GPU_CAP_BYTES, int(vram_tot * 0.15))


def should_stage_g_cur_on_cpu(
    *,
    dev: torch.device,
    chunk_rows: int,
    S: int,
    n_probes: int,
    carry_w: int,
    elem_b: int,
    huge_layer_vram: bool,
    vram_total_bytes: int | None = None,
    unified_override: bool | None = None,
    max_host_ram_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    sh_num: int = 1,
) -> bool:
    """Decide whether Fisher backward gradient tensor ``G_cur`` should live in CPU RAM and stream per micro-batch.

    Respects ``FITQ_FISHER_GCUR_CPU=auto|1|0``. On discrete CUDA GPUs below 80 GiB, stages ``G_cur`` on CPU
    whenever ``huge_layer_vram`` is set or ``G_cur`` exceeds ``min(4 GiB, 10% VRAM)`` (preserving 16-64 GiB
    defaults). On >= 80 GiB discrete GPUs, allows GPU-resident ``G_cur`` up to ``min(12 GiB, 15% VRAM)``
    whenever layers are not huge OR per-shard available host/cgroup RAM is tight (``<= 1.5x VRAM``), avoiding
    spilling multi-GiB ``G_cur`` onto constrained host/container RAM while ample VRAM sits idle.
    On unified-memory devices (where CPU and GPU share one physical RAM pool), keeps ``G_cur`` single-copy on ``dev``.
    """
    if dev.type != "cuda":
        return False
    env_raw = os.environ.get("FITQ_FISHER_GCUR_CPU", "auto").strip().lower()
    if env_raw in ("0", "off", "false", "no"):
        return False
    if env_raw in ("1", "on", "true", "yes"):
        return True
    vram_tot, is_uni = _resolve_vram_and_unified(
        dev, vram_total_bytes=vram_total_bytes, unified_override=unified_override
    )
    if is_uni:
        return False
    g_cur_b = max(1, int(n_probes)) * max(1, int(chunk_rows)) * max(1, int(S)) * max(1, int(carry_w)) * max(1, int(elem_b))
    if vram_tot is not None and vram_tot >= _HIGH_VRAM_DISCRETE_BYTES:
        if not huge_layer_vram:
            return g_cur_b > _high_vram_gcur_gpu_budget_bytes(vram_tot)
        avail_ram = _resolve_avail_host_ram(
            avail_host_ram_bytes=avail_host_ram_bytes,
            max_host_ram_bytes=max_host_ram_bytes,
        )
        if _high_vram_tight_host_ram(vram_tot, avail_ram, sh_num=sh_num):
            return g_cur_b > _high_vram_gcur_gpu_budget_bytes(vram_tot)
        return True
    if huge_layer_vram:
        return True
    if vram_tot is not None and vram_tot > 0:
        if vram_tot >= (48 << 30):
            return g_cur_b > min(_HIGH_VRAM_GCUR_GPU_CAP_BYTES, int(vram_tot * 0.15))
        return g_cur_b > min(4 << 30, int(vram_tot * 0.10))
    return g_cur_b > (4 << 30)


def choose_spill_chunk_rows(
    *,
    B: int,
    S: int,
    A: int,
    n_probes: int,
    carry_w: int,
    saved_w: int,
    compact_history: bool,
    huge_layer_vram: bool,
    elem_b: int,
    dev: torch.device,
    sh_num: int,
    ram_chunk_rows: int,
    bwd_bs: int,
    spill_parent: Path,
    vram_total_bytes: int | None = None,
    disk_free_override: int | None = None,
    max_host_ram_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    unified_override: bool | None = None,
    max_layer_bytes: int = 0,
) -> tuple[bool, int]:
    """Decide whether spilling ``app_in_cpu`` to NVMe unlocks larger ``chunk_rows`` (up to ``min(B, 64)``).

    Returns ``(use_spill, target_chunk_rows)``. When ``G_cur`` is CPU-staged (not VRAM-limited), lifts the
    chunk cap dynamically up to ``min(B, 64)`` subject to strict disk (``>= 64 GiB`` free for ``<= 16`` rows;
    ``>= 128 GiB`` free AND ``<= 50%`` of free disk for ``> 16`` rows), host RAM (respecting unified-memory
    single-pool accounting and ``max_host_ram_bytes``), and forward carry-state VRAM ceilings. On >= 80 GiB
    discrete GPUs with tight per-shard host/cgroup RAM (``<= 1.5x VRAM``) under ``FITQ_FISHER_GCUR_CPU=auto``,
    sizes ``chunk_rows`` to keep ``G_cur`` GPU-resident within ``min(12 GiB, 15% VRAM)`` instead of staging a
    16+ GiB ``G_cur`` onto constrained host RAM.
    """
    env_raw = os.environ.get("FITQ_FISHER_ACT_SPILL", "auto").strip().lower()
    if env_raw in ("0", "off", "false", "no"):
        return False, int(ram_chunk_rows)
    forced = env_raw in ("1", "on", "true", "yes")
    if compact_history or B <= 0:
        return False, int(ram_chunk_rows)

    is_cuda = dev.type == "cuda"
    vram_tot, is_uni = _resolve_vram_and_unified(
        dev, vram_total_bytes=vram_total_bytes, unified_override=unified_override
    )
    gcur_env = os.environ.get("FITQ_FISHER_GCUR_CPU", "auto").strip().lower()
    cpu_gcur_allowed = is_cuda and (not is_uni) and (gcur_env not in ("0", "off", "false", "no"))
    g_cur_per_row_b = max(1, int(n_probes) * int(S) * max(1, int(carry_w)) * max(1, int(elem_b)))
    h_cur_per_row_b = max(1, int(S) * max(1, int(carry_w)) * max(1, int(elem_b)))
    sh_n = max(1, int(sh_num))

    avail_ram = (
        _resolve_avail_host_ram(
            avail_host_ram_bytes=avail_host_ram_bytes,
            max_host_ram_bytes=max_host_ram_bytes,
        )
        if is_cuda else None
    )
    prefer_gpu_gcur = (
        is_cuda
        and (not is_uni)
        and gcur_env not in ("0", "off", "false", "no", "1", "on", "true", "yes")
        and _high_vram_tight_host_ram(vram_tot, avail_ram, sh_num=sh_n)
    )

    if is_cuda and S >= 1024:
        target = min(int(B), 64 if (cpu_gcur_allowed or is_uni) else 16)
    else:
        target = max(1, min(int(B), max(8, int(ram_chunk_rows))))

    if is_cuda and vram_tot is not None and vram_tot > 0:
        if not cpu_gcur_allowed and not is_uni:
            # Explicit FITQ_FISHER_GCUR_CPU=0: keep G_cur bounded within 15% / 8 GiB VRAM.
            g_cur_budget_b = min(8 << 30, int(vram_tot * 0.15))
            target = max(1, min(target, int(g_cur_budget_b // g_cur_per_row_b)))
        else:
            # Bound forward h_cur + backward x_app_all carry tensor on GPU (<= 8% VRAM each; keeps 16-24 GB safe).
            h_vram_budget = max(h_cur_per_row_b, int(vram_tot * 0.08))
            target = max(1, min(target, int(h_vram_budget // h_cur_per_row_b)))
            if prefer_gpu_gcur:
                gpu_gcur_budget_b = _high_vram_gcur_gpu_budget_bytes(vram_tot)
                target = max(1, min(target, int(gpu_gcur_budget_b // g_cur_per_row_b)))

    # Bound total G_cur across all shards inside available host RAM (single-pool aware on unified memory).
    # When prefer_gpu_gcur keeps G_cur GPU-resident on >= 80 GiB discrete GPUs, G_cur uses 0 host RAM.
    if is_cuda and target > 1 and not prefer_gpu_gcur:
        if avail_ram is not None and avail_ram > 0:
            if is_uni:
                usable_uni = max(0, min(int(avail_ram), int(vram_tot or avail_ram)) - int(max_layer_bytes))
                g_ram_budget = int(usable_uni * 0.25)
            else:
                # Reserve >= 70% of available RAM for shared experts, dense stand-in cache, and OS cache.
                g_ram_budget = int(avail_ram * 0.30)
                if avail_ram < (64 << 30):
                    target = min(target, 16)
            ram_cap = max(1, int(g_ram_budget // max(1, g_cur_per_row_b * sh_n)))
            target = max(1, min(target, ram_cap))

    try:
        disk_free = (
            int(disk_free_override)
            if disk_free_override is not None
            else int(shutil.disk_usage(spill_parent).free)
        )
    except OSError:
        disk_free = 0

    per_row_spill_all = max(1, int(A)) * max(1, int(S)) * max(1, int(saved_w)) * max(1, int(elem_b)) * sh_n
    if not forced:
        if disk_free <= (64 << 30):
            return False, int(ram_chunk_rows)
        # Strict disk ceilings: >16 rows require BOTH >=128 GiB headroom AND <=50% of free disk; <=16 require >=64 GiB.
        hi_budget = min(max(0, disk_free - (128 << 30)), int(disk_free * 0.50))
        hi_rows = int(hi_budget // per_row_spill_all)
        lo_rows = min(16, int(max(0, disk_free - (64 << 30)) // per_row_spill_all))
        disk_cap = max(lo_rows, hi_rows) if hi_rows > 16 else lo_rows
        if disk_cap <= 0:
            return False, int(ram_chunk_rows)
        target = min(target, disk_cap)

    bs = max(1, int(bwd_bs))
    if target > bs:
        target = (target // bs) * bs
    target = max(1, target)

    # Balance uneven chunk remainders (e.g. B=64 with cap=36 -> 2 balanced chunks of 32 instead of 36+28).
    if target < int(B):
        n_chunks = int(math.ceil(int(B) / target))
        balanced = int(math.ceil(int(B) / n_chunks))
        if balanced > bs:
            balanced = int(math.ceil(balanced / bs)) * bs
        if 1 <= balanced <= target:
            target = balanced

    if not forced:
        if not (huge_layer_vram and saved_w > 16384 and target > int(ram_chunk_rows)):
            return False, int(ram_chunk_rows)

    return True, int(target if target >= int(ram_chunk_rows) else ram_chunk_rows)


def chunk_ckpt_enabled() -> bool:
    raw = os.environ.get("FITQ_FISHER_CHUNK_CKPT", "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def chunk_ckpt_paths(out_path: Path, sh_idx: int, sh_num: int) -> tuple[Path, Path]:
    base = Path(out_path) / f"chunk_ckpt_s{int(sh_idx)}_of_{int(sh_num)}.pt"
    return base, Path(f"{base}.sha256")


def build_chunk_ckpt_signature(
    *,
    model_path: Path,
    text_path: Path,
    sh_idx: int,
    sh_num: int,
    B: int,
    S: int,
    n_probes: int,
    seed: int,
    ref_spec: str,
    specs: list[str],
    within_layer_mode: str,
    eff_exp_accum: str,
    rot_in_max: int | None,
    dtype: torch.dtype,
    n_layers: int,
    n_experts: int,
    domains: list[str],
    my_pos: list[int],
    unit_uids: list[str],
    has_head: bool,
    emit_hout_sig: dict[str, Any] | None = None,
    split_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Immutable run signature verified strictly before resuming any per-chunk checkpoint.

    ``split_meta`` (runs on several machines): model and text are identified by content instead of by path, so that
    another machine can resume, and the batch sizes must be those of the finished chunks.
    """
    sig: dict[str, Any] = {
        "schema": CHUNK_CKPT_SCHEMA,
        "model": str(model_path.resolve()),
        "text_path": str(text_path.resolve()),
        "sh_idx": int(sh_idx),
        "sh_num": int(sh_num),
        "B": int(B),
        "S": int(S),
        "n_probes": int(n_probes),
        "seed": int(seed),
        "ref_spec": str(ref_spec),
        "specs": list(specs),
        "within_layer_mode": str(within_layer_mode),
        "eff_exp_accum": str(eff_exp_accum),
        "rot_in_max": None if rot_in_max is None else int(rot_in_max),
        "dtype": str(dtype),
        "n_layers": int(n_layers),
        "n_experts": int(n_experts),
        "domains": list(domains),
        "row_global_ids": [int(x) for x in my_pos],
        "unit_uids": list(unit_uids),
        "has_head": bool(has_head),
    }
    if emit_hout_sig is not None:
        sig["emit_hout"] = emit_hout_sig
    if split_meta is not None:
        del sig["model"], sig["text_path"]
        sig.update({k: v for k, v in split_meta.items() if k != "shards_here"})
        if emit_hout_sig is not None:
            sig["emit_hout"] = {k: v for k, v in emit_hout_sig.items() if k != "out_dir"}
    return sig


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def save_chunk_ckpt(
    out_path: Path,
    *,
    sh_idx: int,
    sh_num: int,
    signature: dict[str, Any],
    done_rows: int,
    a_unit_by_spec: dict[str, dict[str, np.ndarray]],
    a_head_by_spec: dict[str, np.ndarray] | None,
    route_counts: dict[str, dict[str, list[int]]],
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]],
    has_routed_energy: bool,
    exp_signed_coh: dict[str, dict[str, np.ndarray]],
    exp_incoh_dom_acc: dict[str, dict[str, dict[str, np.ndarray]]],
    exp_hits_dom_acc: dict[str, dict[str, np.ndarray]],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a SHA-256 verified mid-shard accumulator checkpoint keyed by ``done_rows``."""
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_p, sha_p = chunk_ckpt_paths(out_path, sh_idx, sh_num)
    payload = {
        "schema": CHUNK_CKPT_SCHEMA,
        "signature": signature,
        "done_rows": int(done_rows),
        "a_unit_by_spec": a_unit_by_spec,
        "a_head_by_spec": a_head_by_spec,
        "route_counts": route_counts,
        "routed_energy": routed_energy,
        "has_routed_energy": bool(has_routed_energy),
        "exp_signed_coh": exp_signed_coh,
        "exp_incoh_dom_acc": exp_incoh_dom_acc,
        "exp_hits_dom_acc": exp_hits_dom_acc,
    }
    if extra is not None:
        payload["extra"] = extra
    pid = os.getpid()
    tmp_p = ckpt_p.with_name(f".{ckpt_p.name}.{pid}.tmp")
    tmp_sha = sha_p.with_name(f".{sha_p.name}.{pid}.tmp")
    try:
        with open(tmp_p, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        digest = _file_sha256(tmp_p)
        with open(tmp_sha, "w", encoding="utf-8") as sf:
            sf.write(f"{digest}\n")
            sf.flush()
            os.fsync(sf.fileno())
        os.replace(tmp_p, ckpt_p)
        os.replace(tmp_sha, sha_p)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        tmp_sha.unlink(missing_ok=True)
        raise
    return ckpt_p


def load_chunk_ckpt(
    out_path: Path,
    *,
    sh_idx: int,
    sh_num: int,
    expected_signature: dict[str, Any],
    error_cls: type[Exception] = RuntimeError,
) -> dict[str, Any] | None:
    """Load & strictly verify a mid-shard chunk checkpoint; returns ``None`` if absent, raises on corruption/mismatch."""
    ckpt_p, sha_p = chunk_ckpt_paths(out_path, sh_idx, sh_num)
    has_pt, has_sha = ckpt_p.is_file(), sha_p.is_file()
    if not has_pt and not has_sha:
        return None
    if has_pt != has_sha:
        raise error_cls(
            f"corrupted fisher chunk checkpoint (missing companion file): pt={has_pt}, sha256={has_sha} ({ckpt_p})"
        )
    try:
        want_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]
        got_sha = _file_sha256(ckpt_p)
    except Exception as exc:
        raise error_cls(f"failed reading fisher chunk checkpoint {ckpt_p}: {exc}") from exc
    if not want_sha or got_sha != want_sha:
        raise error_cls(
            f"corrupted fisher chunk checkpoint SHA-256 mismatch for {ckpt_p}: expected {want_sha}, got {got_sha}"
        )
    try:
        doc = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise error_cls(f"corrupted fisher chunk checkpoint payload {ckpt_p}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != CHUNK_CKPT_SCHEMA:
        raise error_cls(f"invalid fisher chunk checkpoint schema in {ckpt_p}")
    got_sig = doc.get("signature")
    if got_sig != expected_signature:
        diffs = [
            k for k in sorted(set(expected_signature) | (set(got_sig) if isinstance(got_sig, dict) else set()))
            if not isinstance(got_sig, dict) or got_sig.get(k) != expected_signature.get(k)
        ]
        raise error_cls(
            f"fisher chunk checkpoint signature mismatch in {ckpt_p} (differing keys: {diffs[:8]}). "
            "Refusing to resume with changed model/text/options."
        )
    done_rows = doc.get("done_rows")
    B_tot = int(expected_signature["B"])
    if not isinstance(done_rows, int) or isinstance(done_rows, bool) or done_rows < 0 or done_rows > B_tot:
        raise error_cls(f"invalid done_rows={done_rows!r} in fisher chunk checkpoint {ckpt_p} (expected 0..{B_tot})")
    return doc


def remove_chunk_ckpt(out_path: Path, sh_idx: int, sh_num: int) -> None:
    """Cleanly delete the per-chunk checkpoint and its SHA-256 sidecar once final shard/sensitivity JSON is committed."""
    ckpt_p, sha_p = chunk_ckpt_paths(out_path, sh_idx, sh_num)
    ckpt_p.unlink(missing_ok=True)
    sha_p.unlink(missing_ok=True)


def fisher_standin_cache_budget_bytes(
    num_shards: int,
    *,
    max_host_ram_bytes: int | None = None,
    reserved_host_bytes: int = 0,
    n_chunks: int = 0,
    is_looped: bool = False,
    huge_layer_vram: bool = False,
    avail_host_ram_bytes: int | None = None,
) -> int:
    """Compute safe per-shard CPU cache budget for reusable Fisher stand-in weights (bytes).

    Deducts active host-RAM commitments (CPU-staged ``G_cur`` + shared-expert ``/dev/shm`` blobs) before
    sizing, and skips caching non-expert stand-ins on non-looped huge-MoE runs with ``<= 2`` chunks
    (where duplicating 40 layers of dense stand-ins across N shards burns ~40-47 GiB RAM to save < 10s).
    """
    env_raw = os.environ.get("FITQ_FISHER_STANDIN_CACHE_GIB")
    if env_raw is not None and env_raw.strip() != "":
        try:
            return max(0, int(float(env_raw.strip()) * (1 << 30)))
        except ValueError:
            pass
    if huge_layer_vram and (not is_looped) and (0 < int(n_chunks) <= 2):
        return 0
    headroom = avail_host_ram_bytes
    if headroom is None:
        from fitq.convert.runner import available_host_ram_bytes

        headroom = available_host_ram_bytes(fallback=None)
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        cap_b = int(max_host_ram_bytes)
        headroom = cap_b if headroom is None else min(int(headroom), cap_b)
    if headroom is None:
        return 4 << 30
    headroom = max(0, int(headroom) - max(0, int(reserved_host_bytes)))
    if headroom < (8 << 30):
        return 0
    per_shard = int((headroom * 0.20) // max(1, int(num_shards)))
    return min(per_shard, 12 << 30)

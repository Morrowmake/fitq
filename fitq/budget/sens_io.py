# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Spill-to-disk tensor stores, clean-cache I/O, idempotent clean-shard merge, wave planning, and RAM budgets."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import shutil
from typing import Any
import warnings

import torch

CLEAN_CACHE_FORMAT = "fitq-sens-clean-cache/1"
CLEAN_SHARD_FORMAT = "fitq-sens-clean-shard/1"
CLEAN_ROUTE_FORMAT = "fitq-sens-clean-route/1"
_DTYPE_BY_STR: dict[str, torch.dtype] = {
    "torch.float32": torch.float32, "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16, "torch.float64": torch.float64,
}


class AutoSensitivityError(ValueError):
    """Hard refusal for invalid auto-sensitivity inputs, unmatched units, or non-finite measurements."""


def _sublayer_of_role(role: str) -> str:
    return "mlp" if str(role).lower() in ("experts", "shared", "mlp", "mlp_up", "mlp_down") else "attn"


def _sublayer_of_uid(uid: str, role: str | None = None) -> str:
    if role:
        return _sublayer_of_role(role)
    lo = str(uid).lower()
    return "mlp" if any(tok in lo for tok in (".experts", ".mlp", ".shared", ".gate_proj", ".up_proj", ".down_proj", ".w1", ".w2", ".w3")) else "attn"


def _role_group_of_unit(uid: str, role: str | None = None) -> str:
    """Role-separated 2-point anchor group: ``experts_down`` | ``experts_gate_up`` | ``attn`` | ``mlp``."""
    r = str(role or "").lower()
    u_lo = str(uid).lower()
    if r == "experts" or ".experts." in u_lo:
        return "experts_down" if u_lo.endswith(".down") else "experts_gate_up"
    return _sublayer_of_uid(uid, role)


# ---------------------------------------------------------------------------------------------------- spill & clean-cache I/O
def _fadvise_dontneed(fd: int, off: int = 0, nbytes: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, off, nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _write_raw_tensor_bin(fp: Path, t_cpu: torch.Tensor) -> tuple[Path, tuple[int, ...], torch.dtype, int]:
    t_c = t_cpu.detach().cpu().contiguous()
    tb = int(t_c.numel()) * int(t_c.element_size())
    row_b = int(t_c[0].numel()) * int(t_c.element_size()) if (t_c.ndim >= 1 and t_c.shape[0] > 0) else tb
    fd = os.open(fp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with memoryview(t_c.view(torch.uint8).numpy()).cast("B") as mv:
            off = 0
            while off < len(mv):
                off += os.write(fd, mv[off:])
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)
    return (fp, tuple(t_c.shape), t_c.dtype, row_b)


def _read_raw_tensor_slice(
    meta: tuple[Path, tuple[int, ...], torch.dtype, int], r0: int, r1: int, *, drop_cache: bool = True,
) -> torch.Tensor:
    fp, shape, dt, row_b = meta
    n_total = int(shape[0]) if shape else 0
    r0_c = max(0, min(n_total, int(r0)))
    r1_c = max(r0_c, min(n_total, int(r1)))
    n_rows = r1_c - r0_c
    if n_rows == 0:
        return torch.empty((0, *shape[1:]), dtype=dt)
    nbytes, off = n_rows * row_b, r0_c * row_b
    fd = os.open(fp, os.O_RDONLY)
    try:
        buf, rem, cur_off = bytearray(), nbytes, off
        while rem > 0:
            chunk = os.pread(fd, rem, cur_off)
            if not chunk:
                raise EOFError(f"{fp}: short read at byte {cur_off}")
            buf.extend(chunk)
            cur_off += len(chunk)
            rem -= len(chunk)
        if drop_cache:
            _fadvise_dontneed(fd, off, nbytes)
    finally:
        os.close(fd)
    return torch.frombuffer(buf, dtype=dt).reshape((n_rows, *shape[1:]))


def pwrite_raw_tensor_rows(
    cache_dir: Path, filename: str, t_cpu: torch.Tensor, row0: int, total_rows: int,
) -> dict[str, Any]:
    """Write a disjoint contiguous row slice into ``cache_dir/.tmp_<filename>`` at byte offset ``row0 * row_bytes``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    t_c = t_cpu.detach().cpu().contiguous()
    if t_c.ndim < 1 or int(t_c.shape[0]) <= 0:
        raise AutoSensitivityError(f"pwrite_raw_tensor_rows({filename}): expected non-empty tensor, got shape {tuple(t_c.shape)}")
    n_rows = int(t_c.shape[0])
    r0_i, tot_i = int(row0), int(total_rows)
    if r0_i < 0 or (r0_i + n_rows) > tot_i:
        raise AutoSensitivityError(f"pwrite_raw_tensor_rows({filename}): row slice [{r0_i}, {r0_i + n_rows}) out of [0, {tot_i})")
    row_b = int(t_c[0].numel()) * int(t_c.element_size())
    byte_off = r0_i * row_b
    tmp_name = f".tmp_{filename}"
    fp = cache_dir / tmp_name
    fd = os.open(fp, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        with memoryview(t_c.view(torch.uint8).numpy()).cast("B") as mv:
            written = 0
            while written < len(mv):
                written += os.pwrite(fd, mv[written:], byte_off + written)
        _fadvise_dontneed(fd, byte_off, n_rows * row_b)
    finally:
        os.close(fd)
    return {
        "file": filename,
        "tmp_file": tmp_name,
        "shape": [tot_i, *(int(x) for x in t_c.shape[1:])],
        "dtype": str(t_c.dtype),
        "row_bytes": int(row_b),
        "nbytes": int(tot_i) * int(row_b),
    }


class _TensorSpillStore:
    """Bounded-VRAM / bounded-RAM CPU / raw-binary disk spill store (shared by history, stream bank, and q-cache)."""

    def __init__(self, spill_dir: Path, mem_cap_bytes: int, *, prefix: str = "h",
                 vram_dev: torch.device | None = None, vram_cap_bytes: int = 0,
                 vram_reserve_gib: float | None = None):
        self.spill_dir, self.mem_cap_bytes, self._prefix = Path(spill_dir), max(0, int(mem_cap_bytes)), prefix
        self.vram_dev = vram_dev if (vram_dev is not None and vram_dev.type == "cuda") else None
        self.vram_cap_bytes = max(0, int(vram_cap_bytes)) if self.vram_dev is not None else 0
        self._vram_reserve_gib = None if vram_reserve_gib is None else float(vram_reserve_gib)
        self._vram: dict[int, torch.Tensor] = {}
        self._mem: dict[int, torch.Tensor] = {}
        self._disk: dict[int, tuple[Path, tuple[int, ...], torch.dtype, int]] = {}
        self._vram_bytes = self._mem_bytes = self._disk_bytes = self._seq = 0
        self.peak_live_slots = self.peak_live_bytes = 0

    def _record_peak(self) -> None:
        live_slots = len(self._vram) + len(self._mem) + len(self._disk)
        live_bytes = self._vram_bytes + self._mem_bytes + self._disk_bytes
        if live_slots > self.peak_live_slots:
            self.peak_live_slots = live_slots
        if live_bytes > self.peak_live_bytes:
            self.peak_live_bytes = live_bytes

    def _effective_vram_reserve_gib(self) -> float:
        from fitq.convert.runner import proportional_vram_reserve_gib as _proportional_vram_reserve_gib

        if self._vram_reserve_gib is not None:
            return self._vram_reserve_gib
        return _proportional_vram_reserve_gib(self.vram_dev, max_gib=8.0, frac=0.15)

    def _has_vram_headroom(self, needed_new_bytes: int) -> bool:
        from fitq.convert.runner import vram_budget_bytes as _vram_budget_bytes

        if self.vram_dev is None or self.vram_cap_bytes <= 0:
            return False
        res_gib = self._effective_vram_reserve_gib()
        budget = _vram_budget_bytes(self.vram_dev, reserve_gib=res_gib)
        if needed_new_bytes <= 0:
            return budget > 0
        return needed_new_bytes <= budget

    def can_keep_on_vram(self, nbytes: int, *, replace_key: int | None = None) -> bool:
        """True when a new tensor of ``nbytes`` fits inside both the logical VRAM cap and live free headroom."""
        if self.vram_dev is None or self.vram_cap_bytes <= 0 or nbytes <= 0:
            return False
        repl_b = 0
        if replace_key is not None and replace_key in self._vram:
            old = self._vram[replace_key]
            repl_b = int(old.numel()) * int(old.element_size())
        if (self._vram_bytes - repl_b + int(nbytes)) > self.vram_cap_bytes:
            return False
        return self._has_vram_headroom(int(nbytes))

    def put(
        self, key: int, t: torch.Tensor, *, first_wins: bool = False, overwrite_file: bool = False,
        copy_vram: bool = True,
    ) -> None:
        from fitq.convert.runner import same_device as _same_device

        if first_wins and (key in self._vram or key in self._mem or key in self._disk):
            return
        tb = int(t.numel()) * int(t.element_size())
        if not first_wins:
            self.pop(key, keep_disk=overwrite_file)
        need_new_vram = tb if copy_vram else 0
        can_vram = (
            self.vram_dev is not None
            and _same_device(t.device, self.vram_dev)
            and (self._vram_bytes + tb <= self.vram_cap_bytes)
            and self._has_vram_headroom(need_new_vram)
        )
        if can_vram:
            if key in self._disk:
                old_m = self._disk.pop(key)
                self._disk_bytes = max(0, self._disk_bytes - (int(old_m[1][0]) * int(old_m[3]) if old_m[1] else 0))
                Path(old_m[0]).unlink(missing_ok=True)
            self._vram[key] = t.detach().clone() if copy_vram else t.detach()
            self._vram_bytes += tb
            self._record_peak()
            return
        t_cpu = t.detach().to("cpu", copy=True).contiguous() if (first_wins or t.is_cuda) else t.detach().cpu().contiguous()
        if not (overwrite_file and key in self._disk) and (self._mem_bytes + tb <= self.mem_cap_bytes):
            if key in self._disk:
                old_m = self._disk.pop(key)
                self._disk_bytes = max(0, self._disk_bytes - (int(old_m[1][0]) * int(old_m[3]) if old_m[1] else 0))
            self._mem[key] = t_cpu
            self._mem_bytes += tb
            self._record_peak()
            return
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        if overwrite_file and key in self._disk:
            old_m = self._disk[key]
            self._disk_bytes = max(0, self._disk_bytes - (int(old_m[1][0]) * int(old_m[3]) if old_m[1] else 0))
            fp = old_m[0]
        else:
            fp = self.spill_dir / f"{self._prefix}{self._seq if first_wins else key:03d}.bin"
        self._seq += 1
        meta = _write_raw_tensor_bin(fp, t_cpu)
        self._disk[key] = meta
        self._disk_bytes += int(meta[1][0]) * int(meta[3]) if meta[1] else tb
        del t_cpu
        self._record_peak()

    def alloc_slot(self, t: torch.Tensor, *, copy_vram: bool = True) -> int:
        k = self._seq
        self._seq += 1
        self.put(k, t, copy_vram=copy_vram)
        return k

    def get_slice(self, key: int, r0: int, r1: int, *, drop_cache: bool = False) -> torch.Tensor:
        if key in self._vram:
            return self._vram[key][r0:r1]
        if key in self._mem:
            return self._mem[key][r0:r1]
        return _read_raw_tensor_slice(self._disk[key], r0, r1, drop_cache=drop_cache)

    def get_full(self, key: int, *, drop_cache: bool = False) -> torch.Tensor:
        if key in self._vram:
            return self._vram[key]
        if key in self._mem:
            return self._mem[key]
        return self.get_slice(key, 0, int(self._disk[key][1][0]), drop_cache=drop_cache)

    def get(self, key: int, dev: torch.device) -> torch.Tensor | None:
        from fitq.convert.runner import same_device as _same_device

        if key in self._vram:
            t = self._vram[key]
            return t if _same_device(t.device, dev) else t.to(dev)
        if key in self._mem:
            return self._mem[key].to(dev)
        if key in self._disk:
            return self.get_full(key, drop_cache=True).to(dev)
        return None

    def evict_vram_to_cpu(self, target_bytes: int | None = None) -> int:
        """Demote resident GPU entries to CPU RAM (or disk spill if RAM cap is full), returning bytes freed."""
        freed = 0
        for key in list(self._vram.keys()):
            if target_bytes is not None and freed >= int(target_bytes):
                break
            t_gpu = self._vram.pop(key)
            tb = int(t_gpu.numel()) * int(t_gpu.element_size())
            self._vram_bytes = max(0, self._vram_bytes - tb)
            t_cpu = t_gpu.detach().to("cpu", copy=True).contiguous()
            del t_gpu
            if self._mem_bytes + tb <= self.mem_cap_bytes:
                self._mem[key] = t_cpu
                self._mem_bytes += tb
            else:
                self.spill_dir.mkdir(parents=True, exist_ok=True)
                fp = self.spill_dir / f"{self._prefix}{key:03d}.bin"
                meta = _write_raw_tensor_bin(fp, t_cpu)
                self._disk[key] = meta
                self._disk_bytes += int(meta[1][0]) * int(meta[3]) if meta[1] else tb
            del t_cpu
            freed += tb
        self._record_peak()
        return freed

    def can_fit_in_mem_or_vram(self, t: torch.Tensor) -> bool:
        from fitq.convert.runner import same_device as _same_device

        tb = int(t.numel()) * int(t.element_size())
        if (
            self.vram_dev is not None
            and _same_device(t.device, self.vram_dev)
            and (self._vram_bytes + tb <= self.vram_cap_bytes)
            and self._has_vram_headroom(tb)
        ):
            return True
        return (self._mem_bytes + tb) <= self.mem_cap_bytes

    def pop_matching(self, pred: Callable[[int], bool]) -> None:
        keys = [k for k in (set(self._vram) | set(self._mem) | set(self._disk)) if pred(k)]
        for k in keys:
            self.pop(k)

    def pop(self, key: int, *, keep_disk: bool = False) -> None:
        if key in self._vram:
            old = self._vram.pop(key)
            self._vram_bytes = max(0, self._vram_bytes - int(old.numel()) * int(old.element_size()))
        if key in self._mem:
            old = self._mem.pop(key)
            self._mem_bytes = max(0, self._mem_bytes - int(old.numel()) * int(old.element_size()))
        if not keep_disk and key in self._disk:
            old_m = self._disk.pop(key)
            self._disk_bytes = max(0, self._disk_bytes - (int(old_m[1][0]) * int(old_m[3]) if old_m[1] else 0))
            Path(old_m[0]).unlink(missing_ok=True)

    @property
    def vram_count(self) -> int:
        return len(self._vram)

    @property
    def vram_bytes(self) -> int:
        return self._vram_bytes

    @property
    def disk_count(self) -> int:
        return len(self._disk)

    def clear(self) -> None:
        self._vram.clear()
        self._mem.clear()
        for meta in self._disk.values():
            Path(meta[0]).unlink(missing_ok=True)
        self._disk.clear()
        self._vram_bytes = self._mem_bytes = self._disk_bytes = 0
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)

    close = clear


class _OverlayHist:
    """Per-stream history view over clean store with mutated overrides."""

    def __init__(self, base: Any, overrides: dict[int, int], slice_fn):
        self.base, self.overrides, self.slice_fn = base, overrides, slice_fn

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        if idx in self.overrides:
            return self.slice_fn(self.overrides[idx], r0, r1)
        return self.base.get_slice(idx, r0, r1) if hasattr(self.base, "get_slice") else self.base[idx][r0:r1]


def _clean_cache_sig(
    model_path: Path, ids: torch.Tensor, domains: list[str], n_layers: int, sched: list[tuple[int, int]],
    dtype: torch.dtype, is_moe: bool, n_experts: int, *, route_rows: int | str | None = None,
    sensitivity_mode: str = "1pt-legacy", seed: int = 0, kl_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    from fitq.convert.sources import _mask_sha256
    from fitq.text.kl_mask import kl_mask_sha256 as _kl_mask_sha256

    cfg_p = model_path / "config.json"
    ids_c = ids.detach().cpu().contiguous()
    rr_val: int | str = int(ids_c.shape[0]) if route_rows is None else (str(route_rows) if isinstance(route_rows, str) else int(route_rows))
    sig: dict[str, Any] = {
        "format": CLEAN_CACHE_FORMAT,
        "config_sha256": hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p.is_file() else "",
        "ids_sha256": hashlib.sha256(ids_c.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "rows": int(ids_c.shape[0]), "route_rows": rr_val, "seq_len": int(ids_c.shape[1]),
        "domains": list(domains), "n_layers": int(n_layers),
        "schedule": [[int(l), int(p)] for l, p in sched],
        "dtype": str(dtype), "is_moe": bool(is_moe), "n_experts": int(n_experts),
    }
    if kl_mask is not None:
        sig["kl_mask_sha256"] = _kl_mask_sha256(kl_mask)
    if valid_mask is not None:
        sig["valid_mask_sha256"] = _mask_sha256(valid_mask)
    if sensitivity_mode != "1pt-legacy":
        sig["sensitivity_mode"] = str(sensitivity_mode)
        sig["a8_seed"] = int(seed)
    return sig


def _write_clean_bin(cache_dir: Path, filename: str, t_cpu: torch.Tensor) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst, tmp = cache_dir / filename, cache_dir / f".{filename}.tmp.{os.getpid()}"
    meta = _write_raw_tensor_bin(tmp, t_cpu)
    os.replace(tmp, dst)
    return {"file": filename, "shape": [int(x) for x in meta[1]], "dtype": str(meta[2]),
            "row_bytes": int(meta[3]), "nbytes": int(dst.stat().st_size)}


class _ReadOnlyCleanStore:
    """Verified read-only view of a shared clean-pass activation cache across shards."""

    def __init__(self, cache_dir: Path, want_sig: dict[str, Any]):
        self.cache_dir, meta_p = Path(cache_dir), Path(cache_dir) / "clean_meta.json"
        if not meta_p.is_file():
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: missing clean_meta.json")
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: unreadable clean_meta.json: {e}") from None
        have_sig = meta.get("signature")
        if have_sig != want_sig:
            diffs = [f"{k}: {have_sig.get(k) if isinstance(have_sig, dict) else None!r} != {want_sig[k]!r}"
                     for k in want_sig if not isinstance(have_sig, dict) or have_sig.get(k) != want_sig[k]]
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: signature mismatch ({'; '.join(diffs[:4])})")
        entries = meta.get("entries") or {}
        self._disk = {idx: self._parse_entry(entries.get(str(idx)), f"entry {idx}") for idx in range(len(want_sig["schedule"]) + 1)}
        self._final_norm = self._parse_entry(meta.get("final_norm"), "final_norm entry")
        self._views: OrderedDict[int | str, torch.Tensor] = OrderedDict()
        self._max_views = 4
        self.route_counts: dict[str, dict[str, list[int]]] | None = meta.get("route_counts")
        self.route_rows_used: int | None = int(meta["route_rows_used"]) if meta.get("route_rows_used") is not None else None

    def _parse_entry(self, ent: Any, label: str) -> tuple[Path, tuple[int, ...], torch.dtype, int]:
        if not isinstance(ent, dict):
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: missing {label}")
        fp = self.cache_dir / str(ent["file"])
        if not fp.is_file():
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: missing file {fp.name}")
        if fp.stat().st_size != int(ent["nbytes"]):
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: {fp.name} size {fp.stat().st_size} != expected {ent['nbytes']}")
        dt = _DTYPE_BY_STR.get(str(ent["dtype"]))
        if dt is None:
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: unsupported dtype {ent['dtype']!r}")
        return (fp, tuple(int(x) for x in ent["shape"]), dt, int(ent["row_bytes"]))

    def _view(self, key: int | str, meta: tuple[Path, tuple[int, ...], torch.dtype, int]) -> torch.Tensor:
        t = self._views.get(key)
        if t is not None:
            self._views.move_to_end(key)
            return t
        fp, shape, dt, _row_b = meta
        numel = math.prod(shape) if shape else 0
        if numel == 0:
            t = torch.empty(shape, dtype=dt)
        else:
            # Read-only MAP_SHARED|PROT_READ mmap prevents COW private-RAM inflation on GPU H2D transfers.
            with open(fp, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                t = torch.frombuffer(mm, dtype=dt, count=numel).reshape(shape)
        self._views[key] = t
        while len(self._views) > self._max_views:
            self._views.popitem(last=False)
        return t

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        return self._view(idx, self._disk[idx])[r0:r1]

    def get_full(self, idx: int) -> torch.Tensor:
        return self._view(idx, self._disk[idx])

    def get_final_norm(self) -> torch.Tensor:
        return self._view("final_norm", self._final_norm)

    def close(self) -> None:
        self._views.clear()


# ---------------------------------------------------------------------------------------------------- clean-shard merge & waves
def parse_row_slice(spec: str, *, flag_name: str = "--route-only-slice") -> tuple[int, int]:
    """Parse half-open row slice ``r0:r1`` with ``0 <= r0 < r1``."""
    parts = str(spec).strip().split(":")
    if len(parts) != 2:
        raise AutoSensitivityError(f"{flag_name} {spec!r}: expected r0:r1 (e.g. 0:16)")
    try:
        r0, r1 = int(parts[0]), int(parts[1])
    except ValueError:
        raise AutoSensitivityError(f"{flag_name} {spec!r}: bounds must be integers") from None
    if r0 < 0 or r1 <= r0:
        raise AutoSensitivityError(f"{flag_name} {spec!r}: require 0 <= r0 < r1")
    return r0, r1


def accumulate_route_counts(dst: dict[str, dict[str, list[int]]], src: dict[str, dict[str, list[int]]] | None) -> None:
    """Exact integer elementwise addition of ``src`` MoE route_counts into ``dst``."""
    if not isinstance(src, dict):
        return
    for dom, by_l in src.items():
        if not isinstance(by_l, dict):
            continue
        d_dst = dst.setdefault(str(dom), {})
        for lk, vec in by_l.items():
            if not isinstance(vec, list):
                continue
            lk_s = str(lk)
            if lk_s not in d_dst:
                d_dst[lk_s] = [int(x) for x in vec]
            else:
                cur = d_dst[lk_s]
                if len(cur) != len(vec):
                    raise AutoSensitivityError(f"route_counts length mismatch for domain={dom!r} layer={lk_s}: {len(cur)} != {len(vec)}")
                for i, v in enumerate(vec):
                    cur[i] += int(v)


def merge_clean_shards(cache_dir: Path | str, num_shards: int) -> dict[str, Any]:
    """Verify and atomically finalize ``N`` parallel ``--clean-shard`` outputs (+ optional ``--route-only-slice`` waves)."""
    from fitq.convert.runner import check_cold_expert_coverage as _check_cold_expert_coverage
    from fitq.convert.runtime.atomic import atomic_write_json

    cdir = Path(cache_dir)
    n = int(num_shards)
    if n < 1:
        raise AutoSensitivityError(f"--clean-merge: expected N >= 1, got {num_shards!r}")
    shard_paths = [cdir / f"clean_shard_{i}.json" for i in range(n)]
    shards: list[dict[str, Any]] = []
    for i, sp in enumerate(shard_paths):
        if not sp.is_file():
            raise AutoSensitivityError(f"--clean-merge: missing {sp.name} in {cdir}")
        try:
            doc = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoSensitivityError(f"--clean-merge: unreadable {sp.name}: {e}") from None
        if not isinstance(doc, dict) or doc.get("format") != CLEAN_SHARD_FORMAT:
            raise AutoSensitivityError(f"--clean-merge: {sp.name} has unexpected format {doc.get('format') if isinstance(doc, dict) else None!r}")
        if int(doc.get("shard", -1)) != i or int(doc.get("num_shards", -1)) != n:
            raise AutoSensitivityError(f"--clean-merge: {sp.name} claims shard {doc.get('shard')}/{doc.get('num_shards')}, expected {i}/{n}")
        shards.append(doc)

    ref = shards[0]
    ref_sig = ref.get("signature")
    if not isinstance(ref_sig, dict):
        raise AutoSensitivityError("--clean-merge: shard 0 missing signature")
    total_rows = int(ref["total_rows"])
    is_moe = bool(ref.get("is_moe"))
    n_experts = int(ref.get("n_experts") or 0)
    n_layers = int(ref.get("n_layers") or 0)
    domains = list(ref.get("domains") or [])

    row_ranges: list[tuple[int, int]] = []
    extra_ranges: list[tuple[int, int]] = []
    entries_ref: dict[str, dict[str, Any]] | None = None
    fn_ref: dict[str, Any] | None = None
    route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains} if (is_moe and n_experts > 0) else {}
    total_route_rows = 0

    for i, doc in enumerate(shards):
        if doc.get("signature") != ref_sig:
            raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json signature mismatch against shard 0")
        for k in ("total_rows", "is_moe", "n_experts", "n_layers", "domains"):
            if doc.get(k) != ref.get(k):
                raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json mismatch on {k!r}")
        rr = doc.get("row_range")
        if not (isinstance(rr, list) and len(rr) == 2):
            raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json malformed row_range {rr!r}")
        r0, r1 = int(rr[0]), int(rr[1])
        if r0 < 0 or r1 < r0 or r1 > total_rows:
            raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json row_range [{r0}, {r1}) out of [0, {total_rows})")
        if r1 > r0:
            row_ranges.append((r0, r1))
            if entries_ref is None:
                entries_ref = doc.get("entries")
                fn_ref = doc.get("final_norm")
            elif doc.get("entries") != entries_ref or doc.get("final_norm") != fn_ref:
                raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json tensor metadata disagrees with prior shard")
        er = doc.get("extra_row_range")
        if isinstance(er, list) and len(er) == 2 and int(er[1]) > int(er[0]):
            extra_ranges.append((int(er[0]), int(er[1])))
        if is_moe and n_experts > 0:
            accumulate_route_counts(route_counts, doc.get("route_counts"))
        total_route_rows += int(doc.get("route_rows_used") or 0)

    # Verify exact disjoint contiguous partition of [0, total_rows)
    row_ranges.sort()
    cursor = 0
    for r0, r1 in row_ranges:
        if r0 != cursor:
            raise AutoSensitivityError(f"--clean-merge: KL row_ranges do not form contiguous partition of [0, {total_rows}): {row_ranges}")
        cursor = r1
    if cursor != total_rows:
        raise AutoSensitivityError(f"--clean-merge: KL row_ranges cover [0, {cursor}), expected [0, {total_rows})")
    if extra_ranges:
        extra_ranges.sort()
        ecur = 0
        for e0, e1 in extra_ranges:
            if e0 != ecur:
                raise AutoSensitivityError(f"--clean-merge: extra_row_ranges have gap/overlap: {extra_ranges}")
            ecur = e1

    # Merge any Phase-2 adaptive --route-only-slice files
    route_files = sorted(cdir.glob("clean_route_*.json"))
    route_slices: list[tuple[int, int, Path, dict[str, Any]]] = []
    for rf in route_files:
        try:
            rdoc = json.loads(rf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoSensitivityError(f"--clean-merge: unreadable {rf.name}: {e}") from None
        if not isinstance(rdoc, dict) or rdoc.get("format") != CLEAN_ROUTE_FORMAT:
            raise AutoSensitivityError(f"--clean-merge: {rf.name} has unexpected format {rdoc.get('format') if isinstance(rdoc, dict) else None!r}")
        if rdoc.get("signature") != ref_sig:
            raise AutoSensitivityError(f"--clean-merge: {rf.name} signature mismatch against clean shards")
        sl = rdoc.get("slice")
        if not (isinstance(sl, list) and len(sl) == 2 and int(sl[0]) >= 0 and int(sl[1]) > int(sl[0])):
            raise AutoSensitivityError(f"--clean-merge: {rf.name} malformed slice {sl!r}")
        route_slices.append((int(sl[0]), int(sl[1]), rf, rdoc))
    route_slices.sort(key=lambda t: (t[0], t[1]))
    rcur = 0
    for a0, a1, rf, rdoc in route_slices:
        if a0 != rcur:
            raise AutoSensitivityError(f"--clean-merge: adaptive route slice {rf.name} [{a0}, {a1}) has gap/overlap at cursor {rcur}")
        rcur = a1
        if is_moe and n_experts > 0:
            accumulate_route_counts(route_counts, rdoc.get("route_counts"))
        total_route_rows += int(rdoc.get("rows_used") or (a1 - a0))

    if not isinstance(entries_ref, dict) or not isinstance(fn_ref, dict):
        raise AutoSensitivityError("--clean-merge: no shard produced activation cache entries")
    n_steps = len(ref_sig.get("schedule") or []) + 1
    clean_entries: dict[str, dict[str, Any]] = {}
    renames: list[tuple[Path, Path]] = []
    def _queue_idempotent_rename(tmp_p: Path, dst_p: Path, exp_nbytes: int, label: str) -> None:
        if tmp_p.is_file():
            if tmp_p.stat().st_size != exp_nbytes:
                raise AutoSensitivityError(f"--clean-merge: {tmp_p.name} size {tmp_p.stat().st_size} != expected {exp_nbytes}")
            renames.append((tmp_p, dst_p))
        elif dst_p.is_file():
            if dst_p.stat().st_size != exp_nbytes:
                raise AutoSensitivityError(f"--clean-merge: {dst_p.name} size {dst_p.stat().st_size} != expected {exp_nbytes}")
        else:
            raise AutoSensitivityError(f"--clean-merge: missing temp {label} file {tmp_p.name}")

    for idx in range(n_steps):
        ent = entries_ref.get(str(idx))
        if not isinstance(ent, dict):
            raise AutoSensitivityError(f"--clean-merge: missing activation entry {idx}")
        _queue_idempotent_rename(
            cdir / str(ent.get("tmp_file") or f".tmp_{ent['file']}"), cdir / str(ent["file"]), int(ent["nbytes"]), "activation",
        )
        clean_entries[str(idx)] = {k: v for k, v in ent.items() if k != "tmp_file"}

    _queue_idempotent_rename(
        cdir / str(fn_ref.get("tmp_file") or f".tmp_{fn_ref['file']}"), cdir / str(fn_ref["file"]), int(fn_ref["nbytes"]), "final_norm",
    )
    fn_meta = {k: v for k, v in fn_ref.items() if k != "tmp_file"}

    if is_moe and n_experts > 0:
        if sum(sum(c) for dm in route_counts.values() for c in dm.values()) <= 0:
            raise AutoSensitivityError("MoE route_counts captured 0 routed tokens across clean shards")
        _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)

    for src_p, dst_p in renames:
        os.replace(src_p, dst_p)

    meta_p = cdir / "clean_meta.json"
    atomic_write_json(
        meta_p,
        {
            "signature": ref_sig,
            "entries": clean_entries,
            "final_norm": fn_meta,
            "route_counts": route_counts if (is_moe and n_experts > 0) else None,
            "route_rows_used": int(total_route_rows),
        },
        indent=2,
        sort_keys=True,
        trailing_newline=True,
    )
    for sp in shard_paths:
        sp.unlink(missing_ok=True)
    for _, _, rf, _ in route_slices:
        rf.unlink(missing_ok=True)
    return {
        "path": str(meta_p),
        "clean_only": True,
        "clean_merge": n,
        "route_rows_used": int(total_route_rows),
    }


DEFAULT_AUTO_STREAM_WAVE_MAX: int = 12
DEFAULT_SENS_STREAM_RAM_CAP_PER_SHARD_BYTES: int = 16 << 30
DEFAULT_SENS_STREAM_RAM_CAP_AGG_BYTES: int = 64 << 30


def resolve_stream_wave_size(
    stream_wave_size: int | str | None,
    *,
    stream_ram_cap_bytes: int,
    slot_bytes: int,
    est_live_slots_per_stream: int,
    total_streams: int,
    has_history: bool,
    num_shards: int = 1,
    stream_vram_cap_bytes: int = 0,
) -> int:
    """Resolve ``--stream-wave-size`` (``'auto'`` or positive int) for bounded-RAM/VRAM wave propagation.

    Divides ``stream_ram_cap_bytes`` by ``num_shards`` (default ``1``), accounts for bounded GPU
    stream capacity ``stream_vram_cap_bytes`` when resident streams stay in VRAM, and clamps auto
    waves to ``[2, min(total_streams, 12)]`` so multi-GPU hosts stay memory-bounded without
    re-running full model passes needlessly.
    """
    is_auto = stream_wave_size is None or (isinstance(stream_wave_size, str) and stream_wave_size.strip().lower() == "auto")
    if isinstance(num_shards, bool) or int(num_shards) < 1:
        raise AutoSensitivityError(f"num_shards must be a positive integer, got {num_shards!r}")
    if not is_auto:
        if isinstance(stream_wave_size, bool):
            raise AutoSensitivityError(f"--stream-wave-size must be 'auto' or a positive integer, got {stream_wave_size!r}")
        try:
            val = int(stream_wave_size)
        except (TypeError, ValueError):
            raise AutoSensitivityError(f"--stream-wave-size must be 'auto' or a positive integer, got {stream_wave_size!r}") from None
        if val < 1:
            raise AutoSensitivityError(f"--stream-wave-size must be >= 1, got {val}")
        return val
    tot_s = max(0, int(total_streams))
    if tot_s <= 1:
        return max(1, tot_s)
    per_stream_bytes = max(1, int(est_live_slots_per_stream)) * max(1, int(slot_bytes))
    per_shard_cap_b = max(0, int(stream_ram_cap_bytes)) // int(num_shards)
    eff_cap_b = max(per_shard_cap_b, max(0, int(stream_vram_cap_bytes)))
    # Tiny synthetic tensors (< 64 MiB total AND within per-shard RAM cap) stay single-wave.
    if tot_s * per_stream_bytes <= min(eff_cap_b, 64 << 20):
        return tot_s
    fit = int(eff_cap_b // per_stream_bytes)
    return max(2, min(tot_s, fit, DEFAULT_AUTO_STREAM_WAVE_MAX))


def enumerate_layer_stream_items(
    l: int,
    layer_units: list[Any],
    *,
    is_anchor: bool,
    my_direct_uids: set[str],
    is_2pt: bool,
    sub_order: tuple[str, ...],
) -> list[tuple[str, str | None]]:
    """Return per-probe-tag atomic stream descriptors ``('direct', uid) | ('submap', grp) | ('map', None)`` for layer ``l``."""
    grp_fn = (lambda u: _role_group_of_unit(u.uid, u.role)) if is_2pt else (lambda u: _sublayer_of_role(u.role))
    nonempty_grps = [(g, us) for g in sub_order if (us := [u for u in layer_units if grp_fn(u) == g])]
    need_submap = bool(is_anchor and len(nonempty_grps) >= 2)
    direct_units = [u for u in layer_units if u.uid in my_direct_uids]
    single_grp_by_uid = {us[0].uid: g for g, us in nonempty_grps if len(us) == 1} if need_submap else {}
    direct_covered_grps = {single_grp_by_uid[u.uid] for u in direct_units if u.uid in single_grp_by_uid}
    items: list[tuple[str, str | None]] = [("direct", u.uid) for u in direct_units]
    if need_submap:
        items.extend(("submap", g) for g, _ in nonempty_grps if g not in direct_covered_grps)
    if is_anchor:
        items.append(("map", None))
    return items


def plan_stream_waves(
    origin_layers: list[int],
    by_layer: dict[int, list[Any]],
    *,
    my_anchor_layers: set[int],
    my_direct_uids: set[str],
    probe_tags: tuple[str, ...],
    is_2pt: bool,
    sub_order: tuple[str, ...],
    wave_size: int,
) -> tuple[list[dict[int, dict[str, dict[str, Any]]]], int]:
    """Partition shard stream origins into ascending waves each emitting ``<= wave_size`` streams."""
    w_lim = max(1, int(wave_size))
    waves: list[dict[int, dict[str, dict[str, Any]]]] = []
    cur_wave: dict[int, dict[str, dict[str, Any]]] = {}
    cur_count = 0
    total_streams = 0

    def _flush() -> None:
        nonlocal cur_wave, cur_count
        if cur_count > 0:
            waves.append(cur_wave)
            cur_wave = {}
            cur_count = 0

    def _add_item(l_i: int, pt_i: str, kind: str, ident: str | None) -> None:
        nonlocal cur_count
        l_map = cur_wave.setdefault(l_i, {})
        wf = l_map.setdefault(pt_i, {"direct_uids": set(), "sub_grps": set(), "map": False})
        if kind == "direct" and ident is not None:
            wf["direct_uids"].add(ident)
        elif kind == "submap" and ident is not None:
            wf["sub_grps"].add(ident)
        elif kind == "map":
            wf["map"] = True
        cur_count += 1

    for l in sorted(origin_layers):
        items_pt = enumerate_layer_stream_items(
            l, by_layer.get(l, []), is_anchor=(l in my_anchor_layers),
            my_direct_uids=my_direct_uids, is_2pt=is_2pt, sub_order=sub_order,
        )
        c_pt = len(items_pt)
        if c_pt == 0:
            continue
        c_layer = c_pt * len(probe_tags)
        total_streams += c_layer
        if c_layer <= w_lim:
            if cur_count + c_layer > w_lim:
                _flush()
            for pt in probe_tags:
                for kind, ident in items_pt:
                    _add_item(l, pt, kind, ident)
        elif c_pt <= w_lim:
            for pt in probe_tags:
                if cur_count + c_pt > w_lim:
                    _flush()
                for kind, ident in items_pt:
                    _add_item(l, pt, kind, ident)
        else:
            for pt in probe_tags:
                idx = 0
                while idx < c_pt:
                    rem = c_pt - idx
                    if cur_count > 0 and (cur_count + rem) > w_lim and (w_lim - cur_count) < min(rem, w_lim):
                        _flush()
                    take = min(rem, w_lim - cur_count)
                    for kind, ident in items_pt[idx : idx + take]:
                        _add_item(l, pt, kind, ident)
                    idx += take
                    if cur_count >= w_lim:
                        _flush()
    _flush()
    return waves, total_streams


# ---------------------------------------------------------------------------------------------------- v1.0.4 guardrails
SENS_RICH_SCORED_TOKENS = 256
SENS_ACTIVE_FRAC_THRESHOLD = 0.90
SENS_SINGLE_DOC_MAX_ROWS_CAP = 64
SENS_MIN_DOMAIN_SCORED_TOKENS = 2500


def _row_scored_token_counts(
    B: int, S: int, *, kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
) -> list[int]:
    """Exact per-row scored-token counts matching ``_stream_kl_batched`` causal next-token alignment."""
    if kl_mask is None and valid_mask is None:
        return [max(1, int(S))] * int(B)
    counts: list[int] = []
    for r in range(int(B)):
        if kl_mask is not None:
            pm = kl_mask[r, 1:].bool() if S > 1 else kl_mask[r, :1].bool()
            if valid_mask is not None:
                pm = pm & (valid_mask[r, 1:].bool() if S > 1 else valid_mask[r, :1].bool())
            n = int(pm.sum().item())
            if n == 0 and valid_mask is not None:
                n = int(valid_mask[r].bool().sum().item())
            counts.append(n if n > 0 else max(1, int(S) - 1))
        else:
            assert valid_mask is not None
            n = int(valid_mask[r].bool().sum().item())
            counts.append(n if n > 0 else max(1, int(S)))
    return counts


def _weighted_domain_mean(
    row_vals: list[float], r_idxs: list[int], row_weights: list[int | float] | None = None,
) -> float:
    """Scored-token-weighted domain mean (reduces identically to standard mean on equal-length rows)."""
    if not r_idxs:
        return 0.0
    if row_weights is not None:
        w_sum = sum(max(0.0, float(row_weights[r])) for r in r_idxs)
        if w_sum > 0.0:
            return sum(float(row_vals[r]) * max(0.0, float(row_weights[r])) for r in r_idxs) / w_sum
    return sum(float(row_vals[r]) for r in r_idxs) / float(len(r_idxs))


def _sens_kl_mask_tiers(full_kl_mask: torch.Tensor | None, n_pool: int, seq: int, min_pref: int) -> list[int] | None:
    """3-tier priority (0: >=256 scored tokens, 1: >=min_pref, 2: fallback) for sensitivity row selection."""
    if full_kl_mask is None:
        return None
    rich_pref = min(SENS_RICH_SCORED_TOKENS, max(int(min_pref), int(seq) // 4))
    tiers: list[int] = []
    for i in range(int(n_pool)):
        n = int(full_kl_mask[i].bool().sum().item())
        tiers.append(0 if n >= rich_pref else (1 if n >= int(min_pref) else 2))
    return tiers


def _resolve_sens_max_rows(
    max_rows: int, seq: int, n_pool: int, *,
    valid_mask: torch.Tensor | None, kl_mask: torch.Tensor | None = None,
    domains: list[str] | None = None, cap: int = SENS_SINGLE_DOC_MAX_ROWS_CAP,
) -> int:
    """Scale sensitivity row budget in variable-length ``single-doc`` mode to match packed active tokens."""
    req = min(max(1, int(max_rows)), max(1, int(n_pool)))
    if valid_mask is None or int(n_pool) <= req or int(seq) <= 0:
        return req
    act = torch.clamp(valid_mask[: int(n_pool)].bool().sum(dim=1), max=int(seq)).float()
    mean_frac = float(act.mean().item()) / float(seq)
    if mean_frac >= SENS_ACTIVE_FRAC_THRESHOLD:
        return req
    eff_cap = min(int(n_pool), max(req, min(int(cap), req * 2)))
    scaled = int(math.ceil(float(req) / max(0.25, mean_frac)))
    if kl_mask is not None and domains and int(seq) >= 256:
        dom_scored: dict[str, list[int]] = {}
        km_cnts = torch.clamp(kl_mask[: int(n_pool)].bool().sum(dim=1), max=int(seq)).tolist()
        for d, c in zip(domains[: int(n_pool)], km_cnts):
            dom_scored.setdefault(d, []).append(int(c))
        n_doms = max(1, len(dom_scored))
        min_dom_mean = min(
            (sum(sorted(vs, reverse=True)[: max(1, eff_cap // n_doms)]) / float(max(1, min(len(vs), eff_cap // n_doms))))
            for vs in dom_scored.values() if vs
        )
        if min_dom_mean > 0.0:
            per_dom_need = int(math.ceil(float(SENS_MIN_DOMAIN_SCORED_TOKENS) / max(64.0, min_dom_mean)))
            scaled = max(scaled, per_dom_need * n_doms)
    return min(eff_cap, max(req, scaled))


def _default_ple_cache_bytes(avail_bytes: int, num_shards: int) -> int | None:
    """Per-shard host PLE/n-gram lookup cache cap (``None`` honors explicit ``PLE_CACHE_BYTES`` env)."""
    if os.environ.get("PLE_CACHE_BYTES", "").strip():
        return None
    n, avail = max(1, int(num_shards)), max(0, int(avail_bytes))
    return min(8 << 30, max(512 << 20, avail // (20 * n)))


def _is_tmpfs_path(path: Path | None) -> bool:
    """Return True if ``path`` resides on a RAM-backed tmpfs/ramfs mount (e.g. ``/dev/shm``)."""
    if path is None:
        return False
    p_str = os.path.abspath(str(path))
    best_mp, best_fs = "", ""
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                parts = ln.split()
                if len(parts) < 3:
                    continue
                mp, fs = parts[1].replace("\\040", " "), parts[2]
                if p_str == mp or p_str.startswith(mp.rstrip("/") + "/"):
                    if len(mp) > len(best_mp):
                        best_mp, best_fs = mp, fs
    except OSError:
        return p_str == "/dev/shm" or p_str.startswith("/dev/shm/")
    return best_fs in ("tmpfs", "ramfs", "devtmpfs")


def _shm_dir_bytes(path: Path | None, *, fallback_bytes: int = 0) -> int:
    """Return RAM bytes held by a tmpfs/``/dev/shm`` clean-cache directory (``0`` on disk)."""
    if not _is_tmpfs_path(path):
        return 0
    assert path is not None
    total = 0
    try:
        if path.is_dir():
            for child in path.iterdir():
                if child.is_file():
                    total += int(child.stat().st_size)
    except OSError:
        pass
    return total if total > 0 else max(0, int(fallback_bytes))


def _default_stream_ram_cap_bytes(
    avail_bytes: int, num_shards: int, *, extra_per_shard_bytes: int = 0, shm_cache_bytes: int = 0,
) -> int:
    """Size per-shard sensitivity stream RAM cache from cgroup-aware available host RAM.

    Subtracts ``shm_cache_bytes`` (RAM-backed ``/dev/shm`` clean-cache footprint charged to
    the same cgroup ``shmem``), applies the 60% / headroom aggregate cap, and bounds per-shard
    memory at 16 GiB (64 GiB aggregate) so high-RAM hosts never hoard hundreds of GiB of buffers.
    """
    n, extra = max(1, int(num_shards)), max(0, int(extra_per_shard_bytes))
    eff_avail = max(0, int(avail_bytes) - max(0, int(shm_cache_bytes)))
    headroom = (8 << 30) + ((10 << 30) + extra) * n
    agg_cap = min(int(eff_avail * 0.60), max(0, eff_avail - headroom), DEFAULT_SENS_STREAM_RAM_CAP_AGG_BYTES)
    if agg_cap == 0 and eff_avail > 0:
        agg_cap = min(int(eff_avail * 0.25), DEFAULT_SENS_STREAM_RAM_CAP_AGG_BYTES)
    return max(256 << 20, min(agg_cap // n, DEFAULT_SENS_STREAM_RAM_CAP_PER_SHARD_BYTES))




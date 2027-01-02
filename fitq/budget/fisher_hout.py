# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fused Hutchinson-Fisher output-Hessian (``H_out``) emitter inside ``fisher_sens``.

Accumulates per-layer dense output Fisher matrices

    H_out = (1 / P) * sum_{p=0}^{P-1} sum_{r, t} g_{y,p}(r, t) g_{y,p}(r, t)^T

directly during ``fitq.budget.fisher_sens``'s single backward pass, eliminating the separate
``fitq.convert.hout`` forward+backward pass while writing exact ``HoutSource``-compatible
upper-triangle packed ``layerNNN.pt`` files and ``manifest.json``.

Key properties:
  - Identical module filtering & naming to ``fitq.convert.hout`` (``_keep_dense_linear``).
  - Active-layer-only GPU accumulator (packed on-device via ``pack_sym_triu_fast`` and freed
    immediately after each layer finishes backward; bounded VRAM for consumer GPUs & GB10).
  - Exact multi-chunk & looped-visit accumulation with atomic ``chunk_ckpt`` crash-resume.
  - Deterministic CPU-staged multi-GPU shard merge (zero GPU-to-GPU P2P).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import shutil
import statistics
from typing import Any

import torch
import torch.nn as nn

from fitq.budget.fisher_math import FisherSensitivityError
from fitq.budget.rules import PLAIN8_PINNED_ROLES
from fitq.convert.hout import (
    HOUT_DENSE_TRIU_KEY,
    SUM_MODES,
    arith_record,
    converter_commit,
)
from fitq.convert.hout_fast import pack_sym_triu_fast, syrk_add_inplace
from fitq.convert.hout_plan import (
    _keep_dense_linear,
    _load_verified_torch,
    _load_width_map_groups,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.subprocess_orch import atomic_hash_torch_save
from fitq.convert.sources import _mask_sha256, file_sha256, ids_sha256, pathfree
from fitq.text.kl_mask import kl_mask_sha256 as _kl_mask_sha256

FISHER_HOUT_BUILDER = "fitq.budget.fisher_hout"
FISHER_HOUT_ESTIMATOR = "fisher_hutchinson"
FISHER_HOUT_VERSION = 2
SHARD_MANIFEST_NAME = "hout_shard_manifest.json"
DEFAULT_HOUT_SUMS = "split"
DEFAULT_HOUT_SPIKE_CAP = 25.0
SPIKE_MIN_SAMPLES = 4


def resolve_hout_spike_cap(spike_cap: float | None = None) -> float:
    """Resolve catastrophe-only microbatch gradient-energy spike cap multiplier (``0.0`` disables)."""
    if spike_cap is not None:
        val = float(spike_cap)
    else:
        raw = os.environ.get("FITQ_FUSED_HOUT_SPIKE_CAP")
        if raw is None or raw.strip() == "":
            return DEFAULT_HOUT_SPIKE_CAP
        try:
            val = float(raw.strip())
        except ValueError:
            raise FisherSensitivityError(f"FITQ_FUSED_HOUT_SPIKE_CAP must be a non-negative number, got {raw!r}") from None
    if not math.isfinite(val) or val < 0.0:
        raise FisherSensitivityError(f"fused hout spike_cap must be finite and >= 0, got {val!r}")
    return val


def _keep_fused_hout_linear(arch: Any, layer_idx: int, name: str, wm_groups: dict[str, str] | None) -> bool:
    """Skip non-two-sided linears, plus ``PLAIN8_PINNED_ROLES`` (mixer/ple_proj/indexer) when no width_map is passed."""
    if not _keep_dense_linear(arch, layer_idx, name, wm_groups, "off"):
        return False
    if wm_groups is None:
        st = getattr(arch, "st", None)
        if st is not None and hasattr(st, "linear_role"):
            from fitq.convert.roles import UnknownRole
            from fitq.convert.settings import SettingsError
            try:
                if st.linear_role(name, layer_idx) in PLAIN8_PINNED_ROLES:
                    return False
            except (KeyError, UnknownRole, SettingsError):
                pass
    return True


def _build_text_record(text_dir: Path | str, ids_all: torch.Tensor) -> dict[str, Any]:
    """Build an ``HoutSource``-compatible ``text`` record from ``text_dir`` and ``ids_all``."""
    base_sha = ids_sha256(ids_all)
    n_rows = int(ids_all.shape[0])
    p = Path(text_dir)
    man: dict[str, Any] = {}
    if p.is_dir() and (p / "manifest.json").is_file():
        try:
            loaded = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                man = loaded
        except (OSError, json.JSONDecodeError):
            man = {}
    tok_meta = (man.get("files") or {}).get("tokens.pt") if isinstance(man.get("files"), dict) else None
    full_ids_sha = tok_meta.get("ids_sha256") if isinstance(tok_meta, dict) and tok_meta.get("ids_sha256") else base_sha
    text_id = man.get("text_id") or f"fisher_{base_sha[:12]}"
    return {
        "text_id": text_id,
        "ids_sha256": str(full_ids_sha),
        "rows": n_rows,
        "base_ids_sha256": base_sha,
    }


def _pack_and_free_dense(
    dense_gpu: dict[str, torch.Tensor],
    ordered_names: list[str],
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Pack GPU square matrices to 1-D upper-triangle FP32 on CPU one by one, freeing GPU tensors immediately."""
    packed: dict[str, torch.Tensor] = {}
    triu_dims: dict[str, int] = {}
    for name in ordered_names:
        t = dense_gpu.pop(name)
        if t.ndim == 2 and t.shape[0] == t.shape[1] and t.shape[0] > 0:
            packed[name] = pack_sym_triu_fast(t).detach().cpu()
            triu_dims[name] = int(t.shape[0])
        else:
            packed[name] = t.detach().cpu()
        del t
    return packed, triu_dims


def _add_packed_records_inplace(acc: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Sum two upper-triangle packed layer records in-place (validating keys & ``dense_triu``)."""
    acc_dense, rec_dense = acc["dense"], rec["dense"]
    if set(acc_dense.keys()) != set(rec_dense.keys()):
        raise FisherSensitivityError(
            f"fused hout dense key mismatch: {sorted(acc_dense.keys())[:4]} vs {sorted(rec_dense.keys())[:4]}"
        )
    acc_triu = acc.get(HOUT_DENSE_TRIU_KEY) or {}
    rec_triu = rec.get(HOUT_DENSE_TRIU_KEY) or {}
    if acc_triu != rec_triu:
        raise FisherSensitivityError(f"fused hout dense_triu mismatch: {acc_triu!r} vs {rec_triu!r}")
    for k in sorted(acc_dense.keys()):
        a, b = acc_dense[k], rec_dense[k]
        if torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype:
            a.add_(b)
        else:
            acc_dense[k] = a + b
    return acc


def _record_nbytes(rec: dict[str, Any]) -> int:
    total = 0
    for t in (rec.get("dense") or {}).values():
        if torch.is_tensor(t):
            total += int(t.numel()) * int(t.element_size())
    return total


def _fadvise_dontneed_path(path: Path) -> None:
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def _resolve_carry_ram_budget_bytes(
    sh_num: int,
    *,
    max_host_ram_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    unified_override: bool | None = None,
) -> int:
    """Per-shard CPU RAM budget for caching packed ``H_out`` carry tensors across chunks."""
    raw = os.environ.get("FITQ_FISHER_HOUT_CARRY_RAM", "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return 0
    if raw not in ("", "auto", "1", "on", "true", "yes"):
        try:
            return max(0, int(float(raw) * (1 << 30)))
        except ValueError:
            pass
    is_uni = unified_override
    if is_uni is None and torch.cuda.is_available():
        try:
            from fitq.convert.runtime.compat import is_unified_memory_device

            is_uni = bool(is_unified_memory_device(torch.device("cuda", torch.cuda.current_device())))
        except Exception:
            is_uni = False
    if is_uni and raw == "auto":
        return 0
    avail = avail_host_ram_bytes
    if avail is None:
        from fitq.convert.runner import available_host_ram_bytes

        avail = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True, max_host_ram_bytes=max_host_ram_bytes)
    elif max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        avail = min(int(avail), int(max_host_ram_bytes))
    if avail is None or int(avail) <= 0:
        return 4 << 30
    return min(16 << 30, int((int(avail) * 0.30) // max(1, int(sh_num))))


_LARGE_CKPT_PERSIST_CARRY_BYTES = 128 << 30


def resolve_hout_persist_carry(
    *,
    ckpt_on: bool,
    huge_layer_vram: bool = False,
    mem_carry_budget: int = 0,
    ckpt_bytes: int = 0,
    avail_host_ram_bytes: int | None = None,
    n_chunks: int | None = None,
    use_act_spill: bool = False,
    has_existing_ckpt: bool = False,
) -> bool:
    """Decide whether intermediate per-chunk ``.fisher_hout_carry`` files are written to disk.

    Explicit env overrides (``FITQ_FISHER_HOUT_DISK_CARRY``, ``FITQ_FISHER_CHUNK_CKPT``) are
    honored strictly. Single-chunk runs (``n_chunks <= 1``) need no intermediate carry unless
    explicitly forced or resuming an existing checkpoint. Otherwise keeps carry in RAM with
    zero intermediate disk writes on small RAM-resident checkpoints (eliminating unnecessary
    NVMe carry writes on fast runs), while enabling crash-resume disk carry for huge-layer
    runs, tight-RAM overflow, activation-spilled runs, and multi-chunk runs whose checkpoint
    exceeds half of available host RAM or ``128 GiB``.
    """
    raw_hc = os.environ.get("FITQ_FISHER_HOUT_DISK_CARRY", "").strip().lower()
    if raw_hc in ("0", "off", "false", "no"):
        return False
    if raw_hc in ("1", "on", "true", "yes"):
        return True
    if not ckpt_on:
        return False
    raw_cc = os.environ.get("FITQ_FISHER_CHUNK_CKPT", "").strip().lower()
    if raw_cc in ("0", "off", "false", "no"):
        return False
    if raw_cc != "":
        return True
    if has_existing_ckpt:
        return True
    if n_chunks is not None and int(n_chunks) <= 1:
        return False
    if huge_layer_vram or int(mem_carry_budget) <= 0:
        return True
    if use_act_spill:
        return True
    ck_b = max(0, int(ckpt_bytes))
    if ck_b > 0:
        if ck_b >= _LARGE_CKPT_PERSIST_CARRY_BYTES:
            return True
        if avail_host_ram_bytes is not None and int(avail_host_ram_bytes) > 0 and ck_b > (int(avail_host_ram_bytes) // 2):
            return True
    return False


def _scale_packed_record_inplace(rec: dict[str, Any], denom: float) -> dict[str, Any]:
    """Divide all floating dense tensors in a packed layer record in-place by ``denom``."""
    inv_d = float(denom)
    if inv_d <= 0.0:
        raise FisherSensitivityError(f"invalid probe scale denominator: {denom!r}")
    if inv_d == 1.0:
        return rec
    for t in rec["dense"].values():
        if torch.is_tensor(t) and t.is_floating_point():
            t.div_(inv_d)
    return rec


class FisherHoutAccumulator:
    """Layer-streamed fused ``H_out`` accumulator attached to ``run_fisher_sensitivity``."""

    def __init__(
        self,
        out_dir: Path | str,
        *,
        arch: Any,
        ids_all: torch.Tensor,
        text_dir: Path | str,
        n_probes: int,
        seed: int,
        sh_idx: int,
        sh_num: int,
        my_pos: list[int],
        sums: str = DEFAULT_HOUT_SUMS,
        width_map: Path | str | None = None,
        kl_mask_all: torch.Tensor | None = None,
        valid_mask_all: torch.Tensor | None = None,
        spike_cap: float | None = None,
        max_host_ram_bytes: int | None = None,
        avail_host_ram_bytes: int | None = None,
        persist_carry: bool | None = None,
        huge_layer_vram: bool = False,
        carry_dir: Path | str | None = None,
        ckpt_bytes: int = 0,
        n_chunks: int | None = None,
        use_act_spill: bool = False,
        has_existing_ckpt: bool = False,
        router_jacobian_meta: dict[str, Any] | None = None,
    ) -> None:
        if sums not in SUM_MODES:
            raise FisherSensitivityError(f"--hout-sums must be one of {SUM_MODES}, got {sums!r}")
        if int(n_probes) < 1:
            raise FisherSensitivityError(f"fused hout requires probes >= 1, got {n_probes!r}")
        self.out_dir = Path(out_dir)
        self.carry_dir = Path(carry_dir) if carry_dir is not None else (self.out_dir / ".fisher_hout_carry")
        self.arch = arch
        self.model_identity = arch.identity()
        self.n_layers = int(arch.n_layers)
        self.n_probes = int(n_probes)
        self.seed = int(seed)
        self.sh_idx = int(sh_idx)
        self.sh_num = int(sh_num)
        self.my_pos = [int(x) for x in my_pos]
        self.B_all = int(ids_all.shape[0])
        self.S = int(ids_all.shape[1])
        self.B_shard = len(self.my_pos)
        self.sums = str(sums)
        self.spike_cap = resolve_hout_spike_cap(spike_cap)
        self.arith = arith_record("off", self.sums)
        self.wm_groups, self.wm_sha = _load_width_map_groups(width_map)
        self.router_jacobian_meta = dict(router_jacobian_meta) if router_jacobian_meta else None

        ids_cpu = ids_all.detach().cpu().contiguous()
        self.full_rows_sha = ids_sha256(ids_cpu)
        self.shard_rows_sha = ids_sha256(ids_cpu[self.my_pos].contiguous()) if self.B_shard > 0 else ids_sha256(ids_cpu[:0])
        self.full_text_rec = _build_text_record(text_dir, ids_cpu)
        self.full_kl_sha = _kl_mask_sha256(kl_mask_all) if kl_mask_all is not None else None
        self.full_vm_sha = (
            _mask_sha256(valid_mask_all)
            if (valid_mask_all is not None and not bool(valid_mask_all.all().item()))
            else None
        )

        self.committed_tag: str | None = None
        self.committed_shas: dict[int, str] = {}
        self.final_files: dict[str, str] = {}
        self._chunk_c0: int = 0
        self._chunk_c1: int = 0
        self._chunk_is_last: bool = False
        self._chunk_rem_visits: dict[int, int] = {}
        self._pending_carry_shas: dict[int, str] = {}
        self._loop_carry: dict[int, tuple[Path, str]] = {}

        self._cur_layer: int | None = None
        self._cur_linears: list[tuple[str, nn.Module]] = []
        self._cur_names: list[str] = []
        self._cur_dense: dict[str, torch.Tensor] = {}
        self._cur_ran_grad: set[str] = set()
        self._cur_ran_nograd: set[str] = set()
        self._mb_energies: dict[int, dict[str, list[float]]] = {}
        self._layer_spikes: dict[int, dict[str, Any]] = {}
        self._cur_chunk_spikes: dict[str, Any] = {
            "clamped": 0, "total": 0, "max_ratio": 0.0, "linears": set(), "linear_counts": {},
        }
        self._cur_pending_e: dict[str, list[torch.Tensor]] = {}
        resolved_avail_ram = avail_host_ram_bytes
        if resolved_avail_ram is None:
            from fitq.convert.runner import available_host_ram_bytes

            resolved_avail_ram = available_host_ram_bytes(
                fallback=None, use_sysconf_fallback=True, max_host_ram_bytes=max_host_ram_bytes,
            )
        elif max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
            resolved_avail_ram = min(int(resolved_avail_ram), int(max_host_ram_bytes))
        self._mem_carry_budget: int = _resolve_carry_ram_budget_bytes(
            self.sh_num, max_host_ram_bytes=max_host_ram_bytes, avail_host_ram_bytes=resolved_avail_ram,
        )
        self.persist_carry: bool = (
            bool(persist_carry)
            if persist_carry is not None
            else resolve_hout_persist_carry(
                ckpt_on=True,
                huge_layer_vram=huge_layer_vram,
                mem_carry_budget=self._mem_carry_budget,
                ckpt_bytes=ckpt_bytes,
                avail_host_ram_bytes=resolved_avail_ram,
                n_chunks=n_chunks,
                use_act_spill=use_act_spill,
                has_existing_ckpt=has_existing_ckpt,
            )
        )
        self._mem_carry: dict[int, dict[str, Any]] = {}
        self._loop_mem_carry: dict[int, dict[str, Any]] = {}
        self._mem_carry_bytes: int = 0
        self._mem_carry_hits: int = 0
        self._io_pool: ThreadPoolExecutor | None = None
        self._pending_io: Any = None
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def ckpt_signature(self) -> dict[str, Any]:
        """Immutable content-based signature embedded inside ``fisher_sens`` chunk checkpoints."""
        return {
            "sums": self.sums,
            "width_map_sha256": self.wm_sha,
            "n_probes": self.n_probes,
            "spike_cap": self.spike_cap,
            "rows_sha256": self.shard_rows_sha,
        }

    def restore_from_ckpt(self, done_rows: int, ckpt_extra: dict[str, Any] | None) -> None:
        """Restore committed carry or final file SHAs from a verified chunk checkpoint; purge stale uncommitted carries."""
        if not isinstance(ckpt_extra, dict):
            raise FisherSensitivityError("fisher chunk checkpoint missing fused H_out state; cannot safely resume")
        if int(done_rows) >= self.B_shard:
            raw_fin = ckpt_extra.get("hout_final_files")
            if not isinstance(raw_fin, dict):
                raise FisherSensitivityError("fisher chunk checkpoint missing hout_final_files at done_rows == B")
            for fname, want_sha in raw_fin.items():
                fp = self.out_dir / fname
                if not fp.is_file() or file_sha256(fp) != want_sha:
                    raise FisherSensitivityError(f"fused hout final file {fp} missing or corrupted on resume")
                self.final_files[str(fname)] = str(want_sha)
            return

        tag = ckpt_extra.get("hout_done_tag")
        raw_shas = ckpt_extra.get("hout_carry_shas")
        if not isinstance(tag, str) or not isinstance(raw_shas, dict):
            raise FisherSensitivityError("fisher chunk checkpoint has malformed fused H_out carry state")
        expected_keep: set[str] = set()
        restored: dict[int, str] = {}
        for k_str, want_sha in raw_shas.items():
            li = int(k_str)
            fname = f"{tag}_layer{li:03d}.pt"
            fp = self.carry_dir / fname
            if not fp.is_file():
                raise FisherSensitivityError(f"fused hout carry file missing on resume: {fp}")
            got_sha = file_sha256(fp)
            if got_sha != want_sha:
                raise FisherSensitivityError(
                    f"fused hout carry file SHA-256 mismatch on resume ({fp}): expected {want_sha}, got {got_sha}"
                )
            restored[li] = str(want_sha)
            expected_keep.add(fname)
        # Clean any uncommitted carry files left behind by a crashed chunk.
        if self.carry_dir.is_dir():
            for fp in self.carry_dir.iterdir():
                if fp.is_file() and fp.name not in expected_keep:
                    fp.unlink(missing_ok=True)
        self.committed_tag = tag
        self.committed_shas = restored
        raw_eng = ckpt_extra.get("hout_mb_energies")
        if isinstance(raw_eng, dict):
            self._mb_energies = {
                int(li_s): {str(k): [float(x) for x in vs] for k, vs in d.items()}
                for li_s, d in raw_eng.items() if isinstance(d, dict)
            }
        raw_sp = ckpt_extra.get("hout_layer_spikes")
        if isinstance(raw_sp, dict):
            self._layer_spikes = {
                int(li_s): {
                    "clamped": int(v.get("clamped", 0)),
                    "total": int(v.get("total", 0)),
                    "max_ratio": float(v.get("max_ratio", 0.0)),
                    "linears": {
                        str(ln): int(cnt)
                        for ln, cnt in (v.get("linears") or {}).items()
                        if isinstance(v.get("linears"), dict)
                    },
                }
                for li_s, v in raw_sp.items() if isinstance(v, dict)
            }

    def begin_chunk(self, c0: int, c1: int, B: int, sched: list[tuple[int, int]]) -> None:
        self._chunk_c0 = int(c0)
        self._chunk_c1 = int(c1)
        self._chunk_is_last = (int(c1) >= int(B))
        self._chunk_rem_visits = {}
        for l_i, _ in sched:
            self._chunk_rem_visits[int(l_i)] = self._chunk_rem_visits.get(int(l_i), 0) + 1
        self._pending_carry_shas = {}
        self._loop_carry = {}

    def begin_layer(self, layer_idx: int, layer_mod: nn.Module) -> None:
        li = int(layer_idx)
        lin = [
            (n, m) for n, m in layer_mod.named_modules()
            if isinstance(m, nn.Linear) and _keep_fused_hout_linear(self.arch, li, n, self.wm_groups)
        ]
        self._cur_layer, self._cur_linears, self._cur_names = li, lin, [n for n, _ in lin]
        self._cur_dense, self._cur_ran_grad, self._cur_ran_nograd = {}, set(), set()
        self._cur_chunk_spikes = {"clamped": 0, "total": 0, "max_ratio": 0.0, "linears": set(), "linear_counts": {}}
        self._cur_pending_e = {}

    def _flush_pending_energies(self, li: int, names: list[str] | None = None) -> None:
        """Batch-transfer deferred warmup gradient energies to host in a single CUDA-CPU sync."""
        pend_map = self._cur_pending_e
        if not pend_map:
            return
        keys = [k for k in (names if names is not None else list(pend_map.keys())) if pend_map.get(k)]
        if not keys:
            return
        flat_keys: list[str] = []
        flat_tensors: list[torch.Tensor] = []
        for k in keys:
            ts = pend_map.pop(k)
            for t in ts:
                flat_keys.append(k)
                flat_tensors.append(t)
        vals = torch.stack(flat_tensors).detach().cpu().tolist()
        layer_energies = self._mb_energies.setdefault(li, {})
        sp_rec = self._cur_chunk_spikes
        for loc_name, e_tok in zip(flat_keys, vals):
            e_f = float(e_tok)
            if not math.isfinite(e_f):
                raise FisherSensitivityError(
                    f"fused hout layer {li}.{loc_name}: non-finite gradient energy"
                )
            if e_f > 0.0:
                layer_energies.setdefault(loc_name, []).append(e_f)
                sp_rec["total"] += 1

    def attach_microbatch_hooks(
        self, cur_p_box: list[int], vm_mb_dev: torch.Tensor | None, *, has_pad: bool,
        layer_input: torch.Tensor | None = None,
    ) -> list[Any]:
        """Register forward/backward ``H_out`` hooks for the active layer on one micro-batch."""
        if not self._cur_linears:
            return []
        rm_flat = vm_mb_dev.reshape(-1).to(dtype=torch.bool) if (has_pad and vm_mb_dev is not None) else None
        dense_acc, ran_grad, ran_nograd, sums = self._cur_dense, self._cur_ran_grad, self._cur_ran_nograd, self.sums
        cur_li, cap_mult = int(self._cur_layer or 0), float(self.spike_cap)
        layer_energies = self._mb_energies.setdefault(cur_li, {})
        sp_rec = self._cur_chunk_spikes
        handles: list[Any] = []

        for name, mod in self._cur_linears:
            def _make_fwd(loc_name: str):
                def _fh(_m, inp, out):
                    x_in = inp[0] if (isinstance(inp, tuple) and len(inp) > 0 and torch.is_tensor(inp[0])) else None
                    # autograd.grad(yb, (xb,)) only backprops along paths reaching layer_input (xb); external leaf
                    # side-inputs (e.g. token-table PLE embeddings with requires_grad=True) are pruned cleanly.
                    ext_leaf = (x_in is not None and layer_input is not None and x_in.is_leaf and x_in is not layer_input)
                    if not (torch.is_tensor(out) and out.requires_grad and (x_in is None or x_in.requires_grad) and not ext_leaf):
                        ran_nograd.add(loc_name)
                        return
                    ran_grad.add(loc_name)

                    def _bh(grad: torch.Tensor) -> None:
                        if cur_p_box[0] < 0:
                            return
                        g2 = grad.detach().reshape(-1, grad.shape[-1])
                        if rm_flat is not None:
                            rm = rm_flat if rm_flat.device == g2.device else rm_flat.to(g2.device)
                            if rm.numel() == g2.shape[0]:
                                g2 = g2[rm]
                            elif rm.numel() > 0 and g2.shape[0] % rm.numel() == 0:
                                g2 = g2[rm.repeat_interleave(g2.shape[0] // rm.numel())]
                        if g2.shape[0] == 0:
                            if loc_name not in dense_acc:
                                dense_acc[loc_name] = torch.zeros(
                                    (grad.shape[-1], grad.shape[-1]), dtype=torch.float32, device=grad.device
                                )
                            return
                        acc = dense_acc.get(loc_name)
                        if acc is None:
                            acc = dense_acc[loc_name] = torch.zeros(
                                (g2.shape[1], g2.shape[1]), dtype=torch.float32, device=g2.device
                            )
                        if cap_mult > 0.0:
                            g_norm_t = torch.linalg.vector_norm(g2, dtype=torch.float32)
                            hist = layer_energies.setdefault(loc_name, [])
                            pend = self._cur_pending_e.setdefault(loc_name, [])
                            if len(hist) + len(pend) < SPIKE_MIN_SAMPLES:
                                # Warmup samples can never trigger clamping; defer D2H to one batched sync.
                                pend.append(g_norm_t.to(torch.float64).pow(2) / float(g2.shape[0]))
                            else:
                                if pend:
                                    self._flush_pending_energies(cur_li, [loc_name])
                                g_norm = float(g_norm_t.item())
                                e_tok = (g_norm * g_norm) / float(g2.shape[0])
                                if not math.isfinite(e_tok):
                                    raise FisherSensitivityError(
                                        f"fused hout layer {cur_li}.{loc_name}: non-finite gradient energy"
                                    )
                                if e_tok > 0.0:
                                    sp_rec["total"] += 1
                                    if len(hist) >= SPIKE_MIN_SAMPLES:
                                        med = float(statistics.median(hist))
                                        if med > 0.0 and e_tok > cap_mult * med:
                                            scale = math.sqrt((cap_mult * med) / e_tok)
                                            g2 = g2 * scale
                                            sp_rec["clamped"] += 1
                                            sp_rec["max_ratio"] = max(sp_rec["max_ratio"], e_tok / med)
                                            sp_rec["linears"].add(loc_name)
                                            lc = sp_rec["linear_counts"]
                                            lc[loc_name] = int(lc.get(loc_name, 0)) + 1
                                    hist.append(e_tok)
                        syrk_add_inplace(acc, g2, sums)

                    out.register_hook(_bh)
                return _fh
            handles.append(mod.register_forward_hook(_make_fwd(name)))
        return handles

    def _drain_io(self) -> None:
        fut = self._pending_io
        self._pending_io = None
        if fut is not None:
            fut.result()

    def _persist_layer(self, li: int, rec: dict[str, Any], rem: int, c1: int, is_last: bool) -> None:
        if li in self._loop_mem_carry:
            prev_loop = self._loop_mem_carry.pop(li)
            self._mem_carry_bytes = max(0, self._mem_carry_bytes - _record_nbytes(prev_loop))
            rec = _add_packed_records_inplace(prev_loop, rec)
            self._mem_carry_hits += 1
        elif li in self._loop_carry:
            prev_p, prev_sha = self._loop_carry.pop(li)
            rec = _add_packed_records_inplace(_load_verified_torch(prev_p, prev_sha), rec)
            prev_p.unlink(missing_ok=True)
        if rem > 0:
            rec_b = _record_nbytes(rec)
            if self._mem_carry_budget > 0 and (self._mem_carry_bytes + rec_b) <= self._mem_carry_budget:
                self._loop_mem_carry[li] = rec
                self._mem_carry_bytes += rec_b
                return
            self.carry_dir.mkdir(parents=True, exist_ok=True)
            lp = self.carry_dir / f"r{c1}_loop{rem}_layer{li:03d}.pt"
            self._loop_carry[li] = (lp, atomic_hash_torch_save(rec, lp, fsync=False))
            return
        if li in self._mem_carry:
            prev_rec = self._mem_carry.pop(li)
            self._mem_carry_bytes = max(0, self._mem_carry_bytes - _record_nbytes(prev_rec))
            rec = _add_packed_records_inplace(prev_rec, rec)
            self._mem_carry_hits += 1
        elif self.committed_tag is not None and li in self.committed_shas:
            prev_fp = self.carry_dir / f"{self.committed_tag}_layer{li:03d}.pt"
            rec = _add_packed_records_inplace(_load_verified_torch(prev_fp, self.committed_shas[li]), rec)
            _fadvise_dontneed_path(prev_fp)
        if not is_last:
            rec_b = _record_nbytes(rec)
            kept_in_ram = False
            if self._mem_carry_budget > 0 and (self._mem_carry_bytes + rec_b) <= self._mem_carry_budget:
                self._mem_carry[li] = rec
                self._mem_carry_bytes += rec_b
                kept_in_ram = True
            if self.persist_carry or not kept_in_ram:
                self.carry_dir.mkdir(parents=True, exist_ok=True)
                cp = self.carry_dir / f"r{c1}_layer{li:03d}.pt"
                self._pending_carry_shas[li] = atomic_hash_torch_save(rec, cp, fsync=False)
                # Evict written carry from OS page cache to protect unified RAM from page-cache bloat.
                _fadvise_dontneed_path(cp)
        else:
            if self.sh_num == 1:
                _scale_packed_record_inplace(rec, float(self.n_probes))
            fname = f"layer{li:03d}.pt"
            self.final_files[fname] = atomic_hash_torch_save(rec, self.out_dir / fname, fsync=False)

    def end_layer(self, layer_idx: int) -> None:
        """Finalize active-layer ``H_out``, pack upper-triangle, free GPU memory, and write carry or final file."""
        li = int(layer_idx)
        if self._cur_layer != li:
            raise FisherSensitivityError(f"fused hout end_layer({li}) does not match active layer {self._cur_layer}")
        try:
            self._flush_pending_energies(li)
        except Exception:
            self._cur_pending_e.clear()
            self._cur_dense.clear()
            self._cur_layer = None
            raise
        names, dense_gpu = list(self._cur_names), self._cur_dense
        ran_grad, ran_nograd = set(self._cur_ran_grad), set(self._cur_ran_nograd)
        sp_chunk = self._cur_chunk_spikes
        self._cur_layer, self._cur_linears, self._cur_names, self._cur_dense = None, [], [], {}
        self._cur_ran_grad, self._cur_ran_nograd = set(), set()
        self._cur_chunk_spikes = {"clamped": 0, "total": 0, "max_ratio": 0.0, "linears": set(), "linear_counts": {}}
        if sp_chunk["total"] > 0:
            ls_rec = self._layer_spikes.setdefault(li, {"clamped": 0, "total": 0, "max_ratio": 0.0, "linears": {}})
            ls_rec["clamped"] += int(sp_chunk["clamped"])
            ls_rec["total"] += int(sp_chunk["total"])
            ls_rec["max_ratio"] = max(float(ls_rec["max_ratio"]), float(sp_chunk["max_ratio"]))
            lin_counts_acc = ls_rec.setdefault("linears", {})
            for ln, cnt in (sp_chunk.get("linear_counts") or {}).items():
                lin_counts_acc[ln] = int(lin_counts_acc.get(ln, 0)) + int(cnt)
            if sp_chunk["clamped"] > 0:
                lin_names = sorted(sp_chunk["linears"])
                max_show = 6
                if len(lin_names) > max_show:
                    lin_desc = ", ".join(lin_names[:max_show]) + f", ... (+{len(lin_names) - max_show} more)"
                else:
                    lin_desc = ", ".join(lin_names)
                lin_sfx = f": {lin_desc}" if lin_desc else ""
                print(
                    f"[fitq fisher_hout] WARNING: L{li:02d} clamped {sp_chunk['clamped']}/{sp_chunk['total']} "
                    f"catastrophic microbatch spike(s) > {self.spike_cap:.1f}x median "
                    f"(max {sp_chunk['max_ratio']:.1f}x across {len(lin_names)} linear(s){lin_sfx})",
                    flush=True,
                )

        try:
            never_ran = [n for n in names if n not in ran_grad and n not in ran_nograd]
            if never_ran:
                raise FisherSensitivityError(f"fused hout layer {li}: linear(s) never executed in forward {never_ran}")
            active_names = [n for n in names if n in ran_grad]
            missing = [n for n in active_names if n not in dense_gpu]
            if missing:
                raise FisherSensitivityError(f"fused hout layer {li}: no gradient reached linear(s) {missing}")
            if active_names:
                fin_flags = [
                    torch.isfinite(dense_gpu[n]).all()
                    for n in active_names
                    if torch.is_tensor(dense_gpu[n]) and dense_gpu[n].is_floating_point()
                ]
                if fin_flags and not bool(torch.stack(fin_flags).all().item()):
                    for n in active_names:
                        if not bool(torch.isfinite(dense_gpu[n]).all().item()):
                            raise FisherSensitivityError(f"fused hout layer {li}: non-finite statistic for {n}")
            packed_dense, triu_dims = _pack_and_free_dense(dense_gpu, active_names)
        finally:
            dense_gpu.clear()

        rec: dict[str, Any] = {"dense": packed_dense}
        if triu_dims:
            rec[HOUT_DENSE_TRIU_KEY] = triu_dims
        rem = max(0, self._chunk_rem_visits.get(li, 1) - 1)
        self._chunk_rem_visits[li] = rem
        # 1-slot background persistence overlaps CPU carry-fold + torch.save + SHA-256 with the next layer's GPU backward.
        self._drain_io()
        if self._io_pool is None:
            self._io_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fhout-io")
        self._pending_io = self._io_pool.submit(self._persist_layer, li, rec, rem, self._chunk_c1, self._chunk_is_last)

    def ckpt_extra_for_chunk(self) -> dict[str, Any]:
        self._drain_io()
        if self._chunk_is_last:
            return {"hout_final_files": dict(self.final_files)}
        return {
            "hout_done_tag": f"r{self._chunk_c1}",
            "hout_carry_shas": {str(k): v for k, v in sorted(self._pending_carry_shas.items())},
            "hout_mb_energies": {
                str(li): {k: list(vs) for k, vs in d.items()} for li, d in sorted(self._mb_energies.items())
            },
            "hout_layer_spikes": {
                str(li): {**v, "linears": dict(v.get("linears") or {})}
                for li, v in sorted(self._layer_spikes.items())
            },
        }

    def commit_chunk_after_ckpt(self) -> None:
        """Delete superseded prior-chunk carry files ONLY after ``chunk_ckpt`` has committed atomically."""
        self._drain_io()
        old_tag = self.committed_tag
        if old_tag is not None and self.carry_dir.is_dir():
            for li in list(self.committed_shas.keys()):
                (self.carry_dir / f"{old_tag}_layer{li:03d}.pt").unlink(missing_ok=True)
        if not self._chunk_is_last:
            self.committed_tag = f"r{self._chunk_c1}"
            self.committed_shas = dict(self._pending_carry_shas)
        else:
            self.committed_tag, self.committed_shas = None, {}
        self._pending_carry_shas = {}

    def cleanup_layer_on_error(self) -> None:
        self._cur_dense.clear()
        self._cur_linears.clear()
        self._cur_names.clear()
        self._cur_ran_grad.clear()
        self._cur_ran_nograd.clear()
        self._cur_pending_e.clear()
        self._mem_carry.clear()
        self._loop_mem_carry.clear()
        self._mem_carry_bytes = 0
        self._cur_layer = None
        if self._pending_io is not None:
            try:
                self._pending_io.cancel()
            except Exception:
                pass
            self._pending_io = None
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=True, cancel_futures=True)
            self._io_pool = None

    def finalize(self) -> Path:
        """Write atomic ``manifest.json`` (single shard) or ``hout_shard_manifest.json`` (multi-shard) and prune carry."""
        self._drain_io()
        self._mem_carry.clear()
        self._loop_mem_carry.clear()
        self._mem_carry_bytes = 0
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=True)
            self._io_pool = None
        expected_files = [f"layer{l:03d}.pt" for l in range(self.n_layers)]
        missing = [f for f in expected_files if f not in self.final_files or not (self.out_dir / f).is_file()]
        if missing:
            raise FisherSensitivityError(f"fused hout missing finalized layer file(s): {missing[:4]}")
        files_sorted = {f: self.final_files[f] for f in expected_files}
        commit = converter_commit()
        arith_desc = (
            f"fused Hutchinson-Fisher H_out (P={self.n_probes} Rademacher probes, "
            f"sums={self.sums}, routed experts omitted)"
        )

        tot_clamped = sum(int(v["clamped"]) for v in self._layer_spikes.values())
        tot_checked = sum(int(v["total"]) for v in self._layer_spikes.values())
        max_sp_ratio = max((float(v["max_ratio"]) for v in self._layer_spikes.values()), default=0.0)
        clamped_linears = {
            f"L{li:02d}": dict(sorted((v.get("linears") or {}).items()))
            for li, v in sorted(self._layer_spikes.items())
            if int(v.get("clamped", 0)) > 0 and v.get("linears")
        }
        spike_guard_meta: dict[str, Any] = {
            "cap_mult": self.spike_cap,
            "clamped_microbatches": tot_clamped,
            "total_microbatches": tot_checked,
            "max_ratio": round(max_sp_ratio, 2),
        }
        if clamped_linears:
            spike_guard_meta["clamped_linears"] = clamped_linears
        if tot_clamped > 0:
            n_sp_layers = sum(1 for v in self._layer_spikes.values() if int(v["clamped"]) > 0)
            print(
                f"[fitq fisher_hout] WARNING: clamped {tot_clamped}/{tot_checked} microbatch spike(s) "
                f"across {n_sp_layers} layer(s) (> {self.spike_cap:.1f}x median, max {max_sp_ratio:.1f}x)",
                flush=True,
            )

        base_meta: dict[str, Any] = {
            "builder": FISHER_HOUT_BUILDER, "version": FISHER_HOUT_VERSION,
            "estimator": FISHER_HOUT_ESTIMATOR, "probes": self.n_probes, "labels_k": 1,
            "model": self.model_identity, "text": dict(self.full_text_rec),
            "seq_len": self.S, "seed": self.seed,
        }
        if self.sh_num == 1:
            sig = {**base_meta, "rows": self.B_all, "rows_sha256": self.full_rows_sha}
            man: dict[str, Any] = {
                **sig, "probe_scaled": True, "row0": 0, "files": files_sorted, "commit": commit,
                "spike_guard": spike_guard_meta,
                "labels": {
                    "trunk": (
                        f"row r: P={self.n_probes} Rademacher Hutchinson Fisher probes "
                        f"v_t = sqrt(p_t)*xi - <sqrt(p_t), xi>*p_t (seed + 1009 * r), averaged by 1/{self.n_probes}"
                    ),
                    "mtp": None,
                },
                "arithmetic": arith_desc, "signature": sig,
            }
            rj_mode = str(self.router_jacobian_meta.get("mode")) if isinstance(self.router_jacobian_meta, dict) and self.router_jacobian_meta.get("mode") else None
            rj_bpw = self.router_jacobian_meta.get("router_sigma_target_bpw") if isinstance(self.router_jacobian_meta, dict) else None
            for k, v in (
                ("kl_mask_sha256", self.full_kl_sha),
                ("valid_mask_sha256", self.full_vm_sha),
                ("width_map_sha256", self.wm_sha),
                ("router_jacobian", self.router_jacobian_meta),
                ("router_jacobian_mode", rj_mode),
                ("router_sigma_target_bpw", rj_bpw),
            ):
                if v is not None:
                    sig[k] = man[k] = v
            if self.arith:
                sig["arith"] = man["arith"] = dict(self.arith)
            target = self.out_dir / "manifest.json"
            atomic_write_json(target, man, indent=1)
        else:
            shard_man: dict[str, Any] = {
                **base_meta, "probe_scaled": False, "shard": self.sh_idx, "num_shards": self.sh_num,
                "rows": self.B_shard, "total_rows": self.B_all, "rows_sha256": self.shard_rows_sha,
                "full_rows_sha256": self.full_rows_sha, "row_global_ids": list(self.my_pos),
                "n_layers": self.n_layers, "files": files_sorted, "commit": commit,
                "spike_guard": spike_guard_meta,
                "arithmetic": arith_desc, "arith": dict(self.arith) if self.arith else None,
                "kl_mask_sha256": self.full_kl_sha, "valid_mask_sha256": self.full_vm_sha,
                "width_map_sha256": self.wm_sha,
                **({"router_jacobian": self.router_jacobian_meta} if self.router_jacobian_meta is not None else {}),
                **({"router_jacobian_mode": str(self.router_jacobian_meta["mode"])}
                   if isinstance(self.router_jacobian_meta, dict) and self.router_jacobian_meta.get("mode") else {}),
                **({"router_sigma_target_bpw": self.router_jacobian_meta["router_sigma_target_bpw"]}
                   if isinstance(self.router_jacobian_meta, dict) and self.router_jacobian_meta.get("router_sigma_target_bpw") is not None else {}),
            }
            target = self.out_dir / SHARD_MANIFEST_NAME
            atomic_write_json(target, shard_man, indent=1)

        shutil.rmtree(self.carry_dir, ignore_errors=True)
        return target


def finalize_empty_shard_hout(
    out_dir: Path | str,
    *,
    sh_idx: int,
    sh_num: int,
    n_probes: int,
    seed: int,
    ids_all: torch.Tensor,
    text_dir: Path | str,
    n_layers: int,
    sums: str = DEFAULT_HOUT_SUMS,
    width_map: Path | str | None = None,
    kl_mask_all: torch.Tensor | None = None,
    valid_mask_all: torch.Tensor | None = None,
) -> Path:
    """Write a valid zero-row shard manifest when a multi-GPU shard receives 0 rows."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    _, wm_sha = _load_width_map_groups(width_map)
    ids_cpu = ids_all.detach().cpu().contiguous()
    doc: dict[str, Any] = {
        "builder": FISHER_HOUT_BUILDER,
        "version": FISHER_HOUT_VERSION,
        "estimator": FISHER_HOUT_ESTIMATOR,
        "probes": int(n_probes),
        "labels_k": 1,
        "probe_scaled": False,
        "shard": int(sh_idx),
        "num_shards": int(sh_num),
        "model": None,
        "text": _build_text_record(text_dir, ids_cpu),
        "rows": 0,
        "total_rows": int(ids_cpu.shape[0]),
        "seq_len": int(ids_cpu.shape[1]),
        "seed": int(seed),
        "rows_sha256": ids_sha256(ids_cpu[:0]),
        "full_rows_sha256": ids_sha256(ids_cpu),
        "row_global_ids": [],
        "n_layers": int(n_layers),
        "files": {},
        "commit": converter_commit(),
        "arith": arith_record("off", sums) or None,
        "kl_mask_sha256": _kl_mask_sha256(kl_mask_all) if kl_mask_all is not None else None,
        "valid_mask_sha256": (
            _mask_sha256(valid_mask_all)
            if (valid_mask_all is not None and not bool(valid_mask_all.all().item()))
            else None
        ),
        "width_map_sha256": wm_sha,
    }
    target = out_p / SHARD_MANIFEST_NAME
    atomic_write_json(target, doc, indent=1)
    return target


def _resolve_shard_hout_dir(raw: str | Path) -> Path:
    p = Path(raw)
    if (p / SHARD_MANIFEST_NAME).is_file():
        return p
    if (p / "hout" / SHARD_MANIFEST_NAME).is_file():
        return p / "hout"
    if p.is_file():
        try:
            sdoc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(sdoc, dict) and sdoc.get("emit_hout_dir"):
                cand = Path(sdoc["emit_hout_dir"])
                if (cand / SHARD_MANIFEST_NAME).is_file():
                    return cand
        except (OSError, json.JSONDecodeError):
            pass
    elif p.is_dir():
        cands = sorted(p.glob("shard_*_of_*.json"))
        if cands:
            try:
                sdoc = json.loads(cands[0].read_text(encoding="utf-8"))
                if isinstance(sdoc, dict) and sdoc.get("emit_hout_dir"):
                    cand = Path(sdoc["emit_hout_dir"])
                    if (cand / SHARD_MANIFEST_NAME).is_file():
                        return cand
            except (OSError, json.JSONDecodeError):
                pass
    raise FisherSensitivityError(f"merge_fisher_hout_shards: no {SHARD_MANIFEST_NAME} found under {p}")


def _merge_one_layer_file(
    out_dir: Path,
    fname: str,
    shard_dirs: list[Path],
    shas: list[str],
    scale_denom: float,
    prune_shards: bool,
) -> tuple[str, str]:
    acc: dict[str, Any] | None = None
    for sdir, want_sha in zip(shard_dirs, shas):
        rec = _load_verified_torch(sdir / fname, want_sha)
        if acc is None:
            acc = rec
        else:
            acc = _add_packed_records_inplace(acc, rec)
    assert acc is not None
    if scale_denom != 1.0:
        _scale_packed_record_inplace(acc, scale_denom)
    sha = atomic_hash_torch_save(acc, out_dir / fname, fsync=bool(prune_shards))
    if prune_shards:
        for sdir in shard_dirs:
            (sdir / fname).unlink(missing_ok=True)
    return fname, sha


def _resolve_merge_workers(procs: int | None, n_jobs: int, sample_bytes: int = 0) -> int:
    """Choose CPU- and RAM-safe thread count for merging packed ``H_out`` layer files."""
    if procs is not None:
        return min(max(1, int(procs)), max(1, int(n_jobs)))
    try:
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    except OSError:
        n_cpu = os.cpu_count() or 1
    cap = min(24, max(1, int(n_cpu)))
    if sample_bytes > 0:
        from fitq.convert.runner import available_host_ram_bytes

        avail = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        if avail is not None and int(avail) > 0:
            # Each worker holds ~2x layer bytes transiently (acc + decoded shard; streaming digest avoids raw bytes copy).
            per_w = max(1, int(sample_bytes) * 2)
            cap = min(cap, max(1, int((int(avail) * 0.25) // per_w)))
    return min(cap, max(1, int(n_jobs)))


def merge_fisher_hout_shards(
    shard_inputs: list[str | Path],
    out_dir: Path | str,
    *,
    procs: int | None = None,
    prune_shards: bool = False,
) -> dict[str, Any]:
    """Sum per-shard fused Hutchinson ``H_out`` files into one ``HoutSource``-compatible directory."""
    if not shard_inputs:
        raise FisherSensitivityError("merge_fisher_hout_shards: no shard inputs provided")
    pairs: list[tuple[Path, dict[str, Any]]] = []
    for raw in shard_inputs:
        hdir = _resolve_shard_hout_dir(raw)
        try:
            man = json.loads((hdir / SHARD_MANIFEST_NAME).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise FisherSensitivityError(f"merge_fisher_hout_shards: unreadable {hdir / SHARD_MANIFEST_NAME}: {e}") from None
        if not isinstance(man, dict) or man.get("builder") != FISHER_HOUT_BUILDER:
            raise FisherSensitivityError(f"merge_fisher_hout_shards: {hdir} has unexpected builder {man.get('builder')!r}")
        pairs.append((hdir, man))

    pairs.sort(key=lambda item: int(item[1].get("shard", 0)))
    n_expected = int(pairs[0][1].get("num_shards") or len(pairs))
    seen_ids = [int(m.get("shard", -1)) for _, m in pairs]
    if seen_ids != list(range(n_expected)):
        raise FisherSensitivityError(f"merge_fisher_hout_shards: expected shard IDs 0..{n_expected - 1}, got {seen_ids}")

    non_empty = [(d, m) for d, m in pairs if int(m.get("rows") or 0) > 0]
    if not non_empty:
        raise FisherSensitivityError("merge_fisher_hout_shards: all shards have 0 rows")

    ref_dir, ref = non_empty[0]
    all_gids: list[int] = []
    for d, m in pairs:
        for k in (
            "version", "estimator", "probes", "seq_len", "seed", "total_rows",
            "full_rows_sha256", "arith", "kl_mask_sha256", "valid_mask_sha256", "width_map_sha256",
            "router_jacobian_mode", "router_sigma_target_bpw",
        ):
            if pathfree(m.get(k)) != pathfree(ref.get(k)):
                raise FisherSensitivityError(f"merge_fisher_hout_shards: {d} mismatch on {k!r}")
        all_gids.extend(int(x) for x in (m.get("row_global_ids") or []))

    for d, m in non_empty[1:]:
        if pathfree(m.get("model")) != pathfree(ref.get("model")):
            raise FisherSensitivityError(f"merge_fisher_hout_shards: {d} model identity mismatch")
        if bool(m.get("probe_scaled", False)) != bool(ref.get("probe_scaled", False)):
            raise FisherSensitivityError(f"merge_fisher_hout_shards: {d} probe_scaled mismatch")
        if sorted(m.get("files") or {}) != sorted(ref.get("files") or {}):
            raise FisherSensitivityError(f"merge_fisher_hout_shards: {d} layer file list mismatch")

    total_rows = int(ref["total_rows"])
    if sorted(all_gids) != list(range(total_rows)):
        raise FisherSensitivityError(
            f"merge_fisher_hout_shards: global row IDs do not cover 0..{total_rows - 1} cleanly"
        )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    n_probes = int(ref["probes"])
    scale_denom = 1.0 if bool(ref.get("probe_scaled", False)) else float(n_probes)
    fnames = sorted(ref["files"].keys())
    active_dirs = [d for d, _ in non_empty]
    jobs = [(fn, [m["files"][fn] for _, m in non_empty]) for fn in fnames]

    sample_bytes = 0
    if jobs:
        try:
            sample_bytes = int((active_dirs[0] / jobs[0][0]).stat().st_size)
        except OSError:
            sample_bytes = 0
    max_workers = _resolve_merge_workers(procs, len(jobs), sample_bytes=sample_bytes)
    merged_files: dict[str, str] = {}
    if max_workers <= 1:
        for fn, shas in jobs:
            _, sha = _merge_one_layer_file(out_p, fn, active_dirs, shas, scale_denom, prune_shards)
            merged_files[fn] = sha
    else:
        prev_threads = torch.get_num_threads()
        if prev_threads != 1:
            torch.set_num_threads(1)
        try:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fhout-merge") as ex:
                futs = [
                    ex.submit(_merge_one_layer_file, out_p, fn, active_dirs, shas, scale_denom, prune_shards)
                    for fn, shas in jobs
                ]
                try:
                    for fut in as_completed(futs):
                        fn, sha = fut.result()
                        merged_files[fn] = sha
                except BaseException:
                    for fut in futs:
                        fut.cancel()
                    raise
        finally:
            if prev_threads != 1:
                torch.set_num_threads(prev_threads)

    files_sorted = {fn: merged_files[fn] for fn in fnames}
    sig: dict[str, Any] = {
        "builder": FISHER_HOUT_BUILDER,
        "version": FISHER_HOUT_VERSION,
        "estimator": FISHER_HOUT_ESTIMATOR,
        "probes": n_probes,
        "labels_k": 1,
        "model": ref["model"],
        "text": dict(ref["text"]),
        "rows": total_rows,
        "seq_len": int(ref["seq_len"]),
        "seed": int(ref["seed"]),
        "rows_sha256": ref["full_rows_sha256"],
    }
    man_out: dict[str, Any] = {
        "builder": FISHER_HOUT_BUILDER,
        "version": FISHER_HOUT_VERSION,
        "estimator": FISHER_HOUT_ESTIMATOR,
        "probes": n_probes,
        "labels_k": 1,
        "probe_scaled": True,
        "model": ref["model"],
        "text": dict(ref["text"]),
        "rows": total_rows,
        "seq_len": int(ref["seq_len"]),
        "seed": int(ref["seed"]),
        "rows_sha256": ref["full_rows_sha256"],
        "row0": 0,
        "files": files_sorted,
        "shards": [
            {"shard": int(m["shard"]), "rows": int(m["rows"]), "commit": m.get("commit"), "files": m.get("files", {})}
            for _, m in pairs
        ],
        "commit": converter_commit(),
        "labels": {
            "trunk": (
                f"row r: P={n_probes} Rademacher Hutchinson Fisher probes "
                f"v_t = sqrt(p_t)*xi - <sqrt(p_t), xi>*p_t (seed + 1009 * r), averaged by 1/{n_probes}"
            ),
            "mtp": None,
        },
        "arithmetic": f"{ref.get('arithmetic', '')}; shards summed in rank order (merge)",
        "signature": sig,
    }
    sg_list = [m.get("spike_guard") for _, m in pairs if isinstance(m.get("spike_guard"), dict)]
    if sg_list:
        merged_lin: dict[str, dict[str, int]] = {}
        for s in sg_list:
            cl = s.get("clamped_linears")
            if isinstance(cl, dict):
                for l_k, l_map in cl.items():
                    if isinstance(l_map, dict):
                        dst = merged_lin.setdefault(str(l_k), {})
                        for ln, cnt in l_map.items():
                            dst[str(ln)] = int(dst.get(str(ln), 0)) + int(cnt)
        sg_merged: dict[str, Any] = {
            "cap_mult": float(sg_list[0].get("cap_mult", DEFAULT_HOUT_SPIKE_CAP)),
            "clamped_microbatches": sum(int(s.get("clamped_microbatches", 0)) for s in sg_list),
            "total_microbatches": sum(int(s.get("total_microbatches", 0)) for s in sg_list),
            "max_ratio": round(max((float(s.get("max_ratio", 0.0)) for s in sg_list), default=0.0), 2),
        }
        if merged_lin:
            sg_merged["clamped_linears"] = {k: dict(sorted(v.items())) for k, v in sorted(merged_lin.items())}
        man_out["spike_guard"] = sg_merged
    for k in ("router_jacobian", "router_jacobian_mode", "router_sigma_target_bpw"):
        if ref.get(k) is not None:
            sig[k] = man_out[k] = ref[k]
    for opt in ("kl_mask_sha256", "valid_mask_sha256", "width_map_sha256"):
        if ref.get(opt) is not None:
            sig[opt] = man_out[opt] = ref[opt]
    if ref.get("arith"):
        sig["arith"] = man_out["arith"] = dict(ref["arith"])

    atomic_write_json(out_p / "manifest.json", man_out, indent=1)
    if prune_shards:
        shm_parents: set[Path] = set()
        for d, _ in pairs:
            (d / SHARD_MANIFEST_NAME).unlink(missing_ok=True)
            shutil.rmtree(d / ".fisher_hout_carry", ignore_errors=True)
            if d.parent.name.startswith(_SHM_SHARD_STAGE_PREFIX):
                shm_parents.add(d.parent)
                shutil.rmtree(d, ignore_errors=True)
        for sp in shm_parents:
            try:
                sp.rmdir()
            except OSError:
                pass
    return {"path": str(out_p), "manifest": man_out}


_SHM_SHARD_STAGE_PREFIX = "fitq-fhout-"


def resolve_multigpu_hout_staging_root(
    n_shards: int,
    *,
    est_bytes_per_shard: int = 8 << 30,
    shm_root: Path | str = Path("/dev/shm"),
    max_host_ram_bytes: int | None = None,
    avail_ram_bytes: int | None = None,
) -> Path | None:
    """Return a roomy ``/dev/shm`` staging root for transient multi-GPU ``fisher_hout`` shards, or ``None`` for disk.

    Eliminates ~50+ GiB of transient NVMe shard writes & re-reads before ``merge_fisher_hout_shards`` when
    both ``/dev/shm`` and cgroup host RAM have >= 2x estimated shard headroom (plus 32 GiB RAM margin).
    """
    raw = os.environ.get("FITQ_FISHER_HOUT_SHM_SHARDS", "1").strip().lower()
    if raw in ("0", "off", "false", "no") or int(n_shards) <= 1:
        return None
    root = Path(shm_root)
    if not (root.is_dir() and os.access(root, os.W_OK)):
        return None
    try:
        stv = os.statvfs(root)
    except OSError:
        return None
    shm_total = int(stv.f_blocks) * int(stv.f_frsize)
    shm_avail = int(stv.f_bavail) * int(stv.f_frsize)
    est_total = max(1, int(n_shards)) * max(1 << 20, int(est_bytes_per_shard))
    need_shm = max(16 << 30, est_total * 2)
    if shm_total <= 0 or shm_avail < need_shm or (shm_avail / shm_total) < 0.35:
        return None
    avail_ram = avail_ram_bytes
    if avail_ram is None:
        from fitq.convert.runner import available_host_ram_bytes

        avail_ram = available_host_ram_bytes(
            fallback=None, use_sysconf_fallback=True, max_host_ram_bytes=max_host_ram_bytes,
        )
    elif max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        avail_ram = min(int(avail_ram), int(max_host_ram_bytes))
    need_ram = est_total * 2 + (32 << 30)
    if avail_ram is None or int(avail_ram) < need_ram:
        return None
    return root


def add_fisher_hout_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register fused ``H_out`` and local scratch override flags on the ``fisher_sens`` CLI."""
    parser.add_argument("--emit-hout", default=None, metavar="DIR", help="Emit fused H_out matrices into DIR during backward")
    parser.add_argument("--hout-sums", default=DEFAULT_HOUT_SUMS, choices=list(SUM_MODES), help="Fused H_out Gram arithmetic")
    parser.add_argument("--hout-width-map", default=None, metavar="FILE", help="Optional width-map JSON to skip exact/plain8 H_out")
    parser.add_argument("--prune-hout-shards", action="store_true", help="Unlink per-shard H_out layer files after atomic fsynced merge")
    parser.add_argument("--scratch-dir", default=None, metavar="DIR", help="Local scratch dir for ephemeral .act_spill and .fisher_hout_carry")
    parser.add_argument("--act-spill-dir", default=None, metavar="DIR", help="Override dir for .act_spill_* (overrides FITQ_ACT_SPILL_DIR and --scratch-dir)")
    parser.add_argument("--hout-carry-dir", default=None, metavar="DIR", help="Override dir for .fisher_hout_carry (overrides FITQ_HOUT_CARRY_DIR and --scratch-dir)")


def configure_multigpu_hout(a: argparse.Namespace, shards: list[dict], merge_argv: list[str]) -> None:
    """Wire ``--emit-hout`` into per-shard worker args and the multi-GPU merge command."""
    if not getattr(a, "emit_hout", None):
        return
    extra: list[str] = []
    if getattr(a, "hout_sums", DEFAULT_HOUT_SUMS) != DEFAULT_HOUT_SUMS:
        extra += ["--hout-sums", str(a.hout_sums)]
    if getattr(a, "hout_width_map", None):
        extra += ["--hout-width-map", str(a.hout_width_map)]
    max_ram_raw = getattr(a, "max_host_ram", None)
    max_ram_b = int(str(max_ram_raw).strip()) if (max_ram_raw is not None and str(max_ram_raw).strip().isdigit()) else None
    shm_base = resolve_multigpu_hout_staging_root(len(shards), max_host_ram_bytes=max_ram_b)
    stage_dir: Path | None = None
    if shm_base is not None:
        import atexit
        import uuid

        stage_dir = shm_base / f"{_SHM_SHARD_STAGE_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}"
        try:
            stage_dir.mkdir(parents=True, exist_ok=True)
            atexit.register(shutil.rmtree, stage_dir, ignore_errors=True)
        except OSError:
            stage_dir = None
    for idx, sh in enumerate(shards):
        hdir = (stage_dir / f"shard_{idx}") if stage_dir is not None else (Path(sh["out"]) / "hout")
        sh["argv"] = [*sh["argv"], *extra, "--emit-hout", str(hdir)]
    merge_argv += ["--emit-hout", str(a.emit_hout), "--prune-hout-shards"]


def parse_blend_weights(raw: str) -> list[float]:
    """Parse comma-separated non-negative finite blend weights (e.g. ``0.75,0.25``)."""
    parts = [tok.strip() for tok in str(raw or "").split(",") if tok.strip()]
    if len(parts) < 2:
        raise FisherSensitivityError(f"--weights must contain at least 2 comma-separated floats, got {raw!r}")
    out: list[float] = []
    for tok in parts:
        try:
            val = float(tok)
        except ValueError:
            raise FisherSensitivityError(f"--weights: invalid float {tok!r}") from None
        if not math.isfinite(val) or val < 0.0:
            raise FisherSensitivityError(f"--weights: each weight must be finite and >= 0, got {val!r}")
        out.append(val)
    if sum(out) <= 0.0:
        raise FisherSensitivityError(f"--weights: sum of weights must be > 0, got {out!r}")
    return out


def _blend_one_layer_file(
    out_dir: Path,
    fname: str,
    in_dirs: list[Path],
    shas: list[str],
    weights: list[float],
    prune_inputs: bool,
) -> tuple[str, str]:
    recs = [_load_verified_torch(in_dir / fname, want_sha) for in_dir, want_sha in zip(in_dirs, shas)]
    ref_dense = recs[0]["dense"]
    ref_keys = set(ref_dense.keys())
    ref_triu = recs[0].get(HOUT_DENSE_TRIU_KEY) or {}
    for idx, rec in enumerate(recs[1:], start=1):
        if set(rec["dense"].keys()) != ref_keys:
            raise FisherSensitivityError(
                f"blend_hout_dirs: dense key mismatch on {fname} between input 0 and input {idx}"
            )
        if (rec.get(HOUT_DENSE_TRIU_KEY) or {}) != ref_triu:
            raise FisherSensitivityError(
                f"blend_hout_dirs: {HOUT_DENSE_TRIU_KEY} mismatch on {fname} between input 0 and input {idx}"
            )
    out_dense: dict[str, torch.Tensor] = {}
    for k in sorted(ref_keys):
        t0 = ref_dense[k]
        if not torch.is_tensor(t0) or not t0.is_floating_point():
            out_dense[k] = t0
            continue
        acc = torch.zeros_like(t0, dtype=torch.float64)
        for w, rec in zip(weights, recs):
            t_i = rec["dense"][k]
            if not torch.is_tensor(t_i) or t_i.shape != t0.shape:
                raise FisherSensitivityError(
                    f"blend_hout_dirs: shape mismatch on {fname}:{k} ({getattr(t_i, 'shape', None)} vs {t0.shape})"
                )
            if w != 0.0:
                acc.add_(t_i.to(dtype=torch.float64), alpha=float(w))
        if not bool(torch.isfinite(acc).all().item()):
            raise FisherSensitivityError(f"blend_hout_dirs: non-finite blended tensor on {fname}:{k}")
        out_dense[k] = acc.to(dtype=t0.dtype)
    out_rec: dict[str, Any] = {"dense": out_dense}
    if ref_triu:
        out_rec[HOUT_DENSE_TRIU_KEY] = dict(ref_triu)
    sha = atomic_hash_torch_save(out_rec, out_dir / fname, fsync=bool(prune_inputs))
    if prune_inputs:
        out_res = out_dir.resolve()
        for in_dir in in_dirs:
            if in_dir.resolve() != out_res:
                (in_dir / fname).unlink(missing_ok=True)
    return fname, sha


def blend_hout_dirs(
    input_dirs: list[str | Path],
    weights: list[float],
    out_dir: Path | str,
    *,
    text_dir: Path | str | None = None,
    procs: int | None = None,
    prune_inputs: bool = False,
) -> dict[str, Any]:
    """Linearly combine verified ``H_out`` directories (``sum_i w_i * H_i``) atomically on CPU.

    Accumulates every packed upper-triangle dense matrix in ``float64`` (storing back in the
    input dtype, matching ``merge_fisher_hout_shards``), verifies every input file SHA-256 before
    reading, writes an atomic ``HoutSource``-compatible ``manifest.json``, and optionally prunes
    intermediate input directories only after the blended output is atomically finalized.
    """
    if len(input_dirs) < 2:
        raise FisherSensitivityError(f"blend_hout_dirs requires at least 2 input dirs, got {len(input_dirs)}")
    if len(weights) != len(input_dirs):
        raise FisherSensitivityError(
            f"blend_hout_dirs: len(weights)={len(weights)} != len(input_dirs)={len(input_dirs)}"
        )
    w_list: list[float] = []
    for w in weights:
        wf = float(w)
        if not math.isfinite(wf) or wf < 0.0:
            raise FisherSensitivityError(f"blend_hout_dirs: weights must be finite and >= 0, got {w!r}")
        w_list.append(wf)
    if sum(w_list) <= 0.0:
        raise FisherSensitivityError(f"blend_hout_dirs: sum of weights must be > 0, got {w_list!r}")

    in_paths = [Path(d) for d in input_dirs]
    out_p = Path(out_dir)
    if prune_inputs:
        out_res = out_p.resolve()
        for p in in_paths:
            if p.resolve() == out_res or p.resolve() in out_res.parents:
                raise FisherSensitivityError(
                    f"blend_hout_dirs: cannot prune input dir {p} that overlaps --out {out_p}"
                )

    manifests: list[dict[str, Any]] = []
    for p in in_paths:
        mp = p / "manifest.json"
        if not mp.is_file():
            raise FisherSensitivityError(f"blend_hout_dirs: missing manifest.json in {p}")
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise FisherSensitivityError(f"blend_hout_dirs: unreadable {mp}: {e}") from None
        if not isinstance(man, dict) or not isinstance(man.get("files"), dict) or not man["files"]:
            raise FisherSensitivityError(f"blend_hout_dirs: malformed manifest.json in {p}")
        if man.get("probe_scaled") is False:
            raise FisherSensitivityError(f"blend_hout_dirs: {p} has probe_scaled=False (finalize shards before blending)")
        manifests.append(man)

    ref = manifests[0]
    ref_files = sorted(ref["files"].keys())
    for p, m in zip(in_paths[1:], manifests[1:]):
        for k in ("model", "estimator", "arith", "seed", "width_map_sha256"):
            if pathfree(m.get(k)) != pathfree(ref.get(k)):
                raise FisherSensitivityError(f"blend_hout_dirs: {p} mismatch on {k!r}")
        if sorted(m["files"].keys()) != ref_files:
            raise FisherSensitivityError(f"blend_hout_dirs: {p} layer file list mismatch")

    bound_text = dict(ref.get("text") or {})
    eff_rows = int(ref.get("rows") or bound_text.get("rows") or 0)
    bound_km_sha = ref.get("kl_mask_sha256")
    bound_vm_sha = ref.get("valid_mask_sha256")
    if text_dir is not None:
        tdir = Path(text_dir)
        tmp_man = tdir / "manifest.json"
        if not tmp_man.is_file():
            raise FisherSensitivityError(f"blend_hout_dirs: --text-dir {tdir} missing manifest.json")
        try:
            tman = json.loads(tmp_man.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise FisherSensitivityError(f"blend_hout_dirs: unreadable {tmp_man}: {e}") from None
        if not isinstance(tman, dict):
            raise FisherSensitivityError(f"blend_hout_dirs: malformed manifest.json in {tdir}")
        pb = tman.get("personal_blend")
        if isinstance(pb, dict):
            g_sha = pb.get("general_ids_sha256")
            p_sha = pb.get("personal_ids_sha256")
            if g_sha and (manifests[0].get("text") or {}).get("ids_sha256") != g_sha:
                raise FisherSensitivityError(
                    "blend_hout_dirs: general H_out corpus ids_sha256 does not match --text-dir personal_blend"
                )
            if p_sha and len(manifests) >= 2 and (manifests[1].get("text") or {}).get("ids_sha256") != p_sha:
                raise FisherSensitivityError(
                    "blend_hout_dirs: personal H_out corpus ids_sha256 does not match --text-dir personal_blend"
                )
        t_tok_meta = (tman.get("files") or {}).get("tokens.pt") if isinstance(tman.get("files"), dict) else None
        t_ids_sha = (t_tok_meta.get("ids_sha256") if isinstance(t_tok_meta, dict) else None) or bound_text.get("ids_sha256")
        t_base_rows = int(tman.get("base_rows") or tman.get("rows") or 0)
        if t_base_rows > 0:
            eff_rows = min(t_base_rows, eff_rows) if eff_rows > 0 else t_base_rows
        bound_text = {
            "text_id": tman.get("text_id") or bound_text.get("text_id"),
            "ids_sha256": str(t_ids_sha) if t_ids_sha is not None else "",
            "rows": eff_rows,
            "base_ids_sha256": str(ref.get("rows_sha256") or bound_text.get("base_ids_sha256") or ""),
        }
        if (tdir / "kl_mask.pt").is_file():
            t_km_meta = (tman.get("files") or {}).get("kl_mask.pt") if isinstance(tman.get("files"), dict) else None
            bound_km_sha = (t_km_meta.get("mask_sha256") if isinstance(t_km_meta, dict) else None) or bound_km_sha
        vm_p = tdir / "valid_mask.pt"
        if vm_p.is_file():
            vm_t = torch.load(vm_p, map_location="cpu", weights_only=True).to(torch.bool)
            if t_base_rows > 0:
                vm_t = vm_t[:t_base_rows].contiguous()
            bound_vm_sha = None if bool(vm_t.all().item()) else _mask_sha256(vm_t)
        else:
            bound_vm_sha = None

    out_p.mkdir(parents=True, exist_ok=True)
    jobs = [(fn, [m["files"][fn] for m in manifests]) for fn in ref_files]
    # H_out matrices are probe-averaged sums over each source's row count; scale each source to
    # ref_rows before applying w_list so weights represent exact per-row mixture fractions even
    # when general (e.g. 256 rows) and personal (e.g. 64-156 rows) have different row counts.
    src_rows = [max(1, int(m.get("rows") or (m.get("text") or {}).get("rows") or 1)) for m in manifests]
    ref_rows_f = float(src_rows[0])
    eff_weights = [float(w) * (ref_rows_f / float(r)) for w, r in zip(w_list, src_rows)]
    sample_bytes = 0
    if jobs:
        try:
            sample_bytes = int((in_paths[0] / jobs[0][0]).stat().st_size)
        except OSError:
            sample_bytes = 0
    max_workers = _resolve_merge_workers(procs, len(jobs), sample_bytes=sample_bytes)
    blended_files: dict[str, str] = {}
    if max_workers <= 1:
        for fn, shas in jobs:
            _, sha = _blend_one_layer_file(out_p, fn, in_paths, shas, eff_weights, prune_inputs)
            blended_files[fn] = sha
    else:
        prev_threads = torch.get_num_threads()
        if prev_threads != 1:
            torch.set_num_threads(1)
        try:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fhout-blend") as ex:
                futs = [
                    ex.submit(_blend_one_layer_file, out_p, fn, in_paths, shas, eff_weights, prune_inputs)
                    for fn, shas in jobs
                ]
                try:
                    for fut in as_completed(futs):
                        fn, sha = fut.result()
                        blended_files[fn] = sha
                except BaseException:
                    for fut in futs:
                        fut.cancel()
                    raise
        finally:
            if prev_threads != 1:
                torch.set_num_threads(prev_threads)

    files_sorted = {fn: blended_files[fn] for fn in ref_files}
    n_probes = int(ref.get("probes") or 1)
    weights_desc = ",".join(f"{w:g}" for w in w_list)
    blend_sources = [
        {
            "weight": float(w),
            "rows": int(m.get("rows") or (m.get("text") or {}).get("rows") or 0),
            "text": pathfree(m.get("text")),
            "rows_sha256": m.get("rows_sha256"),
            "kl_mask_sha256": m.get("kl_mask_sha256"),
            "valid_mask_sha256": m.get("valid_mask_sha256"),
        }
        for w, m in zip(w_list, manifests)
    ]
    sig: dict[str, Any] = {
        "builder": FISHER_HOUT_BUILDER,
        "version": FISHER_HOUT_VERSION,
        "estimator": str(ref.get("estimator") or FISHER_HOUT_ESTIMATOR),
        "probes": n_probes,
        "labels_k": int(ref.get("labels_k") or 1),
        "model": ref["model"],
        "text": dict(bound_text),
        "rows": eff_rows,
        "seq_len": int(ref.get("seq_len") or 0),
        "seed": int(ref.get("seed") or 0),
        "rows_sha256": ref.get("rows_sha256"),
        "blend_weights": list(w_list),
    }
    man_out: dict[str, Any] = {
        "builder": FISHER_HOUT_BUILDER,
        "version": FISHER_HOUT_VERSION,
        "estimator": str(ref.get("estimator") or FISHER_HOUT_ESTIMATOR),
        "probes": n_probes,
        "labels_k": int(ref.get("labels_k") or 1),
        "probe_scaled": True,
        "model": ref["model"],
        "text": dict(bound_text),
        "rows": eff_rows,
        "seq_len": int(ref.get("seq_len") or 0),
        "seed": int(ref.get("seed") or 0),
        "rows_sha256": ref.get("rows_sha256"),
        "row0": 0,
        "files": files_sorted,
        "blend": {"weights": list(w_list), "sources": blend_sources},
        "commit": converter_commit(),
        "labels": dict(ref.get("labels") or {"trunk": f"blended fused H_out (weights={weights_desc})", "mtp": None}),
        "arithmetic": f"{ref.get('arithmetic', '')}; linear blend weights=[{weights_desc}] (float64)",
        "signature": sig,
    }
    for k_opt, v_opt in (
        ("kl_mask_sha256", bound_km_sha),
        ("valid_mask_sha256", bound_vm_sha),
        ("width_map_sha256", ref.get("width_map_sha256")),
    ):
        if v_opt is not None:
            sig[k_opt] = man_out[k_opt] = v_opt
    if ref.get("arith"):
        sig["arith"] = man_out["arith"] = dict(ref["arith"])

    atomic_write_json(out_p / "manifest.json", man_out, indent=1)
    if prune_inputs:
        out_res = out_p.resolve()
        for p in in_paths:
            p_res = p.resolve()
            if p_res != out_res and p_res not in out_res.parents:
                shutil.rmtree(p, ignore_errors=True)
    return {"path": str(out_p), "manifest": man_out}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m fitq.budget.fisher_hout",
        description="Linearly blend verified fused H_out directories on CPU.",
    )
    p.add_argument("--blend-dirs", nargs="+", required=True, metavar="DIR", help="Input H_out directories to blend")
    p.add_argument("--weights", required=True, metavar="W0,W1,...", help="Comma-separated blend weights (e.g. 0.75,0.25)")
    p.add_argument("--out", required=True, metavar="DIR", help="Output blended H_out directory")
    p.add_argument("--text-dir", default=None, metavar="DIR", help="Optional target blended calibration dir for manifest binding")
    p.add_argument("--procs", type=int, default=None, help="Optional CPU worker threads")
    p.add_argument("--prune-inputs", action="store_true", help="Remove input H_out directories after verified atomic blend")
    return p


def main(argv: list[str] | None = None) -> int:
    import sys

    a = parser().parse_args(argv)
    try:
        weights = parse_blend_weights(a.weights)
        res = blend_hout_dirs(
            a.blend_dirs,
            weights,
            a.out,
            text_dir=a.text_dir,
            procs=a.procs,
            prune_inputs=bool(a.prune_inputs),
        )
        w_s = ",".join(f"{w:g}" for w in weights)
        print(
            f"[fitq fisher_hout] blended {len(a.blend_dirs)} H_out dirs (weights={w_s}, "
            f"{len(res['manifest']['files'])} layers) -> {res['path']}",
            flush=True,
        )
        return 0
    except Exception as e:
        print(f"fitq fisher_hout: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main
    run_stage_main(main)

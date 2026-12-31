# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Planning, state-machine transitions, disk I/O, width-map filtering, and block merging for ``fitq.convert.hout``."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import time
from enum import Enum
from pathlib import Path

import numpy as np
import torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap

from fitq.budget.memory import estimate_hout_segment_from_vram, estimate_hout_segment_terms, reference_gdn_reserve
from fitq.convert.runner import (
    available_host_ram_bytes,
    has_history_arch as _has_history,
    is_looped_arch as _is_looped,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.streamio import (
    CACHE_SHARE as _STREAMIO_CACHE_SHARE,
    RowReader,
    RowWriter,
    _mem_available as _streamio_mem_available,
)
from fitq.convert.runtime.subprocess_orch import _ChunkedFileReader, _sha256_stream, atomic_hash_torch_save
from fitq.convert.sources import _mask_sha256, file_sha256, ids_sha256, pathfree
from fitq.text.kl_mask import (
    hout_domain_scales_sha256 as _hout_domain_scales_sha256,
    kl_mask_sha256 as _kl_mask_sha256,
)

BUILDER = "fitq.convert.hout"
VERSION = 2                     # 2: no TF32 anywhere (1 summed the dense statistics in TF32)
BLK = 128                       # output block of the routed experts' statistics (= the output rotation's block)
STUB_TAG = b'{"consumed_by": "fitq.convert.hout merge-follow"'

_NON_TWOSIDED_WIDTHS = frozenset({"exact", "8", "6", "plain8", "plain6", "asis"})
_SHARED_INPUT_SUFFIXES = ("gate_proj", "up_proj", ".w1", ".w3", "shared_up_proj")
_SHARED_DOWN_SUFFIXES = ("down_proj", "shared_down_proj", ".w2")


class Budget(Exception):
    """The job's time budget ends: state is saved at the last step boundary; call build() again to resume."""


class HoutPhase(str, Enum):
    """Explicit state-machine phases of the streaming H_out builder."""
    FWD = "fwd"
    HEAD = "head"
    MTP = "mtp"
    BWD = "bwd"
    FINAL = "final"


class HoutError(RuntimeError):
    """Hard error of the output-statistics build (no fallback)."""


def _next_hout_step(
    phase: str | HoutPhase, *, cur_next: int, gpar: int, chunk: int, A: int,
    nchunks: int, mtp: bool, seg_end: int | None = None, seg_start: int | None = None,
    ce_acc: list[float] | None = None, ce_mtp_acc: list[float] | None = None,
    min_bwd_layer: int = 0,
) -> dict:
    """Pure state-machine transition for the streaming 1-draw Fisher H_out builder."""
    ph = HoutPhase(phase)
    if ph == HoutPhase.FWD:
        nxt = seg_end if seg_end is not None else (cur_next + 1)
        return {"next": nxt} if nxt < A else {"phase": HoutPhase.HEAD.value, "next": A}
    if ph == HoutPhase.HEAD:
        return {"phase": HoutPhase.MTP.value} if mtp else {"phase": HoutPhase.BWD.value, "next": A - 1, "gpar": 0}
    if ph == HoutPhase.MTP:
        return {"phase": HoutPhase.BWD.value, "next": A - 1, "gpar": 0}
    if ph == HoutPhase.BWD:
        floor_idx = seg_start if seg_start is not None else cur_next
        if floor_idx > max(0, int(min_bwd_layer)):
            return {"next": floor_idx - 1, "gpar": 1 - gpar}
        if chunk == nchunks - 1:
            return {"phase": HoutPhase.FINAL.value, "next": -1}
        return {"phase": HoutPhase.FWD.value, "next": 0, "gpar": 0, "chunk": chunk + 1,
                "ce_acc0": list(ce_acc or []), "ce_mtp_acc0": list(ce_mtp_acc or [])}
    raise HoutError(f"_next_hout_step: cannot advance from terminal phase {ph.value!r}")


def _atomic_json(p: Path, obj) -> None:
    atomic_write_json(p, obj, indent=1)


def _finite(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


class _FiniteRows:
    """Deferred per-row finiteness check (checked once at step end)."""

    def __init__(self, msg: str):
        self.msg, self.rows, self.flags = msg, [], []

    def add(self, i: int, t: torch.Tensor) -> None:
        self.rows.append(i)
        self.flags.append(torch.isfinite(t).all())

    def check(self) -> None:
        if self.flags:
            bad = [i for i, f in zip(self.rows, torch.stack(self.flags).cpu().tolist()) if not f]
            if bad:
                raise HoutError(self.msg.format(i=bad[0]))
        self.rows, self.flags = [], []


def _sig_diff(a: dict, b: dict) -> str:
    return "; ".join(f"{k}: {a.get(k)!r} vs {b.get(k)!r}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k))


class _Rows:
    """File-backed [N, S, D] array via ``streamio.RowReader`` / ``RowWriter``."""

    _INT = {2: (np.int16, torch.int16), 4: (np.int32, torch.int32)}

    def __init__(self, path: Path, shape, dtype: torch.dtype, create: bool, dev=None, *, drop: bool | None = None):
        isz = torch.empty((), dtype=dtype).element_size()
        if isz not in self._INT:
            raise HoutError(f"hidden-state dtype {dtype} is not storable ({isz}-byte)")
        self.shape = tuple(int(s) for s in shape)
        self.dtype, self.path, self.n, self.create = dtype, Path(path), self.shape[0], bool(create)
        nbytes = int(math.prod(self.shape)) * isz
        self.row_bytes = nbytes // self.n
        self.drop = (nbytes > _STREAMIO_CACHE_SHARE * _streamio_mem_available()) if drop is None else bool(drop)
        self._reader: RowReader | None = None
        self._writer: RowWriter | None = None
        if not self.create:
            if not self.path.exists():
                raise HoutError(f"{self.path}: work file missing (work dir altered; delete it and output to restart)")
            if self.path.stat().st_size != nbytes:
                raise HoutError(f"{self.path}: {self.path.stat().st_size} bytes, expected {nbytes}")
            return
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            if os.fstat(fd).st_size != nbytes:
                os.ftruncate(fd, nbytes)
        finally:
            os.close(fd)
        if dev is not None:
            self._writer = RowWriter(self.path, self.shape, self.dtype, bs=1, dev=dev)

    def rows(self, dev):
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
        w, self._writer = self._writer, None
        if w is not None:
            try:
                w.close()
            except BaseException as e:
                err = e
        r, self._reader = self._reader, None
        if r is not None:
            r.close()
        if err is not None:
            raise err

    def abort(self) -> None:
        w, self._writer = getattr(self, "_writer", None), None
        r, self._reader = getattr(self, "_reader", None), None
        for fn in ((lambda: w.__exit__(RuntimeError, None, None)) if w is not None else None,
                   r.close if r is not None else None):
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass

    def __del__(self) -> None:
        self.abort()


def _seg_grad_window(arch, n_layers_seg: int, seq_len: int, dev, max_window: int | None = None) -> int:
    """Number of layers in a ``--segment`` backward whose autograd graphs stay live simultaneously (B=1)."""
    m = max(1, int(n_layers_seg))
    if max_window is None:
        env_w = os.environ.get("FITQ_SEG_GRAD_WINDOW")
        if env_w is not None and env_w.strip() != "":
            try:
                parsed_w = int(env_w.strip())
            except ValueError:
                raise ValueError(f"FITQ_SEG_GRAD_WINDOW must be a positive integer, got {env_w!r}") from None
            if parsed_w <= 0:
                raise ValueError(f"FITQ_SEG_GRAD_WINDOW must be a positive integer, got {env_w!r}")
            max_window = parsed_w
    if max_window is not None:
        return max(1, min(m, int(max_window)))
    d = torch.device(dev)
    if d.type != "cuda" or not torch.cuda.is_available():
        return m
    try:
        free_vram, _ = _cap_mem_get_info(d)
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
    est_per_layer = max(64 << 20, int(seq_len) * (10 * cw + 6 * max(i_dense, i_moe, 4 * cw)) * item)
    # For long rows, budget the saved FP32 chunk intermediates as well.
    if reserve := reference_gdn_reserve(arch):
        est_per_layer += max(reserve, int(seq_len) * cw * 512)
    return max(1, min(m, min(int(avail * 0.50), max(0, avail - (2 << 30))) // est_per_layer))


def _local_linear_name(name: str) -> str:
    return name[len("layers.0."):] if name.startswith("layers.0.") else name


def _load_width_map_groups(width_map) -> tuple[dict[str, str] | None, str | None]:
    if width_map is None:
        return None, None
    from fitq.convert import widthmap as _wm
    groups, sha = _wm.load(width_map)
    return dict(groups), str(sha)


def _needs_shared_down_hout(st, layer_idx: int, wm_groups: dict[str, str] | None, experts: str) -> bool:
    """True when routed MoE ``down_proj`` may consume shared-expert ``H_out`` (``experts == 'off'``)."""
    if not getattr(st, "moe", False) or experts != "off":
        return False
    if wm_groups is None or layer_idx < 0:
        return True
    pfx = st.layer_prefix(layer_idx)
    xm = st.experts_module
    ex_prefix = f"{pfx}{xm}."
    per_down = [w for k, w in wm_groups.items() if k.startswith(ex_prefix) and k.endswith(".down") and k != f"{ex_prefix}down"]
    if per_down:
        if any(w not in _NON_TWOSIDED_WIDTHS for w in per_down):
            return True
        # Only skip if every routed expert is accounted for or the layer-wide fallback is also non-two-sided.
        base_w = wm_groups.get(f"{ex_prefix}down", wm_groups.get(f"{pfx}{xm}"))
        return base_w not in _NON_TWOSIDED_WIDTHS
    base_w = wm_groups.get(f"{ex_prefix}down", wm_groups.get(f"{pfx}{xm}"))
    return base_w not in _NON_TWOSIDED_WIDTHS


def _keep_dense_linear(arch, layer_idx: int | None, name: str, wm_groups: dict[str, str] | None, experts: str) -> bool:
    """Return True iff dense linear ``name`` on ``layer_idx`` may be rounded two-sided and needs ``H_out``."""
    skip = tuple(getattr(arch, "no_grad_linears", ()))
    if any(name == s or name.endswith("." + s) for s in skip):
        return False
    st = getattr(arch, "st", None)
    if st is None or not hasattr(st, "linear_role"):
        return True
    from fitq.convert.roles import PACKED_ROLES, UnknownRole
    from fitq.convert.settings import SettingsError

    loc = _local_linear_name(name)
    try:
        role = st.linear_role(loc, layer_idx)
    except (UnknownRole, SettingsError):
        return True
    if role not in PACKED_ROLES:
        return False
    if loc in set(getattr(st, "onesided", ()) or ()):
        return False
    if wm_groups is not None and layer_idx is not None and layer_idx >= 0:
        unit = f"{st.layer_prefix(layer_idx)}{st.checkpoint_local(loc)}"
        w = wm_groups.get(unit)
        if w in _NON_TWOSIDED_WIDTHS:
            shared_inputs = set(getattr(st, "shared_expert_inputs", ()) or ())
            if (
                role == "shared"
                and loc not in shared_inputs
                and (loc.endswith(_SHARED_DOWN_SUFFIXES) or not loc.endswith(_SHARED_INPUT_SUFFIXES))
                and _needs_shared_down_hout(st, layer_idx, wm_groups, experts)
            ):
                return True
            return False
    return True


def _layer_needs_dense_hout(arch, layer_idx: int, wm_groups: dict[str, str] | None, experts: str) -> bool:
    """Metadata-only check for whether decoder layer ``layer_idx`` has any dense linear needing ``H_out``."""
    st = getattr(arch, "st", None)
    if st is None or not hasattr(st, "linear_role"):
        return True
    cand = dict(getattr(st, "linear_roles", {}) or {})
    if getattr(st, "by_type", False):
        lt = st.layer_type(layer_idx)
        if lt is not None:
            cand.update((getattr(st, "linear_roles_by_type", {}) or {}).get(lt, {}))
    if not cand:
        return True
    ck = getattr(arch, "ck", None)
    ck_map = getattr(ck, "map", None) if ck is not None else None
    pfx = st.layer_prefix(layer_idx)
    for loc in cand:
        if ck_map is not None:
            if f"{pfx}{st.checkpoint_local(loc)}.weight" not in ck_map:
                continue
        if _keep_dense_linear(arch, layer_idx, loc, wm_groups, experts):
            return True
    return False


def manifest_signature(man: dict) -> dict:
    """A statistics manifest's signature. Older merged manifests do not record ``dtype``: every build was bf16 then."""
    return {"dtype": "torch.bfloat16", **(man.get("signature") or {})}


def _check_blocks(parts: list, mans: list, ids: torch.Tensor, text: dict, seed: int,
                  kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
                  domain_scales: torch.Tensor | None = None) -> None:
    """the finished blocks tile the rows 0..N-1 of `ids` in order, with one model / seed / 1-draw rule / file list"""
    N, S = ids.shape
    r0 = 0
    for p, m in zip(parts, mans):
        if m.get("row0", 0) != r0 or m["seq_len"] != S or m["seed"] != seed or m["builder"] != BUILDER \
                or m["version"] != VERSION or pathfree(m["model"]) != pathfree(mans[0]["model"]) \
                or m.get("labels_k", 1) != 1:
            raise HoutError(f"{p}: block starts at row {m.get('row0', 0)} (expected {r0}) or differs in seq_len / seed / "
                            f"builder / model from the first block, or was built with {m.get('labels_k', 1)} label "
                            f"draws (1 expected)")
        if m["rows_sha256"] != ids_sha256(ids[r0:r0 + m["rows"]]):
            raise HoutError(f"{p}: its rows are not rows {r0}..{r0 + m['rows'] - 1} of the text")
        if sorted(m["files"]) != sorted(mans[0]["files"]):
            raise HoutError(f"{p}: other statistics files than the first block")
        if m.get("arith") != mans[0].get("arith"):
            raise HoutError(f"{p}: arithmetic {m.get('arith')!r} differs from the first block's {mans[0].get('arith')!r} "
                            f"(--experts / DeltaNet kernels: every block of a build the same)")
        dt, dt0 = manifest_signature(m)["dtype"], manifest_signature(mans[0])["dtype"]
        if dt != dt0:
            raise HoutError(f"{p}: dtype {dt} differs from the first block's {dt0} (CUDA builds use bf16, CPU builds fp32: "
                            f"build every block on the same kind of device)")
        if m.get("position_weights") != mans[0].get("position_weights"):
            raise HoutError(f"{p}: position weights {m.get('position_weights')!r} differ from the first block's "
                            f"{mans[0].get('position_weights')!r} (every block of a build takes the same weights file)")
        if m.get("width_map_sha256") != mans[0].get("width_map_sha256"):
            raise HoutError(f"{p}: width_map_sha256 {m.get('width_map_sha256')!r} differs from the first block's "
                            f"{mans[0].get('width_map_sha256')!r} (--width-map must match across blocks)")
        if (m.get("kl_mask_sha256") is not None) != (mans[0].get("kl_mask_sha256") is not None):
            raise HoutError(f"{p}: kl_mask_sha256 presence differs from the first block (--kl-mask must match across blocks)")
        if kl_mask is not None:
            want_km_sha = _kl_mask_sha256(kl_mask[r0:r0 + m["rows"]])
            if m.get("kl_mask_sha256") != want_km_sha:
                raise HoutError(f"{p}: kl_mask_sha256 does not match rows {r0}..{r0 + m['rows'] - 1} of kl_mask")
        if valid_mask is not None:
            sub_vm = valid_mask[r0:r0 + m["rows"]]
            want_vm_sha = None if bool(sub_vm.all().item()) else _mask_sha256(sub_vm)
            if m.get("valid_mask_sha256") != want_vm_sha:
                raise HoutError(f"{p}: valid_mask_sha256 does not match rows {r0}..{r0 + m['rows'] - 1} of valid_mask")
        if (m.get("domain_weight_sha256") is not None) != (mans[0].get("domain_weight_sha256") is not None):
            raise HoutError(f"{p}: domain_weight_sha256 presence differs from the first block (--domain-weighting must match across blocks)")
        if domain_scales is not None:
            want_dw_sha = _hout_domain_scales_sha256(domain_scales[r0:r0 + m["rows"]])
            if m.get("domain_weight_sha256") != want_dw_sha:
                raise HoutError(f"{p}: domain_weight_sha256 does not match rows {r0}..{r0 + m['rows'] - 1} of domain_scales")
        r0 += m["rows"]
    if r0 != N:
        raise HoutError(f"blocks cover rows 0..{r0 - 1}, the text has {N}")
    if text.get("rows") != N or text.get("base_ids_sha256", ids_sha256(ids)) != ids_sha256(ids):
        raise HoutError(f"text dict {text!r} does not describe the {N} rows passed in")


_BLOCKS = ("Rg", "Ru", "Rd", "Ad")
_BLOCK_LAYOUT = "block_triu_v1"


def pack_expert_blocks(stats):
    """Compact only bit-symmetric routed statistics, leaving asymmetric blocks intact."""
    out = dict(stats)
    shapes = {}
    for key in _BLOCKS:
        x = stats[key]
        if x.dtype == torch.float32 and x.shape[-2:] == (BLK, BLK):
            bits = x.view(torch.int32)
            if torch.equal(bits, bits.transpose(-1, -2)):
                shapes[key] = list(x.shape)
                r, c = torch.triu_indices(BLK, BLK, device=x.device)
                x = x[..., r, c]
        out[key] = x.cpu()
    if shapes:
        out[_BLOCK_LAYOUT] = shapes
    return out


def _block_shapes(stats):
    shapes = stats.get(_BLOCK_LAYOUT, {})
    if not isinstance(shapes, dict) or set(shapes).difference(_BLOCKS):
        raise HoutError("invalid expert block layout")
    for key, shape in shapes.items():
        x = stats.get(key)
        if (not isinstance(shape, list) or len(shape) != (3 if key == "Ad" else 4)
                or any(type(n) is not int or n < 1 for n in shape) or shape[-2:] != [BLK, BLK]
                or not torch.is_tensor(x) or x.dtype != torch.float32
                or list(x.shape) != shape[:-2] + [BLK * (BLK+1)//2]):
            raise HoutError(f"invalid packed expert statistic {key}")
    return shapes


def unpack_expert_blocks(stats):
    if stats is None or _BLOCK_LAYOUT not in stats:
        return stats
    out = dict(stats)
    del out[_BLOCK_LAYOUT]
    for key, shape in _block_shapes(stats).items():
        x = stats[key]
        r, c = torch.triu_indices(BLK, BLK, device=x.device)
        full = x.new_empty(shape)
        full[..., r, c] = x
        full[..., c, r] = x
        out[key] = full
    return out


def matching_experts(acc, rec):
    a, b = acc["experts"], rec["experts"]
    if _block_shapes(a) != _block_shapes(b):
        a = acc["experts"] = unpack_expert_blocks(a)
        b = unpack_expert_blocks(b)
    for key in _BLOCKS:
        if a[key].shape != b[key].shape:
            raise HoutError(f"mismatched expert statistic {key}")
    return a, b


def _load_verified_torch(fp: Path, expected_sha: str) -> dict:
    """Verify SHA-256 via bounded streaming reads, then deserialize directly from disk."""
    with open(fp, "rb") as fh:
        got = _sha256_stream(fh)
        if got != expected_sha:
            raise HoutError(f"{fp}: sha256 differs from its manifest")
        fh.seek(0)
        return torch.load(_ChunkedFileReader(fh), map_location="cpu")


def _sum_file(n: str, parts: list, shas: list) -> dict:
    acc = None
    for p, sha in zip(parts, shas):
        d = _load_verified_torch(Path(p) / n, sha)
        if acc is None:
            acc = d
            continue
        for k, v in d["dense"].items():
            acc["dense"][k] = acc["dense"][k] + v
        if "experts" in d:
            ea, eb = matching_experts(acc, d)
            for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
                ea[k] = ea[k] + eb[k]
            ea["ntok"] += eb["ntok"]
    return acc


def _verify_existing_merged_layer(fp: Path, expected_sha: str | None = None) -> str:
    """Verify SHA-256 (if recorded) and torch payload via bounded streaming I/O, returning SHA-256."""
    with open(fp, "rb") as fh:
        got_sha = _sha256_stream(fh)
        if expected_sha is not None and got_sha != expected_sha:
            raise HoutError(f"{fp}: sha256 differs from merge state ({got_sha[:12]} != {expected_sha[:12]})")
        fh.seek(0)
        try:
            obj = torch.load(_ChunkedFileReader(fh), map_location="cpu", weights_only=False)
        except Exception as e:
            raise HoutError(f"{fp}: corrupted existing merged layer file ({e})") from None
    if not isinstance(obj, dict) or not isinstance(obj.get("dense"), dict):
        raise HoutError(f"{fp}: invalid merged layer payload (missing 'dense' dict)")
    return got_sha


def _merge_one(job: tuple) -> tuple:
    out, n, parts, shas, _threads, prune_shards = job
    sha = atomic_hash_torch_save(_sum_file(n, parts, shas), Path(out) / n, fsync=bool(prune_shards))
    if prune_shards:
        for p in parts:
            (Path(p) / n).unlink(missing_ok=True)
    return n, sha


def _merge_files(out: Path, jobs: list, procs: int | None, done, *, prune_shards: bool = False) -> None:
    if procs is None:
        try:
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        except OSError:
            n_cpu = os.cpu_count() or 1
        eff_workers = min(24, max(1, int(n_cpu)))
        if jobs:
            try:
                sample_b = int((Path(jobs[0][1][0]) / jobs[0][0]).stat().st_size)
            except OSError:
                sample_b = 0
            if sample_b > 0:
                from fitq.convert.runner import available_host_ram_bytes

                avail = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
                if avail is not None and int(avail) > 0:
                    eff_workers = min(eff_workers, max(1, int((int(avail) * 0.25) // max(1, sample_b * 2))))
    else:
        eff_workers = max(1, int(procs))
    max_workers = min(eff_workers, len(jobs))
    if max_workers <= 1:
        for n, parts, shas in jobs:
            sha = atomic_hash_torch_save(_sum_file(n, parts, shas), out / n, fsync=bool(prune_shards))
            if prune_shards:
                for p in parts:
                    (Path(p) / n).unlink(missing_ok=True)
            done(n, sha)
        return
    from concurrent.futures import ThreadPoolExecutor, as_completed

    prev_threads = torch.get_num_threads()
    if prev_threads != 1:
        torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="hout-merge") as ex:
            futs = [
                ex.submit(_merge_one, (out, n, parts, shas, 1, bool(prune_shards)))
                for n, parts, shas in jobs
            ]
            try:
                for f in as_completed(futs):
                    done(*f.result())
            except BaseException:
                for f in futs:
                    f.cancel()
                raise
    finally:
        if prev_threads != 1:
            torch.set_num_threads(prev_threads)


def _merged_manifest(out: Path, mans: list, files: dict, ids: torch.Tensor, text: dict, seed: int,
                     kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
                     domain_scales: torch.Tensor | None = None, extra_fields: dict | None = None) -> None:
    N, S = ids.shape
    sig = {k: manifest_signature(mans[0])[k] for k in ("builder", "version", "model", "seq_len", "seed", "dtype")}
    sig.update(text=dict(text), rows=N, rows_sha256=ids_sha256(ids))
    man = dict(builder=BUILDER, version=VERSION, model=mans[0]["model"], text=dict(text), rows=N, seq_len=S, seed=seed,
               rows_sha256=ids_sha256(ids), files=files, row0=0,
               blocks=[{"row0": m.get("row0", 0), "rows": m["rows"], "files": m["files"], "commit": m["commit"],
                        "seconds": m["seconds"]} for m in mans],
               labels=mans[0]["labels"], arithmetic=mans[0]["arithmetic"] + "; blocks summed in order (merge)",
               code_sha256=mans[0]["code_sha256"], signature=sig)
    for opt in ("position_weights", "arith", "width_map_sha256"):
        val = mans[0].get(opt)
        if (val is not None) if opt in ("position_weights", "width_map_sha256") else bool(val):
            sig[opt] = man[opt] = val
    if mans[0].get("kl_mask_sha256") is not None:
        sig["kl_mask_sha256"] = man["kl_mask_sha256"] = (
            _kl_mask_sha256(kl_mask)
            if kl_mask is not None
            else hashlib.sha256(":".join(m["kl_mask_sha256"] for m in mans).encode()).hexdigest()
        )
    if valid_mask is not None and not bool(valid_mask.all().item()):
        sig["valid_mask_sha256"] = man["valid_mask_sha256"] = _mask_sha256(valid_mask)
    elif any(m.get("valid_mask_sha256") is not None for m in mans):
        sig["valid_mask_sha256"] = man["valid_mask_sha256"] = hashlib.sha256(
            ":".join(str(m.get("valid_mask_sha256") or "") for m in mans).encode()
        ).hexdigest()
    if mans[0].get("domain_weight_sha256") is not None:
        sig["domain_weight_sha256"] = man["domain_weight_sha256"] = (
            _hout_domain_scales_sha256(domain_scales)
            if domain_scales is not None
            else hashlib.sha256(":".join(str(m.get("domain_weight_sha256") or "") for m in mans).encode()).hexdigest()
        )
    if extra_fields:
        man.update(extra_fields)
    _atomic_json(out / "manifest.json", man)


def merge(parts: list, out_dir, ids: torch.Tensor, text: dict, seed: int = 0, log=print,
          procs: int | None = None, kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
          domain_scales: torch.Tensor | None = None, prune_shards: bool = False) -> Path:
    """Sum K finished row-block builds into ``out_dir`` in block order.

    When ``prune_shards=True``, each merged layer file is fsynced and atomically replaced before
    immediately unlinking the corresponding layer file across all input shards, eliminating the
    ``(N+1)``-th merge disk spike with 0-bit parity and full crash-resume safety.
    """
    out = Path(out_dir)
    ids = ids.cpu().contiguous()
    mans = []
    for p in parts:
        mp = Path(p) / "manifest.json"
        if not mp.exists():
            raise HoutError(f"{p}: not a finished statistics build (no manifest.json)")
        mans.append(json.loads(mp.read_text()))
    _check_blocks(parts, mans, ids, text, seed, kl_mask=kl_mask, valid_mask=valid_mask, domain_scales=domain_scales)
    out.mkdir(parents=True, exist_ok=True)

    state_p = out / ".merge_state.json"
    mstate = json.loads(state_p.read_text()) if state_p.is_file() else {"merged": {}, "used": {}}
    if not isinstance(mstate, dict):
        mstate = {"merged": {}, "used": {}}
    mstate.setdefault("merged", {})
    mstate.setdefault("used", {})

    files: dict[str, str] = {}
    todo: list[tuple[str, list, list[str]]] = []
    reused = 0
    for n in sorted(mans[0]["files"]):
        shard_shas = [m["files"][n] for m in mans]
        dst = out / n
        if dst.is_file():
            prev_used = mstate["used"].get(n)
            if prev_used is not None and prev_used != shard_shas:
                raise HoutError(f"{dst}: existing merged layer came from different input shards; use a fresh --out")
            got_sha = _verify_existing_merged_layer(dst, expected_sha=mstate["merged"].get(n))
            files[n] = got_sha
            mstate["merged"][n] = got_sha
            mstate["used"][n] = shard_shas
            if prune_shards:
                for p in parts:
                    (Path(p) / n).unlink(missing_ok=True)
            reused += 1
        else:
            todo.append((n, parts, shard_shas))

    if reused and prune_shards:
        _atomic_json(state_p, mstate)

    def _on_merged(n: str, sha: str) -> None:
        files[n] = sha
        if prune_shards:
            mstate["merged"][n] = sha
            mstate["used"][n] = [m["files"][n] for m in mans]
            _atomic_json(state_p, mstate)

    if todo:
        _merge_files(out, todo, procs, _on_merged, prune_shards=prune_shards)
    _merged_manifest(out, mans, {n: files[n] for n in sorted(files)}, ids, text, seed,
                     kl_mask=kl_mask, valid_mask=valid_mask, domain_scales=domain_scales)
    state_p.unlink(missing_ok=True)
    reuse_note = f", reused {reused} verified layer(s)" if reused else ""
    prune_note = ", shards pruned per layer" if prune_shards else ""
    log(f"hout: merged {len(parts)} row blocks ({ids.shape[0]} rows{reuse_note}{prune_note}) -> {out}")
    return out


def _block_files(p: Path, work: Path) -> dict:
    for f, key in ((p / "manifest.json", None), (work / "state.json", "files")):
        if f.exists():
            try:
                d = json.loads(f.read_text())
            except json.JSONDecodeError:
                return {}
            return dict(d["files"]) if key is None else dict(d.get(key, {}))
    return {}


def _is_stub(fp: Path) -> bool:
    if not fp.exists() or fp.stat().st_size > 4096:
        return False
    with open(fp, "rb") as f:
        return f.read(len(STUB_TAG)) == STUB_TAG


def merge_follow(parts: list, out_dir, ids: torch.Tensor, text: dict, seed: int = 0, log=print,
                 works: list | None = None, consume: bool = False, poll_sec: float = 60.0,
                 budget_min: float | None = None, stop_file=None, procs: int = 1,
                 kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
                 domain_scales: torch.Tensor | None = None) -> Path:
    """Streaming merge while row blocks are still building (optionally stubbing consumed block files)."""
    out = Path(out_dir)
    parts = [Path(p) for p in parts]
    works = [Path(w) for w in works] if works else [p / "work" for p in parts]
    if len(works) != len(parts):
        raise HoutError(f"{len(works)} block work dirs for {len(parts)} blocks")
    ids = ids.cpu().contiguous()
    out.mkdir(parents=True, exist_ok=True)
    fp_ = out / "follow.json"
    fol = json.loads(fp_.read_text()) if fp_.exists() else {"merged": {}, "used": {}}
    t0, verified_now = time.time(), set()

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

    stub_done()
    while True:
        have = [_block_files(p, w) for p, w in zip(parts, works)]
        ready = sorted(set.intersection(*[set(h) for h in have]) - set(fol["merged"]), reverse=True) if have else []
        shas_of = {n: [h[n] for h in have] for n in ready}

        def landed(n, sha):
            fol["merged"][n], fol["used"][n] = sha, shas_of[n]
            for p, psha in zip(parts, shas_of[n]):
                verified_now.add((p / n, psha))
            _atomic_json(fp_, fol)
            stub_done()
            log(f"hout follow: {n} merged from {len(parts)} blocks")

        _merge_files(out, [(n, parts, shas_of[n]) for n in ready], procs, landed)
        mans = [json.loads((p / "manifest.json").read_text()) if (p / "manifest.json").exists() else None
                for p in parts]
        if all(m is not None for m in mans):
            _check_blocks(parts, mans, ids, text, seed, kl_mask=kl_mask, valid_mask=valid_mask, domain_scales=domain_scales)
            if set(mans[0]["files"]) - set(fol["merged"]):
                continue
            for n in mans[0]["files"]:
                if fol["used"][n] != [m["files"][n] for m in mans]:
                    raise HoutError(f"{n}: merged from block files whose sha256 differ from the blocks' manifests")
            _merged_manifest(out, mans, {n: fol["merged"][n] for n in sorted(mans[0]["files"])}, ids, text, seed,
                             kl_mask=kl_mask, valid_mask=valid_mask, domain_scales=domain_scales)
            log(f"hout follow: merged {len(parts)} row blocks ({ids.shape[0]} rows) -> {out}")
            return out
        if stop_file is not None and Path(stop_file).exists():
            log(f"hout follow: stop file {stop_file}: {len(fol['merged'])} files merged so far")
            return None
        if budget_min is not None and (time.time() - t0) / 60 + poll_sec / 60 > budget_min:
            raise Budget(f"hout follow: budget reached, {len(fol['merged'])} files merged so far")
        time.sleep(poll_sec)


def text_rows(text_dir, model_dir, rows: int | None, row_len: int | None = None) -> tuple[torch.Tensor, dict]:
    from fitq.convert.sources import load_text
    ids, text = load_text(None if text_dir is None else str(text_dir), str(model_dir), row_len=row_len)
    n = ids.shape[0] if rows is None else rows
    if not 1 <= n <= ids.shape[0]:
        raise HoutError(f"{text_dir}: --rows {n}, the text has {ids.shape[0]} rows")
    base = ids[:n].contiguous()
    return base, {"text_id": text.get("text_id"), "ids_sha256": text["ids_sha256"], "rows": n,
                  "base_ids_sha256": ids_sha256(base)}


def _mem_available() -> int | None:
    return available_host_ram_bytes(fallback=None)


def select_shm_hout_chunk_dir(
    work_dir: Path | str,
    est_chunk_bytes: int,
    *,
    n_gpus: int = 1,
    shm_root: Path = Path("/dev/shm"),
    min_headroom_mult: float = 1.5,
    min_ram_headroom_mult: float = 1.5,
    min_ram_margin_bytes: int = 8 << 30,
    free_bytes_fn=None,
    avail_ram_fn=None,
) -> Path | None:
    """Auto-select a PID-tagged ``/dev/shm/fitq-hout-<pid>-<tag>`` directory for ephemeral ``x*.bin``/``g*.bin`` when safe.

    Requires POSIX, writable ``shm_root``, free space ``>= min_headroom_mult * (n_gpus * est_chunk_bytes)``,
    and comfortable available host RAM (both ``>= min_ram_headroom_mult * total`` and ``>= total + min_ram_margin_bytes``).
    Returns ``None`` to fall back seamlessly to ``work_dir`` on disk whenever headroom is tight.
    """
    if os.name != "posix":
        return None
    if os.environ.get("FITQ_HOUT_NO_SHM", "").strip().lower() in ("1", "true", "yes"):
        return None
    if est_chunk_bytes is None or int(est_chunk_bytes) <= 0:
        return None
    root = Path(shm_root)
    if not (root.is_dir() and os.access(root, os.W_OK)):
        return None
    total_est = max(1, int(est_chunk_bytes)) * max(1, int(n_gpus))
    try:
        shm_free = int(shutil.disk_usage(root).free) if free_bytes_fn is None else free_bytes_fn(root)
    except OSError:
        return None
    if shm_free is None or int(shm_free) < int(math.ceil(total_est * float(min_headroom_mult))):
        return None
    avail_ram = _mem_available() if avail_ram_fn is None else avail_ram_fn()
    if avail_ram is not None:
        avail_i = int(avail_ram)
        if avail_i < int(math.ceil(total_est * float(min_ram_headroom_mult))):
            return None
        if avail_i - total_est < int(min_ram_margin_bytes):
            return None
    from fitq.convert.runtime.ux import make_fitq_shm_dir

    tag = hashlib.sha256(str(Path(work_dir).resolve()).encode("utf-8")).hexdigest()[:12]
    return make_fitq_shm_dir("hout", tag, shm_root=root)


def _resolve_chunk_dir(
    a,
    *,
    est_chunk_bytes: int | None = None,
    n_gpus: int | None = None,
    shm_root: Path = Path("/dev/shm"),
    free_bytes_fn=None,
    avail_ram_fn=None,
) -> Path | None:
    if a.chunk_dir is not None:
        return Path(a.chunk_dir)
    wk = Path(a.work) if a.work is not None else Path(a.out) / "work"
    if est_chunk_bytes is not None:
        eff_ng = max(1, int(n_gpus)) if n_gpus is not None else max(1, int(getattr(a, "mem_divisor", 1) or 1))
        return select_shm_hout_chunk_dir(
            wk,
            int(est_chunk_bytes),
            n_gpus=eff_ng,
            shm_root=shm_root,
            free_bytes_fn=free_bytes_fn,
            avail_ram_fn=avail_ram_fn,
        )
    if Path(shm_root).is_dir():
        from fitq.convert.runtime.ux import make_fitq_shm_dir

        tag = hashlib.sha256(str(wk.resolve()).encode()).hexdigest()[:12]
        return make_fitq_shm_dir("hout", tag, shm_root=shm_root)
    return None


def segment_plan(a, arch, chunk_rows: int | None, n_rows: int, log=print) -> int:
    """Resolve ``--segment`` (positive int or ``'auto'`` via ``estimate_hout_segment_from_vram``)."""
    raw = str(getattr(a, "segment", "1"))
    if raw != "auto":
        try:
            seg = int(raw)
        except ValueError:
            raise HoutError(f"--segment {raw!r}: expected an integer >= 1 or 'auto'") from None
        if seg < 1:
            raise HoutError(f"--segment {seg}: must be >= 1")
        return seg
    for cond, reason in (
        (chunk_rows is not None and chunk_rows < n_rows, "row-chunking is active"),
        (_is_looped(arch) or _has_history(arch), "looped / history-carried architecture"),
        (getattr(arch, "offload_experts", "auto") == "always", "--offload-experts always"),
        (torch.device(arch.dev).type != "cuda" or not torch.cuda.is_available(), "non-CUDA device"),
    ):
        if cond:
            log(f"hout: --segment auto -> 1 ({reason})")
            return 1
    free_bytes, _ = _cap_mem_get_info(torch.device(arch.dev))
    layer_bytes, hout_acc_bytes, max_gram_dim = estimate_hout_segment_terms(
        arch, blk=BLK, experts=str(getattr(a, "experts", "off")),
    )
    seg = estimate_hout_segment_from_vram(
        int(arch.n_layers), int(free_bytes), layer_bytes,
        hout_acc_bytes=hout_acc_bytes, max_gram_dim=max_gram_dim,
    )
    per_layer_est = max(1, int(layer_bytes * 2.5), int(layer_bytes * 1.25) + int(hout_acc_bytes * 1.10))
    peak_scratch = 3 * max_gram_dim * max_gram_dim * 8
    log(f"hout: --segment auto -> {seg} layers (free VRAM {free_bytes / 2 ** 30:.1f} GiB, "
        f"est {per_layer_est / 2 ** 30:.2f} GiB/layer [weights {layer_bytes / 2 ** 30:.2f} + "
        f"H_out buffers and reference activations {hout_acc_bytes / 2 ** 30:.2f}], peak Gram scratch {peak_scratch / 2 ** 30:.2f} GiB)")
    return seg


def select_sticky_fp64_names(module, candidate_names, dev) -> frozenset[str]:
    """Select previously ``is_gram_psd``-tripped dense linears that safely fit in FP64 on ``dev``."""
    cands = set(candidate_names or ())
    if not cands:
        return frozenset()
    d = torch.device(dev)
    if d.type != "cuda" or not torch.cuda.is_available():
        return frozenset(cands)
    free_b, _ = _cap_mem_get_info(d)
    budget = int(max(0, int(free_b) - (8 << 30)) * 0.35)
    if budget <= 0:
        return frozenset()
    kept: set[str] = set()
    used = 0
    for n, m in module.named_modules():
        if n in cands and isinstance(m, torch.nn.Linear):
            extra = int(m.out_features) * int(m.out_features) * 4  # FP64 vs FP32 delta
            if used + extra <= budget:
                kept.add(n)
                used += extra
    return frozenset(kept)


def auto_disk_chunk_budget_bytes(
    work_dir: Path | str,
    mem_div: int,
    *,
    low_disk: bool = False,
    disk_free_bytes_fn=None,
) -> int:
    """Disk-backed per-rank chunk budget when ephemeral H_out work files spill to ``work_dir`` (not ``/dev/shm``).

    Normal mode: ``min(45% of free disk, free disk - floor) // mem_div`` where ``floor = 128 GiB`` on
    ``>= 512 GiB``-free filesystems (else ``max(16 GiB, free // 4)``).
    ``--low-disk-noresume`` mode: conservative ``min(25% of free disk, free disk - 192 GiB) // mem_div``
    when ``free >= 256 GiB`` (else ``0``, leaving small SSDs on the stock RAM/shm budget).
    """
    if os.environ.get("FITQ_HOUT_DISK_CHUNK", "auto").strip().lower() in ("0", "off", "false", "no"):
        return 0
    div = max(1, int(mem_div))
    probe = Path(work_dir)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_b = int(shutil.disk_usage(probe).free) if disk_free_bytes_fn is None else int(disk_free_bytes_fn(probe))
    except OSError:
        return 0
    if free_b <= 0:
        return 0
    if low_disk:
        if free_b < (256 << 30):
            return 0
        cap = max(0, min(int(free_b * 0.25), free_b - (192 << 30)))
    else:
        floor = (128 << 30) if free_b >= (512 << 30) else max(16 << 30, free_b // 4)
        cap = max(0, min(int(free_b * 0.45), free_b - floor))
    return cap // div


def _auto_chunk_budget_bytes(
    avail: int,
    mem_div: int,
    chunk_dir,
    *,
    shm_root: Path = Path("/dev/shm"),
    shm_free_bytes_fn=None,
) -> int:
    """Headroom-aware host-RAM budget for automatic H_out row chunking.

    Preserves the conservative ``25%`` cap on small (<= 32 GiB) hosts while letting large-RAM
    machines use up to ``min(55% of available, available - 24 GiB)`` instead of spilling to NVMe.
    Still capped by 75% of free ``/dev/shm`` when ``chunk_dir is None``.
    """
    div = max(1, int(mem_div))
    raw_cap = max(avail // 4, min(int(avail * 0.55), avail - (24 << 30)))
    budget = raw_cap // div
    if chunk_dir is None and Path(shm_root).is_dir():
        try:
            shm_free = (
                int(shutil.disk_usage(shm_root).free)
                if shm_free_bytes_fn is None
                else int(shm_free_bytes_fn(Path(shm_root)))
            )
            budget = min(budget, ((shm_free * 3) // 4) // div)
        except OSError:
            pass
    return budget


def chunk_plan(
    a, arch, n_rows: int, seq_len: int, log=print, *,
    mem_available_fn=None, segment_plan_fn=None,
    shm_root: Path = Path("/dev/shm"), shm_free_bytes_fn=None,
    disk_free_bytes_fn=None,
) -> tuple[int | None, Path | None]:
    """Resolve ``(--row-chunk, --chunk-mem-gib, --chunk-dir)`` -> ``(rows_per_chunk, chunk_dir)``."""
    mem_fn = _mem_available if mem_available_fn is None else mem_available_fn
    disk_fn = (lambda p: shutil.disk_usage(p).free) if disk_free_bytes_fn is None else disk_free_bytes_fn
    seg_fn = segment_plan if segment_plan_fn is None else segment_plan_fn
    seg_raw = str(getattr(a, "segment", "1"))
    if hasattr(arch, "configure_sequence_length"):
        arch.configure_sequence_length(seq_len)
    item = torch.empty((), dtype=arch.dtype).element_size()
    mem_div = max(1, int(getattr(a, "mem_divisor", 1) or 1))
    if a.row_chunk == "off":
        if _is_looped(arch) or _has_history(arch):
            n_apps_a = len(getattr(arch, "schedule", None) or range(int(arch.n_layers)))
            per_row_off = (n_apps_a * arch.history_width + 2 * arch.W) * seq_len * item
        else:
            if seg_raw == "auto":
                est_seg_off = max(1, int(seg_fn(a, arch, None, n_rows, log=lambda _m: None)))
            else:
                try:
                    est_seg_off = max(1, int(seg_raw))
                except ValueError:
                    est_seg_off = 1
            n_segs_off = (int(arch.n_layers) + est_seg_off - 1) // est_seg_off
            per_row_off = (n_segs_off + 3) * arch.W * seq_len * item
        est_b = int(n_rows) * int(per_row_off)
        cdir = _resolve_chunk_dir(
            a, est_chunk_bytes=est_b, n_gpus=mem_div,
            shm_root=shm_root, free_bytes_fn=shm_free_bytes_fn, avail_ram_fn=mem_fn,
        )
        if cdir is not None:
            log(f"hout: --row-chunk off: routing {est_b / 2 ** 30:.1f} GiB ephemeral activation/grad files to {cdir}")
        return None, cdir
    if a.row_chunk == "auto":
        if _is_looped(arch):
            n_apps_a = len(getattr(arch, "schedule", None) or range(int(arch.n_layers)))
            est_b = int(n_rows) * (n_apps_a * arch.history_width + 2 * arch.W) * seq_len * item
            cdir = _resolve_chunk_dir(
                a, est_chunk_bytes=est_b, n_gpus=mem_div,
                shm_root=shm_root, free_bytes_fn=shm_free_bytes_fn, avail_ram_fn=mem_fn,
            )
            log(f"hout: looped model architecture: --row-chunk auto falling back to one pass (off)"
                + (f", ephemeral files in {cdir}" if cdir is not None else ""))
            return None, cdir
        if seg_raw != "auto":
            try:
                if int(seg_raw) > 1:
                    est_seg_r = int(seg_raw)
                    n_segs_r = (int(arch.n_layers) + est_seg_r - 1) // est_seg_r
                    est_b = int(n_rows) * (n_segs_r + 3) * arch.W * seq_len * item
                    cdir = _resolve_chunk_dir(
                        a, est_chunk_bytes=est_b, n_gpus=mem_div,
                        shm_root=shm_root, free_bytes_fn=shm_free_bytes_fn, avail_ram_fn=mem_fn,
                    )
                    log(f"hout: --segment {seg_raw} requested: --row-chunk auto falling back to one pass (off)"
                        + (f", ephemeral files in {cdir}" if cdir is not None else ""))
                    return None, cdir
            except ValueError:
                pass
        else:
            est_seg = seg_fn(a, arch, None, n_rows, log=lambda _m: None)
            if est_seg > 1:
                n_segs = (int(arch.n_layers) + est_seg - 1) // est_seg
                per_row_seg = (n_segs + 3) * arch.W * seq_len * item
                avail = mem_fn()
                budget: float | int | None
                if a.chunk_mem_gib is not None:
                    budget = (a.chunk_mem_gib * 2 ** 30) / mem_div
                elif avail:
                    budget = _auto_chunk_budget_bytes(int(avail), mem_div, a.chunk_dir)
                    if a.chunk_dir is not None and not str(Path(a.chunk_dir)).startswith(str(shm_root)):
                        # The segmented single pass streams its boundary files through the
                        # explicit chunk-dir device, not through RAM: admit shapes the device
                        # can hold, bounded to 4x the host-RAM figure so small disks change
                        # nothing and unreadable disks keep the stock budget.
                        try:
                            disk_allowance = max(0, disk_fn(a.chunk_dir) - (8 << 30))
                            budget = max(budget, min(disk_allowance, 4 * budget))
                        except OSError:
                            pass
                else:
                    budget = None
                if budget is not None and n_rows * per_row_seg <= budget:
                    cdir = _resolve_chunk_dir(
                        a, est_chunk_bytes=int(n_rows * per_row_seg), n_gpus=mem_div,
                        shm_root=shm_root, free_bytes_fn=shm_free_bytes_fn, avail_ram_fn=mem_fn,
                    )
                    log(f"hout: --segment auto resolves to {est_seg} layers: single pass of {n_rows} rows, "
                        f"{n_rows * per_row_seg / 2 ** 30:.1f} GiB of boundary files in {cdir or 'the work dir'}")
                    return n_rows, cdir
                if a.chunk_mem_gib is None:
                    hint = (", or give --chunk-mem-gib to override the auto budget"
                            if a.chunk_dir is not None else "")
                    log(f"hout: --segment auto resolves to {est_seg} layers: "
                        f"--row-chunk auto falling back to one pass (off){hint}")
                    return None, None
    per_row = ((arch.n_layers * arch.history_width + 2 * arch.W) if _has_history(arch) else ((arch.n_layers + 3) * arch.W)) * seq_len * item
    if a.row_chunk == "auto":
        avail = mem_fn()
        if a.chunk_mem_gib is not None:
            budget = (a.chunk_mem_gib * 2 ** 30) / mem_div
        elif avail:
            budget = _auto_chunk_budget_bytes(
                int(avail), mem_div, a.chunk_dir,
                shm_root=shm_root, shm_free_bytes_fn=shm_free_bytes_fn,
            )
        else:
            log("hout: no memory figure (no /proc/meminfo, no --chunk-mem-gib): one pass, work files in --work")
            return None, None
        rows = int(budget // per_row)
        if rows < 1:
            if a.chunk_mem_gib is None:
                log(f"hout: available chunk budget {budget / 2 ** 30:.2f} GiB holds < 1 row "
                    f"({per_row / 2 ** 30:.2f} GiB/row): falling back to one pass, work files in --work")
                return None, None
            raise HoutError(f"--chunk-mem-gib {a.chunk_mem_gib:.2f} GiB holds no row ({per_row / 2 ** 30:.2f} GiB/row); "
                            f"give --row-chunk off or more memory")
    else:
        rows = int(a.row_chunk)
        if rows < 1:
            raise HoutError(f"--row-chunk {a.row_chunk}: a number >= 1, 'auto' or 'off'")
    rows = min(rows, n_rows)
    cdir = _resolve_chunk_dir(
        a, est_chunk_bytes=int(rows * per_row), n_gpus=mem_div,
        shm_root=shm_root, free_bytes_fn=shm_free_bytes_fn, avail_ram_fn=mem_fn,
    )
    if (
        a.row_chunk == "auto"
        and a.chunk_mem_gib is None
        and a.chunk_dir is None
        and rows < n_rows
    ):
        n_chunks_shm = -(-n_rows // max(1, rows))
        wk = Path(a.work) if getattr(a, "work", None) is not None else Path(a.out) / "work"
        low_disk_flag = bool(getattr(a, "low_disk", False)) or (
            os.environ.get("FITQ_LOW_DISK", "").strip().lower() in ("1", "true", "yes")
        )
        disk_budget = auto_disk_chunk_budget_bytes(
            wk, mem_div, low_disk=low_disk_flag, disk_free_bytes_fn=disk_free_bytes_fn,
        )
        if (cdir is None and disk_budget > budget) or (n_chunks_shm >= 8 and disk_budget >= 2 * budget):
            new_rows = min(n_rows, max(rows, int(disk_budget // per_row)))
            if new_rows > rows:
                rows = new_rows
                cdir = _resolve_chunk_dir(
                    a, est_chunk_bytes=int(rows * per_row), n_gpus=mem_div,
                    shm_root=shm_root, free_bytes_fn=shm_free_bytes_fn, avail_ram_fn=mem_fn,
                )
    log(f"hout: row chunks of {rows} of {n_rows} rows ({-(-n_rows // rows)} chunks), {rows * per_row / 2 ** 30:.1f} GiB "
        f"of work files per chunk in {cdir or 'the work dir'}")
    return rows, cdir


def sampled_grad_blocks(GRAD_BLOCK, logits: torch.Tensor, gen_seed: int, scale: torch.Tensor | None = None,
                 valid_mask: torch.Tensor | None = None):
    """dL/dlogits = softmax - onehot of sampled labels (blocked over GRAD_BLOCK tokens, optionally scaled/masked per token)."""
    with torch.no_grad():
        T, dev = logits.shape[0], logits.device
        if valid_mask is not None:
            vm = valid_mask.reshape(-1).to(device=dev, dtype=torch.bool)
            if vm.numel() != T:
                raise HoutError(f"sampled_grad: valid_mask length {vm.numel()} != logits length {T}")
            active = torch.nonzero(vm, as_tuple=False).squeeze(-1)
            T = active.numel()
            out_g = torch.zeros_like(logits)
            if not T:
                return out_g, 0.0
            if scale is not None:
                scale = scale.to(dev).index_select(0, active)
        else:
            active = None
            out_g = torch.empty_like(logits)
        gen = torch.Generator(device=dev).manual_seed(gen_seed)
        ce_parts: list[torch.Tensor] = []
        for b0 in range(0, T, GRAD_BLOCK):
            b1 = min(T, b0 + GRAD_BLOCK)
            rows = logits[b0:b1] if active is None else logits.index_select(0, active[b0:b1])
            probs = torch.softmax(rows.float(), dim=-1)
            del rows
            y = torch.multinomial(probs, 1, generator=gen)[:, 0]
            ar = torch.arange(probs.shape[0], device=dev)
            ce_parts.append(torch.log(probs[ar, y].clamp_min(1e-30)).sum())
            probs[ar, y] -= 1.0
            blk = probs.to(logits.dtype)
            if scale is not None:
                blk = (blk.float() * scale[b0:b1].to(dev)[:, None]).to(blk.dtype)
            if active is None:
                out_g[b0:b1] = blk
            else:
                out_g.index_copy_(0, active[b0:b1], blk)
            del probs, blk
        ce = sum(-float(v) for v in torch.stack(ce_parts).cpu().tolist()) if ce_parts else 0.0
        return out_g, ce

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""One decoder layer's capture split over several processes (`convert --capture-shards K`; OFF by
default = the serial capture, unchanged). The capture's results are sums and sequences over the text rows, so the rows
can be cut: the base rows and the coverage-pool rows are each split into K consecutive runs of WHOLE batches of the
serial pass (slice j = base rows plan.base[j] + pool rows plan.pool[j]); any process of the run (the lead, its
--worker processes) claims a slice, forwards the same layer over exactly the serial pass's batches of those rows with
HessianHooks and ExpertRecorder, writes its output rows at their places in the next stream parity and saves a partial
(<transient>/capshard/L###/s###.pt, atomic). The lead merges the K partials in slice order:
- input statistics: the slices' fp64 sums of the per-batch fp32 Gram matrices added in slice order, then divided as
  HessianHooks.result() does (on the same device). The serial pass adds the same per-batch terms in one running fp64
  sum: the two differ only by the order of fp64 additions (bounded by ~n_batches * 2^-53 relative to the sum of
  |terms|), i.e. at most an ulp of the fp32 result in rare entries; token counts and the leader map are equal.
- expert calls: base calls of slice 0, 1, ..., then pool calls in the same order: the serial order.
- coverage top-up (ExpertRecorder.stop_at): the serial recorder takes a pool call while some expert has fewer than
  stop_at routed tokens counting the base and the pool calls taken before it; once that fails it fails for every later
  call (counts only grow), so the serial pool calls are a PREFIX of the pool calls in row order. A slice cannot know
  the other slices' counts; its recorder (the same ExpertRecorder, stop_at set after its own base rows) stops on its
  own base + pool counts, a lower bound of the serial counts at every one of its calls, so it records a superset of
  the serial prefix within its rows. merge_routing replays the serial rule over the slices' per-call counts in row
  order and keeps exactly the serial prefix (hard error if a slice stopped before it: impossible by the bound).
- coverage counts / record: n_base = sum of every base call's counts, counts = n_base + the kept pool calls' counts,
  ntok likewise: integer sums, equal to the serial ones.
- output stream rows: each slice writes its own rows (streamio rows=(r0, r1)); the batches are the serial ones.
Resume: the plan (plan.json, the run's signature, parity, K, slices, the recording switches) is written once per layer
step; a lead restarted inside the step reuses the partials of the same plan (their output rows are written: a partial
is saved only after its writer closed) and redoes the rest; a slice whose claimer died is taken over (claims as the
card workers' expert chunks, convert.claim_file). The merge reads only the partials: run twice, the same result.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import threading
import time
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import torch

FORMAT = "fitq.capshard/1"
COMP_FORMAT = "fitq.compshard/1"
ACCUM_STATE_FILE = "accum_state.json"
POOL_WAVE_BATCHES = 3   # mini-wave pool count publication (~15 rows <= 16 rows at calib_bs=5)
_XSLICE_EXACT_LOCAL = threading.local()
_XSLICE_LB_LOCAL = threading.local()
_CAPSHARD_LOOPED_LOCAL = threading.local()
_ETAP_BASE_LOC_FILE = "etap_base.loc"


def is_current_slice_looped() -> bool:
    return bool(getattr(_CAPSHARD_LOOPED_LOCAL, "value", False))


class AccumState(str, Enum):
    ACTIVE = "active"
    CORRUPT = "corrupt"
    FINALIZED = "finalized"


class AccumCorruptError(RuntimeError):
    """Raised when a shared in-place Gram accumulator was left dirty by a crashed reducer."""


def read_accum_state(d: Path) -> AccumState:
    """Explicit state of a capture-shard directory's shared Gram accumulator."""
    d = Path(d)
    if (d / ".accum.corrupt").exists():
        return AccumState.CORRUPT
    p = d / ACCUM_STATE_FILE
    if not p.exists():
        return AccumState.ACTIVE
    try:
        raw = json.loads(p.read_text()).get("state", "active")
        return AccumState(raw)
    except (OSError, ValueError, KeyError):
        return AccumState.CORRUPT


def write_accum_state(d: Path, state: AccumState, reason: str = "") -> None:
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    p = d / ACCUM_STATE_FILE
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"state": state.value, "pid": os.getpid(), "reason": reason}, sort_keys=True))
    os.replace(tmp, p)


def mark_accum_corrupt(d: Path, reason: str = "") -> None:
    """Atomically mark a capture-shard accumulator CORRUPT so lead/workers reset to a new epoch."""
    try:
        write_accum_state(d, AccumState.CORRUPT, reason=reason)
    except OSError:
        pass


def slices(n: int, bs: int, k: int) -> list:
    """rows [0, n) cut into k runs of whole batches of bs rows (the serial pass's batches: every run starts at a
    multiple of bs, the last run ends at n); [[r0, r1], ...], empty runs possible when k exceeds the batches"""
    nb = -(-n // bs)
    cut = [min(n, (j * nb // k) * bs) for j in range(k + 1)]
    return [[cut[j], cut[j + 1]] for j in range(k)]


def make_plan(l: int, parity: int, k: int, bs: int, n_base: int, n_pool: int, stats: bool, inputs: bool,
              spill: bool, stop_at: int | None, sig: str, *, up: bool = False, app: int | None = None,
              epoch: int = 0, n_long: int = 0, long_bs: int = 1, last_pool_layer: bool = False,
              reclaim_input: bool = False, ad_cap: int = 0) -> dict:
    plan = {"format": FORMAT, "layer": l, "parity": parity, "k": k, "calib_bs": bs, "base": slices(n_base, bs, k),
            "pool": slices(n_pool, bs, k), "stats": stats, "inputs": inputs, "spill": spill, "stop_at": stop_at,
            "sig": sig, "epoch": int(epoch)}
    if int(n_long) > 0:
        eff_lbs = max(1, int(long_bs))
        plan["long"] = slices(int(n_long), eff_lbs, k)
        plan["long_bs"] = eff_lbs
    if up:
        plan["up"] = True
    if app is not None:
        plan["app"] = int(app)
    if last_pool_layer:
        plan["last_pool_layer"] = True
    if reclaim_input:
        plan["reclaim_input"] = True
    if int(ad_cap) > 0:
        plan["ad_cap"] = int(ad_cap)
    return plan


def make_comp_plan(l: int, parity: int, k: int, bs: int, n_rows: int, in_todo: bool, sig: str) -> dict:
    return {"format": COMP_FORMAT, "layer": l, "parity": parity, "k": k, "calib_bs": bs,
            "rows": slices(n_rows, bs, k), "in_todo": bool(in_todo), "sig": sig}


def comp_dir(root: Path, l: int) -> Path:
    return Path(root) / f"L{l:03d}.comp"


def comp_done_path(d: Path, j: int) -> Path:
    return Path(d) / f"s{j:03d}.done"


def save_comp_done(d: Path, j: int, info: dict) -> None:
    p = comp_done_path(d, j)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, sort_keys=True))
    os.replace(tmp, p)


def _shm_accum_dir(d: Path, plan: dict, est_bytes: int, *, shm_root: Path = Path("/dev/shm")) -> Path:
    """Choose shared-memory (/dev/shm) directory for the single in-place fp64 Gram accumulator when it fits
    safely inside ``/dev/shm``, cgroup memory limits, host RAM, and unified-memory guards; else ``d / 'accum'``."""
    from fitq.convert.runtime.stream_budget import can_use_shm_for_bytes

    shm = Path(shm_root)
    if shm.is_dir() and can_use_shm_for_bytes(max(1, int(est_bytes)), shm_root=shm, shm_headroom_bytes=4 << 30):
        from fitq.convert.runtime.ux import make_fitq_shm_dir

        tag = f"{plan['sig'][:8]}_L{plan['layer']:03d}_{plan_id(plan)[:8]}"
        return make_fitq_shm_dir("capshard", tag, shm_root=shm)
    return Path(d) / "accum"


def _accum_loc_path(d: Path) -> Path:
    return Path(d) / "accum.loc"


def _etap_base_loc_path(d: Path) -> Path:
    return Path(d) / _ETAP_BASE_LOC_FILE


_REDUCE_CHUNK_ELEMS = 32 * 1024 * 1024   # 256 MiB fp64 streaming buffer (pinned on CUDA)


def _mmap_f64(path: Path, shape: tuple[int, ...], create_zero: bool) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    nbytes = n * 8
    path.parent.mkdir(parents=True, exist_ok=True)
    if create_zero or not path.exists() or path.stat().st_size != nbytes:
        with open(path, "wb") as f:
            f.truncate(nbytes)
    t = torch.from_file(str(path), shared=True, size=n, dtype=torch.float64).view(*shape)
    if create_zero:
        t.zero_()
    return t


def _layout(path, meta, shape, *, write=None):
    """Legacy accumulators are full. New bins are described under the matrix lock."""
    if "matrix_storage" not in meta:
        return False
    side = path.with_suffix(".layout.json")
    desc = dict(plan=meta["plan"], tag=path.stem, shape=list(shape), dtype="float64")
    if meta["matrix_storage"] != "per-tag-v1":
        raise AccumCorruptError(f"{path}: unknown matrix storage")
    if write is not None:
        tmp = side.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(desc, layout="upper-v1" if write else "full-v1")))
        os.replace(tmp, side)
        return write
    try:
        saved = json.loads(side.read_text())
        layout = saved.pop("layout")
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
        raise AccumCorruptError(f"{path}: missing or invalid layout") from exc
    if saved != desc or layout not in ("upper-v1", "full-v1"):
        raise AccumCorruptError(f"{path}: inconsistent layout")
    if layout == "upper-v1" and (path.stem.startswith("C_") or len(shape) != 2 or shape[0] != shape[1]):
        raise AccumCorruptError(f"{path}: invalid triangular layout")
    return layout == "upper-v1"


def _open_bin(path, shape):
    if not path.is_file() or path.stat().st_size != 8 * math.prod(shape):
        raise AccumCorruptError(f"{path}: missing or truncated accumulator")
    return _mmap_f64(path, shape, create_zero=False)


def _read_bin(path, meta, shape, dev):
    if _layout(path, meta, shape):
        from fitq.convert.hout_fast import unpack_sym_triu_fast
        n = shape[0]
        return unpack_sym_triu_fast(_open_bin(path, (n * (n + 1) // 2,)), n, device=dev)
    return _open_bin(path, shape).to(dev)


def _is_symmetric(x):
    if x.dtype != torch.float64 or x.ndim != 2 or x.shape[0] != x.shape[1]:
        return False
    bits = x.view(torch.int64)
    # Bound boolean scratch, including for very wide projection matrices.
    return all(torch.equal(bits[i:i+256], bits.T[i:i+256]) for i in range(0, len(x), 256))


def _pieces(x, packed):
    if not packed:
        yield from x.reshape(-1).split(_REDUCE_CHUNK_ELEMS)
        return
    # Bound the index and gather allocations independently of the full square.
    n = len(x)
    rows = max(1, min(1 << 20, _REDUCE_CHUNK_ELEMS) // n)
    for i in range(0, n, rows):
        r, c = torch.triu_indices(min(rows, n-i), n, offset=i, device=x.device)
        yield x[i:i+rows][r, c]


def _reduce_bin(path, meta, x, shape, first, scratch):
    if tuple(x.shape) != shape:
        raise AccumCorruptError(f"{path}: unexpected matrix shape")
    packed = False if first else _layout(path, meta, shape)
    if "matrix_storage" in meta and not path.stem.startswith("C_") and (first or packed):
        symmetric = _is_symmetric(x)
        if packed and not symmetric:
            # The dirty marker covers both the bin replacement and its layout.
            prior = _read_bin(path, meta, shape, "cpu")
            tmp = path.with_suffix(".expand")
            _mmap_f64(tmp, shape, create_zero=False).copy_(prior)
            del prior
            os.replace(tmp, path)
            _layout(path, meta, shape, write=False)
        packed = symmetric
    if first:
        _layout(path, meta, shape, write=packed)
    count = len(x) * (len(x) + 1) // 2 if packed else x.numel()
    dest = (_mmap_f64(path, (count,), create_zero=False) if first else _open_bin(path, (count,)))
    off = 0
    for piece in _pieces(x.detach(), packed):
        size = piece.numel()
        if piece.device.type != "cpu" or piece.dtype != torch.float64:
            piece = scratch[:size].copy_(piece)
        target = dest[off:off+size]
        if first:
            target.copy_(piece)
        else:
            target.add_(piece)
        off += size
    if off != count:
        raise AccumCorruptError(f"{path}: incomplete matrix reduction")


def reduce_slice_stats(d: Path, plan: dict, j: int, hooks, utap=None) -> Path | None:
    """Reduce slice `j`'s fp64 Gram sums (`hooks.H` and optional `utap.C` / `utap.N`) IN-PLACE into a single
    shared accumulator (preferring `/dev/shm`, falling back to `d / 'accum'`) using per-matrix locks and a
    256 MiB pinned streaming buffer so all K workers reduce different matrices in parallel without page-fault
    thrashing or a global lock bottleneck.

    Peak storage is 1x per layer (~15.3 GB on 33B) instead of Kx (~92 GB). Dirty sentinels are checked ONLY
    while holding the corresponding `flock(LOCK_EX)` (auto-released by the OS on worker crash), guaranteeing
    zero false positives while another worker is actively reducing and fail-closed detection if a worker crashes.
    Frees GPU sum tensors as it goes. Returns the accumulator directory path (or None if the slice had no base tokens)."""
    import fcntl

    if hooks is None or not hooks.n:
        return None
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    pid_hash = plan_id(plan)
    est_bytes = sum(v.numel() * 8 for v in hooks.H.values())
    if utap is not None:
        est_bytes += sum(v.numel() * 8 for v in utap.C.values())
        est_bytes += sum(v.numel() * 8 for v in utap.N.values())

    # 1. Fast metadata init/check under .meta.lock (< 1 ms)
    with open(d / ".meta.lock", "a") as mlk:
        fcntl.flock(mlk, fcntl.LOCK_EX)
        try:
            if read_accum_state(d) != AccumState.ACTIVE:
                raise AccumCorruptError(f"{d}: shared Gram accumulator is {read_accum_state(d).value} (not active)")
            loc_p = _accum_loc_path(d)
            if loc_p.exists():
                adir = Path(loc_p.read_text().strip())
                if adir.is_dir() and adir.name.startswith("fitq-"):
                    from fitq.convert.runtime.ux import register_shm_owner

                    register_shm_owner(adir, kind="capshard")
            else:
                adir = _shm_accum_dir(d, plan, est_bytes)
                adir.mkdir(parents=True, exist_ok=True)
                if adir.name.startswith("fitq-"):
                    from fitq.convert.runtime.ux import register_shm_owner

                    register_shm_owner(adir, kind="capshard")
                ltmp = loc_p.with_name(f"{loc_p.name}.{os.getpid()}.tmp")
                try:
                    ltmp.write_text(str(adir))
                    os.replace(ltmp, loc_p)
                except BaseException:
                    ltmp.unlink(missing_ok=True)
                    raise

            meta_p = adir / "meta.json"
            if meta_p.exists():
                meta = json.loads(meta_p.read_text())
                if meta.get("plan") != pid_hash:
                    raise AccumCorruptError(f"{adir}: accumulator plan mismatch")
                if j in meta["slices"]:
                    return adir
                if list(hooks.leader.items()) != list(meta["leader"].items()) or list(hooks.H) != list(meta["keys"]):
                    raise RuntimeError(f"capture slice {j}: leader map / statistics keys differ from first slice")
                if meta["has_up"] and (utap is None or list(utap.C.keys()) != list(meta["up_keys"])):
                    raise RuntimeError(f"capture slice {j}: upstream keys differ from first slice")
            else:
                meta = {
                    "format": FORMAT,
                    "plan": pid_hash,
                    "keys": list(hooks.H.keys()),
                    "matrix_storage": "per-tag-v1",
                    "shapes": {k: list(v.shape) for k, v in hooks.H.items()},
                    "leader": dict(hooks.leader),
                    "n": {k: 0 for k in hooks.H},
                    "n_tok": 0,
                    "has_up": bool(utap is not None and utap.C),
                    "up_keys": list(utap.C.keys()) if (utap is not None and utap.C) else [],
                    "up_shapes": {k: list(v.shape) for k, v in utap.C.items()} if (utap is not None and utap.C) else {},
                    "up_n": {k: 0 for k in utap.C} if (utap is not None and utap.C) else {},
                    "slices": [],
                }
                mtmp = meta_p.with_name(f"meta.json.{os.getpid()}.tmp")
                mtmp.write_text(json.dumps(meta))
                os.replace(mtmp, meta_p)
        finally:
            fcntl.flock(mlk, fcntl.LOCK_UN)

    # 2. Per-matrix parallel streaming reduction with 1 reusable 256 MiB pinned buffer, staggered across slices
    owners = {"H": hooks.H}
    if meta["has_up"] and utap is not None:
        owners.update(C=utap.C, N=utap.N)
    items = [(f"H_{i:04d}", "H", k) for i, k in enumerate(meta["keys"])]
    if "C" in owners:
        items.extend((f"{kind}_{i:04d}", kind, k)
                     for i, k in enumerate(meta["up_keys"]) for kind in ("C", "N"))
    items.sort(key=lambda item: owners[item[1]][item[2]].numel(), reverse=True)
    rot = int(j) % max(1, len(items))
    stage = [(v.numel(), v.is_cuda) for owner in owners.values() for v in owner.values()
             if v.device.type != "cpu" or v.dtype != torch.float64]
    scratch = None
    if stage:
        scratch = torch.empty(min(max(stage)[0], _REDUCE_CHUNK_ELEMS), dtype=torch.float64,
                              pin_memory=any(cuda for _, cuda in stage))

    for tag, kind, key in items[rot:] + items[:rot]:
        with open(adir / f"{tag}.lock", "a") as tlk:
            fcntl.flock(tlk, fcntl.LOCK_EX)
            try:
                tdirty = adir / f"{tag}.dirty"
                if tdirty.exists():
                    raise AccumCorruptError(f"{adir}/{tag}: matrix accumulator left dirty by a crashed worker")
                sl_p = adir / f"{tag}.slices.json"
                done_s = json.loads(sl_p.read_text()) if sl_p.exists() else []
                if int(j) not in done_s:
                    first_mat = len(done_s) == 0
                    tdirty.write_text(f"{os.getpid()}\n")
                    shape = tuple(meta["shapes" if kind == "H" else "up_shapes"][key])
                    _reduce_bin(adir / f"{tag}.bin", meta, owners[kind][key], shape, first_mat, scratch)
                    done_s.append(int(j))
                    stmp = sl_p.with_name(f"{sl_p.name}.{os.getpid()}.tmp")
                    stmp.write_text(json.dumps(done_s))
                    os.replace(stmp, sl_p)
                    tdirty.unlink(missing_ok=True)
            finally:
                fcntl.flock(tlk, fcntl.LOCK_UN)
        owners[kind][key] = None
    del scratch

    # 3. Record token counts & slice completion under .meta.lock (< 1 ms)
    with open(d / ".meta.lock", "a") as mlk:
        fcntl.flock(mlk, fcntl.LOCK_EX)
        try:
            meta_p = adir / "meta.json"
            meta = json.loads(meta_p.read_text())
            if int(j) not in meta["slices"]:
                for k in meta["keys"]:
                    meta["n"][k] += int(hooks.n[k])
                meta["n_tok"] += int(hooks.total_tokens())
                if meta["has_up"] and utap is not None:
                    for k in meta["up_keys"]:
                        meta["up_n"][k] += int(utap.n[k])
                meta["slices"].append(int(j))
                mtmp = meta_p.with_name(f"meta.json.{os.getpid()}.tmp")
                mtmp.write_text(json.dumps(meta))
                os.replace(mtmp, meta_p)
            return adir
        finally:
            fcntl.flock(mlk, fcntl.LOCK_UN)


def cleanup_accum(d: Path) -> None:
    """Delete the shared Gram accumulator (whether in `/dev/shm` or under `d / 'accum'`) and its locator file."""
    d = Path(d)
    for loc_p in (_accum_loc_path(d), _etap_base_loc_path(d)):
        if loc_p.exists():
            try:
                adir = Path(loc_p.read_text().strip())
                if adir.name.startswith("fitq-"):
                    from fitq.convert.runtime.ux import unregister_shm_cleanup_path

                    unregister_shm_cleanup_path(adir)
                if adir.exists():
                    shutil.rmtree(adir, ignore_errors=True)
            except OSError:
                pass
            loc_p.unlink(missing_ok=True)
    shutil.rmtree(d / "accum", ignore_errors=True)
    shutil.rmtree(d / "etap_base", ignore_errors=True)
    (d / ".accum.corrupt").unlink(missing_ok=True)


def _read_norm_cpu(path: Path, meta: dict, shape: tuple[int, ...], denom: int, *, keep64: bool) -> torch.Tensor:
    """Normalize an fp64 shared accumulator bin on CPU (0-bit exact IEEE, zero PCIe H2D/D2H round-trip)."""
    d = float(max(1, int(denom)))
    if _layout(path, meta, shape):
        from fitq.convert.hout_fast import unpack_sym_triu_fast

        n = int(shape[0])
        raw = _open_bin(path, (n * (n + 1) // 2,))
        norm = (raw / d) if keep64 else (raw / d).float()
        return unpack_sym_triu_fast(norm, n, device="cpu")
    raw = _open_bin(path, shape)
    if keep64:
        return raw / d
    if len(shape) == 2 and int(shape[0]) > 1024:
        out = torch.empty(shape, dtype=torch.float32)
        rows = int(shape[0])
        for r0 in range(0, rows, 1024):
            r1 = min(rows, r0 + 1024)
            out[r0:r1].copy_((raw[r0:r1] / d).float())
        return out
    return (raw / d).float()


def finalize_accum(d: Path, plan: dict, dev, *, consume=True) -> dict | None:
    """Finalize the shared FP64 Grams. A concurrent merge defers cleanup until both results are ready."""
    d = Path(d)
    if read_accum_state(d) != AccumState.ACTIVE:
        raise AccumCorruptError(f"{d}: shared Gram accumulator is {read_accum_state(d).value}")
    loc_p = _accum_loc_path(d)
    if not loc_p.exists():
        return None
    adir = Path(loc_p.read_text().strip())
    meta_p = adir / "meta.json"
    if not meta_p.exists():
        raise AccumCorruptError(f"{adir}: missing meta.json in shared Gram accumulator")
    try:
        if any(adir.glob("*.dirty")):
            raise AccumCorruptError(f"{adir}: one or more matrix accumulators left dirty (crashed worker)")
        meta = json.loads(meta_p.read_text())
        if meta.get("plan") != plan_id(plan):
            raise AccumCorruptError(f"{adir}: accumulator plan mismatch")
        need_up_slices = {j for j, (r0, r1) in enumerate(plan["base"]) if r1 > r0}
        need_slices = set(need_up_slices)
        if plan.get("long"):
            need_slices |= {j for j, (r0, r1) in enumerate(plan["long"]) if r1 > r0}
        have_slices = set(meta["slices"])
        if need_slices != have_slices:
            raise AccumCorruptError(f"{adir}: expected slices {sorted(need_slices)}, reduced {sorted(have_slices)}")
        for idx in range(len(meta["keys"])):
            sl_p = adir / f"H_{idx:04d}.slices.json"
            if not sl_p.exists() or set(json.loads(sl_p.read_text())) != need_slices:
                raise AccumCorruptError(f"{adir}/H_{idx:04d}: incomplete slice set")
        if meta.get("has_up"):
            for idx in range(len(meta["up_keys"])):
                for pfx in ("C", "N"):
                    sl_p = adir / f"{pfx}_{idx:04d}.slices.json"
                    if not sl_p.exists() or set(json.loads(sl_p.read_text())) != need_up_slices:
                        raise AccumCorruptError(f"{adir}/{pfx}_{idx:04d}: incomplete slice set")
        from fitq.convert.syrk import is_gram_psd

        H_out = {}
        for idx, k in enumerate(meta["keys"]):
            bin_p = adir / f"H_{idx:04d}.bin"
            shape = tuple(meta["shapes"][k])
            denom = max(1, int(meta["n"][k]))
            h32_cpu = _read_norm_cpu(bin_p, meta, shape, denom, keep64=False)
            psd32 = is_gram_psd(h32_cpu.to(dev), 1e-3)
            if psd32:
                H_out[k] = h32_cpu
            else:
                h64_cpu = _read_norm_cpu(bin_p, meta, shape, denom, keep64=True)
                keep64_h = is_gram_psd(h64_cpu.to(dev), 1e-3)
                H_out[k] = h64_cpu if keep64_h else h32_cpu
                del h64_cpu
            del h32_cpu
            if consume:
                bin_p.unlink(missing_ok=True)
        res = {"H": H_out, "leader": meta["leader"], "n": meta["n"], "n_tok": int(meta["n_tok"])}
        if meta.get("has_up"):
            up_out = {}
            for idx, k in enumerate(meta["up_keys"]):
                c_p = adir / f"C_{idx:04d}.bin"
                n_p = adir / f"N_{idx:04d}.bin"
                # Normalize C, N by total H token count (base + long) so G0 = H + lam^2 N + lam(C + C^T)
                # stays mathematically PSD when long_context rows contribute to H without upstream tap.
                n_k = max(1, int(meta["up_n"][k]), int(meta["n"].get(k, 0)))
                keep64 = k in H_out and H_out[k].dtype == torch.float64
                up_shape = tuple(meta["up_shapes"][k])
                up_out[k] = {
                    "C": _read_norm_cpu(c_p, meta, up_shape, n_k, keep64=keep64),
                    "N": _read_norm_cpu(n_p, meta, up_shape, n_k, keep64=keep64),
                }
                if consume:
                    c_p.unlink(missing_ok=True)
                    n_p.unlink(missing_ok=True)
            res["up"] = up_out
        if consume:
            write_accum_state(d, AccumState.FINALIZED)
        return res
    except AccumCorruptError as e:
        mark_accum_corrupt(d, str(e))
        raise
    finally:
        if consume:
            cleanup_accum(d)


def plan_id(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def layer_dir(root: Path, l: int, app: int | None = None) -> Path:
    _CAPSHARD_LOOPED_LOCAL.value = app is not None
    return Path(root) / (f"L{l:03d}.a{int(app):03d}" if app is not None else f"L{l:03d}")


def part_path(d: Path, j: int) -> Path:
    return Path(d) / f"s{j:03d}.pt"


def base_counts_path(d: Path, j: int) -> Path:
    return Path(d) / f"s{j:03d}.base_counts.pt"


def pool_counts_path(d: Path, j: int) -> Path:
    return Path(d) / f"s{j:03d}.pool_counts.pt"


def pool_prog_path(d: Path, j: int) -> Path:
    return Path(d) / f"s{j:03d}.pool_prog.pt"


def save_slice_counts(path: Path, counts: torch.Tensor, *, early_stopped: bool = False, plan=None) -> None:
    """Atomically publish a slice's per-expert routed token counts (tiny ~2 KiB file) for cross-slice early-stop."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        torch.save({"plan": plan_id(plan) if plan else None, "counts": counts.detach().to(device="cpu", dtype=torch.long), "early_stopped": bool(early_stopped)}, tmp)
        os.replace(tmp, path)
    except OSError:
        pass


def cross_slice_pool_met(
    d: Path,
    k: int,
    j: int,
    own_base_counts: torch.Tensor,
    own_pool_counts: torch.Tensor,
    stop_at: int | None,
    *,
    cache: dict,
    wait_for_siblings: bool = True,
) -> bool:
    """True iff verified cross-slice lower-bound counts guarantee the serial recorder already met ``stop_at``.

    Serial order is all base+long calls (slices ``0..k-1``) followed by pool calls of slice ``0, 1, ..., j``.
    Therefore ``sum_{p in 0..k-1} base[p] + sum_{p < j} pool_recorded[p] + own_pool_counts`` is a strict
    mathematical lower bound on the serial counts before slice ``j``'s next pool call, and if any earlier
    slice ``p < j`` already proved ``early_stopped=True``, the serial rule is guaranteed met for all later calls.
    Also publishes mini-wave pool progress every ``POOL_WAVE_BATCHES`` batches (~15 rows) and sets
    ``_XSLICE_EXACT_LOCAL.value`` when all base counts and earlier slices' pool counts are exact.
    """
    if stop_at is None:
        _XSLICE_EXACT_LOCAL.value = True
        return True
    base_map: dict[int, torch.Tensor] = cache.setdefault("base", {})
    pool_map: dict[int, tuple[torch.Tensor, bool]] = cache.setdefault("pool", {})
    prog_map: dict[int, torch.Tensor] = cache.setdefault("pool_prog", {})
    base_map[j] = own_base_counts

    batch_no = int(cache.get("pool_batches", 0))
    cache["pool_batches"] = batch_no + 1
    if batch_no > 0 and (batch_no % POOL_WAVE_BATCHES == 0):
        save_slice_counts(pool_prog_path(d, j), own_pool_counts, early_stopped=False)

    def _scan_base() -> None:
        for p in range(k):
            if p in base_map:
                continue
            bp = base_counts_path(d, p)
            if bp.is_file():
                try:
                    obj = torch.load(bp, map_location="cpu", weights_only=False)
                    if isinstance(obj, dict) and isinstance(obj.get("counts"), torch.Tensor):
                        base_map[p] = obj["counts"].to(dtype=torch.long)
                except Exception:
                    pass

    def _cur_base_lb() -> torch.Tensor:
        lb_b = own_pool_counts.clone()
        for t in base_map.values():
            lb_b += t
        return lb_b

    _scan_base()
    # On pool batch 0 with k > 1, wait for actively running sibling slices ONLY when wait_for_siblings is True
    # (e.g. last_pool_layer where early-stopping skips the pool forward pass itself, or explicit env override).
    # On intermediate trunk layers (L0..L-2), every slice must run all pool forward batches anyway to advance
    # the pool stream, so blocking fast GPUs in sleep() wastes ~60-85 GPU-s/layer for negligible spill savings.
    raw_sync = os.environ.get("FITQ_BASE_COUNTS_SYNC_TIMEOUT", "").strip()
    try:
        env_timeout = float(raw_sync) if raw_sync else None
    except ValueError:
        env_timeout = None
    do_wait = (env_timeout is not None and env_timeout > 0) or (env_timeout is None and wait_for_siblings)
    if do_wait and batch_no == 0 and k > 1 and len(base_map) < k and d.is_dir():
        from fitq.convert.runtime.workers import claim_owner

        sync_timeout = float(env_timeout) if env_timeout is not None else 180.0
        t_wait = time.monotonic()
        while len(base_map) < k and (time.monotonic() - t_wait) < sync_timeout:
            if int(_cur_base_lb().min()) >= int(stop_at):
                break
            missing = [p for p in range(k) if p not in base_map]
            any_live_sibling = any(
                (d / f"s{p:03d}.claim").is_file() and claim_owner(d / f"s{p:03d}.claim") == "busy"
                for p in missing
            )
            if not any_live_sibling:
                break
            time.sleep(0.05)
            _scan_base()

    for p in range(j):
        if p in pool_map:
            if pool_map[p][1]:
                _XSLICE_EXACT_LOCAL.value = True
                return True
            continue
        pp = pool_counts_path(d, p)
        if pp.is_file():
            try:
                obj = torch.load(pp, map_location="cpu", weights_only=False)
                if isinstance(obj, dict) and isinstance(obj.get("counts"), torch.Tensor):
                    es = bool(obj.get("early_stopped", False))
                    pool_map[p] = (obj["counts"].to(dtype=torch.long), es)
                    prog_map.pop(p, None)
                    if es:
                        _XSLICE_EXACT_LOCAL.value = True
                        return True
            except Exception:
                pass
        else:
            pgp = pool_prog_path(d, p)
            if pgp.is_file():
                try:
                    obj = torch.load(pgp, map_location="cpu", weights_only=False)
                    if isinstance(obj, dict) and isinstance(obj.get("counts"), torch.Tensor):
                        prog_map[p] = obj["counts"].to(dtype=torch.long)
                except Exception:
                    pass

    all_base = (len(base_map) == k)
    prev_done = all(p in pool_map for p in range(j))
    _XSLICE_EXACT_LOCAL.value = bool(all_base and prev_done)

    lb = own_pool_counts.clone()
    for t in base_map.values():
        lb += t
    for p in range(j):
        if p in pool_map:
            lb += pool_map[p][0]
        elif p in prog_map:
            lb += prog_map[p]
    _XSLICE_LB_LOCAL.value = (d, int(j), lb.clone())
    return int(lb.min()) >= int(stop_at)


def read_plan(d: Path) -> dict | None:
    try:
        return json.loads((Path(d) / "plan.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _accum_healthy_for_resume(d: Path, plan: dict) -> bool:
    """True when `d` holds a clean, reusable ACTIVE accumulator (or no reduced partials yet)."""
    if read_accum_state(d) != AccumState.ACTIVE:
        return False
    if not plan.get("stats"):
        return True
    # Check if any existing partial already reduced into a shared accumulator
    reduced_slices: set[int] = set()
    for j in range(int(plan.get("k", 0))):
        pp = part_path(d, j)
        if not pp.exists():
            continue
        try:
            obj = torch.load(pp, map_location="cpu", weights_only=False)
        except Exception:
            return False
        if not isinstance(obj, dict) or obj.get("plan") != plan_id(plan) or obj.get("slice") != j:
            return False
        if obj.get("reduced"):
            reduced_slices.add(j)
    if not reduced_slices:
        if _etap_base_loc_path(d).exists():
            try:
                bdir = Path(_etap_base_loc_path(d).read_text().strip())
                if not bdir.is_dir() or any(bdir.glob("*.dirty")):
                    return False
            except OSError:
                return False
        return not _accum_loc_path(d).exists()
    if _etap_base_loc_path(d).exists():
        try:
            bdir = Path(_etap_base_loc_path(d).read_text().strip())
            if not bdir.is_dir() or any(bdir.glob("*.dirty")):
                return False
        except OSError:
            return False
    loc_p = _accum_loc_path(d)
    if not loc_p.exists():
        return False
    try:
        adir = Path(loc_p.read_text().strip())
        meta_p = adir / "meta.json"
        if not meta_p.exists() or any(adir.glob("*.dirty")):
            return False
        meta = json.loads(meta_p.read_text())
        if meta.get("plan") != plan_id(plan):
            return False
        if sorted(meta["slices"]) != sorted(reduced_slices) or not meta["keys"]:
            return False
        for prefix in (("H", "C", "N") if meta["has_up"] else ("H",)):
            field = "" if prefix == "H" else "up_"
            expected = sorted(j for j in reduced_slices if not field or plan["base"][j][1] > plan["base"][j][0])
            for idx, key in enumerate(meta[field+"keys"]):
                shape = meta[field+"shapes"][key]
                if not isinstance(shape, list) or len(shape) != 2 or any(type(v) != int or v <= 0 for v in shape):
                    return False
                path = adir / f"{prefix}_{idx:04d}.bin"
                slices_file = path.with_suffix(".slices.json")
                if "matrix_storage" in meta or slices_file.exists():
                    if sorted(json.loads(slices_file.read_text())) != expected:
                        return False
                count = shape[0]*(shape[0]+1)//2 if _layout(path, meta, shape) else math.prod(shape)
                if not path.is_file() or path.stat().st_size != count * 8:
                    return False
        return True
    except (AccumCorruptError, OSError, ValueError, TypeError, IndexError, KeyError, AttributeError):
        return False


def open_plan(d: Path, plan: dict) -> bool:
    """The lead's plan of a layer step in d: kept with its partials when d holds the same plan and a healthy ACTIVE
    accumulator (a resumed step: True), otherwise d is emptied and the plan written atomically (False)."""
    d = Path(d)
    if read_plan(d) == plan and _accum_healthy_for_resume(d, plan):
        return True
    cleanup_accum(d)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    write_accum_state(d, AccumState.ACTIVE)
    tmp = d / f"plan.json.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(plan, sort_keys=True))
        os.replace(tmp, d / "plan.json")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return False


def save_partial(d: Path, j: int, obj: dict) -> None:
    p = part_path(d, j)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_partials(d: Path, plan: dict, hsum: "HessianSum | None" = None) -> list:
    """the K partials of the plan, slice order; a partial of another plan is a hard error. hsum: each partial's
    statistics sums are added to it as it is read and dropped from the returned partial (read through a memory map:
    the sums of one slice are never copied whole into this process; Flash-Next: 3.9 GB per slice)"""
    pid, parts = plan_id(plan), []
    for j in range(plan["k"]):
        p = torch.load(part_path(d, j), map_location="cpu", weights_only=False, mmap=True)
        if p.get("format") != FORMAT or p.get("plan") != pid or p.get("slice") != j:
            raise RuntimeError(f"{part_path(d, j)}: a partial of another plan than {d}/plan.json")
        if hsum is not None:
            hsum.add(p)
            p["H"] = None
        parts.append(p)
    return parts


def spill_dirs_used(d: Path, plan: dict) -> set:
    """the spill directory names (under the capture directory) of the saved partials of this plan"""
    pid, used = plan_id(plan), set()
    for j in range(plan["k"]):
        p = part_path(d, j)
        if p.exists():
            obj = torch.load(p, map_location="cpu", weights_only=False)
            if obj.get("plan") == pid and obj.get("calls") is not None and "dir" in obj["calls"]:
                used.add(obj["calls"]["dir"])
    return used


def _base_counts_lower_bound(d: Path | None, plan: dict | None, j: int | None, own_base_n: torch.Tensor) -> torch.Tensor:
    """Strict componentwise lower bound on total base counts across slices ``0..k-1``."""
    lb = own_base_n.detach().to(device="cpu", dtype=torch.long).clone()
    if d is None or plan is None or j is None:
        return lb
    k = int(plan.get("k", 1))
    pid = plan_id(plan)
    for p in range(k):
        if p == int(j):
            continue
        bp = base_counts_path(Path(d), p)
        if not bp.is_file():
            continue
        try:
            obj = torch.load(bp, map_location="cpu", weights_only=False)
            if isinstance(obj, dict) and obj.get("plan") in (None, pid) and isinstance(obj.get("counts"), torch.Tensor):
                cnt = obj["counts"].to(dtype=torch.long)
                if cnt.shape == lb.shape:
                    lb += cnt
        except Exception:
            pass
    return lb


def reduce_online_base_gram(
    d: Path,
    plan: dict,
    j: int,
    on,
    spill_dir: Path | None = None,
    *,
    n_stripes: int | None = None,
) -> dict:
    """Reduce slice ``j``'s online FP64 expert base Grams IN-PLACE into one shared striped mmap.

    Uses matrix-aligned deterministic stripes with per-stripe POSIX ``flock`` + ``.dirty`` crash sentinels,
    staggered across slices ``j`` so all K GPUs reduce disjoint stripes simultaneously with zero lock
    contention and 1x (not Kx) ``/dev/shm`` footprint.
    """
    import fcntl
    from fitq.convert.expert_tap_fast import (
        _ETAP_SHM_LOC_NAME,
        _mmap_triu_bin,
        _triu_layout,
        _triu_stripe_plan,
        open_etap_triu_bin,
    )

    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    pid_hash = plan_id(plan)
    E, D, I = int(on.E), int(on.D), int(on.I)
    _, _, tot_elems = _triu_layout(E, D, I)
    k_slices = max(1, int(plan.get("k", 1)))
    eff_stripes = max(1, min(16, max(8, k_slices * 2))) if n_stripes is None else max(1, int(n_stripes))
    stripe_plan = _triu_stripe_plan(E, D, I, eff_stripes)
    n_st = len(stripe_plan)
    on.flush()

    # 1. Fast metadata/file init under .etap_base.lock
    with open(d / ".etap_base.lock", "a") as mlk:
        fcntl.flock(mlk, fcntl.LOCK_EX)
        try:
            if read_accum_state(d) != AccumState.ACTIVE:
                raise AccumCorruptError(f"{d}: shared Gram accumulator is {read_accum_state(d).value} (not active)")
            loc_p = _etap_base_loc_path(d)
            if loc_p.exists():
                bdir = Path(loc_p.read_text().strip())
                in_shm = bdir.name.startswith("fitq-")
                if in_shm and bdir.is_dir():
                    from fitq.convert.runtime.ux import register_shm_owner

                    register_shm_owner(bdir, kind="etap")
                bp = bdir / "etap_base.bin"
            else:
                tag = f"baseacc_{plan['sig'][:8]}_L{plan['layer']:03d}_{pid_hash[:8]}"
                fallback_dir = d / "etap_base"
                bdir, bp, in_shm, mm_init = open_etap_triu_bin(fallback_dir, "etap_base.bin", tot_elems, torch.float64, tag)
                del mm_init
                ltmp = loc_p.with_name(f"{loc_p.name}.{os.getpid()}.tmp")
                try:
                    ltmp.write_text(str(bdir))
                    os.replace(ltmp, loc_p)
                except BaseException:
                    ltmp.unlink(missing_ok=True)
                    raise
                if in_shm and spill_dir is not None:
                    spill_dir.mkdir(parents=True, exist_ok=True)
                    (spill_dir / f"baseacc.{_ETAP_SHM_LOC_NAME}").write_text(str(bdir), encoding="utf-8")

            meta_p = bdir / "meta.json"
            if meta_p.exists():
                meta = json.loads(meta_p.read_text())
                if (
                    meta.get("plan") != pid_hash
                    or int(meta.get("E", -1)) != E
                    or int(meta.get("D", -1)) != D
                    or int(meta.get("I", -1)) != I
                ):
                    raise AccumCorruptError(f"{bdir}: shared base_gram accumulator plan/shape mismatch")
                req_st = int(meta.get("req_stripes", meta["n_stripes"]))
                stripe_plan = _triu_stripe_plan(E, D, I, req_st)
                n_st = len(stripe_plan)
                if n_st != int(meta["n_stripes"]):
                    raise AccumCorruptError(
                        f"{bdir}: shared base_gram stripe count mismatch ({n_st} != {meta['n_stripes']})"
                    )
                already_done = int(j) in meta["slices"]
            else:
                meta = {
                    "format": FORMAT,
                    "plan": pid_hash,
                    "E": E,
                    "D": D,
                    "I": I,
                    "dtype": "float64",
                    "req_stripes": int(eff_stripes),
                    "n_stripes": n_st,
                    "slices": [],
                }
                mtmp = meta_p.with_name(f"meta.json.{os.getpid()}.tmp")
                mtmp.write_text(json.dumps(meta))
                os.replace(mtmp, meta_p)
                already_done = False
        finally:
            fcntl.flock(mlk, fcntl.LOCK_UN)

    # 2. Staggered parallel per-stripe FP64 in-place reduction
    if not already_done and n_st > 0:
        mm = _mmap_triu_bin(bp, tot_elems, torch.float64, shared=True, create_zero=False)
        try:
            rot = (int(j) * n_st) // k_slices
            order = list(range(rot, n_st)) + list(range(0, rot))
            for si in order:
                s0, s1, items = stripe_plan[si]
                with open(bdir / f"stripe_{si:03d}.lock", "a") as slk:
                    fcntl.flock(slk, fcntl.LOCK_EX)
                    try:
                        sdirty = bdir / f"stripe_{si:03d}.dirty"
                        if sdirty.exists():
                            raise AccumCorruptError(f"{bdir}/stripe_{si:03d}: base_gram stripe left dirty by crashed worker")
                        sl_p = bdir / f"stripe_{si:03d}.slices.json"
                        done_s = json.loads(sl_p.read_text()) if sl_p.exists() else []
                        if int(j) not in done_s:
                            sdirty.write_text(f"{os.getpid()}\n")
                            on.pack_stripe_to_host(mm[s0:s1], items, add_inplace=(len(done_s) > 0))
                            done_s.append(int(j))
                            stmp = sl_p.with_name(f"{sl_p.name}.{os.getpid()}.tmp")
                            stmp.write_text(json.dumps(done_s))
                            os.replace(stmp, sl_p)
                            sdirty.unlink(missing_ok=True)
                    finally:
                        fcntl.flock(slk, fcntl.LOCK_UN)
        finally:
            del mm

        with open(d / ".etap_base.lock", "a") as mlk:
            fcntl.flock(mlk, fcntl.LOCK_EX)
            try:
                meta_p = bdir / "meta.json"
                meta = json.loads(meta_p.read_text())
                if int(j) not in meta["slices"]:
                    meta["slices"].append(int(j))
                    mtmp = meta_p.with_name(f"meta.json.{os.getpid()}.tmp")
                    mtmp.write_text(json.dumps(meta))
                    os.replace(mtmp, meta_p)
            finally:
                fcntl.flock(mlk, fcntl.LOCK_UN)

    out_meta = {
        "bin": str(bp),
        "E": E,
        "D": D,
        "I": I,
        "dtype": "float64",
        "N": int(on.N),
        "Wsum": on.Wsum,
        "gsum": on.gsum.detach().cpu().clone(),
        "n": on.n.detach().cpu().clone(),
        "shared_accum": True,
        "accum_dir": str(bdir),
        "n_stripes": n_st,
        "slice": int(j),
        "in_shm": bool(in_shm),
    }
    if in_shm:
        out_meta["shm_dir"] = str(bdir)
    if on.ad_cap > 0:
        out_meta["ad_tok"] = on.ad_tok.detach().cpu().clone()
        if on.ad_wsum is not None:
            out_meta["ad_wsum"] = on.ad_wsum.detach().cpu().clone()
    return out_meta


class CallLog:
    """A slice's per-batch record of its ExpertRecorder: before(): the recorder's own test, made before the batch's
    forward, whether it will take the batch's expert call; after(part): exactly that many calls were recorded (one
    expert call per layer forward, else a hard error) and the call's tokens kept; part = 'base' | 'pool'."""

    def __init__(self, recd, directory=None, plan=None, index=None):
        self.directory, self.plan, self.index = directory, plan, index
        self.replay = None
        self._checked_base = False
        self.recd = recd
        self.ntok = {"base": [], "pool": []}
        self.batches = {"base": 0, "pool": 0}
        self._pending_base_freeze = False
        self._exact_combined = False
        self._base_frozen = False
        self._online_base_meta: dict | None = None
        self._online_shm_dirs: list[Path] = []
        self._pool_spilled_flags: list[bool] = []
        if recd is not None and getattr(recd, "_online", None) is not None:
            recd._in_capshard = True
            recd._spill_this_call = False
            recd._spill_counts_lb = None
            recd._on_stop_at_cb = self._on_stop_at

    def check_replay(self):
        """A quota crossing before the second retained call forces the entire pool to replay."""
        if (self.replay or self._checked_base or not self._base_frozen or not self.plan or not self.plan["spill"]
                or not self.plan["stop_at"] or not self._online_base_meta):
            return
        from fitq.convert.runtime.atomic import atomic_write_json
        key = plan_id(self.plan)
        path = self.directory / "pool_replay.json"
        if not path.exists() and self.index == 0 and len(self.ntok["pool"]) >= 2:
            base = torch.zeros_like(self.recd.counts)
            for j in range(self.plan["k"]):
                file = base_counts_path(self.directory, j)
                if not file.exists():
                    return
                data = torch.load(file, map_location="cpu", weights_only=True)
                if data.get("plan") != key or data["counts"].shape != base.shape:
                    return
                base += data["counts"]
            self._checked_base = True
            first = self.recd.per_call[len(self.ntok["base"])]
            if _crossing(base, first, self.plan["stop_at"]):
                atomic_write_json(path, dict(plan=key, base=base.tolist(), first=first.tolist()))
        if path.exists():
            doc = json.loads(path.read_bytes())
            if doc.get("plan") == key and _crossing(torch.tensor(doc["base"]), torch.tensor(doc["first"]),
                                                    self.plan["stop_at"]):
                self.replay = doc
                self.recd._replay_pool = True

    def _write_online_gram(self, kind: str) -> dict | None:
        from fitq.convert.expert_tap_fast import _ETAP_SHM_LOC_NAME, _triu_layout, open_etap_triu_bin

        r = self.recd
        if r is None or r._online is None or (r._online.N == 0 and int(r._online.n.sum().item()) == 0):
            return None
        on = r._online
        if (
            kind == "base"
            and self.directory is not None
            and self.plan is not None
            and self.index is not None
            and int(self.plan.get("k", 1)) > 1
        ):
            meta = reduce_online_base_gram(self.directory, self.plan, int(self.index), on, spill_dir=r._online_spill)
            if meta.get("in_shm") and meta.get("shm_dir"):
                self._online_shm_dirs.append(Path(meta["shm_dir"]))
            return meta
        if kind == "pool" and self.plan is not None and self.plan.get("stop_at") is not None:
            stop_at = int(self.plan["stop_at"])
            own_base_n = (
                self._online_base_meta["n"]
                if (self._online_base_meta is not None and isinstance(self._online_base_meta.get("n"), torch.Tensor))
                else torch.zeros(on.E, dtype=torch.long)
            )
            lb = _base_counts_lower_bound(self.directory, self.plan, self.index, own_base_n)
            n_pool_cpu = on.n.detach().cpu().to(dtype=torch.long)
            sparse_ids = [e for e in range(on.E) if int(lb[e]) < stop_at and int(n_pool_cpu[e]) > 0]
            nd, ni, _ = _triu_layout(on.E, on.D, on.I)
            tot_sparse = len(sparse_ids) * (nd + ni)
            if tot_sparse > 0:
                tag = f"cap_pool_{os.getpid()}_{time.time_ns()}"
                store_dir, bp, in_shm, mm = open_etap_triu_bin(
                    r._online_spill, "pool_gram.bin", tot_sparse, torch.float32, tag
                )
            else:
                store_dir = Path(r._online_spill) if r._online_spill is not None else Path(self.directory or ".")
                bp = store_dir / f"pool_gram.{os.getpid()}.{time.time_ns()}.bin"
                in_shm = False
                mm = None
            meta = on.write_packed_sparse_bin(bp, sparse_ids, dtype=torch.float32, mm=mm)
            meta["in_shm"] = bool(in_shm)
            if in_shm:
                meta["shm_dir"] = str(store_dir)
                self._online_shm_dirs.append(store_dir)
                if r._online_spill is not None:
                    r._online_spill.mkdir(parents=True, exist_ok=True)
                    (r._online_spill / f"pool.{_ETAP_SHM_LOC_NAME}").write_text(str(store_dir), encoding="utf-8")
            return meta
        _, _, tot_elems = _triu_layout(on.E, on.D, on.I)
        tag = f"cap_{kind}_{os.getpid()}_{time.time_ns()}"
        # Pack per-slice Gram sums in FP32 (already accumulated in FP64 on GPU): 2x smaller shm & D2H,
        # summed in exact FP64 across slices during merge (< 1e-6 rel_err).
        store_dir, bp, in_shm, mm = open_etap_triu_bin(
            r._online_spill, f"{kind}_gram.bin", tot_elems, torch.float32, tag
        )
        meta = on.write_packed_bin(bp, dtype=torch.float32, mm=mm)
        meta["in_shm"] = bool(in_shm)
        if in_shm:
            meta["shm_dir"] = str(store_dir)
            self._online_shm_dirs.append(store_dir)
            if r._online_spill is not None:
                r._online_spill.mkdir(parents=True, exist_ok=True)
                (r._online_spill / f"{kind}.{_ETAP_SHM_LOC_NAME}").write_text(str(store_dir), encoding="utf-8")
        return meta

    def _on_stop_at(self, _stop_at) -> None:
        if self._base_frozen or self._exact_combined or self.recd is None or self.recd._online is None:
            return
        # Defer freezing base until pool batch 0's before(): if exact serial counts are already known
        # (always true for slice 0 once base_counts finish), base+pool stay in one GPU buffer (0 split!).
        self._pending_base_freeze = True

    def before(self) -> None:
        r = self.recd
        if r is not None:
            if getattr(r, "_online", None) is not None:
                if self._pending_base_freeze:
                    self._pending_base_freeze = False
                    # Always freeze base_gram before pool and spill pool calls so merge_online_grams can isolate
                    # MoE coverage top-up per call whenever any expert crosses stop_at mid-slice!
                    self._base_frozen = True
                    self._online_base_meta = self._write_online_gram("base")
                    r._online.reset_accum()
                    r._spill_this_call = True
                elif self._base_frozen:
                    r._spill_this_call = True
                else:
                    r._spill_this_call = False
                if r._spill_this_call:
                    lb_rec = getattr(_XSLICE_LB_LOCAL, "value", None)
                    if (
                        lb_rec is not None
                        and self.directory is not None
                        and self.index is not None
                        and lb_rec[0] == self.directory
                        and lb_rec[1] == int(self.index)
                    ):
                        r._spill_counts_lb = lb_rec[2]
                    else:
                        r._spill_counts_lb = None
                self.check_replay()
            self.takes = bool(r.on) and (r.stop_at is None or int(r.counts.min()) < r.stop_at)
            self.c0, self.n0 = len(r.per_call), r.ntok

    def after(self, part: str) -> None:
        r = self.recd
        self.batches[part] += 1
        if r is None:
            return
        got = len(r.per_call) - self.c0
        if got != int(self.takes):
            raise RuntimeError(f"capture slice: {got} recorded expert calls in one batch, {int(self.takes)} expected "
                               f"(one expert call per layer forward)")
        if got:
            self.ntok[part].append(r.ntok - self.n0)
            if part == "pool" and getattr(r, "_online", None) is not None:
                self._pool_spilled_flags.append(bool(r._spill_this_call))


def partial(plan: dict, j: int, hooks, recd, log: CallLog, spill: Path | None, *, reduced: bool = False, **extra) -> dict:
    """slice j's partial: the statistics hooks' fp64 sums (omitted when `reduced=True`, already accumulated into the
    shared in-place accumulator), token counts and leader map (host copies), the recorder's per-call counts and tokens
    split into base / pool, its calls (the shard entries of its spill directory, or the tensors, or online Gram metas)
    and the number of pool batches it forwarded"""
    from fitq.convert.expert_tap_fast import ONLINE_GRAM_FORMAT

    _CAPSHARD_LOOPED_LOCAL.value = False
    _XSLICE_LB_LOCAL.value = None
    kb = len(log.ntok["base"])
    pc = recd.per_call if recd is not None else []
    calls = None
    if recd is not None and plan["inputs"]:
        if getattr(recd, "_online", None) is not None:
            if not log._base_frozen:
                base_meta = log._write_online_gram("base")
                pool_meta = None
            else:
                base_meta = log._online_base_meta
                log.check_replay()
                pool_meta = None
                if not log.replay and (recd._online.N > 0 or int(recd._online.n.sum().item()) > 0):
                    pool_meta = log._write_online_gram("pool")
            recd._online.release_gpu()
            recd._online = None
            spilled_list = recd.calls.shards if spill is not None else list(recd.calls)
            si = 0
            pool_shards = []
            for was_spilled in log._pool_spilled_flags:
                if was_spilled:
                    pool_shards.append(spilled_list[si])
                    si += 1
                else:
                    pool_shards.append(None)
            calls = {
                "format": ONLINE_GRAM_FORMAT,
                "dir": Path(spill).name if spill is not None else None,
                "base_gram": base_meta,
                "pool_gram": pool_meta,
                "replay": log.replay,
                "base_includes_pool": bool(log._exact_combined),
                "pool_shards": pool_shards,
            }
        elif spill is not None:   # the merged index names them '<spill dir>/<file>'
            calls = {"dir": Path(spill).name, "base": recd.calls.shards[:kb], "pool": recd.calls.shards[kb:]}
        else:
            calls = {"base": recd.calls[:kb], "pool": recd.calls[kb:]}
    elif recd is not None and getattr(recd, "_online", None) is not None:
        recd._online.release_gpu()
        recd._online = None
    return dict({"format": FORMAT, "plan": plan_id(plan), "slice": j,
                 "reduced": bool(reduced),
                 "H": ({} if reduced or hooks is None else {k: v.cpu() for k, v in hooks.H.items()}),
                 "n": dict(hooks.n) if hooks is not None else {},
                 "n_tok": hooks.total_tokens() if hooks is not None else 0,
                 "leader": dict(hooks.leader) if hooks is not None else {},
                 "base_per_call": pc[:kb], "base_ntok": log.ntok["base"], "pool_per_call": pc[kb:],
                 "pool_ntok": log.ntok["pool"], "pool_calls": log.batches["pool"], "calls": calls}, **extra)


class HessianSum:
    """HessianHooks.result() of the whole pass from the slices' sums: add(partial) in slice order (fp64 additions),
    result(dev) = (v / n).float() on dev, as the serial pass divides its fp64 sums on its own device (a card divides by
    a scalar as a multiplication by its reciprocal, the CPU as a division)"""

    def __init__(self):
        self.H = self.n = self.leader = None
        self.n_tok = 0
        self.j = -1

    def add(self, p: dict) -> None:
        self.j += 1
        if not p["n"]:   # a slice without base rows (or a layer without statistics)
            return
        self.n_tok += int(p.get("n_tok") or max(p["n"].values(), default=0))
        if self.H is None:
            self.leader, self.n = dict(p["leader"]), dict(p["n"])
            self.H = {k: v.clone() for k, v in p["H"].items()}
            return
        if list(p["leader"].items()) != list(self.leader.items()) or list(p["H"]) != list(self.H):
            raise RuntimeError(f"capture slice {p.get('slice', self.j)}: leader map / statistics keys differ from the "
                               f"first slice's (statistics identity)")
        for k, v in p["H"].items():
            self.H[k] += v
            self.n[k] += p["n"][k]

    def result(self, dev) -> dict | None:
        if self.H is None:
            return None
        from fitq.convert.syrk import is_gram_psd

        out_H = {}
        for k, v in self.H.items():
            h64 = v.to(dev) / max(1, int(self.n[k]))
            h32 = h64.float()
            keep64_h = (not is_gram_psd(h32, 1e-3)) and is_gram_psd(h64, 1e-3)
            out_H[k] = (h64 if keep64_h else h32).cpu()
        return {"H": out_H, "leader": self.leader, "n": self.n, "n_tok": self.n_tok}


def merge_hessians(parts: list, dev) -> dict | None:
    """HessianSum over partials that still hold their sums"""
    s = HessianSum()
    for p in parts:
        s.add(p)
    return s.result(dev)


def merge_routing(parts: list, E: int, stop_at: int | None) -> SimpleNamespace:
    """The ExpertRecorder of the serial pass, rebuilt from the slices: per_call = the base calls' counts (row order),
    counts / ntok after the pool, stop_at; n_base / ntok_base after the base rows; keep[j] = slice j's pool calls the
    serial recorder takes (a prefix of the slice's recorded ones)."""
    base_pc = [t for p in parts for t in p["base_per_call"]]
    n_base = torch.zeros(E, dtype=torch.long)
    for t in base_pc:
        n_base += t
    ntok_base = sum(t for p in parts for t in p["base_ntok"])
    counts, ntok, keep, stopped = n_base.clone(), ntok_base, [], stop_at is None
    for j, p in enumerate(parts):
        pc, pt, kj = p["pool_per_call"], p["pool_ntok"], 0
        while not stopped:
            if int(counts.min()) >= stop_at:
                stopped = True
                break
            if kj == len(pc):
                if p["pool_calls"] > len(pc):
                    raise RuntimeError(f"capture slice {j}: stopped recording at its pool call {kj} of "
                                       f"{p['pool_calls']}, the serial recorder takes it (counts min "
                                       f"{int(counts.min())} < {stop_at})")
                break
            if stop_at is not None:
                eligible = (counts < stop_at).to(dtype=pc[kj].dtype)
                counts += pc[kj] * eligible
            else:
                counts += pc[kj]
            ntok += pt[kj]
            kj += 1
        keep.append(kj)
    return SimpleNamespace(per_call=base_pc, n_base=n_base, ntok_base=ntok_base, counts=counts, ntok=ntok,
                           stop_at=stop_at, keep=keep)


def _unlink_online_meta(meta: dict | None) -> None:
    if not meta:
        return
    bp = meta.get("bin")
    if bp:
        try:
            Path(bp).unlink(missing_ok=True)
        except OSError:
            pass
    sdir = meta.get("shm_dir")
    if sdir:
        try:
            p = Path(sdir)
            if p.name.startswith("fitq-"):
                from fitq.convert.runtime.ux import unregister_shm_cleanup_path

                unregister_shm_cleanup_path(p)
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def _crossing(before, first, quota):
    after = before + first
    return bool(((before < quota) & (after >= quota)).any() and (after < quota).any())


def _validate_replay(parts, keep, base, quota):
    for part in parts:
        calls = part["calls"]
        proof = calls.get("replay")
        if proof is None:
            if (part["pool_per_call"] and calls.get("pool_gram") is None
                    and not calls.get("base_includes_pool") and any(bool(pc.any()) for pc in part["pool_per_call"])):
                raise AccumCorruptError("missing pool Gram without replay proof")
            continue
        if (not quota or keep[0] < 2 or proof["plan"] != part["plan"] or base.tolist() != proof["base"]
                or parts[0]["pool_per_call"][0].tolist() != proof["first"]
                or not _crossing(base, parts[0]["pool_per_call"][0], quota)
                or calls.get("pool_gram") is not None or not calls.get("base_gram")):
            raise AccumCorruptError("invalid pool replay proof")


def finalize_reduced(d, plan, dev, parts, experts, capd, stop_at):
    """Join independent dense and online expert work before consuming either set of inputs."""
    from concurrent.futures import ThreadPoolExecutor
    from fitq.convert.expert_tap_fast import ONLINE_GRAM_FORMAT, _ETAP_SHM_LOC_NAME, _triu_layout
    from fitq.convert.runner import host_ram_status_bytes
    from fitq.convert.runtime.atomic import atomic_write_bytes

    calls = [p["calls"] for p in parts] if experts is not None else []
    if not calls or not all(isinstance(c, dict) and c.get("format") == ONLINE_GRAM_FORMAT for c in calls):
        return finalize_accum(d, plan, dev), None
    sources = [c[k] for c in calls for k in ("base_gram", "pool_gram") if c.get(k)]
    if not sources:
        return finalize_accum(d, plan, dev), None
    sample = sources[0]
    out_bytes = _triu_layout(sample["E"], sample["D"], sample["I"])[2] * 8
    # Budget for mapped reads, a full precision tail, dense expansion and other host work.
    adir = Path(_accum_loc_path(d).read_text().strip())
    dense = sum(p.stat().st_size for p in adir.glob("*.bin"))
    uniq_src_bins = {Path(m["bin"]) for m in sources if m.get("bin")}
    required = (8 << 30) + 4 * dense + out_bytes + sum(p.stat().st_size for p in uniq_src_bins if p.exists())
    if (host_ram_status_bytes()[2] or 0) < required:
        return finalize_accum(d, plan, dev), None
    recd = merge_routing(parts, int(experts), stop_at)
    pending = {}
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert-merge") as executor:
            task = executor.submit(_merge_online_gram_calls, parts, recd.keep, capd,
                                   stop_at=stop_at, pending=pending)
            hres = finalize_accum(d, plan, dev, consume=False)
            recd.calls = task.result()
        if hres is None:
            raise AccumCorruptError(f"{d}: reduced capture lost its accumulator")
        if recd.calls.shm_dir is not None and recd.calls.spill_dir is not None:
            atomic_write_bytes(recd.calls.spill_dir / _ETAP_SHM_LOC_NAME, str(recd.calls.shm_dir).encode())
        write_accum_state(d, AccumState.FINALIZED)
    except BaseException:
        _unlink_online_meta(pending)
        raise
    cleanup_accum(d)
    keep_bin = str(recd.calls.bin_path) if getattr(recd.calls, "bin_path", None) is not None else None
    keep_shm = str(recd.calls.shm_dir) if getattr(recd.calls, "shm_dir", None) is not None else None
    seen_bins: set[str] = set()
    for m in sources:
        bp_s = str(m.get("bin") or "")
        if keep_bin is not None and bp_s == keep_bin:
            continue
        if keep_shm is not None and str(m.get("shm_dir") or "") == keep_shm:
            continue
        if bp_s and bp_s in seen_bins:
            continue
        if bp_s:
            seen_bins.add(bp_s)
        _unlink_online_meta(m)
    return hres, recd


def _merge_online_gram_calls(parts: list, keep: list, capd: Path, *, stop_at: int | None = None, pending=None):
    """Merge per-slice online FP64 packed-triu Grams according to exact serial-prefix ``keep[j]``.

    Isolates MoE coverage top-up (``pool_gram``) strictly to unresolved experts (``n_tot < stop_at``):
    shared priors (``Hall``, ``Ad``, ``N``, ``Wsum``) and already-covered experts come 100% from ``base_gram``.
    """
    from fitq.convert.capture import SpilledCalls
    from fitq.convert.expert_tap_fast import (
        ONLINE_GRAM_FORMAT,
        PrecomputedExpertGrams,
        _ETAP_SHM_LOC_NAME,
        _triu_layout,
        open_etap_triu_bin,
    )

    sample_meta = None
    first_spill_dir = None
    for p in parts:
        c = p["calls"]
        if isinstance(c, dict) and c.get("dir") and first_spill_dir is None:
            first_spill_dir = Path(capd) / c["dir"]
        if isinstance(c, dict) and c.get("format") == ONLINE_GRAM_FORMAT:
            for k_m in ("base_gram", "pool_gram"):
                if c.get(k_m) is not None and sample_meta is None:
                    sample_meta = c[k_m]
    if sample_meta is None:
        return SpilledCalls(Path(capd), [])

    E, D, I = int(sample_meta["E"]), int(sample_meta["D"]), int(sample_meta["I"])
    nd, ni, tot_elems = _triu_layout(E, D, I)
    for p in parts:
        c = p["calls"]
        if not isinstance(c, dict) or c.get("format") != ONLINE_GRAM_FORMAT:
            raise RuntimeError("capture slices: mixed online Gram and offline/spilled capture formats are unsupported")

    base_metas: list[dict] = []
    pool_metas_with_mask: list[tuple[dict, list[bool] | None]] = []
    all_metas: list[dict] = []
    gsum_tot = torch.zeros(E, dtype=torch.float64)
    n_tot = torch.zeros(E, dtype=torch.long)
    N_tot = 0
    Wsum_tot: float | None = None
    total_kept_calls = 0

    for p, kj in zip(parts, keep):
        c = p["calls"]
        total_kept_calls += len(p["base_per_call"]) + int(kj)
        rec_j = len(p["pool_per_call"])
        bg = c.get("base_gram")
        if bg is not None:
            all_metas.append(bg)
            if c.get("base_includes_pool") and kj != rec_j:
                raise RuntimeError(
                    f"capture slice {p.get('slice')}: combined base+pool online Gram expected keep={rec_j}, got {kj}"
                )
            base_metas.append(bg)
            gsum_tot.add_(bg["gsum"].to(dtype=torch.float64))
            n_tot.add_(bg["n"].to(dtype=torch.long))
            N_tot += int(bg["N"])
            if bg.get("Wsum") is not None:
                Wsum_tot = (Wsum_tot or 0.0) + float(bg["Wsum"])

    _validate_replay(parts, keep, n_tot, stop_at)
    # Walk pool slices in serial order. Fold full-slice pool_gram ONLY when no expert crosses stop_at
    # before the final kept call of that slice (guaranteeing exact per-call isolation parity with serial);
    # otherwise replay that slice's spilled pool_shards per call via tail_calls!
    tail_shards: list[dict] = []
    n_sim = n_tot.clone()
    replaying_tail = False
    for p, kj in zip(parts, keep):
        c = p["calls"]
        rec_j = len(p["pool_per_call"])
        pg = c.get("pool_gram")
        if pg is not None:
            all_metas.append(pg)
        if kj <= 0:
            continue
        pc = p["pool_per_call"]
        ps = c.get("pool_shards") or []

        can_fold_pg = (not replaying_tail) and (pg is not None) and (kj == rec_j)
        if can_fold_pg and stop_at is not None:
            init_elig = (n_sim < int(stop_at))
            if not bool(init_elig.any().item()):
                continue
            tmp_n = n_sim.clone()
            for ci_p in range(kj - 1):
                cur_elig = (tmp_n < int(stop_at))
                tmp_n = tmp_n + pc[ci_p] * cur_elig.to(dtype=pc[ci_p].dtype)
                if not bool(torch.equal(tmp_n < int(stop_at), init_elig)):
                    can_fold_pg = False
                    break

        if can_fold_pg and pg is not None:
            if stop_at is not None:
                need_mask = (n_sim < int(stop_at))
                if bool(need_mask.any().item()):
                    pool_metas_with_mask.append((pg, need_mask.tolist()))
                    pg_g = pg["gsum"].to(dtype=torch.float64)
                    pg_n = pg["n"].to(dtype=torch.long)
                    gsum_tot = torch.where(need_mask, gsum_tot + pg_g, gsum_tot)
                    n_tot = torch.where(need_mask, n_tot + pg_n, n_tot)
                    n_sim = torch.where(need_mask, n_sim + pg_n, n_sim)
            else:
                pool_metas_with_mask.append((pg, None))
                gsum_tot.add_(pg["gsum"].to(dtype=torch.float64))
                n_tot.add_(pg["n"].to(dtype=torch.long))
                n_sim.add_(pg["n"].to(dtype=torch.long))
                N_tot += int(pg["N"])
                if pg.get("Wsum") is not None:
                    Wsum_tot = (Wsum_tot or 0.0) + float(pg["Wsum"])
        else:
            # Once any slice enters tail_shards, keep subsequent kept pool slices in serial order in tail_shards!
            replaying_tail = True
            for ci_p in range(kj):
                e = ps[ci_p] if ci_p < len(ps) else None
                if e is None:
                    raise RuntimeError(f"capture slice {p.get('slice')}: pool call {ci_p} missing spilled shard for per-call isolation")
                tail_shards.append(dict(e, file=f"{c['dir']}/{e['file']}"))
                if stop_at is not None:
                    cur_elig = (n_sim < int(stop_at))
                    n_sim = n_sim + pc[ci_p] * cur_elig.to(dtype=pc[ci_p].dtype)
                else:
                    n_sim = n_sim + pc[ci_p]

    has_tail = bool(tail_shards)
    full_pool_metas = [m for m, m_l in pool_metas_with_mask if m_l is None]
    ad_metas = base_metas + full_pool_metas
    has_ad_tok = any("ad_tok" in m for m in ad_metas)
    ad_tok_tot: torch.Tensor | None = None
    ad_wsum_tot: torch.Tensor | None = None
    if has_ad_tok:
        ad_tok_tot = torch.zeros(E, dtype=torch.long)
        if any(m.get("ad_wsum") is not None for m in ad_metas):
            ad_wsum_tot = torch.zeros(E, dtype=torch.float64)
        for m in ad_metas:
            if "ad_tok" in m:
                ad_tok_tot.add_(m["ad_tok"].to(dtype=torch.long))
            else:
                ad_tok_tot.add_(int(m["N"]))
            if ad_wsum_tot is not None:
                if m.get("ad_wsum") is not None:
                    ad_wsum_tot.add_(m["ad_wsum"].to(dtype=torch.float64))
                elif m.get("Wsum") is not None:
                    ad_wsum_tot.add_(float(m["Wsum"]))

    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    # Validate & deduplicate shared in-place striped base_gram accumulators (1x file instead of Kx).
    shared_base_metas = [m for m in base_metas if m.get("shared_accum")]
    uniq_base_metas: list[dict] = []
    shared_accum_meta: dict | None = None
    if shared_base_metas:
        seen_shared_dirs: dict[str, set[int]] = {}
        for m in shared_base_metas:
            bdir = Path(m["accum_dir"])
            bkey = str(bdir)
            if bkey not in seen_shared_dirs:
                seen_shared_dirs[bkey] = set()
                uniq_base_metas.append(m)
                if shared_accum_meta is None:
                    shared_accum_meta = m
            seen_shared_dirs[bkey].add(int(m["slice"]))
        for bkey, need_sl in seen_shared_dirs.items():
            bdir = Path(bkey)
            if any(bdir.glob("*.dirty")):
                raise AccumCorruptError(f"{bdir}: shared base_gram accumulator has dirty stripe(s)")
            meta_p = bdir / "meta.json"
            if not meta_p.is_file():
                raise AccumCorruptError(f"{bdir}: missing meta.json in shared base_gram accumulator")
            bmeta = json.loads(meta_p.read_text())
            if not need_sl.issubset(set(bmeta.get("slices", []))):
                raise AccumCorruptError(f"{bdir}: shared base_gram missing slices {sorted(need_sl - set(bmeta.get('slices', [])))}")
            n_st = int(bmeta.get("n_stripes", 0))
            for si in range(n_st):
                sl_p = bdir / f"stripe_{si:03d}.slices.json"
                if not sl_p.is_file() or not need_sl.issubset(set(json.loads(sl_p.read_text()))):
                    raise AccumCorruptError(f"{bdir}/stripe_{si:03d}: incomplete slice set")
        for m in base_metas:
            if not m.get("shared_accum"):
                uniq_base_metas.append(m)
    else:
        uniq_base_metas = base_metas

    # Validate sparse pool_grams fail-closed: every active needed expert MUST be present in sparse_ids.
    pool_srcs: list[tuple[np.memmap | None, list[bool] | None, dict[int, int] | None, int]] = []
    for m, mask_l in pool_metas_with_mask:
        if m.get("sparse"):
            if mask_l is None:
                raise AccumCorruptError("sparse pool_gram cannot be merged without a coverage mask")
            s_ids = [int(e) for e in m.get("sparse_ids", ())]
            s_pos = {e: idx for idx, e in enumerate(s_ids)}
            pg_n = m["n"].to(dtype=torch.long)
            missing_e = [e for e in range(E) if mask_l[e] and int(pg_n[e]) > 0 and e not in s_pos]
            if missing_e:
                raise AccumCorruptError(
                    f"sparse pool_gram missing active needed expert(s) {missing_e[:8]} (bin={m.get('bin')})"
                )
            k_sp = len(s_ids)
            if k_sp == 0:
                continue
            sp_elems = k_sp * (nd + ni)
            mm_sp = np.memmap(
                str(m["bin"]),
                dtype=(np.float32 if m.get("dtype") == "float32" else np.float64),
                mode="r",
                shape=(sp_elems,),
            )
            pool_srcs.append((mm_sp, mask_l, s_pos, k_sp))
        else:
            mm_dn = np.memmap(
                str(m["bin"]),
                dtype=(np.float32 if m.get("dtype") == "float32" else np.float64),
                mode="r",
                shape=(tot_elems,),
            )
            pool_srcs.append((mm_dn, mask_l, None, 0))

    full_pool_srcs = [s for s, m, sp, _k in pool_srcs if m is None and sp is None and s is not None]
    masked_pool_srcs = [(s, m, sp, k_sp) for s, m, sp, k_sp in pool_srcs if m is not None and s is not None]

    # Fast zero-copy in-place tail reuse when a single shared FP64 base_gram exists.
    reuse_shared_inplace = (
        has_tail
        and shared_accum_meta is not None
        and len(uniq_base_metas) == 1
        and not full_pool_srcs
        and shared_accum_meta.get("dtype") == "float64"
    )
    tag = f"merged_{os.getpid()}_{time.time_ns()}"
    out_dtype = torch.float64 if has_tail else torch.float32
    base_srcs: list[np.memmap] = []
    if reuse_shared_inplace:
        src_shared_bin = Path(shared_accum_meta["bin"])
        in_shm = bool(shared_accum_meta.get("in_shm", False))
        if in_shm:
            from fitq.convert.runtime.ux import make_fitq_shm_dir, register_shm_cleanup_path, register_shm_owner

            store_dir = make_fitq_shm_dir("etap", tag, shm_root=src_shared_bin.parent.parent)
            register_shm_owner(store_dir, kind="etap")
            register_shm_cleanup_path(store_dir)
        else:
            store_dir = first_spill_dir or Path(capd)
            store_dir.mkdir(parents=True, exist_ok=True)
        final_bin = store_dir / "etap_gram.bin"
        try:
            os.replace(src_shared_bin, final_bin)
        except OSError:
            # Cross-device fallback (e.g. different mount): keep in-place in src_shared_bin's dir.
            store_dir = src_shared_bin.parent
            final_bin = src_shared_bin
        if pending is not None:
            pending.update(bin=final_bin, shm_dir=store_dir if in_shm else None)
        out_t = None
        out_np = np.memmap(str(final_bin), dtype=np.float64, mode="r+", shape=(tot_elems,))
    else:
        fname = "etap_gram.bin" if pending is None else f"{tag}.etap_gram.bin"
        store_dir, final_bin, in_shm, out_t = open_etap_triu_bin(
            first_spill_dir or Path(capd), fname, tot_elems, out_dtype, tag
        )
        if pending is not None:
            pending.update(bin=final_bin, shm_dir=store_dir if in_shm else None)
        out_np = out_t.numpy()
        base_srcs = [
            np.memmap(
                str(m["bin"]),
                dtype=(np.float32 if m.get("dtype") == "float32" else np.float64),
                mode="r",
                shape=(tot_elems,),
            )
            for m in uniq_base_metas
        ]

    denom = float(max(N_tot, 1)) if Wsum_tot is None else float(Wsum_tot)
    inv_denom = 1.0 / denom
    inv_ad_denom: np.ndarray | None = None
    if has_ad_tok and not has_tail:
        if Wsum_tot is not None and ad_wsum_tot is not None:
            inv_ad_denom = 1.0 / np.maximum(ad_wsum_tot.numpy(), 1e-30)
        else:
            assert ad_tok_tot is not None
            inv_ad_denom = 1.0 / np.maximum(ad_tok_tot.numpy().astype(np.float64), 1.0)
    try:
        r_off0 = nd
        rd_off0 = nd + E * nd
        ad_off0 = rd_off0 + E * ni
        if reuse_shared_inplace:
            # In-place add ONLY the sparse/masked cold experts from pool_gram into etap_base.bin (0 base copy!).
            for psrc, m_list, s_pos, k_sp in masked_pool_srcs:
                if s_pos is not None:
                    for e_i, pos_k in s_pos.items():
                        if not m_list[e_i]:
                            continue
                        r_a = r_off0 + e_i * nd
                        out_np[r_a : r_a + nd] += psrc[pos_k * nd : (pos_k + 1) * nd]
                        rd_a = rd_off0 + e_i * ni
                        sp_rd0 = k_sp * nd + pos_k * ni
                        out_np[rd_a : rd_a + ni] += psrc[sp_rd0 : sp_rd0 + ni]
                else:
                    for e_i in range(E):
                        if not m_list[e_i]:
                            continue
                        r_a = r_off0 + e_i * nd
                        out_np[r_a : r_a + nd] += psrc[r_a : r_a + nd]
                        rd_a = rd_off0 + e_i * ni
                        out_np[rd_a : rd_a + ni] += psrc[rd_a : rd_a + ni]
            out_np.flush()
        elif not base_srcs and not pool_srcs:
            out_np.fill(0)
        else:
            all_full_srcs = base_srcs + full_pool_srcs
            cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 4
            n_workers = min(8, max(1, cores))
            if tot_elems < (4 << 20):
                n_workers = 1
            sub_chunk = 1 << 18

            def _reduce_stripe(s0: int, s1: int) -> None:
                buf = None if has_tail else np.empty(min(sub_chunk, s1 - s0), dtype=np.float64)
                for off in range(s0, s1, sub_chunk):
                    n_c = min(sub_chunk, s1 - off)
                    b = out_np[off : off + n_c] if has_tail else buf[:n_c]
                    if all_full_srcs:
                        np.copyto(b, all_full_srcs[0][off : off + n_c])
                        for src in all_full_srcs[1:]:
                            np.add(b, src[off : off + n_c], out=b)
                    else:
                        b.fill(0.0)
                    end = off + n_c
                    for psrc, m_list, s_pos, k_sp in masked_pool_srcs:
                        if off < rd_off0 and end > r_off0:
                            e_lo = max(0, (off - r_off0) // nd)
                            e_hi = min(E, (end - r_off0 + nd - 1) // nd)
                            for e_i in range(e_lo, e_hi):
                                if not m_list[e_i]:
                                    continue
                                seg_a = max(off, r_off0 + e_i * nd)
                                seg_b = min(end, r_off0 + (e_i + 1) * nd)
                                if seg_b <= seg_a:
                                    continue
                                if s_pos is not None:
                                    pos_k = s_pos.get(e_i)
                                    if pos_k is None:
                                        continue
                                    loc_a = seg_a - (r_off0 + e_i * nd)
                                    loc_b = seg_b - (r_off0 + e_i * nd)
                                    b[seg_a - off : seg_b - off] += psrc[pos_k * nd + loc_a : pos_k * nd + loc_b]
                                else:
                                    b[seg_a - off : seg_b - off] += psrc[seg_a:seg_b]
                        rd_end = rd_off0 + E * ni
                        if off < rd_end and end > rd_off0:
                            e_lo = max(0, (off - rd_off0) // ni)
                            e_hi = min(E, (end - rd_off0 + ni - 1) // ni)
                            for e_i in range(e_lo, e_hi):
                                if not m_list[e_i]:
                                    continue
                                seg_a = max(off, rd_off0 + e_i * ni)
                                seg_b = min(end, rd_off0 + (e_i + 1) * ni)
                                if seg_b <= seg_a:
                                    continue
                                if s_pos is not None:
                                    pos_k = s_pos.get(e_i)
                                    if pos_k is None:
                                        continue
                                    loc_a = seg_a - (rd_off0 + e_i * ni)
                                    loc_b = seg_b - (rd_off0 + e_i * ni)
                                    sp_base = k_sp * nd + pos_k * ni
                                    b[seg_a - off : seg_b - off] += psrc[sp_base + loc_a : sp_base + loc_b]
                                else:
                                    b[seg_a - off : seg_b - off] += psrc[seg_a:seg_b]
                    if not has_tail:
                        if inv_ad_denom is None or end <= ad_off0:
                            np.multiply(b, inv_denom, out=b)
                        else:
                            if off < ad_off0:
                                b[: ad_off0 - off] *= inv_denom
                            ad_start = max(off, ad_off0)
                            e_lo = max(0, (ad_start - ad_off0) // ni)
                            e_hi = min(E, (end - ad_off0 + ni - 1) // ni)
                            for e_i in range(e_lo, e_hi):
                                seg_a = max(ad_start, ad_off0 + e_i * ni)
                                seg_b = min(end, ad_off0 + (e_i + 1) * ni)
                                if seg_b > seg_a:
                                    b[seg_a - off : seg_b - off] *= inv_ad_denom[e_i]
                        out_np[off : off + n_c] = b

            if n_workers == 1:
                _reduce_stripe(0, tot_elems)
            else:
                stripe = (tot_elems + n_workers - 1) // n_workers
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = [
                        pool.submit(_reduce_stripe, w * stripe, min(tot_elems, (w + 1) * stripe))
                        for w in range(n_workers)
                        if w * stripe < tot_elems
                    ]
                    for f in futs:
                        f.result()
    finally:
        del base_srcs, pool_srcs, out_np, out_t
    if pending is None:
        keep_bin = str(final_bin) if reuse_shared_inplace else None
        seen_unlink: set[str] = set()
        for m in all_metas:
            bp_s = str(m.get("bin") or "")
            if keep_bin is not None and bp_s == keep_bin:
                continue
            if bp_s and bp_s in seen_unlink:
                continue
            if bp_s:
                seen_unlink.add(bp_s)
            _unlink_online_meta(m)

    if not has_tail:
        gvec = (gsum_tot / denom).float()
        finalized_f32 = True
        tail_calls = None
    else:
        gvec = gsum_tot
        finalized_f32 = False
        tail_calls = SpilledCalls(Path(capd), tail_shards)

    if pending is None and in_shm and first_spill_dir is not None:
        first_spill_dir.mkdir(parents=True, exist_ok=True)
        (first_spill_dir / _ETAP_SHM_LOC_NAME).write_text(str(store_dir), encoding="utf-8")

    return PrecomputedExpertGrams(
        E=E,
        D=D,
        I=I,
        N=N_tot,
        Wsum=Wsum_tot,
        gvec=gvec,
        n=n_tot,
        n_calls=total_kept_calls,
        finalized_f32=finalized_f32,
        bin_path=final_bin,
        spill_dir=first_spill_dir,
        shm_dir=(store_dir if in_shm else None),
        tail_calls=tail_calls,
        topup_quota=stop_at,
        ad_tok=ad_tok_tot,
        ad_wsum=ad_wsum_tot,
    )


def merge_calls(parts: list, keep: list, capd: Path, *, stop_at: int | None = None):
    """the recorded calls in the serial order: every slice's base calls, then each slice's first keep[j] pool calls.
    In memory (lists): a list. Spilled: a capture.SpilledCalls over the slices' shard directories under capd (its
    index names each shard as '<spill dir>/<file>'). Online Gram: a PrecomputedExpertGrams (with optional boundary
    tail_calls). None: the layer records no calls (forwarded only)."""
    from fitq.convert.capture import SpilledCalls, _RecordedCallList
    from fitq.convert.expert_tap_fast import ONLINE_GRAM_FORMAT

    got = [p["calls"] for p in parts]
    if all(c is None for c in got):
        return None
    if any(c is None for c in got):
        raise RuntimeError("capture slices: some recorded calls, some not")
    if any(isinstance(c, dict) and c.get("format") == ONLINE_GRAM_FORMAT for c in got):
        return _merge_online_gram_calls(parts, keep, capd, stop_at=stop_at)
    if all("dir" in c for c in got):
        sh_base = [dict(e, file=f"{c['dir']}/{e['file']}") for c in got for e in c["base"]]
        sh_pool = [dict(e, file=f"{c['dir']}/{e['file']}") for c, kj in zip(got, keep) for e in c["pool"][:kj]]
        return SpilledCalls(
            Path(capd), sh_base + sh_pool,
            topup_start=(len(sh_base) if stop_at is not None else None),
            topup_quota=stop_at,
        )
    if any("dir" in c for c in got):
        raise RuntimeError("capture slices: spilled and in-memory calls mixed")
    base_l = [x for c in got for x in c["base"]]
    pool_l = [x for c, kj in zip(got, keep) for x in c["pool"][:kj]]
    out_l = _RecordedCallList(base_l + pool_l)
    if stop_at is not None:
        out_l.topup_start = len(base_l)
        out_l.topup_quota = int(stop_at)
    return out_l


def drop_unkept(parts: list, keep: list, capd: Path) -> int:
    """the shard files of pool calls the serial recorder does not take (slices' surplus past the serial prefix,
    plus already-folded online pool shards): deleted (no index names them); bytes freed"""
    from fitq.convert.expert_tap_fast import ONLINE_GRAM_FORMAT

    freed = 0
    for p, kj in zip(parts, keep):
        c = p["calls"]
        if c is None or not isinstance(c, dict) or not c.get("dir"):
            continue
        if c.get("format") == ONLINE_GRAM_FORMAT:
            rec_j = len(p["pool_per_call"])
            ps = c.get("pool_shards") or []
            # Keep shards that might be referenced by tail_calls; drop only unkept suffix beyond kj.
            drop_list = ps[kj:]
            for e in drop_list:
                if e is None:
                    continue
                f = Path(capd) / c["dir"] / e["file"]
                if f.exists():
                    freed += f.stat().st_size
                    f.unlink()
            continue
        for e in c["pool"][kj:]:
            f = Path(capd) / c["dir"] / e["file"]
            if f.exists():
                freed += f.stat().st_size
                f.unlink()
    return freed


def prune_spill(capd: Path, name: str, used: set, alive) -> list:
    """step `name`'s shard directories in capd (<name>.spill.<pid>.<ns>, capture.spill_dir) that no saved partial
    names (`used`) and whose writer is gone (alive(pid) False; this process's own count as gone): deleted; their
    names. A live process may still be capturing a slice into its own directory."""
    gone = []
    for p in sorted(Path(capd).glob(f"{name}.spill.*")):
        try:
            pid = int(p.name.split(".")[2])
        except (IndexError, ValueError):
            pid = None
        if p.name not in used and (pid is None or pid == os.getpid() or not alive(pid)):
            shutil.rmtree(p, ignore_errors=True)
            gone.append(p.name)
    return gone


def outputs_intact(d, plan, streams, *, sidecar_store=None):
    """A recreated sparse file of the expected size is not evidence of a completed forward."""
    from fitq.convert.runtime.carry import verify_partial

    par = 1 - plan["parity"]
    step = plan.get("app", plan["layer"])
    gen = step + 1
    for j in range(plan["k"]):
        path = part_path(d, j)
        if not path.exists():
            continue
        part = torch.load(path, map_location="cpu", weights_only=False)
        if part.get("plan") != plan_id(plan) or part.get("slice") != j:
            return False
        if sidecar_store is not None and not sidecar_store.verify_sharded_partial(
            part, step, skip_pool=bool(plan.get("last_pool_layer")), cap_plan=plan
        ):
            return False
        for name in ("base", "long", "pool"):
            if name not in plan:
                continue
            start, stop = plan[name][j]
            if start == stop:
                continue
            stream = streams[name]
            if gen in getattr(stream, "carry", {}):
                try:
                    verify_partial(stream, gen, par, (start, stop))
                except (OSError, ValueError):
                    return False
                continue
            end, want = part.get("receipts", {}).get(name, (None, None))
            if end is None or not start <= end <= stop:
                return False
            if end != stop and not (name == "pool" and plan.get("last_pool_layer")):
                return False
            row_bytes = stream.nbytes // stream.N
            from fitq.convert.runtime.streamio import digest_stream_rows, stream_valid_seq_lens

            tr_set = set(part.get("trimmed_receipts") or ())
            sl = stream_valid_seq_lens(stream) if name in tr_set else None
            if name in tr_set and sl is None:
                return False
            tok_bytes = (row_bytes // max(1, int(stream.h[0].shape[1]))) if sl is not None else 1
            got = digest_stream_rows(stream.path(par), start, end, row_bytes, tok_bytes, str(want), seq_lens=sl)
            if got != want:
                return False
    return True

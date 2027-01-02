# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Resume health checks, stale capture-shard pruning, and shared-accumulator cleanup."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil

import torch


def _safe_resolve(p: Path) -> Path:
    try:
        return Path(p).resolve()
    except (OSError, RuntimeError):
        return Path(os.path.abspath(str(p)))


def cleanup_accum(d: Path, *, include_etap: bool = True, keep_dirs: set[Path] | None = None) -> None:
    """Delete shared Gram accumulators (in `/dev/shm` or under `d`) and their locator files."""
    from fitq.convert.runtime import capshard as cs

    d = Path(d)
    keep_resolved = {_safe_resolve(Path(p)) for p in (keep_dirs or ()) if p is not None}
    loc_paths = (cs._accum_loc_path(d), cs._etap_base_loc_path(d)) if include_etap else (cs._accum_loc_path(d),)
    for loc_p in loc_paths:
        if loc_p.exists():
            try:
                raw = loc_p.read_text().strip()
                if raw:
                    adir = Path(raw)
                    if _safe_resolve(adir) not in keep_resolved:
                        if adir.name.startswith("fitq-"):
                            from fitq.convert.runtime.ux import unregister_shm_cleanup_path

                            unregister_shm_cleanup_path(adir)
                        if adir.exists():
                            shutil.rmtree(adir, ignore_errors=True)
            except OSError:
                pass
            loc_p.unlink(missing_ok=True)
    for pat in (("accum", "accum_*") if not include_etap else ("accum", "accum_*", "etap_base", "etap_base_*")):
        for sub in d.glob(pat) if d.is_dir() else ():
            if sub.is_dir() and _safe_resolve(sub) not in keep_resolved:
                shutil.rmtree(sub, ignore_errors=True)
    (d / ".accum.corrupt").unlink(missing_ok=True)


def _etap_base_healthy_for_resume(
    d: Path, plan: dict, *, shared_etap_slices: set[int] | None = None
) -> bool:
    """Validate optional shared online base-Gram backing referenced by ``etap_base.loc``."""
    from fitq.convert.runtime import capshard as cs

    loc_p = cs._etap_base_loc_path(d)
    if not loc_p.exists():
        return not shared_etap_slices
    try:
        raw = loc_p.read_text().strip()
        if not raw:
            return False
        bdir = Path(raw)
        bp = bdir / "etap_base.bin"
        meta_p = bdir / "meta.json"
        if not bdir.is_dir() or not bp.is_file() or not meta_p.is_file() or any(bdir.glob("*.dirty")):
            return False
        meta = json.loads(meta_p.read_text())
        if not isinstance(meta, dict) or meta.get("plan") != cs.plan_id(plan):
            return False
        from fitq.convert.expert_tap_fast import _triu_layout

        E, D, I = meta.get("E"), meta.get("D"), meta.get("I")
        if any(type(v) is not int or v <= 0 for v in (E, D, I)):
            return False
        _, _, tot_elems = _triu_layout(E, D, I)
        if bp.stat().st_size != tot_elems * 8:
            return False
        n_st = meta.get("n_stripes")
        if type(n_st) is not int or n_st <= 0:
            return False
        raw_slices = meta.get("slices")
        if not isinstance(raw_slices, list) or any(type(s) is not int for s in raw_slices):
            return False
        expected = sorted(raw_slices)
        if shared_etap_slices and not shared_etap_slices.issubset(set(expected)):
            return False
        for si in range(n_st):
            sp = bdir / f"stripe_{si:03d}.slices.json"
            if expected:
                if not sp.is_file():
                    return False
                sl = json.loads(sp.read_text())
                if not isinstance(sl, list) or any(type(s) is not int for s in sl) or sorted(sl) != expected:
                    return False
            elif sp.exists():
                sl = json.loads(sp.read_text())
                if not isinstance(sl, list) or sl != []:
                    return False
        return True
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False


def _accum_healthy_for_resume(d: Path, plan: dict) -> bool:
    """True when `d` holds a clean, reusable ACTIVE accumulator (or no reduced partials yet)."""
    from fitq.convert.runtime import capshard as cs

    if cs.read_accum_state(d) != cs.AccumState.ACTIVE:
        return False
    if not plan.get("stats"):
        return True
    reduced_slices: set[int] = set()
    shared_etap_slices: set[int] = set()
    pid = cs.plan_id(plan)
    for j in range(int(plan.get("k", 0))):
        pp = cs.part_path(d, j)
        if not pp.exists():
            continue
        try:
            obj = torch.load(pp, map_location="cpu", weights_only=False)
        except Exception:
            return False
        if not isinstance(obj, dict) or obj.get("plan") != pid or obj.get("slice") != j:
            return False
        if obj.get("reduced"):
            reduced_slices.add(j)
        calls_obj = obj.get("calls")
        if (
            isinstance(calls_obj, dict)
            and isinstance(calls_obj.get("base_gram"), dict)
            and calls_obj["base_gram"].get("shared_accum")
        ):
            shared_etap_slices.add(j)
    if not reduced_slices:
        return not cs._accum_loc_path(d).exists() and not cs._etap_base_loc_path(d).exists() and not shared_etap_slices
    if not _etap_base_healthy_for_resume(d, plan, shared_etap_slices=shared_etap_slices):
        return False
    loc_p = cs._accum_loc_path(d)
    if not loc_p.exists():
        return False
    try:
        raw_loc = loc_p.read_text().strip()
        if not raw_loc:
            return False
        adir = Path(raw_loc)
        meta_p = adir / "meta.json"
        if not meta_p.exists() or any(adir.glob("*.dirty")):
            return False
        meta = json.loads(meta_p.read_text())
        if meta.get("plan") != pid:
            return False
        if sorted(meta["slices"]) != sorted(reduced_slices) or not meta["keys"]:
            return False
        for prefix in (("H", "C", "N") if meta["has_up"] else ("H",)):
            field = "" if prefix == "H" else "up_"
            expected = sorted(j for j in reduced_slices if not field or plan["base"][j][1] > plan["base"][j][0])
            for idx, key in enumerate(meta[field + "keys"]):
                shape = meta[field + "shapes"][key]
                if not isinstance(shape, list) or len(shape) != 2 or any(type(v) != int or v <= 0 for v in shape):
                    return False
                path = adir / f"{prefix}_{idx:04d}.bin"
                slices_file = path.with_suffix(".slices.json")
                if "matrix_storage" in meta or slices_file.exists():
                    if sorted(json.loads(slices_file.read_text())) != expected:
                        return False
                count = shape[0] * (shape[0] + 1) // 2 if cs._layout(path, meta, shape) else math.prod(shape)
                if not path.is_file() or path.stat().st_size != count * 8:
                    return False
        return True
    except (cs.AccumCorruptError, OSError, ValueError, TypeError, IndexError, KeyError, AttributeError):
        return False


def _dir_ordinal(name: str) -> int | None:
    if not name.startswith("L"):
        return None
    try:
        return int(name.split(".a", 1)[1].split(".", 1)[0]) if ".a" in name else int(name[1:].split(".", 1)[0])
    except ValueError:
        return None


def prune_stale_dirs(
    shard_root: Path,
    *,
    keep_ord: int | None = None,
    keep_parity: int | None = None,
    sig: str | None = None,
    streams: dict | None = None,
    sidecar_store=None,
) -> int:
    """Remove stale or unresumable ``L[0-9]*`` capture-shard dirs before workers can claim them."""
    from fitq.convert.runtime import capshard as cs

    root = Path(shard_root)
    if not root.is_dir():
        return 0
    removed = 0
    for p in sorted(root.glob("L[0-9]*")):
        if not p.is_dir():
            continue
        p_ord = _dir_ordinal(p.name)
        if p_ord is None:
            continue
        keep = keep_ord is not None and p_ord == keep_ord
        if keep:
            plan = cs.read_plan(p)
            fmt = plan.get("format") if isinstance(plan, dict) else None
            if (
                not isinstance(plan, dict)
                or fmt not in (cs.FORMAT, cs.COMP_FORMAT)
                or (sig is not None and plan.get("sig") != sig)
                or (keep_parity is not None and plan.get("parity") != keep_parity)
            ):
                keep = False
            elif fmt == cs.FORMAT:
                if plan.get("epoch", 0) != 0 or not _accum_healthy_for_resume(p, plan):
                    keep = False
                elif streams:
                    try:
                        if not outputs_intact(p, plan, streams, sidecar_store=sidecar_store):
                            keep = False
                    except Exception:
                        keep = False
            elif fmt == cs.COMP_FORMAT and streams:
                comp_st = streams.get("comp")
                try:
                    par = int(plan["parity"])
                except (KeyError, TypeError, ValueError):
                    keep = False
                else:
                    if comp_st is None or getattr(comp_st, "created", {}).get(1 - par, False):
                        keep = False
        if not keep:
            cleanup_accum(p)
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
    return removed


def outputs_intact(d, plan, streams, *, sidecar_store=None):
    """A recreated sparse file of the expected size is not evidence of a completed forward."""
    from fitq.convert.runtime import capshard as cs
    from fitq.convert.runtime.carry import verify_partial

    par = 1 - plan["parity"]
    step = plan.get("app", plan["layer"])
    gen = step + 1
    pid = cs.plan_id(plan)
    for j in range(plan["k"]):
        path = cs.part_path(d, j)
        if not path.exists():
            continue
        part = torch.load(path, map_location="cpu", weights_only=False)
        if part.get("plan") != pid or part.get("slice") != j:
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

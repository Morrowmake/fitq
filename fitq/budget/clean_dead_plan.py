# SPDX-License-Identifier: Apache-2.0
"""Kept widths of routed experts under ``--clean-dead zero``, known before the bit allocation.

The converter decides which intermediate neurons of a routed expert it keeps when it rounds the expert
(``fitq.convert.clean_dead``). The allocator needs the same widths earlier, so that the bytes of the removed
neurons can be saved or spent on the weights that remain. :func:`scan` reads the routed experts through the
family adapter the converter uses, applies the converter's own rules and returns a plan::

    {"format": "fitq-clean-dead-plan/1", "mode": "zero",
     "layers": {"<key>": {"full": I, "in_dim": D, "live": [E ints], "kept": [E widths in neurons]}}}

``<key>`` is ``"<l>"`` for the routed experts stored under decoder layer ``l`` and ``"mtp.<i>"`` for the ones of
drafter layer ``i`` (the keys of ``meta.ragged_expert_intermediate.layers`` in a converted file). Only layers whose
width is a multiple of 128 are listed; other layers are never cleaned.

In memory a plan also carries ``plan["masks"]``: per layer a U8 ``[E, I]`` tensor, 1 = the neuron is kept as live.
:func:`write` stores the masks in a safetensors file beside the JSON (``live.<key>``); the JSON names that file and
its hash.
"""
from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any, Callable

FORMAT = "fitq-clean-dead-plan/1"
MASKS = "masks"                 # in-memory only: {"<key>": U8 [E, I]}
PLAN_NAME = "clean_dead_plan.json"                       # in a work directory: the scan of the weights
_MEMORY_ONLY = (MASKS,)
# The plan of a dry run, by the path a real run keeps it at. A dry run writes nothing: its plan (scanned, or read
# from that path when it is still valid) is held here, and :func:`read` returns it in place of whatever is at the
# path. A real run removes the entry.
_PENDING: dict[str, dict] = {}


class CleanDeadPlanError(ValueError):
    pass


def model_fingerprint(model_dir: Path | str, model_settings: str | Path | None = None) -> str:
    """Identity of the weights a plan was scanned from (configs, weight file sizes, times and samples)."""
    from fitq.eval_ref_cache import fingerprint_model_dir

    return fingerprint_model_dir(Path(model_dir), model_settings=model_settings)


def _mtp_key(arch) -> str:
    layer_field, module_prefix = arch.mtp_records
    if int(layer_field) >= 0:           # the drafter layer is stored as one more decoder layer
        return str(int(layer_field))
    m = re.search(r"layers\.(\d+)\.$", str(module_prefix))
    return f"mtp.{int(m.group(1)) if m else 0}"


def _scan_experts(ex, key: str, log: Callable[[str], None] | None):
    """``(layer entry, U8 [E, I] live mask)`` of one experts module, or ``None`` when the layer is never cleaned."""
    import torch

    from fitq.convert import clean_dead as cd

    gu_all, dn_all = ex.gate_up_proj, ex.down_proj
    n_exp, width = int(dn_all.shape[0]), int(dn_all.shape[2])
    if width % cd.BLOCK:
        if log is not None:
            log(f"clean-dead scan: layer {key}: expert width {width} is not a multiple of {cd.BLOCK}; not cleaned")
        return None
    gated = int(gu_all.shape[1]) == 2 * width
    rules = cd.gate_rules_for(ex)
    if rules != cd.Z2_ONLY:
        from fitq.convert.families import _apply_expert_gate

        cd.check_gate_rules(lambda z: _apply_expert_gate(ex, z, gated=gated), rules, gated=gated)
    mask = torch.zeros((n_exp, width), dtype=torch.uint8)
    live_n, kept = [], []
    for e in range(n_exp):
        live = cd.structural_live(gu_all[e], dn_all[e], gated=gated, rules=rules, what=f"{key}.{e}").cpu()
        mask[e] = live.to(torch.uint8)
        n = int(live.sum())
        live_n.append(n)
        kept.append(cd.BLOCK * cd.kept_blocks(n, width))
    if log is not None:
        log(f"clean-dead scan: layer {key}: {n_exp} experts x {width} neurons, {sum(live_n)} live, "
            f"{sum(kept)} kept ({100.0 * (1.0 - sum(kept) / float(n_exp * width)):.2f}% removed)")
    return {"full": width, "in_dim": int(gu_all.shape[2]), "live": live_n, "kept": kept}, mask


def scan(model_dir: Path | str, model_settings: str | Path | None = None, *,
         device: str = "cpu", mtp: bool = True, log: Callable[[str], None] | None = None) -> dict:
    """Structural (``zero``) plan of a model: one layer in memory at a time, the tensors the converter rounds.

    Raises ``fitq.convert.clean_dead.CleanDeadError`` where the converter would refuse cleaning (non-finite source
    weights, a listed gate function that fails its check).
    """
    import torch

    from fitq.convert.families import load_arch

    arch = load_arch(model_dir, device, settings=model_settings, offload_experts="never")
    layers: dict[str, dict] = {}
    masks: dict[str, Any] = {}

    def _take(ex, key: str) -> None:
        if ex is None:
            return
        got = _scan_experts(ex, key, log)
        if got is not None:
            layers[key], masks[key] = got

    with torch.no_grad():
        for l in range(int(arch.n_layers)):
            layer = arch.build_layer(l)
            _take(arch.experts(layer), str(l))
            del layer
            gc.collect()
        if mtp and bool(getattr(arch, "moe", False)) and bool(getattr(arch, "has_mtp", False)):
            m = arch.build_mtp()
            _take(arch.experts(arch.mtp_layer(m)), _mtp_key(arch))
            del m
            gc.collect()
    return {
        "format": FORMAT, "mode": "zero",
        "model_fingerprint": model_fingerprint(model_dir, model_settings),
        "layers": dict(sorted(layers.items())),
        MASKS: masks,
    }


def validate(plan: Any) -> dict:
    """Check the JSON part of a plan and return it; raises :class:`CleanDeadPlanError`."""
    from fitq.convert.clean_dead import BLOCK

    if not isinstance(plan, dict) or plan.get("format") != FORMAT:
        raise CleanDeadPlanError(f"not a clean-dead plan (expected format {FORMAT!r})")
    if plan.get("mode") != "zero":
        raise CleanDeadPlanError(f"clean-dead plan: mode {plan.get('mode')!r} is not 'zero'")
    layers = plan.get("layers")
    if not isinstance(layers, dict):
        raise CleanDeadPlanError("clean-dead plan: 'layers' is not an object")
    for key, lay in layers.items():
        full, live, kept = (lay.get(k) for k in ("full", "live", "kept")) if isinstance(lay, dict) else (None,) * 3
        if isinstance(full, bool) or not isinstance(full, int) or full < BLOCK or full % BLOCK:
            raise CleanDeadPlanError(f"clean-dead plan layer {key}: width {full!r} is not a multiple of {BLOCK}")
        if not isinstance(live, list) or not isinstance(kept, list) or not kept or len(live) != len(kept):
            raise CleanDeadPlanError(f"clean-dead plan layer {key}: 'live' and 'kept' need one entry per expert")
        for e, (n, w) in enumerate(zip(live, kept)):
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (n, w)) or not (
                0 <= n <= w <= full and w >= BLOCK and w % BLOCK == 0
            ):
                raise CleanDeadPlanError(
                    f"clean-dead plan layer {key} expert {e}: live {n!r} / kept {w!r} do not fit width {full} "
                    f"in steps of {BLOCK}")
    return plan


def shrinks(plan: dict | None) -> bool:
    """True when some expert of the plan is narrower than its layer."""
    return bool(plan) and any(w < lay["full"] for lay in plan["layers"].values() for w in lay["kept"])


def json_part(plan: dict) -> dict:
    """The plan without its in-memory masks (what the allocator needs, and what JSON can hold)."""
    return {k: v for k, v in plan.items() if k not in _MEMORY_ONLY}


def weights_present(model_dir: Path | str) -> bool:
    """False when the safetensors files of ``model_dir`` are header-only stubs (or there are none)."""
    import struct

    files = sorted(Path(model_dir).glob("*.safetensors"))
    for f in files:
        try:
            with open(f, "rb") as fh:
                (hdr_len,) = struct.unpack("<Q", fh.read(8))
        except (OSError, struct.error):
            return False
        if f.stat().st_size <= 8 + hdr_len:
            return False
    return bool(files)


def masks_path(path: Path | str) -> Path:
    """The safetensors file with a plan's masks, beside its JSON."""
    return Path(path).with_suffix(".live.safetensors")


def _canonical(doc: dict) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


def write(plan: dict, path: Path | str) -> Path:
    """Write the plan as canonical JSON (sorted keys, no spaces) and its masks beside it; both atomically."""
    import os

    from fitq.convert.runtime.atomic import atomic_write_text, fsync_file, host_tag
    from fitq.format.header import file_sha256

    p = Path(path)
    doc = {k: v for k, v in json_part(plan).items() if k != "masks_file"}
    validate(doc)
    tensors = {f"live.{k}": v for k, v in sorted((plan.get(MASKS) or {}).items())}
    if tensors:
        import torch
        from safetensors.torch import save_file

        mp = masks_path(p)
        mp.parent.mkdir(parents=True, exist_ok=True)
        tmp = mp.with_name(f".{mp.name}.{host_tag()}.{os.getpid()}.tmp")
        try:
            save_file({k: v.to(torch.uint8).contiguous() for k, v in tensors.items()}, str(tmp))
            fsync_file(tmp)
            os.replace(tmp, mp)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        doc["masks_file"] = {"name": mp.name, "sha256": file_sha256(mp)}
    atomic_write_text(p, _canonical(doc))
    return p


def read(path: Path | str, *, masks: bool = False) -> dict:
    """Read a plan written by :func:`write`. ``masks=True`` also loads and checks the masks file."""
    p = Path(path)
    if str(p) in _PENDING:      # a dry run: its own plan, not a file an earlier run left at the path
        return dict(_PENDING[str(p)]) if masks else json_part(_PENDING[str(p)])
    try:
        plan = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CleanDeadPlanError(f"{p}: cannot read clean-dead plan: {e}") from None
    try:
        validate(plan)
    except CleanDeadPlanError as e:
        raise CleanDeadPlanError(f"{p}: {e}") from None
    if not masks:
        return plan
    ref = plan.get("masks_file")
    if not isinstance(ref, dict) or not ref.get("name"):
        raise CleanDeadPlanError(f"{p}: the plan names no masks file")
    from safetensors.torch import load_file

    from fitq.format.header import file_sha256

    mp = p.with_name(str(ref["name"]))
    if not mp.is_file():
        raise CleanDeadPlanError(f"{p}: masks file {mp.name} is missing")
    if file_sha256(mp) != ref.get("sha256"):
        raise CleanDeadPlanError(f"{p}: masks file {mp.name} does not match the hash in the plan")
    got = load_file(str(mp))
    plan[MASKS] = {k[len("live."):]: v for k, v in got.items() if k.startswith("live.")}
    _check_masks(plan, str(p))
    return plan


def _check_masks(plan: dict, what: str) -> None:
    got = plan.get(MASKS)
    if not isinstance(got, dict):
        raise CleanDeadPlanError(f"{what}: the plan carries no per-neuron masks")
    for key, lay in plan["layers"].items():
        m = got.get(key)
        if m is None or tuple(m.shape) != (len(lay["kept"]), lay["full"]):
            raise CleanDeadPlanError(f"{what}: mask of layer {key} is missing or not [{len(lay['kept'])}, {lay['full']}]")
        if [int(n) for n in m.sum(dim=1).tolist()] != [int(n) for n in lay["live"]]:
            raise CleanDeadPlanError(f"{what}: mask of layer {key} does not match the plan's live counts")


def reusable(plan: dict, *, fingerprint: str) -> bool:
    """True when a stored structural plan was scanned from the same weights."""
    return bool(plan.get("mode") == "zero" and plan.get("model_fingerprint") == fingerprint)


def for_allocation(plan: dict | str | Path, *, mode: str | None = None) -> dict:
    """The plan the allocator prices, from a plan or its file."""
    src = None if isinstance(plan, dict) else Path(plan)
    doc = plan if src is None else read(src)
    validate(json_part(doc))
    return doc


def plan_map_record(cfg: dict, summary: dict) -> dict:
    """Extra metadata written to ``plan_map_result.json`` (empty for ``zero``)."""
    return {}


def prepare_quantize(a, opts: dict, model_dir: Path, work_dir: Path, *, is_moe: bool, needs_plan: bool,
                     drafter: bool, error_cls: type[Exception] = ValueError) -> list[str]:
    """``--clean-dead`` in ``fitq quantize``: return the converter's arguments and, when the run allocates widths
    (``needs_plan``), put the plan's file into ``opts["clean_dead_plan"]`` for every allocation of the run.

    The plan in the work directory is reused when it was scanned from the same weights;
    otherwise the weights are scanned and the plan is written (a dry run keeps it in memory). Cleaning off: no
    arguments, nothing read, nothing written.
    """
    import sys

    from fitq.convert.clean_dead import CleanDeadError

    mode = str(opts.get("clean_dead") or "none")
    if mode == "none":
        return []
    if not is_moe:
        raise error_cls("--clean-dead removes neurons of routed experts; this model has none")
    after = [f"--{k}" for k in ("heal", "eval") if getattr(a, k, False)]
    wide = (f"{' and '.join(after)} read every routed expert of a layer at one width, and --clean-dead {mode} "
            "{} experts narrower; run {} on a package converted without --clean-dead")
    argv = ["--clean-dead", mode]
    if not needs_plan:
        return argv
    path = Path(work_dir) / PLAN_NAME

    def say(msg: str) -> None:
        print(f"[fitq quantize] {msg}", file=sys.stderr, flush=True)

    dry_run = bool(getattr(a, "dry_run", False))
    _PENDING.pop(str(path), None)
    try:
        fingerprint = model_fingerprint(model_dir, opts.get("model_settings"))
        stored = None
        if path.is_file():
            try:
                stored = read(path, masks=True)
            except CleanDeadPlanError as e:
                say(f"--clean-dead: ignoring {path} ({e})")
        if stored is not None and reusable(stored, fingerprint=fingerprint) and (
            bool(stored.get("drafter")) or not drafter
        ):
            say(f"--clean-dead: reusing {path}")
            plan = stored
        else:
            if not weights_present(model_dir):
                raise error_cls(
                    "--clean-dead reads the routed-expert weights to find dead neurons, and only the headers of "
                    f"{model_dir} are here (--dry-run does not download weights); pass a local model directory")
            say("--clean-dead: reading routed-expert weights for dead neurons (CPU)...")
            plan = scan(model_dir, opts.get("model_settings"), mtp=drafter, log=say)
            plan["drafter"] = bool(drafter)
            if after and shrinks(plan):
                raise error_cls(wide.format("makes", "them" if len(after) > 1 else "it"))
            if not dry_run:
                write(plan, path)
        if dry_run:
            _PENDING[str(path)] = plan
    except (CleanDeadPlanError, CleanDeadError) as e:
        raise error_cls(f"--clean-dead: {e}") from None
    if after and shrinks(plan):
        raise error_cls(wide.format("makes", "them" if len(after) > 1 else "it"))
    opts["clean_dead_plan"] = str(path)
    return argv

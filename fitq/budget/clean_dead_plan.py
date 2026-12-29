# SPDX-License-Identifier: Apache-2.0
"""Kept widths of routed experts under ``--clean-dead``, known before the bit allocation.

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
its hash. :func:`apply_shares` tightens a plan with the output shares of a calibration pass
(``--clean-dead empirical``, the rule of ``fitq.convert.clean_dead.marked``). The rule's weight limit needs the norms
of the experts' down columns, so the scan keeps them as ``plan["norms"]`` (F32 ``[E, I]`` per layer, ``norm.<key>`` in
the masks file); a plan without them is scanned again.

The sensitivity stage's shares are one of two measurements, and the converter decides by the larger one: a neuron
with a larger share in the converter's own statistics pass stays there, and the converter applies the token floor
to the tokens its own pass routes (an expert below the floor there keeps its structural width; one below the floor
in the sensitivity stage alone is judged). A plan tightened with the first measurement alone is therefore an
estimate that the conversion can exceed or stay under; the structural plan is the bound it never exceeds.
:func:`for_allocation` picks between them and names its choice in ``plan["priced_from"]``.

A run of ``fitq quantize`` remembers the digest of the share file its allocation was made from and its package was
converted with; :func:`check_resume` compares them with the file before finished stages are skipped. The file must
not change while an invocation runs.
"""
from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any, Callable

FORMAT = "fitq-clean-dead-plan/1"
MASKS = "masks"                 # in-memory only: {"<key>": U8 [E, I]}
STRUCTURAL = "structural"       # in-memory only, empirical plans: the masks before the shares were applied
NORMS = "norms"                 # in-memory only: per layer F32 [E, I], the norms of the experts' down columns
SHARES_FILE = "clean_dead_contrib.safetensors"   # written by the sensitivity stage into its output directory
PLAN_NAME = "clean_dead_plan.json"                       # in a work directory: the scan of the weights
EMPIRICAL_PLAN_NAME = "clean_dead_plan.empirical.json"   # ... and that plan tightened with the output shares
_MEMORY_ONLY = (MASKS, STRUCTURAL, NORMS)
PRICED = "priced_from"          # empirical runs: which widths the allocator was given
BOUND, ESTIMATE = "structural_bound", "phase1_estimate"
# The plan of a dry run, by the path a real run keeps it at. A dry run writes nothing: its plan (scanned, or read
# from that path when it is still valid) is held here, :func:`read` returns it in place of whatever is at the path,
# and :func:`for_allocation` writes no tightened plan beside it. A real run removes the entry.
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
    """``(layer entry, U8 [E, I] live mask, F32 [E, I] down-column norms)`` of one experts module, or ``None`` when
    the layer is never cleaned."""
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
    norms = torch.zeros((n_exp, width), dtype=torch.float32)
    live_n, kept = [], []
    for e in range(n_exp):
        live = cd.structural_live(gu_all[e], dn_all[e], gated=gated, rules=rules, what=f"{key}.{e}").cpu()
        mask[e] = live.to(torch.uint8)
        norms[e] = cd.column_norms(dn_all[e]).cpu()
        n = int(live.sum())
        live_n.append(n)
        kept.append(cd.BLOCK * cd.kept_blocks(n, width))
    if log is not None:
        log(f"clean-dead scan: layer {key}: {n_exp} experts x {width} neurons, {sum(live_n)} live, "
            f"{sum(kept)} kept ({100.0 * (1.0 - sum(kept) / float(n_exp * width)):.2f}% removed)")
    return {"full": width, "in_dim": int(gu_all.shape[2]), "live": live_n, "kept": kept}, mask, norms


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
    norms: dict[str, Any] = {}

    def _take(ex, key: str) -> None:
        if ex is None:
            return
        got = _scan_experts(ex, key, log)
        if got is not None:
            layers[key], masks[key], norms[key] = got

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
        MASKS: masks, NORMS: norms,
    }


def validate(plan: Any) -> dict:
    """Check the JSON part of a plan and return it; raises :class:`CleanDeadPlanError`."""
    from fitq.convert.clean_dead import BLOCK

    if not isinstance(plan, dict) or plan.get("format") != FORMAT:
        raise CleanDeadPlanError(f"not a clean-dead plan (expected format {FORMAT!r})")
    if plan.get("mode") not in ("zero", "empirical"):
        raise CleanDeadPlanError(f"clean-dead plan: mode {plan.get('mode')!r} is not 'zero' or 'empirical'")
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

    from fitq.convert.runtime.atomic import atomic_write_text
    from fitq.format.header import file_sha256

    p = Path(path)
    doc = {k: v for k, v in json_part(plan).items() if k != "masks_file"}
    validate(doc)
    tensors = {f"live.{k}": v for k, v in sorted((plan.get(MASKS) or {}).items())}
    tensors.update({f"structural.{k}": v for k, v in sorted((plan.get(STRUCTURAL) or {}).items())})
    if tensors:
        import torch
        from safetensors.torch import save_file

        norms = {f"norm.{k}": v.to(torch.float32).contiguous() for k, v in sorted((plan.get(NORMS) or {}).items())}

        mp = masks_path(p)
        mp.parent.mkdir(parents=True, exist_ok=True)
        tmp = mp.with_name(f".{mp.name}.{os.getpid()}.tmp")
        try:
            save_file({**{k: v.to(torch.uint8).contiguous() for k, v in tensors.items()}, **norms}, str(tmp))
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
    structural = {k[len("structural."):]: v for k, v in got.items() if k.startswith("structural.")}
    if structural:
        plan[STRUCTURAL] = structural
    norms = {k[len("norm."):]: v for k, v in got.items() if k.startswith("norm.")}
    if norms:
        plan[NORMS] = norms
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


def apply_shares(plan: dict, shares_path: Path | str, *, epsilon: float | None = None,
                 min_routed_tokens: int | None = None, weight_limit: float | None = None) -> dict:
    """Tighten a structural plan with the output shares of a calibration pass and return the new plan.

    ``shares_path`` holds ``share_max.<key>`` (F32 ``[E, I]``, the largest share of each neuron in its expert's
    output over the tokens routed to the expert) and ``tokens.<key>`` (I64 ``[E]``, those tokens). An expert loses
    the structurally live neurons that ``fitq.convert.clean_dead.marked`` marks at ``epsilon`` (default
    ``clean_dead.DEFAULT_EPSILON``) and ``weight_limit`` (``clean_dead.weight_limit``: a number, default
    ``clean_dead.DEFAULT_WEIGHT_LIMIT``; needs ``plan["norms"]``) with the token floor ``min_routed_tokens``
    (``clean_dead.min_tokens``: at least 1, default ``clean_dead.DEFAULT_MIN_TOKENS``). An expert below that floor,
    and every expert of a layer the file does not hold, keeps its structural result. Neurons are only ever removed,
    and no expert goes below one block.
    """
    import torch

    from fitq.convert import clean_dead as cd
    from fitq.convert.clean_dead_shares import CleanDeadSharesError, load_shares

    validate(json_part(plan))
    _check_masks(plan, "apply_shares")
    eps = cd.DEFAULT_EPSILON if epsilon is None else float(epsilon)
    if not 0.0 <= eps < float("inf"):
        raise CleanDeadPlanError(f"epsilon must be a finite number >= 0, got {epsilon!r}")
    try:
        limit, floor = cd.weight_limit(weight_limit), cd.min_tokens(min_routed_tokens)
    except cd.CleanDeadError as e:
        raise CleanDeadPlanError(str(e)) from None
    norms = plan.get(NORMS) or {}
    if any(k not in norms or tuple(norms[k].shape) != tuple(plan[MASKS][k].shape) for k in plan["layers"]):
        raise CleanDeadPlanError("the plan carries no norms of the experts' down columns, which the weight limit "
                                 "needs; scan the model again (a plan of an earlier version has none)")
    fp = Path(shares_path)
    if not fp.is_file():
        raise CleanDeadPlanError(f"output shares file {fp} not found")
    try:
        shares = load_shares(fp)      # the checks the converter applies to the same file
    except CleanDeadSharesError as e:
        raise CleanDeadPlanError(str(e)) from None
    layers: dict[str, dict] = {}
    masks: dict[str, Any] = {}
    unmeasured: list[str] = []
    below = removed = 0
    for key, lay in plan["layers"].items():
        base = plan[MASKS][key].to(torch.bool)
        n_exp, width = base.shape
        f, r = shares.get(key, (None, None))
        new = base.clone()
        if f is None:
            unmeasured.append(key)
        else:
            if tuple(f.shape) != (n_exp, width) or tuple(r.shape) != (n_exp,):
                raise CleanDeadPlanError(
                    f"{fp}: layer {key} needs share_max.{key} [{n_exp}, {width}] and tokens.{key} [{n_exp}]")
            for e in range(n_exp):
                below += int(r[e]) < floor
                new[e, cd.marked(f[e], base[e], epsilon=eps, tokens=int(r[e]), min_tokens=floor,
                                 down_norm=norms[key][e], weight_limit=limit)] = False
        removed += int(base.sum()) - int(new.sum())
        live_n = [int(n) for n in new.sum(dim=1).tolist()]
        layers[key] = {**lay, "live": live_n, "kept": [cd.BLOCK * cd.kept_blocks(n, width) for n in live_n]}
        masks[key] = new.to(torch.uint8)
    if plan["layers"] and len(unmeasured) == len(plan["layers"]):
        raise CleanDeadPlanError(f"{fp}: holds output shares for none of the plan's layers ({', '.join(unmeasured[:4])}, ...)")
    out = {k: v for k, v in json_part(plan).items() if k != "masks_file"}
    out.update(
        mode="empirical", layers=layers,
        empirical={
            "epsilon": eps,
            "weight_limit": limit,
            "experts_below_floor": below,
            "min_routed_tokens": floor,
            "neurons_removed": removed,
            "unmeasured_layers": unmeasured,
        },
    )
    out[MASKS] = masks
    out[STRUCTURAL] = {k: v.to(torch.uint8) for k, v in plan[MASKS].items()}
    if norms:
        out[NORMS] = norms
    return out


def structural_of(plan: dict) -> dict:
    """The structural (``zero``) plan an empirical plan was tightened from, rebuilt from its structural masks."""
    from fitq.convert import clean_dead as cd

    if plan.get("mode") != "empirical":
        return plan
    base = plan.get(STRUCTURAL)
    if not isinstance(base, dict) or any(
        k not in base or tuple(base[k].shape) != (len(lay["kept"]), lay["full"]) for k, lay in plan["layers"].items()
    ):
        raise CleanDeadPlanError(
            "an empirical clean-dead plan belongs to the output shares, limits and token floor it was made with, and this "
            "one carries no structural masks to start again from; use the clean_dead_plan.json of the scan")
    layers: dict[str, dict] = {}
    for key, lay in plan["layers"].items():
        live_n = [int(n) for n in base[key].sum(dim=1).tolist()]
        layers[key] = {**lay, "live": live_n, "kept": [cd.BLOCK * cd.kept_blocks(n, lay["full"]) for n in live_n]}
    out = {k: v for k, v in json_part(plan).items() if k not in ("masks_file", "empirical", PRICED)}
    out.update(mode="zero", layers=layers)
    out[MASKS] = {k: base[k] for k in layers}
    if plan.get(NORMS):
        out[NORMS] = plan[NORMS]
    return out


def _say(msg: str) -> None:
    import sys

    print(f"[fitq] --clean-dead: {msg}", file=sys.stderr, flush=True)


def for_allocation(plan: dict | str | Path, *, mode: str | None = None, sensitivity_dir: Path | str | None = None,
                   min_routed_tokens: int | None = None, size_target: bool = False, epsilon: float | None = None,
                   weight_limit: float | None = None, log: Callable[[str], None] | None = _say) -> dict:
    """The plan the allocator prices, from a plan or its file.

    ``mode=None``: the plan as it is (a caller that built the plan itself). A run that names its mode never takes an
    empirical plan as it is, because such a plan belongs to one share file, epsilon and token floor: it is
    reduced to its structural masks (:func:`structural_of`) and treated like the scan.

    ``mode="zero"``: the structural plan.

    ``mode="empirical"``: the returned plan has ``mode`` ``"empirical"`` and says in ``plan["priced_from"]`` which
    widths it holds. Without a sensitivity directory they are the structural widths: the bound no conversion
    exceeds. With one (its share file must exist) the structural plan is tightened with the output shares the
    sensitivity stage wrote there (:func:`apply_shares` at ``epsilon`` and ``weight_limit``) and written beside a
    plan file as ``clean_dead_plan.empirical.json``: an estimate that can be off in both directions, since the
    converter judges by the larger share of two measurements and applies the token floor to the tokens of its own
    pass. ``size_target`` (the request is a size, the target for the GPU weight bytes): the size is filled from the
    same estimate, so the package can end slightly above or below it; the log says so.
    """
    src = None if isinstance(plan, dict) else Path(plan)
    if mode is None:
        return plan if src is None else read(src)
    tighten = mode == "empirical" and sensitivity_dir is not None
    doc = plan if src is None else read(src, masks=tighten)
    if doc.get("mode") == "empirical":
        doc = structural_of(doc if src is None or tighten else read(src, masks=True))
        if log is not None:
            log("the plan given was tightened with output shares of another run; starting again from its structural "
                "widths")
    if mode != "empirical":
        return doc
    bound = {**doc, "mode": "empirical", PRICED: BOUND}
    if not tighten:
        return bound
    sens = Path(sensitivity_dir)
    fired = (sens if sens.is_dir() else sens.parent) / SHARES_FILE
    if not fired.is_file():
        raise CleanDeadPlanError(
            f"--clean-dead empirical: the sensitivity stage did not write {fired}, so the output shares of the "
            "neurons are not known (run the sensitivity stage with --clean-dead empirical, or use --clean-dead zero)")
    out = apply_shares(doc, fired, epsilon=epsilon, min_routed_tokens=min_routed_tokens, weight_limit=weight_limit)
    out[PRICED] = ESTIMATE
    if log is not None:
        log("empirical: sized from the sensitivity stage's output shares. This is an estimate in both directions: "
            "the conversion judges by the larger share of that stage and its own pass, and it applies the token floor "
            "to the tokens of its own pass, so the package can be larger or smaller than planned (never larger than "
            "with --clean-dead zero)"
            + (". A --size target is filled from this estimate, so the package can end slightly above or below it"
               if size_target else ""))
    if src is not None and src.is_file() and str(src) not in _PENDING:      # not in a dry run
        write(out, src.with_name(EMPIRICAL_PLAN_NAME))
    return out


def _shares_digest(path: Path | str | None) -> str | None:
    """Digest of the sensitivity stage's share file at ``path`` (the file or its directory), ``None`` when not
    there."""
    from fitq.convert.clean_dead_shares import CleanDeadSharesError, file_digest

    try:
        return file_digest(path)
    except (CleanDeadSharesError, OSError):
        return None


def plan_map_record(cfg: dict, summary: dict) -> dict:
    """What the allocation after the sensitivity stage leaves in its result file for cleaning: for ``empirical``,
    the digest of the share file it read (:func:`check_resume` compares it). Empty otherwise."""
    if cfg.get("clean_dead_plan") is not None and cfg.get("clean_dead_mode") == "empirical":
        return {"shares_sha256": _shares_digest(cfg.get("sensitivity_dir"))}
    return {}


def check_resume(plan: dict, state: dict, *, error_cls: type[Exception] = ValueError) -> None:
    """Before ``fitq quantize`` skips finished stages of an ``empirical`` run: is the sensitivity stage's share file
    still the one those stages read? The plan names the file by its path only.

    A package in the output folder that was converted with another share file is refused: it would be taken as this
    run's result. So is a finished conversion whose package does not say which file it used. A finished allocation
    made from another file is set back to pending in ``state`` (it runs again, from the file that is there now, and
    the conversion after it reads the same one); a conversion that was already under way with the old file then
    refuses to continue by its own resume identity.
    """
    import sys

    from fitq.format.container import MANIFEST_NAME

    stages = {s["name"]: s for s in plan.get("stages") or ()}
    argv = [str(x) for x in (stages.get("convert") or {}).get("argv") or ()]
    if "--clean-dead-shares" not in argv:
        return
    src = argv[argv.index("--clean-dead-shares") + 1]
    now = _shares_digest(src)

    def recorded(path: Path, *keys: str):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        for k in keys:
            doc = doc.get(k) if isinstance(doc, dict) else None
        return doc

    def done(name: str) -> bool:
        return ((state.get("stages") or {}).get(name) or {}).get("state") == "done"

    manifest = Path(plan["out"]) / MANIFEST_NAME
    used = recorded(manifest, "meta", "recipe", "clean_dead", "shares_sha256")
    if (done("convert") or manifest.is_file()) and not isinstance(used, str):
        raise error_cls(
            f"--clean-dead empirical: the package in {plan['out']} does not say which output shares it was converted "
            f"with (no readable digest in {manifest.name}), so it cannot be taken as this run's result; start again "
            "with a new --out and --work")
    if used is not None and used != now:
        raise error_cls(
            f"--clean-dead empirical: the package in {plan['out']} was converted with other output shares than {src} "
            f"holds now ({str(used)[:12]}, now {str(now)[:12]}); put the file back, or start again with a new --out "
            "and --work")
    if done("plan_map") and "plan_map" in stages:
        planned = recorded(Path(stages["plan_map"]["config"]["out_result"]), "shares_sha256")
        if planned != now:
            state["stages"]["plan_map"] = {"state": "pending", "rc": None}
            print(f"[fitq quantize] --clean-dead empirical: the output shares in {src} are not the ones the allocation "
                  f"was made from ({str(planned)[:12]}, now {str(now)[:12]}); stage plan_map runs again",
                  file=sys.stderr, flush=True)


def convert_argv(argv: list[str], opts: dict, stages: list[dict], model_dir: Path | str | None = None, *,
                 capture_shards: int = 1, error_cls: type[Exception] = ValueError) -> list[str]:
    """The converter's arguments of :func:`prepare_quantize`, completed once the stages of the run are known.

    ``--clean-dead empirical`` adds where the sensitivity stage's output shares are (``--sensitivity DIR``) or will
    be (the directory this run's sensitivity stage writes, taken from its ``plan_map`` stage), and epsilon and the
    token floor when given. A run without either has no first measurement and is refused.

    A conversion with ``capture_shards`` > 1 (several GPUs) captures every layer in slices, and the expert
    statistics merged from slices do not carry output shares: ``empirical`` is refused. ``--record-shares`` is a
    request to the sensitivity stage alone, and refused when the run has none.
    """
    empirical = str(opts.get("clean_dead") or "none") == "empirical"
    sens = given_shares_dir(opts, model_dir, capture_shards=capture_shards, error_cls=error_cls)
    if opts.get("record_shares") and not any(s.get("name") == "sensitivity" for s in stages):
        raise error_cls("--record-shares: this run has no sensitivity stage to record in")
    if not empirical:
        return argv
    if sens is None:
        sens = next((s["config"]["sensitivity_dir"] for s in stages
                     if s.get("name") == "plan_map" and (s.get("config") or {}).get("sensitivity_dir")), None)
        if sens is None:
            raise error_cls(
                "--clean-dead empirical needs the output shares of a sensitivity stage, and this run has none (its "
                f"widths are fixed); pass --sensitivity DIR with {SHARES_FILE}, or use --clean-dead zero")
    floor, eps, limit = (opts.get(f"clean_dead_{k}") for k in ("min_tokens", "epsilon", "weight_limit"))
    return [*argv, "--clean-dead-shares", str(sens),
            *(["--clean-dead-epsilon", repr(float(eps))] if eps is not None else []),
            *(["--clean-dead-weight-limit", str(limit)] if limit is not None else []),
            *(["--clean-dead-min-tokens", str(int(floor))] if floor is not None else [])]


def given_shares_dir(opts: dict, model_dir: Path | str | None, *, capture_shards: int = 1,
                     error_cls: type[Exception] = ValueError) -> Path | None:
    """What ``--clean-dead empirical`` can be refused for without reading a weight: a conversion in several capture
    shards, and a ``--sensitivity DIR`` without a readable share file. Returns that directory (``None`` when the
    run measures the shares itself, or for another mode)."""
    if str(opts.get("clean_dead") or "none") != "empirical":
        return None
    if int(capture_shards) > 1:
        raise error_cls(f"--clean-dead empirical: the conversion runs with {int(capture_shards)} capture shards, and "
                        "the expert statistics merged from capture slices do not carry the output shares; give one "
                        "GPU (--gpus)")
    sens = opts.get("sensitivity")
    if sens is None:
        return None
    from fitq.convert.clean_dead_shares import CleanDeadSharesError, check_file
    from fitq.stats_repo import StatsRepoError, resolve_stats_repo_sensitivity

    try:
        sens = resolve_stats_repo_sensitivity(sens, model_dir=model_dir)
    except StatsRepoError as e:
        raise error_cls(str(e)) from None
    sens = sens if sens.is_dir() else sens.parent
    if not (sens / SHARES_FILE).is_file():
        raise error_cls(f"--clean-dead empirical: --sensitivity {sens} holds no {SHARES_FILE} (run its sensitivity "
                        "stage with --record-shares, or use --clean-dead zero)")
    try:
        check_file(sens)
    except CleanDeadSharesError as e:
        raise error_cls(f"--clean-dead empirical: --sensitivity: {e}") from None
    return sens


def prepare_quantize(a, opts: dict, model_dir: Path, work_dir: Path, *, is_moe: bool, needs_plan: bool,
                     all_roles_pinned: bool, drafter: bool, capture_shards: int = 1,
                     error_cls: type[Exception] = ValueError) -> list[str]:
    """``--clean-dead`` in ``fitq quantize``: return the converter's arguments and, when the run allocates widths
    (``needs_plan``), put the plan's file into ``opts["clean_dead_plan"]`` for every allocation of the run.

    The plan in the work directory is reused when it was scanned from the same weights;
    otherwise the weights are scanned and the plan is written (a dry run keeps it in memory). Cleaning off: no
    arguments, nothing read, nothing written.

    Whatever can be refused without reading weights is refused first (:func:`given_shares_dir`, and ``--heal`` /
    ``--eval``, which read every expert of a layer at one width: with ``empirical`` the conversion decides the
    widths, so they are refused with it; with ``zero`` they are refused as soon as the scan shows a narrower expert).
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
    if after and mode == "empirical":
        raise error_cls(wide.format("can make", "them" if len(after) > 1 else "it"))
    given_shares_dir(opts, model_dir, capture_shards=capture_shards, error_cls=error_cls)
    argv = ["--clean-dead", mode]
    if not needs_plan:
        return argv
    if mode == "empirical" and opts.get("sensitivity") is None and all_roles_pinned:
        raise error_cls(
            "--clean-dead empirical needs the sensitivity stage of this run (or --sensitivity DIR with "
            f"{SHARES_FILE}); a run with every role pinned has none, use --clean-dead zero")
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
        ) and stored.get(NORMS):      # a plan of a version without the down-column norms is scanned again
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

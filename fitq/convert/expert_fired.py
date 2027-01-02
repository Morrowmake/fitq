# SPDX-License-Identifier: Apache-2.0
"""Which routed-expert neurons fired on the calibration tokens.

Neuron ``j`` of routed expert ``e`` fired when its activation ``h_j`` was non-zero for at least one token the router
sent to ``e``. The flag is taken from the activation itself, in the dtype the forward computes it
(:meth:`FiredAccum.note`): one comparison, no tolerance. It is never derived from a sum of squares, because the
square of a tiny activation underflows to zero and a live neuron would look dead.

The flags only feed the report of :mod:`fitq.convert.dead_neurons`; no result depends on them. The converter reduces
those of each statistics pass to one count per expert (:func:`keep`: small JSON files in ``<work>/expert_fired/``),
and :func:`collect` moves the counts into the report's own state and deletes that folder. Only a shard of the
sensitivity stage writes flags to disk, for its merge (:func:`side_file`). Stored flags are bit-packed along the
neurons (:func:`pack`). Statistics that come without flags (written by an older version, or merged from capture
slices) leave their layer unrecorded; they are never read as "nothing fired".
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from fitq.convert import dead_neurons
from fitq.convert.runtime.atomic import atomic_write_bytes, atomic_write_json

WORK_DIR = "expert_fired"   # in the converter's work directory, until the counts are collected


def pack(mask: torch.Tensor) -> torch.Tensor:
    """Bool ``[E, I]`` as uint8 ``[E, ceil(I / 8)]`` (``np.packbits``, the first neuron in the highest bit)."""
    return torch.from_numpy(np.packbits(mask.cpu().numpy(), axis=1))


def unpack(bits: torch.Tensor, width: int) -> torch.Tensor:
    """The bool ``[E, width]`` of :func:`pack`."""
    return torch.from_numpy(np.unpackbits(bits.numpy(), axis=1, count=int(width)).astype(bool))


def min_tokens(d_in: int) -> int:
    """Routed tokens an expert of input width ``d_in`` must have seen before its silent neurons are counted."""
    return 2 * int(d_in)


class FiredAccum:
    """``fired [n, I]`` ("activation != 0 at least once") and ``routed [n]`` (really routed tokens) of ``n`` experts
    with input width ``d_in``. ``fired`` is None once a part of the statistics came without flags. Neurons given as
    ``dead`` (bool ``[n, I]``, dead by their weights) are flagged from the start, so that they are not counted."""

    def __init__(self, n: int, width: int, d_in: int, dead: torch.Tensor | None = None):
        self.fired = torch.zeros((int(n), int(width)), dtype=torch.bool) if dead is None else dead.clone()
        self.routed = torch.zeros(int(n), dtype=torch.long)
        self.floor = min_tokens(d_in)

    @torch.no_grad()
    def note(self, j: int, h: torch.Tensor, *, routed: bool = True) -> None:
        """``h`` ``[tokens, I]``: the activations of the tokens of expert ``j`` in one call, as computed.
        ``routed=False``: coverage top-up rows, which set flags and are not counted as routed tokens."""
        if self.fired is None or h.shape[0] == 0:
            return
        if self.fired.device != h.device:
            self.fired = self.fired.to(h.device)
            self.routed = self.routed.to(h.device)
        self.fired[j].logical_or_(h.any(dim=0))   # 2 kernels, no [tokens, I] temporary
        if routed:
            self.routed[j] += int(h.shape[0])

    @torch.no_grad()
    def note_sorted(
        self,
        h: torch.Tensor,
        counts,
        *,
        first: int = 0,
        valid: torch.Tensor | None = None,
        routed: bool = True,
        expert_mask: torch.Tensor | None = None,
    ) -> None:
        """``h`` ``[rows, I]`` holds the tokens of experts ``first, first + 1, ...`` back to back, ``counts`` rows
        each. ``valid`` (bool ``[rows]``): rows that are real tokens; the others are neither flagged nor counted.
        ``expert_mask`` (bool ``[len(counts)]``): optional per-expert inclusion mask. Vectorized without per-expert
        loops, boolean-mask indexing, or device-to-host syncs."""
        if self.fired is None or h.shape[0] == 0:
            return
        dev = h.device
        if self.fired.device != dev:
            self.fired = self.fired.to(dev)
            self.routed = self.routed.to(dev)
        if torch.is_tensor(counts):
            counts_t = counts.to(device=dev, dtype=torch.long).reshape(-1)
        else:
            counts_t = torch.as_tensor(counts, dtype=torch.long, device=dev).reshape(-1)
        n_exp = int(counts_t.shape[0])
        if n_exp == 0:
            return
        offs = torch.zeros(n_exp + 1, dtype=torch.long, device=dev)
        torch.cumsum(counts_t, dim=0, out=offs[1:])
        vm = None
        if valid is not None:
            vm = valid if (valid.device == dev and valid.dtype == torch.bool) else valid.to(device=dev, dtype=torch.bool)
            vm = vm.reshape(-1)
        em = None
        if expert_mask is not None:
            em = (
                expert_mask
                if (expert_mask.device == dev and expert_mask.dtype == torch.bool)
                else expert_mask.to(device=dev, dtype=torch.bool)
            ).reshape(-1)
        end = int(first) + n_exp
        if int(h.shape[1]) > 0:
            src = h if h.is_floating_point() else (h != 0).to(torch.float32)
            if vm is not None:
                src = torch.where(vm[:, None], src, src.new_zeros(()))
            src = src.contiguous()
            hi = torch.segment_reduce(src, "max", offsets=offs, axis=0, unsafe=True, initial=0.0)
            lo = torch.segment_reduce(src, "min", offsets=offs, axis=0, unsafe=True, initial=0.0)
            hit = (hi != 0) | (lo != 0)
            if em is not None:
                hit.logical_and_(em[:, None])
            self.fired[int(first):end].logical_or_(hit)
        if routed:
            if vm is not None:
                cs = torch.zeros(int(h.shape[0]) + 1, dtype=torch.long, device=dev)
                torch.cumsum(vm, dim=0, dtype=torch.long, out=cs[1:])
                add_c = cs.index_select(0, offs).diff()
            else:
                add_c = counts_t
            if em is not None:
                add_c = add_c * em.to(dtype=torch.long)
            self.routed[int(first):end].add_(add_c)

    def state(self) -> dict | None:
        """CPU copy for a saved statistics state, with packed flags (None: no flags)."""
        if self.fired is None:
            return None
        return {"fired": pack(self.fired), "width": int(self.fired.shape[1]), "routed": self.routed.detach().cpu().clone(),
                "floor": self.floor}

    def load(self, state) -> "FiredAccum":
        """Replace the contents with a saved :meth:`state`; a state without flags leaves nothing to record."""
        self.fired = self.routed = None
        if isinstance(state, dict):
            self.fired, self.routed = unpack(state["fired"], state["width"]), state["routed"].clone()
            self.floor = int(state["floor"])
        return self


def rows(state: dict | None, ids) -> dict | None:
    """The experts ``ids`` of a whole-layer :meth:`FiredAccum.state`."""
    if state is None:
        return None
    idx = torch.as_tensor([int(e) for e in ids], dtype=torch.long)
    return {**state, "fired": state["fired"][idx], "routed": state["routed"][idx]}


def never_fired(state: dict, dead: torch.Tensor | None = None) -> list[int | None]:
    """Per expert of a :meth:`FiredAccum.state`: the neurons without a flag that are not ``dead`` by their weights;
    None for an expert with fewer routed tokens than the floor, which is not judged."""
    silent = ~unpack(state["fired"], state["width"])
    if dead is not None:
        silent &= ~dead
    return [n if r >= state["floor"] else None for n, r in zip(silent.sum(dim=1).tolist(), state["routed"].tolist())]


def counts(never: list[int | None], floor: int) -> dict:
    """What the report says about the experts of a layer with these :func:`never_fired` counts."""
    judged = [n for n in never if n is not None]
    return {"never_fired": sum(judged), "experts_below_floor": len(never) - len(judged), "min_tokens": int(floor)}


def write(path: Path, tensors: dict, metadata: dict | None = None) -> None:
    """Write ``path`` atomically; with nothing to write, remove it (an earlier run's file would look current)."""
    from safetensors.torch import save

    if not tensors:
        return path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, save({k: torch.as_tensor(v).cpu().contiguous() for k, v in tensors.items()}, metadata))


# ---------------------------------------------------------------------------------------------------------- converter
def start(log, work, todo, recording: dict, *, resumed: bool, quiet: bool) -> dead_neurons.Report:
    """The report of a conversion of the layers ``todo``. A new one starts without the counts of an earlier one in the
    same work directory; ``recording``: the layer entries of a ``--round-from`` recording, which bring theirs."""
    rep = dead_neurons.Report(log, work, resumed=resumed, quiet=quiet)
    if not resumed:
        shutil.rmtree(Path(work) / WORK_DIR, ignore_errors=True)
    for l in todo if recording else ():
        rep.restore(dead_neurons.label(l), recording.get(f"L{l:03d}", {}))
    return rep


def keep(work, label: str, ex, ids, state: dict | None) -> None:
    """Keep the counts of a statistics pass over experts ``ids`` of the block ``label`` (``dead_neurons.label``). A
    later pass replaces the counts of the experts it covers."""
    gu, dn = getattr(ex, "gate_up_proj", None), getattr(ex, "down_proj", None)
    if work is None or state is None or not ids or not (torch.is_tensor(gu) and torch.is_tensor(dn)):
        return
    m = dead_neurons.masks(gu, dn, ids=ids)
    if m is None:
        return
    path = Path(work) / WORK_DIR / f"{label.replace(' ', '.')}.from{int(ids[0]):04d}.json"
    never = json.loads(path.read_text(encoding="utf-8"))["never_fired"] if path.is_file() else {}
    never.update(zip((str(int(e)) for e in ids), never_fired(state, m[0] | m[1])))
    atomic_write_json(path, {"block": label, "experts": int(dn.shape[0]), "width": int(dn.shape[2]),
                             "min_tokens": int(state["floor"]), "never_fired": never})


def collect(work, rep: dead_neurons.Report) -> None:
    """Move the kept counts of every block of which each expert was seen into ``rep``, which saves them in the work
    directory, then delete their folder. A run that stops in between collects the same counts again."""
    blocks: dict[str, list] = {}
    for p in sorted((Path(work) / WORK_DIR).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        blk = blocks.setdefault(d["block"], [d["experts"], d.get("width"), d["min_tokens"], {}])
        if blk[1] is None and d.get("width") is not None:
            blk[1] = d["width"]
        blk[3].update(d["never_fired"])
    for label, (experts, width, floor, never) in blocks.items():
        if len(never) == experts:
            rep.fired(label, counts(list(never.values()), floor), experts=experts, width=width)
    shutil.rmtree(Path(work) / WORK_DIR, ignore_errors=True)


# -------------------------------------------------------------------------------------------------- sensitivity stage
def checkpoint(accs: dict | None, rep) -> dict | None:
    """What a chunk checkpoint keeps of the accumulators ``accs`` and the ``dead_neurons.Report`` ``rep``."""
    return None if accs is None else {"accs": {ls: a.state() for ls, a in accs.items()}, "seen": dict(rep.seen)}


def resume(saved, rep) -> dict | None:
    """The accumulators of a :func:`checkpoint`, with its layers put back into ``rep``; None when the checkpoint
    has no flags (its rows are lost to the record)."""
    if not isinstance(saved, dict):
        return None
    rep.seen.update(saved["seen"])
    return {ls: FiredAccum(0, 0, 0).load(st) for ls, st in saved["accs"].items()}


def side_file(result, name: str = "expert_fired") -> Path:
    """The side file ``name`` of a stage result: ``<name>.safetensors`` beside ``sensitivity.json``, and
    ``<stem>.<name>.safetensors`` beside any other result (a shard's ``shard_<i>_of_<n>.json``)."""
    p = Path(result)
    if p.is_dir():
        p = next(iter(sorted(p.glob("shard_*_of_*.json")) or sorted(p.glob("*.json"))), p / "sensitivity.json")
    return p.with_name(f"{name}.safetensors" if p.stem == "sensitivity" else f"{p.stem}.{name}.safetensors")


def finish(result, accs: dict | None, rep, log) -> None:
    """End of a sensitivity run that writes ``result``, with the accumulators ``accs`` (layer -> :class:`FiredAccum`,
    made with the layer's dead neurons; None: lost on a resume) and its ``dead_neurons.Report`` ``rep``. A run over
    every row reports to ``log``. A shard (``log`` None) writes its flags for the merge: ``fired.<l>`` packed,
    ``routed.<l>`` int64 ``[E]``, and in the metadata the weight counts and each layer's width and token floor."""
    from safetensors.torch import save

    states = {ls: a.state() for ls, a in sorted((accs or {}).items()) if a.fired is not None and bool(a.routed.any())}
    if log is not None:
        return _report(rep, states, log)
    path = side_file(result)
    if not states:   # an earlier run's file would look current
        return path.unlink(missing_ok=True)
    atomic_write_bytes(path, save({f"{k}.{ls}": st[k] for ls, st in states.items() for k in ("fired", "routed")}, {
        "seen": json.dumps(rep.seen, sort_keys=True),
        "layers": json.dumps({ls: {k: st[k] for k in ("width", "floor")} for ls, st in states.items()}, sort_keys=True)}))


def merge(shards, log) -> None:
    """Report the union of the side files of a sharded sensitivity run (flags OR-ed, routed tokens added). Unless
    every shard has its file there is no report."""
    from safetensors import safe_open

    paths = [side_file(s) for s in shards]
    if not paths or not all(p.is_file() for p in paths):
        return
    states: dict[str, dict] = {}
    rep = dead_neurons.Report(log, quiet=True)
    for p in paths:
        with safe_open(str(p), framework="pt") as f:
            rep.seen.update(json.loads(f.metadata()["seen"]))
            for ls, dims in json.loads(f.metadata()["layers"]).items():
                st = {**dims, **{k: f.get_tensor(f"{k}.{ls}") for k in ("fired", "routed")}}
                if ls in states:
                    st["fired"] |= states[ls]["fired"]
                    st["routed"] += states[ls]["routed"]
                states[ls] = st
    _report(rep, states, log)


def _report(rep, states: dict, log) -> None:
    for ls, st in states.items():
        rep.fired(dead_neurons.label(int(ls)), counts(never_fired(st), st["floor"]))
    for line in rep.lines():
        log(line)

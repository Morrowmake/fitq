# SPDX-License-Identifier: Apache-2.0
"""Which routed-expert neurons fired on the calibration tokens.

Neuron ``j`` of routed expert ``e`` fired when its activation ``h_j`` was non-zero for at least one token the router
sent to ``e``. The flag is taken from the activation itself, in the dtype the forward computes it
(:meth:`FiredAccum.note`): one comparison, no tolerance. It is never derived from a sum of squares, because the
square of a tiny activation underflows to zero and a live neuron would look dead.

The flags only feed the report of :mod:`fitq.convert.dead_neurons` (:func:`counts`). The sensitivity stage writes them
to ``expert_fired.safetensors`` beside its result (:func:`side_file`; per layer ``l``: ``fired.<l>`` and ``dead.<l>`` bool
``[E, I]``, ``routed.<l>`` int64 ``[E]``, ``min_tokens.<l>``); the converter keeps those of every statistics pass in
``<work>/expert_fired/``. Statistics that come without flags (written by an older version, or merged from capture
slices) leave their layer unrecorded; they are never read as "nothing fired".
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from fitq.convert import dead_neurons
from fitq.convert.runtime.atomic import atomic_write_bytes

FILE_NAME = "expert_fired.safetensors"
WORK_DIR = "expert_fired"   # in the converter's work directory: one file per statistics pass


def min_tokens(d_in: int) -> int:
    """Routed tokens an expert of input width ``d_in`` must have seen before its silent neurons are counted."""
    return 2 * int(d_in)


class FiredAccum:
    """``fired [n, I]`` ("activation != 0 at least once") and ``routed [n]`` (really routed tokens) of ``n`` experts
    with input width ``d_in``. ``fired`` is None once a part of the statistics came without flags."""

    def __init__(self, n: int, width: int, d_in: int):
        self.fired = torch.zeros((int(n), int(width)), dtype=torch.bool)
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
        self.fired[j] |= (h.amax(dim=0) != 0) | (h.amin(dim=0) != 0)   # some h != 0, without a [tokens, I] temporary
        if routed:
            self.routed[j] += int(h.shape[0])

    def note_sorted(self, h: torch.Tensor, counts, *, first: int = 0, valid: torch.Tensor | None = None) -> None:
        """``h`` ``[rows, I]`` holds the tokens of experts ``first, first + 1, ...`` back to back, ``counts`` rows
        each. ``valid`` (bool ``[rows]``): rows that are real tokens; the others are neither flagged nor counted."""
        s = 0
        for k, c in enumerate(counts):
            rows = h[s:s + int(c)]
            self.note(first + k, rows if valid is None else rows[valid[s:s + int(c)]])
            s += int(c)

    def state(self) -> dict | None:
        """CPU copy for a saved statistics state (None: no flags)."""
        if self.fired is None:
            return None
        return {"fired": self.fired.cpu().clone(), "routed": self.routed.clone(), "floor": self.floor}

    def load(self, state) -> "FiredAccum":
        """Replace the contents with a saved :meth:`state`; a state without flags leaves nothing to record."""
        self.fired = self.routed = None
        if isinstance(state, dict):
            self.fired, self.routed, self.floor = state["fired"].clone(), state["routed"].clone(), int(state["floor"])
        return self


def rows(state: dict | None, ids) -> dict | None:
    """The experts ``ids`` of a whole-layer :meth:`FiredAccum.state`."""
    if state is None:
        return None
    idx = torch.as_tensor([int(e) for e in ids], dtype=torch.long)
    return {"fired": state["fired"][idx], "routed": state["routed"][idx], "floor": state["floor"]}


def counts(fired: torch.Tensor, routed: torch.Tensor, dead: torch.Tensor, floor) -> dict:
    """What the report says about experts with these flags: among those with at least ``floor`` routed tokens, the
    neurons that never fired and are not dead by their weights (``dead``: ``dead_neurons.masks``); the experts
    below the floor are not judged."""
    judged = routed.cpu() >= int(floor)
    return {"never_fired": int((~fired.cpu() & ~dead.cpu())[judged].sum()),
            "experts_below_floor": int((~judged).sum()), "min_tokens": int(floor)}


def side_file(result, name: str = "expert_fired") -> Path:
    """The side file ``name`` of a stage result: ``<name>.safetensors`` beside ``sensitivity.json``, and
    ``<stem>.<name>.safetensors`` beside any other result (a shard's ``shard_<i>_of_<n>.json``), so that shards
    written to one directory keep their own. A directory stands for its result as in ``merge_fisher_shards``."""
    p = Path(result)
    if p.is_dir():
        p = (sorted(p.glob("shard_*_of_*.json")) or sorted(p.glob("*.json")) or [p / "sensitivity.json"])[0]
    return p.with_name(f"{name}.safetensors" if p.stem == "sensitivity" else f"{p.stem}.{name}.safetensors")


def _write(path: Path, tensors: dict, metadata: dict | None = None) -> None:
    """Write ``path`` atomically; with nothing to write, remove it (an earlier run's file would look current)."""
    from safetensors.torch import save

    if not tensors:
        return path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, save({k: torch.as_tensor(v).cpu().contiguous() for k, v in tensors.items()}, metadata))


# ---------------------------------------------------------------------------------------------------------- converter
def forget(work) -> None:
    """A new conversion starts without the observations of an earlier one in the same work directory."""
    shutil.rmtree(Path(work) / WORK_DIR, ignore_errors=True)


def keep(work, rk: str, ex, ids, state: dict | None) -> None:
    """Keep what a statistics pass saw of experts ``ids`` of the block with rotation key prefix ``rk`` (``"L<l>"`` /
    ``"MTP"``). A pass over the same experts replaces the earlier one."""
    gu, dn = getattr(ex, "gate_up_proj", None), getattr(ex, "down_proj", None)
    if work is None or state is None or not ids or not (torch.is_tensor(gu) and torch.is_tensor(dn)):
        return
    m = dead_neurons.masks(gu[list(ids)], dn[list(ids)])
    if m is not None:
        _write(Path(work) / WORK_DIR / f"{rk}.{int(ids[0]):04d}.safetensors", {
            "ids": torch.tensor([int(e) for e in ids]), "experts": int(ex.down_proj.shape[0]), "fired": state["fired"],
            "routed": state["routed"], "dead": m[0] | m[1], "min_tokens": int(state["floor"])})


def kept(work) -> dict[str, dict]:
    """``{"layer <l>" / "MTP": counts}`` of the blocks of which every expert was seen by a statistics pass."""
    from safetensors.torch import load_file

    by: dict[str, dict] = {}
    for p in sorted((Path(work) / WORK_DIR).glob("*.safetensors")) if work is not None else ():
        t = load_file(str(p))
        got = by.setdefault(p.name.split(".")[0], {})
        got.update({int(e): (int(t["experts"]), t["fired"][i], t["routed"][i], t["dead"][i], int(t["min_tokens"]))
                    for i, e in enumerate(t["ids"])})
    out = {}
    for rk, got in by.items():
        n, _, _, _, floor = next(iter(got.values()))
        if len(got) == n:
            fired, routed, dead = (torch.stack([v[i] for v in got.values()]) for i in (1, 2, 3))
            out[f"layer {int(rk[1:])}" if rk[1:].isdigit() else rk] = counts(fired, routed, dead, floor)
    return out


# -------------------------------------------------------------------------------------------------- sensitivity stage
def _save(path: Path, layers: dict, seen: dict, log) -> None:
    """Write ``{l: (fired, routed, dead, min_tokens)}`` and the weight counts ``seen`` of ``dead_neurons.Report``
    to ``path`` (no layers: no file); ``log`` (a run over every calibration row): report them."""
    tensors = {f"{k}.{ls}": v for ls, vs in layers.items() for k, v in zip(("fired", "routed", "dead", "min_tokens"), vs)}
    _write(path, tensors, {"layers": json.dumps(seen, sort_keys=True)})
    if log is not None:
        rep = dead_neurons.Report(log, quiet=True)
        rep.seen, rep.fired = seen, {f"layer {ls}": counts(*vs) for ls, vs in layers.items()}
        for line in rep.lines():
            log(line)


def checkpoint(accs: dict | None, rep) -> dict | None:
    """What a chunk checkpoint keeps of the accumulators ``accs`` and the ``dead_neurons.Report`` ``rep``."""
    return None if accs is None else {"accs": {ls: a.state() for ls, a in accs.items()}, "seen": dict(rep.seen),
                                      "masks": dict(rep.masks)}


def resume(saved, rep) -> dict | None:
    """The accumulators of a :func:`checkpoint`, with its layers put back into ``rep``; None when the checkpoint
    has no flags (its rows are lost to the record)."""
    if not isinstance(saved, dict):
        return None
    rep.seen.update(saved["seen"])
    rep.masks.update(saved["masks"])
    return {ls: FiredAccum(0, 0, 0).load(st) for ls, st in saved["accs"].items()}


def finish(result, accs: dict | None, rep, log) -> None:
    """End of a sensitivity run that writes ``result``, with the accumulators ``accs`` (layer ->
    :class:`FiredAccum`; None: lost on a resume) and its ``dead_neurons.Report`` ``rep``. ``log`` is None for a
    shard: the merge reports."""
    layers = {ls: (a.fired, a.routed, rep.masks[f"layer {ls}"], a.floor)
              for ls, a in sorted((accs or {}).items()) if a.fired is not None and f"layer {ls}" in rep.masks}
    _save(side_file(result), layers, rep.seen, log)


def merge(shards, out_dir, log) -> None:
    """Union of the side files of a sharded sensitivity run (flags OR-ed, routed tokens added), written beside the
    merged result in ``out_dir`` and reported. Unless every shard has its file there is none, and no report."""
    from safetensors import safe_open

    paths, dest = [side_file(s) for s in shards], side_file(Path(out_dir) / "sensitivity.json")
    if not paths or not all(p.is_file() for p in paths):
        return _write(dest, {})
    layers: dict[str, tuple] = {}
    for p in paths:
        with safe_open(str(p), framework="pt") as f:
            seen = json.loads(f.metadata()["layers"])
            for ls in sorted(k[len("fired."):] for k in f.keys() if k.startswith("fired.")):
                fired, routed, dead, floor = (f.get_tensor(f"{k}.{ls}") for k in ("fired", "routed", "dead", "min_tokens"))
                if ls in layers:
                    fired, routed = fired | layers[ls][0], routed + layers[ls][1]
                layers[ls] = (fired, routed, dead, floor)
    _save(dest, layers, seen, log)

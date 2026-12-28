# SPDX-License-Identifier: Apache-2.0
"""Report routed-expert neurons that are dead by their weights.

An expert computes ``y = sum_j down[:, j] * h_j``, with ``h_j`` made from row ``j`` of ``up`` (and of ``gate``
when the expert is gated). Two facts can be read off the source weights without running the model
(``-0.0`` counts as zero):

* ``zero_down``: column ``j`` of ``down`` is all zero. The neuron adds nothing to the output, whatever the
  activation function is.
* ``zero_in``: the column is not zero, but row ``j`` of ``up`` or of ``gate`` is. The neuron ignores its input;
  whether it is inert depends on the activation function, so it is counted on its own.

Nothing is changed and nothing is reported for a layer without such neurons.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

STATE_NAME = "dead_neurons.json"   # in the converter's work directory: the counts of every layer seen so far
NOT_SCANNED = "not scanned"        # a layer taken from a recording made before these counts existed


@torch.no_grad()
def scan(ex, *, chunk: int = 16) -> dict | None:
    """Counts for one layer's experts module, or None when it has none or its experts are not stacked tensors
    (``gate_up_proj`` ``[E, I or 2I, D]``, ``down_proj`` ``[E, D, I]``)."""
    gu, dn = getattr(ex, "gate_up_proj", None), getattr(ex, "down_proj", None)
    if not (torch.is_tensor(gu) and torch.is_tensor(dn) and gu.dim() == 3 and dn.dim() == 3):
        return None
    E, I = int(dn.shape[0]), int(dn.shape[2])
    halves = int(gu.shape[1]) // I if I else 0
    if E == 0 or int(gu.shape[0]) != E or halves not in (1, 2) or int(gu.shape[1]) != halves * I:
        return None
    zero_down = zero_in = experts = 0
    for e0 in range(0, E, chunk):
        no_out = ~(dn[e0:e0 + chunk] != 0).any(dim=1)                                         # [e, I]
        no_in = ~(gu[e0:e0 + chunk] != 0).any(dim=2).reshape(-1, halves, I).all(dim=1) & ~no_out
        zero_down += int(no_out.sum())
        zero_in += int(no_in.sum())
        experts += int((no_out | no_in).any(dim=1).sum())
    return {"experts": E, "width": I, "zero_down": zero_down, "zero_in": zero_in, "experts_affected": experts}


def format_line(label: str, d: dict) -> str | None:
    """One log line for a layer (or for the totals), None when it has no such neuron."""
    if not d or not (d["zero_down"] or d["zero_in"]):
        return None
    n = d.get("neurons", d["experts"] * d.get("width", 0))
    msg = f"{label}: {d['zero_down']:,} of {n:,} expert neurons ({100.0 * d['zero_down'] / n:.1f}%) have an all-zero down column"
    if d["zero_in"]:
        msg += f", {d['zero_in']:,} more an all-zero up or gate row"
    return msg + f" ({d['experts_affected']:,} of {d['experts']:,} experts)"


class Report:
    """The dead-neuron report of one run (one sensitivity pass, or one conversion job).

    A layer is scanned and logged once per run, however often it is built. With ``work`` (the converter's work
    directory) the counts of every scanned layer are kept there, the clean ones too, so that a resumed job has
    them and the totals are taken over everything that was scanned. ``resumed=False`` starts without them.
    """

    def __init__(self, log, work=None, *, resumed: bool = True):
        self.log = log
        self.path = Path(work) / STATE_NAME if work is not None else None
        old = resumed and self.path is not None and self.path.is_file()
        self.seen: dict = json.loads(self.path.read_text(encoding="utf-8")) if old else {}

    def _keep(self, label: str, d) -> None:
        self.seen[label] = d
        if self.path is not None:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.seen, sort_keys=True), encoding="utf-8")
            tmp.replace(self.path)

    def layer(self, label: str, ex) -> None:
        """Scan the experts module of a layer this run works on (None: the layer has no routed experts)."""
        if label in self.seen:
            return
        d = scan(ex) if ex is not None else None
        self._keep(label, d)   # only after the scan went through
        line = format_line(f"{label}: dead by weights", d)
        if line is not None:
            self.log(line)

    def restore(self, label: str, recorded: dict) -> None:
        """Take a layer's counts from its entry in a recording; an entry without them is kept as not scanned."""
        self._keep(label, recorded["dead_neurons"] if "dead_neurons" in recorded else NOT_SCANNED)

    def totals(self) -> dict | None:
        """``{"layers": affected layers, "total": counts over every scanned layer}``, None when no scanned layer
        has a dead neuron. ``total`` says how many layers were scanned and how many could not be."""
        scanned = {k: d for k, d in self.seen.items() if isinstance(d, dict)}
        layers = {k: d for k, d in scanned.items() if d["zero_down"] or d["zero_in"]}
        if not layers:
            return None
        out = {k: sum(int(d[k]) for d in scanned.values()) for k in ("experts", "zero_down", "zero_in", "experts_affected")}
        out["neurons"] = sum(int(d["experts"]) * int(d["width"]) for d in scanned.values())
        out["layers_scanned"], out["layers_affected"] = len(scanned), len(layers)
        out["layers_not_scanned"] = sum(1 for d in self.seen.values() if d == NOT_SCANNED)
        return {"layers": layers, "total": out}

    def total_line(self) -> str | None:
        t = self.totals()
        if t is None:
            return None
        t = t["total"]
        missing = f"; {t['layers_not_scanned']} more layers were recorded without counts" if t["layers_not_scanned"] else ""
        return format_line(f"routed experts of {t['layers_scanned']} scanned layers: dead by weights", t) + missing

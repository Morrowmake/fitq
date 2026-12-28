# SPDX-License-Identifier: Apache-2.0
"""Report routed-expert neurons that are dead by their weights.

An expert computes ``y = sum_j down[:, j] * h_j``, with ``h_j`` made from row ``j`` of ``up`` (and of ``gate``
when the expert is gated). Two facts can be read off the source weights without running the model
(``-0.0`` counts as zero):

* ``zero_down``: column ``j`` of ``down`` is all zero. The neuron adds nothing to the output, whatever the
  activation function is.
* ``zero_in``: the column is not zero, but row ``j`` of ``up`` or of ``gate`` is. The neuron ignores its input;
  whether it is inert depends on the activation function, so it is counted on its own.

A third count needs the calibration text: neurons with weights on both sides that never had a non-zero activation
on a token routed to their expert (``never_fired``, from the flags of :mod:`fitq.convert.expert_fired`). It is given
where firing was recorded, for experts that saw enough routed tokens to be judged, and kept apart from the weight
counts in a ``fired`` entry of its own.

Nothing is changed and nothing is reported for a layer without such neurons.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

STATE_NAME = "dead_neurons.json"   # in the converter's work directory: the counts of every layer seen so far
NOT_SCANNED = "not scanned"        # a layer taken from a recording made before these counts existed


@torch.no_grad()
def masks(gu, dn, *, chunk: int = 16) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(zero_down, zero_in)``, bool ``[E, I]`` on the CPU, of stacked expert weights (``gate_up_proj``
    ``[E, I or 2I, D]``, ``down_proj`` ``[E, D, I]``); None when the experts are not stacked tensors."""
    if not (torch.is_tensor(gu) and torch.is_tensor(dn) and gu.dim() == 3 and dn.dim() == 3):
        return None
    E, I = int(dn.shape[0]), int(dn.shape[2])
    halves = int(gu.shape[1]) // I if I else 0
    if E == 0 or int(gu.shape[0]) != E or halves not in (1, 2) or int(gu.shape[1]) != halves * I:
        return None
    no_out = torch.cat([(~(dn[e0:e0 + chunk] != 0).any(dim=1)).cpu() for e0 in range(0, E, chunk)])
    no_in = torch.cat([(~(gu[e0:e0 + chunk] != 0).any(dim=2).reshape(-1, halves, I).all(dim=1)).cpu()
                       for e0 in range(0, E, chunk)])
    return no_out, no_in & ~no_out


def scan(ex, *, chunk: int = 16) -> dict | None:
    """Counts for one layer's experts module, or None when it has none or :func:`masks` cannot read it."""
    return _counts(masks(getattr(ex, "gate_up_proj", None), getattr(ex, "down_proj", None), chunk=chunk))


def _counts(m) -> dict | None:
    if m is None:
        return None
    no_out, no_in = m
    return {"experts": int(no_out.shape[0]), "width": int(no_out.shape[1]), "zero_down": int(no_out.sum()),
            "zero_in": int(no_in.sum()), "experts_affected": int((no_out | no_in).any(dim=1).sum())}


def format_line(label: str, d: dict) -> str | None:
    """One log line for a layer (or for the totals), None when it has no such neuron."""
    never = d.get("fired", {}).get("never_fired", 0) if d else 0   # recorded firing: neurons not in the weight counts
    if not d or not (d["zero_down"] or d["zero_in"] or never):
        return None
    n = d.get("neurons", d["experts"] * d.get("width", 0))
    if not (d["zero_down"] or d["zero_in"]):
        return f"{label}: {never:,} of {n:,} expert neurons ({100.0 * never / n:.1f}%) never fired on the calibration tokens"
    msg = (f"{label}: dead by weights: {d['zero_down']:,} of {n:,} expert neurons ({100.0 * d['zero_down'] / n:.1f}%) "
           f"have an all-zero down column")
    if d["zero_in"]:
        msg += f", {d['zero_in']:,} more an all-zero up or gate row"
    msg += f" ({d['experts_affected']:,} of {d['experts']:,} experts)"
    if never:
        msg += f"; another {never:,} never fired on the calibration tokens"
    return msg


class Report:
    """The dead-neuron report of one run (one sensitivity pass, or one conversion job).

    A layer is scanned and logged once per run, however often it is built. With ``work`` (the converter's work
    directory) the counts of every scanned layer are kept there, the clean ones too, so that a resumed job has
    them and the totals are taken over everything that was scanned. ``resumed=False`` starts without them.
    ``quiet``: a layer is not logged when it is scanned; :meth:`lines` gives every line at the end of the run, with
    the firing counts in ``fired`` (label -> ``expert_fired.counts``, for the layers whose firing was recorded).
    """

    def __init__(self, log, work=None, *, resumed: bool = True, quiet: bool = False):
        self.log, self.quiet = log, quiet
        self.fired: dict = {}
        self.masks: dict = {}   # label -> dead by weights, bool [E, I], of the layers scanned by this object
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
        m = masks(getattr(ex, "gate_up_proj", None), getattr(ex, "down_proj", None)) if ex is not None else None
        d = _counts(m)
        self._keep(label, d)   # only after the scan went through
        if m is not None:
            self.masks[label] = m[0] | m[1]
        line = format_line(label, d)
        if line is not None and not self.quiet:
            self.log(line)

    def restore(self, label: str, recorded: dict) -> None:
        """Take a layer's counts from its entry in a recording; an entry without them is kept as not scanned."""
        self._keep(label, recorded["dead_neurons"] if "dead_neurons" in recorded else NOT_SCANNED)

    def totals(self) -> dict | None:
        """``{"layers": affected layers, "total": counts over every scanned layer}``, None when no scanned layer
        has a dead or never-fired neuron. ``total`` says how many layers were scanned, how many could not be, and
        for how many firing was recorded (``layers_fired``; the firing counts are over those)."""
        scanned = {k: {**d, **({"fired": self.fired[k]} if k in self.fired else {})}
                   for k, d in self.seen.items() if isinstance(d, dict)}
        layers = {k: d for k, d in scanned.items() if format_line(k, d) is not None}
        if not layers:
            return None
        fired = [d["fired"] for d in scanned.values() if "fired" in d]
        out = {k: sum(int(d[k]) for d in scanned.values()) for k in ("experts", "zero_down", "zero_in", "experts_affected")}
        out["neurons"] = sum(int(d["experts"]) * int(d["width"]) for d in scanned.values())
        out["layers_scanned"], out["layers_affected"] = len(scanned), len(layers)
        out["layers_not_scanned"] = sum(1 for d in self.seen.values() if d == NOT_SCANNED)
        out["layers_fired"] = len(fired)
        if fired:
            out["fired"] = {k: sum(int(f[k]) for f in fired) for k in ("never_fired", "experts_below_floor")}
        return {"layers": layers, "total": out}

    def total_line(self) -> str | None:
        t = self.totals()
        if t is None:
            return None
        t = t["total"]
        fired, tail = t.get("fired"), ""
        if fired is None:
            tail = "; firing was not recorded in this run"
        else:
            if not fired["never_fired"]:   # the line has the weight counts only
                tail = "; all other judged neurons fired on the calibration tokens"
            if fired["experts_below_floor"]:
                tail += f" ({fired['experts_below_floor']:,} experts with too few routed tokens were not judged)"
            if t["layers_fired"] < t["layers_scanned"]:
                tail += f"; firing was recorded for {t['layers_fired']} of these layers"
        if t["layers_not_scanned"]:
            tail += f"; {t['layers_not_scanned']} more layers were recorded without counts"
        return format_line(f"routed experts of {t['layers_scanned']} scanned layers", t) + tail

    def lines(self) -> list[str]:
        """The line of every affected layer and the totals line; empty when there is nothing to report."""
        t = self.totals()
        if t is None:
            return []
        num = lambda k: k.rpartition(" ")[2]   # noqa: E731  ("layer <l>" in layer order, then the MTP block)
        order = sorted(t["layers"], key=lambda k: (not num(k).isdigit(), int(num(k)) if num(k).isdigit() else 0))
        return [format_line(k, t["layers"][k]) for k in order] + [self.total_line()]

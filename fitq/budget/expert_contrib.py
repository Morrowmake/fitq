# SPDX-License-Identifier: Apache-2.0
"""Per-neuron output share of routed experts, recorded by the sensitivity stage on request (``--record-shares``).

For a token routed to an expert with output ``y = sum_j down[:, j] * h_j``, the share of neuron ``j`` is
``|h_j| * ||down[:, j]|| / ||y||`` (``fitq.convert.clean_dead_shares.token_shares``: Euclidean norms, ``y`` before
the router weight, recomputed in float32 from ``h`` as the converter does). Removing a set of neurons changes ``y``
for that token by at most ``||y||`` times the sum of their shares. Recorded per neuron over all routed tokens of its
expert: the largest share and the root mean square of the share. A neuron with ``h_j == 0`` (or an all-zero down
column) has share 0 for that token; ``y == 0`` with a non-zero term gives an infinite share.

The file is a side file of the stage's result like the firing flags of :mod:`fitq.convert.expert_fired`, and is
named, written and removed by the same helpers: ``clean_dead_contrib.safetensors`` beside ``sensitivity.json``,
``<stem>.clean_dead_contrib.safetensors`` beside a shard's result. Observations only: nothing here changes what the
stage computes or writes elsewhere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import torch

from fitq.convert import expert_fired
from fitq.convert.clean_dead_shares import SHARES_FILE as FILE_NAME, SHARES_FORMAT as FILE_FORMAT, token_shares

NAME = FILE_NAME.removesuffix(".safetensors")   # the side-file name of ``expert_fired.side_file``


class ContribAccum:
    """``share_max [E, I]``, the sum of squared shares ``[E, I]`` and routed-token counts ``[E]``."""

    def __init__(self, n_experts: int, width: int, device=None):
        self.max = torch.zeros((int(n_experts), int(width)), dtype=torch.float32, device=device)
        self.sumsq = torch.zeros((int(n_experts), int(width)), dtype=torch.float64, device=device)
        self.tokens = torch.zeros(int(n_experts), dtype=torch.long)

    @torch.no_grad()
    def note_sorted(self, h: torch.Tensor, down: torch.Tensor, counts: Iterable[int], *,
                    first: int = 0, valid: torch.Tensor | None = None) -> None:
        """``h`` ``[rows, I]`` holds the activations of the routed tokens of experts ``first, first + 1, ...`` back
        to back, ``counts`` rows each; ``down`` ``[experts, D, I]`` are their down weights. ``valid`` (bool
        ``[rows]``): rows that are real tokens; the others are not counted."""
        s = 0
        for k, c in enumerate(counts):
            c = int(c)
            if not c:
                continue
            hk = h[s : s + c]
            s += c
            if valid is not None:
                hk = hk[valid[s - c : s]]
            if hk.shape[0] == 0:
                continue
            share = token_shares(hk, down[k])
            j = first + k
            self.max[j] = torch.maximum(self.max[j], share.amax(dim=0))
            self.sumsq[j] += share.double().square_().sum(dim=0)
            self.tokens[j] += int(hk.shape[0])

    def state(self) -> dict:
        return {"max": self.max.cpu().clone(), "sumsq": self.sumsq.cpu().clone(), "tokens": self.tokens.clone()}

    def add(self, state: Mapping) -> None:
        """Merge another :meth:`state` over the same experts: largest share, sums and counts added."""
        if tuple(state["max"].shape) != tuple(self.max.shape):
            raise ValueError(f"expert shares {tuple(state['max'].shape)} do not match experts {tuple(self.max.shape)}")
        self.max = torch.maximum(self.max, state["max"].to(self.max.device, torch.float32))
        self.sumsq += state["sumsq"].to(self.sumsq.device, torch.float64)
        self.tokens += state["tokens"].to(dtype=torch.long)

    def rms(self) -> torch.Tensor:
        """Root mean square share ``[E, I]`` (float32); 0 for an expert without tokens."""
        n = self.tokens.to(self.sumsq.device, torch.float64).clamp(min=1)[:, None]
        return (self.sumsq / n).sqrt().float()


def of_state(state: Mapping) -> ContribAccum:
    acc = ContribAccum(*state["max"].shape)
    acc.add(state)
    return acc


def save_file(path: Path | str, layers: Mapping[str, ContribAccum]) -> Path:
    """Write ``share_max.<l>``, ``share_rms.<l>`` (F32 ``[E, I]``) and ``tokens.<l>`` (I64 ``[E]``) per layer,
    atomically; without layers there is no file, and one an earlier run left at ``path`` is removed."""
    out = {}
    for ls, acc in sorted(layers.items()):
        out[f"share_max.{ls}"] = acc.max
        out[f"share_rms.{ls}"] = acc.rms()
        out[f"tokens.{ls}"] = acc.tokens
    expert_fired.write(Path(path), out, {"format": FILE_FORMAT})
    return Path(path)


def load_file(path: Path | str) -> dict[str, ContribAccum]:
    from safetensors.torch import load_file as st_load

    t = st_load(str(path))
    out = {}
    for name in sorted(k for k in t if k.startswith("share_max.")):
        ls = name[len("share_max."):]
        tokens = t[f"tokens.{ls}"].to(torch.long)
        sumsq = t[f"share_rms.{ls}"].double().square() * tokens.double()[:, None]
        out[ls] = of_state({"max": t[name], "sumsq": sumsq, "tokens": tokens})
    return out


def finish(result, layers: Mapping[str, ContribAccum] | None) -> None:
    """End of a sensitivity run that writes ``result``: its shares go to the side file of that result, before the
    result itself. ``None`` (not recorded in this run): a file an earlier run left there is removed."""
    save_file(expert_fired.side_file(result, NAME), layers or {})


def merged(shards, *, required: bool = False) -> dict[str, ContribAccum]:
    """The side files of a sharded sensitivity run, merged in memory (largest share, mean squares weighted by
    tokens); nothing is written. Unless every shard has its file the result is empty: an error when ``required``.

    A merge reads with this before the shards' result is validated and merged, and calls :func:`publish` only
    afterwards: a merge that is refused (a shard given twice, rows missing) must leave the shares an earlier merge
    wrote as they are, beside the result they belong to."""
    paths = [expert_fired.side_file(s, NAME) for s in shards]
    missing = [str(p) for p in paths if not p.is_file()]
    if required and (missing or not paths):
        raise FileNotFoundError(f"output shares are missing for shards {missing}: they were not run with --record-shares")
    out: dict[str, ContribAccum] = {}
    for p in paths if not missing else ():
        for ls, acc in load_file(p).items():
            if ls in out:
                out[ls].add(acc.state())
            else:
                out[ls] = acc
    return out


def publish(out_dir, layers: Mapping[str, ContribAccum]) -> None:
    """Write merged shares beside the merged result in ``out_dir``; without layers, a file an earlier merge left
    there is removed (it would not belong to the new result)."""
    save_file(Path(out_dir) / FILE_NAME, layers)


def merge(shards, out_dir, *, required: bool = False) -> None:
    """:func:`merged`, then :func:`publish`: for a caller with nothing to validate in between."""
    publish(out_dir, merged(shards, required=required))

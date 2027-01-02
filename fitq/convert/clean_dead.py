# SPDX-License-Identifier: Apache-2.0
"""Dead-neuron cleaning of routed experts (``--clean-dead {none,zero,empirical}``).

An expert computes ``y = sum_j down[:, j] * h_j`` with ``h_j = act(up[j] . x)`` (ungated) or
``h_j = act(gate[j] . x) * up[j] . x`` (gated). A neuron whose term is zero for every input can be
removed without changing ``y``. This module decides which neurons those are, how many 128-neuron
blocks each expert keeps, and reorders the weights so the kept neurons come first.

Rules (decoded source weights, ``-0.0 == 0``):

* Z2: column ``j`` of ``down`` is all zero. Valid for every activation.
* Z1-up: row ``j`` of ``up`` is all zero. Gated: valid when the gate function has no constant on the
  up path. Ungated: valid when ``act(0) == 0``.
* Z1-gate: row ``j`` of ``gate`` is all zero and ``act(0) == 0``.

Z1 rules are used only for gate functions for which they were derived by hand (:func:`gate_rules_for`: the experts
class of a model adapter declares them); everything else uses Z2 alone.
Non-finite weights are refused, because ``0 * inf`` is NaN and the argument needs finite values.

``empirical`` also removes neurons by what they did on calibration tokens. Each live neuron has an output share
(``fitq.convert.clean_dead_shares``: its largest share of its expert's output over the tokens of two measurements);
:func:`marked` holds the whole decision for one expert: with enough routed tokens (the token floor) it marks the
neurons with the smallest shares whose shares sum to at most epsilon. With epsilon 0 (the default) those are the
neurons that contributed exactly 0 in FP32 on every calibration token. Epsilon bounds the change of the expert's
calibration tokens only: nothing is known about a marked neuron on any other input. For that reason a second
condition looks at the weights alone (``--clean-dead-weight-limit T``): only a neuron whose ``down`` column has a
Euclidean norm below ``T`` times the expert's reference norm (:func:`norm_reference`) can be marked at all; the
others do not take part in the sum. The reference is taken over all neurons of the expert, so many zero or tiny
columns lower it and the rule then only cuts less; neurons dead by their weights go as in ``zero`` whatever the
reference is. A marked neuron is dropped only when that frees a whole block: the free slots of the last kept block
take marked neurons back, largest share first (equal shares: largest ``down`` column first, then in neuron order).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import torch

MODES = ("none", "zero", "empirical")
BLOCK = 128
# The summary's ``align_blocks``: kept widths are whole blocks, never a coarser step. The block is what the format's
# rotations and activation blocks need; no reader was found that needs more, so this is not an option.
ALIGN_BLOCKS = 1
DEFAULT_EPSILON = 0.0       # --clean-dead-epsilon
DEFAULT_WEIGHT_LIMIT = 0.1  # --clean-dead-weight-limit
DEFAULT_MIN_TOKENS = 1      # --clean-dead-min-tokens: an expert no calibration token reached is never judged
FEATURE = "ragged_expert_intermediate"


class CleanDeadError(ValueError):
    pass


@dataclass(frozen=True)
class GateRules:
    """Which Z1 rules hold for a gate function (Z2 always holds)."""

    z1_up: bool = False
    z1_gate: bool = False


Z2_ONLY = GateRules()
GATED_SILU = GateRules(z1_up=True, z1_gate=True)    # h = silu(g) * u (default gated dispatch, no _apply_gate)
# Class attribute of an adapter's experts module: the Z1 rules that were derived by hand from its gate function, as a
# tuple of "up" and / or "gate" (with the function as a comment beside it). Read from the class itself, never from a
# base class: a subclass that changes the gate function has to declare its own.
RULES_ATTR = "dead_neuron_gate_rules"


def gate_rules_for(ex) -> GateRules:
    """The proven Z1 rules of an experts module: the ones its class declares (:data:`RULES_ATTR`), those of the
    default gated SiLU dispatch, else Z2 only."""
    import torch.nn.functional as F

    declared = vars(type(ex)).get(RULES_ATTR)
    if declared is not None:
        if isinstance(declared, str) or not set(declared) <= {"up", "gate"}:
            raise CleanDeadError(f"{type(ex).__name__}.{RULES_ATTR} = {declared!r}: a tuple of 'up' and / or 'gate'")
        return GateRules(z1_up="up" in declared, z1_gate="gate" in declared)
    if not hasattr(ex, "_apply_gate") and getattr(ex, "act_fn", None) is F.silu:
        gu, dn = getattr(ex, "gate_up_proj", None), getattr(ex, "down_proj", None)
        if gu is not None and dn is not None and int(gu.shape[1]) == 2 * int(dn.shape[2]):
            return GATED_SILU
    return Z2_ONLY


@torch.no_grad()
def check_gate_rules(apply_gate, rules: GateRules, *, gated: bool, width: int = 64, seed: int = 0) -> None:
    """Regression check: evaluate ``apply_gate`` on zero halves. Can refute a declared rule, never prove one."""
    g = torch.Generator().manual_seed(seed)
    rnd = torch.randn((8, width), generator=g) * 4.0
    zero = torch.zeros((8, width))
    if gated:
        if rules.z1_up and bool((apply_gate(torch.cat((rnd, zero), -1)) != 0).any()):
            raise CleanDeadError("gate function is listed as zero for a zero up row but is not")
        if rules.z1_gate and bool((apply_gate(torch.cat((zero, rnd), -1)) != 0).any()):
            raise CleanDeadError("gate function is listed as zero for a zero gate row but is not")
    elif rules.z1_up and bool((apply_gate(zero) != 0).any()):
        raise CleanDeadError("activation is listed as zero at zero but is not")


@torch.no_grad()
def structural_live(gate_up: torch.Tensor, down: torch.Tensor, *, gated: bool,
                    rules: GateRules = Z2_ONLY, what: str = "expert") -> torch.Tensor:
    """Bool ``[I]``: neurons of one expert that are not provably inert.

    ``gate_up`` is ``[2I, D]`` (gate rows first) when ``gated`` else ``[I, D]``; ``down`` is ``[D, I]``.
    """
    I = int(down.shape[1])
    rows = 2 * I if gated else I
    if gate_up.dim() != 2 or down.dim() != 2 or int(gate_up.shape[0]) != rows:
        raise CleanDeadError(f"{what}: gate_up {tuple(gate_up.shape)} does not match down {tuple(down.shape)}")
    if not bool(torch.isfinite(gate_up).all()) or not bool(torch.isfinite(down).all()):
        raise CleanDeadError(f"{what}: non-finite source weights; dead-neuron cleaning needs finite values")
    live = (down != 0).any(dim=0)
    if gated:
        if rules.z1_gate:
            live &= (gate_up[:I] != 0).any(dim=1)
        if rules.z1_up:
            live &= (gate_up[I:] != 0).any(dim=1)
    elif rules.z1_up:
        live &= (gate_up != 0).any(dim=1)
    return live


def kept_blocks(n_live: int, width: int) -> int:
    """128-blocks an expert keeps: ``n_live`` neurons rounded up to whole blocks, at least one."""
    if width % BLOCK:
        raise CleanDeadError(f"expert width {width} is not a multiple of {BLOCK}")
    if not 0 <= n_live <= width:
        raise CleanDeadError(f"live count {n_live} outside 0..{width}")
    return max(1, -(-n_live // BLOCK))


NO_SHARES = "no shares"     # entry of ``LayerCtx.clean_dead_shares``: the share file does not hold the expert's layer


class Measured(NamedTuple):
    """What calibration measured of one expert (an entry of ``LayerCtx.clean_dead_shares``)."""

    share: torch.Tensor     # float [I]: largest output share of each neuron
    tokens: int             # tokens the router sent to the expert
    min_tokens: int         # the token floor of its layer


def weight_limit(value) -> float:
    """``--clean-dead-weight-limit`` as the rule takes it: ``None`` (not given) is :data:`DEFAULT_WEIGHT_LIMIT`,
    anything else a finite number above 0. The condition cannot be switched off: see :func:`marked`."""
    if value is None:
        return DEFAULT_WEIGHT_LIMIT
    try:
        t = float(value)
    except (TypeError, ValueError):
        t = float("nan")
    if isinstance(value, bool) or not 0.0 < t < float("inf"):
        raise CleanDeadError(f"weight limit {value!r}: a finite number above 0")
    return t


def min_tokens(value) -> int:
    """``--clean-dead-min-tokens`` as the rule takes it: ``None`` (not given) is :data:`DEFAULT_MIN_TOKENS`, anything
    else an integer of at least 1. With a floor of 0 an expert that no calibration token reached would be judged:
    all its shares are 0, so the weight limit alone would decide which of its neurons go."""
    if value is None:
        return DEFAULT_MIN_TOKENS
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = 0
    if isinstance(value, (bool, float)) or n < 1:
        raise CleanDeadError(f"token floor {value!r}: an integer of at least 1")
    return n


@torch.no_grad()
def column_norms(down: torch.Tensor) -> torch.Tensor:
    """Euclidean norms ``[I]`` (float32) of the columns of one expert's source ``down`` matrix ``[D, I]``."""
    return torch.linalg.vector_norm(down.float(), dim=0)


@torch.no_grad()
def norm_reference(down_norm: torch.Tensor) -> float:
    """The reference of one expert's column norms: their 90th percentile over all ``I`` neurons (the ones dead by
    their weights included), taken without interpolation as element ``ceil(0.9 * I) - 1`` of the sorted norms.

    Over all neurons, so that the reference does not depend on how the source weights are stored: useless neurons
    have tiny columns in a wide float format and exact zeros in a coarse block format. Counted in both cases they
    give nearly the same reference; over the live neurons alone the coarse version would get a higher reference and
    cut more. Where the two differ, this definition cuts less."""
    n = int(down_norm.numel())
    return float(torch.sort(down_norm.flatten().float()).values[(9 * n + 9) // 10 - 1]) if n else 0.0


@torch.no_grad()
def small_columns(down_norm: torch.Tensor, limit: float) -> torch.Tensor:
    """Bool ``[I]``: the neurons whose column norm is below ``limit`` times :func:`norm_reference`. None when the
    reference is 0 (every column zero: the expert is dead by its weights anyway)."""
    return down_norm.double() < float(limit) * norm_reference(down_norm)


@torch.no_grad()
def marked(share: torch.Tensor, live: torch.Tensor, *, epsilon: float, tokens: int, min_tokens: int,
           down_norm: torch.Tensor | None = None, weight_limit: float | None = None) -> torch.Tensor:
    """The empirical decision for one expert: indices of the ``live`` neurons marked for removal.

    ``share`` ``[I]``: the neurons' output shares. ``tokens``: calibration tokens routed to the expert; below
    ``min_tokens`` (the token floor) nothing is marked, and nothing ever for an expert without a token, whatever
    the floor. ``weight_limit`` with ``down_norm`` ``[I]``, the Euclidean norms of the columns of the expert's
    source ``down`` matrix: only neurons with a small column (:func:`small_columns`) can be marked. (``None`` leaves
    the condition out; only :func:`mark_report` does that, to count what the shares alone would allow. No command
    offers it: by the shares alone, neurons that never fired on the calibration tokens go, and such a neuron can
    carry a whole expert output on other text.) The neurons that can are taken smallest share first (equal shares: lowest
    index first) and the longest run whose shares sum to at most ``epsilon`` is marked, in that order: a neuron with
    a larger column neither is marked nor uses up epsilon. A neuron with an infinite or NaN share is never marked.
    """
    if int(tokens) < max(1, int(min_tokens)):
        return live.new_zeros(0, dtype=torch.long)
    if weight_limit is not None:
        if down_norm is None:
            raise CleanDeadError("the weight limit needs the norms of the expert's down columns")
        live = live & small_columns(down_norm, weight_limit).to(live.device)
    idx = live.nonzero(as_tuple=False).flatten()
    s = share.to(live.device)[idx].double()
    s[torch.isnan(s)] = float("inf")
    order = torch.argsort(s, stable=True)
    n = int((torch.cumsum(s[order], dim=0) <= float(epsilon)).sum())      # shares are >= 0: the sums never decrease
    return idx[order[:n]]


@torch.no_grad()
def mark_report(share: torch.Tensor, live: torch.Tensor, *, epsilon: float, tokens: int, min_tokens: int,
                down_norm: torch.Tensor, weight_limit: float, marked_n: int) -> dict:
    """What the two conditions allow for one expert, for the conversion's report: ``reference`` (:func:`norm_reference`),
    ``share`` (neurons the shares alone would mark), ``weight`` (live neurons with a small column) and ``both``
    (``marked_n``, what :func:`marked` returned). An expert under the token floor, or without a token, is not
    ``judged`` and has 0 in all three."""
    judged = int(tokens) >= max(1, int(min_tokens))
    alone = marked(share, live, epsilon=epsilon, tokens=tokens, min_tokens=min_tokens)
    small = int((live & small_columns(down_norm, weight_limit).to(live.device)).sum())
    return {"reference": norm_reference(down_norm), "judged": judged, "share": int(alone.numel()),
            "weight": small if judged else 0, "both": int(marked_n)}


@torch.no_grad()
def refill_order(share: torch.Tensor, marked: torch.Tensor, down_norm: torch.Tensor | None = None) -> torch.Tensor:
    """The ``marked`` neurons (:func:`marked`) in the order free slots of the last kept block take them back:
    largest share first; equal shares (often 0): largest ``down_norm`` first where the column norms are given;
    then in neuron order."""
    idx = torch.sort(marked).values
    if down_norm is not None:
        idx = idx[torch.argsort(down_norm.to(idx.device)[idx].double(), descending=True, stable=True)]
    return idx[torch.argsort(share.to(idx.device)[idx].double(), descending=True, stable=True)]


@torch.no_grad()
def kept_order(live: torch.Tensor, width_keep: int, fill: torch.Tensor | None = None) -> torch.Tensor:
    """Original indices of the neurons stored in the first ``width_keep`` slots, in original order.

    ``live`` neurons are always kept. Free slots take ``fill`` neurons when given: a bool mask (lowest index first)
    or indices in the order they are taken. Slots still free afterwards hold zero neurons; the result is then
    shorter than ``width_keep``.
    """
    keep = live.clone()
    n_live = int(keep.sum())
    if n_live > width_keep:
        raise CleanDeadError(f"{n_live} live neurons do not fit {width_keep} kept slots")
    if fill is not None and n_live < width_keep:
        take = (fill & ~live).nonzero(as_tuple=False).flatten() if fill.dtype == torch.bool else fill.to(live.device)
        keep[take[: width_keep - n_live]] = True
    return keep.nonzero(as_tuple=False).flatten()


@torch.no_grad()
def compact(gate_up: torch.Tensor, down: torch.Tensor, order: torch.Tensor, *, gated: bool,
            width: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Move neurons ``order`` to the front and make every other slot a zero neuron.

    Returns tensors of ``width`` neurons (default: the input width), so a layer can stay stacked while
    only its first ``kept_blocks * 128`` neurons per expert carry weights.
    """
    I = int(down.shape[1])
    W = I if width is None else int(width)
    k = int(order.numel())
    if k > W:
        raise CleanDeadError(f"{k} kept neurons do not fit width {W}")
    order = order.to(down.device)
    dn = down.new_zeros((down.shape[0], W))
    dn[:, :k] = down.index_select(1, order)
    if gated:
        gu = gate_up.new_zeros((2 * W, gate_up.shape[1]))
        gu[:k] = gate_up.index_select(0, order)
        gu[W:W + k] = gate_up.index_select(0, order + I)
    else:
        gu = gate_up.new_zeros((W, gate_up.shape[1]))
        gu[:k] = gate_up.index_select(0, order)
    return gu, dn


def expand(gate_up: torch.Tensor, down: torch.Tensor, width: int, *, gated: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a stored ragged expert back to ``width`` neurons with zero neurons (each fused half on its own)."""
    k = int(down.shape[1])
    return compact(gate_up, down, torch.arange(k), gated=gated, width=width)


def tp_split(n_blocks: int, expert: int, tp: int) -> list[tuple[int, int]]:
    """``(start, count)`` in blocks for every rank of a ``tp``-way split of one expert.

    ``expert`` is the expert's number in its layer. Shares differ by at most one block; the remainder
    rotates with the expert number so no rank collects it across a layer.
    """
    if n_blocks < 1 or tp < 1 or expert < 0:
        raise CleanDeadError(f"tp_split({n_blocks}, {expert}, {tp}): need n_blocks >= 1, expert >= 0, tp >= 1")
    q, m = divmod(n_blocks, tp)
    out, start = [], 0
    for r in range(tp):
        c = q + (1 if (r - expert) % tp < m else 0)
        out.append((start, c))
        start += c
    return out


def summary(full_blocks: dict[str, int], blocks: dict[str, Sequence[int]]) -> dict | None:
    """``meta.ragged_expert_intermediate`` for the layers where some expert is narrower, else ``None``."""
    layers = {
        k: {"blocks": [int(n) for n in v], "full_blocks": int(full_blocks[k])}
        for k, v in blocks.items()
        if any(int(n) < int(full_blocks[k]) for n in v)
    }
    if not layers:
        return None
    return {"align_blocks": ALIGN_BLOCKS, "block": BLOCK, "layers": layers}


# ----------------------------------------------------------------------------------------------------------------------
# Rounding-time selection: the model keeps its neuron order while it is captured; each expert is rearranged only when
# its matrices and input statistics are handed to the quantiser.
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def expert_selection(ctx, ex, key: str, e: int):
    """``(order, width)`` when cleaning rearranges expert ``e`` of the experts module ``ex``, else ``None``.

    ``order`` holds the original indices of the kept neurons; slots ``len(order)..width-1`` are zero neurons.
    Cached per expert in ``ctx.clean_dead_sel`` (``key`` names the layer's experts).
    """
    if getattr(ctx, "clean_dead", "none") == "none":
        return None
    cache = ctx.clean_dead_sel
    k = f"{key}.{e}"
    if k in cache:
        return cache[k]
    gu, dn = ex.gate_up_proj[e], ex.down_proj[e]
    I = int(dn.shape[1])
    gated = int(gu.shape[0]) == 2 * I
    sel = None
    if I % BLOCK == 0:      # other widths have no 128-neuron blocks to drop: the layer stays as it is
        rk = f"{key}.rules"
        if rk not in cache:
            rules = gate_rules_for(ex)
            if rules != Z2_ONLY:
                from fitq.convert.families import _apply_expert_gate
                check_gate_rules(lambda z: _apply_expert_gate(ex, z, gated=gated), rules, gated=gated)
            cache[rk] = rules
        live = structural_live(gu, dn, gated=gated, rules=cache[rk], what=k)
        fill = None
        got = (getattr(ctx, "clean_dead_shares", None) or {}).get(k)
        if got == NO_SHARES:       # judged by its weights alone, and the report says so
            got = None
            if getattr(ctx, "clean_dead_report", None) is not None:
                ctx.clean_dead_report[k] = {"no_shares": True}
        if got is not None:
            rule = dict(epsilon=float(getattr(ctx, "clean_dead_epsilon", DEFAULT_EPSILON)), tokens=got.tokens,
                        min_tokens=got.min_tokens, down_norm=column_norms(dn),
                        weight_limit=float(getattr(ctx, "clean_dead_weight_limit", DEFAULT_WEIGHT_LIMIT)))
            gone = marked(got.share, live, **rule)
            report = mark_report(got.share, live, **rule, marked_n=int(gone.numel()))
            live = live.clone()
            live[gone] = False
            fill = refill_order(got.share, gone, rule["down_norm"])
        n = kept_blocks(int(live.sum()), I)
        order = kept_order(live, n * BLOCK, fill).cpu()
        if fill is not None and getattr(ctx, "clean_dead_report", None) is not None:    # dropped: marked and not refilled
            ctx.clean_dead_report[k] = {**report, "dropped": int(gone.numel()) - (int(order.numel()) - int(live.sum()))}
        if int(order.numel()) < I:
            sel = (order, n * BLOCK)
    cache[k] = sel
    return sel


def select_weight(W: torch.Tensor, sel, *, down: bool) -> torch.Tensor:
    """One projection of an expert (``down`` ``[D, I]``, or a gate / up half ``[I, D]``) in kept order and width."""
    if sel is None:
        return W
    order, width = sel
    order = order.to(W.device)
    if down:
        out = W.new_zeros((W.shape[0], width))
        out[:, : order.numel()] = W.index_select(1, order)
    else:
        out = W.new_zeros((width, W.shape[1]))
        out[: order.numel()] = W.index_select(0, order)
    return out


def select_stats(H: torch.Tensor, sel) -> torch.Tensor:
    """An ``[I, I]`` statistic over an expert's intermediate neurons in kept order and width (zero for zero neurons)."""
    if sel is None:
        return H
    order, width = sel
    order = order.to(H.device)
    out = H.new_zeros((width, width))
    k = int(order.numel())
    out[:k, :k] = H.index_select(0, order).index_select(1, order)
    return out


def summary_from_stats(stats: dict, names) -> dict | None:
    """``meta.ragged_expert_intermediate`` from the per-tensor statistics of a conversion (``names``: the file's
    ``fitq.format.header.Names``). ``None`` when every expert kept its full width."""
    full: dict[str, int] = {}
    widths: dict[str, dict[int, int]] = {}
    for name, st in stats.items():
        m, mt = names.expert_re.match(name), names.mtp_expert_re.match(name)
        g = m or mt
        if g is None or names.canon_expert_proj(g.group(3)) != "down":
            continue
        key = str(int(g.group(1))) if m else f"mtp.{int(g.group(1))}"
        w = int(st["shape"][1])
        widths.setdefault(key, {})[int(g.group(2))] = w
        full[key] = max(full.get(key, 0), int((st.get("clean_dead") or {}).get("full", w)))
    blocks = {}
    for key, by_e in widths.items():
        if any(w < full[key] for w in by_e.values()):
            if sorted(by_e) != list(range(len(by_e))) or any(w % BLOCK for w in by_e.values()) or full[key] % BLOCK:
                raise CleanDeadError(f"layer {key}: ragged experts need every expert 0..E-1 in {BLOCK}-neuron blocks")
            blocks[key] = [by_e[e] // BLOCK for e in range(len(by_e))]
    return summary({k: full[k] // BLOCK for k in blocks}, blocks)


BPW_WEIGHTS = ("the packed weight matrices of the decoder layers (attention and other core matrices, dense feed-forward, "
               "routed experts), kept weights only; without the output layer, embedding, drafter, vision, tables, "
               "row scales and sign vectors")


def stored_bpw(entries: dict) -> dict:
    """Bits per stored weight of a written file, by the allocator's definition (``bpw_stored_weights`` and
    ``expert_bpw_stored_weights`` of ``fitq.budget.automap``): code bits of :data:`BPW_WEIGHTS` over their number,
    and the same for the routed experts among them. ``entries``: the file's tensor entries."""
    from fitq.budget.memory import is_mtp_name, is_vision_name
    from fitq.format.codes import CODES_20

    bits = {"all": 0.0, "experts": 0.0}
    count = {"all": 0, "experts": 0}
    for name, e in entries.items():
        role, kind = str(e.get("role") or ""), e.get("kind")
        width = 8.0 if kind == "plain8" else (CODES_20.get(str(e.get("code")), {}).get("bits") if kind == "packed" else None)
        if width is None or int(e.get("layer", -1)) < 0 or is_mtp_name(name, role) or is_vision_name(name, role):
            continue
        n = int(e["shape"][0]) * int(e["shape"][1])
        for k in ("all", "experts") if role == "experts" else ("all",):
            bits[k] += n * float(width)
            count[k] += n
    return {"bpw_stored_weights": round(bits["all"] / max(1, count["all"]), 4), "stored_weights": count["all"],
            "expert_bpw_stored_weights": round(bits["experts"] / max(1, count["experts"]), 4),
            "expert_stored_weights": count["experts"]}


def bpw_line(mode: str, written: dict) -> str:
    """Log line for :func:`stored_bpw`."""
    return (f"clean-dead {mode}: {written['bpw_stored_weights']:.4f} bits per stored weight, routed experts alone "
            f"{written['expert_bpw_stored_weights']:.4f} (over {BPW_WEIGHTS})")


def written_summary(stats: dict, names) -> dict:
    """What a conversion with cleaning stored of its routed experts, from its per-tensor statistics: the experts, how
    many of them are narrower than their layer, and the weights written beside the weights the model has."""
    out = {"experts": 0, "experts_narrowed": 0, "expert_weights": 0, "expert_weights_written": 0}
    found = []
    stored: dict[tuple[str, int], int] = {}     # (layer key, expert) -> stored neurons: the columns of its down
    for name, st in stats.items():
        m = names.expert_re.match(name)
        g = m or names.mtp_expert_re.match(name)
        if g is None:
            continue
        ident = (str(int(g.group(1))) if m else f"mtp.{int(g.group(1))}", int(g.group(2)))
        down = names.canon_expert_proj(g.group(3)) == "down"
        if down:
            stored[ident] = int(st["shape"][1])
        found.append((ident, down, st))
    for ident, down, st in found:
        rows, cols = (int(n) for n in st["shape"])
        full = (st.get("clean_dead") or {}).get("full")
        # A gate / up record has one row per stored neuron, or two when it is a fused gate and up: the expert's
        # stored width comes from its down record, never from the record's kind (an ungated expert's "gate_up"
        # holds up rows only).
        width = cols if down else stored.get(ident)
        out["expert_weights_written"] += rows * cols
        out["expert_weights"] += rows * cols if full is None or not width else rows * cols // width * int(full)
        if down:
            out["experts"] += 1
            out["experts_narrowed"] += int(full is not None and width < int(full))
            rule = st.get("clean_dead_rule")
            if rule is not None:        # empirical: what the two conditions allowed, per layer and expert
                out.setdefault("rule", {}).setdefault(ident[0], {})[ident[1]] = rule
    if "rule" in out:
        out["rule"] = rule_summary(out["rule"])
    return out


RULE_COUNTS = ("share", "weight", "both", "dropped")


def rule_summary(by_layer: dict[str, dict[int, dict]]) -> dict:
    """Totals and per-layer numbers of the experts' :func:`mark_report` entries: the counts summed,
    ``experts_nothing_marked`` (judged experts in which the rule marked no
    neuron, so that only the neurons dead by their weights could go), ``experts_below_floor`` (not judged, and not
    in the count before) and every expert's reference norm. ``layers_without_shares``: the layers the share file
    does not hold; their experts lose the neurons dead by their weights only and are in none of the counts."""
    bare = sorted(k for k, ex in by_layer.items() if any(r.get("no_shares") for r in ex.values()))
    by_layer = {k: ex for k, ex in by_layer.items() if k not in bare}

    def total(rows: list[dict]) -> dict:
        return {**{c: sum(int(r[c]) for r in rows) for c in RULE_COUNTS},
                "experts_nothing_marked": sum(1 for r in rows if r["judged"] and not r["both"]),
                "experts_below_floor": sum(1 for r in rows if not r["judged"])}

    layers = {key: {**total(list(ex.values())), "reference": {str(e): ex[e]["reference"] for e in sorted(ex)}}
              for key, ex in sorted(by_layer.items())}
    return {**total([r for ex in by_layer.values() for r in ex.values()]), "layers": layers,
            "layers_without_shares": bare}


def rule_lines(mode: str, rule: dict | None) -> list[str]:
    """Log lines for :func:`rule_summary`: one per layer in which a condition allowed a neuron, then the totals."""
    def counts(r: dict) -> str:
        return (f"the shares alone allow {r['share']} neurons, the weight limit alone {r['weight']}, both {r['both']}; "
                f"{r['dropped']} dropped after rounding to blocks; nothing marked in {r['experts_nothing_marked']} "
                f"judged experts ({r['experts_below_floor']} below the token floor)")

    if not rule:
        return []
    out = [f"clean-dead {mode}: layer {key}: {counts(r)}" for key, r in rule["layers"].items()
           if r["share"] or r["weight"] or r["both"]]
    if rule["layers_without_shares"]:
        out.append(f"clean-dead {mode}: no output shares for layer(s) {', '.join(rule['layers_without_shares'])}: "
                   "only neurons dead by their weights were removed there")
    return [*out, f"clean-dead {mode}: on the calibration tokens, {counts(rule)}"]


# The row scale stored for a row that is exactly zero in the rotated basis when cleaning is on: the smallest positive
# normal fp32. Readers accept only positive normal scales, and with this one the row decodes to below 1e-35.
ZERO_ROW_SCALE = 2.0 ** -126


def note_zero_rows(ctx, name: str, Wr: torch.Tensor) -> None:
    """Remember which rows of a rotated expert matrix are exactly zero (cleaning on only)."""
    if getattr(ctx, "clean_dead", "none") == "none":
        return
    zero = ~(Wr != 0).any(dim=1)
    if bool(zero.any()):
        ctx.clean_dead_sel[f"zero_rows:{name}"] = zero.cpu()


def apply_zero_rows(ctx, name: str, r, *, forget: bool = True) -> None:
    """Give the rows of result ``r`` noted by :func:`note_zero_rows` the scale :data:`ZERO_ROW_SCALE`, in place.

    Both the stored scale ``r.s`` and the reconstruction ``r.Q`` change, so statistics and original-basis copies
    computed afterwards describe what a reader decodes. Applying it twice changes nothing.
    """
    if getattr(ctx, "clean_dead", "none") == "none":
        return
    key = f"zero_rows:{name}"
    zero = ctx.clean_dead_sel.pop(key, None) if forget else ctx.clean_dead_sel.get(key)
    if zero is None or r.s.dtype != torch.float32:
        return
    zero = zero.to(r.s.device)
    old = r.s[zero]
    r.s[zero] = ZERO_ROW_SCALE
    if r.Q is not None:
        z = zero.to(r.Q.device)
        old64 = old.reshape(-1).double().to(r.Q.device)
        scale = torch.where(old64 > 0, ZERO_ROW_SCALE / old64, torch.zeros_like(old64))
        r.Q[z] = (r.Q[z].double() * scale.unsqueeze(1)).to(r.Q.dtype)


def forget_zero_rows(ctx, prefix: str) -> None:
    """Drop the notes of :func:`note_zero_rows` for every tensor whose name starts with ``prefix``."""
    for k in [k for k in ctx.clean_dead_sel if k.startswith(f"zero_rows:{prefix}")]:
        del ctx.clean_dead_sel[k]


def store_orig_expert(orig: dict, kind: str, e: int, Q: torch.Tensor) -> None:
    """Put a rounded expert matrix into the stacked original-basis tensors; a narrower (cleaned) expert is padded
    with zero neurons, each fused gate / up half on its own."""
    dst = orig["down_proj" if kind == "down" else "gate_up_proj"]
    if tuple(Q.shape) == tuple(dst.shape[1:]):
        dst[e] = Q
        return
    dst[e].zero_()
    if kind == "down":
        dst[e, :, : Q.shape[1]] = Q
        return
    I = int(orig["down_proj"].shape[2])
    halves = int(dst.shape[1]) // I
    w = int(Q.shape[0]) // halves
    for h in range(halves):
        dst[e, h * I : h * I + w] = Q[h * w : (h + 1) * w]

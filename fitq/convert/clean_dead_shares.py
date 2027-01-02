# SPDX-License-Identifier: Apache-2.0
"""Output shares of routed-expert neurons on calibration tokens, for ``--clean-dead empirical``.

The *share* of neuron ``j`` in its expert's output ``y = sum_j down[:, j] * h_j`` for a token is
``|h_j| * ||down[:, j]|| / ||y||`` (:func:`token_shares`; ``y`` is recomputed from ``h`` and ``down`` in float32,
before the router weight); removing a set of neurons changes ``y`` for that token by at most ``||y||`` times the sum
of their shares. Kept per neuron: the largest share over the expert's tokens. The bound therefore covers the
calibration tokens that were measured and no other input.

``--clean-dead empirical`` decides by the shares, and by the larger one of two measurements:

* the sensitivity stage (``--record-shares``) writes ``clean_dead_contrib.safetensors`` beside its result
  (``fitq.budget.expert_contrib``: ``share_max.<key>`` F32 ``[E, I]`` and ``tokens.<key>`` I64 ``[E]``, key ``"<l>"``
  for decoder layer ``l`` and ``"mtp.<i>"`` for MTP layers); the converter reads it (``--clean-dead-shares``);
* the converter's expert statistics pass measures the shares on the tokens it really routes to each expert
  (coverage top-up rows never enter a share and are not counted) and leaves them in a :class:`ShareSink`, which
  hands them to rounding (``fitq.convert.clean_dead.expert_selection`` applies the rule of ``clean_dead.marked``
  with ``--clean-dead-epsilon`` and the token floor).

An expert that saw fewer than ``min_routed`` really routed tokens in the converter's pass (the token floor,
``--clean-dead-min-tokens``, at least 1) has nothing marked: it is judged by its weights alone. So is every expert of
a layer the sensitivity stage's file does not hold (it gets no entry), and the log says so. Without that file the
conversion does not start (:func:`check_options`). Its digest, epsilon, the weight limit and the token floor are part
of the conversion's resume identity (:func:`recipe_entry`).

Nothing here is built unless the mode is ``empirical``. Which neurons fired at all is recorded apart, always, and
only for the report (:mod:`fitq.convert.expert_fired`); no decision reads it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import torch

from fitq.format.verified import identity

SHARES_FILE = "clean_dead_contrib.safetensors"      # written by the sensitivity stage (fitq.budget.expert_contrib)
SHARES_FORMAT = "fitq.clean_dead_contrib/1"
SINK_ATTR = "_clean_dead_shares"    # on an experts module: the ShareSink of the layer being converted
MODE = "empirical"


class CleanDeadSharesError(RuntimeError):
    pass


@torch.no_grad()
def token_shares(h: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """Share ``[tokens, I]`` (float32) of every neuron in one expert's output, per token: ``|h_j| * ||down[:, j]|| /
    ||y||``. ``h`` ``[tokens, I]``: the activations; ``down`` ``[D, I]``; ``y = h @ down.T`` is the expert's output
    before the router weight. A neuron with ``h_j == 0`` or an all-zero down column has share 0; ``y == 0`` with a
    non-zero term gives infinity."""
    h, down = h.float(), down.float()
    num = h.abs() * torch.linalg.vector_norm(down, dim=0)                    # [tokens, I]
    share = num / torch.linalg.vector_norm(h @ down.T, dim=1)[:, None]       # 0 / 0 is NaN, x / 0 is inf
    share[num == 0] = 0.0
    return share


class ShareAccum:
    """``share [n, I]``: the largest output share of every neuron of ``n`` experts over the really routed tokens
    noted, and ``routed [n]``, the number of those tokens. ``down`` (slot ``j`` -> the down weights ``[D, I]`` of the
    expert noted as ``j``); each call costs one product ``h @ down.T``."""

    def __init__(self, n_experts: int, width: int, device=None, *, down):
        self.down = down
        self.share = torch.zeros((int(n_experts), int(width)), dtype=torch.float32, device=device)
        self.routed = torch.zeros(int(n_experts), dtype=torch.long)

    @torch.no_grad()
    def note(self, j: int, h: torch.Tensor) -> None:
        """``h`` ``[tokens, I]``: the activations of the tokens routed to expert ``j`` in one call, as computed."""
        if h.shape[0] == 0:
            return
        self.routed[j] += int(h.shape[0])
        self.share[j] = torch.maximum(self.share[j], token_shares(h, self.down(j).to(h.device)).amax(dim=0))

    def reset(self) -> None:
        self.routed.zero_()
        self.share.zero_()

    def state(self) -> dict:
        """CPU copy for a saved statistics state."""
        return {"share": self.share.cpu().clone(), "routed": self.routed.clone()}

    def load(self, state: Mapping | None, *, what: str) -> None:
        """Replace the contents with a saved :meth:`state`. A state without shares is refused."""
        check_state(state, tuple(self.share.shape), what=what)
        self.share.copy_(state["share"].to(self.share.device, torch.float32))
        self.routed.copy_(state["routed"].to(dtype=torch.long))


def accum_for(ex, n_experts: int, width: int, device=None, ids=None) -> ShareAccum | None:
    """The share accumulator of a statistics pass over the experts module ``ex`` at rounding: ``None`` without a sink
    on it. ``ids``: the experts the pass notes as slots ``0, 1, ...`` (default: every expert under its own number)."""
    if sink_of(ex) is None:
        return None
    return ShareAccum(n_experts, width, device, down=lambda j: ex.down_proj[j if ids is None else ids[j]])


def check_state(state: Mapping | None, shape: tuple[int, int], *, what: str) -> None:
    if not isinstance(state, Mapping) or any(state.get(k) is None for k in ("share", "routed")):
        raise CleanDeadSharesError(
            f"{what}: saved expert statistics carry no output shares (written without --clean-dead {MODE}); "
            f"capture the layer again"
        )
    if tuple(state["share"].shape) != tuple(shape) or int(state["routed"].numel()) != int(shape[0]):
        raise CleanDeadSharesError(f"{what}: output shares {tuple(state['share'].shape)} do not match experts {tuple(shape)}")


def select_state(state: Mapping, ids: list[int]) -> dict:
    """The rows of a whole-layer :meth:`ShareAccum.state` for experts ``ids``."""
    idx = torch.tensor([int(e) for e in ids], dtype=torch.long)
    return {k: state[k].cpu().index_select(0, idx) for k in ("share", "routed")}


def merge_phases(a: torch.Tensor | None, b: torch.Tensor | None) -> torch.Tensor | None:
    """The larger share of two measurements of one shape (``None``: that phase did not measure); NaN stays NaN."""
    if a is None or b is None:
        return a if b is None else b
    if tuple(a.shape) != tuple(b.shape):
        raise CleanDeadSharesError(f"output shares of the two phases differ in shape: {tuple(a.shape)} and {tuple(b.shape)}")
    return torch.maximum(a.float().cpu(), b.float().cpu())


def apply_floor(out: dict, key: str, ids: Iterable[int], share: torch.Tensor, routed: torch.Tensor, min_routed: int,
                phase1: torch.Tensor | None = None) -> list[int]:
    """Store ``out[f"{key}.{e}"]`` for every expert of ``ids``: a ``clean_dead.Measured`` with its shares (float32
    ``[I]`` on CPU: the larger of row ``i`` of ``share`` and row ``e`` of ``phase1`` ``[E, I]``), its really routed
    tokens and the floor ``min_routed``. ``clean_dead.marked`` judges the floor when the expert is rounded.

    ``share`` ``[len(ids), I]`` and ``routed`` ``[len(ids)]`` are in the order of ``ids``. Returns the experts below
    the floor.
    """
    from fitq.convert.clean_dead import Measured

    share = share.float().cpu()
    below: list[int] = []
    for i, e in enumerate(ids):
        e = int(e)
        if int(routed[i]) < int(min_routed):
            below.append(e)
        out[f"{key}.{e}"] = Measured(merge_phases(share[i], None if phase1 is None else phase1[e]).clone(),
                                     int(routed[i]), int(min_routed))
    return below


class ShareSink:
    """Where the converter's statistics pass leaves the shares it measured of one layer's experts.

    ``out`` is ``LayerCtx.clean_dead_shares``; entries are keyed ``f"{key}.{e}"`` with ``key`` the name
    ``clean_dead.expert_selection`` uses for the layer's experts and hold the expert's ``clean_dead.Measured``.
    ``phase1``: the sensitivity stage's ``share_max [E, I]`` of this layer, or ``None``. ``unmeasured=True``: the
    sensitivity stage's file does not hold this layer, so no expert of it gets shares (one measurement alone must
    not remove what the other might have seen matter).
    """

    def __init__(self, out: dict, key: str, *, min_routed: int, phase1: torch.Tensor | None = None,
                 layer: str = "", unmeasured: bool = False):
        self.out, self.key, self.min_routed, self.phase1 = out, str(key), int(min_routed), phase1
        self.layer, self.unmeasured = str(layer), bool(unmeasured)
        self.seen: dict[int, bool] = {}    # expert -> at or above the floor

    def no_shares(self, what: str) -> None:
        """A statistics source carries no shares: rounding with them is refused."""
        raise CleanDeadSharesError(
            f"{self.key}: {what} carry no output shares (written without them, or merged from capture slices); "
            f"capture the layer again in one process"
        )

    def deposit(self, ids: list[int], state: Mapping) -> None:
        ids = [int(e) for e in ids]
        share = state["share"]
        if self.phase1 is not None and int(self.phase1.shape[1]) != int(share.shape[1]):
            raise CleanDeadSharesError(
                f"{self.key}: sensitivity-stage output shares are {int(self.phase1.shape[1])} neurons wide, "
                f"the experts {int(share.shape[1])}"
            )
        if self.phase1 is not None and ids and max(ids) >= int(self.phase1.shape[0]):
            raise CleanDeadSharesError(f"{self.key}: sensitivity-stage output shares cover {int(self.phase1.shape[0])} experts")
        if self.unmeasured:
            from fitq.convert.clean_dead import NO_SHARES

            below = set(ids)
            for e in ids:
                self.out[f"{self.key}.{e}"] = NO_SHARES
        else:
            below = set(apply_floor(self.out, self.key, ids, share, state["routed"], self.min_routed, self.phase1))
        for e in ids:
            self.seen[e] = e not in below

    def release(self) -> None:
        """Drop this layer's shares (its experts are rounded)."""
        pre = f"{self.key}."
        for k in [k for k in self.out if k.startswith(pre)]:
            del self.out[k]

    def summary(self) -> str:
        n = len(self.seen)
        if self.unmeasured:
            return (f"{self.key}: the sensitivity stage's output shares do not hold layer {self.layer}; its {n} experts "
                    f"keep their structural width (judged by their weights)")
        low = sum(1 for ok in self.seen.values() if not ok)
        return (f"{self.key}: output shares for {n - low} of {n} experts ({low} below {self.min_routed} routed tokens: "
                f"judged by their weights)")


def sink_of(ex) -> ShareSink | None:
    """The sink attached to an experts module, ``None`` unless output shares are measured for it."""
    return getattr(ex, SINK_ATTR, None)


def phase1_layer_key(rk: str, kp: str = "") -> str:
    """Key of a block in the sensitivity stage's file from the converter's rotation key prefix ``rk`` (``"L<l>"`` or
    ``"MTP"``) and the module prefix ``kp`` of the MTP layer (``"layers.<i>."``)."""
    if rk.startswith("L") and rk[1:].isdigit():
        return str(int(rk[1:]))
    parts = [p for p in kp.split(".") if p.isdigit()]
    return f"mtp.{int(parts[-1]) if parts else 0}"


def attach(ex, ctx, rk: str, kp: str = "", *, phase1: Mapping | None = None, min_routed: int | None = None,
           calls=None) -> ShareSink | None:
    """Attach a sink to the experts module ``ex`` of the block with rotation key prefix ``rk`` so that every
    statistics pass over its recorded calls measures output shares and leaves them in ``ctx.clean_dead_shares`` for
    rounding. Does nothing (and returns ``None``) unless ``ctx.clean_dead == "empirical"``. ``phase1``: a loaded
    sensitivity-stage file (:func:`load_shares`). ``calls``: the block's recorded calls; precomputed expert sums are
    told about the sink too.
    """
    if ex is None or getattr(ctx, "clean_dead", "none") != MODE:
        return None
    xm = ctx.settings.experts_module if getattr(ctx, "settings", None) is not None else "mlp.experts"
    key = f"{rk}.{kp}{xm}"
    sink = sink_of(ex)
    if sink is None or sink.key != key or sink.out is not ctx.clean_dead_shares:
        E = int(ex.gate_up_proj.shape[0])
        p1 = None
        layer = phase1_layer_key(rk, kp)
        got = (phase1 or {}).get(layer)
        if got is not None:
            p1 = got[0].float()
            if int(p1.shape[0]) != E:
                raise CleanDeadSharesError(f"{key}: sensitivity-stage output shares cover {int(p1.shape[0])} experts, the layer has {E}")
        sink = ShareSink(ctx.clean_dead_shares, key, phase1=p1, layer=layer, unmeasured=bool(phase1 and got is None),
                         min_routed=min_tokens(min_routed))
        try:
            setattr(ex, SINK_ATTR, sink)
        except (AttributeError, TypeError):
            if isinstance(ex, torch.nn.Module):
                raise
            return None     # a stand-in that only carries the experts' shape: no statistics pass runs on it
    if calls is not None and hasattr(calls, "share_sink"):
        calls.share_sink = sink
    return sink


def detach(ex, calls=None) -> None:
    """Remove the sink of :func:`attach` and the shares it holds."""
    sink = sink_of(ex) if ex is not None else None
    if sink is not None:
        sink.release()
        setattr(ex, SINK_ATTR, None)
    if calls is not None and getattr(calls, "share_sink", None) is not None:
        calls.share_sink = None


class Converter:
    """The converter's handle on the shares: ``attach`` before the experts of a block are rounded, ``detach`` when
    they are (:meth:`measured` does both around a rounding call). ``on``: ``ctx.clean_dead == "empirical"``;
    otherwise nothing is done. A recorder that computes the expert sums while it captures is told with
    ``ExpertRecorder(shares=on)``.

    Options read from the argument namespace ``a`` when present: ``clean_dead_shares`` (the sensitivity stage's file
    or its directory), ``clean_dead_epsilon`` and ``clean_dead_weight_limit`` (put into ``ctx`` for rounding) and
    ``clean_dead_min_tokens`` (token floor, default ``clean_dead.DEFAULT_MIN_TOKENS``).
    """

    def __init__(self, ctx, a, log=None):
        self.ctx, self.log = ctx, log
        self.on = getattr(ctx, "clean_dead", "none") == MODE
        self.phase1: Mapping = {}
        self.min_routed = None
        if not self.on:
            return
        self.min_routed = min_tokens_of(a)
        src = getattr(a, "clean_dead_shares", None)
        try:
            self.phase1 = load_phase1(src)
        except (CleanDeadSharesError, OSError) as e:
            raise SystemExit(f"--clean-dead {MODE}: --clean-dead-shares: {e}") from None
        if not self.phase1:
            raise SystemExit(f"--clean-dead {MODE}: --clean-dead-shares {src}: the file holds no output shares"
                             if src else NEEDS_SHARES)
        ctx.clean_dead_epsilon, ctx.clean_dead_weight_limit = epsilon_of(a), weight_limit_of(a)
        if log is not None:
            log(f"  --clean-dead {MODE}: epsilon {ctx.clean_dead_epsilon:g}, weight limit "
                f"{ctx.clean_dead_weight_limit:g}, token floor {self.min_routed}; output shares of the sensitivity "
                f"stage for {len(self.phase1)} layer(s) are taken in")

    def attach(self, ex, rk: str, kp: str = "", *, calls=None) -> ShareSink | None:
        if not self.on:
            return None
        return attach(ex, self.ctx, rk, kp, phase1=self.phase1, min_routed=self.min_routed, calls=calls)

    def detach(self, ex, calls=None) -> None:
        if not self.on:
            return
        sink = sink_of(ex) if ex is not None else None
        if sink is not None and sink.seen and self.log is not None:
            self.log(f"  {sink.summary()}")
        detach(ex, calls)

    def measured(self, round_fn):
        """``round_fn`` (``round_experts`` or ``round_experts_multi``, called as ``(ex, l, pfx, rk, kp, calls,
        ...)``) with the share sink of its experts attached while it runs; ``round_fn`` itself when off."""
        if not self.on:
            return round_fn

        def run(ex, l, pfx, rk, kp, calls, *args, **kw):
            self.attach(ex, rk, kp, calls=calls)
            try:
                return round_fn(ex, l, pfx, rk, kp, calls, *args, **kw)
            finally:
                self.detach(ex, calls)

        return run


NEEDS_SHARES = (f"--clean-dead {MODE} needs --clean-dead-shares PATH: the output shares of a sensitivity stage run "
                f"with --record-shares ({SHARES_FILE} or the directory holding it). A neuron is judged by its larger "
                "share of two measurements, and this conversion makes one of them")


def epsilon_of(a) -> float:
    """``--clean-dead-epsilon`` of an argument namespace (default ``clean_dead.DEFAULT_EPSILON``), checked."""
    from fitq.convert.clean_dead import DEFAULT_EPSILON

    raw = getattr(a, "clean_dead_epsilon", None)
    eps = DEFAULT_EPSILON if raw is None else float(raw)
    if not 0.0 <= eps < float("inf"):
        raise SystemExit(f"--clean-dead-epsilon {raw}: a finite number >= 0")
    return eps


def weight_limit_of(a) -> float:
    """``--clean-dead-weight-limit`` of an argument namespace (``clean_dead.weight_limit``), checked."""
    from fitq.convert.clean_dead import CleanDeadError, weight_limit

    try:
        return weight_limit(getattr(a, "clean_dead_weight_limit", None))
    except CleanDeadError as e:
        raise SystemExit(f"--clean-dead-weight-limit: {e}") from None


def min_tokens(value) -> int:
    """A token floor (``clean_dead.min_tokens``: ``None`` is the default, never below 1)."""
    from fitq.convert.clean_dead import min_tokens as checked

    return checked(value)


def min_tokens_of(a) -> int:
    """``--clean-dead-min-tokens`` of an argument namespace (``clean_dead.min_tokens``), checked."""
    from fitq.convert.clean_dead import CleanDeadError

    try:
        return min_tokens(getattr(a, "clean_dead_min_tokens", None))
    except CleanDeadError as e:
        raise SystemExit(f"--clean-dead-min-tokens: {e}") from None


def check_options(a) -> None:
    """Refuse, before anything runs, the option combinations that would measure or use the numbers in part."""
    apply = getattr(a, "clean_dead", "none") == MODE
    given = [f"--clean-dead-{k.replace('_', '-')}" for k in ("shares", "epsilon", "weight_limit", "min_tokens")
             if getattr(a, f"clean_dead_{k}", None) is not None]
    if given and not apply:
        raise SystemExit(f"{', '.join(given)}: only with --clean-dead {MODE}")
    if apply:
        epsilon_of(a)
        weight_limit_of(a)
        min_tokens_of(a)
        if not getattr(a, "clean_dead_shares", None):
            raise SystemExit(NEEDS_SHARES)
        try:
            check_file(a.clean_dead_shares)
        except (CleanDeadSharesError, OSError) as e:
            raise SystemExit(f"--clean-dead {MODE}: --clean-dead-shares: {e}") from None
    if apply and int(getattr(a, "capture_shards", 1) or 1) > 1:
        raise SystemExit(f"--capture-shards {a.capture_shards} with --clean-dead {MODE}: the expert statistics merged "
                         "from capture slices do not carry the output shares; capture in one process "
                         "(--capture-shards 1)")


_PHASE1_CACHE: dict[tuple, dict] = {}
_DIGEST_CACHE: dict[tuple, str] = {}


def _phase1_file(path: Path | str) -> Path:
    p = Path(path)
    if p.is_dir():
        p = p / SHARES_FILE
    if not p.is_file():
        raise CleanDeadSharesError(f"{p}: no output shares of the sensitivity stage there")
    return p


def file_digest(path: Path | str | None) -> str | None:
    """SHA-256 of the sensitivity stage's share file (``path``: the file or its directory); ``None`` without a
    path."""
    if path is None or str(path) == "":
        return None
    from fitq.format.header import file_sha256

    p = _phase1_file(path)
    ident = identity(p)
    if ident not in _DIGEST_CACHE:
        _DIGEST_CACHE.clear()
        _DIGEST_CACHE[ident] = file_sha256(p)
    return _DIGEST_CACHE[ident]


def recipe_entry(a) -> dict:
    """What ``--clean-dead empirical`` adds to a conversion's recipe, and so to its resume identity: epsilon, the
    weight limit, the token floor and the digest of the sensitivity stage's share file. Empty for the other
    modes."""
    if getattr(a, "clean_dead", "none") != MODE:
        return {}
    try:
        digest = file_digest(getattr(a, "clean_dead_shares", None))
    except (CleanDeadSharesError, OSError) as e:
        raise SystemExit(f"--clean-dead {MODE}: --clean-dead-shares: {e}") from None
    return {"epsilon": epsilon_of(a), "weight_limit": weight_limit_of(a), "min_tokens": min_tokens_of(a),
            "shares_sha256": digest}


def _open_shares(path: Path | str):
    """The share file at ``path`` (the file or its directory), opened and with its format checked: reads its header
    only."""
    from safetensors import safe_open

    p = _phase1_file(path)
    try:
        opened = safe_open(str(p), framework="pt")
    except Exception as e:      # safetensors raises its own error type for a file that is none
        raise CleanDeadSharesError(f"{p}: not a {SHARES_FORMAT} file ({type(e).__name__}: {e})") from None
    if (opened.metadata() or {}).get("format") != SHARES_FORMAT:
        opened.__exit__(None, None, None)
        raise CleanDeadSharesError(f"{p}: not a {SHARES_FORMAT} file")
    return p, opened


def check_file(path: Path | str) -> None:
    """Refuse a path that holds no share file of this format, from the file's header: what a run checks before it
    loads a model or writes anything."""
    with _open_shares(path)[1]:
        pass


def load_shares(path: Path | str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{key: (share_max float32 [E, I], tokens int64 [E])}`` of the sensitivity stage's share file (``path``: the
    file or the directory that holds it)."""
    p, opened = _open_shares(path)
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with opened as f:
        names = set(f.keys())
        for name in sorted(n for n in names if n.startswith("share_max.")):
            key = name[len("share_max."):]
            if f"tokens.{key}" not in names:
                raise CleanDeadSharesError(f"{p}: share_max.{key} without tokens.{key}")
            share, tokens = f.get_tensor(name), f.get_tensor(f"tokens.{key}")
            if share.dtype != torch.float32 or share.dim() != 2 or tuple(tokens.shape) != (int(share.shape[0]),):
                raise CleanDeadSharesError(f"{p}: layer {key} has share_max {share.dtype} {tuple(share.shape)}, "
                                          f"tokens {tuple(tokens.shape)}")
            out[key] = (share, tokens.to(torch.int64))
    return out


def load_phase1(path: Path | str | None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The sensitivity stage's shares for the converter: empty when no path is given, an error when it does not
    exist. One file is read once per process, and it must not change while a conversion runs."""
    if path is None or str(path) == "":
        return {}
    p = _phase1_file(path)
    ident = identity(p)
    if ident not in _PHASE1_CACHE:
        _PHASE1_CACHE.clear()
        _PHASE1_CACHE[ident] = load_shares(p)
    return _PHASE1_CACHE[ident]

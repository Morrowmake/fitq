# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""--width-map FILE (budget mode): per-tensor / per-group widths chosen by measured sensitivity.

File (JSON): {"format": "qf-widthmap/1", "groups": {KEY: W}}, W one of "2", "3", "4", "8", "exact", or "W:EFFORT" for
W in 2 / 3 / 4 (e.g. "4:2x", "3:1x"; EFFORT checked against the code's spec).
KEY = the checkpoint module name of the decoder layer's tensor, without '.weight' (full form only, no layer-relative
form), e.g. (Qwen names; the layer prefix is the model settings')
    model.language_model.layers.5.self_attn.q_proj          one dense linear
    model.language_model.layers.5.mlp.experts               all routed experts of layer 5, gate_up and down
    model.language_model.layers.5.mlp.experts.gate_up       one kind (gate_up | down), all experts
    model.language_model.layers.5.mlp.experts.17.down       one expert, one kind
The most specific key wins. Hard errors: a key that matches no tensor (a map built for another model), a key of a
role that is neither packed (fitq.convert.roles.PACKED_ROLES) nor optional (OPTIONAL_ROLES, below) or of the MTP block (it
follows --mtp), a duplicate key, a bad width, "2" while DEFAULT_CODE has no 2-bit code, "exact" for routed experts
(packed / plain only).
OPTIONAL roles (OPTIONAL_ROLES: linear_gate = DeltaNet in_proj_a / in_proj_b): stored exact unless the map names the
unit, and then only "exact", "8" (plain8) or "6" (plain6), never a coded width; the map's choice wins over
--protect (no tiny-exact override, no floor) because the role is exact by default and the plan asked for plain.
Width -> choice: the run's --bits -> the run's own code choice (its --code, --effort, --end); other widths ->
the FITQ 1.0 default code of that width (codes.default_code: 2->t2, 2.5->t2p5, 3->t3, 3.5->t3p5, 4->t4, 5->t5, 6->t6) at its
default effort; "W:EFFORT" -> the same code at EFFORT (1x = default, Nx = keep N x the 1x keep through the
effort table, keep<N> = keep N at the spec's default unit; the record keeps each choice's exact setting);
8 -> "plain8", 6 -> "plain6", exact -> "exact"; a code named by itself ("t6", "t6:EFFORT", "t5", "t5:EFFORT", "t4") ->
that code (old aliases pdf6 / pdf5 / sd_pair_famA24k8 are canonicalised to t6 / t5 / t4);
"asis" -> "asis": keep routed experts as released for block-scaled sources (nvfp4 / mxfp8 pass-through records,
fitq.format.blockfp).
Precedence: width map > --role-code > the file's code; the --protect floor applies only to tensors the map does not
name (a mapped width wins, recipe.protect.map_below_floor); tiny-exact applies to all (round_dense) except
the optional roles.
Engine groups (one width each, unless --allow-split-groups): a layer's routed experts per kind (gate_up vs down may
differ) and the model settings' engine_groups (stitched projections sharing one input and one fused matmul).
Checked on the resolved choices (map, --role-code, the file's code). The
MTP block (not mappable: --mtp) and the final mixer (role mixer_final, exact, not packed) have no mappable members.
--allow-split-groups lifts the check (recipe.width_map.allow_split) for per-expert mixed-width maps where every expert
record carries its own code.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter

FORMAT = "qf-widthmap/1"
# A coded width resolves via codes.default_code(w); 6 = plain6 (Plain6Quantizer), 8 = plain8.
WIDTHS = (
    "0.5", "0.75", "1", "1.25", "1.5", "1.75",
    "2", "2.5", "3", "3.5", "4", "4.5", "5", "5.5", "6", "6p", "8", "exact", "asis",
)
NAMED = (
    "t6", "t5", "t4",
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)   # codes a map names by themselves
# the old spellings are aliases (codes.PUBLIC_NAME): WIDTH_RX accepts both, width_choice canonicalises with code_name
WIDTH_RX = re.compile(
    r"(?:(?:0\.5|0\.75|1(?:\.(?:25|5|75))?|[2345]|(?:[2345]\.5)|6p|t[456]|fq(?:0p5|0p75|1p25|1p5|1p75|[123456]|2p5|3p5|4p5|5p5)|pdf[56]|sd_pair_famA24k8)(?::[^:\s]+)?|6|8|exact|asis)"
)   # fullmatch
PLAIN = {"8": "plain8", "6": "plain6"}   # plain widths -> the choice sentinel the layer code stores them by
MOE_KEEP_CODES = frozenset({"t3p5", "t4", "t5", "t6", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"})   # split-trellis codes capped by --moe-keep on routed experts
_RX: dict = {}


_MOE_KEEP_CACHE: dict[tuple, object] = {}


def apply_moe_keep(c, moe_keep: int):
    """Cap routed-expert beam keep for t3p5 / t4 / t5 / t6 when moe_keep > 0 and no explicit :EFFORT was pinned."""
    if not moe_keep or isinstance(c, str) or c.name not in MOE_KEEP_CODES or c.keep <= moe_keep:
        return c
    key = (c.name, c.end, c.kernel, int(moe_keep), int(getattr(c, "starts", 1)))
    cached = _MOE_KEEP_CACHE.get(key)
    if cached is not None:
        return cached
    from fitq.format.codes import CodeChoice
    out = CodeChoice(c.name, f"keep{moe_keep}", c.end, c.kernel, starts=getattr(c, "starts", 1))
    _MOE_KEEP_CACHE[key] = out
    return out


def _rx(st) -> tuple:
    """(layer prefix regex, routed-expert unit regex, per-expert checkpoint tensor regex) of a model's settings (its
    checkpoint layer prefix and experts module)"""
    key = (st.prefix, st.experts_module)
    if key not in _RX:
        p, x = re.escape(st.prefix) + r"layers\.\d+\.", re.escape(st.experts_module)
        _RX[key] = (re.compile(f"^({p})"),
                    re.compile(f"^({p})" + x + r"(?:\.(\d+))?(?:\.(gate_up|down))?$"),
                    re.compile(f"^({p})" + x + r"\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$"))
    return _RX[key]


def load(path) -> tuple[dict, str]:
    """(groups {key: width}, sha256 of the file bytes); format, widths and duplicate keys checked"""
    try:
        raw = open(path, "rb").read()
    except OSError as e:
        raise SystemExit(f"--width-map {path}: cannot read the file ({e.strerror})") from None

    def pairs(kv):
        d = {}
        for k, v in kv:
            if k in d:
                raise SystemExit(f"--width-map {path}: key {k!r} given twice")
            d[k] = v
        return d

    try:
        doc = json.loads(raw, object_pairs_hook=pairs)
    except json.JSONDecodeError as e:
        raise SystemExit(f"--width-map {path}: not JSON ({e})") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or not isinstance(doc.get("groups"), dict):
        raise SystemExit(f"--width-map {path}: not a {FORMAT} file ({{'format': {FORMAT!r}, 'groups': {{...}}}})")
    from fitq.format import codes as _codes
    for k, w in doc["groups"].items():
        if not isinstance(w, str) or not WIDTH_RX.fullmatch(w):
            raise SystemExit(f"--width-map {path}: {k}: width {w!r}, one of {list(WIDTHS)} or 'W:EFFORT' with W in "
                             f"2 / 2.5 / 3 / 3.5 / 4, or a code named by itself ({list(NAMED)}, 'NAME:EFFORT'; strings)")
        ws0 = w.partition(":")[0]
        if ws0 in ("5", "6p") and _codes.SNAPSHOT not in ("1.0", "2.0-dev"):
            raise SystemExit(f"--width-map {path}: {k}: width {w!r} requires --format 1.0 or 2.0-dev")
    return doc["groups"], hashlib.sha256(raw).hexdigest()


def read(a) -> tuple[dict, str]:
    """load(a.width_map), once per run (recipe_of and plan both need it)"""
    if getattr(a, "_width_map", None) is None:
        a._width_map = load(a.width_map)
    return a._width_map


def fused_kind(st, name: str) -> str:
    """'gate_up' | 'down' of a fused routed-experts checkpoint tensor, by settings architecture.experts.fused
    (Inkling-2 ships w13_weight / w2_weight) or checkpoint_renames."""
    fused = (st.arch.get("experts") or {}).get("fused") or {}
    for kind in ("gate_up", "down"):
        suf = fused.get(kind)
        if suf and (name == suf or name.endswith("." + suf)):
            return kind
    for a, b in (st.arch.get("checkpoint_renames") or {}).items():
        name = name.replace(a, b)
    return "gate_up" if name.endswith(("gate_up_proj", "w13_weight")) else "down"


def units(ck) -> dict:
    """{unit: role} of every packed decoder-layer tensor of the checkpoint: dense linears by module name, routed
    experts per expert and kind ('<layer><experts>.<e>.gate_up' / '.down', from fused or per-expert checkpoint tensors);
    plus the tensors of the OPTIONAL roles (fitq.convert.roles.OPTIONAL_ROLES: stored exact unless the map names them)"""
    from fitq.convert.roles import OPTIONAL_ROLES, PACKED_ROLES
    st = ck.settings
    layer_rx, _, per_rx = _rx(st)
    xm = st.experts_module
    out = {}
    for name in ck.map:
        role, _ = st.classify(name)
        m = layer_rx.match(name)
        if (role not in PACKED_ROLES and role not in OPTIONAL_ROLES) or not m:
            continue
        if role == "experts":
            pe = per_rx.match(name)
            if pe:   # one tensor per expert and projection: gate and up stack into the expert's gate_up record
                out[f"{pe.group(1)}{xm}.{pe.group(2)}.{'down' if pe.group(3) in ('down_proj', 'w2') else 'gate_up'}"] = role
                continue
            kind = fused_kind(st, name)
            for e in range(ck.info(name)["shape"][0]):
                out[f"{m.group(1)}{xm}.{e}.{kind}"] = role
        else:
            out[name.removesuffix(".weight")] = role
    return out


def lowbit_weights(ck, choice, role_choice: dict, width_choice: dict, ends: dict | None = None) -> int:
    """Weights this run stores at fewer than 3 bits (2 / 2.5): every packed decoder-layer tensor's choice (width map >
    --role-code > the run's code), routed experts per expert and kind, and the roles `ends` names
    ({role: choice} of --mtp / --head / --table / --embedding: mtp, mtp_experts, head, table, embedding)."""
    st = ck.settings
    layer_rx, _, per_rx = _rx(st)
    xm = st.experts_module
    n = 0

    def low(unit, role):
        c = width_choice.get(unit, role_choice.get(role, choice))
        return not isinstance(c, str) and c.bits_per_weight < 3

    for name in ck.map:
        role, kind = st.classify(name)
        if ends and role in ends:
            c = ends[role]
            if (c is not None and not isinstance(c, str) and c.bits_per_weight < 3
                    and (role not in ("mtp", "mtp_experts") or kind == "packed" or role == "mtp_experts")):
                n += math.prod(int(s) for s in ck.info(name)["shape"])
            continue
        m = layer_rx.match(name)
        from fitq.convert.roles import PACKED_ROLES
        if role not in PACKED_ROLES or not m:
            continue
        shape = ck.info(name)["shape"]
        if role == "experts":
            pe = per_rx.match(name)
            if pe:
                unit = f"{pe.group(1)}{xm}.{pe.group(2)}.{'down' if pe.group(3) in ('down_proj', 'w2') else 'gate_up'}"
                n += int(shape[0]) * int(shape[1]) if low(unit, role) else 0
                continue
            kind = fused_kind(st, name)
            per = int(shape[1]) * int(shape[2])
            n += sum(per for e in range(shape[0]) if low(f"{m.group(1)}{xm}.{e}.{kind}", role))
        else:
            n += int(shape[0]) * int(shape[1]) if low(name.removesuffix(".weight"), role) else 0
    return n


def width_choice(w: str, choice, end, kernel, *, default_effort_override: str | None = None):
    """the CodeChoice / "plain8" / "exact" of a width: the run's --bits -> the run's code (`choice` itself at its own
    effort), other coded widths -> codes.default_code(w) (this process's snapshot: 0.2 adds 2 / 2.5), or for a width
    with no code there the one test-only code of that
    width the process switches on (fitq.format.codes.test_code_for_bits; e.g. 2 -> sy_av4f4); at its default effort
    (or `resolve_effort(code, default_effort_override)` when set) unless "W:EFFORT" pins a literal effort"""
    from fitq.format.codes import CodeChoice, code_name, default_code, effort_ok, efforts_of, resolve_effort, test_code_for_bits
    if w in ("8", "6", "exact", "asis"):
        if w == "6":
            from fitq.format.codes import SNAPSHOT
            if SNAPSHOT == "1.0":
                raise SystemExit("--width-map: width 6 (plain6) is retired in FITQ 1.0; use t6")
            if SNAPSHOT != "0.2":
                raise SystemExit(f"--width-map: width {w} is FITQ 0.2 (convert --format 0.2)")
        elif w == "asis":
            from fitq.format.codes import SNAPSHOT
            if SNAPSHOT == "1.0":
                raise SystemExit("--width-map: width asis (nvfp4 / mxfp8) is retired in FITQ 1.0 (0.2 only); encode to FITQ 1.0 trellis / plain8")
            if SNAPSHOT != "0.2":
                raise SystemExit(f"--width-map: width {w} is FITQ 0.2 (convert --format 0.2)")
        return PLAIN.get(w, w)
    ws, _, effort = w.partition(":")
    if ws in ("5", "6p"):
        from fitq.format.codes import SNAPSHOT
        if SNAPSHOT == "1.0":
            ws = "t5" if ws == "5" else "t6"
        elif SNAPSHOT == "2.0-dev":
            ws = "fq5" if ws == "5" else "fq6"
        else:
            raise SystemExit(f"--width-map: width {w} is FITQ 1.0 / 2.0-dev; use t5 / t6 in 0.2")
    ws = code_name(ws)   # an old spelling is an alias of the registered (new) name
    if ws in NAMED:   # a code chosen by name (t6: not the meaning of width "6")
        try:
            from fitq.format.codes import SNAPSHOT
            if effort and not effort_ok(ws, effort):
                raise SystemExit(f"--width-map: width {w}: effort {effort!r}; {ws} has {efforts_of(ws)}")
            eff_use = effort or resolve_effort(ws, default_effort_override, fallback_default=True)
            if ws == choice.name and (not eff_use or eff_use == choice.effort):
                return choice
            return CodeChoice(ws, eff_use, end if ws == choice.name else None, kernel,
                              snapshot=SNAPSHOT, starts=getattr(choice, "starts", 1))
        except ValueError as e:
            raise SystemExit(f"--width-map: width {w}: {e}") from None
    b = float(ws)
    b = int(b) if b.is_integer() else b
    own = abs(float(b) - float(choice.bits_per_weight)) < 1e-6
    dflt = default_code(b)   # this process's snapshot (1.0: 2..6; 2.0-dev: 0.5..6)
    test = None if own or dflt else test_code_for_bits(b)
    if not own and not dflt and test is None:
        raise SystemExit(f"--width-map: width {w}: no {ws}-bit code in this format")
    name = choice.name if own else test or dflt
    if effort:
        if not effort_ok(name, effort):   # 0.2: 1x / Nx (the effort table), keep<N>; spec efforts; e labels
            raise SystemExit(f"--width-map: width {w}: effort {effort!r}; {name} has {efforts_of(name)}")
    eff_use = effort or resolve_effort(name, default_effort_override, fallback_default=True)
    if own and (not eff_use or eff_use == choice.effort):
        return choice
    return CodeChoice(name, eff_use, end if name == choice.name else None, kernel,
                      starts=getattr(choice, "starts", 1))


def label(c) -> str:
    return c if isinstance(c, str) else f"{c.name}:{c.effort}:{c.end}"


def resolve(groups: dict, unit_roles: dict, choice, role_choice: dict, allow_split: bool, end=None,
            kernel="auto", *, st, moe_keep: int = 0, default_effort_override: str | None = None) -> dict:
    """{unit: choice} of the units the map names (most specific key wins), checked against the checkpoint's units and
    the engine groups (on every unit's resolved choice: map > --role-code > the file's code); st: the model settings;
    moe_keep: when > 0, caps routed-expert t3p5/t4/t5/t6 beam keep unless the widthmap entry explicitly pins :EFFORT."""
    from fitq.convert.roles import OPTIONAL_ROLES, OPTIONAL_STORES, PACKED_ROLES, UnknownRole
    layer_rx, exp_rx, _ = _rx(st)
    xm = st.experts_module
    exp_layers = {}
    exp_units = {}   # layer prefix -> its '<pfx><experts>.' units in unit_roles order (one pass, not one per key)
    for u in unit_roles:
        m = exp_rx.match(u)
        if m:
            exp_layers.setdefault(m.group(1), set()).add(m.group(3))
        m = layer_rx.match(u)
        if m and u.startswith(f"{m.group(1)}{xm}."):
            exp_units.setdefault(m.group(1), []).append(u)
    level = {}   # unit -> (specificity, key)
    for k in groups:
        if st.drafting and k.startswith(st.drafting["prefix"]):
            raise SystemExit(f"--width-map: key {k!r}: the MTP block follows --mtp (not in the map's scope)")
        m = exp_rx.match(k)
        if m:
            pfx, e, kind = m.groups()
            kinds = exp_layers.get(pfx, set())
            if e is not None and kind is None:
                raise SystemExit(f"--width-map: key {k!r}: a single expert needs its kind (.gate_up / .down)")
            if e is not None:
                one = f"{pfx}{xm}.{e}.{kind}"
                hit = [one] if one in unit_roles else []
            else:
                hit = [u for u in exp_units.get(pfx, ()) if kind is None or u.endswith(f".{kind}")]
            if not kinds or not hit:
                raise SystemExit(f"--width-map: key {k!r} matches no tensor of this model (a map for another model?)")
            spec = 3 if e is not None else 2 if kind is not None else 1
            if groups[k] == "exact":
                raise SystemExit(f"--width-map: {k}=exact: the routed experts are packed / plain (2 / 2.5 / 3 / 3.5 / 4 "
                                 f"/ 6 / 8)")
            if groups[k] == "6":
                from fitq.format.codes import SNAPSHOT
                if SNAPSHOT == "1.0":
                    raise SystemExit(f"--width-map: {k}=6: plain6 is retired in FITQ 1.0; use t6")
                if SNAPSHOT != "0.2":
                    raise SystemExit(f"--width-map: {k}={groups[k]}: plain routed experts are FITQ 0.2 "
                                     f"(convert --format 0.2)")
            elif groups[k] == "8":
                from fitq.format.codes import SNAPSHOT
                if SNAPSHOT not in ("0.2", "1.0", "2.0-dev"):
                    raise SystemExit(f"--width-map: {k}={groups[k]}: plain routed experts require --format 1.0 or 2.0-dev")
        else:
            if k not in unit_roles:
                try:
                    role, _ = st.classify(k + ".weight")
                except UnknownRole:
                    role = None
                if role is not None and role not in PACKED_ROLES:
                    raise SystemExit(f"--width-map: key {k!r}: role {role} is not packed (not in the map's scope)")
                raise SystemExit(f"--width-map: key {k!r} matches no tensor of this model (a map for another model?)")
            hit, spec = [k], 3
            if groups[k] == "asis":
                raise SystemExit(f"--width-map: {k}=asis: keeping as released is for routed experts shipped "
                                 f"block-scaled (nvfp4 / mxfp8)")
        for u in hit:
            if u in level and level[u][0] == spec:
                raise SystemExit(f"--width-map: keys {level[u][1]!r} and {k!r} both set {u} at the same specificity")
            if u not in level or level[u][0] < spec:
                level[u] = (spec, k)
    cache = {}
    out = {}
    for u, (_, k) in sorted(level.items()):
        w = groups[k]
        cap_exp = bool(moe_keep and unit_roles[u] == "experts" and ":" not in w)
        ckey = (w, cap_exp)
        if ckey not in cache:
            base_c = cache.get((w, False))
            if base_c is None:
                base_c = width_choice(w, choice, end, kernel, default_effort_override=default_effort_override)
                cache[(w, False)] = base_c
            cache[ckey] = apply_moe_keep(base_c, moe_keep) if cap_exp else base_c
        out[u] = cache[ckey]
        if unit_roles[u] in OPTIONAL_ROLES and out[u] not in OPTIONAL_STORES:
            raise SystemExit(f"--width-map: {u}={w}: role {unit_roles[u]} is stored exact / plain8 / plain6 only "
                             f"(width exact, 8 or 6), never a coded width")
    if not allow_split:
        def eff(u):
            if u in out:
                return out[u]
            if unit_roles[u] in OPTIONAL_ROLES:
                return "exact"
            c = role_choice.get(unit_roles[u], choice)
            return apply_moe_keep(c, moe_keep) if (moe_keep and unit_roles[u] == "experts") else c
        sets = {}
        for u in unit_roles:
            m = exp_rx.match(u)
            if m:
                # one choice per layer and kind: gate_up and down may differ
                sets.setdefault((m.group(1), f"{xm}.{m.group(3)}"), []).append(u)
                continue
            m = layer_rx.match(u)
            rel = u[len(m.group(1)):]
            for g in st.engine_groups:
                if rel in g:
                    sets.setdefault((m.group(1), "|".join(g)), []).append(u)
        for (pfx, g), us in sorted(sets.items()):
            if not any(u in out for u in us):
                continue
            ws = {label(eff(u)) for u in us}
            if len(ws) > 1:
                raise SystemExit(f"--width-map: engine group {pfx}{g} gets different choices {sorted(ws)} (one per "
                                 f"group; per-expert or other split maps need --allow-split-groups in <map>.options)")
    return out


def counts(width_choices: dict) -> dict:
    return dict(sorted(Counter(label(c) for c in width_choices.values()).items()))


def record(width_choices: dict, unit_roles: dict, st) -> dict:
    """meta.recipe.width_map.choices (the recipe is in the signature): {"units": {name: label}, "choices": {label:
    full description}}. Dense tensors by name; routed experts as one '<layer><experts>.<kind>' entry when every
    expert of that layer and kind (unit_roles: units(ck)) is mapped to the same choice, else one entry per mapped
    expert. st: the model settings."""
    _, exp_rx, _ = _rx(st)
    n_exp, by_kind = Counter(), {}
    for u in unit_roles:
        m = exp_rx.match(u)
        if m:
            n_exp[(m.group(1), m.group(3))] += 1
    units = {}
    for u, c in sorted(width_choices.items()):
        m = exp_rx.match(u)
        if m:
            by_kind.setdefault((m.group(1), m.group(3)), {})[u] = label(c)
        else:
            units[u] = label(c)
    for (pfx, kind), us in by_kind.items():
        if len(us) == n_exp[(pfx, kind)] and len(set(us.values())) == 1:
            units[f"{pfx}{st.experts_module}.{kind}"] = next(iter(us.values()))
        else:
            units.update(us)
    defs = {label(c): (c if isinstance(c, str) else c.describe()) for c in width_choices.values()}
    return {"units": dict(sorted(units.items())), "choices": dict(sorted(defs.items()))}


def plan(a, ck, choice, role_choice: dict, log) -> dict:
    """the CLI: {unit: choice} of --width-map (empty without it), its banner line logged.
    Not seen by --protect's file estimate (protect.plan sizes the file from the role table): the tiny-tensor shares
    and the recorded estimate are those of the map-free file; the floors themselves apply per tensor afterwards."""
    if not a.width_map:
        if a.allow_split_groups:
            raise SystemExit("--allow-split-groups without --width-map")
        return {}
    if a.attn == "plain8":
        raise SystemExit("--width-map with --attn plain8 (REFERENCE): one of the two decides the attention widths")
    groups, _ = read(a)
    from fitq.convert.driver import effective_moe_keep
    mk = effective_moe_keep(a)
    out = resolve(groups, units(ck), choice, role_choice, a.allow_split_groups, a.end, a.kernel, st=ck.settings,
                  moe_keep=mk, default_effort_override=a.effort)
    log(f"width map: {len(groups)} keys -> {len(out)} tensors: "
        + (", ".join(f"{k} {n}" for k, n in counts(out).items()) or "none")
        + (" (split groups allowed)" if a.allow_split_groups else ""))
    return out

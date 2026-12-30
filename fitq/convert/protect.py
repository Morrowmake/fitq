# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Protection rule (policy, `convert --protect auto|on|off`, default auto): every-token tensors are never stored
below a floor, whatever the role table says.

Usage share of a decoder linear = the tokens its input statistics saw / the layer's tokens (HessianHooks row counts;
the largest count of the layer = every token). A routed expert's share is experts_per_token / num_experts on average.

  tiny-exact  (every model, auto and on): an every-token tensor (share >= share_min) whose checkpoint size is
              < tensor_frac of the file, or whose role's whole-model total is < role_frac of the file, is stored exact
              (--protect-small plain8: an 8-bit floor instead). Routed experts are never protected.
              --protect-tiny-exempt ROLE[,ROLE] (off by default): the tiny test skips those trunk roles, so their
              tensors keep the role table's / width map's choice (e.g. a plan storing the mixers and the ple
              projections plain 8-bit: `--protect-tiny-exempt mixer,ple_proj`; a smaller --protect-tensor-frac misses
              roles that are tiny by their whole-model total, and moves other tensors).
  floor       auto: an every-token tensor stored below floor_bits whose share is >= bulk_factor x the size-weighted
              average share of the model's packed bulk is rounded with the floor code (the file's floor_bits default
              code) instead. MoE: attention ~100 % against a bulk of ~2 % -> floored; dense: share / bulk = 1 -> never.
              on: every every-token tensor below floor_bits is floored (no bulk test).
              Width map wins : a tensor the --width-map names explicitly keeps the map's width (the
              planner's measured choice) even below floor_bits; the floor applies only to tensors the map does not
              name. Tiny-exact still applies to mapped tensors. The mapped tensors below the floor (and not tiny) are
              listed in meta.recipe.protect.map_below_floor (absent when none: runs without such a map are unchanged).
share_min and floor_bits come from the model settings ``protect`` block when declared, or fall back cleanly to
``fitq.budget.rules.PROTECT_DEFAULTS`` (share_min=0.99, floor_bits=4) so tiny-exact always protects bottlenecks on
new architectures. ``--protect off`` disables enforcement (still logging would-protect decisions).
'The file' = an estimate of the output file's bytes from the checkpoint's shapes and the role table (before the rule):
packed weights at their code's bits, plain8 1 byte, exact as shipped, tables and the embedding by their --table /
--embedding storage; row scales ignored.
The rule's settings (and the estimate) are in meta.recipe.protect and the signature; each decision is in meta.stats
(`protected`, `protect_from`, `share`, `delta_bytes`). --protect off records nothing (the files before the rule).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from fitq.convert.roles import PACKED_ROLES

TENSOR_FRAC = 1e-4   # tiny-exact: a tensor below this share of the model
ROLE_FRAC = 1e-3     # tiny-exact: a role whose whole-model total is below this share
ROW_BYTES = {"exact": None, "int8row": 1.0}   # bytes per value of the row kinds (None: as shipped)
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "U8": 1, "I8": 1, "BOOL": 1}


def bits_of(c) -> float:
    """bits per weight of a role choice: a CodeChoice, 'plain8', or 'exact' (16)"""
    if c == "exact":
        return 16.0
    if c == "plain8":
        return 8.0
    return float(c.bits_per_weight)


def row_bytes(c):
    """bytes per value of a table / embedding storage (--table / --embedding: a kind name or a CodeChoice), None =
    as shipped"""
    return ROW_BYTES[c] if isinstance(c, str) else c.bits_per_weight / 8


@dataclass
class Protect:
    mode: str                       # 'auto' | 'on' | 'off' (off: decisions logged as 'would protect', not applied)
    tensor_frac: float              # tiny-exact: tensor < this share of the file
    role_frac: float                # tiny-exact: role's whole-model total < this share of the file
    small: str                      # 'exact' | 'plain8'
    floor_bits: int                 # floor width (bits): settings protect.floor_bits
    share_min: float                # every-token share: settings protect.share_min
    bulk_factor: float              # auto: share >= factor x bulk average -> floor
    floor_choice: object            # CodeChoice of the floor (the file's floor_bits default code)
    file_bytes: float               # estimate of the output file (before the rule; includes host tables for disk checks)
    role_bytes: dict = field(default_factory=dict)   # checkpoint bytes per packed trunk role (whole model)
    bulk_share: float = 1.0         # size-weighted average usage share of the packed bulk
    tiny_exempt: tuple = ()         # --protect-tiny-exempt: trunk roles the tiny test skips (empty = off)
    would: dict = field(default_factory=dict)        # --protect off: this process's would-protect decisions (log only)
    map_below: tuple = ()           # width-map units kept below floor_bits by the map (set by map_wins)
    blockfp_units: frozenset = field(default_factory=frozenset)  # 2.0-dev: block-FP tiny 16-aligned linears -> plain8
    tiny_base_bytes: float | None = None  # GPU-resident model bytes (excludes CPU-only host tables); None -> file_bytes

    def record(self) -> dict:
        """meta.recipe.protect (signature input)"""
        r = dict(mode=self.mode, tensor_frac=self.tensor_frac, role_frac=self.role_frac, small=self.small,
                 floor_bits=self.floor_bits, floor_code=label(self.floor_choice), bulk_factor=self.bulk_factor,
                 share_min=self.share_min, file_bytes_est=int(self.file_bytes), bulk_share=round(self.bulk_share, 6),
                 role_bytes={r: int(b) for r, b in sorted(self.role_bytes.items())})
        if self.tiny_base_bytes is not None and int(self.tiny_base_bytes) != int(self.file_bytes):
            r["tiny_base_bytes_est"] = int(self.tiny_base_bytes)
        if self.tiny_exempt:   # recorded only when on: without the option the record (and signature) is unchanged
            r["tiny_exempt"] = list(self.tiny_exempt)
        if self.map_below:   # recorded only when a width map puts a non-tiny tensor below the floor
            r["map_below_floor"] = list(self.map_below)
        floor_setting = getattr(self.floor_choice, "setting", None)
        if floor_setting is not None:   # record the floor code's exact setting beside its label
            r["floor_setting"] = floor_setting
        return r

    def tiny(self, role: str, nbytes: int) -> bool:
        base = self.file_bytes if self.tiny_base_bytes is None else self.tiny_base_bytes
        return role not in self.tiny_exempt and (
            nbytes < self.tensor_frac * base
            or (role in self.role_bytes and self.role_bytes[role] < self.role_frac * base))

    def map_wins(self, width_choice: dict, unit_roles: dict, ck) -> tuple:
        """the width-map units (non-expert, not tiny) whose mapped width is below floor_bits: the map keeps them
        there (decide(mapped=True)); sets and returns self.map_below"""
        out = []
        for u, c in sorted(width_choice.items()):
            role = unit_roles.get(u)
            if role is None or role == "experts" or c == "exact" or bits_of(c) >= self.floor_bits:
                continue
            k = (u + ".weight") if (u + ".weight") in ck.map else u
            info = ck.info(k)
            numel = 1
            for s in info["shape"]:
                numel *= s
            if info.get("blockfp"):
                from fitq.format.blockfp import bits_per_weight
                nb = numel * bits_per_weight(info["blockfp"]) / 8
            else:
                nb = numel * DTYPE_BYTES.get(info["dtype"], 2)
            if not self.tiny(role, nb):
                out.append(u)
        self.map_below = tuple(out)
        return self.map_below

    def decide(self, role: str, current, share: float, nbytes: int, numel: int, mapped: bool = False,
               *, unit: str | None = None, shape: tuple[int, ...] | None = None):
        """(choice, info): the choice a tensor is rounded / stored with ('exact', 'plain8' or a CodeChoice) and the
        decision record (None when the rule leaves it as the role table says). mapped: the width map names the
        tensor; its width then wins over the floor (tiny-exact still applies)."""
        if role == "experts" or role not in PACKED_ROLES or share < self.share_min:
            return current, None
        cur_bits = bits_of(current)
        if self.tiny(role, nbytes):
            is_bfp_16 = (
                unit is not None
                and unit in self.blockfp_units
                and shape is not None
                and len(shape) == 2
                and int(shape[0]) % 16 == 0
                and int(shape[1]) % 16 == 0
            )
            want, why = ("plain8" if is_bfp_16 else self.small), "tiny"
        elif mapped:
            return current, None
        elif self.mode == "on" or share >= self.bulk_factor * self.bulk_share:   # off: logged under the auto rule
            want, why = self.floor_choice, "floor"
        else:
            return current, None
        if bits_of(want) <= cur_bits:
            return current, None
        delta = numel * (bits_of(want) - cur_bits) / 8 if want != "exact" else nbytes - numel * cur_bits / 8
        return want, dict(protected=label(want), protect_from=label(current), protect_why=why,
                          share=round(share, 6), delta_bytes=int(delta))


def label(c) -> str:
    """'exact' / 'plain8' / 'code:effort'"""
    return c if isinstance(c, str) else f"{c.name}:{c.effort}"


# Universal per-tensor reconstruction-error guard (non-expert linears).
# Catches degenerate non-Gaussian matrices (e.g., near-identity joining projections like
# `0.85 * I + small` under block-128 Hadamard rotation) whose relative weight-space MSE
# blows past the codebook's expected distortion by an order of magnitude (e.g., 5.6% vs 0.03%
# at 6-bit), promoting them automatically to `exact` BF16 instead of writing damaged tensors.
RECON_GUARD_RATIO: float = 20.0
RECON_GUARD_MIN_WMSE: dict[str, float] = {
    "plain8": 0.005,   # 0.5%  (expected ~0.003%)
    "fq6":    0.010,   # 1.0%  (expected ~0.030%; catches 5.6% with 5.6x margin)
    "fq5p5":  0.015,   # 1.5%  (expected ~0.060%)
    "fq5":    0.025,   # 2.5%  (expected ~0.115%)
    "fq4p5":  0.045,   # 4.5%  (expected ~0.23%)
    "fq4":    0.080,   # 8.0%  (expected ~0.45%)
}
RECON_GUARD_LOWBIT_MIN_WMSE: float = 0.15
RECON_GUARD_MAX_WMSE: float = 0.95


def recon_guard_limit(code_or_label) -> float:
    """Return the maximum allowable relative weight-space MSE (`||W - Q||^2 / ||W||^2`)
    for a non-expert linear encoded with ``code_or_label`` before auto-promoting to exact.

    Accepts a ``CodeChoice``, ``'plain8'`` / ``'int8'``, or a code label like ``'fq6:1x'``.
    Returns ``float('inf')`` for ``'exact'`` / unknown non-quantized kinds.
    For ultra-low-bit codes (e.g. ``fq0p5`` with nominal Gaussian distortion ~0.55), the
    threshold always clears normal Gaussian distortion safely (never capping below 1.5x
    expected MSE) while still catching catastrophic blowups (>0.95 or non-finite).
    """
    import math
    if code_or_label is None or code_or_label == "exact":
        return float("inf")
    if isinstance(code_or_label, str):
        base = code_or_label.partition(":")[0].strip().lower()
    else:
        base = str(getattr(code_or_label, "name", "")).partition(":")[0].strip().lower()
    if base in ("", "exact", "asis"):
        return float("inf")
    if base in ("plain8", "int8"):
        return float(RECON_GUARD_MIN_WMSE["plain8"])
    from fitq.budget.rules import WIDTH_MSE
    w_key = "8" if base == "plain8" else base
    expected = WIDTH_MSE.get(w_key)
    floor = RECON_GUARD_MIN_WMSE.get(base, RECON_GUARD_LOWBIT_MIN_WMSE)
    if expected is None or not math.isfinite(float(expected)):
        return float(min(RECON_GUARD_MAX_WMSE, max(floor, RECON_GUARD_LOWBIT_MIN_WMSE)))
    exp_f = float(expected)
    # Never cap below 1.5x expected Gaussian MSE (prevents false promotion on valid fq0p5 ~0.552).
    if exp_f >= 0.40:
        return float(max(RECON_GUARD_MAX_WMSE, 1.5 * exp_f))
    return float(min(RECON_GUARD_MAX_WMSE, max(floor, RECON_GUARD_RATIO * exp_f)))


def check_recon_guard(code_or_label, wmse: float) -> tuple[bool, float]:
    """Return ``(triggered, limit)`` for relative weight-space MSE ``wmse``."""
    import math
    limit = recon_guard_limit(code_or_label)
    if not math.isfinite(limit):
        return False, limit
    if not math.isfinite(float(wmse)):
        return True, limit
    return bool(float(wmse) > limit), limit


def plan(a, arch, choice, role_choice: dict, mtp_choice, head_choice, table_choice="exact",
         embedding_choice="int8row", log=None, *, mtp_experts_choice=None) -> Protect | None:
    """the rule for --protect auto|on|off (off: decisions are only logged), from the checkpoint's shapes, the role
    table and the model family's constants (settings `protect`), falling back to universal FITQ 1.0 defaults
    (share_min=0.99, floor_bits=4, tensor_frac=1e-4, role_frac=1e-3) whenever settings `protect` is None so
    `tiny-exact` ALWAYS protects tiny every-token bottlenecks on ALL architectures. Explicit --protect off
    returns None cleanly when no family constants are set."""
    from fitq.budget.rules import PROTECT_DEFAULTS
    from fitq.format.codes import CodeChoice, default_code
    if a.protect not in ("auto", "on", "off"):
        raise SystemExit(f"--protect {a.protect!r}: must be one of 'auto', 'on', 'off'")
    const = arch.st.protect
    if const is None:
        if a.protect == "off":
            return None
        const = {
            "share_min": float(PROTECT_DEFAULTS["share_min"]),
            "floor_bits": int(PROTECT_DEFAULTS["floor_bits"]),
            "source": "universal FITQ 2.0 protect defaults",
        }
        if log is not None:
            log(f"protect {a.protect}: model settings {arch.st.name} define no family protect constants; "
                f"using universal defaults (share_min={const['share_min']}, floor_bits={const['floor_bits']})")
    if default_code(const["floor_bits"]) is None:   # require a registered default code for the floor width
        raise SystemExit(f"model settings {arch.st.name}: protect.floor_bits {const['floor_bits']} has no default code "
                         f"in this format")
    ck = arch.ck
    E = arch.st.value(arch.tc, "num_experts") or 0
    k = arch.st.value(arch.tc, "experts_per_token") or 0
    exp_share = k / E if E else 1.0
    total, gpu_total, role_bytes, bulk_w, bulk_s = 0.0, 0.0, {}, 0.0, 0.0
    for name in ck.map:
        role, kind = arch.st.classify(name)
        info = ck.info(name)
        numel = 1
        for s in info["shape"]:
            numel *= s
        nb = numel * DTYPE_BYTES.get(info["dtype"], 2)
        if info.get("blockfp"):   # shipped block-scaled (NVFP4 / MXFP8): its bytes as shipped
            from fitq.format.blockfp import bits_per_weight
            nb = numel * bits_per_weight(info["blockfp"]) / 8
        is_host_only = (role == "table") or bool(arch.st.host_side(name))
        if role in PACKED_ROLES:
            c = role_choice.get(role, choice)
            est_b = numel * bits_of(c) / 8 if c not in ("exact", "asis") else nb
            total += est_b
            if not is_host_only:
                gpu_total += est_b
            role_bytes[role] = role_bytes.get(role, 0) + nb
            share = exp_share if role == "experts" else 1.0
            bulk_w += nb
            bulk_s += nb * share
        elif role == "table":
            tb = row_bytes(table_choice)
            total += nb if tb is None else numel * tb
        elif role == "embedding":
            eb = row_bytes(embedding_choice)
            est_b = nb if eb is None else numel * eb
            total += est_b
            if not is_host_only:
                gpu_total += est_b
        elif role == "head":
            if head_choice == "exact":
                est_b = nb
            elif head_choice in (None, "int8row"):
                est_b = numel * 1.0
            else:
                est_b = numel * bits_of(head_choice) / 8
            total += est_b
            if not is_host_only:
                gpu_total += est_b
        elif role in ("mtp", "mtp_experts", "mtp_fc"):
            if getattr(a, "mtp", None) == "omit":
                continue
            mc = mtp_experts_choice if (role == "mtp_experts" and mtp_experts_choice is not None) else mtp_choice
            if kind == "packed" and mc is not None:
                est_b = numel * bits_of(mc) / 8
            else:
                est_b = nb
            total += est_b
            if not is_host_only:
                gpu_total += est_b
        elif role == "vision":
            vmode = getattr(a, "vision", "exact")
            if vmode == "omit":
                continue
            if len(info["shape"]) == 2 and name.endswith(".weight"):
                if vmode in ("int8", "int8row", "plain8"):
                    est_b = numel * 1.0
                elif vmode != "exact":
                    from fitq.format.codes import ALL_CODES, code_info
                    vc = vmode.partition(":")[0]
                    if vc in ALL_CODES and info["shape"][0] % 16 == 0 and info["shape"][1] % 16 == 0:
                        est_b = numel * float(code_info(vc, snapshot="2.0")["bits"]) / 8
                    else:
                        est_b = nb
                else:
                    est_b = nb
            else:
                est_b = nb
            total += est_b
            if not is_host_only:
                gpu_total += est_b
        else:
            total += nb
            if not is_host_only:
                gpu_total += nb
    from fitq.convert.cli_args import effective_starts
    floor = CodeChoice(default_code(const["floor_bits"]), None, None, a.kernel, starts=effective_starts(a))
    exempt = tuple(sorted({r for r in (a.protect_tiny_exempt or "").split(",") if r}))
    bad = [r for r in exempt if r == "experts" or r not in PACKED_ROLES]
    if bad:
        raise SystemExit(f"--protect-tiny-exempt: {bad} not trunk roles; one or more of "
                         f"{sorted(PACKED_ROLES - {'experts'})}, comma-separated")
    bfp_units = frozenset(
        k[:-len(".weight")] if k.endswith(".weight") else k
        for k in ck.map
        if hasattr(ck, "blockfp") and ck.blockfp(k) is not None
    )
    return Protect(mode=a.protect, tensor_frac=TENSOR_FRAC, role_frac=ROLE_FRAC, small="exact",
                   floor_bits=const["floor_bits"], share_min=const["share_min"], bulk_factor=10.0,
                   floor_choice=floor, file_bytes=total, role_bytes=role_bytes,
                   bulk_share=bulk_s / bulk_w if bulk_w else 1.0, tiny_exempt=exempt,
                   blockfp_units=bfp_units,
                   tiny_base_bytes=(gpu_total if gpu_total > 0 else total))


def table(stats: dict) -> list[str]:
    """Printed protection table from meta.stats entries: per role and decision, tensors, from -> to, GB"""
    rows = {}
    for n, s in stats.items():
        if not isinstance(s, dict) or "protected" not in s:
            continue
        key = (s.get("role", "?"), s.get("protect_why", "?"), s.get("protect_from", "?"), s["protected"])
        r = rows.setdefault(key, [0, 0])
        r[0] += 1
        r[1] += int(s.get("delta_bytes", 0))
    out = [f"{'role':12s} {'why':5s} {'from':22s} {'to':22s} {'tensors':>7s} {'+GB':>8s}"]
    tot = 0
    for (role, why, fr, to), (n, d) in sorted(rows.items()):
        out.append(f"{role:12s} {why:5s} {fr:22s} {to:22s} {n:7d} {d / 1e9:8.3f}")
        tot += d
    out.append(f"{'total':12s} {'':5s} {'':22s} {'':22s} {sum(r[0] for r in rows.values()):7d} {tot / 1e9:8.3f}")
    return out

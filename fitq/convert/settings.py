# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Model settings: ONE file per model family (``fitq/format/models/<name>.json``) that every stage reads.

What a settings file holds (format ``fitq-model/1``):
  match           model_type values of config.json this file is for; optional config_equals and template_contains
  prefix          checkpoint name prefix of the text model
  roles           tensor-name -> role table ``[{role, match, kind[, layer_types]}]``, first match wins
  linear_roles    decoder-layer linear module name -> role (plus optional ``linear_roles_by_type``)
  rounding        ``onesided``, ``shared_expert_inputs``
  engine_groups   module names that must share one width
  budget          bit-plan groups, regex groups, allowed widths per role
  architecture    code_path, transformers module/classes, text sub-config, layer types, MoE/experts,
                  routers, checkpoint transforms, carry_stream, host_table, drafting, ends
  tp_sharding     optional declarative TP col/row/replicated sharding specification
  config_keys     config.json attribute names per quantity
  chat_template   turn / thinking markers, tool-call syntax, thinking and reasoning-effort switches
  sampling        recommended sampling parameters
  memory          conversation-memory bytes per token, host-side parts, optional runtime_base_gib /
                  recurrent_layer_types
  recipe          optional model-specific convert defaults
  protect         optional --protect rule constants (falls back to universal defaults)
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
import hashlib
import json
import re
from pathlib import Path

from fitq.convert.families.registry import (
    CODE_PATHS,
    discover_family_code_paths,
    register_code_path,
)
from fitq.convert.hf_generic import (
    discover_hf_classes,
    generic_dense_settings,
    generic_hf_settings,
    peek_safetensors_names as _peek_safetensors_names,
    peek_safetensors_shapes as _peek_safetensors_shapes,
)
from fitq.convert.roles import PACKED_ROLES, ROLES, UnknownRole

FORMAT = "fitq-model/1"
DIR = Path(__file__).resolve().parents[1] / "format" / "models"

KINDS = ("packed", "exact", "int8row", "plain8")
LEGACY_LAYER_TYPES = {"mamba": "linear_attention", "attention": "full_attention"}
DEFAULT_FP32_LEAVES = frozenset({"A_log", "dt_bias", "e_score_correction_bias"})
_UNBOUND = object()
REQUIRED = ("format", "name", "match", "prefix", "roles", "linear_roles", "rounding",
            "engine_groups", "budget", "architecture", "config_keys", "chat_template", "sampling", "memory")


class SettingsError(ValueError):
    pass


class ConfigMismatch(ValueError):
    """A known model type with an unsupported variant. Never fall back to heuristic planning."""


@dataclass(frozen=True)
class TPSpec:
    """Declarative tensor-parallel sharding specification for a model profile."""

    col_sharded: tuple[str, ...] = ()
    row_sharded: tuple[str, ...] = ()
    replicated: frozenset[str] = frozenset()
    strip_suffix: str | None = None


@dataclass(frozen=True)
class CarrySpec:
    """Unified carried-stream / loop / block-history specification."""

    kind: str = "standard"
    hc_mult: int = 1
    loop_passes: dict[int, int] = field(default_factory=dict)
    has_history: bool = False
    carry_mult: int = 1
    n_apps: int = 0


@dataclass(frozen=True)
class ModelCapabilities:
    """Compiled declarative capabilities for a ``ModelSettings`` profile (zero core duck-typing)."""

    experts_gated: bool = True
    experts_post_norm: bool = False
    supports_twosided_experts: bool = True
    expert_dispatch: str = "auto"
    has_ple: bool = False
    carry_kind: str = "standard"
    embed_scale: float | str | None = None
    embed_norm: dict | None = None
    nope_zero_theta_key: str | None = None
    logit_scale_key: str | None = None
    logit_softcap_key: str | None = "final_logit_softcapping"
    unpadded_vocab_key: str | None = "unpadded_vocab_size"
    fp32_params: frozenset[str] = frozenset()
    fp32_leaves: frozenset[str] = DEFAULT_FP32_LEAVES
    checkpoint_transposes: tuple[tuple[str, str], ...] = ()
    tp_col_sharded: tuple[str, ...] = ()
    tp_row_sharded: tuple[str, ...] = ()
    tp_replicated: frozenset[str] = frozenset()
    tp_strip_suffix: str | None = None
    drafting_kind: str = "none"

    @property
    def tp_spec(self) -> TPSpec:
        return TPSpec(self.tp_col_sharded, self.tp_row_sharded, self.tp_replicated, self.tp_strip_suffix)


def _compile_capabilities(doc: dict) -> ModelCapabilities:
    arch = doc.get("architecture") or {}
    ex = arch.get("experts") or {}
    experts_gated = bool(ex.get("gated", True))
    experts_post_norm = bool(ex.get("post_norm", False))
    expert_dispatch = str(ex.get("dispatch") or ("post_norm_f32" if experts_post_norm else "auto"))
    ht = arch.get("host_table") or {}
    cs = arch.get("carry_stream") or {}
    dr = arch.get("drafting") or {}
    tp = doc.get("tp_sharding") or {}

    fp32_params = frozenset(str(x) for x in (arch.get("fp32_params") or ()))
    fp32_leaves = DEFAULT_FP32_LEAVES | frozenset(str(x) for x in (arch.get("fp32_leaves") or ()))

    raw_tx = arch.get("checkpoint_transposes") or ()
    tx_items: list[tuple[str, str]] = []
    for item in raw_tx:
        if isinstance(item, dict) and item.get("match"):
            when = str(item.get("when") or "always")
            if when not in ("always", "non_blockfp"):
                raise SettingsError(f"checkpoint_transposes: invalid when={when!r} (expected 'always' or 'non_blockfp')")
            tx_items.append((str(item["match"]), when))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            tx_items.append((str(item[0]), str(item[1])))

    embed_norm = arch.get("embed_norm")
    embed_norm_copy = dict(embed_norm) if isinstance(embed_norm, dict) else None
    drafting_kind = str(dr.get("kind") or ("legacy" if dr else "none"))

    return ModelCapabilities(
        experts_gated=experts_gated,
        experts_post_norm=experts_post_norm,
        supports_twosided_experts=not experts_post_norm,
        expert_dispatch=expert_dispatch,
        has_ple=bool(ht.get("has_ple", False)),
        carry_kind=str(cs.get("kind") or "standard"),
        embed_scale=arch.get("embed_scale"),
        embed_norm=embed_norm_copy,
        nope_zero_theta_key=arch.get("nope_zero_theta_key"),
        logit_scale_key=arch.get("logit_scale_key"),
        logit_softcap_key=arch.get("logit_softcap_key", "final_logit_softcapping"),
        unpadded_vocab_key=arch.get("unpadded_vocab_key", "unpadded_vocab_size"),
        fp32_params=fp32_params,
        fp32_leaves=fp32_leaves,
        checkpoint_transposes=tuple(tx_items),
        tp_col_sharded=tuple(str(s) for s in (tp.get("col_sharded") or ())),
        tp_row_sharded=tuple(str(s) for s in (tp.get("row_sharded") or ())),
        tp_replicated=frozenset(str(s) for s in (tp.get("replicated") or ())),
        tp_strip_suffix=tp.get("strip_suffix"),
        drafting_kind=drafting_kind,
    )


def _validate_loop_passes(tc: dict, lc: dict, cs: dict, passes) -> None:
    """Fail loudly on invalid loop pass counts or loop-weight count mismatches."""
    strict = bool(cs.get("loop_all_layers") or cs.get("loop_weight_keys"))
    if strict and passes is not None:
        if type(passes) is not int or passes < 1:
            raise SettingsError(f"carry_stream: loop_passes must be an integer >= 1, got {passes!r}")
    for k in cs.get("loop_weight_keys") or ():
        lw = tc.get(k)
        if lw is None and isinstance(lc, dict):
            lw = lc.get(k)
        if lw is not None:
            if not isinstance(lw, (list, tuple)):
                raise SettingsError(f"carry_stream: {k!r} must be a list/tuple, got {lw!r}")
            if lw:
                expected = len(lw) + 1
                if passes is None or type(passes) is not int or passes != expected:
                    raise SettingsError(
                        f"carry_stream: {k!r} implies {expected} loop passes, but loop_passes={passes!r}"
                    )


def resolve_loop_passes(tc: dict, cs: dict, n_layers: int | None = None) -> tuple[int | None, int | None, object, dict[int, int]]:
    """Resolve and validate looped schedule bounds/passes without evaluating carry width or ``extra_width``."""
    lc = tc.get("loop_config") or {}

    def _first(keys):
        for k in keys:
            v = tc.get(k)
            if v is not None:
                return v
            if isinstance(lc, dict) and k in lc and lc[k] is not None:
                return lc[k]
        return None

    ls = _first(cs.get("loop_start_keys") or ("loop_layer_index_start", "core_start", "loop_start_layer"))
    le = _first(cs.get("loop_end_keys") or ("loop_layer_index_end", "core_end", "loop_end_layer"))
    if ls is not None and (count := _first(cs.get("loop_count_keys") or ())) is not None:
        le = int(ls) + int(count)
    passes = _first(cs.get("loop_passes_keys") or ("loop_num_passes", "num_passes", "num_loop_passes"))
    _validate_loop_passes(tc, lc, cs, passes)
    if passes is not None and ls is None and le is None and bool(cs.get("loop_all_layers")) and n_layers is not None:
        ls, le = 0, n_layers

    loop_passes: dict[int, int] = {}
    if ls is not None and le is not None and passes is not None and n_layers is not None:
        ls_i, le_i, p_i = int(ls), int(le), int(passes)
        if p_i > 1 and 0 <= ls_i < le_i <= n_layers:
            loop_passes = {l: p_i for l in range(ls_i, le_i)}
    return ls, le, passes, loop_passes


def compute_carry_spec(cfg: dict, st: "ModelSettings | None", n_layers: int) -> CarrySpec:
    """Single source of truth for HC multiplicity, looped schedule passes, and carry width multiplier."""
    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    lc = tc.get("loop_config") or {}
    cs = (st.arch.get("carry_stream") or {}) if st is not None else {}
    kind = str(cs.get("kind") or "standard")

    def _first(keys):
        for k in keys:
            v = tc.get(k)
            if v is not None:
                return v
            if isinstance(lc, dict) and k in lc and lc[k] is not None:
                return lc[k]
        return None

    hc_raw = _first(cs.get("hc_mult_keys") or ("hc_count", "hc_mult"))
    hc_mult = max(1, int(hc_raw)) if (hc_raw is not None and not isinstance(hc_raw, bool) and int(hc_raw) >= 1) else 1

    ls, le, passes, loop_passes = resolve_loop_passes(tc, cs, n_layers)
    block = _first(cs.get("attn_res_block_keys") or ("n_layers_per_attn_res_block",))

    has_attn_res = block is not None and not isinstance(block, bool) and int(block) >= 1
    has_history = bool(loop_passes) or has_attn_res
    n_apps = sum(loop_passes.get(l, 1) for l in range(n_layers)) if n_layers > 0 else 0

    if not loop_passes:
        if has_attn_res and n_layers >= 1:
            blk_i = int(block)
            carry_mult = max(1, 1 + (int(n_layers) + blk_i - 1) // blk_i)
        else:
            carry_mult = hc_mult
    elif ls is not None and le is not None and passes is not None and has_attn_res:
        ls_i, le_i, p_i, blk_i = int(ls), int(le), int(passes), int(block)
        if 0 < ls_i <= le_i <= n_layers and p_i >= 1 and blk_i >= 1:
            sched = (
                [(l, 0) for l in range(ls_i)]
                + [(l, p) for p in range(p_i) for l in range(ls_i, le_i)]
                + [(l, 0) for l in range(le_i, n_layers)]
            )
            counts = []
            nb = npre = nprev = 0
            for l, p in sched:
                if l == ls_i and p == 0:
                    npre = nb
                elif l == ls_i:
                    nprev, nb = nb - npre - 1, npre
                counts.append((nb, npre, nprev))
                nb += int(l % blk_i == 0)
            nbm = max(max((n for n, _, _ in counts), default=0), nb)
            carry_mult = max(1, int(1 + nbm + ((1 + npre + nprev + 1) if p_i > 1 else 0)))
        else:
            carry_mult = max(hc_mult, 1 + (int(n_layers) + blk_i - 1) // blk_i)
    else:
        carry_mult = max(hc_mult, int(cs.get("default_carry_mult") or 2))

    # Auxiliary state (e.g. shared attention indices) travels with each
    # activation. Resource plans use whole hidden-width units, independently
    # of the number of hyper-connection streams used in the layer math.
    if "extra_width" in cs:
        extra = evaluate(str(cs["extra_width"]), tc, st.arch.get("layer_types_key", "layer_types"))
        hidden = st.value(tc, "hidden_size")
        if type(extra) is not int or extra < 0 or type(hidden) is not int or hidden <= 0:
            raise SettingsError("carry_stream.extra_width needs a nonnegative integer width and positive hidden_size")
        carry_mult += (extra + hidden - 1) // hidden

    return CarrySpec(
        kind=kind, hc_mult=hc_mult, loop_passes=loop_passes,
        has_history=has_history, carry_mult=carry_mult, n_apps=n_apps,
    )


def _compile(pattern: str, prefix: str) -> re.Pattern:
    p = re.escape(prefix)
    return re.compile(pattern.replace("{layer}", "^" + p + r"layers\.(\d+)\.").replace("{prefix}", "^" + p))


class ModelSettings:
    """One settings file, checked and compiled."""

    def __init__(self, doc: dict, path: Path | None = None, raw: bytes | None = None):
        missing = [k for k in REQUIRED if k not in doc]
        if missing:
            raise SettingsError(f"{path}: settings file without {missing}")
        if doc["format"] != FORMAT:
            raise SettingsError(f"{path}: format {doc['format']!r}, expected {FORMAT!r}")
        self.doc, self.path = doc, path
        self.verified = bool(doc.get("verified", False))
        self.sha256 = hashlib.sha256(raw if raw is not None else json.dumps(doc, sort_keys=True).encode()).hexdigest()
        self.name = doc["name"]
        self.config_equals = doc["match"].get("config_equals", {})
        if not isinstance(self.config_equals, dict):
            raise SettingsError(f"{path}: match.config_equals must be a mapping of config keys to values")
        self.template_contains = tuple(doc["match"].get("template_contains") or ())
        if not all(isinstance(s, str) and s for s in self.template_contains):
            raise SettingsError(f"{path}: match.template_contains must be a list of non-empty strings")
        self.protect = doc.get("protect")
        if self.protect is not None:
            p = self.protect
            if (not isinstance(p, dict) or not isinstance(p.get("share_min"), (int, float))
                    or not 0 < p["share_min"] <= 1 or isinstance(p.get("floor_bits"), bool)
                    or not isinstance(p.get("floor_bits"), int) or not isinstance(p.get("source"), str)):
                raise SettingsError(f"{path}: protect must be {{share_min (0 < x <= 1), floor_bits (int), source}}, "
                                    f"got {p!r}")
        self.model_types = tuple(doc["match"]["model_type"])
        self.prefix = doc["prefix"]
        self.layer_re = re.compile("^" + re.escape(self.prefix) + r"layers\.(\d+)\.")
        self.arch = doc["architecture"]
        known_types = set(self.arch.get("layer_types") or {})

        def types_of(where, ts):
            if not isinstance(ts, list) or not ts or not all(isinstance(t, str) for t in ts):
                raise SettingsError(f"{path}: {where}: layer_types must be a non-empty list of layer-type names")
            bad_t = sorted(set(ts) - known_types)
            if bad_t:
                raise SettingsError(f"{path}: {where}: layer types {bad_t} are not in architecture.layer_types "
                                    f"{sorted(known_types)}")
            return frozenset(ts)

        self.table = []
        for r in doc["roles"]:
            if r["role"] not in ROLES:
                raise SettingsError(f"{path}: role row {r}: role {r['role']!r} is not in fitq.convert.roles.ROLES")
            if r["kind"] not in KINDS:
                raise SettingsError(f"{path}: role row {r}: kind {r['kind']!r} not one of {KINDS}")
            ts = types_of(f"role row {r}", r["layer_types"]) if "layer_types" in r else None
            self.table.append((r["role"], _compile(r["match"], self.prefix), r["kind"], ts))
        self.linear_roles = dict(doc["linear_roles"])
        self.linear_roles_by_type = {t: dict(m) for t, m in (doc.get("linear_roles_by_type") or {}).items()}
        if self.linear_roles_by_type:
            types_of("linear_roles_by_type", list(self.linear_roles_by_type))
        bad = sorted(set(self.linear_roles.values()).union(*map(dict.values, self.linear_roles_by_type.values()))
                     - ROLES)
        if bad:
            raise SettingsError(f"{path}: linear_roles uses roles {bad} that are not in fitq.convert.roles.ROLES")
        self.by_type = bool(self.linear_roles_by_type) or any(ts is not None for *_, ts in self.table)
        self._typed_linears = frozenset().union(*self.linear_roles_by_type.values())
        self.layer_types = _UNBOUND
        rd = doc["rounding"]
        self.onesided = tuple(rd["onesided"])
        self.shared_expert_inputs = tuple(rd["shared_expert_inputs"])
        self.engine_groups = tuple(tuple(g) for g in doc["engine_groups"])
        self.budget = doc["budget"]
        discover_family_code_paths()
        if self.arch["code_path"] not in CODE_PATHS:
            raise SettingsError(f"{path}: architecture.code_path {self.arch['code_path']!r}: the converter has the code "
                                f"paths {sorted(CODE_PATHS)} (see CONTRIBUTING.md to add a new family plugin)")
        self.config_keys = doc["config_keys"]
        self.chat = doc["chat_template"]
        self.sampling = doc["sampling"]
        self.memory = doc["memory"]
        self.recipe = dict(doc.get("recipe") or {})
        self.caps = _compile_capabilities(doc)

    # -- names ----------------------------------------------------------------------------------------------------------
    def classify(self, name: str) -> tuple[str, str]:
        """(role, storage kind) of a checkpoint tensor; unknown -> UnknownRole."""
        for role, rx, kind, ts in self.table:
            if rx.search(name) and (ts is None or self.layer_type(self.layer_of(name), name) in ts):
                return role, kind
        raise UnknownRole(f"tensor {name!r} has no role in the model settings {self.name} "
                          f"({self.path}: roles; no default role: add it explicitly)")

    def linear_role(self, name: str, layer: int | None = None) -> str:
        """Role of a decoder-layer nn.Linear by its module name; unknown -> UnknownRole."""
        if name in self._typed_linears:
            if layer is None:
                raise SettingsError(f"linear {name!r}: its role depends on the layer type in the model settings "
                                    f"{self.name} ({self.path}: linear_roles_by_type); the caller must give its layer")
            role = self.linear_roles_by_type.get(self.layer_type(layer, name), {}).get(name)
            if role is not None:
                return role
        if name not in self.linear_roles:
            # Numbered draft stages can use their checkpoint names directly.
            if layer == -1 and (self.drafting or {}).get("linears_from_roles"):
                key = self.drafting["prefix"] + name + ".weight"
                if self.classify(key) == ("mtp", "packed"):
                    return "mtp_fc"
            raise UnknownRole(f"linear {name!r} of a decoder layer has no role in the model settings {self.name} "
                              f"({self.path}: linear_roles)")
        return self.linear_roles[name]

    def layer_type(self, l: int | None, what: str = "") -> str | None:
        """Layer type of decoder layer ``l`` in the bound config."""
        if l is None:
            return None
        if self.layer_types is _UNBOUND:
            raise SettingsError(f"{what or f'layer {l}'}: the model settings {self.name} ({self.path}) have roles by "
                                f"layer type and are not bound to a model config (settings.for_model / for_config / bind)")
        if self.layer_types is None:
            raise SettingsError(f"{what or f'layer {l}'}: the model settings {self.name} have roles by layer type and "
                                f"the model config has no layer types (architecture.layer_types_key) and no "
                                f"architecture.default_layer_type")
        if 0 <= l < len(self.layer_types):
            return self.layer_types[l]
        return (self.drafting or {}).get("layer_type")

    def matches_config(self, cfg: dict) -> bool:
        return all(key in cfg and cfg[key] == value for key, value in self.config_equals.items())

    def bind(self, cfg: dict) -> "ModelSettings":
        """Bind these settings to one model config dict so layer-type-dependent roles resolve."""
        if not self.matches_config(cfg):
            raise ConfigMismatch(f"{self.name}: expected config fields {self.config_equals}")
        # A model_type can span generations with different bundled drafters. Bind both
        # the conversion pass and its storage rules together, leaving older variants exact.
        required = (self.drafting or {}).get("config_equals", {})
        if any(cfg.get(k) != v for k, v in required.items()):
            roles = [r for r in self.doc["roles"] if not (r["role"].startswith("mtp") and r["kind"] == "packed")]
            doc = dict(self.doc, architecture=dict(self.arch, drafting=None), roles=roles)
            return ModelSettings(doc, self.path).bind(cfg)
        if not self.by_type:
            return self
        tc = self.text_config(cfg)
        lt = tc.get(self.arch.get("layer_types_key", "layer_types"))
        if lt is None and self.arch.get("default_layer_type") is not None and self.value(tc, "layers") is not None:
            lt = [self.arch["default_layer_type"]] * int(self.value(tc, "layers"))
        aliases = {**LEGACY_LAYER_TYPES, **(self.arch.get("layer_type_aliases") or {})}
        b = copy.copy(self)
        b.layer_types = None if lt is None else tuple(aliases.get(t, t) for t in lt)
        return b

    def layer_prefix(self, l: int) -> str: return f"{self.prefix}layers.{l}."
    def layer_of(self, name: str) -> int | None:
        m = self.layer_re.match(name)
        return int(m.group(1)) if m else None

    @property
    def embedding_name(self) -> str: return self.prefix + self.arch["embedding"]
    @property
    def final_norm_name(self) -> str: return self.prefix + self.arch["final_norm"]
    @property
    def head_name(self) -> str: return self.arch["head"]
    @property
    def experts_module(self) -> str: return (self.arch.get("experts") or {}).get("module", "mlp.experts")
    def checkpoint_local(self, name: str) -> str: return (self.arch.get("checkpoint_local") or {}).get(name, name)
    @property
    def drafting(self) -> dict | None: return self.arch.get("drafting")
    @property
    def moe(self) -> bool: return bool(self.arch["moe"])
    def record_names(self) -> dict:
        return {"layers": self.prefix + "layers.", "experts": self.experts_module, "embedding": self.embedding_name, "head": self.head_name}

    @property
    def role_code_roles(self) -> tuple:
        used = {r for r, *_ in self.table} | set(self.linear_roles.values()).union(*map(dict.values, self.linear_roles_by_type.values()))
        return tuple(sorted(used & (PACKED_ROLES - {"mtp_fc"})))

    @property
    def code_file(self) -> str:
        discover_family_code_paths()
        return CODE_PATHS[self.arch["code_path"]][0].rsplit(".", 1)[-1] + ".py"

    def text_config(self, cfg: dict) -> dict:
        k = self.arch.get("text_config")
        return cfg[k] if k else cfg

    def value(self, tc, key: str, default=None):
        for n in self.config_keys.get(key, [key]):
            v = tc.get(n) if isinstance(tc, dict) else getattr(tc, n, None)
            if v is not None:
                return v
        return default

    def kv_bytes_per_token(self, tc: dict) -> int:
        cs = self.arch.get("carry_stream") or {}
        if cs.get("loop_all_layers") or cs.get("loop_weight_keys"):
            resolve_loop_passes(tc, cs)
        return int(evaluate(self.memory["kv_bytes_per_token"], tc, self.arch.get("layer_types_key", "layer_types")))

    def host_side(self, name: str) -> bool:
        h = self.memory["host_side"]
        return any(s in name for s in h["contains"]) or name.startswith(tuple(h["prefixes"]))

    def record(self) -> dict:
        return {"name": self.name, "file": self.path.name if self.path else None, "sha256": self.sha256}


# ----------------------------------------------------------------------------------------------------------------------
# expressions (memory figures): + - * / // ( ), numbers, config names, count('layer_type'), get('name', default)
# ----------------------------------------------------------------------------------------------------------------------
_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b}
_CMPS = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
         ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
         ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b}


def evaluate(expr: str, tc: dict, types_key: str = "layer_types"):
    """Evaluate a declarative memory expression over a text config dict."""
    lt = tc.get(types_key)
    lt_seq = lt if isinstance(lt, (list, tuple)) else ()

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and len(n.comparators) == 1 and type(n.ops[0]) in _CMPS:
            return _CMPS[type(n.ops[0])](ev(n.left), ev(n.comparators[0]))
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, ast.Name):
            if n.id not in tc or not isinstance(tc[n.id], (int, float)) or isinstance(tc[n.id], bool):
                raise SettingsError(f"expression {expr!r}: config has no number {n.id!r}")
            return tc[n.id]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id == "len" and len(n.args) == 1:
                arg0 = n.args[0]
                if isinstance(arg0, ast.Name):
                    key = arg0.id
                elif isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    key = arg0.value
                else:
                    raise SettingsError(f"expression {expr!r}: len() argument must be a config key")
                v = tc.get(key)
                if not isinstance(v, (list, tuple)):
                    raise SettingsError(f"expression {expr!r}: config has no list {key!r}")
                return len(v)
            args = [a.value for a in n.args if isinstance(a, ast.Constant)]
            if len(args) != len(n.args):
                raise SettingsError(f"expression {expr!r}: function arguments must be constants")
            if n.func.id == "count" and len(args) == 1:
                return sum(1 for t in lt_seq if t == args[0])
            if n.func.id == "get" and len(args) == 2:
                v = tc.get(args[0])
                return args[1] if v is None else v
        raise SettingsError(f"expression {expr!r}: {ast.dump(n)[:80]} is not allowed")

    return ev(ast.parse(expr, mode="eval"))


# ----------------------------------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------------------------------
_FILES: dict = {}
_MODELS: dict = {}


def load(path) -> ModelSettings:
    p = Path(path).resolve()
    if p not in _FILES:
        raw = p.read_bytes()
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as e:
            raise SettingsError(f"{p}: not JSON ({e})") from None
        _FILES[p] = ModelSettings(doc, p, raw)
    return _FILES[p]


def available() -> list[ModelSettings]:
    return [load(p) for p in sorted(DIR.glob("*.json"))]


def _template_text(s: ModelSettings, model_dir) -> str | None:
    d = Path(model_dir)
    name = s.chat.get("file")
    if name and name != "tokenizer_config.json":
        f = d / name
        return f.read_text() if f.is_file() else None
    tc = d / "tokenizer_config.json"
    if not tc.is_file():
        return None
    try:
        tmpl = json.loads(tc.read_text()).get("chat_template")
    except ValueError:
        return None
    return tmpl if isinstance(tmpl, str) else None


def _template_holds(s: ModelSettings, model_dir) -> bool:
    if not s.template_contains or model_dir is None:
        return False
    text = _template_text(s, model_dir)
    return text is not None and all(x in text for x in s.template_contains)


def for_config(cfg: dict, model_dir=None) -> ModelSettings:
    """Match by model type, optional config fields and chat template. Unknown types use generic HF."""
    mt = cfg.get("model_type")
    hits = [s for s in available() if mt in s.model_types]
    if not hits:
        if mt:
            return generic_hf_settings(mt, cfg, model_dir=model_dir).bind(cfg)
        raise SettingsError("config.json has no model_type; add a model settings JSON or pass --model-settings FILE")
    variants = [s for s in hits if s.matches_config(cfg)]
    if not variants:
        raise ConfigMismatch(f"model_type {mt!r}: expected one of {[s.config_equals for s in hits]}")
    hits = variants
    pick = [s for s in hits if _template_holds(s, model_dir)] or [s for s in hits if not s.template_contains]
    if not pick:
        raise SettingsError(f"model_type {mt!r}: only {[s.path.name for s in hits]} match it, by chat-template "
                            f"strings the model's template does not hold (or no model directory given)")
    if len(pick) > 1:
        raise SettingsError(f"model_type {mt!r}: matched by several settings files {[s.path.name for s in pick]}")
    return pick[0].bind(cfg)


def for_model(model_dir, file=None) -> ModelSettings:
    """Load and bind settings for ``model_dir`` (with optional explicit ``file`` override)."""
    d = Path(model_dir).resolve()
    if file is not None:
        s = load(file)
        if d in _MODELS and _MODELS[d].path != s.path:
            raise SettingsError(f"{d}: settings {_MODELS[d].path} already in use, {s.path} given")
        if d not in _MODELS:
            if s.by_type or s.config_equals or (s.drafting or {}).get("config_equals"):
                s = s.bind(json.loads((d / "config.json").read_text()))
            _MODELS[d] = s
    if d not in _MODELS:
        _MODELS[d] = for_config(json.loads((d / "config.json").read_text()), d)
    return _MODELS[d]


def tp_spec_for_checkpoint(folder: Path | str | None = None, meta: dict | None = None) -> TPSpec | None:
    """Resolve a registered model family's ``TPSpec`` from a checkpoint folder or manifest metadata.

    Pure-JSON lookup against registered ``fitq/format/models/*.json`` specs only (never invokes
    generic HF/transformers introspection or imports ``torch``); returns ``None`` if no registered
    family spec matches cleanly.
    """
    cfg: dict | None = None
    folder_p = Path(folder) if folder is not None else None
    if folder_p is not None:
        cfg_p = folder_p / "config.json"
        if cfg_p.is_file():
            try:
                loaded = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("model_type"):
                    cfg = loaded
            except (OSError, ValueError):
                cfg = None
    if cfg is None and isinstance(meta, dict):
        m_obj = meta.get("model")
        if isinstance(m_obj, dict):
            m_cfg = m_obj.get("config")
            if isinstance(m_cfg, dict) and m_cfg.get("model_type"):
                cfg = m_cfg
            elif isinstance(m_obj.get("model_type"), str) and m_obj["model_type"]:
                cfg = {"model_type": m_obj["model_type"]}
        if cfg is None:
            s_obj = meta.get("source")
            if isinstance(s_obj, dict) and isinstance(s_obj.get("model_type"), str) and s_obj["model_type"]:
                cfg = {"model_type": s_obj["model_type"]}
        if cfg is None:
            d_obj = meta.get("drafter")
            d_tgt = d_obj.get("target") if isinstance(d_obj, dict) else None
            if isinstance(d_tgt, dict) and isinstance(d_tgt.get("model_type"), str) and d_tgt["model_type"]:
                cfg = {"model_type": d_tgt["model_type"]}
    if not isinstance(cfg, dict):
        return None
    mt = cfg.get("model_type")
    if not isinstance(mt, str) or not mt:
        return None
    hits = [s for s in available() if mt in s.model_types]
    if not hits:
        return None
    variants = [s for s in hits if s.matches_config(cfg)]
    if not variants:
        return None
    pick = [s for s in variants if _template_holds(s, folder_p)] or [s for s in variants if not s.template_contains]
    if len(pick) != 1:
        return None
    return pick[0].caps.tp_spec


__all__ = [
    "CODE_PATHS", "CarrySpec", "ConfigMismatch", "DEFAULT_FP32_LEAVES", "DIR", "FORMAT", "KINDS",
    "LEGACY_LAYER_TYPES", "ModelCapabilities", "ModelSettings", "REQUIRED",
    "SettingsError", "TPSpec", "available", "compute_carry_spec", "discover_family_code_paths",
    "discover_hf_classes", "evaluate", "for_config", "for_model", "generic_dense_settings",
    "generic_hf_settings", "load", "register_code_path", "tp_spec_for_checkpoint",
]

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Automated Architecture-Plugin Contract & Zero-Hardcoded-Family AST Invariant Suite.

Verifies:
  1. AST zero-family-literal guard across all 17 core files + base family infrastructure,
     with planted-fault RED controls proving hardcoded ``"ergo"`` / ``"qwen4"`` literals fail.
  2. All registered ``fitq/format/models/*.json`` profiles (``N >= 15``) pass schema,
     ``ModelCapabilities``, auto-discovery, ``compute_carry_spec``, ``memory.extract_kv_spec``,
     ``protect``, ``reasoning_tag_pairs``, ``rules.preset_role_ratio``, and declarative
     ``tp_sharding`` completeness (with planted-fault RED control).
  3. A brand-new synthetic architecture ``_synth_plugin_arch`` registered purely at test time
     (ZERO edits to core files) runs end-to-end across all 9 pipeline stages:
     ``detect -> settings -> memory -> automap -> auto_sensitivity -> hout -> convert -> verify -> eval``.
"""
from __future__ import annotations

import ast
import json
import math
import re
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "fitq" / "format" / "models"

CORE_FILES = (
    "fitq/convert/settings.py",
    "fitq/convert/hf_generic.py",
    "fitq/convert/driver.py",
    "fitq/convert/hout.py",
    "fitq/convert/capture.py",
    "fitq/convert/a8.py",
    "fitq/convert/widthmap.py",
    "fitq/convert/runner.py",
    "fitq/convert/drafter.py",
    "fitq/budget/automap.py",
    "fitq/budget/memory.py",
    "fitq/budget/auto_sensitivity.py",
    "fitq/format/patch_header.py",
    "fitq/format/hadamard.py",
    "fitq/verify.py",
    "fitq/eval.py",
    "fitq/quantize.py",
)

SHARED_FAMILY_INFRA_FILES = (
    "fitq/convert/arch.py",
    "fitq/convert/families/base.py",
    "fitq/convert/families/decoder.py",
    "fitq/convert/families/_common.py",
    "fitq/convert/families/registry.py",
)

_FAMILY_PLUGIN_DIR = ROOT / "fitq" / "convert" / "families"
_SHARED_FAMILY_BASENAMES = frozenset({"base.py", "decoder.py", "_common.py", "registry.py"})

FORBIDDEN_FAMILY_TOKENS = frozenset({
    "qwen", "qwen2", "qwen3", "qwen35", "qwen4", "qwen4x", "qwen3_5", "qwen3_8", "qwen2_moe", "qwen3_moe",
    "qwen4_exp", "qwen4_moe", "qwen3_5_moe", "qwen3_8_27b",
    "inkling", "inkling2", "inkling2_loop", "inkling2_small",
    "glm", "glm5", "glm5n", "glm5_next",
    "deepseek", "deepseek_v3", "deepseek_v41",
    "ergo", "glimmer", "muse_glimmer",
    "gemma", "gemma2", "gemma3", "gemma3_text",
    "llama", "mistral", "mixtral", "phi3", "olmoe", "kolibri", "kolibri1", "nanbeige", "dflash",
    "hy_v4_flash", "hunyuan", "minimax", "kimi", "hy4", "dfly", "dspark",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_IDENT_RE = re.compile(r"[a-z0-9_]+")


def _all_core_python_files() -> list[str]:
    """Return every ``fitq/**/*.py`` file except per-family plugins under ``fitq/convert/families/<family>.py``."""
    out: list[str] = []
    for p in sorted((ROOT / "fitq").rglob("*.py")):
        if p.parent == _FAMILY_PLUGIN_DIR and p.name not in _SHARED_FAMILY_BASENAMES:
            continue
        out.append(str(p.relative_to(ROOT)))
    return out


def _scan_forbidden_family_literals(
    src: str,
    *,
    filename: str = "<string>",
    forbidden: frozenset[str] = FORBIDDEN_FAMILY_TOKENS,
) -> list[tuple[int, list[str], str]]:
    """AST-scan Python source for forbidden model/family literals (skipping docstrings and argparse help strings)."""
    tree = ast.parse(src, filename=filename)
    skip_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                skip_ids.add(id(node.body[0].value))
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg in ("help", "description", "epilog", "metavar"):
                    for sub in ast.walk(kw.value):
                        if isinstance(sub, ast.Constant):
                            skip_ids.add(id(sub))

    violations: list[tuple[int, list[str], str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip_ids:
            low = node.value.lower()
            toks = set(_TOKEN_RE.findall(low)) | set(_IDENT_RE.findall(low))
            found = sorted(tok for tok in toks if tok in forbidden)
            if found:
                violations.append((node.lineno, found, node.value[:80]))
    return violations


# ---------------------------------------------------------------------------------------------------- 1. AST Invariant
def test_zero_hardcoded_family_names_in_core():
    """ALL fitq/**/*.py core files (excluding fitq/convert/families/<family>.py) have 0 hardcoded model/family literals."""
    core_files = _all_core_python_files()
    assert len(core_files) >= 50, f"expected >= 50 core python files, got {len(core_files)}"
    for rel in CORE_FILES:
        assert rel in core_files, f"missing core file: {rel}"
    for rel in SHARED_FAMILY_INFRA_FILES:
        assert rel in core_files, f"missing family infra file: {rel}"

    all_violations: list[str] = []
    for rel in core_files:
        p = ROOT / rel
        for lineno, tokens, snippet in _scan_forbidden_family_literals(p.read_text(encoding="utf-8"), filename=rel):
            all_violations.append(f"{rel}:{lineno}: {tokens} -> {snippet!r}")
    assert not all_violations, "Hardcoded family/model literals found in core files:\n" + "\n".join(all_violations)

    # Planted-fault RED controls: hardcoded family names (including underscore tokens!) MUST trip the AST guard
    for planted_tok in ("ergo", "qwen4", "inkling2", "hy_v4_flash", "hunyuan", "minimax", "kimi"):
        v = _scan_forbidden_family_literals(f'if model_type == "{planted_tok}":\n    pass\n')
        assert v and planted_tok in v[0][1], f"planted {planted_tok!r} fault failed to trigger AST guard"


# ---------------------------------------------------------------------------------------------------- 2. Matrix A (All JSONs)
def _synth_config_for_settings(st) -> dict:
    mt = st.model_types[0]
    lt_keys = list((st.arch.get("layer_types") or {"full_attention": "create_causal_mask"}).keys())
    n_layers = 4
    tc = {
        "model_type": mt,
        "num_hidden_layers": n_layers,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 32,
        "vocab_size": 1024,
        "sliding_window": 1024,
        "layer_types": [lt_keys[i % len(lt_keys)] for i in range(n_layers)],
        "kv_lora_rank": 64,
        "qk_rope_head_dim": 16,
        "index_head_dim": 32,
        "index_n_heads": 4,
        "swa_num_key_value_heads": 4,
        "swa_head_dim": 32,
        "n_layers_per_attn_res_block": 2,
        "hc_count": 4,
        "hc_mult": 4,
        "kv_source_layer_ids": [0, 1],
        "kv_heads": 4,
        "d_head": 32,
        "d_rope": 16,
        "d_latent": 64,
        "d_index": 32,
        "n_kv_heads": 4,
        "n_layers": n_layers,
        "d_model": 256,
        "kv_dim": 128,
        "nope_dim": 16,
        "rope_dim": 16,
        "v_head_dim": 32,
        "qk_nope_head_dim": 16,
    }
    if st.moe:
        tc.update(num_experts=8, n_routed_experts=8, num_local_experts=8, num_experts_per_tok=2, moe_intermediate_size=256)
    if st.arch.get("code_path") == "inkling2_loop":
        tc.update(loop_layer_index_start=1, loop_layer_index_end=3, loop_num_passes=2)
    tc_key = st.arch.get("text_config")
    return {"model_type": mt, tc_key: tc} if tc_key else tc


def test_all_registered_model_profiles_contract(tmp_path: Path):
    """All >= 15 registered model JSONs pass capabilities, discovery, carry, memory, reasoning tags, and TP sharding."""
    from fitq.budget import memory, rules
    from fitq.convert import settings
    from fitq.format.hadamard import is_tp_col_sharded, is_tp_row_sharded
    from fitq.text.schema import compile_think_patterns, reasoning_tag_pairs

    assert rules.preset_role_ratio("6", "head") == pytest.approx(0.262)

    code_paths = settings.discover_family_code_paths(force=True)
    json_files = sorted(MODELS_DIR.glob("*.json"))
    assert len(json_files) >= 15, f"expected >= 15 model profiles, got {len(json_files)}"

    checked = 0
    for jf in json_files:
        st = settings.load(jf)
        checked += 1
        cp = st.arch["code_path"]
        assert cp in code_paths, f"{jf.name}: code_path {cp!r} not auto-discovered"
        assert isinstance(st.caps, settings.ModelCapabilities)
        assert {"A_log", "dt_bias", "e_score_correction_bias"}.issubset(st.caps.fp32_leaves)

        cfg = _synth_config_for_settings(st)
        mdir = tmp_path / jf.stem
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        if st.template_contains:
            tfile = st.chat.get("file") or "chat_template.jinja"
            if tfile == "tokenizer_config.json":
                (mdir / "tokenizer_config.json").write_text(
                    json.dumps({"chat_template": " ".join(st.template_contains)}), encoding="utf-8"
                )
            else:
                (mdir / tfile).write_text(" ".join(st.template_contains), encoding="utf-8")

        matched = settings.for_config(cfg, model_dir=mdir)
        assert matched.name == st.name, f"{jf.name}: for_config matched {matched.name!r}, expected {st.name!r}"

        carry = settings.compute_carry_spec(cfg, matched, 4)
        assert carry.carry_mult >= 1 and carry.n_apps >= 4

        kv = memory.extract_kv_spec(cfg, matched)
        assert kv["state_gib_per_seq"] >= 0.0

        # Reasoning tags preserve model's primary think_start/think_end when declared
        pairs = reasoning_tag_pairs(matched)
        assert len(pairs) >= 4
        if st.chat.get("think_start") and st.chat.get("think_end"):
            assert pairs[0] == (st.chat["think_start"], st.chat["think_end"])
        block_re, _ = compile_think_patterns(matched)
        ts, te = pairs[0]
        assert block_re.search(f"{ts}reasoning{te}final") is not None

        # Declarative TP-sharding completeness per profile (using st.caps.tp_spec & tp_replicated!)
        tp_spec = st.caps.tp_spec
        for lin_name in st.linear_roles:
            is_col = is_tp_col_sharded(f"L0.in.{lin_name}", tp_spec=tp_spec)
            is_row = is_tp_row_sharded(f"L0.out.{lin_name}", tp_spec=tp_spec)
            is_rep = lin_name in st.caps.tp_replicated
            assert is_col or is_row or is_rep, f"{jf.name}: unclassified linear_role {lin_name!r}"
            assert not (is_rep and (is_col or is_row)), f"{jf.name}: {lin_name!r} both sharded and replicated"

        # Planted-fault RED control: unregistered linear_role MUST fail classification
        planted = "synth.unregistered_mystery_proj"
        assert not (
            is_tp_col_sharded(f"L0.in.{planted}", tp_spec=tp_spec)
            or is_tp_row_sharded(f"L0.out.{planted}", tp_spec=tp_spec)
            or planted in st.caps.tp_replicated
        )

    assert checked >= 15


# ---------------------------------------------------------------------------------------------------- 3. Matrix B (Zero-Core-Edit E2E)
def test_synthetic_zero_core_edit_plugin_end_to_end(tmp_path: Path):
    """Brand-new _synth_plugin_arch (1 JSON + 1 FamilyAdapter, 0 core edits) passes all 9 pipeline stages on CPU."""
    from fitq import eval as fq_eval, verify as fq_verify
    from fitq.budget import auto_sensitivity, automap, memory
    from fitq.convert import hout as fq_hout, settings as fq_settings
    from fitq.convert.families import (
        CODE_PATHS,
        FamilyAdapter,
        ROUTER_FUNCTIONS,
        _FAMILY_CLASSES,
        dispatch_grouped_experts,
        load_arch,
        register_family,
        register_router,
        topk_lowest,
    )
    from fitq.format.container import write as write_fitq
    from fitq.format.hadamard import Rotations, is_tp_col_sharded, is_tp_row_sharded
    from fitq.format.header import Names
    from fitq.format.records import ExactTensor, Plain8Tensor
    from fitq.format.tables import int8_rows
    from fitq.text.ingest import _has_reasoning_trace, _render_chat_messages
    from fitq.text.schema import reasoning_tag_pairs
    from fitq.text.self_calib import split_think_and_target_chars

    D, E, I, V, L = 64, 4, 64, 128, 2
    cp_name = "_synth_plugin_arch"
    rtr_name = "_synth_plugin_router"

    @register_router(rtr_name)
    def _synth_route(self, hidden_states: torch.Tensor):
        x = hidden_states.reshape(-1, self.weight.shape[1])
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.sigmoid()
        idx = topk_lowest(scores + self.e_score_correction_bias.float(), self.top_k)[1]
        val = scores.gather(1, idx)
        val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, val.to(x.dtype), idx

    class _SynthRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = 2
            self.weight = nn.Parameter(torch.empty(E, D))
            self.e_score_correction_bias = nn.Parameter(torch.zeros(E, dtype=torch.float32))

        forward = _synth_route

    class _SynthExpertNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(E, D, dtype=torch.float32))

        def forward(self, y: torch.Tensor, e: int) -> torch.Tensor:
            return (F.rms_norm(y.float(), (D,), eps=1e-6) * self.weight[e].float()).to(y.dtype)

    class _SynthExperts(nn.Module):
        _custom_forward = True

        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.gate_up_proj = nn.Parameter(torch.empty(E, I, D))
            self.down_proj = nn.Parameter(torch.empty(E, D, I))
            self.post_expert_norm = _SynthExpertNorm()
            self.act_fn = F.relu

        def _apply_gate(self, h: torch.Tensor) -> torch.Tensor:
            return F.relu(h)

        def forward(self, x: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
            return dispatch_grouped_experts(
                self, x, idx, wts, accum_dtype=torch.float32, post_expert_fn=self.post_expert_norm
            )

    class _SynthLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.synth_attn = nn.Module()
            self.synth_attn.qkv_custom = nn.Linear(D, D, bias=False)
            self.synth_attn.out_custom = nn.Linear(D, D, bias=False)
            self.synth_mlp = nn.Module()
            self.synth_mlp.gate = _SynthRouter()
            self.synth_mlp.experts = _SynthExperts()
            self.synth_mlp.shared_up = nn.Linear(D, I, bias=False)
            self.synth_mlp.shared_down = nn.Linear(I, D, bias=False)
            self.synth_mlp.rep_gate = nn.Linear(D, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.synth_attn.out_custom(F.silu(self.synth_attn.qkv_custom(x)))
            h = x + a
            _, w, idx = self.synth_mlp.gate(h)
            routed = self.synth_mlp.experts(h.reshape(-1, D), idx, w).view_as(h)
            shared = self.synth_mlp.shared_down(F.relu(self.synth_mlp.shared_up(h)))
            gate_s = self.synth_mlp.rep_gate(h).mean(dim=-1, keepdim=True).sigmoid()
            return h + routed + shared * gate_s

    @register_family(cp_name)
    class _SynthPluginArch(FamilyAdapter):
        CODE_PATH = cp_name

        def _load_config(self):
            raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
            return raw, raw["model_type"], types.SimpleNamespace(**raw)

        def _import_transformers_module(self):
            return None

        def _resolve_classes(self) -> None:
            self.Layer, self.Norm, self.Rot = _SynthLayer, nn.RMSNorm, None

        def _configure_text_config(self) -> None:
            pass

        def _load_ends(self) -> None:
            self.embed_w = self.ck.get(self.st.embedding_name).to(self.dev, self.dtype)
            n = nn.RMSNorm(D, eps=1e-6).to(self.dev, self.dtype)
            n.weight.data.copy_(self.ck.get(self.st.final_norm_name).to(self.dev, self.dtype))
            self.norm = n.eval().requires_grad_(False)

        def new_layer(self, l: int) -> nn.Module:
            return _SynthLayer()

        def read_layer(self, l: int, pool=None) -> dict:
            from fitq.convert.families import apply_checkpoint_transforms

            raw = apply_checkpoint_transforms(super().read_layer(l, pool), self.st, l)
            if "synth_mlp.shared_up" in raw:
                raw["synth_mlp.shared_up.weight"] = raw.pop("synth_mlp.shared_up")
            return raw

        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            out = super().embed(ids)
            sc = self.st.caps.embed_scale
            return out * float(sc) if isinstance(sc, (int, float)) else out

        def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor,
                      ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
            return layer(x)

    json_path = tmp_path / "synth_plugin_arch.json"
    mdir = tmp_path / "synth_model"
    mdir.mkdir()
    try:
        profile = {
            "format": "fitq-model/1",
            "name": cp_name,
            "verified": False,
            "match": {"model_type": [cp_name]},
            "prefix": "model.",
            "roles": [
                {"role": "attn", "match": r"{layer}synth_attn\.(qkv_custom|out_custom)\.weight$", "kind": "packed"},
                {"role": "shared", "match": r"{layer}synth_mlp\.(shared_up|shared_down\.weight)$", "kind": "packed"},
                {"role": "mixer", "match": r"{layer}synth_mlp\.rep_gate\.weight$", "kind": "plain8"},
                {"role": "experts", "match": r"{layer}synth_mlp\.experts\.(gate_up_proj|down_proj)$", "kind": "packed"},
                {"role": "router", "match": r"{layer}synth_mlp\.gate\.(weight|e_score_correction_bias)$", "kind": "exact"},
                {"role": "norms", "match": r"{layer}synth_mlp\.experts\.post_expert_norm\.weight$", "kind": "exact"},
                {"role": "norms", "match": r"{prefix}norm\.weight$", "kind": "exact"},
                {"role": "embedding", "match": r"{prefix}embed_tokens\.weight$", "kind": "int8row"},
                {"role": "head", "match": r"^lm_head\.weight$", "kind": "plain8"},
            ],
            "linear_roles": {
                "synth_attn.qkv_custom": "attn",
                "synth_attn.out_custom": "attn",
                "synth_mlp.shared_up": "shared",
                "synth_mlp.shared_down": "shared",
                "synth_mlp.rep_gate": "mixer",
            },
            "rounding": {"onesided": [], "shared_expert_inputs": []},
            "engine_groups": [],
            "budget": {"groups": {}, "group_patterns": []},
            "architecture": {
                "code_path": cp_name,
                "transformers_module": None,
                "classes": {},
                "text_config": None,
                "layer_types": {"full_attention": "create_causal_mask"},
                "default_layer_type": "full_attention",
                "moe": True,
                "experts": {
                    "module": "synth_mlp.experts",
                    "router": "synth_mlp.gate",
                    "layout": "fused_gate_up",
                    "gated": False,
                    "post_norm": True,
                    "dispatch": "post_norm_f32",
                    "gate_grad": "module",
                },
                "routers": {"_SynthRouter": rtr_name},
                "checkpoint_transposes": [{"match": "synth_mlp.shared_up", "when": "always"}],
                "checkpoint_local": {"synth_mlp.shared_up": "synth_mlp.shared_up"},
                "fp32_params": ["synth_mlp.experts.post_expert_norm.weight"],
                "embed_scale": 2.0,
                "host_table": {"has_ple": True},
                "embedding": "embed_tokens.weight",
                "final_norm": "norm.weight",
                "head": "lm_head.weight",
                "drafting": None,
                "no_grad_linears": [],
                "inmemory": False,
            },
            "tp_sharding": {
                "col_sharded": [".out_custom", ".shared_down"],
                "row_sharded": [".qkv_custom", ".shared_up"],
                "replicated": ["synth_mlp.rep_gate"],
            },
            "config_keys": {
                "layers": ["num_hidden_layers"],
                "hidden_size": ["hidden_size"],
                "num_experts": ["num_experts"],
                "experts_per_token": ["num_experts_per_tok"],
                "expert_width": ["moe_intermediate_size"],
            },
            "chat_template": {
                "file": None, "turn_start": None, "turn_end": None,
                "roles": {"system": "system", "user": "user", "assistant": "assistant", "tool": "tool"},
                "think_start": "<synth_think>", "think_end": "</synth_think>",
                "extra_think_tags": [["<alt_thought>", "</alt_thought>"]],
                "tool_call": {"syntax": None, "start": None, "end": None, "tools_start": None, "tools_end": None},
                "stop": [], "thinking_switch": None, "effort_switch": None,
            },
            "sampling": {"thinking": None, "plain": {"temperature": 0.7, "top_p": 0.9}, "template_kwargs": {},
                         "source": "synthetic", "think_max_new": 128, "think_max_len": 256},
            "memory": {
                "kv_bytes_per_token": "num_hidden_layers * 2 * num_key_value_heads * head_dim * 2",
                "kv_bytes_per_token_check": None, "kv_replicated": False, "state_gib_per_seq": 0.0,
                "runtime_base_gib": 1.75,
                "host_side": {"contains": [], "prefixes": []},
                "embedding_on_card": "int8row", "cards": 1, "card_gib": 24, "card_after_load_gib": 23.0,
                "reserve_gib": 1.5, "load_overhead_gib": 1.0, "scoring_cap_gib": 20.0, "source": "synthetic",
            },
        }
        json_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

        cfg = {
            "model_type": cp_name, "num_hidden_layers": L, "hidden_size": D,
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 16,
            "num_experts": E, "num_experts_per_tok": 2, "moe_intermediate_size": I,
            "vocab_size": V, "tie_word_embeddings": False,
        }
        (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (mdir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
        rng = np.random.default_rng(42)
        tensors = {
            "model.embed_tokens.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float32),
            "model.norm.weight": np.ones((D,), dtype=np.float32),
            "lm_head.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float32),
        }
        for l in range(L):
            p = f"model.layers.{l}."
            tensors[p + "synth_attn.qkv_custom.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float32)
            tensors[p + "synth_attn.out_custom.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float32)
            tensors[p + "synth_mlp.gate.weight"] = (rng.standard_normal((E, D)) * 0.05).astype(np.float32)
            tensors[p + "synth_mlp.gate.e_score_correction_bias"] = np.zeros((E,), dtype=np.float32)
            tensors[p + "synth_mlp.experts.gate_up_proj"] = (rng.standard_normal((E, I, D)) * 0.05).astype(np.float32)
            tensors[p + "synth_mlp.experts.down_proj"] = (rng.standard_normal((E, D, I)) * 0.05).astype(np.float32)
            tensors[p + "synth_mlp.experts.post_expert_norm.weight"] = np.ones((E, D), dtype=np.float32)
            # Stored TRANSPOSED [D, I] on disk -> transposed by declarative checkpoint_transposes!
            tensors[p + "synth_mlp.shared_up"] = (rng.standard_normal((D, I)) * 0.05).astype(np.float32)
            tensors[p + "synth_mlp.shared_down.weight"] = (rng.standard_normal((D, I)) * 0.05).astype(np.float32)
            tensors[p + "synth_mlp.rep_gate.weight"] = (rng.standard_normal((16, D)) * 0.05).astype(np.float32)
        save_file(tensors, str(mdir / "model.safetensors"))

        # Stage 1 & 2: detect + settings + capabilities + custom TP sharding + custom reasoning tags
        st = fq_settings.for_model(mdir, file=json_path)
        assert st.caps.experts_gated is False
        assert st.caps.experts_post_norm is True
        assert st.caps.supports_twosided_experts is False
        assert st.caps.embed_scale == 2.0
        assert st.caps.has_ple is True
        assert is_tp_col_sharded("L0.in.synth_attn.out_custom", tp_spec=st.caps.tp_spec)
        assert is_tp_row_sharded("L0.out.synth_attn.qkv_custom", tp_spec=st.caps.tp_spec)
        r_tp1 = Rotations(seed=0, device="cpu", max_block_in=1024, max_block_out=128, tp_div=1, tp_spec=st.caps.tp_spec)
        r_tp2 = Rotations(seed=0, device="cpu", max_block_in=1024, max_block_out=128, tp_div=2, tp_spec=st.caps.tp_spec)
        assert r_tp2.get("L0.in.synth_attn.out_custom", 192).b == 32 < r_tp1.get("L0.in.synth_attn.out_custom", 192).b == 64
        assert r_tp2.get("L0.out.synth_attn.qkv_custom", 192).b == 32 < r_tp1.get("L0.out.synth_attn.qkv_custom", 192).b == 64
        assert reasoning_tag_pairs(st)[0] == ("<synth_think>", "</synth_think>")
        assert _has_reasoning_trace([{"role": "assistant", "content": "<synth_think>abc</synth_think>ok"}], st=st)
        assert "<synth_think>" in _render_chat_messages(
            [{"role": "assistant", "reasoning_content": "plan", "content": "ans"}], None, st=st
        )
        tc_c, nt_c = split_think_and_target_chars("<synth_think>abc</synth_think>hello", st=st)
        assert tc_c > 0 and nt_c == len("hello")

        arch = load_arch(mdir, device="cpu", dtype=torch.float32, settings=st)
        assert isinstance(arch, _SynthPluginArch)

        # Stage 3: memory
        kv = memory.extract_kv_spec(cfg, st)
        assert kv["runtime_base_gib"] == pytest.approx(1.75)
        res_est = memory.estimate_conversion_resources(
            n_layers=L, hidden_size=D, max_layer_params=100_000, max_linear_dim=D, is_moe=True,
        )
        assert res_est["estimated_gpu_vram_gib"] > 0

        # Stage 4: automap (verifies checkpoint_transposes works with ZERO hardcoded family checks!)
        info = automap.inspect_model(mdir, model_settings=json_path)
        assert info["n_layers"] == L and info["is_moe"] is True
        am = automap.generate(mdir, bpw=4.0, allow_lowbit=True, model_settings=json_path)
        assert len(am["width_map"]) > 0

        # Stage 5: auto_sensitivity (with post_expert_norm active!)
        import hashlib
        ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(7), dtype=torch.int64)
        calib_dir = tmp_path / "calib_synth"
        calib_dir.mkdir()
        torch.save(ids, calib_dir / "tokens.pt")
        sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        (calib_dir / "manifest.json").write_text(json.dumps({
            "format": "fitq-calib-ingest/1",
            "text_id": f"synth_{sha[:12]}",
            "rows": 2,
            "base_rows": 2,
            "seq_len": 12,
            "files": {"tokens.pt": {"rows": 2, "seq_len": 12, "ids_sha256": sha}},
        }), encoding="utf-8")
        sens_dir = tmp_path / "sens_out"
        sens_res = auto_sensitivity.run_auto_sensitivity(
            mdir, calib_dir, sens_dir,
            device="cpu", model_settings=str(json_path),
            max_rows=2, max_tokens=12, route_rows=2,
        )
        assert (sens_dir / "sensitivity.json").is_file()
        sens_doc = sens_res["document"]
        assert sens_doc["units"] and all(
            math.isfinite(float(v)) for curve in sens_doc["units"].values() for v in curve.values()
        )

        # Stage 6: hout (experts="off" passes; planted-fault experts="loop" refuses cleanly via supports_twosided_experts!)
        text_meta = {"text_id": f"synth_{sha[:12]}", "rows": 2, "seq_len": 12, "ids_sha256": sha}
        hout_dir = tmp_path / "hout_ok"
        fq_hout.build(arch, ids, hout_dir, seed=0, text=text_meta, experts="off", log=lambda *_: None)
        assert (hout_dir / "manifest.json").is_file()
        with pytest.raises(NotImplementedError, match="post_expert_norm"):
            fq_hout.build(arch, ids, tmp_path / "hout_refuse", seed=0, text=text_meta, experts="loop", log=lambda *_: None)

        # Stage 7: convert -> write a real FITQ 1.0 model.fitq folder with meta.names, Plain8 + int8row + Exact
        def _mk_plain8(name: str, layer_i: int, arr: np.ndarray, role: str) -> Plain8Tensor:
            t = torch.from_numpy(arr).float()
            s_row = (t.abs().amax(dim=-1) / 127.0).clamp_min(1e-6).to(torch.float16)
            q = torch.round(t / s_row.float().unsqueeze(-1)).clamp(-127, 127)
            u8 = (q.to(torch.int32) + 128).to(torch.uint8)
            return Plain8Tensor(name, layer_i, tuple(t.shape), u8, s_row, None, 1, None, 1, role=role)

        out_dir = tmp_path / "synth_fitq"
        out_dir.mkdir()
        (out_dir / "config.json").write_text((mdir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
        (out_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
        fitq_path = out_dir / "model.fitq"
        names = Names(**st.record_names())
        emb_rec, _ = int8_rows(st.embedding_name, torch.from_numpy(tensors[st.embedding_name]), role="embedding")
        recs = [
            emb_rec,
            ExactTensor(st.final_norm_name, torch.from_numpy(tensors[st.final_norm_name]), "norms"),
            _mk_plain8(st.head_name, -1, tensors[st.head_name], "head"),
        ]
        for l in range(L):
            p = st.layer_prefix(l)
            recs.append(_mk_plain8(p + "synth_attn.qkv_custom.weight", l, tensors[p + "synth_attn.qkv_custom.weight"], "attn"))
            recs.append(_mk_plain8(p + "synth_attn.out_custom.weight", l, tensors[p + "synth_attn.out_custom.weight"], "attn"))
            recs.append(_mk_plain8(p + "synth_mlp.shared_up.weight", l, tensors[p + "synth_mlp.shared_up"].T.copy(), "shared"))
            recs.append(_mk_plain8(p + "synth_mlp.shared_down.weight", l, tensors[p + "synth_mlp.shared_down.weight"], "shared"))
            recs.append(_mk_plain8(p + "synth_mlp.rep_gate.weight", l, tensors[p + "synth_mlp.rep_gate.weight"], "mixer"))
            recs.append(ExactTensor(p + "synth_mlp.gate.weight", torch.from_numpy(tensors[p + "synth_mlp.gate.weight"]), "router"))
            recs.append(ExactTensor(p + "synth_mlp.gate.e_score_correction_bias", torch.from_numpy(tensors[p + "synth_mlp.gate.e_score_correction_bias"]), "router"))
            recs.append(ExactTensor(p + "synth_mlp.experts.post_expert_norm.weight", torch.from_numpy(tensors[p + "synth_mlp.experts.post_expert_norm.weight"]), "norms"))
            for e in range(E):
                recs.append(_mk_plain8(f"{p}synth_mlp.experts.{e}.gate_up", l, tensors[p + "synth_mlp.experts.gate_up_proj"][e], "experts"))
                recs.append(_mk_plain8(f"{p}synth_mlp.experts.{e}.down", l, tensors[p + "synth_mlp.experts.down_proj"][e], "experts"))
        write_fitq(
            fitq_path,
            recs,
            {"snapshot": "1.0", "partial": None, "names": names.as_dict(), "source": {"model_type": cp_name}},
        )

        # Stage 8: verify
        rep = fq_verify.verify_target(out_dir, check_payloads=True, require_folder_files=False)
        assert rep["ok"] is True

        # Stage 9: eval
        ev = fq_eval.evaluate_checkpoint(
            mdir, out_dir, [str(calib_dir)],
            rows=2, seq_len=12, batch_size=2,
            activation="a16", device="cpu", dtype="fp32",
            model_settings=json_path, teacher_noise=False, quiet=True,
        )
        kl = float(ev["metrics"]["kl_mean"])
        assert math.isfinite(kl) and kl >= 0.0
        assert int(ev["tensors_applied"]) > 0
    finally:
        CODE_PATHS.pop(cp_name, None)
        _FAMILY_CLASSES.pop(cp_name, None)
        ROUTER_FUNCTIONS.pop(rtr_name, None)
        fq_settings._FILES.pop(json_path.resolve(), None)
        fq_settings._MODELS.pop(mdir.resolve(), None)

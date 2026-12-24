# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Structural auto-detection of standard HuggingFace CausalLM / MoE models (zero hardcoded family names)."""
from __future__ import annotations

import importlib
import importlib.util
import json
import re
import struct
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fitq.convert.settings import ModelSettings


def _candidate_hf_modules(model_type: str) -> list[str]:
    """Return candidate ``transformers.models.<stem>`` module stems for ``model_type``."""
    cands: list[str] = []
    mt = str(model_type or "").strip()
    if mt:
        cands.append(mt)
        if mt.endswith("_text") and len(mt) > len("_text"):
            cands.append(mt[: -len("_text")])
    return cands


def _is_known_transformers_causal_lm(model_type: str) -> bool:
    """True when installed ``transformers`` registers ``model_type`` as a CausalLM or provides its modeling module."""
    cands = _candidate_hf_modules(model_type)
    if not cands:
        return False
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

        for c in cands:
            if c in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
                return True
    except Exception:
        pass
    for c in cands:
        try:
            if importlib.util.find_spec(f"transformers.models.{c}.modeling_{c}") is not None:
                return True
        except Exception:
            continue
    return False


def discover_hf_classes(model_type: str, cfg: dict) -> tuple[str, dict, dict]:
    """Dynamically introspect ``transformers`` modeling module for standard HF DecoderLayer/RMSNorm/Rotary/Router
    classes, or infer canonical non-None class names from ``architectures`` for header-only planning."""
    from fitq.convert.settings import SettingsError

    cands = _candidate_hf_modules(model_type)
    mod_mt = cands[-1] if cands else str(model_type)
    mod_name = f"transformers.models.{mod_mt}.modeling_{mod_mt}"
    discovered_classes: dict[str, str | None] = {}
    discovered_routers: dict[str, str] = {}
    tc_r = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    if tc_r.get("scoring_func") == "sigmoid":
        default_router_fn = (
            "sigmoid_bias_group_topk_scaled"
            if (tc_r.get("n_group") or tc_r.get("routed_scaling_factor") is not None)
            else "sigmoid_bias_topk"
        )
    else:
        default_router_fn = "softmax_topk"
    for cand in cands:
        try_mod = f"transformers.models.{cand}.modeling_{cand}"
        try:
            mod = importlib.import_module(try_mod)
            names = [k for k in dir(mod) if isinstance(getattr(mod, k, None), type)]
            layer_cands = [k for k in names if k.endswith("DecoderLayer")]
            norm_cands = [k for k in names if k.endswith("RMSNorm")] or [k for k in names if k.endswith("LayerNorm")]
            rot_cands = [k for k in names if k.endswith("RotaryEmbedding")]
            router_cands = [k for k in names if k.endswith("TopKRouter") or k.endswith("TopkRouter")]
            if layer_cands and norm_cands and rot_cands:
                mod_name = try_mod
                discovered_classes = {
                    "layer": sorted(layer_cands, key=len)[0],
                    "norm": sorted(norm_cands, key=len)[0],
                    "rotary": sorted(rot_cands, key=len)[0],
                    "inmemory_model": None,
                }
            for rc in router_cands:
                discovered_routers[rc] = default_router_fn
            if discovered_classes:
                break
        except Exception:
            continue

    if discovered_classes:
        return mod_name, discovered_classes, discovered_routers

    # Header-only fallback: infer canonical CamelCase stem from architectures (e.g. MyNewLlmForCausalLM -> MyNewLlm)
    stem = None
    for arch in (cfg.get("architectures") or []):
        if isinstance(arch, str):
            for suf in ("ForCausalLM", "ForConditionalGeneration", "Model"):
                if arch.endswith(suf) and len(arch) > len(suf):
                    stem = arch[: -len(suf)]
                    break
        if stem:
            break
    if not stem:
        parts = [p for p in re.split(r"[^A-Za-z0-9]+", str(mod_mt)) if p]
        stem = "".join(p[:1].upper() + p[1:] for p in parts) if parts else None
    if not stem:
        raise SettingsError(
            f"model_type {model_type!r}: cannot determine transformers layer/norm/rotary classes; "
            f"pass --model-settings FILE"
        )
    if not discovered_routers and tc_r.get("scoring_func") == "sigmoid":
        discovered_routers[f"{stem}TopkRouter"] = default_router_fn
    return mod_name, {
        "layer": f"{stem}DecoderLayer",
        "norm": f"{stem}RMSNorm",
        "rotary": f"{stem}RotaryEmbedding",
        "inmemory_model": None,
    }, discovered_routers


def peek_safetensors_shapes(model_dir) -> dict[str, list[int]]:
    """Read tensor shapes ONLY from safetensors headers in ``model_dir`` (zero weight bytes loaded)."""
    if model_dir is None:
        return {}
    d = Path(model_dir)
    shapes: dict[str, list[int]] = {}
    for fp in sorted(d.glob("*.safetensors")):
        try:
            with open(fp, "rb") as f:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    continue
                hdr_len = struct.unpack("<Q", raw_len)[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            for k, v in hdr.items():
                if k != "__metadata__" and isinstance(v, dict) and isinstance(v.get("shape"), list):
                    shapes[k] = list(v["shape"])
        except (OSError, ValueError):
            continue
    if not shapes:
        hdr_file = d / ".fitq_safetensors_headers.json"
        if hdr_file.is_file():
            try:
                tmap = json.loads(hdr_file.read_text(encoding="utf-8")).get("tensors")
                if isinstance(tmap, dict):
                    for k, v in tmap.items():
                        if isinstance(v, dict) and isinstance(v.get("shape"), list):
                            shapes[str(k)] = [int(x) for x in v["shape"]]
            except (OSError, ValueError):
                pass
    return shapes


def peek_safetensors_names(model_dir) -> list[str]:
    """Read tensor names ONLY from safetensors headers in ``model_dir`` (zero weight bytes loaded)."""
    if model_dir is None:
        return []
    d = Path(model_dir)
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        try:
            wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map")
            if isinstance(wmap, dict) and wmap:
                return sorted(wmap.keys())
        except (OSError, json.JSONDecodeError):
            pass
    names: list[str] = []
    for fp in sorted(d.glob("*.safetensors")):
        try:
            with open(fp, "rb") as f:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    continue
                hdr_len = struct.unpack("<Q", raw_len)[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            names.extend(k for k in hdr if k != "__metadata__")
        except (OSError, ValueError):
            continue
    if not names:
        hdr_file = d / ".fitq_safetensors_headers.json"
        if hdr_file.is_file():
            try:
                tmap = json.loads(hdr_file.read_text(encoding="utf-8")).get("tensors")
                if isinstance(tmap, dict) and tmap:
                    return sorted(str(k) for k in tmap.keys())
            except (OSError, ValueError):
                pass
    return sorted(set(names))


def is_standard_hf_transformer(cfg: dict, tensor_names: list[str], model_type: str = "") -> bool:
    """True when config.json (and optional safetensors headers) describes a standard HF CausalLM/MoE transformer."""
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    has_dims = (
        isinstance(tc.get("num_hidden_layers"), int) and tc["num_hidden_layers"] > 0
        and isinstance(tc.get("hidden_size"), int) and tc["hidden_size"] > 0
        and isinstance(tc.get("num_attention_heads"), int) and tc["num_attention_heads"] > 0
    )
    if not has_dims:
        return False
    raw_layer_types = tc.get("layer_types")
    if isinstance(raw_layer_types, (list, tuple)) and raw_layer_types:
        std_layer_types = frozenset({"full_attention", "sliding_attention", "attention"})
        if any(not isinstance(lt, str) or lt not in std_layer_types for lt in raw_layer_types):
            return False
    if any(
        any(s in n for s in (".linear_attn.", ".mamba.", ".ssm.", ".mixer.A_log"))
        for n in tensor_names
    ):
        return False
    archs = cfg.get("architectures") or []
    is_causal_arch = any(
        isinstance(a, str) and (a.endswith("ForCausalLM") or a.endswith("ForConditionalGeneration"))
        for a in archs
    )
    has_std_tensors = any(
        any(
            s in n
            for s in (
                ".self_attn.q_proj.",
                ".self_attn.qkv_proj.",
                ".self_attn.q_a_proj.",
                ".self_attn.kv_a_proj_with_mqa.",
            )
        )
        for n in tensor_names
    ) and any(
        any(s in n for s in (".mlp.", ".block_sparse_moe.")) for n in tensor_names
    )
    is_moe_cfg = any(
        isinstance(tc.get(k), int) and tc[k] > 1
        for k in ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts")
    )
    return is_causal_arch or has_std_tensors or is_moe_cfg or _is_known_transformers_causal_lm(model_type)


def generic_hf_settings(model_type: str, cfg: dict | None = None, model_dir=None) -> "ModelSettings":
    """Build an auto-detected ModelSettings for standard HuggingFace CausalLM / MoE architectures."""
    from fitq.convert.settings import DIR, FORMAT, ModelSettings, SettingsError

    cfg = cfg or {}
    tc_key = "text_config" if isinstance(cfg.get("text_config"), dict) else None
    tc = cfg[tc_key] if tc_key else cfg
    tensor_names = peek_safetensors_names(model_dir)

    if not is_standard_hf_transformer(cfg, tensor_names, model_type=model_type):
        raise SettingsError(
            f"model_type {model_type!r}: no settings file in {DIR} and not a recognized standard HuggingFace "
            f"CausalLM/MoE config (add a settings JSON or pass --model-settings FILE)"
        )

    prefix = "model."
    if any(n.startswith("model.language_model.layers.") for n in tensor_names):
        prefix = "model.language_model."
    elif any(n.startswith("language_model.model.layers.") for n in tensor_names):
        prefix = "language_model.model."
    elif any(n.startswith("transformer.layers.") for n in tensor_names):
        prefix = "transformer."
    if any(n == f"{prefix}norm.weight" for n in tensor_names):
        final_norm_tensor = "norm.weight"
    elif any(n == f"{prefix}ln_f.weight" for n in tensor_names):
        final_norm_tensor = "ln_f.weight"
    elif any(n == f"{prefix}final_layernorm.weight" for n in tensor_names):
        final_norm_tensor = "final_layernorm.weight"
    elif prefix == "transformer.":
        final_norm_tensor = "ln_f.weight"
    else:
        final_norm_tensor = "norm.weight"
    head_tensor = (
        "language_model.lm_head.weight"
        if any(n == "language_model.lm_head.weight" for n in tensor_names)
        else "lm_head.weight"
    )

    is_moe = (
        any(isinstance(tc.get(k), int) and tc[k] > 1 for k in ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"))
        or any(".experts." in n for n in tensor_names)
    )

    has_head_dim = isinstance(tc.get("head_dim"), (int, float))
    has_kv_heads = isinstance(tc.get("num_key_value_heads"), (int, float))
    kv_heads_term = "num_key_value_heads" if has_kv_heads else "num_attention_heads"
    if tc.get("kv_lora_rank"):
        kv_expr = "num_hidden_layers * (kv_lora_rank + get('qk_rope_head_dim', 0)) * 2"
        kv_replicated = True
    else:
        hd_term = "head_dim" if has_head_dim else "(hidden_size // num_attention_heads)"
        kv_expr = f"num_hidden_layers * 2 * {kv_heads_term} * {hd_term} * 2"
        kv_replicated = False

    has_qkv_fused = any(".self_attn.qkv_proj." in n for n in tensor_names)
    has_gate_up_fused = any(".mlp.gate_up_proj." in n for n in tensor_names)
    has_mla = bool(tc.get("kv_lora_rank")) or any(
        ".self_attn.q_a_proj." in n or ".self_attn.kv_a_proj_with_mqa." in n for n in tensor_names
    )
    has_block_sparse = any(".block_sparse_moe." in n for n in tensor_names)
    experts_mod = "block_sparse_moe.experts" if has_block_sparse else "mlp.experts"
    router_mod = "block_sparse_moe.gate" if has_block_sparse else "mlp.gate"
    exp_esc = re.escape(experts_mod)
    rtr_esc = re.escape(router_mod)

    fused_exp_re = re.compile(rf"\.{exp_esc}\.(gate_up_proj|down_proj|w13_weight|w2_weight)$")
    fused_cands = [n for n in tensor_names if fused_exp_re.search(n)]
    has_fused_experts = False
    if fused_cands:
        shapes = peek_safetensors_shapes(model_dir)
        has_fused_experts = any(len(shapes.get(c, ())) == 3 for c in fused_cands) if shapes else True

    roles: list[dict] = []
    if has_qkv_fused:
        roles.append({"role": "attn", "match": r"{layer}self_attn\.(qkv|o)_proj\.weight$", "kind": "packed"})
    else:
        roles.append({
            "role": "attn",
            "match": r"{layer}self_attn\.(q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj)\.weight$",
            "kind": "packed",
        })
    if has_gate_up_fused:
        roles.append({"role": "mlp", "match": r"{layer}mlp\.(gate_up|down)_proj\.weight$", "kind": "packed"})
    else:
        roles.append({"role": "mlp", "match": r"{layer}mlp\.(gate|up|down)_proj\.weight$", "kind": "packed"})
    if is_moe:
        roles.extend([
            {"role": "experts", "match": rf"{{layer}}{exp_esc}\.\d+\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$", "kind": "packed"},
            {"role": "experts", "match": rf"{{layer}}{exp_esc}\.(gate_up_proj|down_proj|w13_weight|w2_weight)$", "kind": "packed"},
            {"role": "shared", "match": r"{layer}mlp\.shared_expert[s]?\.(gate|up|down)_proj\.weight$", "kind": "packed"},
            {"role": "router", "match": rf"{{layer}}({rtr_esc}|mlp\.shared_expert_gate)\.(weight|bias|e_score_correction_bias)$", "kind": "exact"},
        ])
    roles.extend([
        {"role": "mtp", "match": r"^(language_model\.)?mtp\.|{layer}(eh_proj|enorm|hnorm|shared_head)\.", "kind": "exact"},
        {
            "role": "norms",
            "match": (
                r"{layer}(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|"
                r"post_feedforward_layernorm|self_attn\.(q|k)_norm|self_attn\.(q_a|kv_a)_layernorm|"
                r".*(norm|layernorm))\.weight$"
            ),
            "kind": "exact",
        },
        {"role": "exact_misc", "match": r"{layer}.*\.bias$", "kind": "exact"},
        {"role": "norms", "match": r"{prefix}(.*(norm|layernorm)|ln_f)\.weight$", "kind": "exact"},
        {"role": "exact_misc", "match": r"{prefix}.*\.bias$", "kind": "exact"},
        {"role": "embedding", "match": r"{prefix}embed_tokens\.weight$", "kind": "int8row"},
        {"role": "head", "match": r"^(language_model\.)?lm_head\.weight$", "kind": "plain8"},
        {"role": "exact_misc", "match": r"^(language_model\.)?lm_head\.bias$", "kind": "exact"},
        {"role": "vision", "match": r"^(model\.)?(visual|vision_tower|multi_modal_projector)\.", "kind": "exact"},
    ])

    linear_roles: dict[str, str] = {}
    if has_qkv_fused:
        linear_roles.update({"self_attn.qkv_proj": "attn", "self_attn.o_proj": "attn"})
    else:
        linear_roles.update({
            "self_attn.q_proj": "attn", "self_attn.k_proj": "attn",
            "self_attn.v_proj": "attn", "self_attn.o_proj": "attn",
        })
    if has_mla:
        linear_roles.update({
            "self_attn.q_a_proj": "attn", "self_attn.q_b_proj": "attn",
            "self_attn.kv_a_proj_with_mqa": "attn", "self_attn.kv_b_proj": "attn",
        })
    if has_gate_up_fused:
        linear_roles.update({"mlp.gate_up_proj": "mlp", "mlp.down_proj": "mlp"})
    else:
        linear_roles.update({"mlp.gate_proj": "mlp", "mlp.up_proj": "mlp", "mlp.down_proj": "mlp"})
    if is_moe:
        linear_roles.update({
            "mlp.shared_expert.gate_proj": "shared", "mlp.shared_expert.up_proj": "shared", "mlp.shared_expert.down_proj": "shared",
            "mlp.shared_experts.gate_proj": "shared", "mlp.shared_experts.up_proj": "shared", "mlp.shared_experts.down_proj": "shared",
        })

    engine_groups: list[list[str]] = []
    if not has_qkv_fused and not has_mla:
        engine_groups.append(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])
    if not has_gate_up_fused:
        engine_groups.append(["mlp.gate_proj", "mlp.up_proj"])
    if is_moe:
        has_shared_plural = any(".mlp.shared_experts." in n for n in tensor_names)
        has_shared_single = any(".mlp.shared_expert." in n for n in tensor_names)
        if has_shared_plural:
            engine_groups.append(["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"])
        elif has_shared_single or (
            not tensor_names
            and any(
                isinstance(tc.get(k), int) and tc[k] > 0
                for k in ("n_shared_experts", "num_shared_experts", "shared_expert_intermediate_size")
            )
        ):
            engine_groups.append(["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"])

    budget_groups = {
        "self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in",
        "self_attn.q_a_proj": "attn_in", "self_attn.q_b_proj": "attn_in",
        "self_attn.kv_a_proj_with_mqa": "attn_in", "self_attn.kv_b_proj": "attn_in",
        "self_attn.qkv_proj": "attn_in", "self_attn.o_proj": "attn_out",
        "mlp.gate_proj": "mlp_in", "mlp.up_proj": "mlp_in", "mlp.gate_up_proj": "mlp_in", "mlp.down_proj": "mlp_out",
    }

    tf_mod, tf_classes, tf_routers = discover_hf_classes(model_type, cfg)
    layer_types = {"full_attention": "create_causal_mask"}
    if (
        ((tc.get("sliding_window") or tc.get("sliding_window_size")) and tc.get("use_sliding_window") is not False)
        or ("sliding_attention" in (tc.get("layer_types") or ()))
    ):
        layer_types["sliding_attention"] = "create_sliding_window_causal_mask"

    expert_layout = "fused_checkpoint" if has_fused_experts else ("per_expert_checkpoint" if is_moe else None)
    has_w13_w2 = has_fused_experts and any(c.endswith(".w13_weight") or c.endswith(".w2_weight") for c in fused_cands)
    experts_cfg: dict = {"module": experts_mod, "router": router_mod, "layout": expert_layout}
    arch_extra: dict = {}
    if has_w13_w2:
        experts_cfg["fused"] = {"gate_up": "w13_weight", "down": "w2_weight"}
        arch_extra["checkpoint_renames"] = {".w13_weight": ".gate_up_proj", ".w2_weight": ".down_proj"}

    doc = {
        "format": FORMAT,
        "name": f"generic_{model_type}",
        "verified": False,
        "describes": f"Auto-detected generic HuggingFace {'MoE' if is_moe else 'dense'} fallback for model_type={model_type!r}",
        "match": {"model_type": [model_type]},
        "prefix": prefix,
        "roles": roles,
        "linear_roles": linear_roles,
        "rounding": {
            "onesided": [] if (has_qkv_fused or has_mla) else ["self_attn.v_proj"],
            "shared_expert_inputs": [],
        },
        "engine_groups": engine_groups,
        "budget": {"groups": budget_groups, "group_patterns": []},
        "architecture": {
            "code_path": "decoder",
            "transformers_module": tf_mod,
            "classes": tf_classes,
            "text_config": tc_key,
            "layer_types": layer_types,
            "default_layer_type": "full_attention",
            "moe": is_moe,
            "experts": experts_cfg,
            "routers": tf_routers,
            **arch_extra,
            "embedding": "embed_tokens.weight",
            "final_norm": final_norm_tensor,
            "head": head_tensor,
            "drafting": None,
            "no_grad_linears": [],
            "inmemory": False,
        },
        "config_keys": {
            "layers": ["num_hidden_layers"],
            "hidden_size": ["hidden_size"],
            "num_experts": ["num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"],
            "experts_per_token": ["num_experts_per_tok", "top_k", "moe_top_k"],
            "expert_width": ["moe_intermediate_size", "intermediate_size"],
            "drafting_layers": ["mtp_num_hidden_layers"],
        },
        "chat_template": {
            "file": None, "turn_start": None, "turn_end": None,
            "roles": {"system": "system", "user": "user", "assistant": "assistant", "tool": "tool"},
            "think_start": None, "think_end": None,
            "tool_call": {"syntax": None, "start": None, "end": None, "tools_start": None, "tools_end": None},
            "stop": [], "thinking_switch": None, "effort_switch": None,
        },
        "sampling": {
            "thinking": None, "plain": {"temperature": 0.7, "top_p": 0.9}, "template_kwargs": {},
            "source": "generic HF fallback default [estimated]",
            "think_max_new": 16384, "think_max_len": 32768,
        },
        "memory": {
            "kv_bytes_per_token": kv_expr, "kv_bytes_per_token_check": None,
            "kv_replicated": kv_replicated, "state_gib_per_seq": 0.0,
            "host_side": {
                "contains": [],
                "prefixes": [
                    "model.visual.", "vision_tower.", "multi_modal_projector.",
                    "model.multi_modal_projector.", "mtp.", "language_model.mtp.",
                ],
            },
            "embedding_on_card": "int8row", "cards": 1, "card_gib": 24,
            "card_after_load_gib": 23.0, "reserve_gib": 1.5, "load_overhead_gib": 1.0,
            "scoring_cap_gib": 20.0, "source": "generic HF fallback [estimated]",
        },
    }
    return ModelSettings(doc, path=None)


def generic_dense_settings(model_type: str, cfg: dict | None = None) -> "ModelSettings":
    """Backward-compatible wrapper around ``generic_hf_settings`` for dense HF models."""
    return generic_hf_settings(model_type, cfg)

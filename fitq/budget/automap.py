# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Header-only deterministic FITQ 1.0 mixed-width allocator (``fitq plan`` / ``fitq quantize``).

Inspects ONLY ``config.json`` and ``*.safetensors`` headers (zero weight bytes loaded, zero GPU needed),
imports all canonical role rules from ``fitq.budget.rules``, solves via exact DP knapsack
(``fitq.budget.solve.dp`` + exact single/pair local polish), and delegates ALL VRAM / KV / disk /
conversion-resource calculations to ``fitq.budget.memory``:
  - Target by hardware-neutral VRAM + KV (``vram_gib``, ``cards``, ``context_tokens``, ``users``,
    ``kv_dtype``, ``reserve_gib``, ``drafter``), OR ``target_gb`` (on-disk GB), OR ``bpw`` (bits/weight).
  - Supports both ``alloc="fast"`` (header-only heuristic with ``L0``/``L_last`` soft floor and
    ``lm_head`` pinned to ``plain8``) and ``alloc="sensitivity"`` (real measured KL damage tables,
    unlocking ``lm_head`` across ``{t6, plain8}`` when a ``head`` curve is present).
  - Supports MoE-only ``prefer_speed=True`` (caps always-read non-expert layers at ``t6`` with mild
    active-read weight; refuses on dense models where read bytes are fixed at a given size).
  - Clean ``vision="omit"|"int8"|"exact"`` and ``mtp="omit"|"keep"`` sizing, keeping 1x on-disk
    ``int8row`` vision distinct from 2x BF16 expanded GPU VRAM under ``--include-vision-vram``,
    and accounting for multi-GPU replicated weights (``embed_tokens``, ``norms``, ``routers``, ``vision``).
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path

from fitq.budget import memory as mem
from fitq.budget import rules
from fitq.budget.rules import (
    OPTION2_LADDER,
    SENS_WIDTH_ALIAS as _SENS_WIDTH_ALIAS,
    WIDTH_BITS,
    WIDTH_CODE,
    WIDTH_MSE,
    WIDTH_ORDER,
)
from fitq.budget.solver import (
    _TO_SOLVE_W,
    enforce_prefer_speed_moe,
    from_solve_w as _from_solve_w,
    polish_assignment as _polish_assignment,
    resolve_targeting_budget,
    solve_exact_dp_with_polish as _solve_exact_dp_with_polish,
    to_solve_w as _to_solve_w,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.format.codes import LOWBIT_GATE_WEIGHTS, VALID_BITS, parse_bits
from fitq.format.hadamard import (
    TP_COL_SHARDED_SUFFIXES,
    TP_ROW_SHARDED_SUFFIXES,
    is_tp_col_sharded,
    is_tp_row_sharded,
    native_tp_compatibility,
    tp_safe_block,
    validate_tp_safe,
)

WIDTHMAP_FORMAT = "qf-widthmap/1"
ALLOCATION_SOURCE_FAST = "heuristic_no_sensitivity"
ALLOCATION_SOURCE_SENS = "sensitivity_measured"
ALLOCATION_SOURCE = ALLOCATION_SOURCE_FAST
VALID_VISION = ("omit", "int8", "exact")
VALID_MTP = ("keep", "omit")
VALID_EMBEDDING = ("int8row", "exact")
VALID_TABLE = ("int8row", "t4", "t6", "exact")
VALID_ALLOC = ("fast", "sensitivity")

# Intermediate fractional per-expert mean widths offered inside DP for skewed MoE units (exact half-bit sums)
_PE_FRAC_MEAN_WIDTHS: tuple[str, ...] = ("2.25", "2.75", "3.125", "3.25", "3.375", "3.75", "4.5")


def _width_bits(width: str) -> float:
    """Bit width of a canonical FITQ width string or fractional per-expert mean width string."""
    b = WIDTH_BITS.get(width)
    return float(b) if b is not None else float(width)

# Hardware-neutral role sensitivity weights:
#   - On MoE: always-read dense layers get high priority (amplified by (E / topk)^0.85).
#   - On dense (A1 fix): attention has mild priority over MLP (2.0 vs 1.0) with NO forced t6 floor,
#     allowing dense attention smoothly down to 3.5/4-bit so MLPs are never starved.
ROLE_IMPORTANCE_MOE: dict[str, float] = {
    "mixer": 8.0,
    "ple_proj": 8.0,
    "lm_head": 6.0,
    "attn": 5.2,
    "indexer": 5.0,
    "shared": 4.8,
    "linear_attn": 4.4,
    "mlp": 1.4,
    "experts": 1.0,
}
ROLE_IMPORTANCE_DENSE: dict[str, float] = {
    "mixer": 6.0,
    "ple_proj": 6.0,
    "lm_head": 4.0,
    "shared": 2.5,
    "attn": 2.0,
    "indexer": 1.9,
    "linear_attn": 1.8,
    "mlp": 1.0,
    "experts": 1.0,
}

_LAYER_RX = re.compile(r"^(.*layers\.(\d+)\.)(.+)$")
_PER_EXPERT_RX = re.compile(r"^(.*experts)\.(\d+)\.(gate|up|down|w1|w2|w3)(?:_proj)?\.weight$")


class AutoMapError(ValueError):
    """Hard refusal when auto width-map generation cannot satisfy the requested target."""


@dataclasses.dataclass(frozen=True)
class AllocUnit:
    uid: str
    layer: int
    role: str
    keys: tuple[str, ...]
    numel: int
    out_rows: int
    importance: float
    is_expert: bool = False
    passes: int = 1
    in_dim: int = 0
    is_col_sharded: bool = False

    @property
    def id(self) -> str:
        """Alias for ``fitq.budget.solve.dp`` compatibility."""
        return self.uid

    @property
    def scale_bytes(self) -> int:
        return self.out_rows * 2  # fp16 per-row scale

    def payload_bytes(self, width: str) -> float:
        return self.numel * (_width_bits(width) / 8.0)

    def storage_bytes(self, width: str) -> float:
        return self.payload_bytes(width) + self.scale_bytes


def nearest_valid_bits(bpw: float) -> int | float:
    """Return the nearest FITQ 1.0 trellis width in VALID_BITS to ``bpw``."""
    best = min(VALID_BITS, key=lambda b: (abs(float(b) - float(bpw)), float(b)))
    return int(best) if float(best).is_integer() else float(best)


def read_safetensors_headers(model_dir: Path) -> dict[str, dict]:
    """Read ONLY safetensors JSON headers from ``model_dir`` (zero weight bytes loaded)."""
    idx_path = model_dir / "model.safetensors.index.json"
    files: list[Path] = []
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map")
        if isinstance(wmap, dict) and wmap:
            seen: set[str] = set()
            for fname in wmap.values():
                if fname not in seen:
                    seen.add(fname)
                    fp = model_dir / fname
                    if not fp.is_file():
                        raise AutoMapError(f"safetensors shard listed in index not found: {fp}")
                    files.append(fp)
    if not files:
        files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        hdr_cache = model_dir / ".fitq_safetensors_headers.json"
        if hdr_cache.is_file():
            cached = json.loads(hdr_cache.read_text(encoding="utf-8"))
            tensors = cached.get("tensors") if isinstance(cached, dict) else None
            if isinstance(tensors, dict) and tensors:
                return tensors
        raise AutoMapError(f"no *.safetensors files found in {model_dir}")

    tensors: dict[str, dict] = {}
    for fp in files:
        with open(fp, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                raise AutoMapError(f"{fp}: truncated safetensors header")
            hdr_len = struct.unpack("<Q", raw_len)[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            shape = [int(d) for d in (meta.get("shape") or [])]
            dtype = str(meta.get("dtype") or "BF16")
            tensors[k] = {"shape": shape, "dtype": dtype}
    if not tensors:
        raise AutoMapError(f"no weight tensors found in safetensors headers of {model_dir}")
    return tensors


def _fallback_classify(name: str) -> tuple[str, str]:
    """Fallback role classifier when no ModelSettings file matches."""
    lo = name.lower()
    if mem.is_vision_name(name):
        return "vision", "exact"
    if lo.startswith(("mtp.", "language_model.mtp.")):
        return "mtp", "packed" if name.endswith(".weight") else "exact"
    if ".ple_embedding.ngram_embedding." in lo:
        return "table", rules.TABLE_DEFAULT
    if "embed_tokens" in lo or "wte" in lo or "word_embeddings" in lo or lo.endswith(".embed.weight"):
        return "embed", rules.EMBEDDING_DEFAULT
    if "lm_head" in lo or lo == "output.weight" or lo.endswith(".unembed.weight"):
        return "lm_head", rules.HEAD_FAST_DEFAULT
    if not name.endswith(".weight") and "experts" not in lo:
        return "other", "exact"
    if any(k in lo for k in (
        "layernorm", "rmsnorm", ".norm.", "q_norm", "k_norm",
        "kv_a_layernorm", "q_a_layernorm", "conv1d", "a_log", "dt_bias",
        "e_score_correction_bias", "dt_proj", "x_proj",
        "block_inject_weight", "hyper_connection_mixer",
    )):
        return "other", "exact"
    if re.search(r"(?:mlp|block_sparse_moe|feed_forward)\.(?:gate|router)\.weight$", lo):
        return "other", "exact"
    if "shared_expert_gate" in lo:
        return "other", "exact"
    if "experts" in lo:
        # Ignore quantization side-scale tensors in NVFP4/MXFP8/FP8 checkpoints
        if any(s in lo for s in ("_scale", ".scales", "scale_inv", "_amax")):
            return "quant_meta", "exact"
        return "experts", "packed"
    if any(s in lo for s in ("_scale", ".scales", "scale_inv", "_amax")):
        return "quant_meta", "exact"
    if "shared_expert" in lo:
        return "shared", "packed"
    if "hyper_connection" in lo and "input_mix" in lo:
        return "mixer", "packed"
    if ".ple." in lo and ("key_proj" in lo or "value_proj" in lo):
        return "ple_proj", "packed"
    if "linear_attn" in lo or "deltanet" in lo:
        if "in_proj_a" in lo or "in_proj_b" in lo:
            return "other", "exact"
        return "linear_attn", "packed"
    if "indexer" in lo:
        return "indexer", "packed"
    if any(k in lo for k in ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj")):
        return "attn", "packed"
    if any(k in lo for k in (".mlp.", "gate_proj", "up_proj", "down_proj", "gate_up_proj", "fc1", "fc2")):
        return "mlp", "packed"
    return "other", "exact"


def _map_settings_role(st_role: str) -> str:
    if st_role == "embedding":
        return "embed"
    if st_role == "head":
        return "lm_head"
    if st_role == "vision":
        return "vision"
    if st_role in ("mtp", "mtp_experts", "mtp_fc"):
        return "mtp"
    if st_role == "table":
        return "table"
    if st_role == "attn":
        return "attn"
    if st_role == "indexer":
        return "indexer"
    if st_role == "linear_attn":
        return "linear_attn"
    if st_role == "shared":
        return "shared"
    if st_role == "mixer":
        return "mixer"
    if st_role == "ple_proj":
        return "ple_proj"
    if st_role == "mlp":
        return "mlp"
    if st_role == "experts":
        return "experts"
    return "other"


def _is_non16_or_tiny_2d(shape: list[int]) -> bool:
    """True when a 2D (or 3D expert) weight is too small (<16) or not 16-aligned for FITQ packed blocks."""
    if len(shape) == 2:
        return min(shape[0], shape[1]) < 16 or (shape[0] % 16 != 0) or (shape[1] % 16 != 0)
    if len(shape) == 3:
        return min(shape[1], shape[2]) < 16 or (shape[1] % 16 != 0) or (shape[2] % 16 != 0)
    return False


def _depth_multiplier(layer: int, n_layers: int) -> float:
    """Smooth U-shaped architectural sensitivity multiplier: protects first and last layers most."""
    if n_layers <= 1:
        return 1.0
    if layer == 0:
        return 2.6
    if layer == n_layers - 1:
        return 2.2
    if n_layers >= 4 and layer == 1:
        return 1.65
    if n_layers >= 6 and layer == n_layers - 2:
        return 1.45
    frac = layer / float(n_layers - 1)
    u_curve = 1.0 + 0.16 * ((2.0 * frac - 1.0) ** 2)
    early_boost = 0.25 * max(0.0, 1.0 - frac / 0.25)
    return u_curve + early_boost


def _extract_loop_passes(cfg: dict, st, n_layers: int) -> dict[int, int]:
    """Return {layer: pass_multiplicity} for looped architectures via ``settings.compute_carry_spec``."""
    from fitq.convert.settings import compute_carry_spec

    return dict(compute_carry_spec(cfg, st, n_layers).loop_passes)


def _extract_has_history(cfg: dict, st, loop_passes: dict[int, int]) -> bool:
    """True when the architecture carries block-history states (looped or unlooped AttnRes)."""
    if loop_passes:
        return True
    from fitq.convert.settings import compute_carry_spec

    return compute_carry_spec(cfg, st, 1).has_history


def _extract_loop_carry_mult(cfg: dict, st, n_layers: int, loop_passes: dict[int, int], hc_mult: int) -> int:
    """Compute exact carried-stream width multiplier W/D via ``settings.compute_carry_spec``."""
    from fitq.convert.settings import compute_carry_spec

    spec = compute_carry_spec(cfg, st, n_layers)
    return max(int(hc_mult), spec.carry_mult) if (loop_passes or spec.has_history) else max(1, int(hc_mult))


def _extract_moe_params(cfg: dict, st) -> tuple[int, int]:
    """Return (topk, n_experts) from ModelSettings/config.json; (0, 0) for dense models."""
    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    n_exp = 0
    topk = 0
    if st is not None:
        n_exp = int(st.value(tc, "num_experts", 0) or 0)
        topk = int(st.value(tc, "experts_per_token", 0) or 0)
    if n_exp <= 0:
        for k in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
            if tc.get(k):
                n_exp = int(tc[k])
                break
    if topk <= 0:
        for k in ("num_experts_per_tok", "experts_per_token", "top_k", "moe_top_k"):
            if tc.get(k):
                topk = int(tc[k])
                break
    return topk, n_exp


def _effective_weight_shape(name: str, shape: list[int], dtype: str, all_tensors: dict[str, dict] | None = None) -> list[int]:
    """Return logical weight shape for packed FP4/NVFP4/MXFP4 source tensors (U8/I8 packing 2 nibbles along last dim).

    Detects:
      - NVFP4: U8 + companion ``<name>_scale`` (F8_E4M3, block 1x16 => ``sc[-1] * 8 == shape[-1]``)
      - MXFP4: U8/I8 + companion ``<name>_scale`` or ``<base>.scale`` (U8/F8_E8M0, block 1x32 => ``sc[-1] * 16 == shape[-1]``)
    """
    if dtype.upper() in ("U8", "UINT8", "I8", "INT8") and len(shape) >= 2:
        lo = name.lower()
        if dtype.upper() in ("U8", "UINT8") and ("nvfp4" in lo or "fp4" in lo or "blocks" in lo):
            return [*shape[:-1], shape[-1] * 2]
        if all_tensors is not None:
            sc_cands = [f"{name}_scale"]
            if name.endswith(".weight"):
                sc_cands.append(name[:-len(".weight")] + ".scale")
            for sc_key in sc_cands:
                sc = all_tensors.get(sc_key)
                if sc is None:
                    continue
                sdt = str(sc.get("dtype", "")).upper()
                sc_shape = sc.get("shape") or []
                if len(sc_shape) != len(shape):
                    continue
                if sdt in ("F8_E4M3", "E4M3") and sc_shape[-1] * 8 == shape[-1]:
                    return [*shape[:-1], shape[-1] * 2]
                if sdt in ("U8", "UINT8", "F8_E8M0", "E8M0") and sc_shape[-1] * 16 == shape[-1]:
                    return [*shape[:-1], shape[-1] * 2]
    return list(shape)


def _is_quant_scale_sidecar(name: str, all_tensors: dict[str, dict] | None = None) -> bool:
    """True for FP8 / NVFP4 / MXFP4 / MXFP8 source checkpoint quantization scale/amax sidecar tensors."""
    lo = name.lower()
    if lo.endswith(".scale"):
        # Distinguish quantization sidecars (e.g. wkv.scale alongside wkv.weight) from genuine model parameters
        # (e.g. Ergo's post_attention_residual.scale / expert_output_norm.scale with no .weight sibling).
        if all_tensors is not None:
            return (name[:-len(".scale")] + ".weight") in all_tensors
        return True
    return lo.endswith((
        "_scale", "_scales", "_scale_inv", ".weight_scale", "_weight_scale",
        ".weight_scale_inv", ".input_scale", ".scale_inv", "_amax", ".amax",
        ".weight_scale_2", "_weight_scale_2", "_scale_2", "_outer_scale_denominator",
    ))


def inspect_model(model_dir: Path, model_settings: str | None = None) -> dict:
    """Inspect ``config.json`` + safetensors headers only and build allocation units & memory metadata."""
    model_dir = Path(model_dir)
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise AutoMapError(f"{model_dir}: config.json not found")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tensors = read_safetensors_headers(model_dir)

    st = None
    try:
        from fitq.convert.settings import SettingsError, for_model
        st = for_model(model_dir, model_settings)
    except SettingsError:
        if model_settings is not None:
            raise
        st = None

    from fitq.convert.roles import PACKED_ROLES, UnknownRole
    from fitq.convert.widthmap import fused_kind

    total_params = 0
    fixed_text_non_head_bytes = 0.0
    replicated_text_vram_bytes = 0.0
    host_table_bytes = 0.0
    host_table_const_bytes = 0.0
    table_bytes_int8 = 0.0
    table_bytes_t4 = 0.0
    table_bytes_t6 = 0.0
    table_bytes_exact = 0.0
    vision_bytes_exact = 0.0
    vision_bytes_int8 = 0.0
    vision_vram_bytes_int8 = 0.0
    mtp_bytes_keep = 0.0
    has_vision = False
    has_mtp = False
    has_table = False
    role_params: Counter[str] = Counter()
    layer_params: Counter[int] = Counter()
    max_linear_dim = 0

    embed_shape: list[int] | None = None
    embed_bytes_int8 = 0.0
    embed_bytes_exact = 0.0
    lm_head_shape: list[int] | None = None
    lm_head_key: str | None = None
    pinned_non16_exact: list[str] = []

    # dense_items[(layer, layer_pfx, local_mod)] = (role, key, numel, out_rows, in_dim)
    dense_items: dict[tuple[int, str, str], tuple[str, str, int, int, int]] = {}
    # expert_items[(layer, map_key)] = [numel, out_rows, n_exp_seen, in_dim]
    expert_items: dict[tuple[int, str], list[int]] = {}
    max_layer = -1

    for name, meta in sorted(tensors.items()):
        if _is_quant_scale_sidecar(name, tensors):
            continue
        raw_shape = meta["shape"]
        dtype = meta["dtype"]
        shape = _effective_weight_shape(name, raw_shape, dtype, tensors)
        numel = math.prod(shape) if shape else 0
        if numel <= 0:
            continue

        st_role = None
        st_kind = None
        if st is not None:
            try:
                st_role, st_kind = st.classify(name)
            except UnknownRole:
                st_role = None

        if st_role is not None:
            role = _map_settings_role(st_role)
            mappable = (st_role in PACKED_ROLES) and (st.layer_of(name) is not None)
            layer = st.layer_of(name)
            layer_pfx = st.layer_prefix(layer) if layer is not None else None
        else:
            role, st_kind = _fallback_classify(name)
            if role == "quant_meta":
                continue
            m_lay = _LAYER_RX.match(name)
            layer = int(m_lay.group(2)) if m_lay else None
            layer_pfx = m_lay.group(1) if m_lay else None
            mappable = (role in ("attn", "indexer", "linear_attn", "shared", "mixer", "ple_proj", "mlp", "experts")) and (
                layer is not None
            )

        # Pin any tiny (min(shape) < 16) or non-16-aligned 2D/3D matrix to exact so unfamiliar
        # checkpoints never break 16-alignment or quantize tiny gates/projections.
        if mappable and _is_non16_or_tiny_2d(shape):
            mappable = False
            role = "other"
            st_kind = "exact"
            pinned_non16_exact.append(name)

        total_params += numel
        role_params[role] += numel
        is_host_only = (
            role in ("table", "vision", "mtp")
            or (st is not None and st.host_side(name))
        )
        if layer is not None and not is_host_only:
            layer_params[layer] += numel

        if not mappable or layer is None or layer_pfx is None:
            # Always compute FITQ target storage from shape (NEVER assuming source checkpoint is 2B BF16!)
            if role == "embed":
                embed_shape = list(shape)
                emb_b = float(mem.tensor_storage_bytes(shape, rules.EMBEDDING_DEFAULT))
                emb_b_exact = float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
                embed_bytes_int8 += emb_b
                embed_bytes_exact += emb_b_exact
                fixed_text_non_head_bytes += emb_b
                replicated_text_vram_bytes += emb_b
            elif role == "lm_head":
                lm_head_shape = list(shape)
                lm_head_key = name[:-len(".weight")] if name.endswith(".weight") else name
            elif role == "vision":
                has_vision = True
                b_ex = float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
                vision_bytes_exact += b_ex
                if name.endswith(".weight") and len(shape) == 2:
                    vision_bytes_int8 += float(mem.tensor_storage_bytes(shape, "int8row"))
                    vision_vram_bytes_int8 += float(mem.tensor_storage_bytes(shape, "exact", dtype="BF16"))
                else:
                    vision_bytes_int8 += b_ex
                    vision_vram_bytes_int8 += b_ex
            elif role == "mtp":
                has_mtp = True
                if st_kind == "packed":
                    mtp_bytes_keep += float(mem.tensor_storage_bytes(shape, "packed", bits=4.0))
                else:
                    mtp_bytes_keep += float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
            elif role == "table":
                # Host-side PLE n-gram lookup table: defaults to int8row (0 GPU VRAM)
                has_table = True
                tb_int8 = float(mem.tensor_storage_bytes(shape, "int8row"))
                tb_t4 = float(mem.tensor_storage_bytes(shape, "packed", bits=4.0))
                tb_t6 = float(mem.tensor_storage_bytes(shape, "packed", bits=6.0))
                tb_ex = float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
                table_bytes_int8 += tb_int8
                table_bytes_t4 += tb_t4
                table_bytes_t6 += tb_t6
                table_bytes_exact += tb_ex
                host_table_bytes += tb_int8
            elif st is not None and st.host_side(name):
                hc_b = float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
                host_table_const_bytes += hc_b
                host_table_bytes += hc_b
            else:
                ex_b = float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
                fixed_text_non_head_bytes += ex_b
                replicated_text_vram_bytes += ex_b
            continue

        max_layer = max(max_layer, layer)
        if st is not None and st.caps.checkpoint_transposes and len(shape) >= 2:
            rel = name[len(layer_pfx):] if name.startswith(layer_pfx) else name
            for tx_match, tx_when in st.caps.checkpoint_transposes:
                if rel == tx_match:
                    if tx_when == "always":
                        shape = [*shape[:-2], shape[-1], shape[-2]]
                    elif tx_when == "non_blockfp":
                        has_bfp = (
                            any(sc in tensors for sc in (f"{name}_scale", f"{name}_scale_inv", f"{name}_scales", f"{name}.scale"))
                            or dtype.upper() in ("U8", "UINT8", "I8", "INT8", "F8_E4M3", "F8_E5M2")
                        )
                        if not has_bfp:
                            shape = [*shape[:-2], shape[-1], shape[-2]]
                    break
        if len(shape) >= 2:
            max_linear_dim = max(max_linear_dim, int(shape[-1]), int(shape[-2]))

        if role == "experts":
            xm = st.experts_module if st is not None else "mlp.experts"
            pe = _PER_EXPERT_RX.match(name)
            if pe:
                tok = pe.group(3)
                kind = "down" if tok in ("down", "w2") else "gate_up"
                mkey = f"{layer_pfx}{xm}.{kind}"
                out_rows = shape[0] if len(shape) >= 2 else 0
                in_dim = shape[1] if len(shape) >= 2 else 0
            else:
                if st is not None:
                    kind = fused_kind(st, name)
                else:
                    kind = "gate_up" if ("gate_up" in name or "w13" in name) else "down"
                mkey = f"{layer_pfx}{xm}.{kind}"
                out_rows = (shape[0] * shape[1]) if len(shape) == 3 else (shape[0] if len(shape) >= 2 else 0)
                in_dim = shape[-1] if len(shape) >= 2 else 0
            rec = expert_items.setdefault((layer, mkey), [0, 0, 0, in_dim, set()])
            rec[0] += numel
            rec[1] += out_rows
            if pe:
                rec[4].add(pe.group(2))
                rec[2] = len(rec[4])
            else:
                rec[2] = max(rec[2], shape[0] if len(shape) == 3 else 1)
            rec[3] = max(rec[3], in_dim)
        else:
            key = name[:-len(".weight")] if name.endswith(".weight") else name
            local_mod = key[len(layer_pfx):] if key.startswith(layer_pfx) else key
            out_rows = shape[0] if len(shape) >= 2 else 0
            in_dim = shape[1] if len(shape) >= 2 else 0
            dense_items[(layer, layer_pfx, local_mod)] = (role, key, numel, out_rows, in_dim)

    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    n_layers = int(tc.get("num_hidden_layers") or tc.get("n_layer") or (max_layer + 1 if max_layer >= 0 else 1))
    if max_layer >= 0:
        n_layers = max(n_layers, max_layer + 1)
    hidden_size = int(tc.get("hidden_size") or tc.get("d_model") or 0)

    # Tied-embedding fix: when tie_word_embeddings=true OR embed_tokens is present without lm_head,
    # FITQ unties lm_head into its own record (plain8 or t6) — account for its disk & GPU VRAM bytes!
    tied_cfg = bool(tc.get("tie_word_embeddings", False) or cfg.get("tie_word_embeddings", False))
    tied_lm_head_added = False
    if lm_head_shape is None and embed_shape is not None and (tied_cfg or True):
        lm_head_shape = list(embed_shape)
        if st is not None and st.head_name:
            lm_head_key = st.head_name[:-len(".weight")] if st.head_name.endswith(".weight") else st.head_name
        else:
            lm_head_key = "lm_head"
        tied_lm_head_added = True
        role_params["lm_head"] += math.prod(lm_head_shape)

    lm_head_16_aligned = bool(
        lm_head_shape is not None
        and len(lm_head_shape) >= 2
        and int(lm_head_shape[0]) % 16 == 0
        and int(lm_head_shape[1]) % 16 == 0
    )
    lm_head_default_kind = rules.HEAD_FAST_DEFAULT if lm_head_16_aligned else "int8row"
    lm_head_bytes_plain8 = (
        float(mem.tensor_storage_bytes(lm_head_shape, lm_head_default_kind)) if lm_head_shape is not None else 0.0
    )
    fixed_text_vram_bytes = fixed_text_non_head_bytes + lm_head_bytes_plain8

    is_moe = bool(expert_items) or bool(st is not None and st.moe)
    topk, n_experts = _extract_moe_params(cfg, st)
    if is_moe and (n_experts <= 0 or topk <= 0):
        inferred_e = max((v[2] for v in expert_items.values()), default=0)
        n_experts = max(n_experts, inferred_e, 8)
        topk = max(topk, min(2, n_experts))

    engine_groups = st.engine_groups if st is not None else (
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        ("mlp.gate_proj", "mlp.up_proj"),
        ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"),
        ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    )
    group_of_local: dict[str, tuple[str, ...]] = {}
    for grp in engine_groups:
        for member in grp:
            group_of_local[member] = grp

    role_weights = ROLE_IMPORTANCE_MOE if is_moe else ROLE_IMPORTANCE_DENSE
    loop_passes = _extract_loop_passes(cfg, st, n_layers)
    moe_always_read_boost = (
        min(25.0, (float(n_experts) / float(max(1, topk))) ** 0.85)
        if (is_moe and n_experts > topk > 0)
        else 1.0
    )
    units: list[AllocUnit] = []
    col_sharded_dims: list[int] = []
    row_sharded_dims: list[int] = []

    grouped_dense: dict[tuple[int, str, tuple[str, ...]], list[tuple[str, str, int, int, str, int]]] = {}
    for (layer, layer_pfx, local_mod), (role, key, numel, out_rows, in_dim) in sorted(dense_items.items()):
        grp = group_of_local.get(local_mod, (local_mod,))
        grouped_dense.setdefault((layer, layer_pfx, grp), []).append((role, key, numel, out_rows, local_mod, in_dim))

    for (layer, _lpfx, grp), members in sorted(grouped_dense.items()):
        roles = [m[0] for m in members]
        role = max(roles, key=lambda r: role_weights.get(r, 1.0))
        keys = tuple(sorted(m[1] for m in members))
        numel = sum(m[2] for m in members)
        out_rows = sum(m[3] for m in members)
        in_dim = max(m[5] for m in members)
        tp_spec = st.caps.tp_spec if st is not None else None
        is_col = any(is_tp_col_sharded(f"L{layer}.in.{m[4]}", tp_spec=tp_spec) for m in members)
        if is_col and in_dim > 0:
            col_sharded_dims.append(in_dim)
        for m in members:
            if is_tp_row_sharded(f"L{layer}.out.{m[4]}", tp_spec=tp_spec) and m[3] > 0:
                row_sharded_dims.append(m[3])
        dm = _depth_multiplier(layer, n_layers)
        p_mult = loop_passes.get(layer, 1)
        # M1: Output projection boost covers down_proj, Mixtral w2, and GPT/Falcon fc2
        sub_mult = 1.12 if (role in ("mlp", "shared") and any(t in m[4] for m in members for t in ("down_proj", ".w2", "w2.", "fc2"))) else 1.0
        # M2: Super-linear looped pass scaling (passes**1.4 for attn/linear_attn, passes**1.2 for mlp/shared)
        pass_scale = (float(p_mult) ** 1.4) if role in ("attn", "linear_attn") else (float(p_mult) ** 1.2)
        imp = role_weights.get(role, 1.0) * moe_always_read_boost * dm * sub_mult * pass_scale
        uid = f"L{layer}.{grp[0]}"
        units.append(AllocUnit(
            uid=uid, layer=layer, role=role, keys=keys, numel=numel, out_rows=out_rows,
            importance=imp, is_expert=False, passes=p_mult, in_dim=in_dim, is_col_sharded=is_col,
        ))

    for (layer, mkey), (numel, out_rows, _cnt, in_dim, _eids) in sorted(expert_items.items()):
        dm = _depth_multiplier(layer, n_layers)
        p_mult = loop_passes.get(layer, 1)
        is_down = mkey.endswith(".down")
        if is_down and in_dim > 0:
            col_sharded_dims.append(in_dim)
        elif not is_down and out_rows > 0:
            per_exp_out = out_rows // max(1, _cnt)
            if per_exp_out > 0:
                row_sharded_dims.append(per_exp_out)
        sub_mult = 1.15 if is_down else 1.0
        # M2: Super-linear looped pass scaling for experts (passes**1.2)
        pass_scale = float(p_mult) ** 1.2
        imp = role_weights["experts"] * dm * sub_mult * pass_scale
        uid = f"L{layer}.experts.{'down' if is_down else 'gate_up'}"
        units.append(AllocUnit(
            uid=uid, layer=layer, role="experts", keys=(mkey,), numel=numel, out_rows=out_rows,
            importance=imp, is_expert=True, passes=p_mult, in_dim=in_dim, is_col_sharded=is_down,
        ))

    if not units:
        raise AutoMapError(f"{model_dir}: no mappable transformer weight tensors found in safetensors headers")

    lm_head_unit: AllocUnit | None = None
    if lm_head_shape is not None and len(lm_head_shape) >= 2:
        lm_head_unit = AllocUnit(
            uid="head",
            layer=-1,
            role="lm_head",
            keys=(lm_head_key or "lm_head",),
            numel=math.prod(lm_head_shape),
            out_rows=int(lm_head_shape[0]),
            importance=role_weights["lm_head"] * moe_always_read_boost,
            is_expert=False,
            passes=1,
            in_dim=int(lm_head_shape[1]),
            is_col_sharded=False,
        )

    from fitq.convert.settings import compute_carry_spec

    kv_spec = mem.extract_kv_spec(cfg, st)
    max_layer_p = max(layer_params.values(), default=0)
    carry = compute_carry_spec(cfg, st, n_layers)
    hc_mult = carry.hc_mult
    n_apps = carry.n_apps
    has_history = carry.has_history
    carry_mult = carry.carry_mult

    return {
        "model_dir": str(model_dir), "model_settings": st.name if st is not None else None,
        "settings": st, "config": cfg, "kv_spec": kv_spec, "n_layers": n_layers, "n_apps": n_apps,
        "hc_mult": hc_mult, "has_history": has_history, "carry_mult": carry_mult,
        "hidden_size": hidden_size, "is_moe": is_moe, "topk": topk, "n_experts": n_experts,
        "loop_passes": loop_passes, "total_params": total_params,
        "mapped_params": sum(u.numel for u in units),
        "fixed_text_vram_bytes": fixed_text_vram_bytes,
        "fixed_text_non_head_bytes": fixed_text_non_head_bytes,
        "replicated_text_vram_bytes": replicated_text_vram_bytes, "embed_shape": embed_shape,
        "embed_bytes_by_mode": {"int8row": embed_bytes_int8, "exact": embed_bytes_exact},
        "lm_head_shape": lm_head_shape, "lm_head_16_aligned": lm_head_16_aligned,
        "lm_head_default_kind": lm_head_default_kind, "lm_head_key": lm_head_key,
        "lm_head_unit": lm_head_unit, "lm_head_bytes_plain8": lm_head_bytes_plain8,
        "tied_embeddings": tied_lm_head_added, "host_table_bytes": host_table_bytes,
        "host_table_const_bytes": host_table_const_bytes,
        "table_bytes_by_mode": {
            "int8row": table_bytes_int8,
            "t4": table_bytes_t4,
            "t6": table_bytes_t6,
            "exact": table_bytes_exact,
        },
        "has_table": has_table, "table_mode": rules.TABLE_DEFAULT if has_table else None,
        "has_vision": has_vision, "has_mtp": has_mtp,
        "vision_bytes_by_mode": {"omit": 0.0, "int8": vision_bytes_int8, "exact": vision_bytes_exact},
        "vision_vram_bytes_by_mode": {"omit": 0.0, "int8": vision_vram_bytes_int8, "exact": vision_bytes_exact},
        "mtp_bytes_by_mode": {"omit": 0.0, "keep": mtp_bytes_keep},
        "fixed_bytes": fixed_text_vram_bytes + host_table_bytes + vision_bytes_int8,
        "pinned_non16_exact": pinned_non16_exact,
        "col_sharded_dims": sorted(set(col_sharded_dims)), "row_sharded_dims": sorted(set(row_sharded_dims)),
        "max_layer_params": max_layer_p, "max_linear_dim": max_linear_dim,
        "role_params": dict(sorted(role_params.items())), "units": units,
    }


def _collect_sensitivity_files(p: Path) -> list[Path]:
    """Discover sensitivity JSON files in ``p`` (flat ``*.json`` first; recursive ``<domain>/result.json`` only if top is empty)."""
    if p.is_file():
        return [p]
    if not p.is_dir():
        return []
    top = sorted(f for f in p.glob("*.json") if f.is_file() and not f.name.startswith("shard_"))
    if top:
        return top
    sub_all = sorted(
        f for f in p.rglob("*.json")
        if f.is_file()
        and f.parent != p
        and not any(part.startswith(".") for part in f.relative_to(p).parts)
        and not f.name.startswith("shard_")
    )
    if not sub_all:
        return []
    res_files = [f for f in sub_all if f.name == "result.json"]
    return res_files if res_files else sub_all


def _unit_aliases(
    units: list[AllocUnit],
    *,
    head_unit: AllocUnit | None = None,
    st=None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Build sensitivity-table alias maps: ``(direct_aliases, group_aliases)``."""
    direct: dict[str, str] = {}
    groups: dict[str, list[str]] = {}

    def _add_grp(alias: str, uid: str) -> None:
        lst = groups.setdefault(alias, [])
        if uid not in lst:
            lst.append(uid)

    def _group_of_loc(loc: str) -> str:
        b = st.budget
        if loc in b["groups"]:
            return b["groups"][loc]
        for p in b["group_patterns"]:
            m = re.match(p["match"], loc)
            if m:
                return re.sub(r"\{(\d+)\}", lambda g: m.group(int(g.group(1))), p["group"])
        raise KeyError(loc)

    _MIXER_TAGS = (
        ("attn_hyper_connection", "mix_attn"),
        ("mlp_hyper_connection", "mix_mlp"),
        ("input_mix_weight_down", "mix_down"),
        ("input_mix_weight_up", "mix_up"),
    )

    for u in list(units) + ([head_unit] if head_unit is not None else []):
        direct[u.uid] = u.uid
        resolved_from_st = False
        for k in u.keys:
            direct[k] = direct[f"{k}.weight"] = u.uid
            if st is not None and u.layer >= 0 and u.role != "experts":
                lpfx = st.layer_prefix(u.layer)
                try:
                    _add_grp(f"L{u.layer}.{_group_of_loc(k[len(lpfx):] if k.startswith(lpfx) else k)}", u.uid)
                    resolved_from_st = True
                except Exception:
                    pass
        if u.role == "lm_head":
            direct["head"] = direct["lm_head"] = direct["lm_head.weight"] = u.uid
        elif u.role == "attn":
            is_o = any("o_proj" in k or "wo_ud" in k or k.endswith(".wo") or ".wo." in k for k in u.keys)
            for suf in (("attn_out", "attn_o") if is_o else ("attn_in", "attn_qkv")):
                _add_grp(f"L{u.layer}.{suf}", u.uid)
        elif u.role == "linear_attn" and not resolved_from_st:
            _add_grp(f"L{u.layer}.{'la_out' if any('out_proj' in k or 'o_proj' in k for k in u.keys) else 'la_in'}", u.uid)
        elif u.role in ("mlp", "shared"):
            pfx = "mlp" if u.role == "mlp" else "sh"
            is_out = any("down_proj" in k or ".w2" in k or (u.role == "mlp" and "fc2" in k) for k in u.keys)
            _add_grp(f"L{u.layer}.{pfx}_{'out' if is_out else 'in'}", u.uid)
        elif u.role == "mixer":
            for needle, suf in _MIXER_TAGS:
                if any(needle in k for k in u.keys):
                    _add_grp(f"L{u.layer}.{suf}", u.uid)
        elif u.role == "ple_proj":
            _add_grp(f"L{u.layer}.ple", u.uid)
        elif u.role == "indexer":
            _add_grp(f"L{u.layer}.idx", u.uid)
        elif u.role == "experts":
            _add_grp(f"L{u.layer}.{'ex_down' if u.uid.endswith('.down') else 'ex_gate_up'}", u.uid)
    return direct, groups


def _extract_kl_val(val) -> float | None:
    """Extract numeric KL value from either a bare float or a ``measure.py`` ``{"kl": ...}`` dict."""
    if isinstance(val, dict):
        val = val.get("kl") if val.get("kl") is not None else val.get("kl_item_mean")
        if val is None:
            return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _iter_sens_docs(sensitivity_dir: Path | str | None, *, strict: bool = False) -> list[tuple[Path, dict]]:
    """Read valid JSON dict documents from ``sensitivity_dir`` (raising AutoMapError when ``strict=True``)."""
    if sensitivity_dir is None:
        return []
    docs: list[tuple[Path, dict]] = []
    for fp in _collect_sensitivity_files(Path(sensitivity_dir)):
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            if strict:
                raise AutoMapError(f"--sensitivity {fp}: invalid JSON ({e})") from None
            continue
        if isinstance(doc, dict):
            docs.append((fp, doc))
    return docs


def _accum_domain_layer_vecs(
    dst: dict[str, dict[int, list[float]]],
    src: dict,
    *,
    clamp_nonneg: bool = False,
) -> None:
    """Accumulate ``{domain: {layer_int: [float, ...]}}`` vectors from a sensitivity JSON section."""
    for dom, by_layer in src.items():
        if not isinstance(by_layer, dict):
            continue
        for lkey, vec in by_layer.items():
            if not isinstance(vec, list) or not vec:
                continue
            try:
                li = int(lkey)
                vals = [max(0.0, float(x)) if clamp_nonneg else float(x) for x in vec]
            except (TypeError, ValueError):
                continue
            if clamp_nonneg and not all(math.isfinite(x) for x in vals):
                continue
            cur = dst.setdefault(str(dom), {}).get(li)
            if cur is None:
                dst[str(dom)][li] = vals
            elif len(cur) == len(vals):
                dst[str(dom)][li] = [a + b for a, b in zip(cur, vals)]


def _load_sensitivity_costs(
    sensitivity_dir: Path,
    units: list[AllocUnit],
    *,
    head_unit: AllocUnit | None = None,
    st=None,
) -> dict[str, dict[str, float]]:
    """Load per-unit sensitivity KL damage curves from ``sensitivity_dir`` (JSON file or directory of JSON tables)."""
    p = Path(sensitivity_dir)
    if not p.exists():
        raise AutoMapError(f"--sensitivity {sensitivity_dir}: file or directory not found")
    files = _collect_sensitivity_files(p)
    if not files:
        raise AutoMapError(f"--sensitivity {sensitivity_dir}: no JSON sensitivity tables found")

    direct_aliases, group_aliases = _unit_aliases(units, head_unit=head_unit, st=st)
    all_units = list(units) + ([head_unit] if head_unit is not None else [])
    numel_by_uid = {u.uid: max(1, int(u.numel)) for u in all_units}

    def _iter_valid_widths(fp: Path, raw_id: Any, wdict: dict):
        for wk, val in wdict.items():
            cw = _SENS_WIDTH_ALIAS.get(str(wk).strip().lower())
            if cw is None:
                continue
            fv = _extract_kl_val(val)
            if fv is None:
                continue
            if not math.isfinite(fv) or fv < 0.0:
                raise AutoMapError(f"--sensitivity {fp}: non-finite or negative damage for {raw_id}[{wk}]={val!r}")
            yield cw, fv

    accum: dict[str, dict[str, list[float]]] = {}
    n_tables = 0
    for fp, doc in _iter_sens_docs(p, strict=True):
        raw_map = doc.get("units") or doc.get("damage") or doc.get("rows") or doc
        if not isinstance(raw_map, dict):
            continue
        matched_here = 0
        direct_matched_uids: set[str] = set()
        for raw_id, wdict in raw_map.items():
            uid = direct_aliases.get(str(raw_id)) if isinstance(wdict, dict) else None
            if uid is None:
                continue
            for cw, fv in _iter_valid_widths(fp, raw_id, wdict):
                accum.setdefault(uid, {}).setdefault(cw, []).append(fv)
                direct_matched_uids.add(uid)
                matched_here += 1
        for raw_id, wdict in raw_map.items():
            targets = group_aliases.get(str(raw_id)) if isinstance(wdict, dict) else None
            if not targets:
                continue
            unmatched_targets = [uid for uid in targets if uid not in direct_matched_uids]
            if not unmatched_targets:
                continue
            tot_numel = float(sum(numel_by_uid.get(uid, 1) for uid in targets))
            for cw, fv in _iter_valid_widths(fp, raw_id, wdict):
                for uid in unmatched_targets:
                    share = float(numel_by_uid.get(uid, 1)) / tot_numel if len(targets) > 1 else 1.0
                    accum.setdefault(uid, {}).setdefault(cw, []).append(fv * share)
                    matched_here += 1
        if matched_here > 0:
            n_tables += 1

    if n_tables == 0 or not accum:
        raise AutoMapError(f"--sensitivity {sensitivity_dir}: no matching unit sensitivity rows found for this model")

    out: dict[str, dict[str, float]] = {}
    for u in all_units:
        meas = accum.get(u.uid)
        if not meas:
            continue
        avg_m = {w: sum(vs) / float(len(vs)) for w, vs in meas.items()}
        curve: dict[str, float] = {}
        for w in WIDTH_ORDER:
            if w in avg_m:
                curve[w] = avg_m[w]
            else:
                nearest_w = min(avg_m, key=lambda mw: abs(WIDTH_BITS[mw] - WIDTH_BITS[w]))
                curve[w] = avg_m[nearest_w] * (WIDTH_MSE[w] / max(WIDTH_MSE[nearest_w], 1e-12))
        run = None
        for w in WIDTH_ORDER:
            run = curve[w] if run is None else min(run, curve[w])
            curve[w] = run
        out[u.uid] = curve
    return out


def _load_route_counts(sensitivity_dir: Path | str | None) -> dict[str, dict[int, list[float]]] | None:
    """Load optional per-domain, per-layer MoE expert routing counts from ``sensitivity_dir``."""
    merged: dict[str, dict[int, list[float]]] = {}
    for _fp, doc in _iter_sens_docs(sensitivity_dir):
        rc = doc.get("route_counts")
        if isinstance(rc, dict) and rc:
            _accum_domain_layer_vecs(merged, rc, clamp_nonneg=False)
    return merged if merged else None


def _load_expert_errors(sensitivity_dir: Path | str | None, units: list[AllocUnit], st=None) -> dict[str, list[float]]:
    """Load optional per-expert normalized errors ``expert_errors[uid] = [err_0, ..., err_{E-1}]`` from ``sensitivity_dir``."""
    docs = _iter_sens_docs(sensitivity_dir)
    if not docs:
        return {}
    direct_aliases, group_aliases = _unit_aliases(units, head_unit=None, st=st)
    out: dict[str, list[float]] = {}
    for _fp, doc in docs:
        ee = doc.get("expert_errors")
        if not isinstance(ee, dict):
            continue
        for raw_id, vec in ee.items():
            if not isinstance(vec, list) or not vec:
                continue
            try:
                vals = [max(0.0, float(x)) for x in vec]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) for x in vals):
                continue
            d_uid = direct_aliases.get(str(raw_id))
            if d_uid is not None:
                out[d_uid] = vals
            else:
                for g_uid in group_aliases.get(str(raw_id), ()):
                    out.setdefault(g_uid, vals)
    return out


_PEREXPERT_CAND_WIDTHS: tuple[str, ...] = ("2", "2.5", "3", "3.5", "4", "t5", "t6")
_BITS_TO_WIDTH_STR: dict[float, str] = {
    2.0: "2", 2.5: "2.5", 3.0: "3", 3.5: "3.5", 4.0: "4", 5.0: "t5", 6.0: "t6",
}
# M3: Smooth Empirical-Bayes / Dirichlet pseudocount fraction (eliminates 0-vs-1 routing cliff!)
_DIRICHLET_PSEUDOCOUNT_FRAC: float = 0.15
# Empirical-Bayes pseudo-hits for per-hit routed output-perturbation energy shrinkage
_ROUTED_ENERGY_SHRINK_HITS: float = 16.0
_ROUTED_ENERGY_MAX_MEDIAN_MULT: float = 20.0
_EXPERT_ROLE_MSE_CACHE: dict[str, dict[str, float]] | None = None


def _load_expert_role_mses() -> dict[str, dict[str, float]]:
    """Load role-specific FITQ MSE curves from ``codes_fitq10.json`` for ``gate_up`` and ``down`` experts.

    Normalized so ``t3`` equals ``WIDTH_MSE['3']`` (preserving sensitivity curve scale), with ``t2``
    extrapolated cleanly from ``t2p5`` via ``WIDTH_MSE['2'] / WIDTH_MSE['2.5']``.
    """
    global _EXPERT_ROLE_MSE_CACHE
    if _EXPERT_ROLE_MSE_CACHE is not None:
        return _EXPERT_ROLE_MSE_CACHE
    codes_path = Path(__file__).resolve().parent / "presets" / "codes_fitq10.json"
    out: dict[str, dict[str, float]] = {}
    try:
        codes = json.loads(codes_path.read_text(encoding="utf-8")).get("codes") or {}
        for kind, rkey in (("gate_up", "experts_gate_up"), ("down", "experts_down")):
            r25 = float(codes["2.5"]["vs_plain6_role"][rkey])
            r2 = r25 * (WIDTH_MSE["2"] / WIDTH_MSE["2.5"])
            raw = {
                "2": r2,
                "2.5": r25,
                "3": float(codes["3"]["vs_plain6_role"][rkey]),
                "3.5": float(codes["3.5"]["vs_plain6_role"][rkey]),
                "4": float(codes["4"]["vs_plain6_role"][rkey]),
                "t5": float(codes["5"]["vs_plain6_role"][rkey]),
                "t6": float(codes["6"]["vs_plain6_role"][rkey]),
            }
            scale = WIDTH_MSE["3"] / raw["3"]
            out[kind] = {w: v * scale for w, v in raw.items()}
    except Exception:
        out = {
            "gate_up": {w: float(WIDTH_MSE[w]) for w in _PEREXPERT_CAND_WIDTHS},
            "down": {w: float(WIDTH_MSE[w]) for w in _PEREXPERT_CAND_WIDTHS},
        }
    _EXPERT_ROLE_MSE_CACHE = out
    return out


def _load_routed_energy(
    sensitivity_dir: Path | str | None,
) -> dict[str, dict[str, dict[int, list[float]]]] | None:
    """Load optional per-domain, per-layer MoE routed output-perturbation energy from ``sensitivity_dir``."""
    merged: dict[str, dict[str, dict[int, list[float]]]] = {"gate_up": {}, "down": {}, "counts": {}}
    key_map = (("gate_up", ("gate_up", "gate_up_out")), ("down", ("down", "down_out")), ("counts", ("counts",)))
    for _fp, doc in _iter_sens_docs(sensitivity_dir):
        re_doc = doc.get("routed_energy")
        if not isinstance(re_doc, dict) or not re_doc:
            continue
        for dst_sec, src_keys in key_map:
            sec_obj = next((re_doc[sk] for sk in src_keys if isinstance(re_doc.get(sk), dict) and re_doc[sk]), None)
            if sec_obj is not None:
                _accum_domain_layer_vecs(merged[dst_sec], sec_obj, clamp_nonneg=True)
    return merged if (merged["gate_up"] or merged["down"]) else None


def _combine_domain_vectors(
    dom_vecs: list,
    *,
    combine: str = "max",
    max_weight: float = 0.7,
):
    import numpy as np

    um = np.maximum.reduce(dom_vecs)
    uw = np.mean(dom_vecs, axis=0)
    if combine == "max":
        v = um
    elif combine == "blend":
        a = float(max_weight)
        v = a * (um / max(1e-12, float(um.mean()))) + (1.0 - a) * (uw / max(1e-12, float(uw.mean())))
    elif combine == "pnorm":
        v = (np.mean([vk ** 4.0 for vk in dom_vecs], axis=0)) ** 0.25
    else:
        v = uw
    return v / max(1e-12, float(v.mean()))


def _compute_per_expert_usage_and_shares(
    layer: int,
    n_experts: int,
    route_counts: dict[str, dict[int, list[float]]],
    *,
    combine: str = "max",
    max_weight: float = 0.7,
) -> tuple[list[float], list[float]] | None:
    """Compute smooth monotone per-expert importance ``u_norm`` (M3 Dirichlet pseudocount + L2 domain voting) and true routing share ``p_true``.

    For each domain ``d`` with routing counts ``c_e``:
      - ``c_smooth_e = c_e + 0.15 * mean(c)`` (strictly monotone in ``c_e``, zero cliff between 0 and 1 token)
      - ``u_d = c_smooth / ||c_smooth||_2`` (equal L2 voting energy across concentrated and spread-out domains)
      - Combine across domains (default ``combine='max'``) and rescale the combined vector to mean 1.
      - True serving share ``p_true_e = mean_d(c_d / sum(c_d))`` for exact routing-weighted read calculation.
    """
    import numpy as np

    dom_u: list[np.ndarray] = []
    dom_p: list[np.ndarray] = []
    for dom in sorted(route_counts.keys()):
        cnts = route_counts[dom].get(layer)
        if cnts is None or len(cnts) != n_experts:
            continue
        arr = np.asarray(cnts, dtype=float)
        tot = float(arr.sum())
        if tot <= 0.0:
            continue
        dom_p.append(arr / tot)
        mean_c = tot / float(n_experts)
        arr_smooth = np.maximum(arr, 0.0) + _DIRICHLET_PSEUDOCOUNT_FRAC * mean_c
        l2_s = float(np.linalg.norm(arr_smooth))
        if l2_s <= 1e-12:
            continue
        dom_u.append(arr_smooth / l2_s)
    if not dom_u:
        return None

    u_norm = _combine_domain_vectors(dom_u, combine=combine, max_weight=max_weight)
    p_true = np.mean(dom_p, axis=0)
    p_true = p_true / max(1e-12, float(p_true.sum()))
    return u_norm.tolist(), p_true.tolist()


def _compute_per_expert_routed_energy_weight(
    layer: int,
    kind: str,
    n_experts: int,
    route_counts: dict[str, dict[int, list[float]]],
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None,
    *,
    combine: str = "max",
    max_weight: float = 0.7,
) -> list[float] | None:
    """Compute domain-balanced per-hit routed output-perturbation energy ``e_hit``.

    Uses empirical-Bayes shrinkage (``16`` pseudo-hits toward the layer median per-hit energy) and
    per-domain L2 normalization so concentrated domains cannot overwhelm spread-out domains.
    """
    if not routed_energy:
        return None
    re_kind = routed_energy.get(kind)
    if not isinstance(re_kind, dict) or not re_kind:
        return None
    re_counts = routed_energy.get("counts") if isinstance(routed_energy.get("counts"), dict) else None

    import numpy as np

    dom_ehit: list[np.ndarray] = []
    for dom in sorted(re_kind.keys()):
        ene = re_kind[dom].get(layer)
        if ene is None or len(ene) != n_experts:
            continue
        cnt = (
            re_counts.get(dom, {}).get(layer)
            if (re_counts and dom in re_counts)
            else None
        )
        if cnt is None or len(cnt) != n_experts:
            cnt = route_counts.get(dom, {}).get(layer)
        if cnt is None or len(cnt) != n_experts:
            continue
        cnt_arr = np.maximum(np.asarray(cnt, dtype=float), 0.0)
        ene_arr = np.maximum(np.asarray(ene, dtype=float), 0.0)
        pos = cnt_arr > 0.0
        if not pos.any():
            continue
        raw_hit = ene_arr[pos] / cnt_arr[pos]
        med_hit = float(np.median(raw_hit))
        if med_hit <= 0.0 and float(ene_arr.sum()) <= 0.0:
            continue
        nz_hit = raw_hit[raw_hit > 0.0]
        cap_med = float(np.median(nz_hit)) if nz_hit.size > 0 else 0.0
        if cap_med > 0.0:
            ene_eff = np.minimum(ene_arr, (_ROUTED_ENERGY_MAX_MEDIAN_MULT * cap_med) * cnt_arr)
        else:
            ene_eff = ene_arr
        hit_sm = (ene_eff + _ROUTED_ENERGY_SHRINK_HITS * med_hit) / (cnt_arr + _ROUTED_ENERGY_SHRINK_HITS)
        l2_sm = float(np.linalg.norm(hit_sm))
        if l2_sm <= 1e-30:
            continue
        dom_ehit.append(hit_sm / l2_sm)
    if not dom_ehit:
        return None

    e_hit = _combine_domain_vectors(dom_ehit, combine=combine, max_weight=max_weight)
    return e_hit.tolist()


def _evaluate_per_expert_option(
    u: AllocUnit,
    layer_width: str,
    n_experts: int,
    topk: int,
    route_counts: dict[str, dict[int, list[float]]],
    *,
    expert_err_vec: list[float] | None = None,
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None = None,
    routed_energy_weight: list[float] | None = None,
    unit_damage_curve: dict[str, float] | None = None,
    prefer_speed: bool = False,
    allow_lowbit: bool = True,
    combine: str = "max",
    max_weight: float = 0.7,
    beta: float = 0.5,
    usage_res: tuple[list[float], list[float]] | None = None,
    allowed_widths: tuple[str, ...] | None = None,
) -> dict | None:
    """Solve & price a per-expert MoE option at mean width ``layer_width``.

    Uses:
      - Smooth Dirichlet-smoothed L2-balanced multi-domain ``u_norm`` (default ``combine='max'``)
      - Square-root dampened (``beta=0.5``) per-hit routed output-perturbation energy ``e_hit`` when present
        (falling back cleanly to legacy ``expert_err_vec`` on older sensitivity tables lacking ``routed_energy``)
      - Role-specific FITQ MSE curves from ``codes_fitq10.json`` (``experts_gate_up`` / ``experts_down``)
      - ``pe.solve_capped(..., max_codes=3 if prefer_speed else 4)``
      - Unclamped width window ``[floor_bits, 6.0]`` where ``floor_bits = 2.0`` under
        ``allow_lowbit=True`` and ``3.0`` under ``allow_lowbit=False`` (Dirichlet smoothing +
        ``beta=0.5`` dampen cold-expert variance without disabling splits on ``2.5``/``3.0`` layers)
      - Exact byte-budget conservation (``sum_e WIDTH_BITS[w_e] == target_mean * n_experts``)
      - ``pe.w_equiv`` + ``pe.d_at`` effective per-expert damage and routing-weighted serving reads.
    """
    import numpy as np
    from fitq.budget.tools import perexpert as pe

    if n_experts <= 1 or layer_width == "8":
        return None
    target_mean = _width_bits(layer_width)

    if usage_res is None:
        usage_res = _compute_per_expert_usage_and_shares(
            u.layer, n_experts, route_counts, combine=combine, max_weight=max_weight,
        )
    if usage_res is None:
        return None
    u_norm_list, p_true_list = usage_res
    u_norm = np.asarray(u_norm_list, dtype=float)
    p_true = np.asarray(p_true_list, dtype=float)

    kind = "down" if u.uid.endswith(".down") else "gate_up"
    e_hit_list = routed_energy_weight
    if e_hit_list is None and routed_energy is not None:
        e_hit_list = _compute_per_expert_routed_energy_weight(
            u.layer,
            kind,
            n_experts,
            route_counts,
            routed_energy,
            combine=combine,
            max_weight=max_weight,
        )

    weights_e = np.maximum(u_norm, 1e-6) ** float(beta)
    if e_hit_list is not None and len(e_hit_list) == n_experts:
        eh = np.asarray(e_hit_list, dtype=float)
        eh_mean = float(eh.mean())
        if eh_mean > 1e-12:
            weights_e = ((np.maximum(eh, 1e-12) / eh_mean) ** float(beta)) * weights_e
            weights_e = weights_e / max(1e-12, float(weights_e.mean()))
    elif expert_err_vec is not None and len(expert_err_vec) == n_experts:
        ee = np.asarray(expert_err_vec, dtype=float)
        ee_mean = float(ee.mean())
        if ee_mean > 1e-12:
            weights_e = weights_e * ((np.maximum(ee, 1e-12) / ee_mean) ** float(beta))
            weights_e = weights_e / max(1e-12, float(weights_e.mean()))

    # Unclamped per-expert width window: Dirichlet smoothing + beta=0.5 protect cold experts;
    # allow_lowbit=False still strictly enforces the 3.0 bpw (t3) floor.
    floor_bits = 2.0 if allow_lowbit else 3.0
    min_bits = floor_bits
    max_bits = 6.0
    cands = [
        w for w in _PEREXPERT_CAND_WIDTHS
        if min_bits - 1e-9 <= WIDTH_BITS[w] <= max_bits + 1e-9
    ]
    if allowed_widths:
        cands = [w for w in cands if w in allowed_widths]
    if (
        len(cands) <= 1
        or target_mean <= WIDTH_BITS[cands[0]] + 1e-9
        or target_mean >= WIDTH_BITS[cands[-1]] - 1e-9
    ):
        return None

    role_mse_map = _load_expert_role_mses().get(kind, WIDTH_MSE)
    ws = np.array([WIDTH_BITS[w] for w in cands], dtype=float)
    mses = np.array([role_mse_map.get(w, WIDTH_MSE[w]) for w in cands], dtype=float)
    errs = weights_e[:, None] * mses[None, :]
    budget = target_mean * float(n_experts) + 1e-9
    max_codes = 3 if prefer_speed else 4
    idx = pe.solve_capped(errs, ws, budget, max_codes=max_codes)
    pe_widths = [cands[int(i)] for i in idx]

    # Strict byte-budget conservation: mean width must match target_mean exactly (+0 B delta).
    actual_sum_bits = sum(WIDTH_BITS[w_e] for w_e in pe_widths)
    if abs(actual_sum_bits - target_mean * float(n_experts)) > 1e-6:
        return None

    # Effective uniform-equivalent width w_equiv & per-expert damage via perexpert.py math
    rows_arr = np.arange(n_experts)
    Sx = float(errs[rows_arr, idx].sum())
    Su = errs.sum(axis=0)
    w_eq = pe.w_equiv(max(Sx, 1e-30), np.maximum(Su, 1e-30), ws) if Sx > 0 else target_mean
    w_eq = max(target_mean, float(w_eq))

    eff_damage: float | None = None
    if unit_damage_curve:
        d_row = {_TO_SOLVE_W[wk]: float(val) for wk, val in unit_damage_curve.items() if wk in _TO_SOLVE_W and val > 0.0}
        if d_row:
            d_uni = float(unit_damage_curve.get(layer_width, 0.0))
            if d_uni <= 0.0:
                d_uni = pe.d_at(d_row, target_mean, above=True)
            d_pe = pe.d_at(d_row, w_eq, above=True)
            eff_damage = min(d_uni, d_pe) if d_uni > 0.0 else d_pe

    # True routing-weighted serving reads: sum_e (1 - (1 - f_e)^N) * b_e / N
    per_exp_numel = u.numel // n_experts
    per_exp_scale = float(u.scale_bytes) / float(n_experts)
    r1 = 0.0
    r8 = 0.0
    eff_topk = float(max(1, topk)) if topk > 0 else 1.0
    for e_i, w_e in enumerate(pe_widths):
        f_e = min(1.0, eff_topk * float(p_true[e_i]))
        b_e = (per_exp_numel * (WIDTH_BITS[w_e] / 8.0) + per_exp_scale) * float(u.passes)
        r1 += (1.0 - (1.0 - f_e) ** 1) * b_e
        r8 += (1.0 - (1.0 - f_e) ** 8) * b_e / 8.0

    return {
        "widths": pe_widths,
        "w_equiv": w_eq,
        "damage": eff_damage,
        "read_1u": r1,
        "read_8u": r8,
    }


def _active_read_bytes(
    u: AllocUnit,
    width: str,
    users: int,
    topk: int,
    n_experts: int,
    p_true: list[float] | None = None,
) -> float:
    """Hardware-neutral active bytes read per generated token at ``users`` concurrent users."""
    if u.is_expert and n_experts > 0 and topk > 0:
        if p_true is not None and len(p_true) == n_experts:
            eff_topk = float(max(1, topk))
            b_e = (u.storage_bytes(width) / float(n_experts)) * float(u.passes)
            return sum(
                (1.0 - (1.0 - min(1.0, eff_topk * float(p_e))) ** users) * b_e / float(users)
                for p_e in p_true
            )
        b = u.storage_bytes(width) * float(u.passes)
        p = 1.0 - (1.0 - min(1.0, topk / float(n_experts))) ** users
        return p * b / float(users)
    b = u.storage_bytes(width) * float(u.passes)
    return b / float(users)


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _allowed_for_unit(
    u: AllocUnit,
    is_moe: bool,
    prefer_speed: bool,
    cap_level: int,
    *,
    n_layers: int = 1,
    alloc: str = "fast",
    floor_relax: int = 0,
    end_floor_relax: int = 0,
    role_widths: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...]:
    """Delegate allowed Option-2 widths to canonical ``fitq.budget.rules.allowed_widths_for_unit``."""
    return rules.allowed_widths_for_unit(
        u.role,
        u.layer,
        n_layers,
        is_moe=is_moe,
        prefer_speed=prefer_speed,
        alloc=alloc,
        cap_level=cap_level,
        floor_relax=floor_relax,
        end_floor_relax=end_floor_relax,
        role_widths=role_widths,
    )


def generate(
    model_dir: Path, *, bpw: float | None = None, target_gb: float | None = None,
    vram_gib: float | None = None, uniform_bits: int | float | None = None, cards: int = 1,
    context_tokens: int = 4096, users: int = 1, kv_dtype: str = "bf16", reserve_gib: float = 2.0,
    drafter: str | float | None = "none", include_vision_vram: bool = False, vision: str = "int8",
    mtp: str = "keep", embedding: str = rules.EMBEDDING_DEFAULT, table: str = rules.TABLE_DEFAULT,
    prefer_speed: bool = False,
    tp_safe: int | None = None, alloc: str = "fast", sensitivity_dir: Path | str | None = None,
    model_settings: str | None = None, quality: str = "max", per_expert: bool | None = None,
    per_expert_beta: float = 0.5, per_expert_max_weight: float = 0.7,
    per_expert_combine: str = "max", allow_lowbit: bool = True,
    role_widths: dict[str, tuple[str, ...]] | list[str] | None = None,
) -> dict:
    """Generate a deterministic FITQ 1.0 Option-2 mixed-width (or uniform-bits) map + full memory/VRAM plan from headers only."""
    try:
        eff_role_widths = rules.parse_role_widths(role_widths)
    except ValueError as e:
        raise AutoMapError(str(e)) from None
    if sum(x is not None for x in (bpw, target_gb, vram_gib, uniform_bits)) != 1:
        raise AutoMapError("give exactly one of bpw, target_gb, vram_gib, or uniform_bits")
    for flag, val, valid in (("--vision", vision, VALID_VISION), ("--mtp", mtp, VALID_MTP),
                             ("--embedding", embedding, VALID_EMBEDDING), ("--table", table, VALID_TABLE),
                             ("--alloc", alloc, VALID_ALLOC)):
        if val not in valid:
            raise AutoMapError(f"{flag} {val!r}: expected one of {valid}")
    if cards < 1:
        raise AutoMapError(f"--cards {cards}: must be >= 1")

    eff_tp_safe = validate_tp_safe(tp_safe if tp_safe is not None else cards)
    norm_uniform_bits: int | float | None = parse_bits(uniform_bits) if uniform_bits is not None else None
    if bpw is not None and (isinstance(bpw, bool) or not math.isfinite(float(bpw)) or not (2.0 <= float(bpw) <= 8.0)):
        raise AutoMapError(f"--bpw {bpw}: must be a finite number in [2.0, 8.0]")
    for flag, val in (("--target-gb", target_gb), ("--vram", vram_gib)):
        if val is not None and (isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0):
            raise AutoMapError(f"{flag} {val}: must be a finite positive number")

    info = inspect_model(Path(model_dir), model_settings=model_settings)
    trunk_units, lm_head_unit = list(info["units"]), info["lm_head_unit"]
    is_moe, n_layers, topk, n_experts = info["is_moe"], info["n_layers"], info["topk"], info["n_experts"]
    total_params, mapped_params, role_params = info["total_params"], info["mapped_params"], info.get("role_params") or {}

    enforce_prefer_speed_moe(prefer_speed, is_moe, error_cls=AutoMapError)

    sens_curves: dict[str, dict[str, float]] | None = None
    alloc_source = "uniform_bits" if norm_uniform_bits is not None else ALLOCATION_SOURCE_FAST
    head_in_solver = False
    if norm_uniform_bits is None and alloc == "sensitivity":
        if sensitivity_dir is None:
            raise AutoMapError("--alloc sensitivity requires --sensitivity DIR (path to measured KL damage tables)")
        sens_curves = _load_sensitivity_costs(Path(sensitivity_dir), trunk_units, head_unit=lm_head_unit, st=info.get("settings"))
        alloc_source = ALLOCATION_SOURCE_SENS
        head_in_solver = bool(
            lm_head_unit is not None and lm_head_unit.uid in sens_curves and bpw is None
            and lm_head_unit.out_rows % 16 == 0 and lm_head_unit.in_dim % 16 == 0
        )
    route_counts = _load_route_counts(sensitivity_dir) if sensitivity_dir is not None else None
    routed_energy = _load_routed_energy(sensitivity_dir) if sensitivity_dir is not None else None
    expert_errors = _load_expert_errors(sensitivity_dir, trunk_units, st=info.get("settings")) if sensitivity_dir is not None else {}

    if per_expert is True and not is_moe:
        raise AutoMapError("--per-expert is only supported on MoE models")
    if per_expert is True and not route_counts:
        raise AutoMapError("--per-expert requires per-domain expert route_counts in --sensitivity DIR")
    use_per_expert = bool(
        is_moe
        and norm_uniform_bits is None
        and route_counts
        and (per_expert is True or (per_expert is None and (alloc == "sensitivity" or quality == "max")))
    )

    # M4: Under --bpw mode, keep lm_head outside the trunk byte budget so head savings never distort trunk bpw!
    # Under --target-gb / --vram, lm_head competes directly inside the DP so head savings spill into trunk.
    head_in_dp = bool(head_in_solver and lm_head_unit is not None and bpw is None)
    pinned_head_w: str | None = None
    if "lm_head" in eff_role_widths and not head_in_dp:
        if lm_head_unit is None:
            raise AutoMapError("--role-widths lm_head=... requested, but model has no lm_head allocation unit")
        lm_ws = eff_role_widths["lm_head"]
        if len(lm_ws) != 1:
            raise AutoMapError(
                "--role-widths lm_head with multiple choices requires --target-gb or --vram with --quality max/--sensitivity; "
                f"pass a single width (e.g. lm_head=t6 or lm_head=8) to pin lm_head explicitly (got {','.join(lm_ws)})"
            )
        pinned_head_w = lm_ws[0]
        if pinned_head_w != "8" and (lm_head_unit.out_rows % 16 != 0 or lm_head_unit.in_dim % 16 != 0):
            raise AutoMapError(
                f"--role-widths lm_head={pinned_head_w}: lm_head shape ({lm_head_unit.out_rows}, {lm_head_unit.in_dim}) "
                "is not 16-aligned for packed storage"
            )
    solve_units: list[AllocUnit] = list(trunk_units) + ([lm_head_unit] if head_in_dp else [])
    all_priced_units: list[AllocUnit] = list(trunk_units) + ([lm_head_unit] if (head_in_solver and lm_head_unit is not None) else [])

    emb_bytes_map = info.get("embed_bytes_by_mode") or {}
    emb_default_bytes = float(emb_bytes_map.get(rules.EMBEDDING_DEFAULT, 0.0))
    emb_selected_bytes = float(emb_bytes_map.get(embedding, emb_default_bytes))
    emb_delta_bytes = emb_selected_bytes - emb_default_bytes
    fixed_text_non_head: float = info["fixed_text_non_head_bytes"] + emb_delta_bytes
    lm_head_plain8_bytes: float = info["lm_head_bytes_plain8"]
    lm_head_fixed_bytes: float = (
        lm_head_unit.storage_bytes(pinned_head_w)
        if (pinned_head_w is not None and lm_head_unit is not None)
        else lm_head_plain8_bytes
    )
    fixed_text_bytes: float = fixed_text_non_head if head_in_dp else (fixed_text_non_head + lm_head_fixed_bytes)
    replicated_text_bytes: float = info["replicated_text_vram_bytes"] + emb_delta_bytes
    tbl_bytes_map = info.get("table_bytes_by_mode")
    if tbl_bytes_map is not None:
        host_table_bytes: float = float(info.get("host_table_const_bytes", 0.0)) + float(tbl_bytes_map[table])
    else:
        host_table_bytes = info["host_table_bytes"]
    vis_disk_bytes: float = info["vision_bytes_by_mode"][vision]
    vis_vram_map = info.get("vision_vram_bytes_by_mode") or info["vision_bytes_by_mode"]
    vis_vram_bytes: float = 0.0 if vision == "omit" else vis_vram_map[vision]
    mtp_bytes: float = info["mtp_bytes_by_mode"][mtp]
    fixed_disk_bytes = fixed_text_bytes + host_table_bytes + vis_disk_bytes + mtp_bytes

    dropped_params = (
        (role_params.get("vision", 0) if vision == "omit" else 0)
        + (role_params.get("mtp", 0) if mtp == "omit" else 0)
    )
    kept_total_params = max(
        1,
        total_params - dropped_params + (lm_head_unit.numel if info["tied_embeddings"] and lm_head_unit is not None else 0),
    )

    def _hard_min_w(u: AllocUnit) -> str:
        if u.role in rules.PLAIN8_PINNED_ROLES:
            return "8"
        if u.role in eff_role_widths:
            return eff_role_widths[u.role][0]
        if u.role == "lm_head":
            return "t6" if head_in_solver else "8"
        return "2"

    def _hard_max_w(u: AllocUnit) -> str:
        if u.role in rules.PLAIN8_PINNED_ROLES:
            return "8"
        if u.role in eff_role_widths:
            return eff_role_widths[u.role][-1]
        return "8"

    min_solve_storage = sum(u.storage_bytes(_hard_min_w(u)) for u in solve_units)
    max_solve_storage = sum(u.storage_bytes(_hard_max_w(u)) for u in solve_units)
    trunk_scale_total = sum(u.scale_bytes for u in trunk_units)

    end_floor_relax = 0
    floor_relax = 0
    # H5: Removed redundant always_read_scale=0.78 hack; normalized speed_weight at target_bpw operating point!
    speed_weight = 0.15 if (is_moe and prefer_speed) else 0.0
    matched_units_count = 0
    unmatched_units: list[str] = []
    warnings: list[str] = []
    pe_cache: dict[tuple[str, str], dict | None] = {}

    usage_by_layer: dict[int, tuple[list[float], list[float]]] = {}
    p_true_by_layer: dict[int, list[float]] = {}
    if route_counts is not None and n_experts > 1:
        for u in solve_units:
            if u.is_expert and u.layer not in usage_by_layer:
                usage_res = _compute_per_expert_usage_and_shares(
                    u.layer, n_experts, route_counts, combine=per_expert_combine, max_weight=per_expert_max_weight
                )
                if usage_res is not None:
                    usage_by_layer[u.layer] = usage_res
                    p_true_by_layer[u.layer] = usage_res[1]

    if norm_uniform_bits is not None:
        u_w = _BITS_TO_WIDTH_STR[float(norm_uniform_bits)]
        target_bpw = float(norm_uniform_bits)
        target_gb_val = None
        allowed = {u.uid: (("8",) if u.role in rules.PLAIN8_PINNED_ROLES else (u_w,)) for u in solve_units}
        pos = {u.uid: 0 for u in solve_units}
        cur_bytes = sum(u.storage_bytes(allowed[u.uid][0]) for u in solve_units)

        def raw_q(u: AllocUnit, w: str) -> float:
            return u.importance * (float(u.numel) ** 0.35) * WIDTH_MSE[w]

        solver_name = "uniform_bits"
    else:
        def _allowed_for_unit_bound(
            u: AllocUnit, is_moe_b: bool, prefer_speed_b: bool, cap_level_b: int = 0, *,
            n_layers: int = 1, alloc: str = "fast", floor_relax: int = 0, end_floor_relax: int = 0,
        ) -> tuple[str, ...]:
            return _allowed_for_unit(
                u, is_moe_b, prefer_speed_b, cap_level_b,
                n_layers=n_layers, alloc=alloc, floor_relax=floor_relax,
                end_floor_relax=end_floor_relax, role_widths=eff_role_widths,
            )

        solver_name = "dp_knapsack"
        budget_res = resolve_targeting_budget(
            info=info, solve_units=solve_units, bpw=bpw, target_gb=target_gb, vram_gib=vram_gib,
            cards=cards, context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
            reserve_gib=reserve_gib, drafter=drafter, include_vision_vram=include_vision_vram,
            is_moe=is_moe, n_layers=n_layers, prefer_speed=prefer_speed, alloc=alloc,
            allow_lowbit=allow_lowbit, mapped_params=mapped_params, kept_total_params=kept_total_params,
            trunk_scale_total=trunk_scale_total, fixed_disk_bytes=fixed_disk_bytes,
            fixed_text_bytes=fixed_text_bytes, replicated_text_bytes=replicated_text_bytes,
            vis_disk_bytes=vis_disk_bytes, vis_vram_bytes=vis_vram_bytes,
            min_solve_storage=min_solve_storage, max_solve_storage=max_solve_storage,
            lm_head_plain8_bytes=lm_head_fixed_bytes, head_in_dp=head_in_dp,
            allowed_fn=_allowed_for_unit_bound, error_cls=AutoMapError,
        )
        target_bpw, target_solve_bytes = budget_res["target_bpw"], budget_res["target_solve_bytes"]
        strict_cap, target_gb_val = budget_res["strict_cap"], budget_res["target_gb_val"]
        allowed, cap_level = budget_res["allowed"], budget_res["cap_level"]
        floor_relax, end_floor_relax = budget_res["floor_relax"], budget_res["end_floor_relax"]

        def proxy_q(u: AllocUnit, w: str) -> float:
            return u.importance * (float(u.numel) ** 0.35) * WIDTH_MSE[w]

        sens_calib_scale = 1.0
        if sens_curves is not None:
            ratios: list[float] = []
            for u in all_priced_units:
                u_al = allowed.get(u.uid) or _allowed_for_unit_bound(
                    u, is_moe, prefer_speed, cap_level,
                    n_layers=n_layers, alloc=alloc, floor_relax=floor_relax, end_floor_relax=end_floor_relax,
                )
                if u.uid in sens_curves:
                    matched_units_count += 1
                    for w in u_al:
                        pq, kv = proxy_q(u, w), sens_curves[u.uid][w]
                        if pq > 0.0 and kv > 0.0:
                            ratios.append(kv / pq)
                elif len(u_al) > 1:
                    unmatched_units.append(u.uid)
            if ratios:
                sens_calib_scale = _median(ratios)
            if unmatched_units:
                msg = (
                    f"sensitivity allocator: {len(unmatched_units)} unit(s) unmatched in sensitivity table "
                    f"(calibrated to median KL scale {sens_calib_scale:.3e}): {', '.join(unmatched_units[:5])}"
                )
                warnings.append(msg)
                print(f"[fitq automap] WARNING: {msg}", file=sys.stderr)

        def base_q(u: AllocUnit, w: str) -> float:
            if sens_curves is not None:
                return sens_curves[u.uid][w] if u.uid in sens_curves else sens_calib_scale * proxy_q(u, w)
            return proxy_q(u, w)

        eff_pe_allow_lowbit = bool(
            allow_lowbit or any(_width_bits(w) < 3.0 - 1e-9 for u in solve_units if u.is_expert for w in allowed[u.uid])
        )
        if use_per_expert and route_counts is not None and n_experts > 1:
            for u in solve_units:
                if not u.is_expert:
                    continue
                u_curve = {w: base_q(u, w) for w in WIDTH_ORDER}
                err_vec = expert_errors.get(u.uid)
                u_res = usage_by_layer.get(u.layer)
                kind_u = "down" if u.uid.endswith(".down") else "gate_up"
                re_w = (
                    _compute_per_expert_routed_energy_weight(
                        u.layer, kind_u, n_experts, route_counts, routed_energy,
                        combine=per_expert_combine, max_weight=per_expert_max_weight,
                    )
                    if routed_energy is not None
                    else None
                )
                base_al = list(allowed[u.uid])
                lo_b, hi_b = _width_bits(base_al[0]), _width_bits(base_al[-1])

                def _eval_pe(w_arg: str):
                    return _evaluate_per_expert_option(
                        u, w_arg, n_experts, topk, route_counts,
                        expert_err_vec=err_vec, routed_energy_weight=re_w, unit_damage_curve=u_curve,
                        prefer_speed=prefer_speed, allow_lowbit=eff_pe_allow_lowbit,
                        combine=per_expert_combine, max_weight=per_expert_max_weight,
                        beta=per_expert_beta, usage_res=u_res,
                        allowed_widths=eff_role_widths.get("experts"),
                    )

                for w in base_al:
                    if w != "8":
                        pe_cache[(u.uid, w)] = _eval_pe(w)
                if u.numel % n_experts == 0:
                    extra_frac: list[str] = []
                    for fm in _PE_FRAC_MEAN_WIDTHS:
                        fb = float(fm)
                        if not (lo_b + 1e-9 < fb < hi_b - 1e-9):
                            continue
                        if abs(2.0 * fb * n_experts - round(2.0 * fb * n_experts)) > 1e-9:
                            continue
                        pe_f = _eval_pe(fm)
                        if pe_f is not None and pe_f.get("damage") is not None and len(set(pe_f["widths"])) > 1:
                            pe_cache[(u.uid, fm)] = pe_f
                            extra_frac.append(fm)
                    if extra_frac:
                        allowed[u.uid] = tuple(sorted(base_al + extra_frac, key=_width_bits))

        def raw_q(u: AllocUnit, w: str) -> float:
            pe_opt = pe_cache.get((u.uid, w))
            return float(pe_opt["damage"]) if (pe_opt is not None and pe_opt.get("damage") is not None) else base_q(u, w)

        def _unit_read(u: AllocUnit, w: str, n_u: int) -> float:
            pe_opt = pe_cache.get((u.uid, w))
            if pe_opt is not None:
                return float(pe_opt["read_1u" if n_u == 1 else "read_8u"])
            return _active_read_bytes(u, w, n_u, topk, n_experts, p_true=p_true_by_layer.get(u.layer))

        op_w = {u.uid: min(allowed[u.uid], key=lambda w: abs(_width_bits(w) - target_bpw)) for u in solve_units}
        s_q = sum(raw_q(u, op_w[u.uid]) for u in solve_units) or 1.0
        s_r1 = sum(_unit_read(u, op_w[u.uid], 1) for u in solve_units) or 1.0
        s_r8 = sum(_unit_read(u, op_w[u.uid], 8) for u in solve_units) or 1.0

        def cost(u: AllocUnit, w: str) -> float:
            qn = raw_q(u, w) / s_q
            if speed_weight <= 0.0:
                return qn
            rn = 0.5 * (_unit_read(u, w, 1) / s_r1) + 0.5 * (_unit_read(u, w, 8) / s_r8)
            return (1.0 - speed_weight) * qn + speed_weight * rn

        pos, cur_bytes = _solve_exact_dp_with_polish(
            solve_units, allowed, cost, target_solve_bytes, strict_cap=strict_cap
        )

    groups: dict[str, str] = {}
    code_params: Counter[str] = Counter()
    role_widths: dict[str, Counter[str]] = {}
    mapped_payload = actual_solve_bytes = read_1u = read_8u = total_damage = 0.0
    lowbit_params = 0
    head_default_kind = rules.HEAD_FAST_DEFAULT if info.get("lm_head_16_aligned", True) else "int8row"
    head_width = head_default_kind
    per_expert_applied = False

    for u in solve_units:
        w = allowed[u.uid][pos[u.uid]]
        total_damage += raw_q(u, w)
        if u.role == "lm_head":
            cname = WIDTH_CODE[w]
            head_width = cname
            role_widths.setdefault(u.role, Counter())[cname] += 1
            read_1u += _active_read_bytes(u, w, 1, topk, n_experts)
            read_8u += _active_read_bytes(u, w, 8, topk, n_experts)
            actual_solve_bytes += u.storage_bytes(w)
            continue

        pe_opt = pe_cache.get((u.uid, w)) if (use_per_expert and u.is_expert) else None
        pe_widths = pe_opt["widths"] if pe_opt is not None else None

        if pe_widths is not None and len(set(pe_widths)) > 1:
            per_expert_applied = True
            per_exp_numel = u.numel // n_experts
            base_k, kind_suf = u.keys[0].rsplit(".", 1)
            unit_payload = 0.0
            for e_idx, w_e in enumerate(pe_widths):
                groups[f"{base_k}.{e_idx}.{kind_suf}"] = w_e
                cn_e = WIDTH_CODE[w_e]
                role_widths.setdefault(u.role, Counter())[cn_e] += 1
                code_params[cn_e] += per_exp_numel
                unit_payload += per_exp_numel * (WIDTH_BITS[w_e] / 8.0)
                if WIDTH_BITS[w_e] < 3.0:
                    lowbit_params += per_exp_numel
            mapped_payload += unit_payload
            unit_storage = unit_payload + u.scale_bytes
            actual_solve_bytes += unit_storage
            # H4: True routing-weighted serving reads (hot experts are wider -> read_1u > uniform!)
            read_1u += float(pe_opt["read_1u"])
            read_8u += float(pe_opt["read_8u"])
        else:
            cname = WIDTH_CODE[w]
            role_widths.setdefault(u.role, Counter())[cname] += 1
            read_1u += _active_read_bytes(u, w, 1, topk, n_experts, p_true=p_true_by_layer.get(u.layer))
            read_8u += _active_read_bytes(u, w, 8, topk, n_experts, p_true=p_true_by_layer.get(u.layer))
            code_params[cname] += u.numel
            mapped_payload += u.payload_bytes(w)
            actual_solve_bytes += u.storage_bytes(w)
            if WIDTH_BITS[w] < 3.0:
                lowbit_params += u.numel
            for k in u.keys:
                groups[k] = w

    cur_bytes = actual_solve_bytes

    # Account for default or explicitly pinned lm_head when not inside solve_units (fast/unmeasured or --bpw mode)
    if not head_in_dp:
        if pinned_head_w is not None and lm_head_unit is not None:
            cname_h = WIDTH_CODE[pinned_head_w]
            head_width = cname_h
            read_1u += _active_read_bytes(lm_head_unit, pinned_head_w, 1, topk, n_experts)
            read_8u += _active_read_bytes(lm_head_unit, pinned_head_w, 8, topk, n_experts)
            role_widths.setdefault("lm_head", Counter())[cname_h] += 1
        elif lm_head_plain8_bytes > 0.0:
            read_1u += lm_head_plain8_bytes
            read_8u += lm_head_plain8_bytes / 8.0
            role_widths.setdefault("lm_head", Counter())[head_default_kind] += 1

    text_weights_bytes = fixed_text_bytes + cur_bytes
    predicted_disk_bytes = fixed_disk_bytes + cur_bytes
    predicted_trunk_bpw = (mapped_payload * 8.0) / float(mapped_params)
    predicted_total_bpw = (predicted_disk_bytes * 8.0) / float(kept_total_params)

    serving_vram = mem.estimate_serving_vram(
        text_weights_bytes=text_weights_bytes, replicated_text_weights_bytes=replicated_text_bytes,
        vision_bytes=vis_disk_bytes, vision_vram_bytes=vis_vram_bytes, include_vision_vram=include_vision_vram,
        kv_spec=info["kv_spec"], context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
        cards=cards, vram_per_card_gib=vram_gib, reserve_gib=reserve_gib, drafter=drafter, hidden_size=info["hidden_size"],
    )

    st_obj = info.get("settings")
    rec_cfg = st_obj.recipe if (st_obj is not None and hasattr(st_obj, "recipe") and isinstance(st_obj.recipe, dict)) else {}
    rot_in_max_cfg, rot_out_max_cfg = rec_cfg.get("rot_in_max"), rec_cfg.get("rot_out_max", 128)
    native_tp = native_tp_compatibility(
        [(k, tp_safe_block(k, tp_div=eff_tp_safe, max_block=rot_in_max_cfg)) for k in info["col_sharded_dims"]],
        row_sharded=[(n_out, tp_safe_block(n_out, tp_div=eff_tp_safe, max_block=rot_out_max_cfg)) for n_out in info.get("row_sharded_dims", [])],
    )

    conv_est = mem.estimate_conversion_resources(
        n_layers=info["n_layers"], hidden_size=info["hidden_size"], max_layer_params=info["max_layer_params"],
        max_linear_dim=info["max_linear_dim"], is_moe=is_moe, quality=quality, total_params=total_params,
        n_apps=info.get("n_apps"), hc_mult=int(info.get("hc_mult") or 1), carry_mult=info.get("carry_mult"),
        has_history=bool(info.get("has_history", False)),
    )

    code_shares = {
        c: round(n / float(mapped_params), 4)
        for c, n in sorted(code_params.items(), key=lambda kv: -kv[1])
    }
    role_summary = {r: dict(sorted(cnt.items())) for r, cnt in sorted(role_widths.items())}

    needs_lowbit = bool(lowbit_params > LOWBIT_GATE_WEIGHTS)
    loop_passes = info.get("loop_passes") or {}

    width_map = {"format": WIDTHMAP_FORMAT, "allocation_source": alloc_source, "groups": dict(sorted(groups.items()))}
    summary = {
        "allocation_source": alloc_source, "solver": solver_name, "alloc": alloc,
        "prefer_speed": bool(prefer_speed), "speed_weight": speed_weight, "per_expert": per_expert_applied,
        "is_moe": is_moe, "n_layers": info["n_layers"],
        "loop_passes": {str(k): v for k, v in sorted(loop_passes.items())},
        "group_count": len(groups), "unit_count": len(trunk_units),
        "mapped_params": mapped_params, "total_params": total_params,
        "lowbit_params": lowbit_params, "needs_lowbit": needs_lowbit, "head_width": head_width,
        "tied_embeddings": info["tied_embeddings"], "has_table": info["has_table"],
        "table_mode": table if info["has_table"] else None,
        "end_floor_relax": end_floor_relax, "floor_relax": floor_relax,
        "target_bpw": round(target_bpw, 4), "target_gb": target_gb_val, "target_vram_gib": vram_gib,
        "predicted_bpw": round(predicted_trunk_bpw, 4), "predicted_total_bpw": round(predicted_total_bpw, 4),
        "predicted_gb": round(predicted_disk_bytes / float(mem.GB), 4),
        "disk_gb": round(predicted_disk_bytes / float(mem.GB), 4),
        "text_gpu_vram_gib": round(text_weights_bytes / float(mem.GIB), 4),
        "replicated_text_vram_gib": round(replicated_text_bytes / float(mem.GIB), 4),
        "vision_mode": vision, "vision_disk_gb": round(vis_disk_bytes / float(mem.GB), 4),
        "vision_vram_gib": round(vis_vram_bytes / float(mem.GIB), 4) if include_vision_vram else 0.0,
        "has_vision": info["has_vision"], "mtp_mode": mtp,
        "mtp_disk_gb": round(mtp_bytes / float(mem.GB), 4), "has_mtp": info["has_mtp"],
        "embedding_mode": embedding, "embedding_disk_gb": round(emb_selected_bytes / float(mem.GB), 4),
        "host_table_gb": round(host_table_bytes / float(mem.GB), 4),
        "active_read_gb_1u": round(read_1u / float(mem.GB), 6),
        "active_read_gb_8u": round(read_8u / float(mem.GB), 6),
        "predicted_damage_proxy": round(total_damage, 6),
        "code_shares": code_shares, "role_widths": role_summary,
        **({"role_width_constraints": {k: list(v) for k, v in sorted(eff_role_widths.items())}} if eff_role_widths else {}),
        "tp_safe": eff_tp_safe, "native_tp": native_tp,
        "serving_vram": serving_vram, "conversion_resources": conv_est,
        "sensitivity_matched_units": matched_units_count, "sensitivity_unmatched_units": len(unmatched_units),
        "warnings": warnings,
    }
    return {"width_map": width_map, "summary": summary}


def write_width_map(width_map: dict, path: Path) -> Path:
    """Write a ``qf-widthmap/1`` JSON document to ``path`` atomically."""
    p = Path(path)
    atomic_write_json(p, width_map, indent=1, sort_keys=True, trailing_newline=True)
    return p

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Single source of truth for FITQ disk size, tensor storage accounting, and conversion-time RAM/VRAM/disk sizing.

Key invariants:
  - Weight sizes are ALWAYS computed from tensor shapes and target FITQ storage kind/width
    (never assuming source checkpoint weights are 2-byte BF16 — works for FP8 / NVFP4 / MXFP8 sources).
  - ``int8row`` embeddings stay 1x compressed (1 byte/weight + 2 bytes/row fp16 scale).
  - On-disk size includes vision (when ``--vision int8|exact``) and MTP (when ``--mtp keep``);
    GPU weight size excludes host-side / vision tensors.
"""
from __future__ import annotations

import importlib.util
import math
import os
from collections.abc import Mapping
from pathlib import Path
import re
from typing import Any

GIB = 2 ** 30
MIB = 2 ** 20
GB = 10 ** 9

# Bytes per element for checkpoint source dtypes (used ONLY for exact/unquantized tensors).
SOURCE_DTYPE_BYTES: dict[str, float] = {
    "BF16": 2.0,
    "F16": 2.0,
    "F32": 4.0,
    "F64": 8.0,
    "I64": 8.0,
    "I32": 4.0,
    "I16": 2.0,
    "I8": 1.0,
    "U8": 1.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "F8_E8M0": 1.0,
    "E4M3": 1.0,
    "E5M2": 1.0,
    "E8M0": 1.0,
    "FP8": 1.0,
    "NVFP4": 0.5625,  # 4-bit payload + E4M3 scale per 16 elements
    "FP4": 0.5,
    "BOOL": 1.0,
}

_SIZE_RX = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(tib|tb|t|gib|gb|g|mib|mb|m|kib|kb|k|b)?\s*$", re.IGNORECASE)

_LINEAR_ATTN_CONFIG_KEYS: tuple[str, ...] = (
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
)
_SSM_CONFIG_KEYS: tuple[str, ...] = (
    "state_size",
    "ssm_state_size",
    "d_state",
    "mamba_d_inner",
    "ssm_d_inner",
)


# ---------------------------------------------------------------------------------------------------- parsers
def parse_size_bytes(raw: str | int | float, *, default_unit: str = "gib", binary_units: bool = False) -> int:
    """Parse a human size string (e.g. '24GB', '24GiB', '2.0GB', '512MiB', or bare number) to bytes."""
    if isinstance(raw, bool):
        raise ValueError(f"invalid size: {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
        unit = default_unit.lower()
    else:
        m = _SIZE_RX.match(str(raw))
        if not m:
            raise ValueError(f"invalid size {raw!r}: expected number with optional unit (GB, GiB, MB, MiB, TB, TiB)")
        val = float(m.group(1))
        unit = (m.group(2) or default_unit).lower()
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"size must be finite and >= 0, got {raw!r}")
    if binary_units:
        mult = {
            "b": 1.0,
            "k": 1024.0,
            "kb": 1024.0,
            "kib": 1024.0,
            "m": float(MIB),
            "mb": float(MIB),
            "mib": float(MIB),
            "g": float(GIB),
            "gb": float(GIB),
            "gib": float(GIB),
            "t": float(2 ** 40),
            "tb": float(2 ** 40),
            "tib": float(2 ** 40),
        }[unit]
    else:
        mult = {
            "b": 1.0,
            "k": 1e3,
            "kb": 1e3,
            "kib": 1024.0,
            "m": 1e6,
            "mb": 1e6,
            "mib": float(MIB),
            "g": float(GB),
            "gb": float(GB),
            "gib": float(GIB),
            "t": 1e12,
            "tb": 1e12,
            "tib": float(2 ** 40),
        }[unit]
    return int(round(val * mult))


def parse_gib(raw: str | int | float, *, default_unit: str = "gib") -> float:
    """Parse a human size string into GiB (2^30 bytes). Bare numbers default to ``default_unit``."""
    return parse_size_bytes(raw, default_unit=default_unit) / float(GIB)


# ---------------------------------------------------------------------------------------------------- tensor sizing
def sign_vector_bytes(n: int) -> int:
    """Exact little-endian uint32-word packed sign bitvector size (matches ``fitq.format.header._sign_bytes``)."""
    ni = int(n)
    return 4 * (-(-ni // 32)) if ni > 0 else 0


def tensor_storage_bytes(
    shape: list[int] | tuple[int, ...],
    kind: str,
    *,
    bits: float | None = None,
    dtype: str = "BF16",
    include_signs: bool = False,
    scale_bytes_per_row: int = 2,
    include_out_signs: bool = False,
) -> int:
    """Exact FITQ storage bytes computed strictly from tensor ``shape`` and target ``kind`` / ``bits``.

    Never assumes the source checkpoint is BF16 (so FP8 / NVFP4 / MXFP8 checkpoints size identically to BF16).
    """
    if not shape and (kind != "exact" or shape is None):
        return 0
    numel = math.prod(int(d) for d in shape)   # 1 for a scalar, which only ``exact`` can store
    if numel <= 0:
        return 0
    out_rows = (int(shape[0]) * int(shape[1])) if len(shape) == 3 else (int(shape[0]) if len(shape) >= 2 else 0)
    per_tensor_out_rows = int(shape[1]) if len(shape) == 3 else (int(shape[0]) if len(shape) >= 2 else 0)
    n_tensors = int(shape[0]) if len(shape) == 3 else (1 if len(shape) >= 2 else 0)
    in_cols = int(shape[-1]) if len(shape) >= 2 else 0
    s_bpr = int(scale_bytes_per_row)

    if kind == "int8row":
        return numel + out_rows * 2
    if kind == "packedrow":
        if not out_rows or bits is None or not math.isfinite(float(bits)) or float(bits) <= 0:
            raise ValueError(f"packedrow requires a matrix and positive bits, got {shape!r}, {bits!r}")
        # Each row has its own final 32-bit stream word and its own FP16 scale.
        # Unlike rotated linear weights, lookup rows never carry sign vectors.
        return out_rows * (4 * math.ceil(in_cols * float(bits) / 32) + 2)
    if kind == "plain8":
        base = numel + out_rows * s_bpr
        if include_out_signs and n_tensors > 0 and per_tensor_out_rows > 0:
            base += n_tensors * sign_vector_bytes(per_tensor_out_rows)
        if include_signs and in_cols > 0:
            base += sign_vector_bytes(in_cols)
        return base
    if kind == "packed":
        if bits is None or not math.isfinite(float(bits)) or float(bits) <= 0:
            raise ValueError(f"packed tensor requires positive bits, got {bits!r}")
        base = int(math.ceil(numel * (float(bits) / 8.0))) + out_rows * s_bpr
        if include_out_signs and n_tensors > 0 and per_tensor_out_rows > 0:
            base += n_tensors * sign_vector_bytes(per_tensor_out_rows)
        if include_signs and in_cols > 0:
            base += sign_vector_bytes(in_cols)
        return base
    if kind == "exact":
        return int(math.ceil(numel * SOURCE_DTYPE_BYTES.get(str(dtype).upper(), 2.0)))
    raise ValueError(f"unknown storage kind {kind!r}")


def is_vision_name(name: str, role: str | None = None) -> bool:
    if role == "vision":
        return True
    lo = name.lower()
    return (
        lo.startswith(("model.visual.", "visual.", "vision_tower.", "model.vision_tower.",
                       "model.vision_adapter.", "model.vision_projection.",
                       "multi_modal_projector.", "model.multi_modal_projector."))
        or ".visual." in lo
        or ".vision_tower." in lo
        or ".multi_modal_projector." in lo
    )


def is_mtp_name(name: str, role: str | None = None) -> bool:
    """True when a tensor belongs to an MTP / built-in drafter block."""
    role_lo = str(role or "").strip().lower()
    if role_lo in ("mtp", "mtp_experts", "mtp_fc", "drafter"):
        return True
    lo = str(name).lower()
    return (
        lo.startswith(("mtp.", "language_model.mtp.", "model.mtp.", "model.language_model.mtp."))
        or ".mtp." in lo
    )


_EXCLUDED_BPW_ROLES: frozenset[str] = frozenset({
    "head", "lm_head",
    "embedding", "embed",
    "vision",
    "mtp", "mtp_experts", "mtp_fc", "drafter",
    "table", "table_const",
    "norms", "norm", "router", "exact_misc", "mixer_inject", "mixer_final", "signs", "quant_meta",
})


def _is_excluded_bpw_tensor(name: str, role: str | None = None) -> bool:
    """True for tensors excluded from canonical text-decoder ``final_bpw``."""
    s = str(name)
    if s.startswith("__fitq_shard_pad"):
        return True
    role_lo = str(role or "").strip().lower()
    if role_lo in _EXCLUDED_BPW_ROLES:
        return True
    if is_vision_name(s, role) or is_mtp_name(s, role):
        return True
    lo = s.lower()
    if (
        "lm_head" in lo
        or lo in ("output.weight", "output", "head.weight", "head")
        or lo.endswith((".unembed.weight", ".unembed"))
    ):
        return True
    if (
        "embed_tokens" in lo
        or "word_embeddings" in lo
        or "tok_embeddings" in lo
        or lo in ("wte.weight", "wte")
        or lo.endswith((".wte.weight", ".embed.weight"))
    ):
        return True
    if ".ple_embedding." in lo or "ngram_embedding" in lo:
        return True
    if lo.endswith((".bias", ".s_row", ".scale", ".scales", ".signs")):
        return True
    return False


def _code_bits_for_key(code_key: str) -> float | None:
    """Return nominal codebook bits per weight for a FITQ 2.0 code key or ``plain8`` / ``8``."""
    if code_key in ("plain8", "8"):
        return 8.0
    from fitq.format.codes import CODES_20

    if code_key in CODES_20:
        return float(CODES_20[code_key]["bits"])
    return None


def _decoder_linear_code_key(name: str, entry: Mapping[str, Any]) -> str | None:
    """Return canonical code key if ``(name, entry)`` counts toward canonical text-decoder ``final_bpw``."""
    if not isinstance(entry, Mapping):
        return None
    kind = str(entry.get("kind") or "")
    if kind not in ("packed", "plain8", "packedrow"):
        return None
    role = entry.get("role")
    if _is_excluded_bpw_tensor(name, str(role) if role is not None else None):
        return None
    if kind == "plain8":
        return "plain8"
    from fitq.format.codes import CODES_20

    code = str(entry.get("code") or "")
    return code if code in CODES_20 else None


def is_decoder_linear_for_bpw(name: str, entry: Mapping[str, Any]) -> bool:
    """True iff a manifest tensor record is a quantized text-decoder linear included in canonical ``final_bpw``."""
    return _decoder_linear_code_key(name, entry) is not None


def compute_decoder_bpw(code_params: Mapping[str, int]) -> tuple[float, int]:
    """Compute canonical ``(raw_bpw, params_sum) = (sum(numel * code_bits) / sum(numel), sum(numel))``.

    Returns ``(0.0, 0)`` when ``params_sum == 0``.
    """
    bits_sum = 0.0
    params_sum = 0
    for code_key, raw_numel in code_params.items():
        numel = int(raw_numel)
        if numel <= 0:
            continue
        cb = _code_bits_for_key(str(code_key))
        if cb is None:
            continue
        bits_sum += cb * float(numel)
        params_sum += numel
    if params_sum <= 0:
        return 0.0, 0
    return bits_sum / float(params_sum), params_sum


def compute_manifest_decoder_bpw(tensors: Mapping[str, Mapping[str, Any]]) -> tuple[float | None, int]:
    """Compute canonical text-decoder ``(raw_bpw, params_sum)`` directly from a manifest ``tensors`` dict.

    Includes ONLY quantized text-decoder linear weights (``packed``, ``plain8``, or non-table/non-embed
    ``packedrow``) and explicitly excludes ``lm_head``, ``embed_tokens``, ``vision``, ``mtp``/drafter,
    host ``table``/``table_const``, norms, routers, biases, scales, signs, pad tensors, and exact weights.
    Returns ``(None, 0)`` when no quantized text-decoder linear weights are present.
    """
    code_params: dict[str, int] = {}
    for name, entry in tensors.items():
        code_key = _decoder_linear_code_key(name, entry)
        if code_key is None:
            continue
        shape = entry.get("shape")
        if not isinstance(shape, (list, tuple)) or not shape:
            continue
        try:
            numel = int(math.prod(int(d) for d in shape))
        except (TypeError, ValueError):
            continue
        if numel <= 0:
            continue
        code_params[code_key] = code_params.get(code_key, 0) + numel
    raw_bpw, params_sum = compute_decoder_bpw(code_params)
    if params_sum <= 0:
        return None, 0
    return raw_bpw, params_sum


def resolve_manifest_final_bpw(
    meta: Mapping[str, Any] | None,
    tensors: Mapping[str, Mapping[str, Any]] | None,
) -> float | None:
    """Resolve canonical rounded ``final_bpw`` (2 decimals), preferring valid ``meta['final_bpw']``."""
    if isinstance(meta, Mapping):
        raw = meta.get("final_bpw")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = float(raw)
            if math.isfinite(val) and 0.0 < val <= 8.0:
                return round(val, 2)
    if isinstance(tensors, Mapping):
        raw_bpw, params_sum = compute_manifest_decoder_bpw(tensors)
        if raw_bpw is not None and params_sum > 0:
            return round(raw_bpw, 2)
    return None


def card_tensor_bytes(
    name: str,
    entry: dict,
    part_bytes: int,
    st: Any,
    *,
    include_vision_vram: bool = False,
) -> int:
    """GPU VRAM bytes for one FITQ tensor record."""
    role = entry.get("role")
    is_vis = is_vision_name(name, role)
    if st is not None and st.host_side(name):
        if include_vision_vram and is_vis:
            if entry.get("kind") == "int8row" and "shape" in entry:
                return tensor_storage_bytes(entry["shape"], "exact", dtype="BF16")
            return int(part_bytes)
        return 0
    if is_vis:
        if not include_vision_vram:
            return 0
        if entry.get("kind") == "int8row" and "shape" in entry:
            return tensor_storage_bytes(entry["shape"], "exact", dtype="BF16")
        return int(part_bytes)
    if entry.get("kind") == "int8row" and part_bytes <= 0 and "shape" in entry:
        return tensor_storage_bytes(entry["shape"], "int8row")
    return int(part_bytes)


# ---------------------------------------------------------------------------------------------------- linear attention detection
def _is_recurrent_layer_type(lt: Any, extra_types: frozenset[str] = frozenset()) -> bool:
    s = str(lt).lower()
    if s in extra_types:
        return True
    return any(tok in s for tok in ("linear", "recurrent", "ssm", "mamba", "deltanet", "gated_delta", "gdn", "kda"))


def _module_spec_present(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError):
        return False


def has_linear_attention_layers(st: Any = None, cfg_json: dict | None = None) -> bool:
    """Return True if declarative model settings or ``config.json`` indicate linear-attention/DeltaNet/KDA/Mamba layers."""
    mem = (getattr(st, "memory", None) if st is not None else None) or {}
    extra_rec_lt = frozenset(str(x).lower() for x in (mem.get("recurrent_layer_types") or ()))

    if isinstance(cfg_json, dict):
        tc_key = (getattr(st, "arch", None) or {}).get("text_config") if st is not None else None
        if tc_key and isinstance(cfg_json.get(tc_key), dict):
            tc = cfg_json[tc_key]
        else:
            tc = next(
                (cfg_json[k] for k in ("text_config", "llm_config", "language_config") if isinstance(cfg_json.get(k), dict)),
                cfg_json,
            )
        if isinstance(tc, dict):
            ltypes = tc.get("layer_types")
            if isinstance(ltypes, list) and ltypes:
                return any(_is_recurrent_layer_type(lt, extra_rec_lt) for lt in ltypes)
            if any(tc.get(k) is not None for k in (*_LINEAR_ATTN_CONFIG_KEYS, *_SSM_CONFIG_KEYS)):
                return True

    if st is not None:
        arch_lt = (getattr(st, "arch", None) or {}).get("layer_types") or {}
        if any(_is_recurrent_layer_type(k, extra_rec_lt) for k in arch_lt):
            return True
        if extra_rec_lt:
            return True
    return False


def linear_attention_dependency_warning(st: Any = None, cfg_json: dict | None = None) -> str | None:
    """Describe the built-in kernel requirements for recurrent models."""
    from fitq.convert.runtime.ux import format_fast_kernel_speedup_tip

    return format_fast_kernel_speedup_tip(st=st, cfg_json=cfg_json)


# ---------------------------------------------------------------------------------------------------- conversion resources
def estimate_conversion_resources(
    *,
    n_layers: int,
    hidden_size: int,
    max_layer_params: int,
    max_linear_dim: int,
    is_moe: bool,
    calib_rows: int | None = None,
    seq_len: int = 2048,
    calib_bs: int = 8,
    total_params: int = 0,
    n_apps: int | None = None,
    hc_mult: int = 1,
    carry_mult: int | None = None,
    has_history: bool = False,
    hout_dense_matrix_bytes: int | float | None = None,
    orig_model_bytes: int | float | None = None,
    n_gpus: int = 1,
    shared_hout_reduce: bool = True,
    unified_memory: bool = False,
    fused_hout: bool = False,
    hout_segment: int | None = None,
    gpu_free_vram_bytes: int | None = None,
    itemsize: int = 2,
) -> dict:
    """Upfront estimate of host RAM (GiB), peak GPU VRAM (GiB), and phase-peak transient scratch disk (GB).

    ``itemsize``: bytes per loaded weight and hidden-state value (:func:`stage_itemsize`)."""
    item_b = float(itemsize)
    eff_calib_rows = int(calib_rows) if calib_rows is not None else 256
    eff_apps = max(int(n_layers), int(n_apps)) if n_apps is not None else int(n_layers)
    eff_hc = max(1, int(hc_mult))
    base_hidden = max(int(hidden_size), 1024)
    is_looped = eff_apps > int(n_layers)
    uses_history = bool(has_history or is_looped)
    eff_carry = (
        max(1, int(carry_mult))
        if carry_mult is not None
        else (max(eff_hc, 9) if uses_history else eff_hc)
    )
    carry_width = base_hidden * eff_carry
    # Non-history adapters write the entire carry at each layer boundary.
    eff_hidden = base_hidden * (eff_hc if uses_history else max(eff_hc, eff_carry))
    n_gpus_i = max(1, int(n_gpus))

    if orig_model_bytes is not None and float(orig_model_bytes) > 0.0:
        orig_model_gb = float(orig_model_bytes) / float(GB)
    elif total_params > 0:
        orig_model_gb = (float(total_params) * 2.0) / float(GB)
    else:
        orig_model_gb = (float(max(1, int(max_layer_params))) * float(max(1, int(n_layers))) * 2.0) / float(GB)

    if hout_dense_matrix_bytes is not None:
        hout_matrix_gb = max(0.0, float(hout_dense_matrix_bytes)) / float(GB)
    else:
        max_lin_i = max(base_hidden, int(max_linear_dim))
        if not is_moe and max_lin_i > base_hidden:
            per_layer_triu_b = (
                2 * (max_lin_i * (max_lin_i + 1) // 2) + 4 * (base_hidden * (base_hidden + 1) // 2)
            ) * 4
        else:
            per_layer_triu_b = (4 * (base_hidden * (base_hidden + 1) // 2)) * 4
        hout_matrix_gb = (float(max(1, int(n_layers))) * float(per_layer_triu_b)) / float(GB)

    eff_fused_hout = bool(fused_hout and not is_looped)
    # Stored H_out matrices are upper triangles (D*(D+1)/2 FP32); on-GPU accumulators hold full D*D FP32.
    per_layer_hout_acc_bytes = (hout_matrix_gb * float(GB) / float(max(1, int(n_layers)))) * 2.0
    per_layer_hout_acc_gib = per_layer_hout_acc_bytes / float(GIB)

    if uses_history or is_looped or eff_fused_hout:
        eff_seg = 1
    elif hout_segment is not None:
        eff_seg = max(1, min(max(1, int(n_layers)), int(hout_segment)))
    elif gpu_free_vram_bytes is not None and int(gpu_free_vram_bytes) > 0:
        eff_seg = estimate_hout_segment_from_vram(
            max(1, int(n_layers)),
            int(gpu_free_vram_bytes),
            max(1, int(max_layer_params) * int(itemsize)),
            hout_acc_bytes=int(round(per_layer_hout_acc_bytes)),
            max_gram_dim=int(max_linear_dim),
        )
    else:
        eff_seg = 1

    layer_gib = (max_layer_params * item_b) / float(GIB)
    hess_gib = (max_linear_dim * max_linear_dim * 8.0 * 3.0) / float(GIB)
    act_gib = (calib_bs * seq_len * eff_hidden * 16.0 * item_b) / float(GIB)
    cuda_base_gib = 1.5
    moe_fisher_vram_gib = 6.0 if (is_moe and eff_fused_hout) else 0.0
    layer_work_gib = max(layer_gib * 2.2, layer_gib * 1.25 + per_layer_hout_acc_gib * 1.10)
    min_gpu_vram_gib = cuda_base_gib + layer_work_gib + hess_gib + act_gib + moe_fisher_vram_gib
    if eff_seg > 1 and not eff_fused_hout:
        per_layer_seg_gib = max(layer_gib * 2.5, layer_gib * 1.25 + per_layer_hout_acc_gib)
        seg_hout_vram_gib = cuda_base_gib + float(eff_seg) * per_layer_seg_gib + act_gib
        peak_gpu_vram_gib = max(min_gpu_vram_gib, seg_hout_vram_gib)
    else:
        peak_gpu_vram_gib = min_gpu_vram_gib

    hidden_stream_gib = (eff_calib_rows * seq_len * carry_width * item_b) / float(GIB)
    loop_sens_extra = 2.0 if is_looped else 0.0
    per_rank_ram_gib = 3.0 + layer_gib * 2.0 + min(hidden_stream_gib * 2.0, 16.0) + (2.0 if is_moe else 0.5) + loop_sens_extra
    if is_moe and eff_fused_hout and n_gpus_i > 1:
        # Multi-GPU fused Fisher+H_out runs n_gpus independent worker ranks with per-rank CPU staging.
        host_ram_gib = (per_rank_ram_gib + 12.0) * float(n_gpus_i)
    elif n_gpus_i > 1:
        host_ram_gib = per_rank_ram_gib + 2.5 * float(n_gpus_i - 1)
    else:
        host_ram_gib = per_rank_ram_gib
    # Single shared budget on unified-memory SoCs (GB10 / Apple Silicon): do not double-count base + layer weights
    unified_ram_gib = (
        max(peak_gpu_vram_gib, 3.0 + layer_work_gib + hess_gib + act_gib + moe_fisher_vram_gib)
        + min(hidden_stream_gib * 2.0, 16.0) + (2.0 if is_moe else 0.5) + loop_sens_extra
    )

    use_shared_reduce = bool(n_gpus_i > 1 and shared_hout_reduce and not is_looped)
    if eff_fused_hout:
        # Fused 1-bwd sensitivity + H_out accumulates output gradients per-layer without an all-layer activation spool
        hout_act_gb = 0.0
    elif uses_history:
        hout_act_gb = ((eff_apps * base_hidden + 2 * carry_width + base_hidden) * eff_calib_rows * seq_len * item_b * 1.25) / float(GB)
    else:
        n_act_files = math.ceil(eff_apps / eff_seg) + 3
        hout_act_gb = (n_act_files * eff_calib_rows * seq_len * eff_hidden * item_b * 1.25) / float(GB)
    if use_shared_reduce:
        per_layer_hout_gb = hout_matrix_gb / float(max(1, int(n_layers)))
        hout_peak_gb = hout_matrix_gb + float(1 + 2 * n_gpus_i) * per_layer_hout_gb + hout_act_gb
    else:
        hout_peak_gb = (float(n_gpus_i) * hout_matrix_gb) + hout_act_gb

    conv_stream_gb = (2.0 * eff_calib_rows * seq_len * carry_width * item_b) / float(GB)
    loop_early_gb = (
        (max(0, eff_apps - int(n_layers)) * eff_calib_rows * seq_len * base_hidden * item_b) / float(GB)
        if is_looped
        else 0.0
    )
    work_records_gb = (total_params * 0.65) / float(GB) if total_params > 0 else 0.0
    convert_peak_gb = conv_stream_gb + loop_early_gb + max(hout_matrix_gb, work_records_gb)
    assembly_peak_gb = work_records_gb

    scratch_disk_gb = max(1.0, hout_peak_gb, convert_peak_gb, assembly_peak_gb)
    scratch_ratio_orig = (scratch_disk_gb / orig_model_gb) if orig_model_gb > 0.0 else 0.0

    return {
        "estimated_host_ram_gib": round(host_ram_gib, 1),
        "estimated_gpu_vram_gib": round(peak_gpu_vram_gib, 1),
        "min_gpu_vram_gib": round(min_gpu_vram_gib, 1),
        "estimated_hout_segment": int(eff_seg),
        "estimated_unified_ram_gib": round(unified_ram_gib, 1),
        **({"unified_memory": True} if unified_memory else {}),
        "estimated_scratch_disk_gb": round(scratch_disk_gb, 1),
        "estimated_scratch_ratio_orig": round(scratch_ratio_orig, 3),
        "estimated_hout_disk_gb": round(hout_peak_gb, 1),
        "estimated_hout_matrix_gb": round(hout_matrix_gb, 1),
        "orig_model_gb": round(orig_model_gb, 1),
        "n_gpus": n_gpus_i,
        "shared_hout_reduce": use_shared_reduce,
        **({"fused_hout": True} if eff_fused_hout else {}),
        "recommended_row_chunk": "off" if is_looped else "auto",
        "recommended_segment": "1" if (uses_history or min_gpu_vram_gib >= 16.0) else "auto",
        "basis": "calculated",
    }


# Estimated per-layer reserve for the reference recurrence. Its chunked
# triangular solve retains intermediate FP32 matrices for autograd.
_REFERENCE_GDN_RESERVE = 4 << 30


def reference_gdn_reserve(arch) -> int:
    """Extra live graph memory when the loaded model uses the PyTorch recurrence."""
    tc = getattr(arch, "tc", None)
    cfg = tc if isinstance(tc, dict) else getattr(tc, "__dict__", {})
    if isinstance(cfg, dict):
        for sub_k in ("text_config", "llm_config", "language_config"):
            sub = cfg.get(sub_k)
            if isinstance(sub, dict):
                cfg = sub
                break
    if not has_linear_attention_layers(getattr(arch, "st", None), cfg):
        return 0
    # Fast Triton GDN requires equal Q/K/V head counts (gdn_fast._can_use_fast_chunk_gdn);
    # asymmetric key/value head counts fall back to the memory-heavy PyTorch recurrence at runtime.
    n_kh = cfg.get("linear_num_key_heads")
    n_vh = cfg.get("linear_num_value_heads")
    if (
        n_kh is not None
        and n_vh is not None
        and not isinstance(n_kh, bool)
        and not isinstance(n_vh, bool)
    ):
        try:
            if int(n_kh) > 0 and int(n_vh) > 0 and int(n_kh) != int(n_vh):
                return _REFERENCE_GDN_RESERVE
        except (TypeError, ValueError):
            pass
    from fitq.convert.runtime.gdn_fast import fast_gdn_enabled

    module = getattr(arch, "M", None)
    if fast_gdn_enabled() and (module is None or any(
        getattr(getattr(module, name, None), "_fitq_fast_gdn", False)
        for name in ("torch_chunk_gated_delta_rule", "chunk_gated_delta_rule")
    )):
        return 0
    return _REFERENCE_GDN_RESERVE


def estimate_hout_segment_terms(arch, *, blk: int = 16, experts: str = "off") -> tuple[int, int, int]:
    """Return weights, H_out buffers including reference activations, and largest Gram width."""
    import torch

    item = torch.empty((), dtype=arch.dtype).element_size()
    st_obj = getattr(arch, "st", None)
    skip = tuple(getattr(arch, "no_grad_linears", ()))
    is_moe = bool(getattr(arch, "moe", False))
    layer_bytes = hout_acc_bytes = max_gram_dim = 0
    if hasattr(arch, "ck") and hasattr(arch, "layer_names"):
        try:
            for l in range(int(arch.n_layers)):
                lb = acc_b = max_g = 0
                lp = arch.layer_prefix(l) if hasattr(arch, "layer_prefix") else ""
                for k in arch.layer_names(l):
                    if st_obj is not None and hasattr(st_obj, "host_side") and st_obj.host_side(k):
                        continue
                    info = arch.ck.info(k)
                    sh, offs = info.get("shape"), info.get("data_offsets")
                    lb += (int(math.prod(int(x) for x in sh)) * item if sh else
                           max(0, int(offs[1]) - int(offs[0])) if isinstance(offs, (list, tuple)) and len(offs) == 2 else 0)
                    if not (sh and len(sh) == 2 and k.endswith(".weight")):
                        continue
                    rel = k[len(lp):] if (lp and k.startswith(lp)) else k
                    mod = rel[: -len(".weight")]
                    if any(mod == s or mod.endswith("." + s) for s in skip):
                        continue
                    is_routed = False
                    if st_obj is not None and hasattr(st_obj, "classify"):
                        try:
                            _, kind = st_obj.classify(k)
                            is_routed = (kind == "expert")
                        except Exception:
                            is_routed = is_moe and ".experts." in rel
                    elif is_moe and ".experts." in rel:
                        is_routed = True
                    if is_routed:
                        continue
                    out_dim = int(sh[0])
                    if out_dim > 0:
                        acc_b += out_dim * out_dim * 4
                        max_g = max(max_g, out_dim)
                if experts != "off" and is_moe:
                    tc = getattr(arch, "tc", None)
                    n_e = int(getattr(tc, "num_experts", 0) or getattr(tc, "n_routed_experts", 0) or 0) if tc is not None else 0
                    i_e = int(getattr(tc, "moe_intermediate_size", 0) or getattr(tc, "intermediate_size", 0) or 0) if tc is not None else 0
                    d_e = int(getattr(arch, "D", 0) or 0)
                    if n_e > 0 and i_e > 0 and d_e > 0:
                        acc_b += n_e * (2 * i_e + d_e) * int(blk) * 4
                layer_bytes = max(layer_bytes, lb)
                hout_acc_bytes = max(hout_acc_bytes, acc_b)
                max_gram_dim = max(max_gram_dim, max_g)
        except Exception:
            layer_bytes = hout_acc_bytes = max_gram_dim = 0
    tc = getattr(arch, "tc", None)
    d_h = max(1, int(getattr(arch, "D", 0) or (getattr(tc, "hidden_size", 0) if tc is not None else 0) or 1))
    d_ff = int(getattr(tc, "intermediate_size", 0) or 0) if tc is not None else 0
    d_sh = int(getattr(tc, "shared_expert_intermediate_size", 0) or 0) if tc is not None else 0
    if layer_bytes <= 0:
        layer_bytes = (4 * d_h * d_h + 3 * d_h * d_ff) * item if (not is_moe and d_ff > 0) else max(1, d_h * d_h * 12 * item)
    if hout_acc_bytes <= 0:
        if not is_moe and d_ff > 0:
            hout_acc_bytes = (2 * d_ff * d_ff + 4 * d_h * d_h) * 4
            max_gram_dim = max(max_gram_dim, d_ff, d_h)
        else:
            hout_acc_bytes = (4 * d_h * d_h + 2 * d_sh * d_sh) * 4
            max_gram_dim = max(max_gram_dim, d_h, d_sh)
    return layer_bytes, hout_acc_bytes + reference_gdn_reserve(arch), max_gram_dim


def estimate_hout_segment_from_vram(
    n_layers: int,
    free_vram_bytes: int,
    layer_bytes: int,
    *,
    hout_acc_bytes: int = 0,
    max_gram_dim: int = 0,
) -> int:
    """Single source of truth for ``hout --segment auto`` sizing from free VRAM, weights, H_out accumulators, and Gram PSD scratch."""
    n_l = max(1, int(n_layers))
    free_b = int(free_vram_bytes)
    if free_b <= 0:
        return 1
    lb = max(1, int(layer_bytes))
    acc_b = max(0, int(hout_acc_bytes))
    g_dim = max(0, int(max_gram_dim))
    if acc_b == 0 and g_dim == 0:
        per_layer_est = max(1, int(lb * 2.5))
        usable = int(free_b * 0.70)
        return max(1, min(n_l, usable // per_layer_est))
    per_layer_est = max(1, int(lb * 2.5), int(lb * 1.25) + int(acc_b * 1.10))
    peak_scratch = 3 * g_dim * g_dim * 8
    usable = int(free_b * 0.85) - peak_scratch
    if usable <= 0:
        return 1
    return max(1, min(n_l, usable // per_layer_est))


def estimate_hout_segment(
    *,
    n_layers: int,
    hidden_size: int,
    total_params: int = 0,
    max_layer_params: int = 0,
    is_looped: bool = False,
    has_history: bool = False,
    is_moe: bool = False,
    recurrent: bool = False,
    hout_acc_bytes: int = 0,
    max_gram_dim: int = 0,
    gpus: list[str] | None = None,
    stage_device: str = "auto",
    free_vram_bytes_override: int | None = None,
    query_gpus_fn=None,
) -> int:
    """Estimate the segment length ``hout --segment auto`` selects without initializing CUDA in the parent process."""
    n_l = max(1, int(n_layers))
    if is_looped or has_history:
        return 1
    free_vram = free_vram_bytes_override
    if free_vram is None:
        want_cuda = bool(gpus) or str(stage_device).startswith("cuda") or str(stage_device) == "auto"
        if want_cuda:
            if query_gpus_fn is None:
                from fitq.convert.runtime.subprocess_orch import query_nvidia_smi_gpus as query_gpus_fn
            smi = query_gpus_fn()
            if smi:
                sel: list[str] = [str(g) for g in (gpus or ()) if str(g) in smi]
                if not sel:
                    from fitq.convert.runtime.subprocess_orch import visible_devices_var
                    cvd = os.environ.get(visible_devices_var())
                    if cvd is not None:
                        sel = [t.strip() for t in cvd.split(",") if t.strip() in smi]
                if not sel:
                    first = sorted(smi.keys(), key=lambda x: int(x) if x.isdigit() else 0)[0]
                    sel = [first]
                free_vram = min(smi[gid][0] for gid in sel)
    if free_vram is None or free_vram <= 0:
        return 1
    d_i = max(1, int(hidden_size))
    if int(max_layer_params) > 0:
        layer_bytes = max(1, int(max_layer_params) * 2)
    elif total_params > 0:
        layer_bytes = max(1, (int(total_params) * 2) // n_l)
    else:
        layer_bytes = max(1, d_i * d_i * 12 * 2)
    acc_b = max(0, int(hout_acc_bytes))
    g_dim = max(0, int(max_gram_dim))
    if acc_b == 0 and g_dim > 0:
        if not is_moe:
            acc_b = (2 * g_dim * g_dim + 4 * d_i * d_i) * 4
        else:
            acc_b = (4 * d_i * d_i) * 4
    if recurrent:
        from fitq.convert.runtime.ux import fast_gdn_requested
        if not fast_gdn_requested() or not _module_spec_present("triton"):
            acc_b += _REFERENCE_GDN_RESERVE
    return estimate_hout_segment_from_vram(
        n_l, int(free_vram), layer_bytes, hout_acc_bytes=acc_b, max_gram_dim=g_dim,
    )


def hout_scratch_per_row_bytes(
    *,
    n_apps: int,
    seq_len: int,
    hidden_size: int,
    hc_mult: int = 1,
    is_looped: bool = False,
    has_history: bool = False,
    carry_mult: int | None = None,
    segment: int = 1,
    safety_margin: float = 1.25,
    itemsize: int = 2,
) -> int:
    """Transient disk scratch bytes per row for ``hout`` (shared across ``quantize``, ``memory``, and ``hout``)."""
    d_i = max(1, int(hidden_size))
    s_i = max(1, int(seq_len))
    a_i = max(1, int(n_apps))
    it = max(1, int(itemsize))
    if is_looped or has_history:
        cm = max(1, int(carry_mult)) if carry_mult is not None else max(int(hc_mult), 9)
        w_i = d_i * cm
        raw = (a_i * d_i + 2 * w_i + d_i) * s_i * it
    else:
        seg = max(1, int(segment))
        eff_hidden = d_i * max(1, int(hc_mult), int(carry_mult or 1))
        n_files = math.ceil(a_i / seg) + 3
        raw = n_files * s_i * eff_hidden * it
    if safety_margin != 1.0:
        return max(1, int(math.ceil(raw * float(safety_margin))))
    return max(1, int(raw))


def stage_itemsize(device: str) -> int:
    """Bytes per weight / activation of a conversion stage on ``device``: bf16 on CUDA / ROCm, else fp32 (``runner.maths_dtype``)."""
    return 2 if str(device).split(":")[0].lower() == "cuda" else 4


def select_hout_row_chunk(
    work_dir: Path,
    *,
    n_layers: int,
    hidden_size: int,
    n_rows: int,
    seq_len: int,
    is_looped: bool,
    has_history: bool = False,
    hc_mult: int = 1,
    carry_mult: int | None = None,
    n_apps: int | None = None,
    segment: int = 1,
    itemsize: int = 2,
    free_disk_fn=None,
) -> str:
    """Prefer ``--row-chunk off`` (enabling ``--segment auto``) when disk space suffices for one-pass H_out work files."""
    if is_looped:
        return "off"
    eff_apps = max(int(n_layers), int(n_apps)) if n_apps is not None else int(n_layers)
    per_row = hout_scratch_per_row_bytes(
        n_apps=eff_apps,
        seq_len=seq_len,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        is_looped=False,
        has_history=has_history,
        carry_mult=carry_mult,
        segment=segment,
        safety_margin=1.0,
        itemsize=itemsize,
    )
    est_bytes = max(1, per_row * int(n_rows))
    if free_disk_fn is None:
        from fitq.convert.runtime.subprocess_orch import free_disk_bytes as free_disk_fn
    free_bytes = free_disk_fn(work_dir)
    if free_bytes is None:
        return "off"
    return "off" if free_bytes >= 2 * est_bytes else "auto"

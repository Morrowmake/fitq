# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Header-only safetensors & config inspection (``inspect_model`` and ``AllocUnit``) for FITQ budget planning."""
from __future__ import annotations

import dataclasses
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path

from fitq.budget import memory as mem
from fitq.budget import rules
from fitq.budget.rules import WIDTH_BITS
from fitq.format.codes import CODES_20, VALID_BITS_20
from fitq.format.hadamard import is_fused_gate_up_name, is_tp_col_sharded, is_tp_row_sharded

WIDTHMAP_FORMAT = "qf-widthmap/1"
ALLOCATION_SOURCE_FAST = "heuristic_no_sensitivity"
ALLOCATION_SOURCE_SENS = "sensitivity_measured"
ALLOCATION_SOURCE = ALLOCATION_SOURCE_FAST
VALID_VISION = ("fq6", "fq5", "fq4", "int8", "exact", "omit")
VALID_DRAFTER = ("fq6", "fq5", "fq4", "int8", "exact", "omit")
_VISION_PACKED_CODES_20: tuple[str, ...] = ("fq4", "fq5", "fq6")
_DRAFTER_PACKED_CODES_20: tuple[str, ...] = ("fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")
_DRAFTER_EXPERTS_PACKED_CODES_20: tuple[str, ...] = tuple(CODES_20)
VALID_MTP = ("keep", "omit", *_DRAFTER_PACKED_CODES_20, "int8", "plain8", "exact", "asshipped", "packed4")
VALID_DRAFTER_EXPERTS = (*_DRAFTER_EXPERTS_PACKED_CODES_20, "int8", "plain8", "packed4")
_PACKED_TABLE_CODES_20: tuple[str, ...] = ("fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")
VALID_EMBEDDING_20: tuple[str, ...] = ("int8", "int8row", *_PACKED_TABLE_CODES_20, "exact")
VALID_TABLE_20: tuple[str, ...] = ("int8", "int8row", *_PACKED_TABLE_CODES_20, "exact")
VALID_EMBEDDING = VALID_EMBEDDING_20
VALID_TABLE = VALID_TABLE_20
VALID_ALLOC = ("fast", "sensitivity")


def normalize_table_mode(raw: str | None) -> str | None:
    """Normalize ``--table`` user value (``int8`` -> ``int8row``, preserving ``exact`` / ``fq2..fq6``)."""
    if raw is None:
        return None
    v = str(raw).strip().lower()
    if v == "int8":
        return "int8row"
    return v


def normalize_embedding_mode(raw: str | None) -> str:
    """Normalize ``--embedding`` user value (``int8`` -> ``int8row``, default ``int8row``)."""
    if raw is None:
        return rules.EMBEDDING_DEFAULT
    v = str(raw).strip().lower()
    if v == "int8":
        return "int8row"
    return v


def normalize_vision_mode(raw: str | None) -> str:
    """Normalize ``--vision`` user value (``plain8`` -> ``int8``, default ``fq6``)."""
    if raw is None:
        return rules.VISION_DEFAULT
    v = str(raw).strip().lower()
    if v == "plain8":
        return "int8"
    return v


def normalize_drafter_mode(raw: str | None) -> str:
    """Normalize ``--drafter`` / ``--mtp`` user value (``asshipped`` -> ``exact``, ``plain8`` -> ``int8``).

    ``keep`` (also when the option is not given) stays: ``resolve_drafter_mode`` turns it into the model's default."""
    if raw is None:
        return "keep"
    v = str(raw).strip().lower()
    if v == "packed4":
        return "fq4"
    if v == "asshipped":
        return "exact"
    if v == "plain8":
        return "int8"
    return v


def normalize_drafter_experts_mode(raw: str | None) -> str | None:
    """Normalize ``--drafter-experts`` / ``--mtp-experts`` (``None`` = inherit ``--drafter``, ``plain8`` -> ``int8``, ``packed4`` -> ``fq4``)."""
    if raw is None:
        return None
    v = str(raw).strip().lower()
    if v == "packed4":
        return "fq4"
    if v == "plain8":
        return "int8"
    return v


def validate_drafter_experts_mode(raw: str | None, drafter_mode: str, *, error_cls=ValueError) -> str | None:
    """Validate ``--drafter-experts`` against ``--drafter`` mode and FITQ 2.0 codes; returns normalized value or ``None``."""
    norm = normalize_drafter_experts_mode(raw)
    if norm is None:
        return None
    if drafter_mode in ("omit", "exact", "asshipped"):
        raise error_cls(
            f"--drafter-experts cannot be combined with --drafter {drafter_mode!r} "
            "(requires a quantized --drafter mode)"
        )
    if norm == "int8":
        return "int8"
    code, sep, eff = norm.partition(":")
    if code not in CODES_20:
        raise error_cls(
            f"--drafter-experts {raw!r} is not supported in FITQ 2.0; expected fq0p5..fq6[:EFFORT] | int8"
        )
    if sep:
        from fitq.format.codes import effort_ok, efforts_of
        if not eff or not effort_ok(code, eff, snapshot="2.0"):
            raise error_cls(
                f"--drafter-experts {raw!r}: effort {eff!r} not valid for {code} ({efforts_of(code, snapshot='2.0')})"
            )
    return norm


def validate_drafter_experts_for_model(info: dict, drafter_experts: str | None, *, error_cls=ValueError) -> None:
    """Fail closed when ``--drafter-experts`` is given for a model with no quantized ``mtp_experts`` tensors."""
    if drafter_experts is not None and not info.get("has_mtp_experts"):
        raise error_cls("--drafter-experts requires a model with quantized MTP routed experts (mtp_experts)")


def drafter_bytes_for_modes(info: dict, mtp: str, drafter_experts: str | None = None) -> float:
    """Return planned MTP/drafter bytes for ``--drafter`` + optional ``--drafter-experts`` override."""
    if drafter_experts is None:
        return float(info["mtp_bytes_by_mode"][mtp])
    if mtp == "omit":
        return 0.0
    exp_key = drafter_experts.partition(":")[0]
    return float(info["mtp_core_bytes_by_mode"][mtp]) + float(info["mtp_experts_bytes_by_mode"][exp_key])


def format_missing_table_error(info: dict) -> str:
    """Build a clear, actionable error when a model has a host-side lookup table and ``--table`` was omitted."""
    tbl_map = info.get("table_bytes_by_mode") or {}
    const_b = float(info.get("host_table_const_bytes") or 0.0)
    gb_exact = (float(tbl_map.get("exact", 0.0)) + const_b) / float(mem.GB)
    gb_int8 = (float(tbl_map.get("int8row", 0.0)) + const_b) / float(mem.GB)
    gb_fq6 = (float(tbl_map.get("fq6", 0.0)) + const_b) / float(mem.GB)
    gb_fq4 = (float(tbl_map.get("fq4", 0.0)) + const_b) / float(mem.GB)
    dtypes = list(info.get("table_source_dtypes") or [])
    dt_str = "/".join(dtypes) if dtypes else "unknown"
    is_fp8 = bool(dtypes) and all(d in ("F8_E4M3", "F8_E5M2", "U8", "I8") for d in dtypes) and gb_exact < gb_int8
    exact_note = " — recommended (already 1-byte FP8/8-bit, lossless)" if is_fp8 else " (lossless)"
    int8_note = " (slightly larger than exact due to per-row scales)" if is_fp8 else " — recommended (halves 16-bit table size)"
    fq6_note = " — smaller 6-bit option" if is_fp8 else ""
    return (
        f"this model includes a {gb_exact:.2f} GB ({dt_str}) host-side lookup table; "
        f"pass --table explicitly to choose how to store it:\n"
        f"  --table exact   keep verbatim ({gb_exact:.2f} GB{exact_note})\n"
        f"  --table int8    per-row 8-bit ({gb_int8:.2f} GB{int8_note})\n"
        f"  --table fq6     6-bit packed ({gb_fq6:.2f} GB{fq6_note})\n"
        f"  --table fq4     4-bit packed ({gb_fq4:.2f} GB)"
    )


def valid_embedding_modes(fmt: str = "2.0") -> tuple[str, ...]:
    """Return valid ``--embedding`` storage modes for FITQ 2.0."""
    if fmt in ("2.0", "2.0-dev"):
        return VALID_EMBEDDING_20
    raise AutoMapError(f"--format {fmt!r}: expected '2.0' or '2.0-dev'")


def valid_table_modes(fmt: str = "2.0") -> tuple[str, ...]:
    """Return valid ``--table`` storage modes for FITQ 2.0."""
    if fmt in ("2.0", "2.0-dev"):
        return VALID_TABLE_20
    raise AutoMapError(f"--format {fmt!r}: expected '2.0' or '2.0-dev'")

# Intermediate fractional per-expert mean widths offered inside DP for skewed MoE units (exact half-bit sums)
_PE_FRAC_MEAN_WIDTHS: tuple[str, ...] = ("2.25", "2.75", "3.125", "3.25", "3.375", "3.75", "4.5")


def _width_bits(width: str) -> float:
    """Bit width of a canonical FITQ width string or fractional per-expert mean width string."""
    b = WIDTH_BITS.get(width)
    if b is not None:
        return float(b)
    if width in CODES_20:
        return float(CODES_20[width]["bits"])
    if width == "plain8":
        return 8.0
    return float(width)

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


def resolve_drafter_mode(raw: str | None, st, has_drafter: bool, *, code: str | None = None, experts: str | None = None) -> str:
    """Return how the built-in drafter is stored for a ``--drafter`` / ``--mtp`` value (``code``: ``--mtp-code``,
    ``experts``: ``--mtp-experts``).

    Model settings without a drafting pass (``architecture.drafting``) can't calibrate the drafter. There it is kept
    ``exact`` (the default) or omitted, and every other value is refused.
    """
    mode = normalize_drafter_mode(raw)
    if not has_drafter or st is None or st.drafting is not None:
        return rules.DRAFTER_DEFAULT if mode == "keep" else mode
    flag = (f"--mtp-code {code}" if code is not None else f"--drafter {mode}" if mode not in ("keep", "exact", "omit")
            else f"--mtp-experts {experts}" if experts is not None else None)
    if flag is not None:
        raise AutoMapError(
            f"{flag}: FITQ can't quantize the built-in drafter of {st.name} (its model settings have no drafting "
            f"pass); use --drafter exact (default) or --drafter omit"
        )
    return "exact" if mode == "keep" else mode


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
    scale_bytes_per_row: int = 4
    expert_kind: str | None = None
    out_signs_bytes: int = 0
    # Set only for a routed-expert unit whose experts differ in width (--clean-dead): stored weights and
    # row-scale + output-sign bytes of each expert. ``numel`` / ``overhead_bytes`` are their sums.
    expert_numels: tuple[int, ...] | None = None
    expert_overheads: tuple[int, ...] | None = None

    @property
    def id(self) -> str:
        """Alias for ``fitq.budget.solver.dp`` compatibility."""
        return self.uid

    @property
    def scale_bytes(self) -> int:
        return self.out_rows * self.scale_bytes_per_row  # fp32 (4B) in FITQ 2.0

    @property
    def overhead_bytes(self) -> int:
        """Constant per-tensor non-payload storage bytes (row scales + output Hadamard sign bits)."""
        return self.scale_bytes + self.out_signs_bytes

    def payload_bytes(self, width: str) -> float:
        return self.numel * (_width_bits(width) / 8.0)

    def storage_bytes(self, width: str) -> float:
        return self.payload_bytes(width) + self.overhead_bytes


def nearest_valid_bits(bpw: float, *, fmt: str = "2.0") -> int | float:
    """Return the nearest FITQ 2.0 trellis width in ``VALID_BITS_20`` to ``bpw``."""
    _ = fmt
    best = min(VALID_BITS_20, key=lambda b: (abs(float(b) - float(bpw)), float(b)))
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
    # Without an index, no file has priority over another for the same tensor.
    owners: dict[str, str] | None = None
    if not files:
        files = sorted(model_dir.glob("*.safetensors"))
        owners = {}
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
            if hdr_len > (256 << 20):
                raise AutoMapError(f"{fp}: safetensors header length {hdr_len} exceeds 256 MiB limit")
            raw_hdr = f.read(hdr_len)
            if len(raw_hdr) < hdr_len:
                raise AutoMapError(f"{fp}: truncated safetensors header ({len(raw_hdr)} < {hdr_len} bytes)")
            hdr = json.loads(raw_hdr.decode("utf-8"))
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if owners is not None:
                if k in owners:
                    raise AutoMapError(f"{model_dir}: duplicate tensor {k!r} in {owners[k]} and {fp.name}")
                owners[k] = fp.name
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
        if ".experts." in lo and not any(s in lo for s in ("_scale", ".scales", "scale_inv", "_amax")):
            return "mtp", "packed"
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


def unencodable_unaligned_weights(info: dict, mapped_exact=()) -> list[tuple[str, list[int]]]:
    """``[(name, shape)]`` of non-16-aligned weights that ``convert`` would try to encode, and stop on.

    ``inspect_model`` counts every non-16-aligned weight as exact, but the width map doesn't list them, so ``convert``
    gives them the file's code. Only its tiny rule (``fitq.convert.protect``) keeps some of them exact. That rule needs
    the output size, so this uses upper bounds and returns only weights that cannot be tiny. ``mapped_exact``: units a
    ``--width-map`` stores exact.
    """
    from fitq.convert.protect import ROLE_FRAC, TENSOR_FRAC

    base = max(float(info["orig_model_bytes"]), 2.0 * float(info["total_params"]))
    role_bytes = Counter(info["protect_role_ckpt_bytes"])
    for role, shape in info["pinned_non16_info"].values():
        role_bytes[role] += 2 * math.prod(shape)
    out = []
    for name, (role, shape) in info["pinned_non16_info"].items():
        if role is None or name.removesuffix(".weight") in mapped_exact:
            continue
        if role == "experts":   # never tiny; per-expert gate and up are stacked first, so one of them may be unaligned
            surely_fails = len(shape) == 3
        else:
            surely_fails = 2 * math.prod(shape) >= TENSOR_FRAC * base and role_bytes[role] >= ROLE_FRAC * base
        if surely_fails:
            out.append((name, shape))
    return out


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
    if all_tensors is not None and lo.endswith("_scale") and not lo.endswith(
        (".weight_scale", "_weight_scale", "_global_scale", ".input_scale", "_input_scale", ".k_scale", ".v_scale")
    ):
        return name[:-len("_scale")] in all_tensors   # else a parameter (e.g. hc_attn_scale)
    return lo.endswith((
        ".qscale_weight", "_scale", "_scales", "_scale_inv", ".weight_scale", "_weight_scale",
        ".weight_scale_inv", ".input_scale", ".scale_inv", "_amax", ".amax",
        ".weight_scale_2", "_weight_scale_2", "_scale_2", "_outer_scale_denominator",
    ))


def exact_stored_bytes(name: str, tensors: dict[str, dict]) -> float:
    """Bytes ``convert`` writes for the source tensor ``name`` when it is kept ``exact``.

    A block-scaled weight (FP8 / FP4 with a scale tensor) is written as shipped, with its scale (FORMAT.md 1.3.1); a
    stack of matrices or an NVFP4 weight is written as BF16. Every other tensor keeps its source dtype.
    """
    from fitq.format.blockfp import block_scale_name

    shape, dtype = tensors[name]["shape"], tensors[name]["dtype"]
    scale = block_scale_name(name, tensors)
    if scale is not None and len(shape) == 2 and tensors[scale]["dtype"] != "F8_E4M3":
        return float(sum(mem.tensor_storage_bytes(tensors[k]["shape"], "exact", dtype=tensors[k]["dtype"]) for k in (name, scale)))
    if scale is not None:
        shape, dtype = _effective_weight_shape(name, shape, dtype, tensors), "BF16"
    return float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))


def _exact_growth_bytes(name: str, tensors: dict[str, dict]) -> float:
    """``exact_stored_bytes`` minus the source bytes of the tensor and its scales."""
    from fitq.format.blockfp import block_scale_name

    parts = [tensors[k] for k in (name, block_scale_name(name, tensors)) if k is not None]
    return exact_stored_bytes(name, tensors) - sum(
        mem.tensor_storage_bytes(t["shape"], "exact", dtype=t["dtype"]) for t in parts
    )


def _clean_dead_layers(plan: dict | None) -> dict[str, dict]:
    """Layers of a ``--clean-dead`` plan (``fitq.budget.clean_dead_plan``) in which some expert is narrower."""
    if plan is None:
        return {}
    from fitq.budget.clean_dead_plan import CleanDeadPlanError, json_part, validate

    try:
        validate(json_part(plan))
    except CleanDeadPlanError as e:
        raise AutoMapError(str(e)) from None
    return {
        str(k): {"full": int(lay["full"]), "kept": [int(w) for w in lay["kept"]]}
        for k, lay in plan["layers"].items()
        if any(int(w) < int(lay["full"]) for w in lay["kept"])
    }


def _clean_dead_mtp_shapes(name: str, shape: list[int], st, cd_layers: dict[str, dict], fused_kind) -> list[list[int]] | None:
    """Per-expert stored shapes of a drafter routed-expert tensor under a ``--clean-dead`` plan, else ``None``."""
    if st is None or not cd_layers or len(shape) < 2:
        return None
    layer = st.layer_of(name)
    if layer is not None:
        key = str(int(layer))
    else:
        pre = (st.drafting or {}).get("prefix")
        m = re.match(r"layers\.(\d+)\.", name[len(pre):]) if (pre and name.startswith(pre)) else None
        key = f"mtp.{int(m.group(1))}" if m else None
    cd_l = cd_layers.get(key) if key is not None else None
    xm = st.experts_module
    if cd_l is None or f".{xm}." not in f".{name}":
        return None
    full, kept = cd_l["full"], cd_l["kept"]
    pe = _PER_EXPERT_RX.match(name)
    if pe:
        e = int(pe.group(2))
        is_down = pe.group(3) in ("down", "w2")
        widths = [kept[e]] if e < len(kept) else None
    else:
        is_down = fused_kind(st, name) == "down"
        widths = kept if (len(shape) == 3 and int(shape[0]) == len(kept)) else None
    mat = [int(d) for d in shape[-2:]]
    halves = 1 if is_down else mat[0] // full
    if widths is None or (mat[1] != full if is_down else (mat[0] != halves * full or halves not in (1, 2))):
        raise AutoMapError(
            f"clean-dead plan layer {key}: tensor {name} {shape} does not match {len(kept)} experts of width {full}")
    return [[mat[0], w] if is_down else [halves * w, mat[1]] for w in widths]


def inspect_model(model_dir: Path, model_settings: str | None = None, *, fmt: str = "2.0",
                  clean_dead_plan: dict | None = None) -> dict:
    """Inspect ``config.json`` + safetensors headers only and build allocation units & memory metadata."""
    cd_layers = _clean_dead_layers(clean_dead_plan)
    cd_seen: set[str] = set()
    cd_full_params = cd_kept_params = 0
    cd_mtp_removed = 0
    if fmt not in ("2.0", "2.0-dev"):
        raise AutoMapError(f"--format {fmt!r}: expected '2.0' or '2.0-dev'")
    scale_bpr = 4
    model_dir = Path(model_dir)
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise AutoMapError(f"{model_dir}: config.json not found")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    from fitq.format.blockfp import normalize_packed_mxfp4
    tensors = read_safetensors_headers(model_dir)
    normalize_packed_mxfp4(tensors, model_dir)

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

    from fitq.format.blockfp import normalize_packed_nvfp4
    normalize_packed_nvfp4(tensors, cfg)

    total_params = 0
    fixed_text_non_head_bytes = 0.0
    replicated_text_vram_bytes = 0.0
    host_table_bytes = 0.0
    host_table_const_bytes = 0.0
    host_table_params = 0
    table_bytes_int8 = 0.0
    table_bytes_exact = 0.0
    table_bytes_packed_20: dict[str, float] = {c: 0.0 for c in _PACKED_TABLE_CODES_20}
    table_source_dtypes: set[str] = set()
    vision_bytes_exact = 0.0
    vision_bytes_int8 = 0.0
    vision_bytes_int8row = 0.0
    vision_vram_bytes_int8 = 0.0
    vision_bytes_packed: dict[str, float] = {c: 0.0 for c in _VISION_PACKED_CODES_20}
    vision_vram_bytes_packed: dict[str, float] = {c: 0.0 for c in _VISION_PACKED_CODES_20}
    mtp_core_bytes_exact = 0.0
    mtp_core_bytes_int8 = 0.0
    mtp_core_bytes_packed: dict[str, float] = {c: 0.0 for c in _DRAFTER_PACKED_CODES_20}
    mtp_exp_bytes_exact = 0.0
    mtp_exp_bytes_int8 = 0.0
    mtp_exp_bytes_packed: dict[str, float] = {c: 0.0 for c in _DRAFTER_EXPERTS_PACKED_CODES_20}
    has_vision = False
    has_mtp = False
    has_mtp_experts = False
    has_table = False
    exact_growth: Counter[str] = Counter()   # part -> bytes that exact storage adds to the source size
    role_params: Counter[str] = Counter()
    layer_params: Counter[int] = Counter()
    max_linear_dim = 0

    embed_shape: list[int] | None = None
    embed_bytes_int8 = 0.0
    embed_bytes_exact = 0.0
    embed_bytes_packed_20: dict[str, float] = {c: 0.0 for c in _PACKED_TABLE_CODES_20}
    lm_head_shape: list[int] | None = None
    lm_head_key: str | None = None
    pinned_non16_exact: list[str] = []
    pinned_non16_info: dict[str, tuple[str | None, list[int]]] = {}   # name -> (settings role, shape)

    # dense_items[(layer, layer_pfx, local_mod)] = (role, key, numel, out_rows, in_dim, st_role_eff, ckpt_b, is_bfp_16)
    dense_items: dict[tuple[int, str, str], tuple[str, str, int, int, int, str, float, bool]] = {}
    # expert_items[(layer, map_key)] = [numel, out_rows, n_exp_seen, in_dim]
    expert_items: dict[tuple[int, str], list[int]] = {}
    protect_role_ckpt_bytes: dict[str, float] = {}
    orig_model_bytes = 0.0
    max_layer = -1

    for name, meta in sorted(tensors.items()):
        raw_shape = meta["shape"]
        dtype = meta["dtype"]
        if _is_quant_scale_sidecar(name, tensors):
            orig_model_bytes += float(mem.tensor_storage_bytes(raw_shape, "exact", dtype=dtype))
            continue   # not written: exact_stored_bytes(weight) covers a weight and its scales
        shape = _effective_weight_shape(name, raw_shape, dtype, tensors)
        numel = math.prod(shape) if shape else 0
        if numel <= 0:
            continue
        tensor_ckpt_b = float(mem.tensor_storage_bytes(raw_shape, "exact", dtype=dtype))
        orig_model_bytes += tensor_ckpt_b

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
            pinned_non16_info[name] = (st_role, [int(s) for s in shape])

        total_params += numel
        role_params[role] += numel
        is_host_only = (
            role in ("table", "vision", "mtp")
            or st_role == "table_const"
            or (st is not None and st.host_side(name))
        )
        if layer is not None and not is_host_only:
            layer_params[layer] += numel

        if not mappable or layer is None or layer_pfx is None:
            # Always compute FITQ target storage from shape (NEVER assuming source checkpoint is 2B BF16!)
            if role == "embed":
                embed_shape = list(shape)
                emb_b = float(mem.tensor_storage_bytes(shape, rules.EMBEDDING_DEFAULT))
                emb_b_exact = exact_stored_bytes(name, tensors)
                embed_bytes_int8 += emb_b
                embed_bytes_exact += emb_b_exact
                for c_emb in _PACKED_TABLE_CODES_20:
                    embed_bytes_packed_20[c_emb] += float(
                        mem.tensor_storage_bytes(
                            shape, "packedrow", bits=float(CODES_20[c_emb]["bits"]),
                        )
                    )
                fixed_text_non_head_bytes += emb_b
                replicated_text_vram_bytes += emb_b
            elif role == "lm_head":
                lm_head_shape = list(shape)
                lm_head_key = name[:-len(".weight")] if name.endswith(".weight") else name
            elif role == "vision":
                has_vision = True
                b_ex = exact_stored_bytes(name, tensors)
                vision_bytes_exact += b_ex
                exact_growth["vision"] += _exact_growth_bytes(name, tensors)
                is_2d_w = name.endswith(".weight") and len(shape) == 2
                is_16_w = is_2d_w and (int(shape[0]) % 16 == 0) and (int(shape[1]) % 16 == 0)
                if is_2d_w:
                    vision_bytes_int8row += float(mem.tensor_storage_bytes(shape, "int8row"))
                else:
                    vision_bytes_int8row += b_ex
                if is_16_w:
                    vision_bytes_int8 += float(mem.tensor_storage_bytes(shape, "plain8", scale_bytes_per_row=scale_bpr))
                    vision_vram_bytes_int8 += float(mem.tensor_storage_bytes(shape, "plain8", scale_bytes_per_row=scale_bpr))
                    for c_v in _VISION_PACKED_CODES_20:
                        bv = float(
                            mem.tensor_storage_bytes(
                                shape, "packed", bits=float(CODES_20[c_v]["bits"]),
                                scale_bytes_per_row=scale_bpr, include_out_signs=False,
                            )
                        )
                        vision_bytes_packed[c_v] += bv
                        vision_vram_bytes_packed[c_v] += bv
                else:
                    vision_bytes_int8 += b_ex
                    vision_vram_bytes_int8 += b_ex
                    for c_v in _VISION_PACKED_CODES_20:
                        vision_bytes_packed[c_v] += b_ex
                        vision_vram_bytes_packed[c_v] += b_ex
            elif role == "mtp":
                has_mtp = True
                b_m_ex = exact_stored_bytes(name, tensors)
                exact_growth["mtp"] += _exact_growth_bytes(name, tensors)
                is_mtp_exp = (st_role == "mtp_experts" and st_kind == "packed") or (
                    st_role is None and st_kind == "packed" and ".experts." in name.lower()
                )
                if is_mtp_exp:
                    has_mtp_experts = True
                    mtp_exp_bytes_exact += b_m_ex
                    cd_shapes = _clean_dead_mtp_shapes(name, shape, st, cd_layers, fused_kind)
                    if cd_shapes is not None:
                        cd_mtp_removed += numel - sum(math.prod(s_m) for s_m in cd_shapes)
                        for s_m in cd_shapes:
                            mtp_exp_bytes_int8 += float(
                                mem.tensor_storage_bytes(s_m, "plain8", scale_bytes_per_row=scale_bpr, include_out_signs=True)
                            )
                            for c_m in _DRAFTER_EXPERTS_PACKED_CODES_20:
                                mtp_exp_bytes_packed[c_m] += float(
                                    mem.tensor_storage_bytes(
                                        s_m, "packed", bits=float(CODES_20[c_m]["bits"]),
                                        scale_bytes_per_row=scale_bpr, include_out_signs=True,
                                    )
                                )
                    else:
                        mtp_exp_bytes_int8 += float(
                            mem.tensor_storage_bytes(shape, "plain8", scale_bytes_per_row=scale_bpr, include_out_signs=True)
                        )
                        for c_m in _DRAFTER_EXPERTS_PACKED_CODES_20:
                            mtp_exp_bytes_packed[c_m] += float(
                                mem.tensor_storage_bytes(
                                    shape, "packed", bits=float(CODES_20[c_m]["bits"]),
                                    scale_bytes_per_row=scale_bpr, include_out_signs=True,
                                )
                            )
                else:
                    mtp_core_bytes_exact += b_m_ex
                    if st_kind == "packed":
                        mtp_core_bytes_int8 += float(
                            mem.tensor_storage_bytes(shape, "plain8", scale_bytes_per_row=scale_bpr, include_out_signs=True)
                        )
                        for c_m in _DRAFTER_PACKED_CODES_20:
                            mtp_core_bytes_packed[c_m] += float(
                                mem.tensor_storage_bytes(
                                    shape, "packed", bits=float(CODES_20[c_m]["bits"]),
                                    scale_bytes_per_row=scale_bpr, include_out_signs=True,
                                )
                            )
                    else:
                        mtp_core_bytes_int8 += b_m_ex
                        for c_m in _DRAFTER_PACKED_CODES_20:
                            mtp_core_bytes_packed[c_m] += b_m_ex
            elif role == "table":
                # Host-side lookup table (PLE/Engram): 0 GPU VRAM; user selects via --table
                has_table = True
                table_source_dtypes.add(str(dtype))
                tb_int8 = float(mem.tensor_storage_bytes(shape, "int8row"))
                tb_ex = exact_stored_bytes(name, tensors)
                table_bytes_int8 += tb_int8
                table_bytes_exact += tb_ex
                for c_tbl in _PACKED_TABLE_CODES_20:
                    table_bytes_packed_20[c_tbl] += float(
                        mem.tensor_storage_bytes(
                            shape, "packedrow", bits=float(CODES_20[c_tbl]["bits"]),
                        )
                    )
                host_table_bytes += tb_int8
                host_table_params += numel
            elif st_role == "table_const" or (st is not None and st.host_side(name)):
                hc_b = exact_stored_bytes(name, tensors)
                host_table_const_bytes += hc_b
                host_table_bytes += hc_b
                host_table_params += numel
            else:
                ex_b = exact_stored_bytes(name, tensors)
                exact_growth["text"] += _exact_growth_bytes(name, tensors)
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
            st_r_key = st_role if st_role is not None else role
            protect_role_ckpt_bytes[st_r_key] = protect_role_ckpt_bytes.get(st_r_key, 0.0) + tensor_ckpt_b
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
            st_r_key = st_role if st_role is not None else role
            protect_role_ckpt_bytes[st_r_key] = protect_role_ckpt_bytes.get(st_r_key, 0.0) + tensor_ckpt_b
            key = name[:-len(".weight")] if name.endswith(".weight") else name
            local_mod = key[len(layer_pfx):] if key.startswith(layer_pfx) else key
            out_rows = shape[0] if len(shape) >= 2 else 0
            in_dim = shape[1] if len(shape) >= 2 else 0
            is_bfp = (
                any(sc in tensors for sc in (f"{name}_scale", f"{name}_scale_inv", f"{name}_scales", f"{name}.scale"))
                or dtype.upper() in ("U8", "UINT8", "I8", "INT8", "F8_E4M3", "F8_E5M2")
            )
            is_bfp_16 = bool(is_bfp and len(shape) == 2 and int(shape[0]) % 16 == 0 and int(shape[1]) % 16 == 0)
            dense_items[(layer, layer_pfx, local_mod)] = (
                role, key, numel, out_rows, in_dim, st_r_key, tensor_ckpt_b, is_bfp_16,
            )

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
    lm_head_plain8_kind = "plain8" if lm_head_16_aligned else "int8row"
    lm_head_bytes_plain8 = (
        float(mem.tensor_storage_bytes(lm_head_shape, lm_head_plain8_kind)) if lm_head_shape is not None else 0.0
    )
    if lm_head_shape is not None and lm_head_plain8_kind == "plain8" and scale_bpr != 2:
        lm_head_bytes_plain8 += float(int(lm_head_shape[0]) * (scale_bpr - 2))
    if lm_head_shape is None:
        lm_head_bytes_fast = 0.0
    elif lm_head_default_kind == "int8row":
        lm_head_bytes_fast = float(mem.tensor_storage_bytes(lm_head_shape, "int8row"))
    elif lm_head_default_kind == "plain8":
        lm_head_bytes_fast = lm_head_bytes_plain8
    else:
        lm_head_bytes_fast = float(
            mem.tensor_storage_bytes(
                lm_head_shape,
                "packed",
                bits=float(rules.WIDTH_BITS[lm_head_default_kind]),
                scale_bytes_per_row=scale_bpr,
            )
        )
    fixed_text_vram_bytes = fixed_text_non_head_bytes + lm_head_bytes_fast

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
    fused_gate_up_dims: list[int] = []

    in_signs_bytes = 0.0
    protect_unit_members: dict[str, list[dict[str, Any]]] = {}
    grouped_dense: dict[tuple[int, str, tuple[str, ...]], list[tuple[str, str, int, int, str, int, str, float, bool]]] = {}
    for (layer, layer_pfx, local_mod), (role, key, numel, out_rows, in_dim, st_r_key, ckpt_b, is_bfp_16) in sorted(dense_items.items()):
        grp = group_of_local.get(local_mod, (local_mod,))
        grouped_dense.setdefault((layer, layer_pfx, grp), []).append(
            (role, key, numel, out_rows, local_mod, in_dim, st_r_key, ckpt_b, is_bfp_16)
        )

    for (layer, _lpfx, grp), members in sorted(grouped_dense.items()):
        roles = [m[0] for m in members]
        role = max(roles, key=lambda r: role_weights.get(r, 1.0))
        keys = tuple(sorted(m[1] for m in members))
        numel = sum(m[2] for m in members)
        out_rows = sum(m[3] for m in members)
        in_dim = max(m[5] for m in members)
        out_signs_b = sum(mem.sign_vector_bytes(m[3]) for m in members)
        in_signs_bytes += float(mem.sign_vector_bytes(in_dim))
        tp_spec = st.caps.tp_spec if st is not None else None
        is_col = any(is_tp_col_sharded(f"L{layer}.in.{m[4]}", tp_spec=tp_spec) for m in members)
        if is_col and in_dim > 0:
            col_sharded_dims.append(in_dim)
        for m in members:
            if is_tp_row_sharded(f"L{layer}.out.{m[4]}", tp_spec=tp_spec) and m[3] > 0:
                if is_fused_gate_up_name(m[4]):
                    fused_gate_up_dims.append(m[3])
                else:
                    row_sharded_dims.append(m[3])
        dm = _depth_multiplier(layer, n_layers)
        p_mult = loop_passes.get(layer, 1)
        # M1: Output projection boost covers down_proj, Mixtral w2, and GPT/Falcon fc2
        sub_mult = 1.12 if (role in ("mlp", "shared") and any(t in m[4] for m in members for t in ("down_proj", ".w2", "w2.", "fc2"))) else 1.0
        # M2: Super-linear looped pass scaling (passes**1.4 for attn/linear_attn, passes**1.2 for mlp/shared)
        pass_scale = (float(p_mult) ** 1.4) if role in ("attn", "linear_attn") else (float(p_mult) ** 1.2)
        imp = role_weights.get(role, 1.0) * moe_always_read_boost * dm * sub_mult * pass_scale
        uid = f"L{layer}.{grp[0]}"
        protect_unit_members[uid] = [
            {
                "st_role": m[6],
                "key": m[1],
                "numel": int(m[2]),
                "out_rows": int(m[3]),
                "in_dim": int(m[5]),
                "ckpt_bytes": float(m[7]),
                "is_blockfp_16": bool(m[8]),
            }
            for m in members
        ]
        units.append(AllocUnit(
            uid=uid, layer=layer, role=role, keys=keys, numel=numel, out_rows=out_rows,
            importance=imp, is_expert=False, passes=p_mult, in_dim=in_dim, is_col_sharded=is_col,
            scale_bytes_per_row=scale_bpr, out_signs_bytes=out_signs_b,
        ))

    experts_gated_cfg = bool((st.arch.get("experts") or {}).get("gated", True)) if (st is not None and isinstance(st.arch, dict)) else True
    down_in_by_layer: dict[int, int] = {
        lay: in_d for (lay, mk), (_n, _or, _c, in_d, _ei) in expert_items.items() if mk.endswith(".down") and in_d > 0
    }
    for (layer, mkey), (numel, out_rows, _cnt, in_dim, _eids) in sorted(expert_items.items()):
        dm = _depth_multiplier(layer, n_layers)
        p_mult = loop_passes.get(layer, 1)
        is_down = mkey.endswith(".down")
        n_exp_u = max(1, int(_cnt))
        per_exp_out = out_rows // n_exp_u
        out_signs_b = n_exp_u * mem.sign_vector_bytes(per_exp_out)
        cd_l = cd_layers.get(str(layer))
        exp_numels: tuple[int, ...] | None = None
        exp_overheads: tuple[int, ...] | None = None
        if cd_l is not None:
            # Experts of different widths: a down matrix keeps kept_e columns (and as many input sign bits), a gate /
            # up matrix kept_e rows per half (and as many row scales and output sign bits).
            cd_seen.add(str(layer))
            full_w, kept_w = cd_l["full"], cd_l["kept"]
            halves = 1 if is_down else per_exp_out // full_w
            if (
                len(kept_w) != n_exp_u or out_rows != n_exp_u * per_exp_out or numel != out_rows * in_dim
                or (in_dim != full_w if is_down else (per_exp_out != halves * full_w or halves not in (1, 2)))
            ):
                raise AutoMapError(
                    f"clean-dead plan layer {layer}: {len(kept_w)} experts of width {full_w} do not match the "
                    f"checkpoint headers of {mkey} ({n_exp_u} experts, {per_exp_out} rows x {in_dim} columns each)"
                )
            cd_full_params += numel
            if is_down:
                exp_numels = tuple(per_exp_out * w for w in kept_w)
                exp_overheads = (per_exp_out * scale_bpr + mem.sign_vector_bytes(per_exp_out),) * n_exp_u
                in_signs_bytes += float(sum(mem.sign_vector_bytes(w) for w in kept_w))
            else:
                exp_numels = tuple(halves * w * in_dim for w in kept_w)
                exp_overheads = tuple(halves * w * scale_bpr + mem.sign_vector_bytes(halves * w) for w in kept_w)
                out_rows = sum(halves * w for w in kept_w)
                out_signs_b = sum(mem.sign_vector_bytes(halves * w) for w in kept_w)
                in_signs_bytes += float(mem.sign_vector_bytes(in_dim))
            numel = sum(exp_numels)
            cd_kept_params += numel
        elif is_down:
            in_signs_bytes += float(n_exp_u * mem.sign_vector_bytes(in_dim))
        else:
            in_signs_bytes += float(mem.sign_vector_bytes(in_dim))
        if is_down and in_dim > 0:
            col_sharded_dims.append(in_dim)
        elif not is_down and out_rows > 0:
            if per_exp_out > 0:
                dn_in = down_in_by_layer.get(layer)
                is_fused_gu = experts_gated_cfg and (dn_in is None or per_exp_out == 2 * dn_in)
                if is_fused_gu:
                    fused_gate_up_dims.append(per_exp_out)
                else:
                    row_sharded_dims.append(per_exp_out)
        sub_mult = 1.15 if is_down else 1.0
        # M2: Super-linear looped pass scaling for experts (passes**1.2)
        pass_scale = float(p_mult) ** 1.2
        imp = role_weights["experts"] * dm * sub_mult * pass_scale
        uid = f"L{layer}.experts.{'down' if is_down else 'gate_up'}"
        units.append(AllocUnit(
            uid=uid, layer=layer, role="experts", keys=(mkey,), numel=numel, out_rows=out_rows,
            importance=imp, is_expert=True, passes=p_mult, in_dim=in_dim, is_col_sharded=is_down,
            scale_bytes_per_row=scale_bpr,
            expert_kind="down" if is_down else "gate_up",
            out_signs_bytes=out_signs_b,
            expert_numels=exp_numels, expert_overheads=exp_overheads,
        ))

    if not units:
        raise AutoMapError(f"{model_dir}: no mappable transformer weight tensors found in safetensors headers")
    cd_missing = sorted(k for k in cd_layers if k.isdigit() and int(k) < n_layers and k not in cd_seen)
    if cd_missing:
        raise AutoMapError(
            f"clean-dead plan names routed experts in layer(s) {', '.join(cd_missing)}, which the checkpoint headers "
            "do not have (the plan belongs to another model)"
        )

    lm_head_unit: AllocUnit | None = None
    if lm_head_shape is not None and len(lm_head_shape) >= 2:
        if lm_head_default_kind != "int8row":
            in_signs_bytes += float(mem.sign_vector_bytes(int(lm_head_shape[1])))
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
            scale_bytes_per_row=scale_bpr,
            out_signs_bytes=0,
        )

    fixed_text_non_head_bytes += in_signs_bytes
    fixed_text_vram_bytes += in_signs_bytes
    replicated_text_vram_bytes += in_signs_bytes

    from fitq.convert.settings import compute_carry_spec

    max_layer_p = max(layer_params.values(), default=0)
    carry = compute_carry_spec(cfg, st, n_layers)
    hc_mult = carry.hc_mult
    n_apps = carry.n_apps
    has_history = carry.has_history
    carry_mult = carry.carry_mult

    onesided_set = set(getattr(st, "onesided", ()) or ()) if st is not None else set()
    hout_dense_matrix_bytes = sum(
        (int(out_rows) * (int(out_rows) + 1) // 2) * 4
        for (_lay, _lpfx, local_mod), (_role, _key, _numel, out_rows, _in_dim, _sr, _cb, _bfp) in dense_items.items()
        if int(out_rows) > 0 and local_mod not in onesided_set
    )

    return {
        "model_dir": str(model_dir), "model_settings": st.name if st is not None else None,
        "settings": st, "config": cfg, "n_layers": n_layers, "n_apps": n_apps,
        "hc_mult": hc_mult, "has_history": has_history, "carry_mult": carry_mult,
        "hidden_size": hidden_size, "is_moe": is_moe, "topk": topk, "n_experts": n_experts,
        "loop_passes": loop_passes, "total_params": total_params,
        "orig_model_bytes": orig_model_bytes, "hout_dense_matrix_bytes": hout_dense_matrix_bytes,
        "mapped_params": sum(u.numel for u in units),
        "fixed_text_vram_bytes": fixed_text_vram_bytes,
        "fixed_text_non_head_bytes": fixed_text_non_head_bytes,
        "in_signs_bytes": in_signs_bytes,
        "out_signs_bytes": float(sum(u.out_signs_bytes for u in units)),
        "replicated_text_vram_bytes": replicated_text_vram_bytes, "embed_shape": embed_shape,
        "embed_bytes_by_mode": {"int8": embed_bytes_int8, "int8row": embed_bytes_int8, **embed_bytes_packed_20, "exact": embed_bytes_exact},
        "lm_head_shape": lm_head_shape, "lm_head_16_aligned": lm_head_16_aligned,
        "lm_head_default_kind": lm_head_default_kind, "lm_head_key": lm_head_key,
        "lm_head_unit": lm_head_unit, "lm_head_bytes_plain8": lm_head_bytes_plain8,
        "lm_head_bytes_fast": lm_head_bytes_fast,
        "protect_role_ckpt_bytes": protect_role_ckpt_bytes, "exact_growth_bytes": dict(exact_growth),
        "protect_unit_members": protect_unit_members,
        "tied_embeddings": tied_lm_head_added, "host_table_bytes": host_table_bytes,
        "host_table_const_bytes": host_table_const_bytes, "host_table_params": host_table_params,
        "table_source_dtypes": sorted(table_source_dtypes),
        "table_bytes_by_mode": {"int8": table_bytes_int8, "int8row": table_bytes_int8, **table_bytes_packed_20, "exact": table_bytes_exact},
        "has_table": has_table, "table_mode": rules.TABLE_DEFAULT if has_table else None,
        "has_vision": has_vision, "has_mtp": has_mtp, "has_mtp_experts": has_mtp_experts,
        "vision_bytes_by_mode": {
            "omit": 0.0, **vision_bytes_packed, "int8": vision_bytes_int8, "int8row": vision_bytes_int8row,
            "plain8": vision_bytes_int8, "exact": vision_bytes_exact,
        },
        "vision_vram_bytes_by_mode": {
            "omit": 0.0, **vision_vram_bytes_packed, "int8": vision_vram_bytes_int8, "int8row": vision_vram_bytes_int8,
            "plain8": vision_vram_bytes_int8, "exact": vision_bytes_exact,
        },
        "mtp_core_bytes_by_mode": {
            "omit": 0.0, "keep": mtp_core_bytes_packed[rules.DRAFTER_DEFAULT],
            **mtp_core_bytes_packed, "int8": mtp_core_bytes_int8, "plain8": mtp_core_bytes_int8,
            "exact": mtp_core_bytes_exact, "asshipped": mtp_core_bytes_exact, "packed4": mtp_core_bytes_packed["fq4"],
        },
        "mtp_experts_bytes_by_mode": {
            "omit": 0.0, "keep": mtp_exp_bytes_packed[rules.DRAFTER_DEFAULT],
            **mtp_exp_bytes_packed, "int8": mtp_exp_bytes_int8, "plain8": mtp_exp_bytes_int8,
            "exact": mtp_exp_bytes_exact, "asshipped": mtp_exp_bytes_exact, "packed4": mtp_exp_bytes_packed["fq4"],
        },
        "mtp_bytes_by_mode": {
            "omit": 0.0, "keep": mtp_core_bytes_packed[rules.DRAFTER_DEFAULT] + mtp_exp_bytes_packed[rules.DRAFTER_DEFAULT],
            **{c: mtp_core_bytes_packed[c] + mtp_exp_bytes_packed[c] for c in _DRAFTER_PACKED_CODES_20},
            "int8": mtp_core_bytes_int8 + mtp_exp_bytes_int8, "plain8": mtp_core_bytes_int8 + mtp_exp_bytes_int8,
            "exact": mtp_core_bytes_exact + mtp_exp_bytes_exact, "asshipped": mtp_core_bytes_exact + mtp_exp_bytes_exact,
            "packed4": mtp_core_bytes_packed["fq4"] + mtp_exp_bytes_packed["fq4"],
        },
        "fixed_bytes": fixed_text_vram_bytes + host_table_bytes + vision_bytes_packed[rules.VISION_DEFAULT],
        "pinned_non16_exact": pinned_non16_exact, "pinned_non16_info": pinned_non16_info,
        "col_sharded_dims": sorted(set(col_sharded_dims)), "row_sharded_dims": sorted(set(row_sharded_dims)),
        "fused_gate_up_dims": sorted(set(fused_gate_up_dims)),
        "max_layer_params": max_layer_p, "max_linear_dim": max_linear_dim,
        "role_params": dict(sorted(role_params.items())), "units": units,
        **({"clean_dead": {
            "mode": str(clean_dead_plan.get("mode")),
            "layers": len(cd_seen),
            "experts_narrowed": sum(sum(w < cd_layers[k]["full"] for w in cd_layers[k]["kept"]) for k in cd_seen),
            "expert_params_full": int(cd_full_params), "expert_params_kept": int(cd_kept_params),
            "mapped_params_full": int(sum(u.numel for u in units) + cd_full_params - cd_kept_params),
            "drafter_params_removed": int(cd_mtp_removed),
        }} if (cd_seen or cd_mtp_removed) else {}),
    }



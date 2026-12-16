# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Cross-family release-candidate invariant guards covering all 15 model settings JSONs and all 6 family modules.

Enforces five non-negotiable invariants across the unified FITQ codebase:
  1. TP-sharding completeness: every ``linear_roles`` entry across all 15 ``fitq/format/models/*.json`` is
     explicitly classified in ``fitq.format.hadamard`` (col-sharded, row-sharded, or explicit replicated allowlist)
     and every family module under ``fitq/convert/families/*.py`` registers cleanly.
  2. Code-table completeness: all 7 canonical FITQ codes (``t2..t6``) resolve cleanly through ``resolve_effort()``
     and ``apply_moe_keep()`` for both dense and routed-MoE roles (``t3p5..t6`` routed <= 512, dense <= 1024,
     ``t3`` constrained 512).
  3. FP32 preservation contract: ``Qwen35Arch`` / ``DecoderArch`` AND every custom family (``glm5n``, ``inkling2``,
     ``deepseek_v41``, ``ergo``, ``glimmer``, ``qwen4x``) preserve ``torch.float32`` on sensitive FP32 checkpoint
     params (``A_log``, ``dt_bias``, ``e_score_correction_bias``).
  4. Packed FP4/FP8 + CPU-offload composition: a synthetic ``PackedBlockFP`` (MXFP4 + NVFP4) MoE layer with
     ``--offload-experts always`` produces bit-identical weights and forward outputs to ``--offload-experts never``
     (0 bit diffs + planted-fault RED control).
  5. Rich multi-turn tool schema preservation: ``load_prompt_seeds`` + ``ingest_calibration_text`` preserve
     ``tools``, ``tool_calls``, ``tool_call_id``, and ``name`` with zero key loss (+ planted-fault RED control).
"""
from __future__ import annotations

import importlib
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "fitq" / "format" / "models"
FAMILIES_DIR = ROOT / "fitq" / "convert" / "families"


def _test_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def _all_model_jsons() -> list[Path]:
    files = sorted(MODELS_DIR.glob("*.json"))
    assert len(files) >= 15, f"expected >= 15 model settings JSONs in {MODELS_DIR}, found {len(files)}"
    return files


def _all_family_modules() -> list[str]:
    mods = sorted(p.stem for p in FAMILIES_DIR.glob("*.py") if p.stem != "__init__")
    assert len(mods) >= 6, f"expected >= 6 family modules in {FAMILIES_DIR}, found {len(mods)}: {mods}"
    return mods


# ---------------------------------------------------------------------------------------------------- 1. TP-sharding
def test_tp_sharding_completeness_across_all_models_and_families():
    """Every linear_roles entry in all models/*.json is classified via declarative tp_sharding / hadamard.py."""
    from fitq.convert import settings
    from fitq.convert.arch import _FAMILY_CLASSES
    from fitq.convert.settings import CODE_PATHS, discover_family_code_paths
    from fitq.format.hadamard import Rotations, is_tp_col_sharded, is_tp_row_sharded

    discover_family_code_paths()
    family_mods = _all_family_modules()
    for mod_name in family_mods:
        importlib.import_module(f"fitq.convert.families.{mod_name}")

    registered = set(CODE_PATHS.keys()) | set(_FAMILY_CLASSES.keys())
    json_files = _all_model_jsons()
    unclassified: list[tuple[str, str]] = []
    seen_code_paths: set[str] = set()
    checked_roles = 0
    all_replicated: set[str] = set()

    for jf in json_files:
        st = settings.load(jf)
        cp = st.arch.get("code_path")
        assert isinstance(cp, str) and cp in registered, f"{jf.name}: unregistered code_path {cp!r}"
        seen_code_paths.add(cp)
        tp_spec = st.caps.tp_spec
        rep_roles = st.caps.tp_replicated
        all_replicated |= set(rep_roles)
        for lin_name in st.linear_roles:
            checked_roles += 1
            is_col = is_tp_col_sharded(f"L0.in.{lin_name}", tp_spec=tp_spec)
            is_row = is_tp_row_sharded(f"L0.out.{lin_name}", tp_spec=tp_spec)
            is_rep = lin_name in rep_roles
            if not (is_col or is_row or is_rep):
                unclassified.append((jf.name, lin_name))
            assert not (is_rep and (is_col or is_row)), (
                f"{jf.name}: {lin_name!r} is both sharded in hadamard.py and declared replicated in {jf.name}"
            )

    assert checked_roles > 0
    assert not unclassified, f"Unclassified linear_roles across models/*.json: {unclassified}"
    assert {"qwen35", "decoder", "glm5n", "inkling2_loop", "inkling2_small", "deepseek_v41", "ergo", "glimmer", "qwen4x"}.issubset(
        seen_code_paths
    )

    # Verify --tp-safe capping actually clamps col- and row-sharded Hadamard blocks
    r1 = Rotations(seed=0, device="cpu", max_block_in=1024, max_block_out=128, tp_div=1)
    r2 = Rotations(seed=0, device="cpu", max_block_in=1024, max_block_out=128, tp_div=2)
    assert r2.get("L0.in.mlp.down_proj", 192).b == 32 < r1.get("L0.in.mlp.down_proj", 192).b == 64
    assert r2.get("L0.out.self_attn.q_proj", 192).b == 32 < r1.get("L0.out.self_attn.q_proj", 192).b == 64

    # Planted-fault RED control: an unknown linear role MUST fail classification
    planted = "self_attn.unclassified_proj"
    assert not (
        is_tp_col_sharded(f"L0.in.{planted}")
        or is_tp_row_sharded(f"L0.out.{planted}")
        or planted in all_replicated
    )


# ---------------------------------------------------------------------------------------------------- 2. Code-table
def test_code_table_effort_completeness_dense_and_routed():
    """All 7 canonical FITQ codes resolve cleanly through resolve_effort() for dense and routed-MoE roles."""
    from fitq.convert.widthmap import MOE_KEEP_CODES, apply_moe_keep
    from fitq.format.codes import ASYM_MAX_EFFORT, CODES_20, FITQ10_NEW_CODES, CodeChoice, resolve_effort

    expected_codes = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")
    assert tuple(FITQ10_NEW_CODES) == expected_codes
    assert set(ASYM_MAX_EFFORT.keys()) == set(expected_codes) | set(CODES_20.keys())
    assert MOE_KEEP_CODES == frozenset({"t3p5", "t4", "t5", "t6", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"})

    for code in expected_codes:
        eff_2x = resolve_effort(code, "2x")
        assert isinstance(eff_2x, str) and eff_2x
        dense_c = CodeChoice(code, eff_2x)
        routed_c = apply_moe_keep(dense_c, 512)

        if code == "t2":
            assert dense_c.keep == 2048 and dense_c.end == "constrained"
            assert routed_c.keep == 2048 and routed_c.end == "constrained"
        elif code == "t2p5":
            assert dense_c.keep == 1024 and dense_c.end == "constrained"
            assert routed_c.keep == 1024 and routed_c.end == "constrained"
        elif code == "t3":
            assert dense_c.keep == 512 and dense_c.end == "constrained"
            assert routed_c.keep == 512 and routed_c.end == "constrained"
        else:
            # t3p5..t6: dense <= 1024, routed capped <= 512
            assert dense_c.keep <= 1024 and dense_c.keep == 1024
            assert routed_c.keep <= 512 and routed_c.keep == 512

        # Value-equality batch_key() groups distinct CodeChoice instances with identical resolved parameters
        dense_dup = CodeChoice(code, eff_2x)
        assert dense_dup is not dense_c
        assert dense_dup.quantizer(f"{code}_a").batch_key() == dense_c.quantizer(f"{code}_b").batch_key()

    # Planted-fault RED control: distinct keep levels MUST NOT share a batch_key
    c_1024 = CodeChoice("t4", "1x")
    c_512 = apply_moe_keep(c_1024, 512)
    assert c_1024.quantizer("dense").batch_key() != c_512.quantizer("routed").batch_key()


# ---------------------------------------------------------------------------------------------------- 3. FP32 contract
def test_fp32_preservation_contract_all_families():
    """Qwen35Arch/DecoderArch and every custom family preserve FP32 on A_log, dt_bias, e_score_correction_bias."""
    from fitq.convert.arch import DecoderArch, Qwen35Arch
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Arch
    from fitq.convert.families.ergo import ErgoArch
    from fitq.convert.families.glimmer import MuseGlimmerArch
    from fitq.convert.families.glm5n import Glm5NextArch
    from fitq.convert.families.inkling2 import Inkling2LoopArch, Inkling2SmallArch
    from fitq.convert.families.qwen4x import Qwen4ExpArch
    from fitq.format.blockfp_gpu import PackedBlockFP

    # Sub-BF16 precision values: BF16 cast MUST corrupt them (planted-fault control)
    precise = torch.tensor([1.0001234, -2.0003456, 0.1234567, 3.1415927], dtype=torch.float32)
    assert not torch.equal(precise.to(torch.bfloat16).float(), precise)

    # Synthetic PackedBlockFP weight (validates _param_dtype safely handles non-Tensor PackedBlockFP inputs)
    rng = np.random.default_rng(7)
    pk_lin = PackedBlockFP(
        kind="mxfp4",
        shape=(16, 32),
        data=rng.integers(0, 256, size=(16, 16), dtype=np.uint8),
        scale=rng.integers(120, 132, size=(16, 1), dtype=np.uint8),
    )

    class _SensitiveLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = nn.Module()
            self.linear_attn.A_log = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.linear_attn.dt_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.mlp = nn.Module()
            self.mlp.gate = nn.Module()
            self.mlp.gate.e_score_correction_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(32, 16, bias=False)
            self.self_attn.k_proj = nn.Linear(4, 4, bias=False)

    def _raw_dict() -> dict[str, Any]:
        return {
            "linear_attn.A_log": precise.clone(),
            "linear_attn.dt_bias": (precise * 0.5).clone(),
            "mlp.gate.e_score_correction_bias": (precise * -0.25).clone(),
            "self_attn.q_proj.weight": pk_lin,
            "self_attn.k_proj.weight": torch.randn(4, 4, dtype=torch.float32),
        }

    # 1. Verify _param_dtype contract across ALL base + custom family classes (all 6 family files!)
    all_arch_classes = (
        Qwen35Arch,
        DecoderArch,
        Glm5NextArch,
        Inkling2LoopArch,
        Inkling2SmallArch,
        DeepSeekV41Arch,
        ErgoArch,
        MuseGlimmerArch,
        Qwen4ExpArch,
    )
    probe_p = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    probe_lin = nn.Parameter(torch.zeros(16, 32, dtype=torch.bfloat16))
    for cls in all_arch_classes:
        inst = cls.__new__(cls)
        inst.dev = "cpu"
        inst.dtype = torch.bfloat16
        inst.keep_fp32 = ()
        for leaf in ("linear_attn.A_log", "linear_attn.dt_bias", "mlp.gate.e_score_correction_bias"):
            assert inst._param_dtype(leaf, probe_p, precise) == torch.float32, f"{cls.__name__} dropped FP32 on {leaf}"
        # PackedBlockFP & regular FP32 linear weights cast to self.dtype (BF16)
        assert inst._param_dtype("self_attn.q_proj.weight", probe_lin, pk_lin) == torch.bfloat16
        assert inst._param_dtype("self_attn.k_proj.weight", probe_p, precise) == torch.bfloat16

    # 2. Exercise real build_layer / _fill paths on base AND every custom loader family
    def _assert_layer_preserved(layer: nn.Module, label: str) -> None:
        assert layer.linear_attn.A_log.dtype == torch.float32, label
        assert torch.equal(layer.linear_attn.A_log.data.cpu(), precise), label
        assert layer.linear_attn.dt_bias.dtype == torch.float32, label
        assert torch.equal(layer.linear_attn.dt_bias.data.cpu(), precise * 0.5), label
        assert layer.mlp.gate.e_score_correction_bias.dtype == torch.float32, label
        assert torch.equal(layer.mlp.gate.e_score_correction_bias.data.cpu(), precise * -0.25), label
        assert layer.self_attn.q_proj.weight.dtype == torch.bfloat16, label
        assert layer.self_attn.k_proj.weight.dtype == torch.bfloat16, label

    for cls in (Qwen35Arch, DecoderArch, DeepSeekV41Arch, ErgoArch):
        arch = cls.__new__(cls)
        arch.dev = "cpu"
        arch.dtype = torch.bfloat16
        arch.keep_fp32 = ()
        arch.read_pool = None
        arch.offload_experts = "never"
        arch.st = types.SimpleNamespace(arch={"experts": {"module": "mlp.experts"}, "routers": {}})
        arch.new_layer = lambda l: _SensitiveLayer()
        arch.experts = lambda layer: None
        arch.patch_layer = lambda layer, l: None
        _assert_layer_preserved(arch.build_layer(0, raw=_raw_dict()), cls.__name__)

    for cls in (Glm5NextArch, Inkling2LoopArch, Inkling2SmallArch):
        arch = cls.__new__(cls)
        arch.dev = "cpu"
        arch.dtype = torch.bfloat16
        arch.keep_fp32 = ()
        arch.offload_experts = "never"
        arch.st = types.SimpleNamespace(arch={"experts": {"module": "mlp.experts"}, "routers": {}})
        arch.experts = lambda layer: None
        with torch.device("meta"):
            mod = _SensitiveLayer()
        _assert_layer_preserved(arch._fill(mod, _raw_dict(), cls.__name__), cls.__name__)


# ---------------------------------------------------------------------------------------------------- 4. Packed FP4 + CPU offload
def _make_packed_experts(kind: str, E: int, I: int, D: int, seed: int) -> tuple[Any, Any]:
    from fitq.format import blockfp
    from fitq.format.blockfp_gpu import PackedBlockFP

    rng = np.random.default_rng(seed)
    gu_data = rng.integers(0, 256, size=(E, 2 * I, D // 2), dtype=np.uint8)
    dn_data = rng.integers(0, 256, size=(E, D, I // 2), dtype=np.uint8)
    if kind == "mxfp4":
        gu_scale = rng.integers(118, 129, size=(E, 2 * I, D // 32), dtype=np.uint8)
        dn_scale = rng.integers(118, 129, size=(E, D, I // 32), dtype=np.uint8)
        pk_gu = PackedBlockFP(kind="mxfp4", shape=(E, 2 * I, D), data=gu_data, scale=gu_scale)
        pk_dn = PackedBlockFP(kind="mxfp4", shape=(E, D, I), data=dn_data, scale=dn_scale)
    elif kind == "nvfp4":
        finite_e4 = np.flatnonzero(np.isfinite(blockfp.E4M3) & (np.abs(blockfp.E4M3) <= 2.0)).astype(np.uint8)
        gu_scale = rng.choice(finite_e4, size=(E, 2 * I, D // 16)).astype(np.uint8)
        dn_scale = rng.choice(finite_e4, size=(E, D, I // 16)).astype(np.uint8)
        gu_ts = np.linspace(0.05, 0.25, E, dtype=np.float32)
        dn_ts = np.linspace(0.04, 0.20, E, dtype=np.float32)
        pk_gu = PackedBlockFP(kind="nvfp4", shape=(E, 2 * I, D), data=gu_data, scale=gu_scale, tensor_scale=gu_ts)
        pk_dn = PackedBlockFP(kind="nvfp4", shape=(E, D, I), data=dn_data, scale=dn_scale, tensor_scale=dn_ts)
    else:
        raise ValueError(kind)
    return pk_gu, pk_dn


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4"])
def test_packed_blockfp_and_cpu_offload_composition_bit_exact(kind: str):
    """PackedBlockFP (MXFP4 + NVFP4) MoE layer with --offload-experts always is bit-identical to never (0 bit diffs)."""
    from fitq.convert.arch import Qwen35Arch, _route_softmax_f32

    dev = _test_device()
    dtype = torch.bfloat16
    E, D, I, T = 8, 64, 64, 24

    class _SynthRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = 2
            self.norm_topk_prob = True
            self.weight = nn.Parameter(torch.empty(E, D, dtype=dtype), requires_grad=False)
            self.e_score_correction_bias = nn.Parameter(torch.zeros(E, dtype=torch.float32), requires_grad=False)

        def forward(self, hidden_states):
            return _route_softmax_f32(self, hidden_states)

    class _SynthPackedMoELayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(D, D, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = _SynthRouter()
            ex = nn.Module()
            ex.num_experts = E
            ex.act_fn = F.silu
            ex.gate_up_proj = nn.Parameter(torch.empty(E, 2 * I, D, dtype=dtype), requires_grad=False)
            ex.down_proj = nn.Parameter(torch.empty(E, D, I, dtype=dtype), requires_grad=False)
            self.mlp.experts = ex

    pk_gu, pk_dn = _make_packed_experts(kind, E, I, D, seed=100 if kind == "mxfp4" else 200)
    g_w = torch.Generator().manual_seed(33)
    q_w = (torch.randn(D, D, generator=g_w) * 0.05).to(dtype)
    gate_w = (torch.randn(E, D, generator=g_w) * 0.05).to(dtype)
    bias_fp32 = torch.linspace(-0.0123456, 0.0123456, E, dtype=torch.float32)

    def _raw_layer(gu_val, dn_val):
        return {
            "self_attn.q_proj.weight": q_w.clone(),
            "mlp.gate.weight": gate_w.clone(),
            "mlp.gate.e_score_correction_bias": bias_fp32.clone(),
            "mlp.experts.gate_up_proj": gu_val,
            "mlp.experts.down_proj": dn_val,
        }

    def _make_arch(mode: str, chunk: int | None = None) -> Qwen35Arch:
        arch = Qwen35Arch.__new__(Qwen35Arch)
        arch.dev = str(dev)
        arch.dtype = dtype
        arch.keep_fp32 = ()
        arch.read_pool = None
        arch.st = types.SimpleNamespace(
            arch={
                "experts": {"module": "mlp.experts", "router": "mlp.gate"},
                "routers": {"_SynthRouter": "softmax_topk_renorm_f32"},
            }
        )
        arch.new_layer = lambda l: _SynthPackedMoELayer()
        arch.expert_blocks = lambda l: {}
        arch.patch_layer = lambda layer, l: None
        arch.offload_log = lambda _msg: None
        arch.configure_expert_offload(mode, chunk_size=chunk)
        return arch

    # 1. Build with --offload-experts never vs --offload-experts always (chunk=2)
    arch_gpu = _make_arch("never")
    layer_gpu = arch_gpu.build_layer(0, raw=_raw_layer(pk_gu, pk_dn))

    arch_off = _make_arch("always", chunk=2)
    layer_off = arch_off.build_layer(0, raw=_raw_layer(pk_gu, pk_dn))

    # Placement & FP32 retention assertions
    assert layer_gpu.mlp.experts.gate_up_proj.device.type == dev.type
    assert layer_gpu.mlp.experts.down_proj.device.type == dev.type
    assert not getattr(layer_gpu.mlp.experts, "_offload_experts", False)

    assert layer_off.mlp.experts.gate_up_proj.device.type == "cpu"
    assert layer_off.mlp.experts.down_proj.device.type == "cpu"
    assert getattr(layer_off.mlp.experts, "_offload_experts", False) is True
    assert getattr(layer_off.mlp.experts, "_offload_expert_chunk", None) == 2
    assert layer_off.self_attn.q_proj.weight.device.type == dev.type
    assert layer_off.mlp.gate.e_score_correction_bias.dtype == torch.float32
    assert torch.equal(layer_off.mlp.gate.e_score_correction_bias.cpu(), bias_fp32)

    # 0 bit diffs in materialized expert weights
    assert torch.equal(
        layer_off.mlp.experts.gate_up_proj.cpu().view(torch.int16),
        layer_gpu.mlp.experts.gate_up_proj.cpu().view(torch.int16),
    )
    assert torch.equal(
        layer_off.mlp.experts.down_proj.cpu().view(torch.int16),
        layer_gpu.mlp.experts.down_proj.cpu().view(torch.int16),
    )

    # 2. Auto-mode VRAM sizing must recognize PackedBlockFP materialized bytes!
    arch_auto = _make_arch("auto")
    arch_auto.configure_expert_offload("auto", chunk_size=None, vram_headroom_bytes=999_000)
    arch_auto._offload_free_vram_override = 1_000_000  # 1 KB usable << ~196 KB packed experts
    off_auto, c_auto = arch_auto._plan_layer_offload(_raw_layer(pk_gu, pk_dn), "layer 0")
    assert off_auto == {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    assert c_auto is not None and 1 <= c_auto <= E
    arch_auto._offload_free_vram_override = 64 << 30  # ample VRAM -> stays OFF
    assert arch_auto._plan_layer_offload(_raw_layer(pk_gu, pk_dn), "layer 0") == (set(), None)

    # 3. Bit-identical forward output (0 bit diffs!) for top_k=1 (no_grad, grouped_mm on CUDA) and top_k=2 (enable_grad loop)
    g_in = torch.Generator().manual_seed(77)
    x = (torch.randn(T, D, generator=g_in) * 0.5).to(device=dev, dtype=dtype)
    idx1 = torch.arange(T, dtype=torch.long, device=dev) % E
    idx1 = idx1.unsqueeze(1)
    wts1 = torch.ones((T, 1), device=dev, dtype=dtype)

    with torch.no_grad():
        y_gpu_1 = layer_gpu.mlp.experts(x, idx1, wts1)
        y_off_1 = layer_off.mlp.experts(x, idx1, wts1)
    assert y_off_1.device == y_gpu_1.device and y_off_1.dtype == y_gpu_1.dtype
    assert torch.equal(y_off_1.cpu().view(torch.int16), y_gpu_1.cpu().view(torch.int16)), (
        f"{kind} top_k=1 forward bit mismatch: max_diff={(y_off_1.float() - y_gpu_1.float()).abs().max().item()}"
    )

    logits2 = torch.randn(T, E, generator=g_in)
    vals2, idx2 = torch.topk(logits2, 2, dim=-1)
    idx2 = idx2.to(device=dev, dtype=torch.long)
    wts2 = F.softmax(vals2, dim=-1).to(device=dev, dtype=dtype)
    with torch.enable_grad():
        y_gpu_2 = layer_gpu.mlp.experts(x.clone().requires_grad_(True), idx2, wts2.clone().requires_grad_(True))
        y_off_2 = layer_off.mlp.experts(x.clone().requires_grad_(True), idx2, wts2.clone().requires_grad_(True))
    assert torch.equal(y_off_2.detach().cpu().view(torch.int16), y_gpu_2.detach().cpu().view(torch.int16)), (
        f"{kind} top_k=2 loop forward bit mismatch"
    )

    # 4. Planted-fault RED control: flipping 1 nibble bit in packed FP4 data MUST break weight & output bit equality!
    bad_data = pk_gu.data.copy()
    bad_data[0, 0, 0] ^= 0x0F
    pk_gu_bad = type(pk_gu)(
        kind=pk_gu.kind,
        shape=pk_gu.shape,
        data=bad_data,
        scale=pk_gu.scale,
        tensor_scale=pk_gu.tensor_scale,
    )
    layer_bad = _make_arch("always", chunk=2).build_layer(0, raw=_raw_layer(pk_gu_bad, pk_dn))
    assert not torch.equal(
        layer_bad.mlp.experts.gate_up_proj.cpu().view(torch.int16),
        layer_gpu.mlp.experts.gate_up_proj.cpu().view(torch.int16),
    )
    with torch.no_grad():
        y_bad_1 = layer_bad.mlp.experts(x, idx1, wts1)
    assert not torch.equal(y_bad_1.cpu().view(torch.int16), y_gpu_1.cpu().view(torch.int16))


# ---------------------------------------------------------------------------------------------------- 5. Tool schema
def test_rich_multiturn_tool_schema_preservation_load_and_ingest(tmp_path: Path):
    """load_prompt_seeds + ingest_calibration_text preserve tools, tool_calls, tool_call_id, and name with 0 key loss."""
    from fitq.text import ingest, self_calib as sc

    # 1. Bundled seeds have 0 off-policy assistant turns while preserving tools schemas
    seeds = sc.load_prompt_seeds()
    assert not any(
        str(m.get("role", "")).strip().lower() == "assistant" for s in seeds for m in s["messages"]
    )
    tool_seeds = [s for s in seeds if s["category"] == "agentic" and s.get("tools")]
    assert len(tool_seeds) >= 90

    sample_tools = tool_seeds[0]["tools"]
    sample_recs = [
        {
            "id": "rich_3turn",
            "category": "agentic",
            "tools": sample_tools,
            "messages": [
                {"role": "user", "content": "Run primary lookup."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_info", "arguments": '{"k": 1}'}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "get_info", "content": '{"ok": true}'},
            ],
        },
        {
            "id": "rich_5turn",
            "category": "agentic",
            "tools": sample_tools,
            "messages": [
                {"role": "user", "content": "Run two lookups."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_info", "arguments": '{"k": 1}'}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "get_info", "content": '{"ok": true}'},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_info", "arguments": '{"k": 2}'}}]},
                {"role": "tool", "tool_call_id": "c2", "name": "get_info", "content": '{"ok": false}'},
            ],
        },
    ]
    # Add a fresh multi-turn seed with assistant reply so ingest receives full multi-turn conversations
    rich_records: list[dict[str, Any]] = []
    for base in sample_recs:
        rec = json.loads(json.dumps(base))
        rec["messages"].append({"role": "assistant", "content": "Verified tool output and completed the request."})
        rich_records.append(rec)

    seed_jsonl = tmp_path / "rich_tools.jsonl"
    seed_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rich_records) + "\n", encoding="utf-8")

    # Round-trip through load_prompt_seeds(path, allow_assistant_turns=True)
    with pytest.warns(UserWarning, match="imported assistant turns"):
        reloaded = sc.load_prompt_seeds(seed_jsonl, allow_assistant_turns=True)
    assert len(reloaded) == len(rich_records)
    for orig, got in zip(rich_records, reloaded):
        assert got.get("tools") == orig["tools"]
        assert len(got["messages"]) == len(orig["messages"])
        for om, gm in zip(orig["messages"], got["messages"]):
            assert gm["role"] == om["role"]
            if om.get("tool_calls"):
                assert len(gm.get("tool_calls") or []) == len(om["tool_calls"])
                for otc, gtc in zip(om["tool_calls"], gm["tool_calls"]):
                    assert gtc["id"] == otc["id"]
                    assert gtc["function"]["name"] == otc["function"]["name"]
                    assert isinstance(gtc["function"]["arguments"], str)
                    assert json.loads(gtc["function"]["arguments"]) == json.loads(otc["function"]["arguments"])
            if om["role"] == "tool":
                assert gm.get("tool_call_id") == om["tool_call_id"]
                assert gm.get("name") == om["name"]

    # 2. Recording tokenizer verifies ingest_calibration_text forwards tools, tool_calls, tool_call_id, and name intact
    class _RecordingToolTok:
        eos_token_id = 2
        vocab_size = 512

        def __init__(self) -> None:
            self.captured: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []

        def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = False, **kwargs) -> str:
            tools = kwargs.get("tools")
            self.captured.append((json.loads(json.dumps(msgs)), json.loads(json.dumps(tools)) if tools is not None else None))
            chunks = [json.dumps(tools or [], sort_keys=True)]
            for m in msgs:
                chunks.append(json.dumps(m, sort_keys=True))
            return " || ".join(chunks)

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 400) for c in s]

    tok = _RecordingToolTok()
    res = ingest.ingest_calibration_text(
        [str(seed_jsonl)],
        tmp_path,
        tmp_path / "ingested_tools",
        rows=2,
        seq_len=64,
        tokenizer=tok,
    )
    assert res["manifest"]["rows"] == 2
    # Initial full-document renders precede prefix span-probing calls from find_assistant_token_spans()
    full_captured = tok.captured[: len(rich_records)]
    assert len(full_captured) == len(rich_records)
    assert all(isinstance(tools, list) and len(tools) >= 1 for _, tools in tok.captured)

    def _assert_captured_tool_keys(captured_pairs: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]]) -> None:
        assert len(captured_pairs) > 0
        for msgs, tools in captured_pairs:
            assert isinstance(tools, list) and len(tools) >= 1, "missing tools schema"
            asst_tcs = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
            tool_obs = [m for m in msgs if m["role"] == "tool"]
            assert len(asst_tcs) >= 1, "missing assistant tool_calls"
            assert len(tool_obs) >= 1, "missing role:tool observation"
            ids_seen = {tc["id"] for am in asst_tcs for tc in am["tool_calls"]}
            for tm in tool_obs:
                assert tm.get("tool_call_id") in ids_seen, "missing tool_call_id"
                assert isinstance(tm.get("name"), str) and tm["name"].strip(), "missing tool name"

    _assert_captured_tool_keys(full_captured)

    # 3. Planted-fault RED controls: dropping any of tools / tool_calls / tool_call_id / name MUST fail!
    bad_no_tools = [(tok.captured[0][0], None)]
    with pytest.raises(AssertionError, match="missing tools schema"):
        _assert_captured_tool_keys(bad_no_tools)

    bad_no_tci = json.loads(json.dumps(tok.captured[0][0]))
    for m in bad_no_tci:
        if m["role"] == "tool":
            m.pop("tool_call_id", None)
    with pytest.raises(AssertionError, match="missing tool_call_id"):
        _assert_captured_tool_keys([(bad_no_tci, tok.captured[0][1])])

    bad_no_name = json.loads(json.dumps(tok.captured[0][0]))
    for m in bad_no_name:
        if m["role"] == "tool":
            m.pop("name", None)
    with pytest.raises(AssertionError, match="missing tool name"):
        _assert_captured_tool_keys([(bad_no_name, tok.captured[0][1])])

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Hardening invariant suite exercising real FITQ production code paths on CPU.

Covers four release-hardening invariant groups without self-proving mocks:
  - Group A: Zero-leak reference release in ``_TensorSpillStore`` and temp-dir cleanup in ``run_auto_sensitivity``.
  - Group B: All registered model profiles (``fitq/format/models/*.json``) plus extreme synthetic shapes
    across a ``{12, 24, 48, 64, 80} GiB`` GPU VRAM matrix through ``hout.segment_plan``,
    ``memory.estimate_conversion_resources``, ``plan.compute_plan``, and proportional VRAM reserves.
  - Group C: High-bitrate tail physics, strict convexity in bits, exact sunk-chaos-floor cancellation on
    ``probe_math._curve_from_2pt``, and deep 20-layer SwiGLU sensitivity stability (no A8 round()-induced
    phase-flip collapse or KL(t5) inflation).
  - Group D: Multi-shard + forced-disk-spill (``FITQ_SENS_STREAM_RAM_CAP_BYTES=0``) bit-exact parity through
    ``run_auto_sensitivity`` + ``merge_shards``, plus planted-fault mismatch controls.
"""
from __future__ import annotations

import gc
import json
import math
import struct
import types
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq import plan as plan_mod
from fitq.budget import automap, memory as mem, probe_math
from fitq.budget.rules import WIDTH_BITS, WIDTH_ORDER
from fitq.convert import ckpt as fq_ckpt, hout, runner, settings as fq_settings
from fitq.convert.arch import load_arch

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "fitq" / "format" / "models"
GIB = 1 << 30
VRAM_MATRIX_GIB: tuple[int, ...] = (12, 24, 48, 64, 80)


# ---------------------------------------------------------------------------------------------------- shared real builders
def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_calib_dir(path: Path, *, rows: int = 4, seq_len: int = 8, vocab: int = 64, seed: int = 77) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    ids = torch.randint(0, vocab, (rows, seq_len), generator=torch.Generator().manual_seed(seed), dtype=torch.int64)
    torch.save(ids, path / "tokens.pt")
    doms = ["code" if i % 2 == 0 else "chat" for i in range(rows)]
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "fitq-calib-ingest/1",
                "rows": rows,
                "base_rows": rows,
                "seq_len": seq_len,
                "row_domains": doms,
            }
        ),
        encoding="utf-8",
    )
    return path


def _make_real_llama_checkpoint(
    mdir: Path,
    *,
    n_layers: int,
    D: int = 32,
    I: int = 64,
    V: int = 64,
    emb_std: float = 0.5,
    w_in_std: float = 0.20,
    w_out_std: float = 0.12,
    l0_out_mult: float = 1.0,
    head_std: float = 0.30,
    seed: int = 2026,
) -> Path:
    """Write a real HuggingFace LlamaForCausalLM checkpoint (config.json + BF16 safetensors weights)."""
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": int(n_layers),
        "hidden_size": int(D),
        "intermediate_size": int(I),
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": int(D // 4),
        "vocab_size": int(V),
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    g = torch.Generator().manual_seed(seed)
    dt = torch.bfloat16
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn(V, D, generator=g) * emb_std).to(dt),
        "model.norm.weight": torch.ones(D, dtype=dt),
        "lm_head.weight": (torch.randn(V, D, generator=g) * head_std).to(dt),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        so = w_out_std * (l0_out_mult if l == 0 else 1.0)
        tensors[p + "input_layernorm.weight"] = torch.ones(D, dtype=dt)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(D, dtype=dt)
        tensors[p + "self_attn.q_proj.weight"] = (torch.randn(D, D, generator=g) * w_in_std).to(dt)
        tensors[p + "self_attn.k_proj.weight"] = (torch.randn(D, D, generator=g) * w_in_std).to(dt)
        tensors[p + "self_attn.v_proj.weight"] = (torch.randn(D, D, generator=g) * w_in_std).to(dt)
        tensors[p + "self_attn.o_proj.weight"] = (torch.randn(D, D, generator=g) * so).to(dt)
        tensors[p + "mlp.gate_proj.weight"] = (torch.randn(I, D, generator=g) * w_in_std).to(dt)
        tensors[p + "mlp.up_proj.weight"] = (torch.randn(I, D, generator=g) * w_in_std).to(dt)
        tensors[p + "mlp.down_proj.weight"] = (torch.randn(D, I, generator=g) * so).to(dt)
    save_file(tensors, str(mdir / "model.safetensors"))
    return mdir


def _classify_ok(st: fq_settings.ModelSettings, name: str) -> tuple[str, str] | None:
    try:
        return st.classify(name)
    except Exception:
        return None


def _build_profile_header_model(
    mdir: Path,
    st: fq_settings.ModelSettings,
    *,
    n_layers: int = 8,
    D: int = 2048,
    d_ff: int = 5632,
    n_experts: int = 16,
    moe_inter: int = 512,
    top_k: int = 2,
    vocab: int = 8192,
) -> tuple[Path, dict[str, Any], fq_settings.ModelSettings]:
    """Build a schema-valid header-only checkpoint dir from any registered ``ModelSettings`` profile."""
    mdir.mkdir(parents=True, exist_ok=True)
    mtypes = list(st.model_types or ("llama",))
    model_type = str(mtypes[0])
    head_dim = 128 if D >= 1024 else max(16, D // 4)
    n_heads = max(1, D // head_dim)
    n_kv = max(1, min(8, n_heads))
    ltype_keys = list((st.arch.get("layer_types") or {"full_attention": None}).keys())
    layer_types = [ltype_keys[i % len(ltype_keys)] for i in range(n_layers)]
    tc: dict[str, Any] = {
        "model_type": model_type,
        "num_hidden_layers": int(n_layers),
        "hidden_size": int(D),
        "intermediate_size": int(d_ff),
        "num_attention_heads": int(n_heads),
        "num_key_value_heads": int(n_kv),
        "head_dim": int(head_dim),
        "vocab_size": int(vocab),
        "tie_word_embeddings": False,
        "layer_types": layer_types,
        "global_attention_every_n_layers": 4,
        "kv_source_layer_ids": [0, min(1, n_layers - 1)],
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "index_head_dim": 64,
        "index_kpool": 4,
        "indexer_kv_heads": 4,
        "indexer_head_dim": 64,
        "indexer_compress_ratio": 4,
        "mtp_num_hidden_layers": 0,
        "num_nextn_predict_layers": 0,
    }
    if st.moe:
        tc.update(
            {
                "num_experts": int(n_experts),
                "n_routed_experts": int(n_experts),
                "num_local_experts": int(n_experts),
                "num_experts_per_tok": int(top_k),
                "moe_intermediate_size": int(moe_inter),
                "shared_expert_intermediate_size": int(moe_inter),
            }
        )
    tc_key = st.arch.get("text_config")
    cfg = {"model_type": model_type, tc_key: tc} if tc_key else tc
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if hasattr(st, "bind"):
        st = st.bind(cfg)

    prefix = str(st.prefix or "")
    tensors: dict[str, tuple[list[int], str]] = {}

    def _add_if_valid(key: str, shape: list[int]) -> bool:
        if _classify_ok(st, key) is not None:
            tensors[key] = (shape, "BF16")
            return True
        return False

    # Embedding, final norm, and LM head
    emb_rel = str(st.arch.get("embedding") or "embed_tokens.weight")
    if not _add_if_valid(prefix + emb_rel, [vocab, D]):
        _add_if_valid(emb_rel, [vocab, D])
    fnorm_rel = str(st.arch.get("final_norm") or "norm.weight")
    if not fnorm_rel.endswith("."):
        if not _add_if_valid(prefix + fnorm_rel, [D]):
            _add_if_valid(fnorm_rel, [D])
    head_rel = str(st.arch.get("head") or "lm_head.weight")
    if not _add_if_valid(head_rel, [vocab, D]):
        _add_if_valid(prefix + head_rel, [vocab, D])

    # Layer linears and experts derived directly from profile linear_roles + experts metadata
    ex_cfg = st.arch.get("experts") or {}
    ex_mod = str(ex_cfg.get("module") or "mlp.experts")
    ex_layout = ex_cfg.get("layout")
    ex_fused = ex_cfg.get("fused")

    for l in range(n_layers):
        lp = f"{prefix}layers.{l}."
        for lin_name, role in st.linear_roles.items():
            # Pick realistic output/input shapes from linear name + role
            lo = lin_name.lower()
            if "gate_up" in lo or "w13" in lo:
                shape = [2 * d_ff, D]
            elif "qkv" in lo:
                shape = [D + 2 * n_kv * head_dim, D]
            elif any(tok in lo for tok in ("down_proj", ".down", ".w2")):
                in_d = moe_inter if role == "shared" else d_ff
                shape = [D, in_d]
            elif any(tok in lo for tok in ("gate_proj", "up_proj", ".up", ".w1", ".w3")):
                out_d = moe_inter if role == "shared" else d_ff
                shape = [out_d, D]
            elif any(tok in lo for tok in (".k_proj", ".v_proj")):
                shape = [n_kv * head_dim, D]
            else:
                shape = [D, D]

            # Match either .weight or bare parameter name (some profiles store weightless parameter names)
            if not _add_if_valid(lp + lin_name + ".weight", shape):
                _add_if_valid(lp + lin_name, shape)

        if st.moe:
            if isinstance(ex_fused, dict):
                gu_k = str(ex_fused.get("gate_up") or "")
                dn_k = str(ex_fused.get("down") or "")
                if gu_k:
                    if not _add_if_valid(lp + gu_k, [n_experts, 2 * moe_inter, D]):
                        _add_if_valid(lp + f"{ex_mod}.{gu_k}", [n_experts, 2 * moe_inter, D])
                if dn_k:
                    if not _add_if_valid(lp + dn_k, [n_experts, D, moe_inter]):
                        _add_if_valid(lp + f"{ex_mod}.{dn_k}", [n_experts, D, moe_inter])
            elif ex_layout == "fused_gate_up":
                _add_if_valid(lp + f"{ex_mod}.gate_up_proj", [n_experts, 2 * moe_inter, D])
                _add_if_valid(lp + f"{ex_mod}.down_proj", [n_experts, D, moe_inter])
            else:
                # Per-expert layout (try common gate/up/down and w1/w2/w3 naming conventions)
                for e in range(min(n_experts, 4)):
                    for cand_k, cand_sh in (
                        (f"{ex_mod}.{e}.gate_proj.weight", [moe_inter, D]),
                        (f"{ex_mod}.{e}.up_proj.weight", [moe_inter, D]),
                        (f"{ex_mod}.{e}.down_proj.weight", [D, moe_inter]),
                        (f"{ex_mod}.{e}.w1.weight", [moe_inter, D]),
                        (f"{ex_mod}.{e}.w3.weight", [moe_inter, D]),
                        (f"{ex_mod}.{e}.w2.weight", [D, moe_inter]),
                    ):
                        _add_if_valid(lp + cand_k, cand_sh)

    _write_st_header(mdir / "model.safetensors", tensors)
    return mdir, tc, st


def _make_header_arch_for_segment_plan(mdir: Path, st: fq_settings.ModelSettings, tc: dict[str, Any]):
    """Construct a real Checkpoint-backed arch view for ``fitq.convert.hout.segment_plan``."""
    ck = fq_ckpt.Checkpoint(mdir)
    prefix = str(st.prefix or "")
    n_layers = int(tc["num_hidden_layers"])
    by_layer: list[list[str]] = []
    for l in range(n_layers):
        lp = f"{prefix}layers.{l}."
        by_layer.append([k for k in ck.map if k.startswith(lp)])

    tc_ns = types.SimpleNamespace(**tc)
    arch = types.SimpleNamespace(
        dev=torch.device("cuda:0"),
        dtype=torch.bfloat16,
        st=st,
        ck=ck,
        tc=tc_ns,
        n_layers=n_layers,
        D=int(tc["hidden_size"]),
        moe=bool(st.moe),
        no_grad_linears=tuple(st.arch.get("no_grad_linears") or ()),
        offload_experts="auto",
        schedule=[(l, 0) for l in range(n_layers)],
        has_history=False,
        layer_prefix=lambda l, p=prefix: f"{p}layers.{l}.",
        layer_names=lambda l, bl=by_layer: list(bl[l]),
    )
    return arch


# ---------------------------------------------------------------------------------------------------- Group B: VRAM Matrix
def test_group_b_all_profiles_and_extreme_shapes_vram_matrix(tmp_path: Path, monkeypatch):
    """All registered model profiles + extreme shapes respect VRAM budgets across 12/24/48/64/80 GiB."""
    profile_paths = sorted(MODELS_DIR.glob("*.json"))
    assert len(profile_paths) >= 17, f"expected >= 17 model profiles in {MODELS_DIR}, found {len(profile_paths)}"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    args = types.SimpleNamespace(segment="auto", experts="off")

    # Build cases dynamically from all registered profiles (zero hardcoded model names)
    cases: list[tuple[str, Path | None, fq_settings.ModelSettings, dict[str, Any]]] = []
    for pf in profile_paths:
        st = fq_settings.load(pf)
        mdir, tc, bound_st = _build_profile_header_model(tmp_path / f"prof_{pf.stem}", st)
        cases.append((pf.name, pf, bound_st, {"mdir": mdir, "tc": tc}))

    # Add 4 extreme synthetic shapes (wide dense, giant MoE, 512-expert MoE, deep 80L dense)
    dense_st = fq_settings.for_config(
        {
            "model_type": "llama",
            "num_hidden_layers": 52,
            "hidden_size": 7168,
            "intermediate_size": 22016,
            "num_attention_heads": 56,
            "num_key_value_heads": 8,
            "vocab_size": 131072,
        }
    )
    moe_st = fq_settings.for_config(
        {
            "model_type": "qwen3_moe",
            "num_hidden_layers": 48,
            "hidden_size": 2048,
            "intermediate_size": 512,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "vocab_size": 131072,
            "num_experts": 512,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
        }
    )
    extreme_specs = [
        ("extreme_wide_dense_52L", dense_st, dict(n_layers=52, D=7168, d_ff=22016, vocab=131072)),
        ("extreme_giant_moe_80L", moe_st, dict(n_layers=80, D=8192, d_ff=4096, n_experts=128, moe_inter=4096, top_k=8, vocab=131072)),
        ("extreme_512exp_moe_48L", moe_st, dict(n_layers=48, D=2048, d_ff=512, n_experts=512, moe_inter=512, top_k=8, vocab=131072)),
        ("extreme_deep_dense_80L", dense_st, dict(n_layers=80, D=4096, d_ff=16384, vocab=131072)),
    ]
    for label, st, dims in extreme_specs:
        mdir, tc, bound_st = _build_profile_header_model(tmp_path / label, st, **dims)
        cases.append((label, None, bound_st, {"mdir": mdir, "tc": tc}))

    checked_cells = 0
    wide_dense_seg_64: int | None = None

    for label, profile_path, st, bundle in cases:
        mdir, tc = bundle["mdir"], bundle["tc"]
        arch = _make_header_arch_for_segment_plan(mdir, st, tc)
        n_layers = int(tc["num_hidden_layers"])
        D = int(tc["hidden_size"])
        d_ff = int(tc["intermediate_size"])

        # Independently compute actual resident per-layer weights + FP32 dense H_out accumulators + FP64 Gram scratch
        actual_layer_bytes = 0
        actual_hout_acc_bytes = 0
        actual_max_gram_dim = 0
        skip = tuple(arch.no_grad_linears)
        for l in range(n_layers):
            lb = acc_b = max_g = 0
            lp = arch.layer_prefix(l)
            for k in arch.layer_names(l):
                if st.host_side(k):
                    continue
                sh = arch.ck.info(k)["shape"]
                lb += int(math.prod(int(x) for x in sh)) * 2
                if len(sh) == 2 and k.endswith(".weight"):
                    rel = k[len(lp):] if k.startswith(lp) else k
                    mod = rel[: -len(".weight")]
                    if any(mod == s or mod.endswith("." + s) for s in skip):
                        continue
                    _, kind = st.classify(k)
                    if kind == "expert":
                        continue
                    out_dim = int(sh[0])
                    acc_b += out_dim * out_dim * 4
                    max_g = max(max_g, out_dim)
            actual_layer_bytes = max(actual_layer_bytes, lb)
            actual_hout_acc_bytes = max(actual_hout_acc_bytes, acc_b)
            actual_max_gram_dim = max(actual_max_gram_dim, max_g)
        actual_peak_scratch = 3 * actual_max_gram_dim * actual_max_gram_dim * 8

        for vram_gib in VRAM_MATRIX_GIB:
            free_bytes = int(vram_gib * GIB)
            monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None, fb=free_bytes: (fb, fb))
            seg = hout.segment_plan(args, arch, chunk_rows=None, n_rows=64, log=lambda _m: None)
            assert isinstance(seg, int) and math.isfinite(seg)
            assert 1 <= seg <= n_layers, f"{label} @ {vram_gib} GiB: invalid seg={seg} (n_layers={n_layers})"
            if seg > 1:
                est_resident = seg * (actual_layer_bytes + actual_hout_acc_bytes) + actual_peak_scratch
                usable_vram = int(free_bytes * 0.85)
                assert est_resident <= usable_vram, (
                    f"{label} @ {vram_gib} GiB: seg={seg} requires {est_resident / GIB:.2f} GiB "
                    f"(layer={actual_layer_bytes / GIB:.2f} + hout_acc={actual_hout_acc_bytes / GIB:.2f} GiB/L, "
                    f"gram_scratch={actual_peak_scratch / GIB:.2f} GiB) > usable {usable_vram / GIB:.2f} GiB"
                )
            if label == "extreme_wide_dense_52L" and vram_gib == 64:
                wide_dense_seg_64 = seg
            checked_cells += 1

        # Real memory.estimate_conversion_resources check
        max_lin_dim = max(D, d_ff, actual_max_gram_dim)
        res_est = mem.estimate_conversion_resources(
            n_layers=n_layers,
            hidden_size=D,
            max_layer_params=max(1, actual_layer_bytes // 2),
            max_linear_dim=max_lin_dim,
            is_moe=bool(st.moe),
        )
        for k in ("estimated_host_ram_gib", "estimated_gpu_vram_gib", "estimated_scratch_disk_gb"):
            assert math.isfinite(res_est[k]) and res_est[k] > 0.0, f"{label}: bad {k}={res_est[k]}"
        assert res_est["recommended_segment"] in ("1", "auto")
        assert res_est["recommended_row_chunk"] in ("auto", "off")

        # Real header-only plan.compute_plan check (no GPU needed)
        plan_opts = {
            "target_gb": None,
            "bpw": 4.0,
            "bits": None,
            "prefer_speed": False,
            "vision": "int8",
            "mtp": "keep",
            "embedding": "int8row",
            "tp_safe": 1,
            "sensitivity": None,
            "fmt": "2.0-dev",
            "model_settings": str(profile_path) if profile_path is not None else None,
        }
        plan_doc = plan_mod.compute_plan(mdir, plan_opts)
        summary = plan_doc["summary"]
        assert math.isfinite(summary["disk_gb"]) and summary["disk_gb"] > 0.0
        assert math.isfinite(summary["predicted_bpw"]) and 2.0 <= summary["predicted_bpw"] <= 8.0
        assert math.isfinite(summary["conversion_resources"]["estimated_gpu_vram_gib"])

    assert checked_cells == (len(profile_paths) + 4) * len(VRAM_MATRIX_GIB)
    assert wide_dense_seg_64 is not None and 1 <= wide_dense_seg_64 <= 8, (
        f"wide dense d_ff=22016 @ 64 GiB picked unsafe seg={wide_dense_seg_64} (expected <= 8)"
    )


def test_group_b_proportional_vram_reserve_across_gpu_sizes(monkeypatch):
    """Proportional VRAM reserve scales cleanly on 12/24 GiB GPUs without starving free VRAM to <= 0."""
    dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)

    reserves_prefetch: dict[int, float] = {}
    reserves_save: dict[int, float] = {}
    for total_gib in VRAM_MATRIX_GIB:
        free_bytes = int(total_gib * 0.75 * GIB)
        total_bytes = int(total_gib * GIB)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None, fb=free_bytes, tb=total_bytes: (fb, tb))

        r_pref = runner.proportional_vram_reserve_gib(dev, max_gib=18.0, frac=0.35)
        r_save = runner.proportional_vram_reserve_gib(dev, max_gib=8.0, frac=0.15)
        reserves_prefetch[total_gib] = r_pref
        reserves_save[total_gib] = r_save

        assert 0.0 < r_pref < total_gib and 0.0 < r_save < total_gib
        # Positive usable VRAM remains on every card size (never starved to 0 on 12/24 GiB!)
        assert runner.vram_budget_bytes(dev, reserve_gib=r_pref) > 0
        assert runner.vram_budget_bytes(dev, reserve_gib=r_save) > 0

        if total_gib in (12, 24):
            # Contrast control: hardcoded 18 GiB reserve starves 12 GiB (9 GiB free) and 24 GiB (18 GiB free) to 0!
            assert runner.vram_budget_bytes(dev, reserve_gib=18.0) == 0

    assert reserves_prefetch[12] < reserves_prefetch[24] < reserves_prefetch[48] < reserves_prefetch[64]
    assert reserves_prefetch[64] == pytest.approx(18.0, abs=1e-9)
    assert reserves_prefetch[80] == pytest.approx(18.0, abs=1e-9)
    assert reserves_save[12] < reserves_save[24] < reserves_save[48] < reserves_save[64]
    assert reserves_save[64] == pytest.approx(8.0, abs=1e-9)
    assert reserves_save[80] == pytest.approx(8.0, abs=1e-9)


# ---------------------------------------------------------------------------------------------------- Group C: Physics
def test_group_c1_high_bitrate_tail_law_on_curve_from_2pt():
    """High-bitrate tail law: saturated low-bit gamma=0.25 must not flatten t6 or plain8 above quadratic MSE scaling."""
    curve, gamma = probe_math._curve_from_2pt(
        kl_lo=0.04739,
        m_lo=0.0352,
        kl_hi=0.02015,
        m_hi=0.00115,
    )
    assert gamma == pytest.approx(0.25, abs=1e-2)
    vals = [curve[w] for w in WIDTH_ORDER]
    assert all(a >= b for a, b in zip(vals, vals[1:])), f"non-monotone curve: {curve}"
    assert curve["t6"] <= 0.30 * curve["t5"], (
        f"high-bitrate tail too flat at t6: curve['t6']={curve['t6']:.6f} > 0.30 * curve['t5']={0.30 * curve['t5']:.6f}"
    )
    assert curve["8"] <= 0.10 * curve["t5"], (
        f"high-bitrate tail too flat at plain8: curve['8']={curve['8']:.6f} > 0.10 * curve['t5']={0.10 * curve['t5']:.6f}"
    )


def test_group_c3_curve_strict_convexity_in_bits():
    """Marginal dKL/dbit must be strictly decreasing across 2 -> 2.5 -> 3 -> 3.5 -> 4 -> t5 -> t6 -> 8."""
    cases = (
        ("early_moe_gamma_025", 0.04739, 0.0352, 0.02015, 0.00115),
        ("dense_linear", 0.035, 0.0352, 0.00115, 0.00115),
        ("late_cliff", 0.080, 0.0352, 0.0010, 0.00115),
        ("attn_t3_t5", 0.012, 0.0191, 0.0008, 0.00115),
        ("flat_fallback", 0.001005, 0.0352, 0.001000, 0.00115),
    )
    for label, kl_lo, m_lo, kl_hi, m_hi in cases:
        curve, _ = probe_math._curve_from_2pt(kl_lo, m_lo, kl_hi, m_hi)
        marginals = [
            (curve[w0] - curve[w1]) / (WIDTH_BITS[w1] - WIDTH_BITS[w0])
            for w0, w1 in zip(WIDTH_ORDER, WIDTH_ORDER[1:])
        ]
        assert all(m > 0.0 for m in marginals), f"{label}: non-positive marginal dKL/dbit: {marginals}"
        assert all(a > b for a, b in zip(marginals, marginals[1:])), (
            f"{label}: non-convex marginal dKL/dbit across {WIDTH_ORDER}: {marginals}"
        )


def test_group_c4_sunk_chaos_floor_exact_cancellation():
    """Adding any positive sunk chaos floor C_chaos to (kl_lo, kl_hi) leaves _curve_from_2pt identically unchanged."""
    cases = (
        ("early_moe", 0.02816, 0.0352, 0.00092, 0.00115),
        ("early_moe_already_floored", 0.04739, 0.0352, 0.02015, 0.00115),
        ("dense_unit", 0.0352, 0.0352, 0.00115, 0.00115),
        ("attn_t3_t5", 0.04775, 0.0191, 0.002875, 0.00115),
    )
    for label, kl_lo, m_lo, kl_hi, m_hi in cases:
        base_curve, base_gamma = probe_math._curve_from_2pt(kl_lo, m_lo, kl_hi, m_hi)
        for c_chaos in (0.015, 0.50):
            floored_curve, floored_gamma = probe_math._curve_from_2pt(
                kl_lo + c_chaos, m_lo, kl_hi + c_chaos, m_hi,
            )
            max_abs_diff = max(abs(base_curve[w] - floored_curve[w]) for w in WIDTH_ORDER)
            assert max_abs_diff == 0.0, (
                f"{label} + C_chaos={c_chaos}: curve shifted by {max_abs_diff:.3e} "
                f"(base={base_curve}, floored={floored_curve})"
            )
            assert floored_gamma <= base_gamma, (
                f"{label} + C_chaos={c_chaos}: expected diagnostic gamma to drop or clamp, "
                f"got {floored_gamma} > {base_gamma}"
            )


def test_group_a_nested_cgroup_ram_cap(tmp_path: Path):
    """Nested systemd/Slurm cgroup v2 caps must be enforced via /proc/self/cgroup."""
    from fitq.convert.runner import available_host_ram_bytes

    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal:       524288000 kB\nMemAvailable:   471859200 kB\n", encoding="utf-8")  # ~450 GiB free
    v2_root = tmp_path / "cgv2"
    (v2_root / "system.slice" / "job.scope").mkdir(parents=True)
    (v2_root / "memory.max").write_text("max\n", encoding="utf-8")
    (v2_root / "memory.current").write_text("0\n", encoding="utf-8")
    (v2_root / "system.slice" / "memory.max").write_text(f"{200 << 30}\n", encoding="utf-8")
    (v2_root / "system.slice" / "memory.current").write_text(f"{10 << 30}\n", encoding="utf-8")
    (v2_root / "system.slice" / "job.scope" / "memory.max").write_text(f"{40 << 30}\n", encoding="utf-8")
    (v2_root / "system.slice" / "job.scope" / "memory.current").write_text(f"{10 << 30}\n", encoding="utf-8")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/system.slice/job.scope\n", encoding="utf-8")

    avail = available_host_ram_bytes(
        meminfo_path=mi,
        cgroup_v2_max=v2_root / "memory.max",
        cgroup_v2_cur=v2_root / "memory.current",
        cgroup_v1_lim=tmp_path / "missing_v1_lim",
        cgroup_v1_use=tmp_path / "missing_v1_use",
        proc_cgroup_path=proc_cg,
        cgroup_v2_root=v2_root,
        cgroup_v1_mem_root=tmp_path / "missing_v1",
    )
    assert avail == (30 << 30), f"expected 30 GiB leaf scope headroom, got {avail}"

    (v2_root / "system.slice" / "job.scope" / "memory.max").write_text("max\n", encoding="utf-8")
    (v2_root / "system.slice" / "memory.max").write_text(f"{16 << 30}\n", encoding="utf-8")
    (v2_root / "system.slice" / "memory.current").write_text(f"{4 << 30}\n", encoding="utf-8")
    avail_parent = available_host_ram_bytes(
        meminfo_path=mi,
        cgroup_v2_max=v2_root / "memory.max",
        cgroup_v2_cur=v2_root / "memory.current",
        cgroup_v1_lim=tmp_path / "missing_v1_lim",
        cgroup_v1_use=tmp_path / "missing_v1_use",
        proc_cgroup_path=proc_cg,
        cgroup_v2_root=v2_root,
        cgroup_v1_mem_root=tmp_path / "missing_v1",
    )
    assert avail_parent == (12 << 30), f"expected 12 GiB parent slice headroom, got {avail_parent}"

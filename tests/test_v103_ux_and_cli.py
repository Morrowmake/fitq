# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for v1.0.3 CLI smart defaults and the 5 UX polish touches (V103-UX)."""
from __future__ import annotations

import io
import json
import os
import signal
import struct
from pathlib import Path

import pytest

from fitq import quantize as fq_quantize
from fitq.budget import memory as fq_mem
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.qwen35 import Qwen35Arch
from fitq.convert.runtime import ux


def _make_header_llama(mdir: Path) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    D, I, V, L = 256, 512, 1024, 2
    (mdir / "config.json").write_text(
        json.dumps({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": L,
            "hidden_size": D,
            "intermediate_size": I,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": V,
        }),
        encoding="utf-8",
    )
    tensors = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(L):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([D, I], "BF16")
    hdr = {k: {"dtype": dt, "shape": sh, "data_offsets": [0, 0]} for k, (sh, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return mdir


def test_expert_source_auto_smart_default_and_fallback(monkeypatch):
    # Supported family on POSIX -> auto resolves to mmap when offload != never
    arch_ok = object.__new__(Qwen35Arch)
    arch_ok.configure_expert_offload(mode="auto", source="auto")
    if os.name == "posix":
        assert arch_ok.expert_source == "mmap"
        assert arch_ok._expert_source_auto is True
    else:
        assert arch_ok.expert_source == "copy"

    # Explicit opt-out (--expert-source copy)
    arch_ok.configure_expert_offload(mode="auto", source="copy")
    assert arch_ok.expert_source == "copy"
    assert arch_ok._expert_source_auto is False

    # When offload is explicitly disabled (never), auto falls back to copy
    arch_ok.configure_expert_offload(mode="never", source="auto")
    assert arch_ok.expert_source == "copy"

    # Non-POSIX cleanly falls back to copy under auto
    monkeypatch.setattr(os, "name", "nt")
    arch_ok.configure_expert_offload(mode="auto", source="auto")
    assert arch_ok.expert_source == "copy"
    monkeypatch.undo()

    # Unsupported family -> auto falls back to copy, explicit mmap STILL strictly refuses!
    class _UnsupportedArch(FamilyAdapter):
        CODE_PATH = "test_unsupported"
        expert_source_mmap_ok = False

        def new_layer(self, l: int):
            return None

    arch_no = object.__new__(_UnsupportedArch)
    arch_no.configure_expert_offload(mode="auto", source="auto")
    assert arch_no.expert_source == "copy"
    with pytest.raises(ValueError, match="not supported"):
        arch_no.configure_expert_offload(mode="auto", source="mmap")


def test_quantize_cli_defaults_and_ephemeral_signature_invariance(tmp_path: Path):
    mdir = _make_header_llama(tmp_path / "m")
    out = tmp_path / "out"

    # Default --pack-mode is single-doc on fitq quantize; pack is opt-in
    a_def = fq_quantize.parser().parse_args(["--model", str(mdir), "--bpw", "4.0", "--out", str(out), "--dry-run"])
    plan_def = fq_quantize.build_plan(a_def)
    ing_def = next(s for s in plan_def["stages"] if s["name"] == "ingest")
    assert ing_def["config"]["pack_mode"] == "single-doc"

    a_pack = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--bpw", "4.0", "--out", str(out), "--pack-mode", "pack", "--dry-run",
    ])
    plan_pack = fq_quantize.build_plan(a_pack)
    ing_pack = next(s for s in plan_pack["stages"] if s["name"] == "ingest")
    assert ing_pack["config"]["pack_mode"] == "pack"

    # Ephemeral execution knobs (--expert-source, --stream-wave-size, --clean-shard off) wire cleanly
    # and preserve identical plan_signature for safe crash-resume!
    a_alt = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--bpw", "4.0", "--out", str(out),
        "--expert-source", "copy", "--stream-wave-size", "4", "--clean-shard", "off", "--dry-run",
    ])
    plan_alt = fq_quantize.build_plan(a_alt)
    sens_alt = next(s for s in plan_alt["stages"] if s["name"] == "sensitivity")
    conv_alt = next(s for s in plan_alt["stages"] if s["name"] == "convert")
    assert "--stream-wave-size" in sens_alt["argv"] and "4" in sens_alt["argv"]
    assert "--expert-source" in conv_alt["argv"] and "copy" in conv_alt["argv"]
    assert fq_quantize.plan_signature(plan_def) == fq_quantize.plan_signature(plan_alt)

    # Explicit --clean-shard I/N wires into single-process sensitivity; invalid syntax refused
    a_cs = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--bpw", "4.0", "--out", str(out), "--clean-shard", "0/2", "--dry-run",
    ])
    plan_cs = fq_quantize.build_plan(a_cs)
    sens_cs = next(s for s in plan_cs["stages"] if s["name"] == "sensitivity")
    assert "--clean-shard" in sens_cs["argv"] and "0/2" in sens_cs["argv"]

    with pytest.raises(fq_quantize.QuantizeError, match="--clean-shard"):
        fq_quantize.build_plan(fq_quantize.parser().parse_args([
            "--model", str(mdir), "--bpw", "4.0", "--out", str(out), "--clean-shard", "3/2", "--dry-run",
        ]))
    with pytest.raises(fq_quantize.QuantizeError, match="--stream-wave-size"):
        fq_quantize.build_plan(fq_quantize.parser().parse_args([
            "--model", str(mdir), "--bpw", "4.0", "--out", str(out), "--stream-wave-size", "0", "--dry-run",
        ]))


def test_preflight_summary_card_is_five_lines_with_disk_advisory(tmp_path: Path, monkeypatch):
    mdir = _make_header_llama(tmp_path / "m_pf")
    out = tmp_path / "out_pf"
    plan = fq_quantize.build_plan(
        fq_quantize.parser().parse_args(["--model", str(mdir), "--bpw", "4.0", "--out", str(out), "--dry-run"])
    )
    plan["sizing"]["predicted_gb"] = 20.0

    # Plenty of disk -> OK
    monkeypatch.setattr(ux, "_probe_free_disk_bytes", lambda _p: int(100e9))
    card_ok = ux.format_preflight_summary(
        plan,
        info={"n_layers": 32, "n_experts": 0},
        smi_gpus={"0": (64 << 30, (8, 0))},
    )
    lines_ok = card_ok.splitlines()
    assert len(lines_ok) == 5
    assert "32 layers" in lines_ok[0] and "~20.0 GB" in lines_ok[0]
    assert "64 GiB VRAM" in lines_ok[1]
    assert "pack=single-doc" in lines_ok[2]
    assert "Disk check: OK" in lines_ok[4]

    # Tight disk -> upfront WARNING advising --low-disk
    monkeypatch.setattr(ux, "_probe_free_disk_bytes", lambda _p: int(10e9))
    card_warn = ux.format_preflight_summary(plan, info={"n_layers": 32})
    lines_warn = card_warn.splitlines()
    assert len(lines_warn) == 5
    assert "Disk WARNING" in lines_warn[4] and "--low-disk" in lines_warn[4]


def test_linear_attention_one_line_speedup_tip(monkeypatch):
    import importlib.util

    orig_fs = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name in ("fla", "causal_conv1d") else orig_fs(name, package),
    )
    tip = fq_mem.linear_attention_dependency_warning(None, {"layer_types": ["linear_attention", "full_attention"]})
    assert tip is not None and "\n" not in tip
    assert "flash-linear-attention" in tip and "causal-conv1d" in tip
    assert "~5-6x" in tip and "~45%" in tip


def test_rolling_progress_waits_for_two_steps_before_eta(tmp_path: Path):
    rp = ux.RollingProgress(10, window=4, disk_path=tmp_path, unit="layer")
    # 0 steps -> no ETA
    assert rp.eta_seconds() is None
    assert "ETA" not in rp.format_status()
    # 1 warmup step -> STILL no ETA (never extrapolate from 1 warmup layer!)
    rp.record(100.0, done=1)
    assert rp.eta_seconds() is None
    st1 = rp.format_status()
    assert "ETA" not in st1 and "disk" in st1
    # 2nd step -> rolling average = (100 + 20) / 2 = 60s/layer, 8 remaining = 480s = 8m00s
    rp.record(20.0, done=2)
    assert rp.eta_seconds() == pytest.approx(480.0)
    st2 = rp.format_status()
    assert "60.0s/layer" in st2 and "ETA 8m00s" in st2


def test_shm_signal_guard_unlinks_fitq_dir_and_prints_resume_hint(tmp_path: Path):
    shm_dir = tmp_path / "fitq-streams-test123"
    shm_dir.mkdir()
    (shm_dir / "base.h0.bin").write_bytes(b"1234")
    unrelated = tmp_path / "not-fitq-keep"
    unrelated.mkdir()

    cb_ran = [False]
    buf = io.StringIO()
    with pytest.raises(KeyboardInterrupt):
        with ux.shm_signal_guard((shm_dir, unrelated), cleanup_cb=lambda: cb_ran.__setitem__(0, True), stream=buf):
            os.kill(os.getpid(), signal.SIGINT)

    assert cb_ran[0] is True
    assert not shm_dir.exists(), "fitq-* temp dir must be unlinked immediately on SIGINT"
    assert unrelated.exists(), "non-fitq-* directory must never be touched"
    assert ux.RESUME_HINT in buf.getvalue()

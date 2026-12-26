# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive tests for FITQ 2.0 first-principles CLI redesign, fitq probe, eval polish, and SKILL.md."""
from __future__ import annotations

import io
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq import cli as fq_cli
from fitq import cli_ux
from fitq import eval as fq_eval
from fitq import eval_compare as fq_eval_compare
from fitq import plan as fq_plan
from fitq import probe as fq_probe
from fitq import quantize as fq_quantize
from fitq.budget import automap
from fitq.convert import drafter as fq_drafter
from fitq.eval_text import compute_ext11_diagnostics, format_eval_report

ROOT = Path(__file__).resolve().parent.parent


def _write_header_safetensors(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {}
    off = 0
    for k, (sh, dt) in tensors.items():
        n = 1
        for d in sh:
            n *= d
        nb = n * (2 if dt in ("BF16", "F16") else 4)
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + nb]}
        off += nb
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_stub_dense(mdir: Path, *, hidden: int = 256, inter: int = 512, vocab: int = 1024, n_layers: int = 2) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
    }), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": ([vocab, hidden], "BF16"),
        "model.norm.weight": ([hidden], "BF16"),
        "lm_head.weight": ([vocab, hidden], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = ([hidden], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([hidden], "BF16")
        tensors[p + "self_attn.q_proj.weight"] = ([hidden, hidden], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([hidden // 2, hidden], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([hidden // 2, hidden], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([hidden, hidden], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([inter, hidden], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([inter, hidden], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([hidden, inter], "BF16")
    _write_header_safetensors(mdir / "model.safetensors", tensors)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_large_moe_with_tables(mdir: Path) -> Path:
    """Header-only Qwen4-like ~35B GPU + ~21B host-table MoE stub."""
    mdir.mkdir(parents=True, exist_ok=True)
    D, V, E, I_e, L = 2048, 248320, 256, 512, 40
    (mdir / "config.json").write_text(json.dumps({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe",
            "hidden_size": D, "intermediate_size": 2048, "moe_intermediate_size": I_e,
            "shared_expert_intermediate_size": 512, "num_hidden_layers": L,
            "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
            "num_experts": E, "num_experts_per_tok": 8, "vocab_size": V, "tie_word_embeddings": False,
        },
    }), encoding="utf-8")
    p0 = "model.language_model."
    tensors: dict[str, tuple[list[int], str]] = {
        f"{p0}embed_tokens.weight": ([V, D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
        f"{p0}norm.weight": ([D], "BF16"),
    }
    for l in range(L):
        lp = f"{p0}layers.{l}."
        tensors[f"{lp}ple.ple_embedding.ngram_embedding.shard_0.weight"] = ([4_101_562, 128], "BF16")
        tensors[f"{lp}ple.ple_embedding.layer_multipliers"] = ([128], "F32")
        tensors[f"{lp}input_layernorm.weight"] = ([D], "BF16")
        tensors[f"{lp}post_attention_layernorm.weight"] = ([D], "BF16")
        tensors[f"{lp}self_attn.q_proj.weight"] = ([4096, D], "BF16")
        tensors[f"{lp}self_attn.k_proj.weight"] = ([1024, D], "BF16")
        tensors[f"{lp}self_attn.v_proj.weight"] = ([1024, D], "BF16")
        tensors[f"{lp}self_attn.o_proj.weight"] = ([D, 4096], "BF16")
        tensors[f"{lp}mlp.gate.weight"] = ([E, D], "BF16")
        tensors[f"{lp}mlp.shared_expert.gate_proj.weight"] = ([512, D], "BF16")
        tensors[f"{lp}mlp.shared_expert.up_proj.weight"] = ([512, D], "BF16")
        tensors[f"{lp}mlp.shared_expert.down_proj.weight"] = ([D, 512], "BF16")
        tensors[f"{lp}mlp.experts.gate_up_proj"] = ([E, 2 * I_e, D], "BF16")
        tensors[f"{lp}mlp.experts.down_proj"] = ([E, D, I_e], "BF16")
    _write_header_safetensors(mdir / "model.safetensors", tensors)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_prebuilt_calib(cdir: Path) -> Path:
    cdir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.zeros((4, 32), dtype=torch.long), cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 32}), encoding="utf-8")
    return cdir


def test_top_level_cli_commands_and_aliases(tmp_path: Path):
    r = subprocess.run([sys.executable, "-m", "fitq", "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    for cmd in ("fitq convert", "fitq plan", "fitq probe", "fitq verify", "fitq eval", "fitq eval-compare", "fitq drafter"):
        assert cmd in r.stdout, f"missing {cmd} in fitq --help"
    assert "fitq self-calib" not in r.stdout

    mdir = _make_stub_dense(tmp_path / "m")
    cdir = _make_prebuilt_calib(tmp_path / "c")
    out = tmp_path / "o"
    for alias in ("convert", "quantize"):
        rc = subprocess.run(
            [sys.executable, "-m", "fitq", alias, str(mdir), str(out), "--bpw", "4.0", "--calib", str(cdir), "--device", "cpu", "--dry-run"],
            capture_output=True, text=True,
        )
        assert rc.returncode == 0, f"alias={alias} failed: {rc.stderr}"
        plan = json.loads(rc.stdout)
        assert plan["fitq_format"] == "2.0"
        assert "alloc_mode" not in plan
        assert plan["fast_conversion"] is False


@pytest.mark.parametrize("truncated", [False, True])
def test_hub_dry_run_reads_only_headers(tmp_path, monkeypatch, capsys, truncated):
    """Exercise the real planner with an empty Hub cache and bounded HTTP reads."""
    import urllib.request
    import huggingface_hub as hub

    source = _make_stub_dense(tmp_path / "source")
    header = (source / "model.safetensors").read_bytes()
    monkeypatch.setenv("FITQ_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def snapshot_download(*, repo_id, local_files_only=False):
        if not local_files_only:
            pytest.fail("dry run requested a full Hub snapshot")
        raise FileNotFoundError("empty cache")

    def download_config(*, repo_id, filename):
        assert filename == "config.json"
        return str(source / filename)

    ranges = []

    def read_range(request, timeout):
        ranges.append(request.get_header("Range"))
        if len(ranges) == 1:
            return io.BytesIO(header[:8])
        return io.BytesIO(header[8:-1] if truncated else header[8:])

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(hub, "hf_hub_download", download_config)
    monkeypatch.setattr(hub.HfApi, "list_repo_files", lambda self, repo_id: ["model.safetensors"])
    monkeypatch.setattr(urllib.request, "urlopen", read_range)
    args = [str(tmp_path / "out"), "--bpw", "4", "--device", "cpu", "--dry-run"]
    rc = fq_quantize.main(["org/model", *args])
    captured = capsys.readouterr()
    assert ranges == ["bytes=0-7", f"bytes=8-{len(header) - 1}"]
    assert not (tmp_path / "out").exists()
    if truncated:
        assert rc == 2
        assert "short read on header" in captured.err
        assert not captured.out
        return

    assert rc == 0, captured.err
    remote = json.loads(captured.out)
    assert (Path(remote["model"]) / "model.safetensors").read_bytes() == header

    assert fq_quantize.main([str(source), *args]) == 0
    local = json.loads(capsys.readouterr().out)
    assert remote["sizing"] == local["sizing"]
    assert [s["name"] for s in remote["stages"]] == [s["name"] for s in local["stages"]]


def test_fitq_probe_json_and_table_and_mps_mock(monkeypatch):
    # Real probe subprocess (must run fast and return valid JSON schema)
    r = subprocess.run([sys.executable, "-m", "fitq", "probe", "--json"], capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["format"] == "fitq-probe/1"
    assert doc["backend"] in ("cuda", "rocm", "mps", "cpu")
    assert doc["recommended_device"] in ("cuda", "mps", "cpu")
    assert isinstance(doc["gpus"], list)
    assert isinstance(doc["packages"], dict)
    for k in ("triton", "fast_gdn"):
        assert isinstance(doc["packages"][k], bool)
    assert isinstance(doc["compilers"], dict)

    tbl = fq_probe.format_probe_table(doc)
    assert "FITQ Hardware Probe" in tbl
    assert "FP64 Tier:" in tbl

    # Mocked Apple Silicon MPS detection
    monkeypatch.setattr(fq_probe, "_query_rocm_gpus", lambda: [])
    monkeypatch.setattr(fq_probe, "_query_nvidia_smi_detailed", lambda: [])
    monkeypatch.setattr(fq_probe, "_detect_apple_mps", lambda: {
        "id": "mps:0", "name": "Apple M4 Max (Apple MPS)",
        "vram_total_gib": 128.0, "vram_free_gib": 96.0,
        "compute_capability": "metal", "fp64_tier": "apple-silicon", "is_low_fp64": True,
    })
    mps_doc = fq_probe.probe_hardware()
    assert mps_doc["backend"] == "mps"
    assert mps_doc["recommended_device"] == "mps"
    assert fq_probe.detect_best_device(probe=mps_doc) == "mps"


def test_convert_help_tiers_presets_shard_auto_lowbit_and_effort(tmp_path: Path, capsys):
    # Tiered --help vs --help-all across all main commands; required sizing enforced on convert
    import re
    r_def = subprocess.run([sys.executable, "-m", "fitq", "convert", "--help"], capture_output=True, text=True)
    assert r_def.returncode == 0
    for f in ("--bpw", "--size", "--personalize", "--fast-conversion", "--vision", "--heal", "--eval", "--calib", "--gpus", "--yes", "--help-all"):
        assert f in r_def.stdout, f"Tier 1 flag {f} missing from default --help"
    for removed in (
        "--preset", "--mode", "--personal-data", "--text", "--vram", "--cards", "--context", "--format",
        "--quality", "--allow-lowbit", "--prefer-speed", "--max-codes", "--no-per-expert", "--pack-mode", "--depth-rebalance-beta",
    ):
        assert not re.search(rf"{re.escape(removed)}\b", r_def.stdout), f"Removed/hidden flag {removed} appeared in default --help"
    for adv_only in ("--shard-gb", "--max-expert-codes", "--width-map", "--low-disk-noresume", "--starts", "--head", "--mtp-code", "--seed"):
        assert adv_only not in r_def.stdout, f"Advanced flag {adv_only} leaked into default --help"

    r_all = subprocess.run([sys.executable, "-m", "fitq", "convert", "--help-all"], capture_output=True, text=True)
    assert r_all.returncode == 0
    for removed in (
        "--preset", "--mode", "--personal-data", "--text", "--vram", "--cards", "--context", "--format",
        "--quality", "--allow-lowbit", "--prefer-speed", "--max-codes", "--no-per-expert", "--pack-mode", "--depth-rebalance-beta",
    ):
        assert not re.search(rf"{re.escape(removed)}\b", r_all.stdout), f"Removed/hidden flag {removed} appeared in --help-all"
    for adv_f in ("--shard-gb", "--starts", "--head", "--seed", "--max-expert-codes", "--table", "--vision", "--drafter", "--mtp", "--low-disk-noresume", "--max-ram", "--dry-run", "--trust-remote-code"):
        assert adv_f in r_all.stdout, f"Advanced flag {adv_f} missing from --help-all"

    # Spot-check newly cleaned Everyday Options on eval and collect
    r_ev = subprocess.run([sys.executable, "-m", "fitq", "eval", "--help"], capture_output=True, text=True)
    assert r_ev.returncode == 0
    for f in ("--eval-set", "--full", "--rows", "--no-long", "--gpus", "--out", "--json"):
        assert f in r_ev.stdout
    for removed in ("--calib", "--preset", "--no-teacher-noise", "--teacher-noise-rows"):
        assert not re.search(rf"{re.escape(removed)}\b", r_ev.stdout)
    r_col = subprocess.run([sys.executable, "-m", "fitq", "collect", "--help"], capture_output=True, text=True)
    assert r_col.returncode == 0
    assert "--include-code" in r_col.stdout
    assert "--all-time" not in r_col.stdout and "--max-tokens" not in r_col.stdout
    r_hl = subprocess.run([sys.executable, "-m", "fitq", "heal", "--help-all"], capture_output=True, text=True)
    assert r_hl.returncode == 0
    assert "--val-data" in r_hl.stdout
    for removed in ("--val-text", "--loss", "--exact-hilo", "--offload-q", "--no-offload-q"):
        assert not re.search(rf"{re.escape(removed)}\b", r_hl.stdout)
    r_dr = subprocess.run([sys.executable, "-m", "fitq", "drafter", "--help"], capture_output=True, text=True)
    assert r_dr.returncode == 0
    assert "--format" not in r_dr.stdout and "--starts" in r_dr.stdout
    assert "t4" not in r_dr.stdout and "fq4" in r_dr.stdout

    # All 5 main subcommands support --help and --help-all cleanly
    for sub in ("plan", "convert", "collect", "heal", "eval"):
        rh = subprocess.run([sys.executable, "-m", "fitq", sub, "--help"], capture_output=True, text=True)
        rha = subprocess.run([sys.executable, "-m", "fitq", sub, "--help-all"], capture_output=True, text=True)
        assert rh.returncode == 0 and "--help-all" in rh.stdout, f"{sub} --help missing --help-all hint"
        assert rha.returncode == 0 and len(rha.stdout) > len(rh.stdout), f"{sub} --help-all did not expand flags"

    mdir_small = _make_stub_dense(tmp_path / "small")
    mdir_big = _make_large_moe_with_tables(tmp_path / "big_moe")
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    out = tmp_path / "out"

    # Bare fitq convert MODEL OUT (no --bpw or --size) MUST refuse loudly!
    with pytest.raises(fq_quantize.QuantizeError, match="specify a target bitrate"):
        fq_quantize.build_plan(
            fq_quantize.parser().parse_args([str(mdir_small), str(out), "--calib", str(cdir), "--device", "cpu", "--dry-run"])
        )

    # Default on 2.0-dev pure dense: structural fast allocation (0 s sens), 2-sided H_out, starts=1, 1x beams
    p_bal = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([str(mdir_small), str(out), "--bpw", "4.0", "--calib", str(cdir), "--device", "cpu", "--dry-run"])
    )
    assert p_bal["fitq_format"] == "2.0"
    assert "alloc_mode" not in p_bal
    assert p_bal["fast_conversion"] is False
    assert "preset" not in p_bal
    assert p_bal["starts"] == 1
    assert p_bal["effort"] is None
    assert p_bal["sensitivity_method"] == "fast"
    st_bal = {s["name"]: s for s in p_bal["stages"]}
    assert "sensitivity" not in st_bal and "plan_map" not in st_bal and "hout" in st_bal and "convert" in st_bal and "verify" in st_bal
    assert "--effort" not in st_bal["convert"]["argv"]
    assert "--shard-gb" not in st_bal["convert"]["argv"]  # small model <= 8 GiB -> single file

    # Explicit --sensitivity-method fisher on dense + --fast-conversion keeps 1-bwd Fisher (128x2) + 2-sided H_out, enables --effort fast, starts=1!
    p_fast = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([str(mdir_small), str(out), "--bpw", "4.0", "--sensitivity-method", "fisher", "--fast-conversion", "--eval", "--calib", str(cdir), "--device", "cpu", "--dry-run"])
    )
    assert p_fast["fast_conversion"] is True
    assert p_fast["starts"] == 1
    assert p_fast["effort"] == "fast"
    st_fast = {s["name"]: s for s in p_fast["stages"]}
    assert st_fast["sensitivity"]["module"] == "fitq.budget.fisher_sens"
    assert st_fast["sensitivity"]["argv"][st_fast["sensitivity"]["argv"].index("--max-rows") + 1] == "128"
    assert st_fast["sensitivity"]["argv"][st_fast["sensitivity"]["argv"].index("--probes") + 1] == "2"
    assert "--emit-hout" in st_fast["sensitivity"]["argv"]
    assert "plan_map" in st_fast and "hout" not in st_fast
    assert st_fast["convert"]["argv"][st_fast["convert"]["argv"].index("--rounding") + 1] == "twosided"
    assert st_fast["convert"]["argv"][st_fast["convert"]["argv"].index("--effort") + 1] == "fast"
    assert "eval" in st_fast and str(out / "eval_report.json") in st_fast["eval"]["argv"]

    # Bug 1 & Bug 5 fix: --size 14G + --shard-gb auto triggers 4 GiB shards on > 8 GiB Qwen4-like MoE, and 2.5 bpw needs NO --allow-lowbit on 2.0!
    p_big = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([str(mdir_big), str(out), "--size", "14G", "--table", "int8", "--calib", str(cdir), "--device", "cpu", "--dry-run"])
    )
    assert p_big["shard_gb"] == pytest.approx(4.0)
    conv_big = next(s for s in p_big["stages"] if s["name"] == "convert")["argv"]
    assert "--shard-gb" in conv_big and conv_big[conv_big.index("--shard-gb") + 1] == "4"
    assert p_big["sizing"]["gpu_weights_gb"] <= 14.01
    assert p_big["sizing"]["host_table_gb"] > 20.0

    # --shard-gb 0 forces single-file even on > 8 GiB model
    p_big_single = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([str(mdir_big), str(out), "--size", "14G", "--table", "int8", "--shard-gb", "0", "--calib", str(cdir), "--device", "cpu", "--dry-run"])
    )
    assert p_big_single["shard_gb"] == 0.0
    assert "--shard-gb" not in next(s for s in p_big_single["stages"] if s["name"] == "convert")["argv"]

    # Lowbit < 1.5 bpw warns on FITQ 2.0 without refusing; removed --format flag is rejected!
    capsys.readouterr()
    p_low20 = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([str(mdir_big), str(out), "--bpw", "1.25", "--table", "int8", "--calib", str(cdir), "--device", "cpu", "--dry-run"])
    )
    assert p_low20["fitq_format"] == "2.0"
    assert "very low bitrate" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        fq_quantize.parser().parse_args([str(mdir_big), str(out), "--format", "1.0", "--bpw", "2.5"])


def test_max_expert_codes_wiring_and_mps_preflight(tmp_path: Path, monkeypatch):
    mdir = _make_stub_dense(tmp_path / "m")
    mdir_moe = _make_large_moe_with_tables(tmp_path / "moe")
    cdir = _make_prebuilt_calib(tmp_path / "c")
    out = tmp_path / "o"

    # --max-expert-codes wired cleanly into plan, quantize, plan_map, and automap.generate (MoE)
    p_mc = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([str(mdir_moe), str(out), "--bpw", "4.0", "--table", "int8", "--sensitivity-method", "fisher", "--max-expert-codes", "2", "--calib", str(cdir), "--device", "cpu", "--dry-run"])
    )
    assert p_mc["max_expert_codes_per_layer"] == 2
    pm_cfg = next(s for s in p_mc["stages"] if s["name"] == "plan_map")["config"]
    assert pm_cfg["max_expert_codes_per_layer"] == 2
    am_mc = automap.generate(mdir_moe, bpw=4.0, fmt="2.0-dev", max_expert_codes_per_layer=2)
    assert am_mc["summary"]["max_expert_codes_per_layer"] == 2

    # Removed --max-codes flag MUST be rejected at CLI parse time
    with pytest.raises(SystemExit):
        fq_quantize.parser().parse_args([str(mdir), str(out), "--bpw", "4.0", "--max-codes", "3"])

    # Apple Silicon MPS zero-flag run: --gpus auto gracefully falls back to mps and _preflight_checks does NOT require nvcc!
    monkeypatch.setattr(fq_quantize, "parse_gpus", lambda _spec: (_ for _ in ()).throw(fq_quantize.QuantizeError("no CUDA")))
    monkeypatch.setattr(fq_quantize, "detect_best_device", lambda: "mps")
    a_mps = fq_quantize.parser().parse_args([str(mdir), str(out), "--bpw", "4.0", "--calib", str(cdir)])
    plan_mps = fq_quantize.build_plan(a_mps)
    assert plan_mps["gpus"] == []
    assert plan_mps["device"] == "mps"
    # Even if nvcc is absent, MPS preflight succeeds cleanly (no nvcc crash!)
    import shutil
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    fq_quantize._preflight_checks(plan_mps, a_mps)


def test_fitq_plan_positional_fitq2_bitrate_menu_and_preflight_card(tmp_path: Path):
    mdir = _make_large_moe_with_tables(tmp_path / "q4_stub")
    r = subprocess.run([sys.executable, "-m", "fitq", "plan", str(mdir), "--json"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    menu = json.loads(r.stdout)
    assert menu["format"] == "fitq-plan-bitrate-menu/1"
    assert menu["fitq_format"] == "2.0"
    assert [row["bpw"] for row in menu["rows"]] == [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    assert all(row["host_table_gb"] > 20.0 for row in menu["rows"])
    assert all(row["gpu_weights_gib"] > 0.0 and row["eta_default"].startswith("~") and row["eta_fast_conversion"].startswith("~") for row in menu["rows"])

    r_txt = subprocess.run([sys.executable, "-m", "fitq", "plan", str(mdir)], capture_output=True, text=True)
    assert r_txt.returncode == 0, r_txt.stderr
    assert "FITQ 2.0 Bitrate Plan" in r_txt.stdout
    assert "Host Tables" in r_txt.stdout

    # Preflight Card & confirmation prompt helper
    cdir = _make_prebuilt_calib(tmp_path / "c")
    p_big = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([str(mdir), str(tmp_path / "out"), "--size", "14G", "--table", "int8", "--calib", str(cdir), "--device", "cpu", "--dry-run"])
    )
    fake_probe = {
        "backend": "cuda", "gpu_count": 1, "fp64_tier": "1/64", "cpu_count": 16,
        "gpus": [{"id": "0", "name": "RTX PRO 6000", "vram_total_gib": 96.0, "vram_free_gib": 95.0, "fp64_tier": "1/64"}],
        "host_ram_total_gib": 128.0, "host_ram_avail_gib": 110.0, "shm_free_gib": 64.0,
    }
    card = cli_ux.format_convert_preflight_card(p_big, info={"n_layers": 40, "n_experts": 256, "has_table": True}, probe_info=fake_probe)
    assert "FITQ 2.0 · Preflight Check" in card
    assert "host tables" in card
    assert "4 GiB shards" in card
    assert "--fast-conversion" in card and "--preset" not in card

    assert cli_ux.confirm_long_run(7200.0, yes=True) is True
    assert cli_ux.confirm_long_run(1200.0, yes=False) is True

    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    assert cli_ux.confirm_long_run(7200.0, yes=False, stdin=_FakeTTY("n\n"), stderr=io.StringIO()) is False
    assert cli_ux.confirm_long_run(7200.0, yes=False, stdin=_FakeTTY("y\n"), stderr=io.StringIO()) is True


def test_eval_eval_compare_and_drafter_polish(tmp_path: Path):
    # Positional + backward-compat flag aliases on eval, eval-compare, drafter
    ep = fq_eval.build_parser()
    a_pos = ep.parse_args(["orig_dir", "quant_dir", "--out", "r.json"])
    assert (a_pos.orig, a_pos.quant, a_pos.out) == ("orig_dir", "quant_dir", "r.json")
    a_old = ep.parse_args(["--orig", "orig_dir", "--quant", "quant_dir", "--score-tokens", "all"])
    assert (a_old.orig, a_old.quant, a_old.score_tokens) == ("orig_dir", "quant_dir", "all")

    ecp = fq_eval_compare.build_parser()
    assert ecp.parse_args(["a.json", "b.json", "--out", "cmp.json"]).json_out == "cmp.json"
    assert ecp.parse_args(["a.json", "b.json", "--json-out", "cmp.json"]).json_out == "cmp.json"

    dp = fq_drafter.parser()
    da_pos = dp.parse_args(["src_d", "tgt_d", "out_d"])
    assert (da_pos.model, da_pos.target, da_pos.out, da_pos.linear) == ("src_d", "tgt_d", "out_d", "int8")
    da_old = dp.parse_args(["--model", "src_d", "--target", "tgt_d", "--out", "out_d", "--linear", "fq4"])
    assert (da_old.model, da_old.target, da_old.out, da_old.linear) == ("src_d", "tgt_d", "out_d", "fq4")

    # EXT-11 diagnostics + Macro/Median headline in format_eval_report
    scored = {
        "kl": np.array([[0.12, 0.08, 0.01, 0.02]], dtype=np.float64),
        "top1": np.array([[False, True, True, True]], dtype=np.bool_),
        "top1_prob": np.array([[0.30, 0.45, 0.95, 0.98]], dtype=np.float32),
    }
    mask = np.array([[True, True, True, True]], dtype=np.bool_)
    by_dom = {
        "code": {"kl_mean": 0.030, "kl_macro_mean": 0.030, "top1_match": 0.95, "tokens_evaluated": 100, "doc_count": 2, "hc_flip_rate": 0.0, "hc_flips": 0, "rel_delta_ppl_pct": 1.0},
        "stem": {"kl_mean": 0.050, "kl_macro_mean": 0.050, "top1_match": 0.93, "tokens_evaluated": 100, "doc_count": 2, "hc_flip_rate": 0.0, "hc_flips": 0, "rel_delta_ppl_pct": 1.2},
    }
    diag = compute_ext11_diagnostics(scored, mask, by_domain=by_dom)
    assert diag is not None
    assert diag["pivot_tokens"]["count"] == 2
    assert diag["pivot_tokens"]["kl_mean"] == pytest.approx(0.10)
    assert diag["confident_tokens"]["count"] == 2
    assert diag["confident_tokens"]["kl_mean"] == pytest.approx(0.015)
    assert diag["reasoning_domains"]["kl_mean"] == pytest.approx(0.040)

    rep = {
        "orig_model": "orig", "quant_model": "quant", "activation_route": "a8", "a8_matrices": 10,
        "a8_block_size": 128, "score_tokens_mode": "auto", "kl_mask_mode": "auto", "unpacked_single_doc": True,
        "scored_tokens": 200, "total_valid_tokens": 200, "tensors_applied": 10, "layers_evaluated": 2, "elapsed_s": 1.2,
        "text": {"source": "default", "rows": 4, "seq_len": 2048},
        "metrics": {
            "kl_mean": 0.055, "kl_p95": 0.12, "kl_p99": 0.25, "kl_max": 0.50,
            "kl_macro_mean": 0.042, "doc_count": 4, "eff_n": 3.8,
            "row_kl_median": 0.035, "row_kl_p90": 0.060, "row_kl_max": 0.080,
            "top1_match": 0.94, "top5_match": 0.99, "hc_flip_rate": 0.001, "hc_flips": 1, "hc_total": 1000,
            "ppl_orig": 5.0, "ppl_quant": 5.1, "delta_ppl": 0.1, "rel_delta_ppl_pct": 2.0,
        },
        "domain_macro": {"all_domains": {"domain_count": 2, "kl_mean": 0.040, "kl_macro_mean": 0.040, "top1_match": 0.94}},
        "by_domain": by_dom,
        "diagnostics": diag,
    }
    txt = format_eval_report(rep)
    assert "Equal-Domain Macro:" in txt
    assert "Doc Median KL:" in txt
    assert "Forward KL (macro):" in txt
    assert "Forward KL (pooled):" in txt
    assert "Token Diagnostics:" in txt
    # Equal-Domain Macro and Doc Median MUST lead ahead of Pooled KL!
    assert txt.index("Equal-Domain Macro:") < txt.index("Forward KL (pooled):")
    assert txt.index("Doc Median KL:") < txt.index("Forward KL (pooled):")


def test_official_skill_md_structure_and_public_hygiene():
    skill_path = ROOT / "SKILL.md"
    assert skill_path.is_file(), "Official SKILL.md missing at repo root"
    text = skill_path.read_text(encoding="utf-8")
    for req in (
        "fitq probe --json",
        "fitq plan",
        "fitq convert",
        "fitq verify",
        "fitq eval",
        "fitq drafter",
        "Step 1",
        "Step 2",
        "Step 3",
        "Step 4",
        "1/64",
        "1/2",
        "Apple Silicon",
        "ROCm",
        "pipeline_state.json",
    ):
        assert req in text, f"SKILL.md missing required section/token: {req!r}"

    # Strict public hygiene check: zero local workstation paths, private mounts, or AI attribution
    forbidden = (
        r"/[Uu]sers/[a-zA-Z0-9_.-]+/",
        r"/home/[a-zA-Z0-9_.-]+/",
        r"/mnt/[a-zA-Z0-9_.-]+/",
        r"\bprivate[-_ ]?heal\b",
        r"\bprivate[-_ ]?moat\b",
        r"Co-Authored-By:",
        r"\bgenerated by (?:an? )?ai\b",
    )
    for pat in forbidden:
        assert not re.search(pat, text, flags=re.IGNORECASE), f"Public hygiene leak in SKILL.md matching {pat!r}"


def test_convert_power_user_head_mtp_code_seed_and_dead_flags_removed(tmp_path: Path):
    """--head, --mtp-code, and --seed forward cleanly in build_plan(), and deleted legacy R&D/1.0/VRAM flags are gone."""
    from fitq.convert import cli_args as drv_cli_args

    mdir = _make_stub_dense(tmp_path / "m")
    cdir = _make_prebuilt_calib(tmp_path / "c")
    out = tmp_path / "o"

    # 1. --head, --mtp-code (with --mtp keep), and --seed forward cleanly to sensitivity + convert
    a = fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "4.0", "--sensitivity-method", "fisher", "--calib", str(cdir),
        "--head", "fq6", "--mtp", "keep", "--mtp-code", "fq5", "--seed", "42",
        "--device", "cpu", "--dry-run",
    ])
    p = fq_quantize.build_plan(a)
    assert p["head"] == "fq6"
    assert p["mtp_code"] == "fq5"
    assert p["seed"] == 42
    st_map = {s["name"]: s for s in p["stages"]}
    s_argv = st_map["sensitivity"]["argv"]
    c_argv = st_map["convert"]["argv"]
    assert s_argv[s_argv.index("--seed") + 1] == "42"
    assert c_argv[c_argv.index("--head") + 1] == "fq6"
    assert c_argv[c_argv.index("--mtp") + 1] == "fq5"
    assert c_argv[c_argv.index("--seed") + 1] == "42"
    assert st_map["convert"]["head_explicit"] is True

    # Explicit --head MUST survive _patch_convert_argv_from_plan_map!
    pm_res = tmp_path / "plan_map_result.json"
    pm_res.write_text(json.dumps({"head_width": "plain8", "bits": 4}), encoding="utf-8")
    patched = fq_quantize._patch_convert_argv_from_plan_map(c_argv, pm_res, required=True, head_explicit=True)
    assert patched[patched.index("--head") + 1] == "fq6"
    patched_auto = fq_quantize._patch_convert_argv_from_plan_map(c_argv, pm_res, required=True, head_explicit=False)
    assert patched_auto[patched_auto.index("--head") + 1] == "plain8"

    # --head exact & plain8 accepted; --mtp-code with --mtp omit refused
    p_ex = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "4.0", "--calib", str(cdir), "--head", "exact", "--device", "cpu", "--dry-run",
    ]))
    assert p_ex["head"] == "exact"
    assert fq_quantize.plan_signature(p_ex) != fq_quantize.plan_signature(p)

    with pytest.raises(fq_quantize.QuantizeError, match="--mtp-code cannot be combined"):
        fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(mdir), str(out), "--bpw", "4.0", "--calib", str(cdir),
            "--mtp", "omit", "--mtp-code", "fq4", "--device", "cpu", "--dry-run",
        ]))

    # 2. Deleted dead legacy R&D / 1.0 / VRAM flags are genuinely gone from driver, plan, and quantize parsers
    drv_opts = {o for act in drv_cli_args.parser()._actions for o in act.option_strings}
    for dead in (
        "--block-order", "--hout-labels", "--gptq-v2", "--sign-groups", "--text-legacy", "--sampletext-root",
        "--swap-proof", "--swap-verify", "--upstream-lambda", "--upstream-rho", "--upstream-ridge",
        "--upstream-stages", "--attn", "--end", "--save-orig", "--check-text", "--trunc-rerun",
        "--protect-bulk-factor", "--spot-rule", "--spot-every", "--spot-log", "--cover-policy",
    ):
        assert dead not in drv_opts, f"dead flag {dead} still present on fitq.convert.cli_args"

    plan_opts = {o for act in fq_plan.parser()._actions for o in act.option_strings}
    quant_opts = {o for act in fq_quantize.parser()._actions for o in act.option_strings}
    for name, opts in (("plan", plan_opts), ("quantize", quant_opts)):
        for dead in (
            "--sensitivity-mode", "--vram", "--cards", "--parallel", "--context", "--users",
            "--kv-dtype", "--reserve", "--include-vision-vram",
            "--format", "--quality", "--alloc", "--allow-lowbit", "--probe-pair",
            "--dense-chaos-debias", "--personal-layer-weight",
            "--prefer-speed", "--max-codes", "--no-per-expert", "--pack-mode", "--depth-rebalance-beta",
        ):
            assert dead not in opts, f"dead flag {dead} still present on {name}"


def test_low_disk_requires_full_noresume_flag(capsys):
    from fitq.convert import cli_args

    flag = "--low-disk-noresume"
    args = ["--model", "model", "--bits", "4", "--out", "out"]
    for parser in (fq_quantize.parser(), cli_args.parser()):
        assert not parser.parse_args(args).low_disk
        assert parser.parse_args([*args, flag]).low_disk
        for bad in (flag.removesuffix("-noresume"), "--low-disk-resumeoff"):
            with pytest.raises(SystemExit) as exc:
                parser.parse_args([*args, bad])
            assert exc.value.code == 2
            assert "unrecognized arguments" in capsys.readouterr().err

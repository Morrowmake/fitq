# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for CLI, planner, collect, and heal fixes from clean-room SKILL.md audits."""
from __future__ import annotations

import json
from pathlib import Path

from fitq.budget import inspect_model, memory as mem
from fitq import plan as fq_plan
from fitq.heal import cli as heal_cli
from fitq.text import collect_cli, sessions as text_sessions


def test_estimate_conversion_resources_fused_hout_skips_activation_spool():
    """Fused MoE H_out omits all-layer activation spool while non-fused Dense retains it."""
    common = dict(
        n_layers=40,
        hidden_size=2048,
        max_layer_params=600_000_000,
        max_linear_dim=2048,
        is_moe=True,
        calib_rows=256,
        seq_len=2048,
        total_params=35_000_000_000,
        orig_model_bytes=70_000_000_000,
        n_gpus=4,
    )
    est_standalone = mem.estimate_conversion_resources(**common, fused_hout=False)
    est_fused = mem.estimate_conversion_resources(**common, fused_hout=True)

    assert est_fused["n_gpus"] == 4
    assert est_fused["shared_hout_reduce"] is True
    assert est_fused["fused_hout"] is True
    assert est_fused["estimated_hout_disk_gb"] < 15.0
    assert est_fused["estimated_scratch_disk_gb"] < est_standalone["estimated_scratch_disk_gb"] * 0.25


def test_format_missing_table_error_includes_fq6_and_fp8_guidance():
    """Missing --table error lists fq6 and clarifies FP8 exact vs int8."""
    info_fp8 = {
        "table_bytes_by_mode": {
            "exact": 196.61e9,
            "int8row": 198.15e9,
            "fq6": 149.00e9,
            "fq4": 99.50e9,
        },
        "host_table_const_bytes": 0.0,
        "table_source_dtypes": ["F8_E4M3"],
    }
    msg = inspect_model.format_missing_table_error(info_fp8)
    assert "--table fq6" in msg
    assert "149.00 GB" in msg
    assert "larger than exact" in msg


def test_collect_list_projects_resolves_codex_session_meta_cwd(tmp_path: Path):
    """list_discovered_projects peels line-1 Codex session_meta.payload.cwd instead of collapsing to _codex."""
    codex_dir = tmp_path / ".codex" / "sessions" / "2026" / "12" / "25"
    codex_dir.mkdir(parents=True)
    for name, cwd in (("s1.jsonl", "/work/rust-engine"), ("s2.jsonl", "/work/py-ml")):
        rec = {"type": "session_meta", "payload": {"id": name, "cwd": cwd}}
        (codex_dir / name).write_text(json.dumps(rec) + "\n", encoding="utf-8")

    inv = text_sessions.list_discovered_projects(sources=["codex"], home_dir=tmp_path)
    proj_names = {row["project"] for row in inv}
    assert proj_names == {"rust-engine", "py-ml"}
    assert "_codex" not in proj_names


def test_collect_cli_help_includes_json_and_dry_run_shows_eval_split(tmp_path: Path, capsys):
    """Everyday --help lists --json and --eval-out --dry-run prints train/eval split counts."""
    help_txt = collect_cli.parser(show_all=False).format_help()
    assert "--json" in help_txt

    src_dir = tmp_path / "sessions"
    src_dir.mkdir()
    for i in range(10):
        fp = src_dir / f"s{i:02d}.jsonl"
        rows = [
            {
                "type": "user",
                "cwd": "/work/app",
                "timestamp": f"2026-12-{10 + i:02d}T10:00:00Z",
                "message": {"role": "user", "content": f"Refactor module {i} in detail " + ("word " * 80)},
            },
            {
                "type": "assistant",
                "timestamp": f"2026-12-{10 + i:02d}T10:01:00Z",
                "message": {"role": "assistant", "content": f"Updated module {i} cleanly " + ("code " * 120)},
            },
        ]
        fp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_p = tmp_path / "calib.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    rc = collect_cli.main([str(src_dir), "-o", str(out_p), "--eval-out", str(eval_p), "--dry-run", "--sampling", "all"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Held-out eval preview:" in out
    assert not out_p.exists()
    assert not eval_p.exists()


def test_heal_dry_run_includes_personalize_and_rollback(tmp_path: Path, capsys):
    """fitq heal --personalize --dry-run echoes personalize, calib, and rollback_out."""
    orig = tmp_path / "orig"
    quant = tmp_path / "quant"
    pers = tmp_path / "pers.jsonl"
    orig.mkdir()
    quant.mkdir()
    pers.write_text('{"text": "hello world"}\n', encoding="utf-8")

    rc = heal_cli.main([str(orig), str(quant), "--personalize", str(pers), "--dry-run"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["personalize"] == str(pers)
    assert doc["calib"] == str(pers)
    assert doc["rollback_out"].endswith("pre_personal_heal_rollback.safetensors")


def test_plan_resolve_n_gpus_explicit_list():
    assert fq_plan._resolve_plan_n_gpus("0,1,2,3") == 4
    assert fq_plan._resolve_plan_n_gpus("0") == 1

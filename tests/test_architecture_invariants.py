# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Permanent anti-sprawl, module-boundary, and cross-command budget-parity CI guards."""
from __future__ import annotations

import ast
import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
FITQ_DIR = ROOT / "fitq"

ORCHESTRATION_FILES = (
    FITQ_DIR / "budget" / "auto_sensitivity.py",
    FITQ_DIR / "convert" / "driver.py",
    FITQ_DIR / "convert" / "hout.py",
    FITQ_DIR / "budget" / "automap.py",
    FITQ_DIR / "eval.py",
    FITQ_DIR / "quantize.py",
)

MAX_ORCH_LINES = 2050
MAX_FAMILY_CORE_LINES = 1500
FAMILY_CORE_FILES = (
    FITQ_DIR / "convert" / "settings.py",
    FITQ_DIR / "convert" / "hf_generic.py",
    FITQ_DIR / "convert" / "arch.py",
)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.add(node.module)
                for alias in node.names:
                    mods.add(f"{node.module}.{alias.name}")
    return mods


def _top_level_defs(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def test_file_size_ceiling_enforced():
    """No orchestration file (or any Python module under fitq/) may exceed the 2,050-line anti-sprawl ceiling."""
    for p in ORCHESTRATION_FILES:
        assert p.is_file(), f"missing orchestration file: {p}"
        n_lines = len(p.read_text(encoding="utf-8").splitlines())
        assert n_lines <= MAX_ORCH_LINES, f"{p.relative_to(ROOT)} has {n_lines} lines (> {MAX_ORCH_LINES} ceiling)"

    oversized = []
    for p in sorted(FITQ_DIR.rglob("*.py")):
        n_lines = len(p.read_text(encoding="utf-8").splitlines())
        if n_lines > MAX_ORCH_LINES:
            oversized.append((str(p.relative_to(ROOT)), n_lines))
    assert not oversized, f"fitq/ files exceeding {MAX_ORCH_LINES}-line ceiling: {oversized}"

    family_oversized = []
    family_targets = list(FAMILY_CORE_FILES) + sorted((FITQ_DIR / "convert" / "families").glob("*.py"))
    for p in family_targets:
        assert p.is_file(), f"missing family/settings core file: {p}"
        n_lines = len(p.read_text(encoding="utf-8").splitlines())
        if n_lines > MAX_FAMILY_CORE_LINES:
            family_oversized.append((str(p.relative_to(ROOT)), n_lines))
    assert not family_oversized, (
        f"settings/arch/families files exceeding {MAX_FAMILY_CORE_LINES}-line ceiling: {family_oversized}"
    )


def test_a8_module_has_clean_boundaries():
    """fitq/convert/a8.py owns quantize_activation_a8 cleanly with zero imports of fitq.eval or fitq.text.ingest."""
    a8_path = FITQ_DIR / "convert" / "a8.py"
    assert a8_path.is_file()
    mods = _imported_modules(a8_path)
    for forbidden in ("fitq.eval", "fitq.text.ingest", "fitq.budget.auto_sensitivity", "fitq.quantize"):
        assert not any(m == forbidden or m.startswith(forbidden + ".") for m in mods), (
            f"fitq/convert/a8.py must not import {forbidden}; found {sorted(mods)}"
        )
    defs = _top_level_defs(a8_path)
    for sym in (
        "quantize_activation_a8", "a8_matmul_hilo", "bind_a8_linear", "attach_a8_input_hook",
        "bind_a8_experts", "attach_layer_a8_hooks", "a8_layer_context",
    ):
        assert sym in defs, f"fitq/convert/a8.py missing canonical symbol {sym}"

    # Single definition across entire fitq/ tree
    def_files = [
        str(p.relative_to(ROOT))
        for p in sorted(FITQ_DIR.rglob("*.py"))
        if "quantize_activation_a8" in _top_level_defs(p)
    ]
    assert def_files == ["fitq/convert/a8.py"], f"duplicate quantize_activation_a8 definitions: {def_files}"
    assert "fitq.convert.a8" in _imported_modules(FITQ_DIR / "eval.py")
    assert "fitq.convert.a8" in _imported_modules(FITQ_DIR / "budget" / "auto_sensitivity.py")


def test_single_source_of_truth_definitions_and_wiring():
    """Shared runner, schema, solver, memory hout estimators, subprocess_orch, and driver_workers are single-sourced."""
    # 1. /proc/meminfo path literal read ONLY in fitq/convert/runner.py
    meminfo_readers = []
    for p in sorted(FITQ_DIR.rglob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for arg in list(node.args) + [kw.value for kw in node.keywords]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value == "/proc/meminfo":
                        meminfo_readers.append(str(p.relative_to(ROOT)))
    assert set(meminfo_readers) == {"fitq/convert/runner.py"}, f"/proc/meminfo must only be read in runner.py: {meminfo_readers}"

    # 2. Text schema symbols live ONLY in fitq/text/schema.py
    for sym in ("CALIB_DOMAIN_WEIGHTS_V4", "EVAL_DOMAIN_WEIGHTS_V4", "allocate_counts"):
        def_files = [
            str(p.relative_to(ROOT))
            for p in sorted(FITQ_DIR.rglob("*.py"))
            if sym in _top_level_defs(p)
        ]
        assert def_files == ["fitq/text/schema.py"], f"{sym} must be defined only in fitq/text/schema.py: {def_files}"

    # 3. Hout scratch/segment estimators live ONLY in fitq/budget/memory.py
    for sym in ("hout_scratch_per_row_bytes", "estimate_hout_segment", "select_hout_row_chunk"):
        def_files = [
            str(p.relative_to(ROOT))
            for p in sorted(FITQ_DIR.rglob("*.py"))
            if sym in _top_level_defs(p)
        ]
        assert def_files == ["fitq/budget/memory.py"], f"{sym} must be defined only in fitq/budget/memory.py: {def_files}"

    # 4. solve.py is a thin backward-compatible shim over solver.py
    solve_lines = len((FITQ_DIR / "budget" / "solve.py").read_text(encoding="utf-8").splitlines())
    assert solve_lines <= 30, f"fitq/budget/solve.py should stay a thin shim (got {solve_lines} lines)"
    assert "fitq.budget.solver" in _imported_modules(FITQ_DIR / "budget" / "solve.py")

    # 5. Required cross-file sharing wiring
    for rel, required_mod in (
        ("fitq/budget/auto_sensitivity.py", "fitq.convert.runner"),
        ("fitq/convert/hout.py", "fitq.convert.runner"),
        ("fitq/eval.py", "fitq.convert.runner"),
        ("fitq/convert/driver.py", "fitq.convert.runner"),
        ("fitq/convert/runtime/streamio.py", "fitq.convert.runner"),
        ("fitq/text/ingest.py", "fitq.text.schema"),
        ("fitq/text/self_calib.py", "fitq.text.schema"),
        ("fitq/budget/auto_sensitivity.py", "fitq.text.schema"),
        ("fitq/eval.py", "fitq.text.schema"),
        ("fitq/quantize.py", "fitq.text.schema"),
        ("fitq/plan.py", "fitq.budget.solver"),
        ("fitq/quantize.py", "fitq.budget.solver"),
        ("fitq/budget/automap.py", "fitq.budget.solver"),
        ("fitq/quantize.py", "fitq.convert.runtime.subprocess_orch"),
        ("fitq/convert/hout.py", "fitq.convert.runtime.subprocess_orch"),
        ("fitq/convert/driver.py", "fitq.convert.runtime.subprocess_orch"),
        ("fitq/convert/driver.py", "fitq.convert.driver_workers"),
    ):
        mods = _imported_modules(ROOT / rel)
        assert required_mod in mods, f"{rel} must import shared module {required_mod}"


def test_runner_available_host_ram_respects_cgroup_caps(tmp_path: Path):
    """runner.available_host_ram_bytes enforces container cgroup v2/v1 caps tighter than /proc/meminfo."""
    from fitq.convert.runner import available_host_ram_bytes

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       262144000 kB\nMemAvailable:   200000000 kB\n", encoding="utf-8")
    v2_max = tmp_path / "v2.max"
    v2_cur = tmp_path / "v2.cur"
    v2_max.write_text(str(64 << 30), encoding="utf-8")
    v2_cur.write_text(str(20 << 30), encoding="utf-8")
    no_v1 = tmp_path / "missing"

    got = available_host_ram_bytes(
        meminfo_path=meminfo, cgroup_v2_max=v2_max, cgroup_v2_cur=v2_cur, cgroup_v1_lim=no_v1, cgroup_v1_use=no_v1
    )
    assert got == (44 << 30)

    # Control: without cgroup cap, returns raw MemAvailable
    raw = available_host_ram_bytes(
        meminfo_path=meminfo, cgroup_v2_max=no_v1, cgroup_v2_cur=no_v1, cgroup_v1_lim=no_v1, cgroup_v1_use=no_v1
    )
    assert raw == 200_000_000 * 1024
    assert got < raw


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_prebuilt_calib(path: Path, n_rows: int = 4, seq_len: int = 32, vocab: int = 64) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    ids = torch.randint(0, vocab, (n_rows, seq_len), generator=torch.Generator().manual_seed(7), dtype=torch.int64)
    torch.save(ids, path / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": f"inv_{sha[:12]}",
        "rows": n_rows, "base_rows": n_rows, "seq_len": seq_len,
        "files": {"tokens.pt": {"rows": n_rows, "seq_len": seq_len, "ids_sha256": sha}},
    }), encoding="utf-8")
    return path


def _make_synthetic_archetype(model_dir: Path, kind: str) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    D, V, n_layers = 512, 4096, 6
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    if kind == "dense":
        cfg = {
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": 1536,
            "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 64, "vocab_size": V,
        }
        for l in range(n_layers):
            p = f"model.layers.{l}."
            tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
            tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
            tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
            tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
            tensors[p + "mlp.gate_proj.weight"] = ([1536, D], "BF16")
            tensors[p + "mlp.up_proj.weight"] = ([1536, D], "BF16")
            tensors[p + "mlp.down_proj.weight"] = ([D, 1536], "BF16")
            tensors[p + "input_layernorm.weight"] = ([D], "BF16")
            tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    else:
        n_exp, topk, I_e = 16, 4, 256
        cfg = {
            "architectures": ["MixtralForCausalLM"], "model_type": "mixtral",
            "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": I_e,
            "num_local_experts": n_exp, "num_experts_per_tok": topk,
            "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 64, "vocab_size": V,
        }
        if kind == "looped_moe":
            cfg["loop_count"] = 2
            cfg["loop_start"] = 2
            cfg["loop_end"] = 4
        for l in range(n_layers):
            p = f"model.layers.{l}."
            tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
            tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
            tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
            tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
            tensors[p + "block_sparse_moe.gate.weight"] = ([n_exp, D], "BF16")
            for e in range(n_exp):
                ep = f"{p}block_sparse_moe.experts.{e}."
                tensors[ep + "w1.weight"] = ([I_e, D], "BF16")
                tensors[ep + "w3.weight"] = ([I_e, D], "BF16")
                tensors[ep + "w2.weight"] = ([D, I_e], "BF16")
            tensors[p + "input_layernorm.weight"] = ([D], "BF16")
            tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_st_header(model_dir / "model.safetensors", tensors)
    return model_dir


@pytest.mark.parametrize("kind", ["dense", "moe", "looped_moe"])
@pytest.mark.parametrize("mode", ["bpw", "vram"])
def test_cross_command_budget_parity_plan_quantize_automap(tmp_path: Path, kind: str, mode: str):
    """plan.compute_plan, quantize._build_plan_with_automap, and automap.generate resolve identical budgets & maps."""
    from fitq import plan as plan_mod, quantize as quant_mod
    from fitq.budget import automap

    mdir = _make_synthetic_archetype(tmp_path / f"model_{kind}", kind)
    cdir = _make_prebuilt_calib(tmp_path / f"calib_{kind}")
    out_dir = tmp_path / f"out_{kind}_{mode}"

    common = ["--model", str(mdir), "--quality", "standard", "--allow-lowbit"]
    if mode == "bpw":
        target_args = ["--bpw", "4.0"]
        am_kw = {"bpw": 4.0, "quality": "standard", "allow_lowbit": True, "fmt": "2.0-dev"}
    else:
        target_args = ["--vram", "8", "--context", "4096"]
        am_kw = {"vram_gib": 8.0, "context_tokens": 4096, "quality": "standard", "allow_lowbit": True, "fmt": "2.0-dev"}

    p_args = plan_mod.parser().parse_args([*common, *target_args])
    p_res = plan_mod.compute_plan(mdir, plan_mod.parse_targeting_options(p_args))

    q_args = quant_mod.parser().parse_args([*common, *target_args, "--out", str(out_dir), "--text", str(cdir), "--dry-run"])
    q_plan, q_map = quant_mod._build_plan_with_automap(q_args)

    am_res = automap.generate(mdir, **am_kw)

    p_sum = p_res["summary"]
    q_sum = q_plan["auto_width_map"]
    a_sum = am_res["summary"]

    for field in ("target_bpw", "predicted_bpw", "predicted_gb", "head_width", "needs_lowbit", "lowbit_params"):
        assert p_sum[field] == a_sum[field], f"{kind}/{mode}: plan vs automap mismatch on {field}"
        assert q_sum[field] == a_sum[field], f"{kind}/{mode}: quantize vs automap mismatch on {field}"
    assert p_res["width_map"] == am_res["width_map"]
    assert q_map == am_res["width_map"]


def test_cross_command_shared_refusal_gates(tmp_path: Path):
    """plan and quantize enforce identical refusal gates via fitq.budget.solver."""
    from fitq import plan as plan_mod, quantize as quant_mod

    mdir = _make_synthetic_archetype(tmp_path / "dense_refuse", "dense")
    cdir = _make_prebuilt_calib(tmp_path / "calib_refuse")
    out_dir = tmp_path / "out_refuse"

    p_speed = plan_mod.parser().parse_args(["--model", str(mdir), "--bpw", "4.0", "--prefer-speed"])
    with pytest.raises(plan_mod.PlanError, match="--prefer-speed"):
        plan_mod.compute_plan(mdir, plan_mod.parse_targeting_options(p_speed))
    with pytest.raises(quant_mod.QuantizeError, match="--prefer-speed"):
        quant_mod.build_plan(quant_mod.parser().parse_args([
            "--model", str(mdir), "--bpw", "4.0", "--prefer-speed", "--out", str(out_dir), "--text", str(cdir), "--dry-run",
        ]))

    p_multi = plan_mod.parser().parse_args(["--model", str(mdir), "--bpw", "4.0", "--target-gb", "1.0"])
    with pytest.raises(plan_mod.PlanError, match="at most one"):
        plan_mod.compute_plan(mdir, plan_mod.parse_targeting_options(p_multi))
    with pytest.raises(quant_mod.QuantizeError, match="at most one"):
        quant_mod.build_plan(quant_mod.parser().parse_args([
            "--model", str(mdir), "--bpw", "4.0", "--target-gb", "1.0", "--out", str(out_dir), "--text", str(cdir), "--dry-run",
        ]))

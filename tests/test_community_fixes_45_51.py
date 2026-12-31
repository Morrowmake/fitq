# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive tests & planted-fault controls for community fixes #45, #46, #48, #49, #50, #51 in FITQ 2.0-dev."""
from __future__ import annotations

import ast
from collections import Counter
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types
import weakref

import pytest
import torch
import torch.nn as nn

from fitq import verify
from fitq.budget.probe_math import _rotated_standin_3d_multi
from fitq.convert.capture import HessianHooks, UpstreamTap
from fitq.convert.families import base as fbase
from fitq.convert.families._common import DEFAULT_OFFLOAD_TAP_CHUNK
from fitq.convert.runtime.subprocess_orch import subprocess_env
from fitq.format import blockfp_gpu
from fitq.format import container as hx
from fitq.format.records import ExactTensor

REPO_ROOT = Path(__file__).resolve().parents[1]


# ====================================================================================================
# 1. Issue #48: Default NUMPY_MADVISE_HUGEPAGE=0 without overriding explicit user setting
# ====================================================================================================
def test_issue48_import_fitq_defaults_numpy_madvise_hugepage():
    """Importing fitq or fitq.cli defaults NUMPY_MADVISE_HUGEPAGE=0 before numpy is imported."""
    env = {k: v for k, v in os.environ.items() if k != "NUMPY_MADVISE_HUGEPAGE"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = (
        "import os, sys; "
        "assert 'numpy' not in sys.modules; "
        "assert 'NUMPY_MADVISE_HUGEPAGE' not in os.environ; "
        "import fitq; "
        "assert 'numpy' not in sys.modules, 'import fitq must stay numpy-free'; "
        "print(os.environ.get('NUMPY_MADVISE_HUGEPAGE', 'MISSING'))"
    )
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"failed: {r.stderr}"
    assert r.stdout.strip() == "0"


def test_issue48_respects_explicit_user_override():
    """Explicit user NUMPY_MADVISE_HUGEPAGE=1 must NEVER be clobbered by fitq or fitq.cli."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "NUMPY_MADVISE_HUGEPAGE": "1"}
    code = (
        "import os, fitq, fitq.cli; "
        "print(os.environ.get('NUMPY_MADVISE_HUGEPAGE', 'MISSING'))"
    )
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"failed: {r.stderr}"
    assert r.stdout.strip() == "1"


def test_issue48_subprocess_env_defaults_and_preserves_override(monkeypatch):
    """subprocess_env() sets NUMPY_MADVISE_HUGEPAGE=0 when unset and preserves explicit user/extra_env values."""
    monkeypatch.delenv("NUMPY_MADVISE_HUGEPAGE", raising=False)
    assert subprocess_env()["NUMPY_MADVISE_HUGEPAGE"] == "0"
    assert subprocess_env({"NUMPY_MADVISE_HUGEPAGE": "1"})["NUMPY_MADVISE_HUGEPAGE"] == "1"

    monkeypatch.setenv("NUMPY_MADVISE_HUGEPAGE", "1")
    assert subprocess_env()["NUMPY_MADVISE_HUGEPAGE"] == "1"


# ====================================================================================================
# 2. PR #51: Delete ex_mod_l before next layer build in fitq/eval.py
# ====================================================================================================
def test_pr51_eval_loop_deletes_ex_mod_l_ast():
    """Verify _run_eval_passes deletes ex_mod_l after reading has_offload inside nested with-blocks."""
    import fitq.eval as fitq_eval

    src = inspect.getsource(fitq_eval._run_eval_passes)
    tree = ast.parse(src)

    def _iter_stmt_blocks(stmts):
        yield stmts
        for s in stmts:
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(s, attr, None)
                if isinstance(sub, list):
                    yield from _iter_stmt_blocks(sub)

    found_assign = False
    found_del_after_assign = False
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            for stmts in _iter_stmt_blocks(node.body):
                assigned_idx = None
                deleted_idx = None
                for i, st in enumerate(stmts):
                    if isinstance(st, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "ex_mod_l" for t in st.targets
                    ):
                        assigned_idx = i
                    if isinstance(st, ast.Delete) and any(
                        isinstance(t, ast.Name) and t.id == "ex_mod_l" for t in st.targets
                    ):
                        deleted_idx = i
                if assigned_idx is not None:
                    found_assign = True
                    if deleted_idx is not None and deleted_idx > assigned_idx:
                        found_del_after_assign = True

    assert found_assign, "expected ex_mod_l assignment in _run_eval_passes"
    assert found_del_after_assign, "ex_mod_l must be deleted before next build_layer() runs"


def test_pr51_weakref_planted_fault_control():
    """Planted-fault control: deleting ex_mod_l frees layer 0 experts before layer 1 builds; omitting it leaks them."""

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.Linear(4, 4, bias=False)

    refs = []
    for lid in range(2):
        if lid == 1:
            gc.collect()
            assert refs[0]() is None, "layer 0 experts must be freed before layer 1 builds"
        layer = _DummyLayer()
        refs.append(weakref.ref(layer.experts))
        ex_mod_l = layer.experts
        _ = getattr(ex_mod_l, "_offload_experts", False)
        del ex_mod_l
        del layer

    # Planted-fault control: omitting `del ex_mod_l` keeps layer 0 experts alive at layer 1 build time.
    fault_refs = []
    alive_at_l1 = False
    for lid in range(2):
        if lid == 1:
            gc.collect()
            alive_at_l1 = fault_refs[0]() is not None
        layer = _DummyLayer()
        fault_refs.append(weakref.ref(layer.experts))
        ex_mod_l = layer.experts  # noqa: F841 - intentionally retained
        del layer
    assert alive_at_l1, "planted-fault control must observe retained experts when del ex_mod_l is omitted"


# ====================================================================================================
# 3. PR #50: Downsample valid_mask for sequence-compressed projections (HessianHooks & UpstreamTap)
# ====================================================================================================
class _CompressedIndexer(nn.Module):
    def __init__(self, in_features: int = 8, out_features: int = 4):
        super().__init__()
        self.wk = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wk(x)


def test_pr50_hessian_hooks_compressed_valid_mask_and_planted_fault():
    """Sequence-compressed [B, S//r, D] input downsamples valid_mask via .any(dim=-1) and excludes padding."""
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = _CompressedIndexer(8, 4).to(dev)
    hooks = HessianHooks(mod)

    x = torch.randn(2, 4, 8, device=dev)
    x[0, 3, :] = 1e4
    x[1, 2:, :] = 1e4

    valid_mask = torch.tensor(
        [
            [True, True, True, True, True, False, False, False],  # slot 2 partially valid, slot 3 all-pad
            [True, True, True, True, False, False, False, False],  # slots 2..3 all-pad
        ],
        dtype=torch.bool,
    )
    hooks.valid_mask = valid_mask
    _ = mod(x)
    hooks.reset_call()
    hooks.remove()

    expected_keep = valid_mask.reshape(-1, 2).any(dim=-1)
    assert int(expected_keep.sum().item()) == 5
    X_valid = x.reshape(-1, 8)[expected_keep.to(dev)].double()
    expected_H = (X_valid.T @ X_valid).cpu()

    assert hooks.n["wk"] == 5
    torch.testing.assert_close(hooks.H["wk"].double().cpu(), expected_H, rtol=1e-4, atol=1e-4)

    # Planted-fault control: flipping one padding bit to True includes the poisoned 1e4 slot and diverges by > 1e6.
    hooks_fault = HessianHooks(mod)
    fault_mask = valid_mask.clone()
    fault_mask[0, 7] = True
    hooks_fault.valid_mask = fault_mask
    _ = mod(x)
    hooks_fault.reset_call()
    hooks_fault.remove()
    assert hooks_fault.n["wk"] == 6
    assert (hooks_fault.H["wk"].double().cpu() - expected_H).abs().max().item() > 1e6


def test_pr50_compressed_valid_mask_refuses_non_divisible_and_wrong_batch():
    """Non-divisible valid_mask length and mismatched 2D batch size both fail loudly (no silent fallback)."""
    mod = _CompressedIndexer(8, 4)
    hooks = HessianHooks(mod)
    x = torch.randn(2, 4, 8)

    hooks.valid_mask = torch.ones(2, 7, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="valid_mask tokens"):
        _ = mod(x)

    hooks.reset_call()
    hooks.valid_mask = torch.ones(4, 4, dtype=torch.bool)  # 16 tokens divisible by 8, but batch 4 != 2
    with pytest.raises(RuntimeError, match="valid_mask tokens"):
        _ = mod(x)
    hooks.remove()


def test_pr50_upstream_tap_compressed_valid_mask():
    """UpstreamTap also supports sequence-compressed [B, S//r, D] projections with valid_mask."""
    torch.manual_seed(1)
    mod = _CompressedIndexer(8, 4)
    tap = UpstreamTap(mod, {"wk": "wk"})
    x0 = torch.randn(2, 4, 8)
    xt = x0 + 0.1 * torch.randn(2, 4, 8)
    x0[0, 3, :] = 1e4
    xt[0, 3, :] = -1e4

    valid_mask = torch.tensor(
        [
            [True, True, True, True, True, False, False, False],
            [True, True, True, True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    tap.valid_mask = valid_mask
    tap.pair(mod, x0, xt)
    tap.remove()

    keep = valid_mask.reshape(-1, 2).any(dim=-1)
    X0 = x0.reshape(-1, 8)[keep].double()
    E = (xt.reshape(-1, 8)[keep].float() - x0.reshape(-1, 8)[keep].float()).double()
    assert tap.n["wk"] == 5
    torch.testing.assert_close(tap.C["wk"].double(), X0.T @ E, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(tap.N["wk"].double(), E.T @ E, rtol=1e-4, atol=1e-4)


# ====================================================================================================
# 4. PR #49: Conditional ExpertTap working set in _plan_layer_offload
# ====================================================================================================
_GIB = 1 << 30
_DSV_E, _DSV_D, _DSV_I = 424, 5120, 2304
from fitq.convert.families._common import estimate_moe_working_bytes as _est_moe_work
_TAP_FORMULA, _ROUND_FORMULA = _est_moe_work(min(_DSV_E, DEFAULT_OFFLOAD_TAP_CHUNK), _DSV_D, _DSV_I)
_WORK_FORMULA = max(_TAP_FORMULA, _ROUND_FORMULA)
_REASON_RE = re.compile(
    r"experts\+dense\+work ([\d.]+) GiB \(experts ([\d.]+) \+ dense ([\d.]+) \+ "
    r"tap\[(\d+)\] ([\d.]+) / round\[\d+\] ([\d.]+)\)"
)
_EXPERT_KEYS = {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}


def _probe_offload(taps_alloc, tap_chunk):
    _Arch = type("ProbeArch", (fbase.FamilyAdapter,), {})
    _Arch.__abstractmethods__ = frozenset()
    arch = object.__new__(_Arch)
    arch.dev, arch.dtype, arch.moe = "cpu", torch.bfloat16, True
    arch.st = types.SimpleNamespace(arch={"experts": {"module": "mlp.experts"}})
    arch._offload_free_vram_override = 64 * _GIB
    arch.offload_tap_chunk = tap_chunk
    arch.expert_taps_alloc = taps_alloc
    cap: list[str] = []
    arch.offload_log = cap.append
    meta = lambda *s: torch.empty(s, dtype=torch.bfloat16, device="meta")
    raw = {
        "mlp.experts.gate_up_proj": meta(_DSV_E, 2 * _DSV_I, _DSV_D),
        "mlp.experts.down_proj": meta(_DSV_E, _DSV_D, _DSV_I),
        "mlp.dense.weight": meta(int(2.5 * _GIB // 2)),
    }
    ex, chunk = arch._plan_layer_offload(raw, "layer 3")
    logs = [m for m in cap if "[offload-experts]" in m]
    if logs:
        m = _REASON_RE.search(logs[0])
        assert m is not None, f"unparsable reason line: {logs[0][:160]!r}"
        return ex, chunk, float(m.group(1)), float(m.group(5)), float(m.group(6))
    return ex, chunk, None, None, None


@pytest.mark.parametrize(
    "taps_alloc,tap_chunk,want_trigger,want_tap,want_work",
    [
        (None, None, True, _TAP_FORMULA, _WORK_FORMULA),   # stock default: conservative term unchanged
        (False, None, False, 0, 0),                        # taps off (e.g. hout --experts off): term dropped, no trigger
        (True, None, True, _TAP_FORMULA, _WORK_FORMULA),   # taps on: term kept
        (None, 0, False, 0, 0),                            # explicit --offload-tap-chunk 0 wins
        (False, 8, False, None, None),                     # explicit chunk wins over False flag
    ],
)
def test_pr49_offload_tap_conditional_arms(taps_alloc, tap_chunk, want_trigger, want_tap, want_work):
    ex, chunk, need, tap_gib, round_gib = _probe_offload(taps_alloc, tap_chunk)
    if want_trigger:
        assert tap_gib is not None and round_gib is not None
        assert abs(tap_gib - want_tap / _GIB) < 0.01
        assert abs(max(tap_gib, round_gib) - want_work / _GIB) < 0.02
        assert abs(need - (_DSV_E * 3 * _DSV_I * _DSV_D * 2 + int(2.5 * _GIB) + want_work) / _GIB) < 0.02
        assert ex == _EXPERT_KEYS
        assert chunk is not None
    else:
        assert ex == set()
        if tap_chunk is None and taps_alloc is False:
            assert chunk is None


def test_pr49_hout_wires_flag_and_driver_keeps_input_hessian_tap_budget():
    """hout.py & hout_run.py set arch.expert_taps_alloc = (a.experts != 'off'); driver.py does NOT falsely disable it."""
    hout_src = (REPO_ROOT / "fitq" / "convert" / "hout.py").read_text(encoding="utf-8")
    hout_run_src = (REPO_ROOT / "fitq" / "convert" / "hout_run.py").read_text(encoding="utf-8")
    driver_src = (REPO_ROOT / "fitq" / "convert" / "driver.py").read_text(encoding="utf-8")
    assert 'arch.expert_taps_alloc = (a.experts != "off")' in hout_src
    assert 'arch.expert_taps_alloc = (a.experts != "off")' in hout_run_src
    # Audit guard: convert's round_experts() ALWAYS allocates ExpertTap (input Hessians H_in) regardless of hout --experts off.
    assert "arch.expert_taps_alloc" not in driver_src


# ====================================================================================================
# 5. PR #46: In-place rotated stand-in 3D parity
# ====================================================================================================
def test_pr46_rotated_standin_3d_inplace_exact_and_refuses_multispec():
    """_rotated_standin_3d_multi(..., inplace=True) matches out-of-place bit-for-bit and refuses multi-spec."""
    torch.manual_seed(7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W_orig = torch.randn(4, 32, 32, dtype=torch.float32, device=dev)
    ref_q, ref_e, ref_n, ref_pe = _rotated_standin_3d_multi(
        W_orig, [(7.0, 3.0)], seed=13, rot_out=True, compute_dev=dev, inplace=False
    )[0]

    W_in = W_orig.clone()
    got_q, got_e, got_n, got_pe = _rotated_standin_3d_multi(
        W_in, [(7.0, 3.0)], seed=13, rot_out=True, compute_dev=dev, inplace=True
    )[0]
    assert got_q is W_in, "inplace=True must write directly into W3"
    assert torch.equal(got_q, ref_q)
    assert got_e == ref_e
    assert got_n == ref_n
    assert got_pe == ref_pe

    with pytest.raises(ValueError, match="exactly one spec"):
        _rotated_standin_3d_multi(W_orig.clone(), [(7.0, 3.0), (15.0, None)], seed=13, inplace=True)


# ====================================================================================================
# 6. PR #45: Verify warns on sha256 sidecars naming a different file (single-file & sharded Container v2)
# ====================================================================================================
def _write_tiny_fitq_v2(folder: Path, tmp_path: Path) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    rec = ExactTensor(
        name="model.language_model.norm.weight",
        tensor=torch.ones(64, dtype=torch.bfloat16),
        role="norms",
    )
    meta = {"snapshot": "2.0-dev", "partial": None, "names": hx.NAMES_01.as_dict()}
    hx.write(folder, [rec], meta, spool_dir=tmp_path)
    return verify._file_sha256(folder / "fitq_manifest.json")


def test_pr45_parse_sha256_sidecar_cases(tmp_path):
    sc = tmp_path / "x.sha256"

    sc.write_text("A" * 64 + "  fitq_manifest.json\n", encoding="utf-8")
    assert verify._parse_sha256_sidecar(sc) == ("a" * 64, "fitq_manifest.json")

    sc.write_text("B" * 64 + " *fitq_manifest.json\n", encoding="utf-8")
    assert verify._parse_sha256_sidecar(sc) == ("b" * 64, "fitq_manifest.json")

    sc.write_text("C" * 64 + "\n", encoding="utf-8")
    assert verify._parse_sha256_sidecar(sc) == ("c" * 64, None)

    sc.write_text("nothex\n", encoding="utf-8")
    with pytest.raises(verify.VerifyError, match="malformed"):
        verify._parse_sha256_sidecar(sc)

    sc.write_text("", encoding="utf-8")
    with pytest.raises(verify.VerifyError, match="empty"):
        verify._parse_sha256_sidecar(sc)


@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("fault", ["a8_block_size", "checkpoint changed"])
def test_failed_verification_preserves_sha256_sidecar(tmp_path, monkeypatch, stale, fault):
    folder = tmp_path / "checkpoint"
    sha = _write_tiny_fitq_v2(folder, tmp_path)
    manifest = folder / "fitq_manifest.json"
    original = manifest.read_bytes()
    sidecar = folder / "fitq_manifest.json.sha256"
    if fault == "a8_block_size":
        hdr = json.loads(original)
        meta = hdr["meta"]
        del meta["weights_sha256"], meta["signature"]
        meta["a8_block_size"] = 31
        manifest.write_bytes(hx.header10_text(meta, hdr["tensors"]))
    if stale:
        sidecar.write_text(f"{verify._file_sha256(manifest)}  old.json\n", encoding="utf-8")
    before = sidecar.read_bytes() if stale else None

    with monkeypatch.context() as mp:
        if fault == "checkpoint changed":
            # Replace the manifest after hashing but before the final file identity check.
            real = verify.a8_block_size_for

            def replace_manifest(*args, **kwargs):
                replacement = folder / "replacement"
                replacement.write_bytes(original)
                os.replace(replacement, manifest)
                return real(*args, **kwargs)

            mp.setattr(verify, "a8_block_size_for", replace_manifest)
        with pytest.raises(verify.VerifyError, match=fault):
            verify.verify_target(folder, write_sha256=True, require_folder_files=False)
    assert (sidecar.read_bytes() if sidecar.exists() else None) == before

    if fault == "a8_block_size":
        manifest.write_bytes(original)
        if stale:
            sidecar.write_text(f"{sha}  old.json\n", encoding="utf-8")
    receipt = verify.verify_target(folder, write_sha256=True, require_folder_files=False)
    assert receipt["sha256_sidecar"] == ("rewritten" if stale else "written")
    assert sidecar.read_text(encoding="utf-8") == f"{sha}  {manifest.name}\n"


def test_pr45_single_shard_stale_name_warn_refresh_and_mismatch(tmp_path):
    folder = tmp_path / "Brand-4bpw"
    sha = _write_tiny_fitq_v2(folder, tmp_path)
    manifest_name = "fitq_manifest.json"
    sc = folder / (manifest_name + ".sha256")
    sc.write_text(f"{sha}  stale_old_name.json\n", encoding="utf-8")

    # 1. Stale filename warns (does not fail) and shows up in human-readable receipt too.
    rec = verify.verify_target(folder, require_folder_files=False)
    assert rec["ok"] is True
    assert rec["sha256_sidecar"] == "verified (stale name)"
    assert rec["errors"] == []
    assert any("sha256sum -c would fail" in w for w in rec["warnings"])
    assert "WARNING:" in verify.format_receipt(rec)

    # 2. --write-sha256 refreshes in place; subsequent verify is clean.
    rec_rw = verify.verify_target(folder, write_sha256=True, require_folder_files=False)
    assert rec_rw["ok"] is True
    assert rec_rw["sha256_sidecar"] == "rewritten"
    assert sc.read_text(encoding="utf-8") == f"{sha}  {manifest_name}\n"

    rec_clean = verify.verify_target(folder, require_folder_files=False)
    assert rec_clean["ok"] is True
    assert rec_clean["sha256_sidecar"] == "verified"
    assert rec_clean["warnings"] == []

    # 3. Binary-mode (*name) and digest-only verify clean.
    sc.write_text(f"{sha}  *{manifest_name}\n", encoding="utf-8")
    assert verify.verify_target(folder, require_folder_files=False)["warnings"] == []
    sc.write_text(f"{sha}\n", encoding="utf-8")
    assert verify.verify_target(folder, require_folder_files=False)["warnings"] == []

    # 4. Planted-fault control: digest mismatch hard-fails regardless of filename.
    bad = ("0" * 64) if sha[0] != "0" else ("1" * 64)
    sc.write_text(f"{bad}  {manifest_name}\n", encoding="utf-8")
    with pytest.raises(verify.VerifyError, match="mismatch"):
        verify.verify_target(folder, require_folder_files=False)


def test_pr45_sharded_v2_stale_name_warn_refresh_and_mismatch(tmp_path):
    """Container v2 sharded checkpoints also warn on stale sidecar names, refresh with --write-sha256, and fail on mismatch."""
    from tests.test_sharded_container import _add_folder_files, _make_sample_records, _meta_v2

    folder = tmp_path / "sharded_v2"
    _add_folder_files(folder)
    w = hx.Writer(folder, tmp_path / "sp", names=hx.NAMES_01, shard_bytes=4096)
    for r in _make_sample_records(seed=19):
        w.add(r)
    res = w.close(_meta_v2())
    assert len(res["shards"]) >= 2

    man_path = folder / "fitq_manifest.json"
    sha = verify._file_sha256(man_path)
    sc = folder / "fitq_manifest.json.sha256"
    sc.write_text(f"{sha}  old_manifest.json\n", encoding="utf-8")

    rec = verify.verify_target(man_path, check_payloads=True, require_folder_files=True)
    assert rec["ok"] is True
    assert rec["version"] == 2
    assert rec["shards"] == len(res["shards"])
    assert rec["sha256_sidecar"] == "verified (stale name)"
    assert any("sha256sum -c would fail" in w for w in rec["warnings"])

    rec_rw = verify.verify_target(man_path, write_sha256=True, check_payloads=True, require_folder_files=True)
    assert rec_rw["sha256_sidecar"] == "rewritten"
    assert sc.read_text(encoding="utf-8") == f"{sha}  fitq_manifest.json\n"

    rec_ok = verify.verify_target(man_path, check_payloads=True, require_folder_files=True)
    assert rec_ok["sha256_sidecar"] == "verified"
    assert rec_ok["warnings"] == []

    # Planted-fault control: bad digest in sharded v2 sidecar fails loudly.
    bad = ("f" * 64) if sha[0] != "f" else ("e" * 64)
    sc.write_text(f"{bad}  fitq_manifest.json\n", encoding="utf-8")
    with pytest.raises(verify.VerifyError, match="mismatch"):
        verify.verify_target(man_path, check_payloads=True, require_folder_files=True)

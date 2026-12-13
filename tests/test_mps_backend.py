# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Hardening, dispatch, and CUDA-golden bit-exactness tests for the Apple Silicon Metal MPS backend.

CPU/Linux tests verify:
  - Strict IEEE safe math (zero MTLMathModeFast / default fast-math) across all Metal bridges.
  - Trimmed pmsplit_fast.metal (zero dead ring shaders; exactly the 4 active FITQ 1.0 fast kernels).
  - Workspace release (clear_workspace exported in all 3 Metal extensions and wired to pmvit.clear_workspaces).
  - Strict X.is_cuda gating of CUDA-only fast paths (syav_fused, q2_fused, sm12x, ldlq_fused,
    forward_pass1_overlap, in_kernel_fin) so MPS routes cleanly without calling CUDA extensions or streams.
  - Integrity & Python reference conformance (+ planted-fault control) of the checked-in CUDA golden fixture.

CUDA GPU tests verify 0-bit exact reproduction of every checked-in golden across all 7 codes (t2..t6).
Apple Silicon MPS tests (auto-skipped on non-MPS hosts) verify 0-bit exact parity against the CUDA goldens.
"""
from __future__ import annotations

import json
import re
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.convert.enc import metal, pmvit
from fitq.format.codes import CodeChoice

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "mps_cuda_goldens_v1.npz"
ALL_CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")


# ---------------------------------------------------------------------------
# 1. Static Metal bridge & shader hardening invariants (CPU)
# ---------------------------------------------------------------------------

def test_metal_bridges_enforce_safe_ieee_math():
    """All 7 Metal Objective-C++ bridges runtime-compile shaders with strict safe IEEE math (no fast-math)."""
    mm_files = (
        ("pm_viterbi_mps.mm", "MTLLanguageVersion3_2"),
        ("pmfast32_mps.mm", "MTLLanguageVersion3_2"),
        ("pmsplit_mps.mm", "MTLLanguageVersion3_2"),
        ("syav_fused_mps.mm", "MTLLanguageVersion3_2"),
        ("pmsplit_q2_fused_mps.mm", "MTLLanguageVersion3_2"),
        ("pmsplit_sm12x_mps.mm", "MTLLanguageVersion3_2"),
        ("nax_syrk_mps.mm", "MTLLanguageVersion4_0"),
    )
    for fname, lang_ver in mm_files:
        src = (metal.HERE / fname).read_text(encoding="utf-8")
        assert "MTLMathModeFast" not in src, f"{fname} must not enable MTLMathModeFast"
        assert "fastMathEnabled = YES" not in src, f"{fname} must not enable fastMathEnabled"
        assert "newLibraryWithSource" in src, f"{fname} must compile shaders at runtime via newLibraryWithSource"
        assert "MTLMathModeSafe" in src, f"{fname} must explicitly set MTLMathModeSafe on macOS 15+"
        assert "MTLMathFloatingPointFunctionsPrecise" in src, (
            f"{fname} must explicitly set MTLMathFloatingPointFunctionsPrecise"
        )
        assert "fastMathEnabled = NO" in src, f"{fname} must set fastMathEnabled = NO fallback"
        assert lang_ver in src, f"{fname} must target {lang_ver}"


def test_metal_pmsplit_fast_trimmed_zero_dead_ring_shaders():
    """Dead experimental ring shader variants and host pipelines are fully removed."""
    fast_src = (metal.HERE / "pmsplit_fast.metal").read_text(encoding="utf-8")
    ref_src = (metal.HERE / "pmsplit.metal").read_text(encoding="utf-8")
    mm_src = (metal.HERE / "pmsplit_mps.mm").read_text(encoding="utf-8")

    forbidden = (
        "RingSmem",
        "ring_checkpoint_mps",
        "ring_seam_check_mps",
        "ring_finalize_mps",
        "DEFINE_RING256_KERNELS",
        "encode_ring_fast",
        "pmsplit_fast_q3_k8_ring",
        "pmsplit_fast_q2_k6_ring",
        "wrap_max",
        "ring_tmul",
        "ring_jchunk",
    )
    for label, text in (("pmsplit_fast.metal", fast_src), ("pmsplit.metal", ref_src), ("pmsplit_mps.mm", mm_src)):
        for tok in forbidden:
            assert tok not in text, f"dead ring artifact {tok!r} still present in {label}"

    kernels = sorted(re.findall(r"^\s*kernel\s+void\s+(\w+)\s*\(", fast_src, flags=re.MULTILINE))
    assert kernels == [
        "pmsplit_fast_q2_k6",
        "pmsplit_fast_q2_k6_512",
        "pmsplit_fast_q3_k8",
        "pmsplit_fast_q3_k8_512",
    ], f"unexpected kernel entrypoints in pmsplit_fast.metal: {kernels}"
    assert len(fast_src.splitlines()) < 1800, "pmsplit_fast.metal should stay trimmed (< 1800 lines)"


def test_metal_all_three_bridges_export_clear_workspace():
    """All 6 Metal encoder bridges export clear_workspace(), and the 3 fused bridges export ensure_init()."""
    fused_files = {"syav_fused_mps.mm", "pmsplit_q2_fused_mps.mm", "pmsplit_sm12x_mps.mm"}
    for fname in (
        "pm_viterbi_mps.mm",
        "pmfast32_mps.mm",
        "pmsplit_mps.mm",
        "syav_fused_mps.mm",
        "pmsplit_q2_fused_mps.mm",
        "pmsplit_sm12x_mps.mm",
    ):
        src = (metal.HERE / fname).read_text(encoding="utf-8")
        assert "void clear_workspace()" in src, f"{fname} missing clear_workspace() definition"
        assert 'm.def("clear_workspace", &clear_workspace);' in src, (
            f"{fname} missing pybind11 export for clear_workspace"
        )
        if fname in fused_files:
            assert 'm.def("ensure_init", &ensure_init);' in src, (
                f"{fname} missing pybind11 export for eager ensure_init probe"
            )


def test_clear_workspaces_releases_all_loaded_metal_extensions(monkeypatch):
    """pmvit.clear_workspaces() invokes clear_workspace() on every loaded Metal extension."""
    from fitq.convert.runtime import build as rt_build

    released: list[str] = []
    names = tuple(metal.METAL_KERNELS.keys())
    fake_loaded = {
        name: types.SimpleNamespace(clear_workspace=lambda n=name: released.append(n))
        for name in names
    }
    monkeypatch.setattr(rt_build, "_LOADED", {})
    monkeypatch.setattr(metal, "_LOADED", fake_loaded)
    assert pmvit.clear_workspaces() == len(names)
    assert set(released) == set(names)


# ---------------------------------------------------------------------------
# 2. CUDA fast-path gating & MPS dispatch routing without CUDA calls (CPU)
# ---------------------------------------------------------------------------

def test_cuda_only_fast_paths_gated_off_for_mps_tensors():
    """T1 CUDA-only fused/LDLQ fast paths must all return False on non-CUDA / MPS tensors."""
    class _FakeMPSTensor:
        is_cuda = False
        is_mps = True
        dtype = torch.float32
        device = torch.device("mps")

        def __init__(self, shape):
            self.shape = shape

        def dim(self):
            return len(self.shape)

    x_enc = _FakeMPSTensor((8, 64, 4))
    x_ldlq = _FakeMPSTensor((128, 16))
    for cname in ALL_CODES:
        pm = CodeChoice(cname, snapshot="1.0").pm
        assert pm.syav_fused_ok(x_enc, 512) is False
        assert pm.q2_fused_ok(x_enc, 512) is False
        assert pm.sm12x_ok(x_enc, 512) is False
        assert pm.uses_bounded_bt(x_enc, 512) is False
        assert pm.ldlq_fused_ok(x_ldlq, 512) is False


def test_mps_routing_and_non_cuda_fallbacks_with_strict_mocks(monkeypatch):
    """MPS tensors route only to Metal entrypoints (never CUDA build.load or CUDA-only overlap kernels),
    and NaN inputs on non-CUDA split codes fail loudly via in_kernel_fin=False."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(metal, "is_mps_available", lambda: True)
    monkeypatch.setattr(pmvit, "SPOT_CALLS", 0)

    def _forbid_cuda_load(name: str):
        raise AssertionError(f"CUDA build.load({name!r}) must not be called for Metal/MPS dispatch")

    monkeypatch.setattr(pmvit, "load", _forbid_cuda_load)

    # Verify device-aware pass_kernel / widen_kernel with explicit torch.device('mps')
    pm_t3 = CodeChoice("t3", snapshot="1.0").pm
    assert pm_t3.pass_kernel(128, device=torch.device("mps")) == "pmfast32"
    assert pm_t3.pass_kernel(512, device=torch.device("mps")) == "pmfast32"
    assert pm_t3.pass_kernel(1024, device=torch.device("mps")) == "pm_viterbi"
    assert CodeChoice("t2", snapshot="1.0").pm.pass_kernel(128, device=torch.device("mps")) == "pm_viterbi"
    assert CodeChoice("t4", snapshot="1.0").pm.pass_kernel(256, device=torch.device("mps")) == "pmsplit"

    # Build strict mock extensions exposing ONLY the methods that the Metal .mm bridges actually export
    calls: list[tuple[str, str]] = []

    def _fake_pmvit_fwd(X, cs, ce, L, kS, K, par0, *rest):
        calls.append(("hx_pmvit", "forward"))
        B, n, _ = X.shape
        return (
            torch.zeros((B, n, K), dtype=torch.int32),
            torch.zeros((B, n, K), dtype=torch.int16),
            torch.zeros((B,), dtype=torch.int32),
            torch.zeros((B, K), dtype=torch.float32),
        )

    def _fake_pmvit_dec(st, par0, *rest):
        calls.append(("hx_pmvit", "decode"))
        return torch.zeros((*st.shape, 4), dtype=torch.int16)

    def _fake_pmfast32_pass(X, cs, ce, L, kS, K, par0, *rest):
        calls.append(("hx_pmfast32", "encode_pass"))
        B, n, _ = X.shape
        return torch.zeros((B, n), dtype=torch.int64), torch.zeros((B,), dtype=torch.int32)

    def _fake_pmsplit_pass(X, cs, ce, *rest):
        calls.append(("hx_pmsplit", "encode_pass"))
        B, n, _ = X.shape
        return torch.zeros((B, n), dtype=torch.int64), torch.zeros((B,), dtype=torch.int32)

    def _fake_pmsplit_dec(st, *rest):
        calls.append(("hx_pmsplit", "decode"))
        return torch.zeros((*st.shape, 4), dtype=torch.uint8)

    fake_exts = {
        "hx_pmvit": types.SimpleNamespace(forward=_fake_pmvit_fwd, decode=_fake_pmvit_dec),
        "hx_pmfast32": types.SimpleNamespace(encode_pass=_fake_pmfast32_pass),
        "hx_pmsplit": types.SimpleNamespace(encode_pass=_fake_pmsplit_pass, decode=_fake_pmsplit_dec),
    }
    # Route CPU tensors through the Metal loader hook to exercise _encode / forward_pass1_overlap / encode_and_decode
    monkeypatch.setattr(pmvit, "_use_metal_backend", lambda dev=None: True)
    monkeypatch.setattr(metal, "load_metal", lambda name: fake_exts[name])

    X = torch.zeros((2, 64, 4), dtype=torch.float32)
    # 1. t3 K=128 uses hx_pmfast32.encode_pass (NO encode_pass1_overlap!) + hx_pmvit.decode
    st, dec = pm_t3.encode_and_decode(X, keep=128)
    assert st.shape == (2, 64) and dec.shape == (2, 64, 4)
    assert ("hx_pmfast32", "encode_pass") in calls
    assert ("hx_pmvit", "decode") in calls

    # 2. Direct forward_pass1_overlap on non-CUDA tensor falls back to standard forward (no AttributeError)
    ov, s1 = pm_t3.forward_pass1_overlap(X, start=None, h=32, keep=128)
    assert ov.shape == (2,) and ov.dtype == torch.int32 and int((s1 != 0).sum()) == 0

    # 3. t4 (split) uses hx_pmsplit.encode_pass (NO encode_pass1_overlap!)
    calls.clear()
    pm_t4 = CodeChoice("t4", snapshot="1.0").pm
    st4 = pm_t4.encode(X, keep=128)
    assert st4.shape == (2, 64)
    assert calls == [("hx_pmsplit", "encode_pass"), ("hx_pmsplit", "encode_pass")]

    # 4. Planted NaN on non-CUDA split code must raise KernelStatusError BEFORE launching kernel
    calls.clear()
    X_nan = X.clone()
    X_nan[0, 5, 1] = float("nan")
    with pytest.raises(pmvit.KernelStatusError, match="non-finite"):
        pm_t4.encode(X_nan, keep=128)
    assert calls == [], "NaN check must catch non-finite targets before kernel dispatch on non-CUDA"


def test_mps_fused_fallback_and_t2_spot_check(monkeypatch):
    """Fused MPS compile/init failures cache cleanly and fall back; t2 on fused MPS retains standing spot-checks."""
    monkeypatch.setattr(pmvit, "_MPS_FUSED_FAILED", set())
    attempts: list[str] = []

    def _boom_init(name: str, dev=None):
        attempts.append(name)
        def _fail_pipeline():
            raise RuntimeError("simulated shader pipeline compile error")
        return types.SimpleNamespace(ensure_init=_fail_pipeline)

    monkeypatch.setattr(pmvit, "_load_enc", _boom_init)
    assert pmvit._try_load_mps_fused("hx_syav_fused", torch.device("mps")) is None
    assert pmvit._try_load_mps_fused("hx_syav_fused", torch.device("mps")) is None
    assert attempts == ["hx_syav_fused"], "failed fused Metal init probe must cache failure and not retry"

    # t2 with MPS tensor must still receive standing spot-checks when fused Metal is eligible
    monkeypatch.setattr(pmvit, "_MPS_FUSED_FAILED", set())
    monkeypatch.setattr(pmvit, "SPOT_CALLS", 1)
    monkeypatch.setattr(pmvit, "SPOT_RULE", "calls")
    monkeypatch.setattr(pmvit, "SPOT_SEQS", 2)

    class _FakeMPSTensor:
        is_cuda = False
        is_mps = True
        dtype = torch.float32
        device = torch.device("cpu")
        shape = (4, 64, 4)

    pm_t2 = CodeChoice("t2", snapshot="1.0").pm
    assert pm_t2.syav_fused_mps_ok(_FakeMPSTensor(), 128) is True
    idx = pm_t2._spot_check_indices(_FakeMPSTensor(), call_n=0, keep=128)
    assert idx is not None and int(idx.numel()) == 2


def test_nax_syrk_defaults_off_and_validates_out_h(monkeypatch):
    """FITQ_MPS_NAX_SYRK defaults OFF (opt-in) and invalid out_H fails fast without poisoning _NAX_SYRK_EXT."""
    from fitq.convert import syrk

    monkeypatch.delenv("FITQ_MPS_NAX_SYRK", raising=False)
    monkeypatch.setattr(syrk, "_NAX_SYRK_TRIED", False)
    monkeypatch.setattr(syrk, "_NAX_SYRK_EXT", None)
    monkeypatch.setattr(metal, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(metal, "is_mps_available", lambda: True)
    monkeypatch.setattr(
        metal,
        "load_metal",
        lambda name: (_ for _ in ()).throw(AssertionError(f"load_metal({name!r}) must not run when opt-in is OFF")),
    )
    assert syrk._load_nax_syrk() is None

    monkeypatch.setenv("FITQ_MPS_NAX_SYRK", "0")
    assert syrk._load_nax_syrk() is None

    # Opt-in ON: validate out_H.is_mps and out_H.shape == (C, C) before invoking ext so caller bugs don't poison cache
    calls: list[tuple] = []
    fake_ext = types.SimpleNamespace(
        ensure_init=lambda: None,
        syrk_bf16_fp32=lambda *args: calls.append(args),
    )
    monkeypatch.setenv("FITQ_MPS_NAX_SYRK", "1")
    monkeypatch.setattr(syrk, "_NAX_SYRK_TRIED", False)
    monkeypatch.setattr(syrk, "_NAX_SYRK_EXT", None)
    monkeypatch.setattr(metal, "load_metal", lambda name: fake_ext)
    monkeypatch.setattr(syrk, "_get_mps_lower_lut", lambda C, BM, BN, dev: (torch.zeros(1), torch.zeros(1)))

    class _FakeTensor:
        def __init__(self, shape, dtype, *, is_mps=True, contig=True):
            self.shape = shape
            self.dtype = dtype
            self.is_mps = is_mps
            self.device = torch.device("cpu")
            self._contig = contig

        def dim(self):
            return len(self.shape)

        def is_contiguous(self):
            return self._contig

        def contiguous(self):
            return self

    assert syrk._load_nax_syrk() is fake_ext
    X_ok = _FakeTensor((512, 1024), torch.bfloat16, is_mps=True)

    # Non-MPS out_H rejected before extension call without disabling _NAX_SYRK_EXT
    assert syrk.syrk_nax_bf16_acc(X_ok, _FakeTensor((1024, 1024), torch.float32, is_mps=False)) is False
    assert syrk._NAX_SYRK_EXT is fake_ext and calls == []

    # Wrong-shape out_H rejected before extension call without disabling _NAX_SYRK_EXT
    assert syrk.syrk_nax_bf16_acc(X_ok, _FakeTensor((512, 1024), torch.float32, is_mps=True)) is False
    assert syrk.syrk_nax_bf16_acc(X_ok, _FakeTensor((1024,), torch.float32, is_mps=True)) is False
    assert syrk._NAX_SYRK_EXT is fake_ext and calls == []

    # Valid MPS out_H succeeds via cached extension
    assert syrk.syrk_nax_bf16_acc(X_ok, _FakeTensor((1024, 1024), torch.float32, is_mps=True)) is True
    assert len(calls) == 1
    assert syrk._NAX_SYRK_EXT is fake_ext


# ---------------------------------------------------------------------------
# 3. Checked-in CUDA-golden fixture tests (CPU + CUDA + Apple Silicon MPS)
# ---------------------------------------------------------------------------

def _load_goldens():
    assert FIXTURE_PATH.is_file(), f"Missing checked-in CUDA golden fixture: {FIXTURE_PATH}"
    data = np.load(FIXTURE_PATH, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    X_np = data["X"]
    return X_np, meta, data


def test_cuda_golden_fixture_integrity_and_planted_fault():
    """Checked-in CUDA golden fixture is compact (< 100 KiB), covers all 7 FITQ 1.0 codes,
    satisfies tail-biting & Python reference decode, and catches planted bit flips."""
    sz = FIXTURE_PATH.stat().st_size
    assert 0 < sz < 100 * 1024, f"Golden fixture too large: {sz} bytes (>= 100 KiB)"

    X_np, meta, data = _load_goldens()
    assert X_np.shape == (8, 64, 4) and X_np.dtype == np.float32
    assert np.isfinite(X_np).all()
    covered_codes = {entry["code"] for entry in meta}
    assert set(ALL_CODES).issubset(covered_codes), f"Missing codes in golden fixture: {set(ALL_CODES) - covered_codes}"
    assert any(entry["end"] == "widened" for entry in meta), "Expected widened closure case in goldens"
    assert any(entry["keep"] >= 1024 for entry in meta), "Expected K>=1024 pm_viterbi fallback case in goldens"

    checked = 0
    for entry in meta:
        key = entry["key"]
        pm = CodeChoice(entry["code"], end=entry["end"], snapshot="1.0").pm
        st = torch.from_numpy(data[f"{key}__states"].copy())
        qb = torch.from_numpy(data[f"{key}__qbytes"].copy())
        assert st.shape == (entry["nrows"], 64) and st.dtype == torch.int64
        assert qb.shape == (entry["nrows"], 64, 4) and qb.dtype == torch.uint8
        assert pm.check_tailbiting(st), f"Golden {key} violates tail-biting invariant"
        qb_py = torch.stack([pmvit.qbytes_ref(st[:, t], t & 3, pm) for t in range(64)], dim=1).to(torch.uint8)
        assert torch.equal(qb, qb_py), f"Golden {key} qbytes != Python qbytes_ref"
        checked += entry["nrows"]
    assert checked > 0

    # Planted-fault control: corrupting a golden state bit must be detected
    pm0 = CodeChoice(meta[0]["code"], end=meta[0]["end"], snapshot="1.0").pm
    st_bad = torch.from_numpy(data[f"{meta[0]['key']}__states"].copy())
    st_bad[0, 10] ^= 1
    assert not pm0.check_tailbiting(st_bad), "Planted fault: corrupted state bit must fail check_tailbiting"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_matches_checked_in_goldens_bit_exact():
    """CUDA encoder reproduces every checked-in golden (all 7 codes t2..t6 + widened + K=1024) 0-bit exact."""
    X_np, meta, data = _load_goldens()
    dev = torch.device("cuda", 0)
    X_gpu = torch.from_numpy(X_np.copy()).to(dev)

    compared = 0
    for entry in meta:
        key = entry["key"]
        pm = CodeChoice(entry["code"], end=entry["end"], snapshot="1.0").pm
        Xi = X_gpu[:entry["nrows"]].contiguous()
        st, dec = pm.encode_and_decode(Xi, keep=entry["keep"])
        qb = pm.qbytes(st).to(torch.uint8).cpu()
        st_gold = torch.from_numpy(data[f"{key}__states"].copy())
        qb_gold = torch.from_numpy(data[f"{key}__qbytes"].copy())
        dec_gold = (qb_gold.float() - pm.centre) * pm.unit

        assert torch.equal(st.cpu(), st_gold), f"CUDA state mismatch vs golden on {key}"
        assert torch.equal(qb, qb_gold), f"CUDA qbytes mismatch vs golden on {key}"
        assert torch.equal(dec.cpu(), dec_gold), f"CUDA decoded mismatch vs golden on {key}"
        compared += entry["nrows"]
    assert compared > 0


@pytest.mark.skipif(not metal.is_mps_available(), reason="Apple Silicon MPS device required")
def test_mps_matches_checked_in_cuda_goldens_bit_exact():
    """Apple Silicon Metal MPS encoder matches real-CUDA checked-in goldens 0-bit exact across all 7 codes t2..t6."""
    X_np, meta, data = _load_goldens()
    dev = torch.device("mps")
    X_mps = torch.from_numpy(X_np.copy()).to(dev)

    compared = 0
    for entry in meta:
        key = entry["key"]
        pm = CodeChoice(entry["code"], end=entry["end"], snapshot="1.0").pm
        Xi = X_mps[:entry["nrows"]].contiguous()
        st, dec = pm.encode_and_decode(Xi, keep=entry["keep"])
        qb = pm.qbytes(st).to(torch.uint8).cpu()
        st_gold = torch.from_numpy(data[f"{key}__states"].copy())
        qb_gold = torch.from_numpy(data[f"{key}__qbytes"].copy())
        dec_gold = (qb_gold.float() - pm.centre) * pm.unit

        assert torch.equal(st.cpu(), st_gold), f"MPS state mismatch vs CUDA golden on {key}"
        assert torch.equal(qb, qb_gold), f"MPS qbytes mismatch vs CUDA golden on {key}"
        assert torch.equal(dec.cpu(), dec_gold), f"MPS decoded mismatch vs CUDA golden on {key}"
        compared += entry["nrows"]

    assert compared > 0
    # All 3 Metal extensions (hx_pmvit, hx_pmfast32, hx_pmsplit) were exercised and must release workspaces cleanly
    assert pmvit.clear_workspaces() >= 3

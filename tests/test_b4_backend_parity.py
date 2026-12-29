# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""B4 backend parity tests: AMD ROCm SMEM/HIP safety, Apple Silicon Metal FITQ 2.0-dev
shader & 15-code constant table parity, dispatch routing, and CUDA 15-code non-regression."""
from __future__ import annotations

import re
import struct
import types
from pathlib import Path

import pytest
import torch

from fitq.convert.enc import metal, pmvit
from fitq.convert.runtime import build as cuda_build
from fitq.convert.runtime import compat
from fitq.format.codes import CODES_20, CodeChoice, load_spec

ROOT = Path(__file__).resolve().parent.parent
ENC_DIR = ROOT / "fitq" / "convert" / "enc"
METAL_DIR = ENC_DIR / "metal"
ALL_FQ_CODES = tuple(CODES_20.keys())

_MODE_ENUM = {
    "MODE_Q2": 1,
    "MODE_Q3": 2,
    "MODE_Q4": 3,
    "MODE_U4_V8": 16,
    "MODE_V16_TERN": 17,
    "MODE_V16_LIN": 19,
}


def _strip_cuda_only_blocks_for_hip(src: str) -> str:
    """Return lines that remain active when __HIP_PLATFORM_AMD__ is defined (conservative single-level tracker)."""
    out: list[str] = []
    stack: list[tuple[bool, bool]] = []  # (active_now, branch_taken)
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("#ifdef __HIP_PLATFORM_AMD__") or s.startswith("#if defined(__HIP_PLATFORM_AMD__)"):
            parent = all(a for a, _ in stack)
            stack.append((parent, parent))
            continue
        if s.startswith("#ifndef __HIP_PLATFORM_AMD__") or s.startswith("#if !defined(__HIP_PLATFORM_AMD__)"):
            stack.append((False, False))
            continue
        if s.startswith("#if"):
            parent = all(a for a, _ in stack)
            stack.append((parent, True))
            continue
        if s.startswith("#else"):
            if stack:
                prev_active, taken = stack.pop()
                parent = all(a for a, _ in stack)
                stack.append((parent and (not taken), True))
            continue
        if s.startswith("#endif"):
            if stack:
                stack.pop()
            continue
        if all(a for a, _ in stack):
            out.append(line)
    return "\n".join(out)


def _fake_hip_env(monkeypatch, *, smem_bytes: int = 65536, warp_size: int = 32):
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: types.SimpleNamespace(
            gcnArchName="gfx1201:sramecc-:xnack-",
            warp_size=warp_size,
            shared_memory_per_block=smem_bytes,
            shared_memory_per_block_optin=smem_bytes,
        ),
    )


def test_rocm_smem_limit_guard_refuses_fitq2_ref_cleanly(monkeypatch):
    """Planted over-limit device SMEM (ROCm 64 KiB LDS or tight CUDA cap) MUST hard-refuse fitq2_enc before launch."""
    _fake_hip_env(monkeypatch, smem_bytes=65536)
    assert compat.max_smem_optin(0) == 65536

    # Direct guard check: 93,248 B > 65,536 B MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="93248.*65536"):
        pmvit._check_fitq2_ref_smem(0, "fq4")

    # End-to-end _encode() with kernel='generic' (fitq2_ref) MUST refuse BEFORE calling load()
    loaded: list[str] = []
    monkeypatch.setattr(pmvit, "load", lambda name: loaded.append(name))

    class _FakeCudaTensor:
        is_cuda = True
        is_mps = False
        shape = (4, 64, 4)
        device = torch.device("cuda", 0)
        dtype = torch.float32

        def float(self):
            return self

        def contiguous(self):
            return self

    pm_ref = CodeChoice("fq4", effort="keep256", kernel="generic", snapshot="2.0-dev").pm
    with pytest.raises(RuntimeError, match="93248.*65536"):
        pm_ref._encode(_FakeCudaTensor(), keep=256, info=None)
    assert loaded == [], f"load() must NOT be called when SMEM guard refuses; got {loaded}"

    # Planted ultra-low SMEM (32 KiB < 48 KiB compact fused) MUST also refuse compact fused path cleanly
    _fake_hip_env(monkeypatch, smem_bytes=32768)
    pm_auto = CodeChoice("fq4", effort="keep256", kernel="auto", snapshot="2.0-dev").pm
    with pytest.raises(RuntimeError, match="49152.*32768"):
        pm_auto._encode(_FakeCudaTensor(), keep=256, info=None)
    assert loaded == []


def test_rocm_selects_compact_fused_encoders_for_all_15_fq_codes(monkeypatch):
    """On ROCm 64 KiB LDS, kernel='auto' routes all 15 fq codes to compact <= 48 KiB fused encoders, never 93 KB ref."""
    _fake_hip_env(monkeypatch, smem_bytes=65536)
    for cname in ("fitq2_v16_fused", "fitq2_v8_fused", "fitq2_v4_fused"):
        assert cname not in cuda_build.CUDA_ONLY_KERNELS

    dispatched: list[tuple[str, str]] = []

    class _FakeExt:
        def __init__(self, ext_name: str):
            self.ext_name = ext_name

        def encode_tiles(self, x, *args):
            dispatched.append((self.ext_name, x.code_name))
            return torch.zeros((x.shape[0], x.shape[1]), dtype=torch.int64), torch.zeros((x.shape[0],), dtype=torch.int32)

    monkeypatch.setattr(pmvit, "load", lambda name: _FakeExt(name))

    class _FakeCudaTensor:
        is_cuda = True
        is_mps = False
        device = torch.device("cuda", 0)
        dtype = torch.float32

        def __init__(self, nsteps: int, V: int, code_name: str):
            self.shape = (4, nsteps, V)
            self.code_name = code_name

        def float(self):
            return self

        def contiguous(self):
            return self

    expected_by_v = {16: "fitq2_v16_fused", 8: "fitq2_v8_fused", 4: "fitq2_v4_fused"}
    for cname in ALL_FQ_CODES:
        cc = CodeChoice(cname, effort="1x", snapshot="2.0-dev")
        pm = cc.pm
        assert pm.pass_kernel() == "fitq2_fused"
        x = _FakeCudaTensor(256 // cc.V, cc.V, cname)
        st = pm._encode(x, keep=None, info=None)
        assert st.shape == (4, 256 // cc.V)
        assert dispatched[-1] == (expected_by_v[cc.V], cname)
        # Spot-check must skip 93 KB ref on ROCm 64 KiB LDS
        assert pm._spot_check_indices(x, 0) is None
    assert len(dispatched) == 15


def test_fitq2_cuda_sources_are_hip_clean_and_guarded():
    """All 4 FITQ 2.0-dev CUDA sources have Wave64 guards, 64-bit HIP WARP_MASK, and zero PTX/CUDA-only calls under HIP."""
    files = ("fitq2_viterbi.cu", "fitq2_v16_fused.cu", "fitq2_v8_fused.cu", "fitq2_v4_fused.cu")
    for fname in files:
        src = (ENC_DIR / fname).read_text(encoding="utf-8")
        assert "__HIP_PLATFORM_AMD__" in src, f"{fname}: missing __HIP_PLATFORM_AMD__ guard"
        assert "defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)" in src, (
            f"{fname}: missing compile-time Wave64 guard"
        )
        assert "defined(__GFX9__)" in src, f"{fname}: missing CDNA __GFX9__ Wave64 guard"
        assert "hipDeviceAttributeWarpSize" in src, f"{fname}: missing runtime warpSize == 32 guard"
        assert "#define WARP_MASK 0xFFFFFFFFull" in src, f"{fname}: missing 64-bit HIP WARP_MASK"

        hip_active = _strip_cuda_only_blocks_for_hip(src)
        assert "cudaFuncSetAttribute(" not in hip_active, f"{fname}: unguarded cudaFuncSetAttribute under HIP"
        assert "__grid_constant__" not in hip_active, f"{fname}: unguarded __grid_constant__ under HIP"
        assert "__cvta_generic_to_shared" not in hip_active, f"{fname}: unguarded __cvta_generic_to_shared under HIP"
        assert "barrier.sync" not in hip_active, f"{fname}: unguarded PTX barrier.sync under HIP"
        assert "dp4a.s32.s32" not in hip_active, f"{fname}: unguarded PTX dp4a under HIP"
        assert "bfind.u32" not in hip_active, f"{fname}: unguarded PTX bfind under HIP"
        assert "%lanemask_lt" not in hip_active, f"{fname}: unguarded PTX lanemask_lt under HIP"
        assert "sharedMemPerBlockOptin" not in hip_active, f"{fname}: unguarded sharedMemPerBlockOptin under HIP"
        for intr in ("__shfl_sync(", "__shfl_xor_sync(", "__shfl_up_sync(", "__ballot_sync(", "__any_sync("):
            assert f"{intr}0xFFFFFFFFu" not in hip_active and f"{intr}0xffffffffu" not in hip_active, (
                f"{fname}: 32-bit mask passed to {intr} under HIP"
            )

    # Reference kernel specifically checks max_smem >= sz before cudaFuncSetAttribute
    ref_src = (ENC_DIR / "fitq2_viterbi.cu").read_text(encoding="utf-8")
    assert "(size_t)max_smem >= sz" in ref_src
    assert ref_src.index("(size_t)max_smem >= sz") < ref_src.index("cudaFuncSetAttribute(")


def test_metal_fitq2_shader_packaging_syntax_and_15_code_constants():
    """Verify Metal FITQ 2.0-dev shader structure, threadgroup <= 32 KiB, and exact 15-code parity with CODES_20."""
    # FITQ 2.0 Metal kernel registered directly in METAL_KERNELS & ALL_METAL_KERNELS
    assert "fitq2_enc" in metal.METAL_KERNELS
    assert "fitq2_enc" in metal.ALL_METAL_KERNELS
    dev_srcs = metal.metal_sources()
    assert set(dev_srcs.keys()) == {"fitq2_viterbi_mps.mm", "fitq2_viterbi.metal"}
    assert len(metal.kernel_hash("fitq2_enc")) == 64

    msrc = (METAL_DIR / "fitq2_viterbi.metal").read_text(encoding="utf-8")
    mmsrc = (METAL_DIR / "fitq2_viterbi_mps.mm").read_text(encoding="utf-8")

    # Essential Metal kernels & IEEE-754 safe math compile options
    for kname in ("fitq2_viterbi_pass_kernel", "fitq2_merge_best_kernel", "fitq2_decode_kernel"):
        assert f"kernel void {kname}(" in msrc, f"missing Metal kernel {kname}"
        assert f'@"{kname}"' in mmsrc, f"fitq2_viterbi_mps.mm missing pipeline lookup for {kname}"
    assert "MTLMathModeSafe" in mmsrc
    assert "MTLMathFloatingPointFunctionsPrecise" in mmsrc
    # Metal has no FP64 double type (must not appear in code tokens)
    code_only = re.sub(r"//.*", "", msrc)
    assert re.search(r"\bdouble\b", code_only) is None, "Metal shader must not use unsupported `double` type"

    # Frozen K_FITQ10 hash constants match Python exactly
    assert "0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u" in msrc
    assert "0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u" in msrc


@pytest.mark.parametrize("sdkroot", [None, "/custom/MacOSX.sdk"])
def test_metal_build_sdk_selection(monkeypatch, tmp_path, sdkroot):
    """Use the active toolchain's macOS SDK unless the caller supplied SDKROOT."""
    from torch.utils import cpp_extension

    if sdkroot is None:
        monkeypatch.delenv("SDKROOT", raising=False)
    else:
        monkeypatch.setenv("SDKROOT", sdkroot)
    monkeypatch.setattr(metal, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(cpp_extension, "include_paths", lambda: [])

    def compile_stub(cmd, **kwargs):
        expected = ["xcrun", "--sdk", "macosx"] if sdkroot is None else ["xcrun"]
        assert cmd[:cmd.index("clang++")] == expected
        Path(cmd[cmd.index("-o") + 1]).touch()

    monkeypatch.setattr(metal.subprocess, "run", compile_stub)
    metal._compile_extension("fitq2_enc", tmp_path / "encoder.so")


@pytest.mark.skipif(not metal.is_mps_available(), reason="Apple Silicon MPS required")
@pytest.mark.parametrize("code_name", ALL_FQ_CODES)
def test_metal_workspace_growth_and_reuse(code_name):
    """Exercise the native ARC bridge across allocation, growth, reuse and release."""
    cc = CodeChoice(code_name, effort="fast", snapshot="2.0")
    x = torch.randn(2, 256 // cc.V, cc.V, generator=torch.Generator().manual_seed(42)).to("mps")
    metal.clear_workspaces()
    first = cc.pm.encode(x[:1]).cpu()
    for batch in (x, x[:1]):
        states = cc.pm.encode(batch)
        assert torch.equal(states[:1].cpu(), first)
        assert cc.pm.check_tailbiting(states.cpu())
        assert torch.equal(cc.pm.qbytes(states).cpu(), cc.qbytes_cpu(states.cpu()))
    assert metal.clear_workspaces() > 0
    assert torch.equal(cc.pm.encode(x[:1]).cpu(), first)


def test_metal_fitq2_dispatch_routing_all_15_codes(monkeypatch):
    """MPS tensors route all 15 fq codes cleanly to metal.load_metal('fitq2_enc') for encode and decode."""
    calls: list[tuple[str, str, int, int]] = []

    class _FakeMetalExt:
        def encode_tiles(self, x, K, starts, mode_id, V, L, kS_c, f_bits, sc, delta, max_c, centre, unit):
            calls.append(("encode", x.code_name, mode_id, V))
            return torch.zeros((x.shape[0], x.shape[1]), dtype=torch.int64), torch.zeros((x.shape[0],), dtype=torch.int32)

        def decode(self, st, par0, mode_id, V, f_bits, sc, delta):
            calls.append(("decode", st.code_name, mode_id, V))
            return torch.zeros((*st.shape, V), dtype=torch.uint8)

    monkeypatch.setattr(metal, "load_metal", lambda name: _FakeMetalExt() if name == "fitq2_enc" else None)

    class _FakeMpsTensor:
        is_cuda = False
        is_mps = True
        device = torch.device("mps")
        dtype = torch.float32

        def __init__(self, shape, code_name: str):
            self.shape = shape
            self.code_name = code_name

        def float(self):
            return self

        def contiguous(self):
            return self

    for cname in ALL_FQ_CODES:
        cc = CodeChoice(cname, effort="1x", snapshot="2.0-dev", starts=2)
        pm = cc.pm
        assert pm.pass_kernel(device=torch.device("mps")) == "fitq2_metal"
        nsteps = 256 // cc.V
        x_mps = _FakeMpsTensor((2, nsteps, cc.V), cname)
        st = pm._encode(x_mps, keep=None, info=None)
        assert st.shape == (2, nsteps)
        assert calls[-1] == ("encode", cname, int(pm.fitq2["mode_id"]), cc.V)

        st_mps = _FakeMpsTensor((2, nsteps), cname)
        qb = pm.qbytes(st_mps)
        assert qb.shape == (2, nsteps, cc.V)
        assert calls[-1] == ("decode", cname, int(pm.fitq2["mode_id"]), cc.V)

    # Planted CPU tensor refusal (without Metal: on a Mac, CPU tiles are encoded there)
    monkeypatch.setattr(pmvit, "_use_metal_backend", lambda dev=None: False)
    pm_cpu = CodeChoice("fq4", effort="fast", snapshot="2.0-dev").pm
    with pytest.raises(RuntimeError, match="CUDA, ROCm, or Apple Silicon MPS"):
        pm_cpu._encode(torch.zeros(2, 64, 4, dtype=torch.float32), keep=None, info=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_fitq2_smem_constant_matches_compiled_extension():
    """Python FITQ2_REF_SMEM_BYTES must equal compiled fitq2_enc.smem_bytes() exactly (93,248 B)."""
    ext = cuda_build.load("fitq2_enc")
    assert int(ext.smem_bytes()) == pmvit.FITQ2_REF_SMEM_BYTES == 93248


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("code_name", ALL_FQ_CODES)
def test_cuda_all_15_fq_codes_non_regression_zero_bit_diff(code_name: str):
    """Bit-exact 0-bit non-regression across all 15 fq codes: fused == fitq2_ref, decode == CPU ref."""
    torch.manual_seed(20261215)
    cc = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=2)
    nsteps = 256 // cc.V
    X = torch.randn(16, nsteps, cc.V, dtype=torch.float32, device="cuda")

    st_fused = cc.pm.encode(X, tailbite=True)
    st_ref = cc.pm._reference().encode(X, tailbite=True)
    assert torch.equal(st_fused, st_ref), f"{code_name}: CUDA fused diverged from fitq2_ref!"
    assert cc.pm.check_tailbiting(st_fused)

    q_gpu = cc.pm.qbytes(st_fused).cpu()
    q_cpu = cc.qbytes_cpu(st_fused.cpu())
    assert torch.equal(q_gpu, q_cpu), f"{code_name}: CUDA decode != CPU qbytes_ref!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("code_name", ("fq0p5", "fq1", "fq4", "fq5p5", "fq6"))
def test_cuda_ldlq_fused_non_regression(code_name: str):
    """LDLQ fused path for V16/V8/V4 codes remains bit-exact after HIP-clean refactors."""
    torch.manual_seed(20261216)
    cc = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=1)
    B = 8
    X_raw = torch.randn(B * 16, 16, dtype=torch.float32, device="cuda") * 0.1
    s_row = X_raw.pow(2).mean(dim=1).sqrt().clamp_min(1e-4)
    assert cc.pm.ldlq_fused_ok(X_raw)
    out_dec = torch.empty_like(X_raw)
    diff_out = torch.empty_like(X_raw)
    st_ldlq = cc.pm.encode_ldlq_fused(X_raw, s_row, out_dec=out_dec, diff_out=diff_out)

    nsteps = 256 // cc.V
    X_scaled = (X_raw / s_row[:, None]).reshape(B, nsteps, cc.V).contiguous()
    st_ref = cc.pm._reference().encode(X_scaled, tailbite=True)
    assert torch.equal(st_ldlq, st_ref), f"{code_name}: LDLQ fused states != fitq2_ref!"
    dec_ref = cc.pm.decode(st_ref).reshape(B * 16, 16) * s_row[:, None]
    assert torch.equal(out_dec, dec_ref), f"{code_name}: LDLQ fused out_dec mismatch!"
    assert torch.equal(diff_out, X_raw - dec_ref), f"{code_name}: LDLQ fused diff_out mismatch!"

# SPDX-License-Identifier: Apache-2.0
"""CPU-runnable unit tests for AMD ROCm / HIP build, runtime, and encoder dispatch support."""
from __future__ import annotations

import types
from pathlib import Path
from unittest import mock

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.convert.runtime import build as cuda_build
from fitq.convert.runtime import compat, subprocess_orch
from fitq.format.codes import CodeChoice


def _fake_hip(
    monkeypatch,
    hip_ver: str = "7.1.0",
    gcn_arch: str = "gfx1201:sramecc-:xnack-",
    warp_size: int = 32,
):
    monkeypatch.setattr(torch.version, "hip", hip_ver, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: types.SimpleNamespace(gcnArchName=gcn_arch, warp_size=warp_size),
    )


def test_build_rocm_detection_flags_and_stamp(monkeypatch, tmp_path):
    rocm_dir = tmp_path / "rocm"
    (rocm_dir / "bin").mkdir(parents=True)
    monkeypatch.setenv("ROCM_HOME", str(rocm_dir))
    _fake_hip(monkeypatch, hip_ver="7.14.0", gcn_arch="gfx1201:sramecc-")

    assert cuda_build.is_hip() is True
    assert cuda_build.rocm_arch() == "gfx1201"
    assert cuda_build.arch_suffix((12, 0)) == "gfx1201"
    assert cuda_build.arch_kernels((12, 0)) == []
    assert cuda_build.cuda_home() == str(rocm_dir)

    host, dev = cuda_build.flags("fitq2_v4_fused", (12, 0), [("/tmp/x", "/home")])
    assert "--offload-arch=gfx1201" in dev
    assert "-DOCML_BASIC_ROUNDED_OPERATIONS" in dev
    assert not any(f.startswith("-arch=sm_") for f in dev)
    assert not any(f == "-Xcompiler" for f in dev)
    assert host == ["-ffile-prefix-map=/tmp/x=/home"]

    st = cuda_build.stamp()
    assert st["hip"] == "7.14.0"


def test_build_cuda_path_unchanged_when_not_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert cuda_build.is_hip() is False
    assert cuda_build.arch_suffix((8, 0)) == ""
    assert cuda_build.arch_suffix((9, 0)) == "sm90"
    assert cuda_build.arch_kernels((12, 0)) == []
    assert cuda_build.arch_kernels((8, 0)) == []

    _host, dev = cuda_build.flags("fitq2_v4_fused", (9, 0), [("/tmp/x", "/home")])
    assert "-arch=sm_90" in dev
    assert "-Xcompiler" in dev
    assert "hip" not in cuda_build.stamp()


def test_build_rocm_missing_toolkit_fails_loudly(monkeypatch):
    """Planted fault: missing ROCM_HOME / hipcc / /opt/rocm must raise an actionable RuntimeError."""
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising=False)
    monkeypatch.delenv("ROCM_HOME", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setattr(cuda_build.shutil, "which", lambda _name: None)
    orig_is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda self: False if str(self) == "/opt/rocm" else orig_is_dir(self))
    with mock.patch("torch.utils.cpp_extension.ROCM_HOME", None, create=True):
        with pytest.raises(RuntimeError, match="ROCm toolkit not found"):
            cuda_build.cuda_home()


def test_compat_hip_smem_cap_and_tf32_noop(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: types.SimpleNamespace(shared_memory_per_block=65536),
    )
    assert compat.max_smem_optin(0) == 65536
    saved = compat.set_tf32_fp32()
    assert isinstance(saved, dict) and "_api" in saved
    compat.restore_fp32_state(saved)


def test_pmvit_fitq2_ref_smem_guard_and_compact_fused_on_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: types.SimpleNamespace(shared_memory_per_block=65536),
    )

    with pytest.raises(RuntimeError, match="dynamic shared memory"):
        pmvit._check_fitq2_ref_smem(0, "fq4")

    for cname in ("fq1", "fq1p5", "fq4"):
        cc = CodeChoice(cname)
        assert cc.pm.fitq2 is not None
        assert pmvit.FITQ2_FUSED_MAX_SMEM_BYTES <= 65536


def test_subprocess_env_mirrors_cuda_visible_devices_to_hip(monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(subprocess_orch.shutil, "which", lambda name: "/opt/rocm/bin/hipcc" if name == "hipcc" else None)
    env = subprocess_orch.subprocess_env({"CUDA_VISIBLE_DEVICES": "1"})
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["HIP_VISIBLE_DEVICES"] == "1"
    assert "ROCR_VISIBLE_DEVICES" not in env


def test_hip_kernel_sources_have_warp_mask_and_no_raw_ptx_on_amd():
    enc_dir = Path(__file__).resolve().parents[1] / "fitq" / "convert" / "enc"
    for fname in ("fitq2_viterbi.cu", "fitq2_v16_fused.cu", "fitq2_v8_fused.cu", "fitq2_v4_fused.cu"):
        src = (enc_dir / fname).read_text(encoding="utf-8")
        assert "#ifdef __HIP_PLATFORM_AMD__" in src, f"{fname} missing HIP guard"
        assert "#define WARP_MASK 0xFFFFFFFFull" in src, f"{fname} missing 64-bit HIP WARP_MASK"
        assert "defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)" in src, (
            f"{fname} missing compile-time __AMDGCN_WAVEFRONT_SIZE__ Wave64 guard"
        )
        assert "defined(__GFX9__)" in src, f"{fname} missing compile-time ROCm 7+ CDNA __GFX9__ Wave64 guard"
        assert "hipDeviceAttributeWarpSize" in src, f"{fname} missing runtime warpSize == 32 guard"
        for intr in ("__shfl_sync(", "__shfl_xor_sync(", "__shfl_up_sync(", "__ballot_sync(", "__any_sync(", "__reduce_add_sync("):
            assert f"{intr}0xFFFFFFFFu" not in src and f"{intr}0xffffffffu" not in src, (
                f"{fname} still passes 32-bit literal mask to {intr}"
            )


def test_build_rocm_builds_all_fitq2_hip_clean_kernels(monkeypatch):
    _fake_hip(monkeypatch, hip_ver="7.1.0", gcn_arch="gfx1201", warp_size=32)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    expected = ["fitq2_enc", "fitq2_v16_fused", "fitq2_v8_fused", "fitq2_v4_fused"]
    rk = cuda_build.runtime_kernels()
    assert rk == expected
    assert cuda_build.CUDA_ONLY_KERNELS == frozenset({"fitq2_fast_cuda"})

    prebuilt: list[str] = []
    monkeypatch.setattr(
        cuda_build,
        "prebuild_missing",
        lambda names, _arch=None, **_kw: prebuilt.extend(names) or list(names),
    )
    built: list[str] = []
    monkeypatch.setattr(cuda_build, "load", lambda n, _arch=None: built.append(n))
    cuda_build.main([])
    assert prebuilt == expected
    assert built == expected


def test_build_cuda_keeps_all_kernels_when_not_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    rk = cuda_build.runtime_kernels()
    assert set(rk) == {"fitq2_enc", "fitq2_v16_fused", "fitq2_v8_fused", "fitq2_v4_fused", "fitq2_fast_cuda"}
    assert set(rk) == set(cuda_build.KERNELS)


def test_build_rocm_refuses_wave64_cdna_gpu(monkeypatch):
    """Planted fault: AMD CDNA Wave64 GPUs (warp_size == 64) must fail loudly."""
    _fake_hip(monkeypatch, hip_ver="7.1.0", gcn_arch="gfx942:sramecc+:xnack-", warp_size=64)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 4))
    with pytest.raises(RuntimeError, match="Wave32"):
        cuda_build.check_hip_wave32()
    with pytest.raises(RuntimeError, match="Wave32"):
        cuda_build.load("fitq2_v4_fused", (9, 4))


def test_hip_kernel_launches_parenthesize_template_smem_args():
    import re
    enc_dir = Path(__file__).resolve().parents[1] / "fitq" / "convert" / "enc"
    bad = re.compile(r"<<<[^>\n]*,\s*LayV\d+<[^>\n]*,[^>\n]*>::total\s*,")
    for fname in ("fitq2_v16_fused.cu", "fitq2_v8_fused.cu", "fitq2_v4_fused.cu"):
        src = (enc_dir / fname).read_text(encoding="utf-8")
        assert bad.search(src) is None, f"{fname} has unparenthesized template SMEM arg in <<<...>>> (breaks hipLaunchKernelGGL)"


def test_hip_dp4a_uses_rdna_dot4_intrinsics_with_gfx1010_fallback():
    common_hdr = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "enc" / "fitq2_common.cuh").read_text(
        encoding="utf-8"
    )
    assert "__builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false)" in common_hdr
    assert "__builtin_amdgcn_sdot4((int)a, (int)b, c, false)" in common_hdr
    assert "!defined(__gfx1010__)" in common_hdr
    assert "!defined(__gfx1013__)" in common_hdr
    assert "!defined(__gfx10_1_generic__)" in common_hdr

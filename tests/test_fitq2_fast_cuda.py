# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 NVIDIA CUDA fast-path dispatch and bitwise parity with reference encoders (sm_70 and sm_80+)."""
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from fitq.convert.runtime import build
from fitq.format.codes import CODES_20, CodeChoice


@pytest.mark.parametrize("arch", [(6, 1), (7, 0), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1)])
def test_cuda_fast_ops_dispatch_supported_arches(monkeypatch, arch):
    device = torch.device("cuda:1")
    monkeypatch.setattr(build, "is_hip", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: arch if dev == device else (8, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(build, "load", lambda name: name)
    expected = "fitq2_fast_cuda" if (arch == (7, 0) or arch[0] >= 8) else None
    assert build.cuda_fast_ops(device) == expected
    assert build.cuda_fast_ops(torch.device("cpu")) is None
    monkeypatch.setattr(build, "is_hip", lambda: True)
    assert build.cuda_fast_ops(device) is None


requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or build.is_hip() or not build.is_supported_arch(torch.cuda.get_device_capability()),
    reason="NVIDIA CUDA sm_70 or sm_80+ required",
)


@requires_nvidia_cuda
@pytest.mark.parametrize("name", CODES_20)
def test_decode_matches_qbytes(monkeypatch, name):
    code = CodeChoice(name, effort="keep256", snapshot="2.0-dev").pm
    nsteps = 256 // code.V
    torch.manual_seed(42)
    states = code.encode(torch.randn(6, nsteps, code.V, device="cuda"), tailbite=True)
    ext = build.load("fitq2_fast_cuda")
    decode = Mock(wraps=ext.decode_norm)
    monkeypatch.setattr(ext, "decode_norm", decode)
    for phase in range(4):
        view = states[::2]
        ref = (code.qbytes(view, phase).float() - code.centre) * code.unit
        assert torch.equal(code.decode(view, phase).view(torch.int32), ref.view(torch.int32))
        assert decode.call_count == phase + 1


@requires_nvidia_cuda
@pytest.mark.parametrize(("lazy", "n"), [(1, 17), (33, 99), (128, 256)])
def test_plain8_matches_triton(monkeypatch, lazy, n):
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.rounding_fast import can_use_plain_triton, ldlq_plain_triton

    torch.manual_seed(42)
    W = torch.randn(17, n, device="cuda")
    X = torch.randn(320, W.size(1), device=W.device)
    H = X.T @ X
    q = Plain8Quantizer(fp32_scales=True)
    if not can_use_plain_triton(W, q, lazy):
        pytest.skip("Triton unavailable")
    ext = build.load("fitq2_fast_cuda")
    block = Mock(wraps=ext.plain8_block)
    refit = Mock(wraps=ext.plain8_refit)
    monkeypatch.setattr(ext, "plain8_block", block)
    monkeypatch.setattr(ext, "plain8_refit", refit)
    actual = ldlq_plain_triton(W, H, q, 0.01, lazy, "plain8")
    assert block.call_count == (n + lazy - 1) // lazy
    refit.assert_called_once()
    monkeypatch.setattr(build, "cuda_fast_ops", lambda device: None)
    baseline = Plain8Quantizer(fp32_scales=True)
    expected = ldlq_plain_triton(W, H, baseline, 0.01, lazy, "plain8")
    assert torch.equal(q._u8, baseline._u8)
    assert torch.equal(q.s.view(torch.int32), baseline.s.view(torch.int32))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_plain8_uncertain_reduction_replays_full_reference(monkeypatch):
    from fitq.convert.quantizers import Plain8Quantizer

    torch.manual_seed(42)
    W = torch.randn(1031, 17)
    X = torch.randn(48, W.size(1))
    H = X.T @ X
    q = Plain8Quantizer(fp32_scales=True)
    q.fit(W, H)
    q.fit_group(W, 0)
    Q = q.quantize(W, 0)
    old = q.s.clone()
    expected = q.refit_row_scales(W, H, Q)
    expected_scales = q.s
    q.s = old
    calls = []

    class Uncertain:
        @staticmethod
        def plain8_refit(qH, Wf, codes, scales):
            calls.append(qH.shape)
            return torch.full_like(scales, float("nan")), torch.tensor([1])

    monkeypatch.setattr(build, "cuda_fast_ops", lambda device: Uncertain)
    actual = q.refit_row_scales(W, H, Q)
    assert calls == [W.shape]
    assert torch.equal(q.s.view(torch.int32), expected_scales.view(torch.int32))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_nvidia_cuda)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_plain8_autocast_refit_uses_reference(monkeypatch, device, dtype):
    from fitq.convert.dense_row_shard import mm_row_invariant
    from fitq.convert.quantizers import Plain8Quantizer

    torch.manual_seed(42)
    W = torch.randn(17, 32, device=device)
    X = torch.randn(64, W.size(1), device=device)
    H = X.T @ X
    q = Plain8Quantizer(fp32_scales=True)
    q.fit(W, H)
    q.fit_group(W, 0)
    Q = q.quantize(W, 0)
    old = q.s.clone()
    with torch.autocast(device, dtype=dtype):
        qH = mm_row_invariant(q._u8.float() - q.z, (H + H.T).mul_(0.5))
        assert qH.dtype == dtype and qH.is_contiguous()
        monkeypatch.setattr(build, "cuda_fast_ops", lambda device: None)
        expected = q.refit_row_scales(W, H, Q)
        expected_scales = q.s
        q.s = old
        load = Mock(side_effect=AssertionError("autocast qH cannot enter the FP32 refit kernel"))
        monkeypatch.setattr(build, "cuda_fast_ops", load)
        actual = q.refit_row_scales(W, H, Q)
        load.assert_not_called()
    assert torch.equal(q.s.view(torch.int32), expected_scales.view(torch.int32))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@requires_nvidia_cuda
@pytest.mark.parametrize("code_name", ["fq1", "fq2", "fq3", "fq4"])
def test_trellis_refit_matches_reference_single_2d_3d_and_ambiguous_fallback(monkeypatch, code_name):
    """Fused trellis_refit + batch_dot_abs_fp64 match PyTorch FP64 reference 0-bit exact across 1-sided, 2D H_out, and 3D block H_out."""
    from fitq.convert.rounding import ldlq
    from fitq.convert.trellis import _TileTrellisQuantizer

    torch.manual_seed(123)
    dev = torch.device("cuda")
    M, N = 64, 64
    W = torch.randn(M, N, device=dev) * 0.1
    X = torch.randn(192, N, device=dev)
    H = (X.T @ X) / X.shape[0]
    Xo = torch.randn(192, M, device=dev)
    Ho2d = (Xo.T @ Xo) / Xo.shape[0]
    Ho3d = torch.stack([(torch.randn(32, 32, device=dev).T @ torch.randn(32, 32, device=dev)) for _ in range(2)], dim=0)
    Ho3d = Ho3d @ Ho3d.transpose(-1, -2) + 0.05 * torch.eye(32, device=dev).unsqueeze(0)

    cc = CodeChoice(code_name, effort="keep256", snapshot="2.0-dev")
    q_init = cc.quantizer("t", fp32_scales=True, srow_refit=False)
    Q0 = ldlq(W.clone(), H, q_init, damp=0.01, lazy=64, what="t")
    s0 = q_init.s.clone()

    ext = build.load("fitq2_fast_cuda")
    tref_spy = Mock(wraps=ext.trellis_refit)
    dot_spy = Mock(wraps=ext.batch_dot_abs_fp64)
    monkeypatch.setattr(ext, "trellis_refit", tref_spy)
    monkeypatch.setattr(ext, "batch_dot_abs_fp64", dot_spy)

    for Ho in (None, Ho2d, Ho3d):
        q_fast = cc.quantizer("t", fp32_scales=True, srow_refit=True)
        q_fast.s = s0.clone()
        Q_fast, s_fast = q_fast.refit_row_scales(W, H, Q0, s_init=s0.clone(), H_out=Ho)

        with monkeypatch.context() as mp:
            mp.setattr(build, "cuda_fast_ops", lambda _d: None)
            q_ref = cc.quantizer("t", fp32_scales=True, srow_refit=True)
            q_ref.s = s0.clone()
            Q_ref, s_ref = q_ref.refit_row_scales(W, H, Q0, s_init=s0.clone(), H_out=Ho)

        assert torch.equal(s_fast.view(torch.int32), s_ref.view(torch.int32))
        assert torch.equal(Q_fast.view(torch.int32), Q_ref.view(torch.int32))

    assert tref_spy.call_count == 3
    assert dot_spy.call_count == 2

    # Planted ambiguous fallback control: returning ambiguous=1 MUST replay reference and match 0-bit exact!
    class _AmbigExt:
        @staticmethod
        def trellis_refit(qH, Wf, Q_in, s_in, lo, hi, f32_min, need_dqh):
            return (
                torch.full_like(s_in, float("nan")),
                torch.full_like(Q_in, float("nan")),
                torch.empty(0, device=qH.device),
                torch.tensor([1], dtype=torch.int32, device=qH.device),
            )

    with monkeypatch.context() as mp:
        mp.setattr(build, "cuda_fast_ops", lambda _d: _AmbigExt)
        q_amb = cc.quantizer("t", fp32_scales=True, srow_refit=True)
        q_amb.s = s0.clone()
        Q_amb, s_amb = q_amb.refit_row_scales(W, H, Q0, s_init=s0.clone(), H_out=None)
    with monkeypatch.context() as mp:
        mp.setattr(build, "cuda_fast_ops", lambda _d: None)
        q_ref0 = cc.quantizer("t", fp32_scales=True, srow_refit=True)
        q_ref0.s = s0.clone()
        Q_ref0, s_ref0 = q_ref0.refit_row_scales(W, H, Q0, s_init=s0.clone(), H_out=None)
    assert torch.equal(s_amb.view(torch.int32), s_ref0.view(torch.int32))
    assert torch.equal(Q_amb.view(torch.int32), Q_ref0.view(torch.int32))


@requires_nvidia_cuda
def test_batched_moe_trellis_refit_matches_reference(monkeypatch):
    """Both expert_batch.batch_refit_twosided_scales and rounding_fast.ldlq_multi_batched match reference 0-bit exact."""
    from types import SimpleNamespace
    from fitq.convert.expert_batch import batch_refit_twosided_scales
    from fitq.convert.rounding import ldlq_multi
    from fitq.convert.twosided import _Capture

    def _make_qm(caps):
        cls = type(caps[0].q)
        cap_of = {id(c.q): c for c in caps}

        def _qm(qs, wbs, cols):
            outs = cls.quantize_many(qs, wbs, cols)
            for q, wb, col in zip(qs, wbs, cols):
                cap_of[id(q)].record(wb, col)
            return outs

        _qm._fitq_default_capture = cap_of
        return _qm

    torch.manual_seed(77)
    dev = torch.device("cuda")
    B, M, N = 8, 128, 64
    cc = CodeChoice("fq3", effort="keep256", snapshot="2.0-dev")
    X = torch.randn(192, N, device=dev)
    H_shared = (X.T @ X) / X.shape[0]
    Ws = [torch.randn(M, N, device=dev) * 0.1 for _ in range(B)]
    Hos = []
    for _ in range(B):
        Xo = torch.randn(192, M, device=dev)
        Hos.append((Xo.T @ Xo) / Xo.shape[0])

    # 1. Batched one-sided ldlq_multi (hits ldlq_multi_batched + batched trellis_refit)
    qs_fast = [cc.quantizer(f"e{i}", fp32_scales=True, srow_refit=True) for i in range(B)]
    caps_fast = [_Capture(q, M, N) for q in qs_fast]
    qm_fast = _make_qm(caps_fast)
    Qs_fast = ldlq_multi([(Ws[i].clone(), H_shared, qs_fast[i], f"e{i}") for i in range(B)], qm_fast, damp=0.01, lazy=64)

    with monkeypatch.context() as mp:
        mp.setattr(build, "cuda_fast_ops", lambda _d: None)
        qs_ref = [cc.quantizer(f"e{i}", fp32_scales=True, srow_refit=True) for i in range(B)]
        caps_ref = [_Capture(q, M, N) for q in qs_ref]
        qm_ref = _make_qm(caps_ref)
        Qs_ref = ldlq_multi([(Ws[i].clone(), H_shared, qs_ref[i], f"e{i}") for i in range(B)], qm_ref, damp=0.01, lazy=64)

    for i in range(B):
        assert torch.equal(qs_fast[i].s.view(torch.int32), qs_ref[i].s.view(torch.int32))
        assert torch.equal(Qs_fast[i].view(torch.int32), Qs_ref[i].view(torch.int32))

    # 2. Batched two-sided expert_batch.batch_refit_twosided_scales
    s_inits = [qs_fast[i].s.clone() for i in range(B)]
    items_f = [SimpleNamespace(W=Ws[i], H=H_shared, Hop=Hos[i], q=qs_fast[i]) for i in range(B)]
    items_r = [SimpleNamespace(W=Ws[i], H=H_shared, Hop=Hos[i], q=qs_ref[i]) for i in range(B)]
    qs_res = [(Qs_fast[i], caps_fast[i].states, s_inits[i].clone()) for i in range(B)]
    out_fast = batch_refit_twosided_scales(items_f, qs_res)
    with monkeypatch.context() as mp:
        mp.setattr(build, "cuda_fast_ops", lambda _d: None)
        out_ref = batch_refit_twosided_scales(items_r, qs_res)
    for i in range(B):
        assert torch.equal(out_fast[i][1].view(torch.int32), out_ref[i][1].view(torch.int32))
        assert torch.equal(out_fast[i][0].view(torch.int32), out_ref[i][0].view(torch.int32))


@requires_nvidia_cuda
@pytest.mark.parametrize("code_name", list(CODES_20))
@pytest.mark.parametrize("input_major", [True, False])
def test_decode_tiles_u8_bit_exact_all_codes_and_planted_fault(code_name, input_major):
    """Fused decode_tiles_u8 matches reference unpack+qbytes+untile 0-bit exact across all 15 CODES_20."""
    import numpy as np
    from fitq.format.header import split_streams_to_states, streams_to_states, untile
    from fitq.heal.kernels import can_fast_decode_tiles

    cc = CodeChoice(code_name, snapshot="2.0")
    N, K = 64, 48
    assert can_fast_decode_tiles(cc, N, K)
    pm = cc.pm
    f2 = pm.fitq2
    V, L, kS, kS_c, f_bits = int(cc.V), int(cc.L), int(cc.kS), int(pm.kS_c), int(pm.f_bits)
    W = (256 * kS) // (V * 32)
    W_c = ((256 // V) * kS_c) // 32
    N16, K16 = N // 16, K // 16
    M_sub = 3

    rng = np.random.default_rng(1000 + len(code_name) + (1 if input_major else 0))
    raw_u32 = rng.integers(0, 1 << 32, size=(M_sub, K16 if input_major else N16, N16 if input_major else K16, W), dtype=np.uint32)

    # Reference path: convert to row-major tile order, unpack states, qbytes_cpu, untile
    if input_major:
        rm = raw_u32.transpose(0, 2, 1, 3).copy()
    else:
        rm = raw_u32.copy()
    raw_flat = rm.reshape(-1)
    if pm.is_split:
        st = split_streams_to_states(raw_flat, cc, M_sub * N, K, "test", device=torch.device("cpu"))
    else:
        st = streams_to_states(raw_flat, L, kS, V, M_sub * N, K, device=torch.device("cpu"))
    ref_u8 = untile(cc.qbytes_cpu(st)).reshape(M_sub, N, K).to(torch.uint8)

    ext = build.load("fitq2_fast_cuda")
    dev = torch.device("cuda")
    # Test non-trivial scatter order via dst_idx into M_out = 5 buffer
    dst_idx = torch.tensor([3, 0, 4], dtype=torch.int64, device=dev)
    q_out = torch.full((5, N, K), 255, dtype=torch.uint8, device=dev)
    raw_gpu = torch.from_numpy(raw_u32.reshape(-1).view(np.int32).copy()).to(dev)
    ext.decode_tiles_u8(
        raw_gpu, dst_idx, q_out,
        M_sub, W, W_c, L, kS_c, f_bits, V, input_major,
        int(f2["mode_id"]), int(f2["sc"]), int(f2["delta"]),
        [int(v) for v in f2["K0"]], [int(v) for v in f2["K1"]],
    )
    q_cpu = q_out.cpu()
    for m, dst in enumerate([3, 0, 4]):
        assert torch.equal(q_cpu[dst], ref_u8[m]), f"{code_name} input_major={input_major} m={m} mismatch"
    # Untouched slots stay 255
    assert bool((q_cpu[1] == 255).all().item()) and bool((q_cpu[2] == 255).all().item())

    # Planted fault: flipping one coarse stream word MUST break parity loudly
    bad_gpu = raw_gpu.clone()
    bad_gpu[0] = bad_gpu[0] ^ 0x5A5A5A5A
    q_bad = torch.empty((M_sub, N, K), dtype=torch.uint8, device=dev)
    ext.decode_tiles_u8(
        bad_gpu, None, q_bad,
        M_sub, W, W_c, L, kS_c, f_bits, V, input_major,
        int(f2["mode_id"]), int(f2["sc"]), int(f2["delta"]),
        [int(v) for v in f2["K0"]], [int(v) for v in f2["K1"]],
    )
    assert not torch.equal(q_bad.cpu(), ref_u8)


def test_can_fast_decode_tiles_guards():
    """CPU unit check for can_fast_decode_tiles geometry & code eligibility guards."""
    from types import SimpleNamespace
    from fitq.heal.kernels import can_fast_decode_tiles

    for nm in CODES_20:
        cc = CodeChoice(nm, snapshot="2.0")
        assert can_fast_decode_tiles(cc, 64, 64)
        assert not can_fast_decode_tiles(cc, 60, 64)  # non-multiple of 16 rejected
        assert not can_fast_decode_tiles(cc, 64, 60)
    bad = SimpleNamespace(L=32, V=8, kS=12, pm=SimpleNamespace(mode=9, f_bits=1, fitq2={"mode_id": 1}))
    assert not can_fast_decode_tiles(bad, 64, 64)  # V != 4 with f_bits > 0 rejected


def test_sm70_arch_support_and_smem_fallback(monkeypatch):
    """Volta (sm_70) is accepted while Turing (sm_75, 64 KiB SMEM) and pre-Volta (< 7.0) are refused."""
    from pathlib import Path
    from types import SimpleNamespace
    from fitq.convert.runtime import compat

    monkeypatch.setattr(build, "is_hip", lambda: False)
    assert build.is_supported_arch((7, 0))
    assert not build.is_supported_arch((7, 5))
    assert not build.is_supported_arch((6, 1))
    assert (7, 0) not in build.ARCHS  # keeps `--arch all` compatible with CUDA 13+
    assert build.parse_arch("sm_70") == (7, 0)
    assert build.arch_suffix((7, 0)) == "sm70"
    for bad in ("sm_61", "sm_75"):
        with pytest.raises(ValueError, match="sm_70"):
            build.parse_arch(bad)

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: SimpleNamespace(major=7, minor=0, shared_memory_per_block=49152),
    )
    assert compat.max_smem_optin(0) == 98304

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (7, 0))
    assert not compat.triton_cuda_arch_ok(0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 0))
    assert compat.triton_cuda_arch_ok(0)

    common_hdr = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "enc" / "fitq2_common.cuh").read_text(
        encoding="utf-8"
    )
    assert "defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800" in common_hdr

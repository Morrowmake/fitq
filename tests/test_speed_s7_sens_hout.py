# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Parity tests and planted-fault RED controls for FITQ 2.0 Speed Track S7 (H_out + auto_sensitivity)."""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import sens_fast, sens_io
from fitq.convert import hout, hout_fast
from fitq.convert.runtime.subprocess_orch import atomic_hash_torch_save


# ----------------------------------------------------------------------------------------------------
# 1. GPU/CPU bit-exact symmetric upper-triangle pack & unpack
# ----------------------------------------------------------------------------------------------------
def test_s7_pack_unpack_sym_triu_bit_exact_and_controls():
    """pack_sym_triu_fast / unpack_sym_triu_fast are 0-bit exact (including -0.0) on CPU and CUDA."""
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    g = torch.Generator().manual_seed(20261215)
    for dev in devs:
        dims = (1, 17, 64, 127, 256, 513) + ((1536,) if dev.type == "cuda" else ())
        for n in dims:
            for dt in (torch.float32, torch.float64):
                A = torch.randn((n, min(n, 32)), generator=g, dtype=dt)
                H = 0.5 * (A @ A.T + (A @ A.T).T)
                if n >= 2:
                    H[0, 1] = H[1, 0] = -0.0
                Hd = H.to(dev)
                packed = hout_fast.pack_sym_triu_fast(Hd)
                assert packed.device == Hd.device
                assert packed.shape == (n * (n + 1) // 2,)
                unpacked = hout_fast.unpack_sym_triu_fast(packed, n, device=dev)
                assert unpacked.device == Hd.device
                assert torch.equal(unpacked, Hd)
                vdt = torch.int32 if dt == torch.float32 else torch.int64
                assert torch.equal(unpacked.view(vdt), Hd.view(vdt)), f"sign-bit mismatch dev={dev} n={n} dt={dt}"
                # Cross-device H2D unpack path (CPU packed -> GPU unpacked)
                if dev.type == "cuda":
                    unpacked_h2d = hout_fast.unpack_sym_triu_fast(packed.cpu(), n, device=dev)
                    assert unpacked_h2d.device == dev
                    assert torch.equal(unpacked_h2d.view(vdt), Hd.view(vdt))

    # Planted-fault RED controls
    with pytest.raises(ValueError, match="2-D square"):
        hout_fast.pack_sym_triu_fast(torch.zeros((4, 5)))
    with pytest.raises(ValueError, match="invalid dim"):
        hout_fast.unpack_sym_triu_fast(torch.zeros((0,)), -1)
    with pytest.raises(ValueError, match="expected 1-D tensor"):
        hout_fast.unpack_sym_triu_fast(torch.zeros((9,)), 4)


# ----------------------------------------------------------------------------------------------------
# 2. Fused in-place SYRK-add parity (BF16 Tensor Core & FP32 IEEE)
# ----------------------------------------------------------------------------------------------------
def test_s7_syrk_add_inplace_parity_and_fault():
    """syrk_add_inplace matches exact FP32 reference X^T X to <= 1e-5 rel Frobenius error and trips on planted fault."""
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    g = torch.Generator().manual_seed(31415)
    for dev in devs:
        dims = (128, 512) if dev.type == "cpu" else (256, 1536, 2048)
        for D in dims:
            N = 256
            X_f32 = torch.randn((N, D), generator=g, dtype=torch.float32).to(dev)
            X_bf16 = X_f32.to(torch.bfloat16)
            # Multi-step accumulation parity against exact IEEE FP32 addmm & exact FP64 reference of the BF16 inputs
            ref_bf16_64 = (X_bf16.double().T @ X_bf16.double()).float()
            ref_bf16_addmm = torch.zeros((D, D), dtype=torch.float32, device=dev)
            Xf_b0 = X_bf16[:128].float()
            Xf_b1 = X_bf16[128:].float()
            ref_bf16_addmm.addmm_(Xf_b0.T, Xf_b0)
            ref_bf16_addmm.addmm_(Xf_b1.T, Xf_b1)
            acc = torch.zeros((D, D), dtype=torch.float32, device=dev)
            hout_fast.syrk_add_inplace(acc, X_bf16[:128], "ieee")
            hout_fast.syrk_add_inplace(acc, X_bf16[128:], "ieee")
            rel = float((acc.double() - ref_bf16_64.double()).norm() / ref_bf16_64.double().norm().clamp_min(1e-30))
            rel_addmm = float((acc.double() - ref_bf16_addmm.double()).norm() / ref_bf16_addmm.double().norm().clamp_min(1e-30))
            assert rel <= 1e-5, f"BF16 ieee syrk_add_inplace rel_err_fp64={rel:.2e} at dev={dev} D={D}"
            assert rel_addmm <= 1e-6, f"BF16 ieee syrk_add_inplace rel_err_addmm={rel_addmm:.2e} at dev={dev} D={D}"
            if dev.type == "cuda" and D >= 1536:
                assert torch.equal(acc, acc.T), f"non-symmetric Triton SYRK acc at dev={dev} D={D}"
            else:
                assert torch.allclose(acc, acc.T, atol=1e-5, rtol=1e-5), f"non-symmetric acc at dev={dev} D={D}"

            # FP32 IEEE multi-step accumulation parity
            ref_f32 = (X_f32.double().T @ X_f32.double()).float()
            acc32 = torch.zeros((D, D), dtype=torch.float32, device=dev)
            hout_fast.syrk_add_inplace(acc32, X_f32[:128], "ieee")
            hout_fast.syrk_add_inplace(acc32, X_f32[128:], "ieee")
            rel32 = float((acc32.double() - ref_f32.double()).norm() / ref_f32.double().norm().clamp_min(1e-30))
            assert rel32 <= 1e-5, f"FP32 syrk_add_inplace rel_err={rel32:.2e} at dev={dev} D={D}"

            # Planted-fault RED control: corrupting a row must produce > 1e-2 relative error
            X_bad = X_bf16.clone()
            X_bad[0] = X_bad[0] * 10.0 + 5.0
            acc_bad = torch.zeros((D, D), dtype=torch.float32, device=dev)
            hout_fast.syrk_add_inplace(acc_bad, X_bad, "ieee")
            rel_bad = float((acc_bad.double() - ref_bf16_64.double()).norm() / ref_bf16_64.double().norm().clamp_min(1e-30))
            assert rel_bad > 1e-2, f"planted fault not detected: rel_bad={rel_bad:.2e}"


# ----------------------------------------------------------------------------------------------------
# 3. Bit-exact sequential top-K gather-sum forward & backward
# ----------------------------------------------------------------------------------------------------
def test_s7_gather_seq_sum_and_scatter_autograd_bit_exact():
    """gather_seq_sum and ScatterSeqSum match reference Python loop 0-bit identically in forward & backward."""
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    g = torch.Generator().manual_seed(777)
    T, K, D = 64, 8, 512
    for dev in devs:
        for dt in (torch.bfloat16, torch.float32):
            idx = torch.randint(0, 32, (T, K), generator=g, dtype=torch.int64).to(dev)
            flat = idx.reshape(-1)
            order = torch.argsort(flat, stable=True)
            tok = order // K
            inv = torch.argsort(order)
            pos = inv.view(T, K).gather(1, torch.argsort(idx, dim=1))
            y_data = torch.randn((T * K, D), generator=g, dtype=torch.float32).to(dev, dt)
            g_out = torch.randn((T, D), generator=g, dtype=torch.float32).to(dev, dt)

            # Reference forward + backward
            y_ref = y_data.clone().requires_grad_(True)
            out_ref = torch.zeros((T, D), dtype=dt, device=dev)
            for j in range(K):
                out_ref = out_ref + y_ref.index_select(0, pos[:, j])
            out_ref.backward(g_out)

            # Fast forward + backward
            y_fast = y_data.clone().requires_grad_(True)
            out_fast = hout_fast.ScatterSeqSum.apply(y_fast, pos, tok, dt)
            out_fast.backward(g_out)

            assert torch.equal(out_fast, out_ref), f"forward mismatch dev={dev} dt={dt}"
            assert torch.equal(y_fast.grad, y_ref.grad), f"backward mismatch dev={dev} dt={dt}"

            # Reverse gather_seq_sum (used in _GatherSeq.backward)
            rev_ref = y_data.index_select(0, pos[:, K - 1])
            for j in range(K - 2, -1, -1):
                rev_ref = rev_ref + y_data.index_select(0, pos[:, j])
            rev_fast = hout_fast.gather_seq_sum(y_data, pos, dt, reverse=True)
            assert torch.equal(rev_fast, rev_ref), f"reverse mismatch dev={dev} dt={dt}"

            # Planted-fault RED control: flipping slot order must NOT match forward bit-exact on bf16
            if dt == torch.bfloat16:
                pos_bad = pos.flip(1)
                out_bad = hout_fast.gather_seq_sum(y_data, pos_bad, dt, reverse=False)
                assert not torch.equal(out_bad, out_ref), "planted slot-order fault unexpectedly bit-equal"


# ----------------------------------------------------------------------------------------------------
# 4. Single-read SHA-verified load & async carry_out / prefetched carry_in parity
# ----------------------------------------------------------------------------------------------------
def test_s7_load_verified_torch_and_async_carry_parity(tmp_path: Path):
    """load_verified_torch verifies SHA-256 in one read (fails RED on 1-byte flip), and multi-chunk
    async carry_out + prefetched carry_in hout.build matches single-pass bit-identically."""
    p = tmp_path / "sample.pt"
    payload = {"dense": {"a": torch.arange(16, dtype=torch.float32)}}
    sha = atomic_hash_torch_save(payload, p)
    got = hout_fast.load_verified_torch(p, sha, "test", error_cls=hout.HoutError)
    assert torch.equal(got["dense"]["a"], payload["dense"]["a"])

    # Planted-fault RED control: 1-byte flip in file must raise HoutError
    raw = bytearray(p.read_bytes())
    raw[-1] ^= 0xFF
    p.write_bytes(bytes(raw))
    with pytest.raises(hout.HoutError, match="missing or altered"):
        hout_fast.load_verified_torch(p, sha, "test", error_cls=hout.HoutError)

    # Multi-layer, multi-chunk hout.build parity (exercises async carry_out + prefetched carry_in)
    g = torch.Generator().manual_seed(909)
    D, n_layers = 64, 3
    layers = [nn.Linear(D, D, bias=False).eval().requires_grad_(False) for _ in range(n_layers)]
    for lay in layers:
        lay.weight.data.copy_(torch.randn(D, D, generator=g) * 0.1)
    emb_w = torch.randn(32, D, generator=g) * 0.2
    head_w = torch.randn(32, D, generator=g) * 0.2
    ids = torch.randint(0, 32, (6, 8), generator=g, dtype=torch.int64)
    text_meta = {"text_id": "s7_carry", "ids_sha256": hout.ids_sha256(ids), "rows": 6}

    class _MultiLayerArch:
        model_type = "dummy"
        W = D
        dtype = torch.float32
        dev = torch.device("cpu")
        has_mtp = False
        no_grad_linears = ()
        ck = None
        st = type(
            "St", (),
            {
                "prefix": "model.layers.", "moe": False, "experts_module": "mlp.experts",
                "onesided": (), "shared_expert_inputs": (), "by_type": False,
                "code_file": "base.py", "arch": {"code_path": "base"},
                "linear_roles": {"proj": "attn"}, "linear_roles_by_type": {},
                "checkpoint_local": staticmethod(lambda n: n),
                "layer_prefix": staticmethod(lambda l: f"model.layers.{l}."),
                "linear_role": staticmethod(lambda _n, layer=None: "attn"),
            },
        )()

        def __init__(self):
            self.n_layers = n_layers
            self.D = D

        def identity(self):
            return {"model_type": "dummy", "n_layers": n_layers}

        def embed(self, x_ids):
            return F.embedding(x_ids, emb_w)

        def build_layer(self, l):
            m = nn.Module()
            m.proj = layers[l]
            return m

        def run_layer(self, lay, _l, x, _ids):
            return lay.proj(x)

        def final(self, x):
            return x

        def head_weight(self):
            return head_w

        def logits(self, x, W):
            return F.linear(x, W)

        def experts(self, _lay):
            return None

        def ple_cache(self, _seq, _ids):
            return contextlib.nullcontext()

    out_1p = hout.build(_MultiLayerArch(), ids, tmp_path / "out_1p", seed=0, text=text_meta, experts="off", sums="ieee", log=lambda *_: None)
    out_ch = hout.build(_MultiLayerArch(), ids, tmp_path / "out_ch", seed=0, text=text_meta, experts="off", sums="ieee", row_chunk=2, log=lambda *_: None)
    for l in range(n_layers):
        d1 = hout.unpack_hout_record(torch.load(out_1p / f"layer{l:03d}.pt", map_location="cpu", weights_only=True))
        d2 = hout.unpack_hout_record(torch.load(out_ch / f"layer{l:03d}.pt", map_location="cpu", weights_only=True))
        assert torch.equal(d1["dense"]["proj"], d2["dense"]["proj"]), f"layer {l} carry parity mismatch"


# ----------------------------------------------------------------------------------------------------
# 5. 0-bit exact GPU-cast layer staging (fast_build_layer) + cycle-breaking release_layer_mod
# ----------------------------------------------------------------------------------------------------
def test_s7_fast_build_layer_and_release_layer_mod_bit_exact():
    """fast_build_layer widens CPU BF16/FP16 tensors on GPU HBM bit-identically to CPU widening and respects offload."""
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    g = torch.Generator().manual_seed(42)

    for dev in devs:
        w_bf16 = torch.randn((64, 128), generator=g, dtype=torch.float32).to(torch.bfloat16)
        w_off = torch.randn((32, 64), generator=g, dtype=torch.float32).to(torch.bfloat16)
        raw = {"proj.weight": w_bf16, "experts.weight": w_off}
        seen_raw: dict[str, torch.Tensor] = {}

        class _FakeArch:
            dtype = torch.float32
            offload_experts = "auto"

            def _plan_layer_offload(self, _raw, _where):
                return ({"experts.weight"}, None)

            def read_layer(self, _l, _pool=None):
                return raw

            def build_layer(self, _l, r):
                seen_raw.clear()
                seen_raw.update(r)
                m = nn.Module()
                m.proj = nn.Linear(128, 64, bias=False)
                m.proj.weight.data = r["proj.weight"].to(device=dev, dtype=torch.float32)
                m.ex = nn.Module()
                m.ex.weight = nn.Parameter(r["experts.weight"].to(device="cpu", dtype=torch.float32), requires_grad=False)
                m.ex.forward = (lambda _s, x: x).__get__(m.ex)
                return m

            def experts(self, m):
                return m.ex

        arch = _FakeArch()
        mod_fast = sens_fast.fast_build_layer(arch, 0, raw, dev)
        ref_w = w_bf16.to(torch.float32).to(dev)
        assert torch.equal(mod_fast.proj.weight.data, ref_w), f"fast_build_layer bit mismatch on {dev}"
        if dev.type == "cuda":
            assert seen_raw["proj.weight"].is_cuda and seen_raw["proj.weight"].dtype == torch.float32
            # Offloaded tensor MUST remain on CPU (not over-staged onto GPU)
            assert seen_raw["experts.weight"].device.type == "cpu"

        # Cycle breaker removes bound forward from experts.__dict__
        assert "forward" in mod_fast.ex.__dict__
        sens_fast.release_layer_mod(arch, mod_fast)
        assert "forward" not in mod_fast.ex.__dict__

        # Planted-fault RED control: corrupting a single BF16 element must fail bit-equality
        w_bad = w_bf16.clone()
        w_bad[0, 0] = w_bad[0, 0] + torch.tensor(1.0, dtype=torch.bfloat16)
        mod_bad = sens_fast.fast_build_layer(arch, 0, {"proj.weight": w_bad, "experts.weight": w_off}, dev)
        assert not torch.equal(mod_bad.proj.weight.data, ref_w), "planted weight fault not detected"


# ----------------------------------------------------------------------------------------------------
# 6. VRAM-aware wave sizing + AsyncCleanWriter
# ----------------------------------------------------------------------------------------------------
def test_s7_vram_aware_wave_size_and_async_clean_writer(tmp_path: Path):
    """VRAM-aware resolve_stream_wave_size expands waves up to 12 when VRAM holds streams; AsyncCleanWriter preserves exact writes."""
    slot_1g = 1 << 30
    # Without VRAM cap, 64 GiB / 10 shards = 6.4 GiB -> wave size = 6
    w_ram = sens_io.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=64 << 30, slot_bytes=slot_1g,
        est_live_slots_per_stream=1, total_streams=20, has_history=False, num_shards=10,
    )
    assert w_ram == 6
    # With 22 GiB GPU VRAM stream cap, wave size expands to 12 (strictly <= DEFAULT_AUTO_STREAM_WAVE_MAX)
    w_vram = sens_io.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=64 << 30, slot_bytes=slot_1g,
        est_live_slots_per_stream=1, total_streams=20, has_history=False, num_shards=10,
        stream_vram_cap_bytes=22 << 30,
    )
    assert w_vram == 12

    # AsyncCleanWriter writes identical files and drains cleanly
    entries: dict = {}
    writer = sens_fast.AsyncCleanWriter(lambda fn, t: sens_io._write_clean_bin(tmp_path, fn, t), max_workers=2, max_in_flight=2)
    try:
        ts = [torch.randn((4, 8), dtype=torch.float32) for _ in range(5)]
        for i, t in enumerate(ts):
            writer.submit(str(i), f"h{i:03d}.bin", t, entries)
        writer.drain(entries)
    finally:
        writer.close()
    assert sorted(entries.keys()) == ["0", "1", "2", "3", "4"]
    for i, t in enumerate(ts):
        got = sens_io._read_raw_tensor_slice((tmp_path / f"h{i:03d}.bin", (4, 8), torch.float32, 32), 0, 4)
        assert torch.equal(got, t)

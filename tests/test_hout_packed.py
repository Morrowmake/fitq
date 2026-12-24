# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import numpy as np
import pytest
import torch

from fitq.convert import hout
from fitq.convert.hout_mxfp4 import PackedExperts, _pairs
from fitq.convert.shared_experts import PAGE_ALIGN, SharedExpertStore
from fitq.format.blockfp import BlockFPError
from fitq.format.blockfp_gpu import dequant_mxfp4


def _sources():
    d = np.arange(256, dtype=np.uint8).repeat(16).reshape(256, 16)
    s = np.arange(255, dtype=np.uint8).repeat(256).reshape(-1, 1)
    u = np.tile(d, (255, 1))
    u[_pairs(torch.device("cpu"))[1].flatten()] = 0
    return {k: [(a.T.copy().T, b.T.copy().T) for a, b in zip(u.reshape(-1, 32, 16), s.reshape(-1, 32, 1))]
            for k in ("w1", "w2", "w3")}


def test_all_pairs_and_cold_restart(tmp_path):
    src = _sources()
    count = len(src["w1"])
    store = SharedExpertStore(tmp_path, sig="test")
    def build():
        return PackedExperts(src, lazy=False, inter=32, hidden=32, count=count, store=store, tag="L000")
    ref = dequant_mxfp4(*map(np.stack, zip(*src["w1"])), device="cpu", dtype=torch.bfloat16)
    assert (ref.view(torch.int16) == -32768).any()
    sizes = []
    def upload(t, *args, **kw):
        sizes.append(t.nbytes)
        return hout.expert_to_device(t, *args, **kw)
    for _ in range(2):
        packed = build()
        build()
        for i in range(0, count, 101):
            gu, dn = packed.chunk(i, min(count, i+101), "cpu", upload)
            for t in (*gu.chunk(2, 1), dn):
                assert torch.equal(t.view(torch.int16), ref[i:i+101].view(torch.int16))
            assert gu.is_contiguous() and dn.is_contiguous()
        del packed
        with store.blob_path("L000_mx4").open("r+b") as f:
            f.seek(PAGE_ALIGN)
            last = f.read(1)[0]
            f.seek(PAGE_ALIGN)
            f.write(bytes([last ^ 1]))
        with pytest.raises(BlockFPError, match="checksum"):
            build()
        store.blob_path("L000_mx4").unlink()
    assert sum(sizes) == 2 * 3 * ref.numel() * 17 // 32


@pytest.mark.parametrize("scale,byte", [(253, 0x07), (254, 0x60), (255, 0)])
def test_corrupt_unused_expert(scale, byte):
    src = {k: [(np.zeros((32, 16), np.uint8), np.zeros((32, 1), np.uint8)) for _ in range(5)]
           for k in ("w1", "w2", "w3")}
    d, s = src["w3"][-1]
    d[-1, -1], s[-1, -1] = byte, scale
    with pytest.raises(BlockFPError):
        PackedExperts(src, lazy=False, inter=32, hidden=32, count=5)


def test_packed_adapter(tmp_path):
    from fitq.convert.families import load_arch
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir
    arch = load_arch(_make_synthetic_dsv41_dir(tmp_path / "model"), device="cpu", dtype=torch.bfloat16,
                     offload_experts="always", offload_expert_chunk=3)
    ref = arch.experts(arch.build_layer(0))
    arch._packed_hout = True
    ex = arch.experts(arch.build_layer(0))
    assert ex.gate_up_proj.is_meta and ex.down_proj.is_meta
    x = torch.randn(4, 64, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 2, requires_grad=True)
    idx = torch.tensor([[0, 3], [1, 0], [3, 1], [3, 0]])
    def run(module):
        y = hout._OffloadedGroupedExpertsFn.apply(x, idx, w, module, 3, True)
        return [t.contiguous().view(torch.uint8) for t in (y, *torch.autograd.grad(y.sum(), (x, w)))]
    assert all(torch.equal(a, b) for a, b in zip(run(ref), run(ex), strict=True))


def test_capture_result_mixed_cpu_and_device_finiteness():
    """Regression for FP64 fallback leaving one dense Gram on CPU while siblings stay on CUDA."""
    mod = torch.nn.Module()
    mod.a = torch.nn.Linear(4, 4, bias=False)
    mod.b = torch.nn.Linear(4, 4, bias=False)
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    cap = hout._Capture(None, mod, None, hout._Ieee(), dev, "layer 1", only_names={"a", "b"}, experts_hout=False)
    cap.dense["a"] = torch.eye(4, dtype=torch.float32, device="cpu")
    cap.dense["b"] = torch.eye(4, dtype=torch.float32, device=dev)
    res = cap.result()
    assert set(res["dense"]) == {"a", "b"}
    # Planted non-finite CPU Gram must still be caught loudly
    cap2 = hout._Capture(None, mod, None, hout._Ieee(), dev, "layer 1", only_names={"a", "b"}, experts_hout=False)
    bad = torch.eye(4, dtype=torch.float32, device="cpu")
    bad[0, 0] = float("nan")
    cap2.dense["a"] = bad
    cap2.dense["b"] = torch.eye(4, dtype=torch.float32, device=dev)
    with pytest.raises(hout.HoutError, match="non-finite dense statistic a"):
        cap2.result()

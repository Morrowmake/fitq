# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
from types import SimpleNamespace

import pytest
import torch


def test_probe_groups(monkeypatch):
    from fitq.budget.probe_replay import prepare_group
    from fitq.convert import hout
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Experts

    gen = torch.Generator().manual_seed(771)
    ex = DeepSeekV41Experts(SimpleNamespace(n_routed_experts=5, hidden_size=8, moe_intermediate_size=4,
                                            swiglu_limit=1.)).bfloat16().requires_grad_(False)
    for p in ex.parameters():
        p.normal_(generator=gen)
    x = torch.randn(7, 8, dtype=torch.bfloat16, generator=gen).requires_grad_()
    w = torch.randn(7, 2, generator=gen).requires_grad_()
    ids = torch.tensor([[0, 4], [1, 0], [4, 1], [1, 4], [0, 1], [0, 4], [4, 0]])
    probes = torch.randn(4, 7, 8, dtype=x.dtype, generator=gen)
    calls = []
    original = hout.expert_to_device

    def upload(*args, **kw):
        calls.append(args[0].shape)
        return original(*args, **kw)

    monkeypatch.setattr(hout, "expert_to_device", upload)

    def run(size, fault=False):
        r = hout._OffloadedGroupedExpertsFn.apply(x, ids, w, ex, 2, True)
        y = x + r * 3
        calls.clear()
        assert prepare_group(r, y, probes, available=0) == 1
        result = []
        for i, g in enumerate(probes):
            if i % size == 0:
                assert prepare_group(r, y, probes[i:i+size], available=1 << 40) == size
                if fault:
                    r.grad_fn.probe_inputs = r.grad_fn.probe_inputs[::-1]
            result.extend(torch.autograd.grad(y, (x, w), g, retain_graph=i < 3))
        assert len(calls) == 16 // size
        return [t.contiguous().view(torch.uint8) for t in result]

    ref = run(1)
    for size in (2, 4):
        assert len(ref) == 8 and all(torch.equal(a, b) for a, b in zip(ref, run(size), strict=True))
    with pytest.raises(RuntimeError, match="probe gradient"):
        run(4, fault=True)


@torch.no_grad()
def test_offloaded_row_windows(tmp_path, monkeypatch):
    from fitq.convert import hout, hout_rows
    from fitq.convert.families import load_arch
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    arch = load_arch(_make_synthetic_dsv41_dir(tmp_path / "rows"), device="cpu", dtype=torch.bfloat16,
                     offload_experts="always", offload_expert_chunk=2)
    ids = torch.arange(60).reshape(5, 12)
    inputs = [arch.embed(row[None]) for row in ids]
    uploads = []
    copy = hout.expert_to_device

    def record(w, *args, **kwargs):
        uploads.append(w.nbytes)
        return copy(w, *args, **kwargs)

    monkeypatch.setattr(hout, "expert_to_device", record)
    with arch.ple_cache(range(4), ids):
        for l in range(4):
            layer = arch.build_layer(l)
            hout._set_experts(arch, layer, "grouped_seq")
            ex = arch.experts(layer)
            ex._offload_experts = True
            ex._offload_expert_chunk = 2
            memory = (12 << 30, 16 << 30)
            assert hout_rows.window_size(arch, layer, 12, memory=(1, 16 << 30)) == 1
            assert hout_rows.window_size(arch, layer, 12, memory=memory) == 4
            hook = ex.register_forward_hook(lambda *args: None)
            assert hout_rows.window_size(arch, layer, 12, memory=memory) == 1
            hook.remove()
            uploads.clear()
            ref = [arch.run_layer(layer, l, x, row[None]) for x, row in zip(inputs, ids)]
            full = sum(uploads)
            uploads.clear()
            got, guards = [], []
            hout_rows.run_windowed(arch, layer, l, inputs, ids, 4, lambda i, out: got.append((i, out)),
                                   lambda: guards.append(True))
            assert 0 < sum(uploads) < full and len(guards) == len(got) == 5
            for i, (j, out) in enumerate(got):
                assert i == j and torch.isfinite(out).all()
                assert torch.equal(ref[i].view(torch.uint8), out.view(torch.uint8))
            assert not torch.equal(ref[1], got[0][1])
            inputs = ref

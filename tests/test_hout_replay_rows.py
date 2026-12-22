# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import pytest
import torch

from fitq.convert import hout, hout_rows
from fitq.convert.families import load_arch
from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir


def test_replay_capture_and_restart(tmp_path, monkeypatch):
    arch = load_arch(_make_synthetic_dsv41_dir(tmp_path / "rows", width=128), device="cpu", dtype=torch.bfloat16,
                     offload_experts="always", offload_expert_chunk=3)
    arch._packed_hout = True
    ids = torch.arange(60).reshape(5, 12)
    inputs = [arch.embed(row[None]) for row in ids]
    grads = [torch.randn_like(x) for x in inputs]
    prec = hout._Ieee()
    uploads = []
    copy = hout.expert_to_device
    def record(t, *a, **kw):
        uploads.append(t.nbytes)
        return copy(t, *a, **kw)
    monkeypatch.setattr(hout, "expert_to_device", record)

    def run(width, split=None, fault=False):
        uploads.clear()
        results, taps, saved = [], [], None
        for begin, end in ([(0, split), (split, 5)] if split else [(0, 5)]):
            layer = arch.build_layer(1)
            hout._set_experts(arch, layer, "grouped_seq")
            cap = hout._Capture(arch, layer, layer, prec, "cpu", "test", init=saved,
                                layer_idx=1, experts_mode="grouped_seq")
            def width_at(free):
                return hout_rows.window_size(arch, layer, 12, capture=cap, memory=(free, 16 << 30))
            assert width_at(1) == 1 and width_at(12 << 30) == 4
            hook = layer.ffn.register_forward_hook(lambda *a: None)
            assert width_at(12 << 30) == 1
            hook.remove()
            layer.register_buffer("stateful", torch.zeros(1))
            assert width_at(12 << 30) == 1
            del layer.stateful
            layer.engram.set_precomputed(torch.zeros(1))
            assert width_at(12 << 30) == 1
            layer.engram.set_precomputed(None)
            def back(i, rec):
                rec[1].backward(rec[2])
                taps.append((i+begin, len(cap.rec[i]), len(cap.dz[i])))
            def done(i, rec):
                cap.row_done(i)
                results.extend((rec[1].detach(), rec[0].grad))
            items = zip(inputs[begin:end], grads[begin:end])
            if width == 1:
                for i, (x, grad) in enumerate(items):
                    cap.set_row(i)
                    x = x.detach().requires_grad_()
                    rec = [x, arch.run_layer(layer, 1, x, ids[begin+i:begin+i+1]), grad]
                    back(i, rec)
                    done(i, rec)
            else:
                if fault:
                    monkeypatch.setattr(arch, "replay_hout_row", lambda *a: 1)
                hout_rows.run_replay(arch, layer, 1, items, ids[begin:end], width, cap, back, done, lambda: None)
            if end != 5:
                torch.save(cap.state(), tmp_path / "state")
                saved = torch.load(tmp_path / "state", weights_only=False)
        result = cap.result()
        assert result["dense"] and result["experts"]
        assert taps == [(i, 1, 1) for i in range(5)]
        for group in ("dense", "experts"):
            results.extend(v for _, v in sorted(result[group].items()) if torch.is_tensor(v))
        return [x.contiguous().reshape(-1).view(torch.uint8) for x in results], sum(uploads)

    try:
        with arch.ple_cache([1], ids):
            ref, full = run(1)
            for split in (None, 2):
                got, total = run(4, split)
                assert 0 < total < full
                assert all(torch.equal(a, b) for a, b in zip(ref, got, strict=True))
            with pytest.raises(RuntimeError, match="unused"):
                run(4, fault=True)
            assert hout_rows._prepared.get() is None
    finally:
        prec.restore()


def test_replay_build_resumes_interrupted_layer(tmp_path, monkeypatch):
    model = _make_synthetic_dsv41_dir(tmp_path / "model", width=128)
    ids = torch.arange(48).reshape(4, 12)
    text = dict(text_id="rows", ids_sha256=hout.ids_sha256(ids), rows=len(ids))
    def build(label, packed):
        arch = load_arch(model, device="cpu", dtype=torch.bfloat16,
                         offload_experts="always", offload_expert_chunk=3)
        arch.supports_packed_hout = packed
        hout.build(arch, ids, tmp_path / label, text=text, row_chunk=4, experts="grouped_seq", log=lambda _: None)

    build("reference", False)
    original = hout_rows.window_size
    monkeypatch.setattr(hout_rows, "window_size", lambda *a, **kw: original(*a, memory=(12 << 30, 16 << 30), **kw))
    visits = []
    replay = hout_rows.run_replay
    def interrupt(arch, layer, index, items, ids, size, capture, back, done, guard):
        visits.append(index)
        if len(visits) == 2:
            def stop(i, rec):
                done(i, rec)
                raise RuntimeError("injected after row")
            return replay(arch, layer, index, items, ids, size, capture, back, stop, guard)
        return replay(arch, layer, index, items, ids, size, capture, back, done, guard)
    monkeypatch.setattr(hout_rows, "run_replay", interrupt)
    with pytest.raises(RuntimeError, match="injected after row"):
        build("resumed", True)
    build("resumed", True)
    assert visits == [3, 2, 2, 1, 0]
    for i in range(4):
        path = f"layer{i:03d}.pt"
        ref, got = [torch.load(tmp_path / d / path, weights_only=False) for d in ("reference", "resumed")]
        for group in ("dense", "experts"):
            assert ref[group] and ref[group].keys() == got[group].keys()
            for key, v in ref[group].items():
                w = got[group][key]
                if torch.is_tensor(v):
                    assert v.dtype == w.dtype and v.shape == w.shape and v.numel()
                    assert torch.equal(v.contiguous().reshape(-1).view(torch.uint8),
                                       w.contiguous().reshape(-1).view(torch.uint8))
                else:
                    assert v == w

# SPDX-License-Identifier: Apache-2.0
"""Elementwise BF16 functions by table (fitq.convert.runtime.bf16_table): the same bits as the function for all
65,536 patterns, on the CPU through the PyTorch lookup and on a GPU through both lookups."""
from __future__ import annotations

import functools
import threading
import time

import pytest
import torch

from fitq.convert.families import nemochonk
from fitq.convert.runtime import bf16_table
from fitq.convert.runtime.bf16_table import Bf16Table, all_patterns, lookup_torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
FUNCTIONS = {
    "routed gate, clamp 16": functools.partial(nemochonk._routed_gate, clamp=16.0),
    "routed gate, clamp 3": functools.partial(nemochonk._routed_gate, clamp=3.0),
    "relu squared": lambda h: torch.relu(h).square(),
    "negated": lambda h: -h,
}
SHAPES = ((65536,), (16, 4096), (4, 8, 2048), (3, 5, 4369), (65535,), (1,))


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _inputs(device, shape) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    return all_patterns(device).roll(977)[:n].reshape(shape)


def test_patterns_cover_the_special_values():
    p = all_patterns("cpu")
    assert p.shape == (65536,) and _bits(p).unique().numel() == 65536
    assert int(p.isnan().sum()) == 2 * 127 and int(p.isinf().sum()) == 2
    assert _bits(p)[0x8000] == -32768 and p[0x8000] == 0 and torch.signbit(p[0x8000])
    assert int(((p != 0) & (p.abs().float() < 2.0 ** -126)).sum()) == 2 * 127


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_cpu_lookup_has_the_functions_bits(name):
    fn = FUNCTIONS[name]
    table = fn(all_patterns("cpu"))
    for shape in SHAPES:
        x = _inputs("cpu", shape)
        assert torch.equal(_bits(lookup_torch(x, table)), _bits(fn(x))), (name, shape)
    wrong = table.clone()
    wrong[0x3F80] = 5.0   # the entry of 1.0
    assert not torch.equal(_bits(lookup_torch(all_patterns("cpu"), wrong)), _bits(fn(all_patterns("cpu"))))


def test_inputs_without_a_table_go_through_the_function():
    calls = []

    def fn(h):
        calls.append(h.dtype)
        return torch.relu(h).square()

    gate = Bf16Table(fn)
    x = torch.randn(7, 5)
    for t in (x.bfloat16(), x, x.bfloat16().requires_grad_(True)):
        assert torch.equal(gate(t), torch.relu(t).square())
    assert len(calls) == 3 and not gate._tables   # the CPU never builds a table
    with pytest.raises(TypeError):
        Bf16Table(lambda h: h.float()).table(torch.device("cpu"))


def test_each_clamp_has_its_own_gate():
    a, b = (type("E", (), {"clamp": c, "_apply_gate": nemochonk._Experts._apply_gate})() for c in (16.0, 3.0))
    x = all_patterns("cpu")
    assert torch.equal(_bits(a._apply_gate(x)), _bits(nemochonk._routed_gate(x, 16.0)))
    assert torch.equal(_bits(b._apply_gate(x)), _bits(nemochonk._routed_gate(x, 3.0)))
    assert nemochonk._ROUTED_GATES[16.0] is not nemochonk._ROUTED_GATES[3.0]
    assert not torch.equal(_bits(a._apply_gate(x)), _bits(b._apply_gate(x)))


@gpu
@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_gpu_lookups_have_the_functions_bits(name):
    fn, dev = FUNCTIONS[name], torch.device("cuda", torch.cuda.current_device())
    gate = Bf16Table(fn)
    compared = 0
    for shape in SHAPES:
        x = _inputs(dev, shape)
        want = _bits(fn(x))
        assert torch.equal(_bits(gate(x)), want), (name, shape)
        assert torch.equal(_bits(lookup_torch(x, gate.table(dev))), want), (name, shape)
        if bf16_table._TRITON_OK:
            assert torch.equal(_bits(bf16_table.lookup_triton(x, gate.table(dev))), want), (name, shape)
        strided = _inputs(dev, (64, 512))[:, ::3]
        assert torch.equal(_bits(gate(strided)), _bits(fn(strided)))
        compared += x.numel()
    assert compared >= 65536 * 4 and list(gate._tables) == [dev]
    grad = _inputs(dev, (16, 16)).float().bfloat16().requires_grad_(True)
    assert gate(grad).requires_grad == fn(grad).requires_grad


def test_threads_that_miss_together_get_one_table():
    calls, started = [], threading.Barrier(2)

    def fn(x):
        calls.append(1)
        time.sleep(0.05)
        return x.float().relu().square().to(x.dtype)

    gate, got = Bf16Table(fn), []

    def miss():
        started.wait()
        got.append(gate.table("cpu"))

    threads = [threading.Thread(target=miss) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(calls) == 1 and got[0] is got[1] and got[0] is gate.table(torch.device("cpu"))


@gpu
@pytest.mark.parametrize("triton", [True, False])
def test_a_table_is_complete_before_another_stream_reads_it(triton, monkeypatch):
    if triton and not bf16_table._TRITON_OK:
        pytest.skip("Triton required")
    monkeypatch.setattr(bf16_table, "_TRITON_OK", triton)
    dev, building, errors, idle = torch.device("cuda:0"), threading.Event(), [], []

    def fn(p):
        if p.numel() == 65536 and not building.is_set():   # the table: queue a second of work ahead of it on this stream
            a = torch.randn(4096, 4096, device=p.device)
            for _ in range(200):
                a = (a @ a).clamp_(-1, 1)
            building.set()
        return _routed(p)

    def _routed(p):
        return nemochonk._routed_gate(p, 2.0)

    gate = Bf16Table(fn)

    def build():
        try:
            with torch.cuda.stream(torch.cuda.Stream(device=dev)):
                gate.table(dev)
                idle.append(torch.cuda.current_stream(dev).query())   # nothing pending on the building stream any more
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=build)
    t.start()
    assert building.wait(60)
    with torch.cuda.stream(torch.cuda.Stream(device=dev)):
        x = _inputs(dev, (255, 257))   # made on the stream that uses it
        got = gate(x)   # right away, on a different stream than the table's
        want = _routed(x)
        torch.cuda.current_stream(dev).synchronize()
    t.join()
    assert not errors and idle == [True] and torch.equal(_bits(got), _bits(want))

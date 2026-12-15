"""_plan_layer_offload counts the ExpertTap working set only when expert taps can exist.

The tap working-set term in the offload planner (12*min(E,64)*(D^2+2*I^2)+12*D^2; about
26.6 GiB on DeepSeek-V4.1-shaped dims D=5120/I=2304) exists to reserve ExpertTap capture
buffers (#16: offload must leave room for them). But a run that cannot allocate expert
taps -- hout with --experts off (Capture.ex=None), or a convert consuming a stats-free
prebuilt hout -- still paid the term and spuriously tripped [offload-experts] on an
empty card: need ~57 GiB > 54 usable at 64 GB free, against ~31 GiB without the phantom.

FamilyAdapter gains an opt-in signal, ``expert_taps_alloc: bool | None = None``:
None (unset) keeps today's conservative behavior byte-for-byte; False drops the tap
term, and only while ``--offload-tap-chunk`` is unset (the explicit flag always wins).
The runners set it from run truth -- hout / hout_run from ``a.experts != "off"``,
convert from the hout source's recorded ``arith.experts``. The term is kept whenever
taps can run (#16's reason for it stands).

Arms below drive ``_plan_layer_offload`` in-process on meta tensors at production
DSV41 dims: with taps off the term must drop out and the trigger must NOT fire; with
taps on (or the stock default) the conservative term is UNCHANGED and the trigger
fires. Needs torch (meta device), like the rest of the suite.
"""
import re
import types

import pytest

GIB = 1 << 30
E, D, I = 424, 5120, 2304

from fitq.convert.families import base as fbase
from fitq.convert.families._common import DEFAULT_OFFLOAD_HEADROOM_BYTES, DEFAULT_OFFLOAD_TAP_CHUNK

_Base = None
for _n in dir(fbase):
    _obj = getattr(fbase, _n)
    if isinstance(_obj, type) and _obj.__module__ == fbase.__name__ and hasattr(_obj, "_plan_layer_offload"):
        _Base = _obj
        break
if _Base is None:  # pragma: no cover - structural guard
    raise RuntimeError("no family base class with _plan_layer_offload found")

_Arch = type("ProbeArch", (_Base,), {})
if hasattr(_Arch, "__abstractmethods__"):
    _Arch.__abstractmethods__ = frozenset()

_TAP_FORMULA = 12 * min(E, DEFAULT_OFFLOAD_TAP_CHUNK) * (D * D + 2 * I * I) + 12 * D * D
_REASON = re.compile(
    r"experts\+dense\+tap ([\d.]+) GiB \(experts ([\d.]+) \+ dense ([\d.]+) \+ tap\[(\d+)\] ([\d.]+)\)"
)
_EXPERT_KEYS = {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}


def _probe(taps_alloc, tap_chunk, torch):
    arch = object.__new__(_Arch)
    arch.dev, arch.dtype, arch.moe = "cpu", torch.bfloat16, True
    arch.st = types.SimpleNamespace(arch={"experts": {"module": "mlp.experts"}})
    arch._offload_free_vram_override = 64 * GIB  # empty card
    arch.offload_tap_chunk = tap_chunk
    arch.expert_taps_alloc = taps_alloc
    cap = []
    arch.offload_log = cap.append  # truthy -> the planner appends the reason line instead of printing
    meta = lambda *s: torch.empty(s, dtype=torch.bfloat16, device="meta")
    raw = {
        "mlp.experts.gate_up_proj": meta(E, 2 * I, D),
        "mlp.experts.down_proj": meta(E, D, I),  # fitq down layout is [E, D, I]
        "mlp.dense.weight": meta(int(2.5 * GIB // 2)),
    }
    ex, chunk = arch._plan_layer_offload(raw, "layer 3")
    logs = [m for m in cap if "[offload-experts]" in m]
    if logs:
        m = _REASON.search(logs[0])
        assert m is not None, f"unparsable reason line: {logs[0][:160]!r}"
        need, tap_gib = float(m.group(1)), float(m.group(5))
        return ex, chunk, need, tap_gib
    return ex, chunk, None, None


@pytest.mark.parametrize(
    "taps_alloc,tap_chunk,want_trigger,want_tap",
    [
        (None, None, True, _TAP_FORMULA),   # stock default: conservative term unchanged
        (False, None, False, 0),            # taps off: term drops out, no trigger (the fix)
        (True, None, True, _TAP_FORMULA),   # taps on: term kept
        (None, 0, False, 0),                # explicit --offload-tap-chunk 0 still wins
        (False, 8, False, None),            # explicit chunk wins over the False flag
    ],
)
def test_offload_tap_conditional(taps_alloc, tap_chunk, want_trigger, want_tap):
    import torch

    ex, chunk, need, tap_gib = _probe(taps_alloc, tap_chunk, torch)
    if want_trigger:
        assert tap_gib is not None, "expected an [offload-experts] trigger with a reason line"
        assert abs(tap_gib - want_tap / GIB) < 0.01
        assert abs(need - (E * 3 * I * D * 2 + int(2.5 * GIB) + want_tap) / GIB) < 0.02
        assert ex == _EXPERT_KEYS
        assert chunk is not None, "triggered offload must come with a chunk size"
    else:
        assert ex == set()
        if tap_chunk is None and taps_alloc is False:
            assert chunk is None, "no-trigger with taps off must not configure offload"

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Behavioral & call-site tests for ``expert_to_device`` routed-expert upload normalization.

Under ``--expert-source mmap``, checkpoints with transposed BF16 routed experts supply strided
read-only views of checkpoint pages. Strides survive list-indexed staging and ``.to(device)``,
so every GEMM-facing routed-expert upload (including all 3 ``hout.py`` sites, ``families/_common.py``,
``capture.py``, and ``layer.py``) must pass through ``expert_to_device`` to pin a contiguous
layout identical to the ``copy`` path.
"""
from __future__ import annotations

import types
from pathlib import Path

import torch
import torch.nn as nn

import fitq
from fitq.convert import expert_upload
from fitq.convert.families._common import dispatch_grouped_experts
from fitq.convert.hout import _ExpertStats, _offloaded_grouped_fwd_core


def _src(rel: str) -> str:
    return (Path(fitq.__file__).parent / "convert" / rel).read_text(encoding="utf-8")


def test_helper_layout_and_values():
    t = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    v = t.transpose(-2, -1)
    assert not v.is_contiguous()
    w = v[[0, 1]]
    assert not w.is_contiguous()
    out = expert_upload.expert_to_device(w, "cpu")
    assert out.is_contiguous()
    assert torch.equal(out, w)
    cont = w.contiguous()
    assert expert_upload.expert_to_device(cont, "cpu") is cont
    up = expert_upload.expert_to_device(w, "cpu", dtype=torch.float64)
    assert up.dtype == torch.float64 and up.is_contiguous() and torch.equal(up, w.to(torch.float64))
    if torch.cuda.is_available():
        gpu_out = expert_upload.expert_to_device(w, "cuda", non_blocking=True)
        assert gpu_out.is_cuda and gpu_out.is_contiguous()
        assert torch.equal(gpu_out.cpu(), w)


def test_upload_call_sites_use_the_helper():
    cap = _src("capture.py")
    assert "self._gu_sub = expert_to_device(_slice_experts(ex.gate_up_proj, self.ids), dev, non_blocking=True)" in cap
    assert "gu = F.linear(x, expert_to_device(w, x.device))" in cap
    assert "gu = F.linear(x, w)" not in cap
    assert cap.count("gu_c = expert_to_device(_slice_experts(self.ex.gate_up_proj, self.ids[j0:j1]), self.dev, non_blocking=True)") == 2
    assert "self.ex.gate_up_proj[self.ids[j0:j1]].to(" not in cap

    common = _src("families/_common.py")
    assert common.count("expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)") == 7
    assert common.count("expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)") == 7
    assert "ex.gate_up_proj[c0:c1].to(dev" not in common
    assert "ex.down_proj[c0:c1].to(dev" not in common
    assert "F.linear(hidden_states[t], expert_to_device(ex.gate_up_proj[e], hidden_states.device))" in common
    assert "F.linear(h, expert_to_device(ex.down_proj[e], h.device))" in common

    # Audit Trap #2: all 3 offloaded upload sites in hout.py MUST go through expert_to_device
    hout_src = _src("hout.py")
    assert hout_src.count("gu_c, dn_c = _expert_chunk(ex, c0, c1, dev)") == 2
    assert "gu, dn = _expert_chunk(ex, a, b, r.x.device)" in _src("hout_rows.py")
    assert hout_src.count("expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)") == 1
    assert hout_src.count("expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)") == 1
    assert "ex.gate_up_proj[c0:c1].to(dev" not in hout_src
    assert "ex.down_proj[c0:c1].to(dev" not in hout_src

    layer = _src("layer.py")
    post_fast = _src("expert_post_fast.py")
    assert "Ws.append(expert_to_device(src, dev, torch.float32))" in post_fast
    assert "ex.down_proj[e].to(" not in layer and "ex.down_proj[e].to(" not in post_fast
    assert "ex.gate_up_proj[e].to(" not in layer and "ex.gate_up_proj[e].to(" not in post_fast


def test_shared_hout_upload_is_not_guarded():
    layer = _src("layer.py")
    assert "Ho_shared_dev = shared_down_hout.to(dev) if use_shared_down else None" in layer


def test_transposed_mmap_view_matches_contiguous_copy_in_dispatch_and_hout():
    """Bit-exact output parity between strided transposed CPU views and contiguous copies in dispatch & hout."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(123)
    E, D, I = 4, 128, 128
    # Checkpoint layout is transposed [E, D, 2I] / [E, I, D]
    gu_raw = torch.randn(E, D, 2 * I, generator=g, dtype=torch.bfloat16)
    dn_raw = torch.randn(E, I, D, generator=g, dtype=torch.bfloat16)

    gu_view = gu_raw.transpose(-2, -1)
    dn_view = dn_raw.transpose(-2, -1)
    assert not gu_view.is_contiguous() and not dn_view.is_contiguous()

    gu_copy = gu_view.contiguous()
    dn_copy = dn_view.contiguous()

    def _make_ex(gu, dn):
        ex = types.SimpleNamespace(
            num_experts=E,
            gate_up_proj=gu,
            down_proj=dn,
            act_fn=nn.SiLU(),
            _experts_gated=True,
            _offload_experts=True,
            _offload_expert_chunk=2,
        )
        return ex

    ex_view = _make_ex(gu_view, dn_view)
    ex_copy = _make_ex(gu_copy, dn_copy)

    x = torch.randn(16, D, generator=g, dtype=torch.bfloat16).to(dev)
    idx = torch.randint(0, E, (16, 2), generator=g).to(dev)
    wts = torch.softmax(torch.randn(16, 2, generator=g, dtype=torch.float32), dim=-1).to(dev, torch.bfloat16)

    y_view = dispatch_grouped_experts(ex_view, x, idx, wts)
    y_copy = dispatch_grouped_experts(ex_copy, x, idx, wts)
    assert torch.equal(y_view, y_copy)

    # hout _ExpertStats.add parity on strided transposed views vs contiguous copies
    dz = torch.randn(16, D, generator=g, dtype=torch.bfloat16).to(dev)
    st_view = _ExpertStats(ex_view, dev)
    st_copy = _ExpertStats(ex_copy, dev)
    st_view.add(ex_view, x, idx, wts, dz)
    st_copy.add(ex_copy, x, idx, wts, dz)
    rv, rc = st_view.result(), st_copy.result()
    for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
        assert torch.equal(rv[k], rc[k]), f"hout _ExpertStats mismatch on {k}"

    if torch.cuda.is_available():
        og_v, _, _, _ = _offloaded_grouped_fwd_core(x, idx, wts, ex_view, 2, seq=False)
        og_c, _, _, _ = _offloaded_grouped_fwd_core(x, idx, wts, ex_copy, 2, seq=False)
        assert torch.equal(og_v, og_c)

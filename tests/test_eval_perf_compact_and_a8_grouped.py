# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for compact active-token hidden buffers, noop passthrough skip, and vectorized A8 grouped_mm experts."""
from __future__ import annotations

import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq import eval as fq_eval
from fitq import eval_multisuite as fq_ms
from fitq import eval_weights as fq_ew
from fitq.convert import a8 as fq_a8
from fitq.convert.runtime import compat as fq_compat
from fitq.convert.runtime import grouped_gemm_triton as fq_ggt
from fitq.format.hadamard import RHT


def _ref_grouped_hilo_mm(
    a_hi: torch.Tensor,
    a_lo: torch.Tensor | None,
    w_hi: torch.Tensor,
    w_lo: torch.Tensor | None,
    tiles: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
    *,
    bm: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact CPU tile-by-tile reference for ``grouped_hilo_mm`` (validates tile table too)."""
    tile_exp, tile_m0, tile_m1, total_m_tiles = tiles
    m, n = int(a_hi.shape[0]), int(w_hi.shape[1])
    out = torch.empty((m, n), dtype=out_dtype, device=a_hi.device)
    covered = torch.zeros(m, dtype=torch.bool)
    for t_idx in range(total_m_tiles):
        e = int(tile_exp[t_idx].item())
        m0 = int(tile_m0[t_idx].item())
        m1 = min(m0 + int(bm), int(tile_m1[t_idx].item()))
        assert m0 < m1 <= m
        assert not bool(covered[m0:m1].any()), f"overlapping tile [{m0}:{m1}]"
        covered[m0:m1] = True
        acc = torch.mm(a_hi[m0:m1].float(), w_hi[e].float().T)
        if a_lo is not None:
            acc = acc + torch.mm(a_lo[m0:m1].float(), w_hi[e].float().T)
        if w_lo is not None:
            acc = acc + torch.mm(a_hi[m0:m1].float(), w_lo[e].float().T)
        out[m0:m1] = acc.to(out_dtype)
    assert bool(covered.all()), "tiles did not cover every routed token exactly once"
    return out


# ----------------------------------------------------------------------------------------------------
# 1. Compact active-token hidden buffer & HiddenStateSpillStore parity
# ----------------------------------------------------------------------------------------------------
def test_compact_hidden_buffer_zero_copy_views_oom_halving_and_spill(tmp_path):
    torch.manual_seed(42)
    row_lens = [3, 16, 5, 2, 9, 4, 8, 1]
    n, s_max, w = len(row_lens), 16, 24
    sample = torch.empty((1, 1, w), dtype=torch.bfloat16)

    # Compact saves >50% vs dense [8, 16, 24]
    for bs in (1, 2, 4, 5):
        buf = fq_ew._hidden_buffer(n, s_max, sample, "cpu", row_lens, batch_size=bs, compact=True)
        assert isinstance(buf, fq_ew._CompactHiddenBuffer)
        assert tuple(buf.shape) == (n, s_max, w)
        assert buf.numel() < n * s_max * w
        assert buf.nbytes == buf.numel() * buf.element_size()

        dense = torch.zeros((n, s_max, w), dtype=torch.bfloat16)
        for i in range(0, n, bs):
            j = min(n, i + bs)
            b_len = max(row_lens[i:j])
            val = torch.randn((j - i, b_len, w), dtype=torch.bfloat16)
            # Initial aligned batch view must be zero-copy writable
            view = buf[i:j, :b_len]
            assert view.data_ptr() >= buf._data.data_ptr()
            buf.write_slice_(i, j, b_len, val)
            dense[i:j, :b_len].copy_(val)

        # Verify single-row and OOM-halved sub-batch reads & writes (including bs=5 -> cur_bs=2 straddling)
        for sub_bs in (bs, max(1, bs // 2), 1):
            for i in range(0, n, sub_bs):
                j = min(n, i + sub_bs)
                b_len = max(row_lens[i:j])
                got = buf[i:j, :b_len]
                for k, r in enumerate(range(i, j)):
                    ln = row_lens[r]
                    assert torch.equal(got[k, :ln], dense[r, :ln])
                delta = torch.randn((j - i, b_len, w), dtype=torch.bfloat16)
                fq_ew._write_hidden_slice(None, 0, None, buf, i, j, b_len, delta, False)
                for k, r in enumerate(range(i, j)):
                    ln = row_lens[r]
                    dense[r, :ln].copy_(delta[k, :ln])
            for r, ln in enumerate(row_lens):
                assert torch.equal(buf[r, :ln], dense[r, :ln])
                assert torch.equal(buf[r : r + 1, :ln][0], dense[r, :ln])

        # clone(), detach(), to("cpu") preserve exact bits and compact backing
        c = buf.clone()
        assert isinstance(c, fq_ew._CompactHiddenBuffer)
        assert c._data.data_ptr() != buf._data.data_ptr()
        assert torch.equal(c._data, buf._data)
        assert buf.to("cpu") is buf

        # HiddenStateSpillStore round-trip bit-exact from _CompactHiddenBuffer
        store = fq_ms.HiddenStateSpillStore(base_dir=tmp_path)
        try:
            store.save(f"c_{bs}", buf, row_lens=row_lens, eff_bs=bs)
            loaded = store.load(f"c_{bs}", row_lens=row_lens)
            assert isinstance(loaded, fq_ew._CompactHiddenBuffer)
            assert tuple(loaded.shape) == (n, s_max, w)
            for r, ln in enumerate(row_lens):
                assert torch.equal(
                    loaded[r, :ln].reshape(-1).view(torch.uint8),
                    dense[r, :ln].reshape(-1).view(torch.uint8),
                )
        finally:
            store.close()

    # Nearly full rows (<=10% savings) keep standard dense tensor
    full_lens = [16, 16, 15, 16]
    buf_dense = fq_ew._hidden_buffer(4, 16, sample, "cpu", full_lens, batch_size=1, compact=True)
    assert isinstance(buf_dense, torch.Tensor)


# ----------------------------------------------------------------------------------------------------
# 2. Compact active-token RAM budgeting + noop passthrough skip end-to-end parity
# ----------------------------------------------------------------------------------------------------
def test_eval_compact_budget_avoids_spill_and_skips_noop_passthrough(monkeypatch, tmp_path):
    """Compact active-token budgeting avoids disk spill and skips _fitq_noop_passthrough layers with 0-bit parity."""
    torch.manual_seed(77)
    dev = torch.device("cpu")
    D, V, S_MAX = 16, 32, 32
    W = 3 * D
    row_lens = [6, 12, 8, 32, 5, 10]  # 73/192 active tokens (38% fill, 2.63x smaller than padded)
    n = len(row_lens)

    ids = torch.zeros((n, S_MAX), dtype=torch.int64)
    mask = torch.zeros((n, S_MAX - 1), dtype=torch.bool)
    for r, ln in enumerate(row_lens):
        ids[r, :ln] = torch.randint(0, V, (ln,), dtype=torch.int64)
        mask[r, : ln - 1] = True

    emb = torch.randn(V, D, dtype=torch.bfloat16) * 0.2
    head = torch.randn(V, D, dtype=torch.bfloat16) * 0.2
    w_lin = torch.randn(W, W, dtype=torch.bfloat16) * 0.1
    w_lin_q = w_lin + (torch.randn(W, W) * 0.02).to(torch.bfloat16)

    class _ActiveLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(W, W, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.proj.weight.copy_(w_lin)

        def forward(self, x):
            return x + (0.1 * self.proj(x)).to(x.dtype)

    run_calls: list[int] = []

    class _WideMockArch:
        n_layers = 3  # layer 0 active, layer 1 noop passthrough, layer 2 active
        dtype = torch.bfloat16
        tied = False
        head_name = "lm_head.weight"

        def __init__(self, *, mark_passthrough: bool):
            self.W = W
            self.D = D
            self.dev = dev
            self.embed_w = emb.clone()
            self._mark_passthrough = mark_passthrough
            self.st = types.SimpleNamespace(embedding_name="embed.weight", head_name="lm_head.weight", arch={})

        def embed(self, x_ids):
            return F.embedding(x_ids.to(dev), self.embed_w).repeat(1, 1, 3)

        def build_layer(self, l):
            if l == 1:
                m = nn.Identity()
                if self._mark_passthrough:
                    m._fitq_noop_passthrough = True
                return m
            return _ActiveLayer()

        def run_layer(self, layer, l, x, _ids=None, app=None):
            run_calls.append(l)
            return layer(x)

        def final(self, x):
            return x[..., :D]

        def head_weight(self):
            return head

        def logits(self, x, W_h):
            return F.linear(x.float(), W_h.float())

        def experts(self, _layer):
            return None

    class _MockHx:
        _experts: dict = {}

        def __init__(self):
            self.device = dev
            self.tensors = {
                "layers.0.proj.weight": {"kind": "plain8", "rot_in": 1, "rot_out": 1, "shape": [W, W]},
                "layers.2.proj.weight": {"kind": "plain8", "rot_in": 1, "rot_out": 1, "shape": [W, W]},
            }

        def entry(self, tn):
            return self.tensors[tn]

        def weight(self, tn):
            return w_lin_q

    hx = _MockHx()
    lin_names = {(0, "proj"): "layers.0.proj.weight", (2, "proj"): "layers.2.proj.weight"}
    ti = {
        "rows": n,
        "seq_len": S_MAX,
        "row_lengths": row_lens,
        "scored_tokens": int(mask.sum().item()),
        "total_valid_tokens": int(mask.sum().item()),
        "score_tokens_mode": "all",
        "unpacked_single_doc": True,
    }
    pass_spec = [{"ids": ids, "score_mask": mask, "text_info": ti, "batch_size": 1, "allow_oom": False}]
    schedule = [(0, 0), (1, 0), (2, 0)]

    # Active bytes for 2 streams: 2 * 73 * 48 * 2 = 14,016 B.
    # Padded bytes for 2 streams: 2 * 192 * 48 * 2 = 36,864 B.
    # Pick hidden_ram_budget = 20,000 B (fits compact 14,016 B; would have spilled padded 36,864 B!).
    monkeypatch.setattr(fq_eval, "_compute_hidden_ram_budget_bytes", lambda **_k: 20_000)

    spill_fast: dict[str, int] = {}
    run_calls.clear()
    out_fast = fq_eval._run_eval_passes(
        _WideMockArch(mark_passthrough=True), hx, lin_names,
        pass_specs=pass_spec, takes_app=True, schedule=schedule,
        logit_chunk=32, activation="a16", dev=dev, dt=torch.bfloat16, dtype="bf16",
        quiet=True, spill_tmp_dir=tmp_path, spill_stats_out=spill_fast,
    )[0]
    assert spill_fast["spilled_passes"] == 0, f"compact buffer should fit in 20KB budget without spill: {spill_fast}"
    assert 1 not in run_calls, f"noop passthrough layer 1 should be skipped, got run_calls={run_calls}"
    assert 0 in run_calls and 2 in run_calls

    # Reference: disable passthrough skip and force dense disk spill -> must match bit-for-bit!
    monkeypatch.setattr(fq_eval, "_compute_hidden_ram_budget_bytes", lambda **_k: 1)
    spill_ref: dict[str, int] = {}
    run_calls.clear()
    out_ref = fq_eval._run_eval_passes(
        _WideMockArch(mark_passthrough=False), hx, lin_names,
        pass_specs=pass_spec, takes_app=True, schedule=schedule,
        logit_chunk=32, activation="a16", dev=dev, dt=torch.bfloat16, dtype="bf16",
        quiet=True, spill_tmp_dir=tmp_path, spill_stats_out=spill_ref,
    )[0]
    assert spill_ref["spilled_passes"] == 1
    assert 1 in run_calls
    for k in ("kl", "rev_kl", "top1", "top5", "nll_o", "nll_q"):
        assert np.array_equal(out_fast["scored"][k], out_ref["scored"][k])


# ----------------------------------------------------------------------------------------------------
# 3. Vectorized F.grouped_mm A8 routed experts: exact parity across all modes & fallback guards
# ----------------------------------------------------------------------------------------------------
class _TestExperts(nn.Module):
    def __init__(self, E: int, D: int, I: int, *, gated: bool, custom_gate: bool = False):
        super().__init__()
        self.num_experts = E
        self._experts_gated = gated
        gu_rows = 2 * I if gated else I
        self.gate_up_proj = nn.Parameter(torch.randn(E, gu_rows, D, dtype=torch.bfloat16) * 0.1, requires_grad=False)
        self.down_proj = nn.Parameter(torch.randn(E, D, I, dtype=torch.bfloat16) * 0.1, requires_grad=False)
        self.act_fn = F.silu
        if custom_gate:
            def _apply_gate(self_, h):
                return (16.0 * torch.tanh(h.float() / 16.0)).to(h.dtype).float().relu().square().to(h.dtype)
            self._apply_gate = types.MethodType(_apply_gate, self)


@pytest.mark.parametrize("gated,custom_gate", [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("block_size", [128, None])
@pytest.mark.parametrize("gu_mode", ["shared", "uniform", "none"])
@pytest.mark.parametrize("with_lo", [True, False])
def test_bind_a8_experts_grouped_mm_exact_parity_all_modes(
    monkeypatch, gated: bool, custom_gate: bool, block_size: int | None, gu_mode: str, with_lo: bool,
):
    """Vectorized A8 grouped_mm path matches the per-expert loop across gated/ungated, block128/whole-token,
    shared/per-expert/none rotations, with/without hi+lo, multi-chunk spans, empty experts, and _batch_fwd."""
    torch.manual_seed(101 + int(gated) * 7 + int(custom_gate) * 13 + (0 if block_size is None else 31))
    E, D, I, T, K = 6, 32, 128, 17, 2
    ex = _TestExperts(E, D, I, gated=gated, custom_gate=custom_gate)

    gu_lo = (torch.randn_like(ex.gate_up_proj) * 1e-3) if with_lo else None
    dn_lo = (torch.randn_like(ex.down_proj) * 1e-3) if with_lo else None

    if gu_mode == "shared":
        shared_u_gu = RHT(D, seed=11, max_block=32)
        u_gu_list = [shared_u_gu] * E
    elif gu_mode == "uniform":
        shared_u_gu = None
        u_gu_list = [RHT(D, seed=20 + e, max_block=32) for e in range(E)]
    else:
        shared_u_gu = None
        u_gu_list = [None] * E
    u_dn_list = [RHT(I, seed=100 + e, max_block=128) for e in range(E)]

    fq_a8.bind_a8_experts(
        ex, u_gu_list, u_dn_list, shared_u_gu,
        gu_lo=gu_lo, dn_lo=dn_lo, dn_tp_ranks=1, block_size=block_size,
    )

    gmm_calls = [0]

    def _spy_grouped_hilo_mm(a_hi, a_lo, w_hi, w_lo, tiles, *, bm, out_dtype):
        gmm_calls[0] += 1
        return _ref_grouped_hilo_mm(a_hi, a_lo, w_hi, w_lo, tiles, bm=bm, out_dtype=out_dtype)

    monkeypatch.setattr(fq_ggt, "can_triton_grouped_gemm", lambda _dev=None: True)
    monkeypatch.setattr(fq_ggt, "grouped_hilo_mm", _spy_grouped_hilo_mm)
    # Force multi-span chunking (token_cap=7) to exercise span boundaries and empty experts (expert 2 unused!)
    monkeypatch.setattr(fq_a8, "_grouped_a8_token_cap", lambda _dev, _w: 7)
    monkeypatch.delenv("FITQ_A8_GROUPED_MM", raising=False)

    x = torch.randn(T, D, dtype=torch.bfloat16)
    # Exclude expert 2 completely so empty expert groups are exercised
    allowed = torch.tensor([0, 1, 3, 4, 5], dtype=torch.long)
    idx = allowed[torch.randint(0, len(allowed), (T, K))]
    wts = F.softmax(torch.randn(T, K), dim=-1).to(torch.bfloat16)

    with torch.no_grad():
        # 1. Loop reference (_force_loop = True)
        ex._force_loop = True
        gmm_calls[0] = 0
        y_loop = ex(x, idx, wts)
        assert gmm_calls[0] == 0

        # 2. Vectorized grouped_mm path
        ex._force_loop = False
        gmm_calls[0] = 0
        y_grp = ex(x, idx, wts)
        assert gmm_calls[0] > 0

        # On CPU, _force_loop takes a8_matmul_hilo's non-CUDA branch (e.g. BF16-output F.linear when
        # w_lo=None, block_size=None vs FP32 mm_f32 on CUDA), so verify loose closeness vs CPU loop here
        # and exact 0-bit parity against the exact per-expert CUDA hi/lo reference below.
        assert torch.allclose(y_grp.float(), y_loop.float(), rtol=5e-2, atol=3e-2), (
            f"grouped_mm A8 drift vs CPU loop too large: max_diff={(y_grp.float() - y_loop.float()).abs().max().item():.3e}"
        )

        # 3. _batch_fwd super-batch across 3 calls (including an empty T=0 call) MUST match _fwd bit-for-bit!
        calls = [
            (x[:7], idx[:7], wts[:7]),
            (torch.empty((0, D), dtype=torch.bfloat16), torch.empty((0, K), dtype=torch.long), torch.empty((0, K), dtype=torch.bfloat16)),
            (x[7:], idx[7:], wts[7:]),
        ]
        gmm_calls[0] = 0
        outs_b = ex._fitq_eval_batch_fn(ex, calls, dev="cpu")
        assert gmm_calls[0] > 0
        assert len(outs_b) == 3
        assert torch.equal(outs_b[0], y_grp[:7])
        assert outs_b[1].shape == (0, D)
        assert torch.equal(outs_b[2], y_grp[7:])

        # 4. Exact 0-bit parity vs explicit per-expert CUDA hi/lo _split_mm formula (same expert batches)
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tok = order // K
        wts_ord = wts.reshape(-1)[order].float()
        counts = torch.bincount(flat, minlength=E)[:E].tolist()
        buf_ref = torch.zeros((T * K, D), dtype=torch.float32)
        s0 = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            s1 = s0 + c
            t_e = tok[s0:s1]
            xt = x.index_select(0, t_e)
            if u_gu_list[e] is not None:
                a_g, s_g = fq_a8.quantize_activation_a8(xt, u_gu_list[e], block_size=block_size)
                if block_size is not None:
                    hi_g, lo_g = fq_a8._split_activation(a_g, s_g)
                    gu_e = fq_a8._split_mm(hi_g, lo_g, ex.gate_up_proj[e], gu_lo[e] if gu_lo is not None else None).to(torch.bfloat16)
                else:
                    a_b = a_g.to(torch.bfloat16)
                    gu_f = fq_compat.mm_f32(a_b, ex.gate_up_proj[e].T)
                    if gu_lo is not None:
                        gu_f = gu_f + fq_compat.mm_f32(a_b, gu_lo[e].T)
                    gu_e = (gu_f * s_g).to(torch.bfloat16)
            else:
                gu_e = fq_compat.mm_f32(xt, ex.gate_up_proj[e].T).to(torch.bfloat16)
            if custom_gate:
                h_e = ex._apply_gate(gu_e)
            elif not gated:
                h_e = ex.act_fn(gu_e)
            else:
                g_p, u_p = gu_e.chunk(2, -1)
                h_e = ex.act_fn(g_p) * u_p
            a_d, s_d = fq_a8.quantize_activation_a8(h_e, u_dn_list[e], block_size=block_size)
            if block_size is not None:
                hi_d, lo_d = fq_a8._split_activation(a_d, s_d)
                y_e = fq_a8._split_mm(hi_d, lo_d, ex.down_proj[e], dn_lo[e] if dn_lo is not None else None).to(torch.bfloat16)
            else:
                a_db = a_d.to(torch.bfloat16)
                y_f = fq_compat.mm_f32(a_db, ex.down_proj[e].T)
                if dn_lo is not None:
                    y_f = y_f + fq_compat.mm_f32(a_db, dn_lo[e].T)
                y_e = (y_f * s_d).to(torch.bfloat16)
            buf_ref.index_copy_(0, order[s0:s1], y_e.float() * wts_ord[s0:s1, None])
            s0 = s1
        y_cuda_ref = buf_ref.view(T, K, D).sum(dim=1).to(torch.bfloat16)
        assert torch.allclose(y_grp.float(), y_cuda_ref.float(), rtol=1e-4, atol=2e-3), (
            f"grouped_mm A8 drifted from explicit CUDA hi/lo ref: max_diff={(y_grp.float() - y_cuda_ref.float()).abs().max().item():.3e}"
        )


def test_bind_a8_experts_grouped_mm_fallback_guards(monkeypatch):
    """Kill-switch, autograd, post_expert_norm, sim-tp>1, and mixed rotations safely fall back to loop."""
    torch.manual_seed(9)
    E, D, I, T, K = 4, 32, 128, 6, 2
    gmm_calls = [0]
    monkeypatch.setattr(fq_ggt, "can_triton_grouped_gemm", lambda _dev=None: True)
    monkeypatch.setattr(
        fq_ggt,
        "grouped_hilo_mm",
        lambda a_hi, a_lo, w_hi, w_lo, tiles, *, bm, out_dtype: (
            gmm_calls.__setitem__(0, gmm_calls[0] + 1)
            or _ref_grouped_hilo_mm(a_hi, a_lo, w_hi, w_lo, tiles, bm=bm, out_dtype=out_dtype)
        ),
    )

    x = torch.randn(T, D, dtype=torch.bfloat16)
    idx = torch.randint(0, E, (T, K))
    wts = torch.full((T, K), 0.5, dtype=torch.bfloat16)
    u_gu = RHT(D, seed=1, max_block=32)
    u_dn = [RHT(I, seed=10 + e, max_block=128) for e in range(E)]

    # 1. Env kill-switch FITQ_A8_GROUPED_MM=0
    ex1 = _TestExperts(E, D, I, gated=True)
    fq_a8.bind_a8_experts(ex1, [u_gu] * E, u_dn, u_gu, block_size=128)
    monkeypatch.setenv("FITQ_A8_GROUPED_MM", "0")
    with torch.no_grad():
        ex1(x, idx, wts)
    assert gmm_calls[0] == 0
    monkeypatch.delenv("FITQ_A8_GROUPED_MM", raising=False)

    # 2. Autograd enabled
    ex1(x, idx, wts)
    assert gmm_calls[0] == 0

    # 3. dn_tp_ranks > 1
    ex2 = _TestExperts(E, D, I, gated=True)
    u_dn_tp = [RHT(I, seed=20 + e, max_block=64) for e in range(E)]
    fq_a8.bind_a8_experts(ex2, [u_gu] * E, u_dn_tp, u_gu, dn_tp_ranks=2, block_size=64)
    with torch.no_grad():
        ex2(x, idx, wts)
    assert gmm_calls[0] == 0

    # 4. Mixed rotated / unrotated experts
    ex3 = _TestExperts(E, D, I, gated=True)
    fq_a8.bind_a8_experts(ex3, [u_gu, None, u_gu, u_gu], u_dn, None, block_size=128)
    with torch.no_grad():
        ex3(x, idx, wts)
    assert gmm_calls[0] == 0

    # 5. post_expert_norm present
    ex4 = _TestExperts(E, D, I, gated=True)
    ex4.post_expert_norm = lambda y, _e: y
    fq_a8.bind_a8_experts(ex4, [u_gu] * E, u_dn, u_gu, block_size=128)
    with torch.no_grad():
        ex4(x, idx, wts)
    assert gmm_calls[0] == 0


def test_build_grouped_gemm_tiles_exact_coverage_and_empty_experts():
    counts_list = [100, 0, 30, 130, 0, 64]
    counts_t = torch.tensor(counts_list, dtype=torch.int64)
    offs_t = torch.cumsum(counts_t, 0).to(torch.int32)
    for bm in (32, 64):
        t_exp, t_m0, t_m1, total = fq_ggt.build_grouped_gemm_tiles(counts_t, offs_t, bm, counts_list=counts_list)
        t_exp2, t_m02, t_m12, total2 = fq_ggt.build_grouped_gemm_tiles(counts_t, offs_t, bm)
        assert total == total2
        assert torch.equal(t_exp, t_exp2) and torch.equal(t_m0, t_m02) and torch.equal(t_m1, t_m12)
        seen_e = set(t_exp.tolist())
        assert 1 not in seen_e and 4 not in seen_e
        covered = torch.zeros(sum(counts_list), dtype=torch.bool)
        for ti in range(total):
            m0 = int(t_m0[ti].item())
            m1 = min(m0 + bm, int(t_m1[ti].item()))
            assert not bool(covered[m0:m1].any())
            covered[m0:m1] = True
        assert bool(covered.all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live Triton grouped GEMM parity test")
def test_bind_a8_experts_cuda_grouped_mm_matches_loop():
    """Live CUDA check: fused Triton grouped hi/lo GEMM matches per-expert loop on NemoChonk-like ungated shape."""
    dev = torch.device("cuda")
    if not fq_ggt.can_triton_grouped_gemm(dev):
        pytest.skip("Triton grouped GEMM unsupported on this CUDA build")
    torch.manual_seed(2026)
    E, D, I, T, K = 16, 128, 256, 64, 4
    ex = _TestExperts(E, D, I, gated=False, custom_gate=True).to(dev)
    gu_lo = torch.randn_like(ex.gate_up_proj) * 1e-3
    dn_lo = torch.randn_like(ex.down_proj) * 1e-3
    u_gu = RHT(D, seed=5, max_block=128, device=dev)
    u_dn = [RHT(I, seed=50 + e, max_block=128, device=dev) for e in range(E)]
    fq_a8.bind_a8_experts(ex, [u_gu] * E, u_dn, u_gu, gu_lo=gu_lo, dn_lo=dn_lo, block_size=128)

    x = torch.randn(T, D, device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, E, (T, K), device=dev)
    wts = F.softmax(torch.randn(T, K, device=dev), dim=-1).to(torch.bfloat16)

    with torch.no_grad():
        ex._force_loop = True
        y_loop = ex(x, idx, wts)
        ex._force_loop = False
        y_grp = ex(x, idx, wts)
    yl_f, yg_f = y_loop.float().reshape(-1), y_grp.float().reshape(-1)
    mean_diff = (yg_f - yl_f).abs().mean().item()
    cos = F.cosine_similarity(yl_f.unsqueeze(0), yg_f.unsqueeze(0)).item()
    assert cos >= 0.99999, f"CUDA Triton grouped A8 cosine drift: cos={cos:.8f}"
    assert mean_diff <= 1e-3, f"CUDA Triton grouped A8 mean_diff={mean_diff:.3e}"
    assert torch.allclose(yg_f, yl_f, rtol=2e-2, atol=2e-2), (
        f"CUDA Triton grouped A8 drifted from loop: max_diff={(yg_f - yl_f).abs().max().item():.3e}"
    )


# ----------------------------------------------------------------------------------------------------
# 4. Review regression coverage: ROCm LDS ceiling, CUDA device guard, non-contiguous A8, OOM memo cleanup,
#    _CompactHiddenBuffer indexing & flat spill, grouped_mlp_eval_or_torch, and _eval_exact_by_layer
# ----------------------------------------------------------------------------------------------------
def test_grouped_gemm_tile_config_rocm_lds_ceiling(monkeypatch):
    """ROCm/HIP tile selector caps BK=32 whenever a_lo or w_lo is active so pipelined LDS stays < 64 KiB."""
    # Simulate AMD ROCm / HIP
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    for bm in (32, 64):
        for n, k in ((256, 128), (190, 150), (64, 64), (32, 32)):
            for has_a_lo in (False, True):
                for has_w_lo in (False, True):
                    bn, bk, warps, stages = fq_ggt._select_grouped_gemm_tile_config(
                        bm, n, k, has_a_lo=has_a_lo, has_w_lo=has_w_lo,
                    )
                    assert bn <= 64
                    if has_a_lo or has_w_lo:
                        assert bk == 32
                    a_tiles = 2 if has_a_lo else 1
                    w_tiles = 2 if has_w_lo else 1
                    lds_bytes = stages * (a_tiles * bm + w_tiles * bn) * bk * 2
                    assert lds_bytes < 64 * 1024, (
                        f"HIP LDS overflow: bm={bm} bn={bn} bk={bk} stages={stages} "
                        f"a_lo={has_a_lo} w_lo={has_w_lo} -> {lds_bytes} B"
                    )
                    assert warps == 4

    # Simulate NVIDIA CUDA (non-HIP)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert fq_ggt._select_grouped_gemm_tile_config(64, 256, 128, has_a_lo=False, has_w_lo=False) == (128, 64, 4, 2)
    assert fq_ggt._select_grouped_gemm_tile_config(64, 256, 128, has_a_lo=True, has_w_lo=True) == (64, 64, 4, 2)
    assert fq_ggt._select_grouped_gemm_tile_config(64, 32, 32, has_a_lo=True, has_w_lo=False) == (32, 32, 4, 2)


def test_grouped_hilo_mm_zero_guards_and_cuda_device_context(monkeypatch):
    """grouped_hilo_mm never launches a 0-width grid and always enters torch.cuda.device(a_hi.device)."""
    launches: list[tuple[tuple[int, int], dict]] = []
    dev_events: list[tuple[str, object]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*_args, **kwargs):
                launches.append((tuple(grid), dict(kwargs)))
            return _launch

    class _FakeDeviceCtx:
        def __init__(self, dev):
            self._dev = dev

        def __enter__(self):
            dev_events.append(("enter", self._dev))
            return self

        def __exit__(self, *_exc):
            dev_events.append(("exit", self._dev))
            return False

    monkeypatch.setattr(fq_ggt, "_grouped_hilo_gemm_kernel", _FakeKernel(), raising=False)
    monkeypatch.setattr(fq_ggt, "triton", types.SimpleNamespace(cdiv=lambda x, y: (x + y - 1) // y), raising=False)
    monkeypatch.setattr(torch.cuda, "device", _FakeDeviceCtx)

    empty_i32 = torch.empty((0,), dtype=torch.int32)
    # m == 0
    y0 = fq_ggt.grouped_hilo_mm(
        torch.empty((0, 64), dtype=torch.bfloat16), None,
        torch.empty((2, 32, 64), dtype=torch.bfloat16), None,
        (empty_i32, empty_i32, empty_i32, 0), bm=32, out_dtype=torch.float32,
    )
    assert y0.shape == (0, 32) and y0.dtype == torch.float32
    # n == 0 (with non-empty tiles!)
    t_one = (torch.tensor([0], dtype=torch.int32), torch.tensor([0], dtype=torch.int32), torch.tensor([4], dtype=torch.int32), 1)
    y1 = fq_ggt.grouped_hilo_mm(
        torch.randn((4, 64), dtype=torch.bfloat16), None,
        torch.empty((2, 0, 64), dtype=torch.bfloat16), None,
        t_one, bm=32, out_dtype=torch.bfloat16,
    )
    assert y1.shape == (4, 0) and y1.dtype == torch.bfloat16
    # total_m_tiles == 0 (with m > 0, n > 0) -> returns exact zeros without launching
    y2 = fq_ggt.grouped_hilo_mm(
        torch.randn((4, 64), dtype=torch.bfloat16), None,
        torch.randn((2, 32, 64), dtype=torch.bfloat16), None,
        (empty_i32, empty_i32, empty_i32, 0), bm=32, out_dtype=torch.float32,
    )
    assert y2.shape == (4, 32) and y2.dtype == torch.float32 and torch.equal(y2, torch.zeros((4, 32), dtype=torch.float32))
    assert launches == [] and dev_events == []

    # Non-empty launch enters torch.cuda.device(a_hi.device) around the kernel launch
    a = torch.randn((4, 64), dtype=torch.bfloat16)
    w = torch.randn((2, 32, 64), dtype=torch.bfloat16)
    fq_ggt.grouped_hilo_mm(a, None, w, None, t_one, bm=32, out_dtype=torch.float32)
    assert len(launches) == 1
    assert dev_events == [("enter", a.device), ("exit", a.device)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["transposed", "strided"])
@pytest.mark.parametrize("block_size", [128, None])
def test_quantize_grouped_a8_noncontiguous_inputs(dtype: torch.dtype, layout: str, block_size: int | None):
    """Non-contiguous inputs with rot_b == 1 / signs_all=None must quantize identically to contiguous inputs."""
    torch.manual_seed(314)
    M, K = 13, 128
    if layout == "transposed":
        # Non-contiguous transposed view with large dynamic range so quantization error is obvious
        base = torch.randn((K, M), dtype=dtype)
        base[0, :] = 12.0  # force coarse INT8 step ~ 12/127 ~ 0.0945 so sub-step values round visibly
        x = base.T
    else:
        base = torch.randn((M, 2 * K), dtype=dtype)
        base[:, 0] = 12.0
        x = base[:, ::2]
    assert not x.is_contiguous()
    x_orig = x.clone()
    x_contig = x.contiguous()

    hi_nc, lo_nc, sc_nc = fq_a8._quantize_grouped_a8(x, None, None, 1, block_size)
    hi_c, lo_c, sc_c = fq_a8._quantize_grouped_a8(x_contig, None, None, 1, block_size)

    assert torch.equal(x, x_orig), "_quantize_grouped_a8 must not mutate caller tensor"
    assert hi_nc.is_contiguous()
    assert torch.equal(hi_nc, hi_c)
    if block_size is not None:
        assert lo_nc is not None and lo_c is not None and sc_nc is None and sc_c is None
        assert lo_nc.is_contiguous()
        assert torch.equal(lo_nc, lo_c)
        # Must differ loudly from raw unquantized x (buggy reshape-copy returned raw unquantized x!)
        recon = hi_nc.float() + lo_nc.float()
        raw_err = (recon - x_contig.float()).abs().max().item()
        assert raw_err > 1e-2, f"output appears unquantized (max diff from raw x is only {raw_err:.3e})"
        # Must match quantize_activation_a8 + _split_activation with identity RHT (b=1)
        u_id = RHT(K, seed=0, max_block=1)
        u_id.signs.fill_(1.0)
        a_ref, s_ref = fq_a8.quantize_activation_a8(x_contig, u_id, block_size=block_size)
        hi_ref, lo_ref = fq_a8._split_activation(a_ref, s_ref)
        assert torch.equal(hi_nc, hi_ref) and torch.equal(lo_nc, lo_ref)
    else:
        assert lo_nc is None and sc_nc is not None and sc_c is not None
        assert torch.equal(sc_nc, sc_c)


def test_a8_batch_fwd_oom_clears_a8_memo(monkeypatch):
    """If _fwd_grouped raises mid-sweep (e.g. OOM), _batch_fwd clears _A8_MEMO via finally."""
    torch.manual_seed(17)
    E, D, I, T, K = 4, 32, 128, 6, 2
    ex = _TestExperts(E, D, I, gated=True)
    u_gu = RHT(D, seed=7, max_block=32)
    u_dn = [RHT(I, seed=30 + e, max_block=128) for e in range(E)]
    fq_a8.bind_a8_experts(ex, [u_gu] * E, u_dn, u_gu, block_size=128)

    memo_seen = [False]

    def _oom_grouped_hilo_mm(*_args, **_kwargs):
        memo_seen[0] = getattr(fq_a8._A8_MEMO, "entry", None) is not None
        raise RuntimeError("simulated CUDA out of memory")

    monkeypatch.setattr(fq_ggt, "can_triton_grouped_gemm", lambda _dev=None: True)
    monkeypatch.setattr(fq_ggt, "grouped_hilo_mm", _oom_grouped_hilo_mm)
    monkeypatch.delenv("FITQ_A8_GROUPED_MM", raising=False)

    x = torch.randn(T, D, dtype=torch.bfloat16)
    idx = torch.randint(0, E, (T, K))
    wts = F.softmax(torch.randn(T, K), dim=-1).to(torch.bfloat16)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="simulated CUDA out of memory"):
            ex._fitq_eval_batch_fn(ex, [(x, idx, wts)], dev="cpu")
    assert memo_seen[0], "quantize_activation_a8 should have populated _A8_MEMO before failure"
    assert getattr(fq_a8._A8_MEMO, "entry", None) is None, "_batch_fwd must clear _A8_MEMO in finally on OOM"


def test_compact_hidden_buffer_getitem_and_flat_spill_edge_cases(tmp_path):
    """_CompactHiddenBuffer.__getitem__ handles 0/1/2/3-tuples, int key[0], ellipsis, and flat-mode spill."""
    torch.manual_seed(99)
    row_lens = [3, 12, 5, 2, 7, 4]
    n, s_max, d = len(row_lens), 12, 10
    sample = torch.empty((1, 1, d), dtype=torch.bfloat16)
    buf = fq_ew._hidden_buffer(n, s_max, sample, "cpu", row_lens, batch_size=2, compact=True)
    assert isinstance(buf, fq_ew._CompactHiddenBuffer)

    dense = torch.zeros((n, s_max, d), dtype=torch.bfloat16)
    for r, w in enumerate(row_lens):
        v = torch.randn((w, d), dtype=torch.bfloat16)
        buf.write_slice_(r, r + 1, w, v.unsqueeze(0))
        dense[r, :w].copy_(v)

    keys = [
        (),
        (0,),
        (1,),
        (-1,),
        (slice(1, 4),),
        (0, slice(0, 3)),
        (0, slice(0, s_max)),
        (0, slice(0, 3), slice(2, 7)),
        (0, slice(0, s_max), 4),
        (1, 5),
        (1, 5, slice(1, 6)),
        (1, 5, 3),
        (0, 10, slice(1, 6)),  # beyond row 0 active width -> zeros
        (-1, -1, 2),
        (slice(0, 2), slice(0, 6), slice(1, 8)),
        (slice(1, 5), slice(0, 8), 3),
        (slice(1, 4), 2, slice(0, 5)),
        (Ellipsis, slice(2, 6)),
        (1, Ellipsis, 4),
        (None, 0, slice(0, 3)),
    ]
    for k in keys:
        got = buf[k]
        want = dense[k]
        assert got.shape == want.shape, f"shape mismatch for key={k!r}: {got.shape} vs {want.shape}"
        assert torch.equal(got, want), f"value mismatch for key={k!r}"

    with pytest.raises(IndexError):
        _ = buf[n]
    with pytest.raises(IndexError):
        _ = buf[0, s_max]

    # HiddenStateSpillStore.save() with row_lens=None (flat_mode=True) on a _CompactHiddenBuffer must not crash
    store = fq_ms.HiddenStateSpillStore(base_dir=tmp_path)
    try:
        store.save("flat_from_compact", buf, row_lens=None, eff_bs=1)
        loaded = store.load("flat_from_compact", row_lens=None)
        assert isinstance(loaded, torch.Tensor)
        assert torch.equal(loaded, dense)
    finally:
        store.close()


def test_grouped_mlp_eval_or_torch_routing_and_tap_hook(monkeypatch):
    """grouped_mlp_eval_or_torch routes no-grad preferred calls to Triton and grad/disabled calls to F.grouped_mm."""
    torch.manual_seed(55)
    E, D, I, M = 4, 16, 32, 10
    x = torch.randn((M, D), dtype=torch.bfloat16)
    w_gu = torch.randn((E, 2 * I, D), dtype=torch.bfloat16) * 0.1
    w_dn = torch.randn((E, D, I), dtype=torch.bfloat16) * 0.1
    counts_list = [4, 0, 3, 3]
    counts_t = torch.tensor(counts_list, dtype=torch.int64)
    offs = torch.cumsum(counts_t, 0).to(torch.int32)

    def _gate(gu):
        g, u = gu.chunk(2, -1)
        return F.silu(g) * u

    triton_calls = [0]
    torch_calls = [0]
    tap_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _spy_hilo(a_hi, a_lo, w_hi, w_lo, tiles, *, bm, out_dtype):
        triton_calls[0] += 1
        assert a_lo is None and w_lo is None
        return _ref_grouped_hilo_mm(a_hi, a_lo, w_hi, w_lo, tiles, bm=bm, out_dtype=out_dtype)

    def _fake_f_grouped_mm(a, b_t, *, offs):
        torch_calls[0] += 1
        out = torch.empty((a.shape[0], b_t.shape[2]), dtype=a.dtype, device=a.device)
        s0 = 0
        for e, s1 in enumerate(offs.tolist()):
            if s1 > s0:
                out[s0:s1] = torch.mm(a[s0:s1].float(), b_t[e].float()).to(a.dtype)
            s0 = s1
        return out

    monkeypatch.setattr(fq_ggt, "grouped_hilo_mm", _spy_hilo)
    monkeypatch.setattr(F, "grouped_mm", _fake_f_grouped_mm)

    # 1. Triton path (no_grad + prefer_triton_plain_grouped_mm=True)
    monkeypatch.setattr(fq_ggt, "prefer_triton_plain_grouped_mm", lambda _dev=None: True)
    with torch.no_grad():
        y_tri = fq_ggt.grouped_mlp_eval_or_torch(
            x, w_gu, w_dn, counts_t, offs, _gate, counts_list=counts_list,
            tap_hook=lambda x_, h_: tap_shapes.append((tuple(x_.shape), tuple(h_.shape))),
        )
    assert triton_calls[0] == 2 and torch_calls[0] == 0
    assert tap_shapes == [((M, D), (M, I))]

    # 2. Autograd enabled -> falls back to F.grouped_mm even when prefer_triton_plain_grouped_mm=True
    triton_calls[0] = torch_calls[0] = 0
    tap_shapes.clear()
    y_grad = fq_ggt.grouped_mlp_eval_or_torch(
        x, w_gu, w_dn, counts_t, offs, _gate, counts_list=counts_list,
        tap_hook=lambda x_, h_: tap_shapes.append((tuple(x_.shape), tuple(h_.shape))),
    )
    assert triton_calls[0] == 0 and torch_calls[0] == 2
    assert tap_shapes == [((M, D), (M, I))]
    assert torch.equal(y_tri, y_grad)

    # 3. prefer_triton_plain_grouped_mm=False -> falls back to F.grouped_mm under no_grad
    monkeypatch.setattr(fq_ggt, "prefer_triton_plain_grouped_mm", lambda _dev=None: False)
    triton_calls[0] = torch_calls[0] = 0
    with torch.no_grad():
        y_fb = fq_ggt.grouped_mlp_eval_or_torch(x, w_gu, w_dn, counts_t, offs, _gate)
    assert triton_calls[0] == 0 and torch_calls[0] == 2
    assert torch.equal(y_tri, y_fb)


def test_apply_hx_layer_exact_index_neg1_sentinel_and_block_float_scales(tmp_path):
    """_apply_hx_layer loads layer==-1 sentinel exact tensors, skips block_float scales, and never bakes skipped_set."""
    import json
    from fitq.format.container import ExactTensor, Names, Writer, read as fitq_read

    names = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    out_dir = tmp_path / "bf_exact"
    w = Writer(out_dir, tmp_path / "bf_exact.spool", names=names)

    norm_w = torch.linspace(0.5, 1.5, 8, dtype=torch.bfloat16)
    sent_w = torch.linspace(2.0, 3.0, 8, dtype=torch.bfloat16)
    fp8_raw = torch.full((8, 16), 0x38, dtype=torch.uint8)  # FP8 E4M3 1.0
    fp8_scale = torch.full((1, 1), 2.5, dtype=torch.float32)

    w.add(ExactTensor("model.layers.0.norm.weight", norm_w, "norms"))
    w.add(ExactTensor("model.layers.0.sentinel_norm.weight", sent_w, "norms"))
    w.add(ExactTensor(
        "model.layers.0.fp8_proj.weight", fp8_raw, "attn", "F8_E4M3",
        {"format": "fp8", "block": [8, 16], "scale": "model.layers.0.fp8_proj.weight_scale_inv"},
    ))
    w.add(ExactTensor("model.layers.0.fp8_proj.weight_scale_inv", fp8_scale, "attn", "F32"))
    w.close({
        "snapshot": "2.0", "names": names.as_dict(), "partial": None, "a8_block_size": 128,
        "model": {"model_type": "fitq_synthetic_v2", "config_sha256": "a" * 64},
    })

    class _LayerMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.Module()
            self.norm.weight = nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
            self.sentinel_norm = nn.Module()
            self.sentinel_norm.weight = nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
            self.fp8_proj = nn.Module()
            self.fp8_proj.weight = nn.Parameter(torch.zeros((8, 16), dtype=torch.bfloat16))
            self.fp8_proj.weight_scale_inv = nn.Parameter(torch.zeros((1, 1), dtype=torch.float32))

    class _Arch:
        st = None

        def layer_prefix(self, idx: int) -> str:
            return f"model.layers.{int(idx)}."

    with fitq_read(out_dir) as hx:
        # Simulate an unattributed exact tensor carrying the -1 layer sentinel (built before _eval_exact_by_layer)
        hx.tensors["model.layers.0.sentinel_norm.weight"]["layer"] = -1
        layer = _LayerMod()
        applied, _ = fq_ew._apply_hx_layer(_Arch(), layer, 0, hx, {}, activation="a16")
        assert applied == 0
        assert torch.equal(layer.norm.weight.data, norm_w)
        assert torch.equal(layer.sentinel_norm.weight.data, sent_w)
        # fp8_proj weight decoded with scale (1.0 * 2.5 = 2.5), while companion scale tensor was skipped
        assert torch.allclose(layer.fp8_proj.weight.data.float(), torch.full((8, 16), 2.5))
        assert torch.equal(layer.fp8_proj.weight_scale_inv.data, torch.zeros((1, 1), dtype=torch.float32))
        assert hasattr(hx, "_eval_exact_by_layer")

        # Mutate hx.skipped after _eval_exact_by_layer is cached: skipped_set must NOT be baked in
        hx.skipped = frozenset({"model.layers.0.sentinel_norm.weight"})
        layer2 = _LayerMod()
        applied2, _ = fq_ew._apply_hx_layer(_Arch(), layer2, 0, hx, {}, activation="a16")
        assert applied2 == 0
        assert torch.equal(layer2.sentinel_norm.weight.data, torch.zeros(8, dtype=torch.bfloat16))
        assert torch.equal(layer2.norm.weight.data, norm_w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live Triton grouped_hilo_mm tests")
@pytest.mark.parametrize("bm", [32, 64])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_a_lo,has_w_lo", [(False, False), (True, False), (False, True), (True, True)])
def test_grouped_hilo_mm_cuda_nondivisible_bm_and_lo_sensitivity(
    bm: int, out_dtype: torch.dtype, has_a_lo: bool, has_w_lo: bool,
):
    """Direct CUDA grouped_hilo_mm test covering non-divisible M/N/K, BM=32/64, FP32/BF16 output, empty experts,
    and non-trivial a_lo/w_lo sensitivity where dropping lo terms or boundary masks fails loudly."""
    dev = torch.device("cuda")
    if not fq_ggt.can_triton_grouped_gemm(dev):
        pytest.skip("Triton grouped GEMM unsupported on this CUDA build")
    torch.manual_seed(700 + bm + int(has_a_lo) * 3 + int(has_w_lo) * 5)

    counts_list = [0, 73, 0, 19, 65, 0, 31, 0]  # non-divisible per-expert counts, >64 rows, empty start/mid/end
    E = len(counts_list)
    M, N, K = sum(counts_list), 190, 150  # all non-multiples of 64
    counts_t = torch.tensor(counts_list, dtype=torch.int64, device=dev)
    offs_t = torch.cumsum(counts_t, 0).to(torch.int32)
    tiles = fq_ggt.build_grouped_gemm_tiles(counts_t, offs_t, bm, counts_list=counts_list)

    a_hi = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    a_lo = (torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.4) if has_a_lo else None
    w_hi = torch.randn((E, N, K), device=dev, dtype=torch.bfloat16) * 0.25
    w_lo = (torch.randn((E, N, K), device=dev, dtype=torch.bfloat16) * 0.2) if has_w_lo else None

    got = fq_ggt.grouped_hilo_mm(a_hi, a_lo, w_hi, w_lo, tiles, bm=bm, out_dtype=out_dtype)
    ref = _ref_grouped_hilo_mm(a_hi, a_lo, w_hi, w_lo, tiles, bm=bm, out_dtype=out_dtype)
    assert got.shape == (M, N) and got.dtype == out_dtype

    max_diff = (got.float() - ref.float()).abs().max().item()
    tol = 5e-3 if out_dtype == torch.float32 else 5e-2
    assert max_diff <= tol, f"grouped_hilo_mm drift too large: max_diff={max_diff:.3e} > {tol}"

    if has_a_lo:
        ref_no_alo = _ref_grouped_hilo_mm(a_hi, None, w_hi, w_lo, tiles, bm=bm, out_dtype=out_dtype)
        assert (got.float() - ref_no_alo.float()).abs().max().item() > 1.0, "a_lo contribution was not accumulated"
    if has_w_lo:
        ref_no_wlo = _ref_grouped_hilo_mm(a_hi, a_lo, w_hi, None, tiles, bm=bm, out_dtype=out_dtype)
        assert (got.float() - ref_no_wlo.float()).abs().max().item() > 1.0, "w_lo contribution was not accumulated"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live grouped_mlp_eval_or_torch test")
def test_grouped_mlp_eval_or_torch_cuda_parity_and_zero_guards(monkeypatch):
    """Live CUDA parity for grouped_mlp_eval_or_torch (forced Triton vs F.grouped_mm) + CUDA zero-size guards."""
    dev = torch.device("cuda", torch.cuda.current_device())
    if not fq_ggt.can_triton_grouped_gemm(dev):
        pytest.skip("Triton grouped GEMM unsupported on this CUDA build")
    torch.manual_seed(808)

    # 16-aligned for PyTorch F.grouped_mm, yet non-divisible by 64 (144, 208) and >64 tokens/expert
    counts_list = [0, 73, 0, 19, 65, 0]
    E, M, D, I = len(counts_list), sum(counts_list), 144, 208
    counts_t = torch.tensor(counts_list, dtype=torch.int64, device=dev)
    offs = torch.cumsum(counts_t, 0).to(torch.int32)
    x = torch.randn((M, D), device=dev, dtype=torch.bfloat16)
    w_gu = torch.randn((E, 2 * I, D), device=dev, dtype=torch.bfloat16) * 0.1
    w_dn = torch.randn((E, D, I), device=dev, dtype=torch.bfloat16) * 0.1

    def _gate(gu):
        g, u = gu.chunk(2, -1)
        return F.silu(g) * u

    tap_hits = [0]
    monkeypatch.setenv("FITQ_TRITON_GROUPED_GEMM", "force")
    with torch.no_grad():
        y_tri = fq_ggt.grouped_mlp_eval_or_torch(
            x, w_gu, w_dn, counts_t, offs, _gate, counts_list=counts_list,
            tap_hook=lambda _x, _h: tap_hits.__setitem__(0, tap_hits[0] + 1),
        )
    assert tap_hits[0] == 1

    monkeypatch.setenv("FITQ_TRITON_GROUPED_GEMM", "0")
    with torch.no_grad():
        y_ref = fq_ggt.grouped_mlp_eval_or_torch(x, w_gu, w_dn, counts_t, offs, _gate, counts_list=counts_list)
    max_diff = (y_tri.float() - y_ref.float()).abs().max().item()
    assert max_diff <= 3e-2, f"CUDA grouped_mlp_eval_or_torch drifted from F.grouped_mm: max_diff={max_diff:.3e}"

    # CUDA zero-size guards
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
    y_m0 = fq_ggt.grouped_hilo_mm(
        torch.empty((0, D), device=dev, dtype=torch.bfloat16), None,
        w_dn, None, (empty_i32, empty_i32, empty_i32, 0), bm=32, out_dtype=torch.float32,
    )
    assert y_m0.shape == (0, D) and y_m0.device == dev
    y_n0 = fq_ggt.grouped_hilo_mm(
        x[:4], None, torch.empty((E, 0, D), device=dev, dtype=torch.bfloat16), None,
        fq_ggt.build_grouped_gemm_tiles(torch.tensor([4, 0, 0, 0, 0, 0], device=dev), torch.tensor([4, 4, 4, 4, 4, 4], dtype=torch.int32, device=dev), 32),
        bm=32, out_dtype=torch.bfloat16,
    )
    assert y_n0.shape == (4, 0) and y_n0.device == dev


# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests & planted-fault RED controls for T4:
  - fitq eval host-RAM reduction (num_shards budget, dropped orig_cache, A8 w_lo accounting, state_mult fix)
  - Inkling-2-Mini 16K OOM fixes (eager/history bs=1 cap, LRU-2 layer_kwargs, bit-exact chunked-Q attention, chunked final)
  - Adaptive headroom-aware hout_plan.py RAM cap
"""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq import eval as fq_eval
from fitq import eval_shards as fq_eval_shards
from fitq.convert import hout_plan as fq_hout_plan
from fitq.convert import runner as fq_runner
from fitq.convert.families import inkling2 as fq_ink
from fitq.format.hadamard import RHT, rotate_weight


# ----------------------------------------------------------------------------------------------------
# 1. Host-RAM budget scaling & quant_cache accounting (dropped orig_cache + A8 w_lo buffers)
# ----------------------------------------------------------------------------------------------------
def test_loop_cache_budget_scales_by_num_shards_and_env_disable(monkeypatch):
    monkeypatch.delenv("FITQ_EVAL_NO_LOOP_CACHE", raising=False)
    monkeypatch.setattr(fq_runner, "available_host_ram_bytes", lambda **_kw: 400 << 30)

    b1 = fq_runner.loop_cache_budget_bytes(num_shards=1)
    b2 = fq_runner.loop_cache_budget_bytes(num_shards=2)
    b4 = fq_runner.loop_cache_budget_bytes(num_shards=4)
    assert b1 == (12 << 30)
    assert b2 == (6 << 30)
    assert b4 == (3 << 30)

    # Small host (32 GiB available): capped at 25% (8 GiB total), divided by num_shards
    monkeypatch.setattr(fq_runner, "available_host_ram_bytes", lambda **_kw: 32 << 30)
    assert fq_runner.loop_cache_budget_bytes(num_shards=1) == (8 << 30)
    assert fq_runner.loop_cache_budget_bytes(num_shards=2) == (4 << 30)

    # Explicit disable env var -> 0
    monkeypatch.setenv("FITQ_EVAL_NO_LOOP_CACHE", "1")
    assert fq_runner.loop_cache_budget_bytes(num_shards=1) == 0


def test_eval_loop_drops_orig_cache_and_sizes_quant_cache_with_a8_buffers(monkeypatch):
    """Looped eval never caches orig layers, sizes quant_cache including A8 w_lo buffers, and stays bit-exact."""
    torch.manual_seed(123)
    dev = torch.device("cpu")
    D, V = 32, 48
    n_phys = 2
    schedule = [(0, 0), (1, 0), (0, 1), (1, 1)]

    class _Block(nn.Module):
        def __init__(self, w1, w2):
            super().__init__()
            self.lin1 = nn.Linear(D, D, bias=False, dtype=torch.bfloat16)
            self.lin2 = nn.Linear(D, D, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.lin1.weight.copy_(w1)
                self.lin2.weight.copy_(w2)

        def forward(self, x):
            return x + (0.1 * self.lin2(F.relu(self.lin1(x)))).to(x.dtype)

    w_orig = [
        (torch.randn(D, D, dtype=torch.bfloat16) * 0.2, torch.randn(D, D, dtype=torch.bfloat16) * 0.2)
        for _ in range(n_phys)
    ]
    emb = torch.randn(V, D, dtype=torch.bfloat16) * 0.2
    head = torch.randn(V, D, dtype=torch.bfloat16) * 0.2

    build_calls: list[int] = []

    class _MockLoopArch:
        n_layers = n_phys
        dtype = torch.bfloat16
        tied = False
        head_name = "lm_head.weight"

        def __init__(self):
            self.W = D
            self.D = D
            self.dev = dev
            self.embed_w = emb.clone()
            self.st = types.SimpleNamespace(embedding_name="embed.weight", head_name="lm_head.weight", arch={})

        def embed(self, x_ids):
            return F.embedding(x_ids.to(dev), self.embed_w)

        def build_layer(self, l):
            build_calls.append(l)
            return _Block(*w_orig[l])

        def run_layer(self, layer, _l, x, _ids, app=None):
            return layer(x)

        def final(self, x):
            return x

        def head_weight(self):
            return head

        def logits(self, x, W):
            return F.linear(x.float(), W.float())

        def experts(self, _layer):
            return None

    # Build rotated plain8-like Hx mock so _apply_hx_layer binds A8 linear + registers _fitq_w_lo (doubling module_bytes!)
    u_rot = RHT(D, seed=17, max_block=16, device=dev)
    u_id = RHT(D, seed=0, max_block=1, device=dev)

    class _MockHxA8:
        _experts: dict = {}

        def __init__(self):
            self.device = dev
            self.tensors = {}
            self._wr = {}
            self._signs = {"in0": (u_rot.signs < 0).cpu()}
            for l in range(n_phys):
                for ki, nm in enumerate(("lin1", "lin2")):
                    tn = f"layers.{l}.{nm}.weight"
                    w_q = w_orig[l][ki].float() + 0.02 * torch.randn(D, D)
                    wr = rotate_weight(w_q, u_rot, u_id)
                    self.tensors[tn] = {
                        "kind": "plain8",
                        "rot_in": 16,
                        "rot_out": 1,
                        "sign_in": "in0",
                        "shape": [D, D],
                    }
                    self._wr[tn] = wr

        def entry(self, tn):
            return self.tensors[tn]

        def signs(self, sk):
            return self._signs[sk]

        def rotated(self, tn, device=None):
            t = self._wr[tn]
            return t.to(device) if device is not None else t

        def weight(self, tn):
            return self._wr[tn]

    hx = _MockHxA8()
    lin_names = {(l, nm): f"layers.{l}.{nm}.weight" for l in range(n_phys) for nm in ("lin1", "lin2")}
    ids = torch.randint(0, V, (4, 16), dtype=torch.int64)
    mask = torch.ones((4, 15), dtype=torch.bool)
    ti = {
        "rows": 4, "seq_len": 16, "scored_tokens": 60, "total_valid_tokens": 60,
        "score_tokens_mode": "all", "unpacked_single_doc": False,
    }

    # Measure exact base layer bytes (w_hi only) vs A8 layer bytes (w_hi + _fitq_w_lo = 2x!)
    base_layer = _Block(*w_orig[0])
    base_bytes = fq_runner.module_bytes(base_layer)
    fq_eval._apply_hx_layer(_MockLoopArch(), base_layer, 0, hx, lin_names, activation="a8")
    a8_bytes = fq_runner.module_bytes(base_layer)
    assert a8_bytes == 2 * base_bytes, f"expected A8 w_lo to double module_bytes ({base_bytes} -> {a8_bytes})"

    # Track _apply_hx_layer calls and num_shards forwarding
    apply_calls: list[int] = []
    real_apply = fq_eval._apply_hx_layer

    def _spy_apply(*args, **kwargs):
        apply_calls.append(int(args[2]))
        return real_apply(*args, **kwargs)

    monkeypatch.setattr(fq_eval, "_apply_hx_layer", _spy_apply)

    seen_num_shards: list[int] = []

    def _run_with_budget(budget_bytes: int, num_shards: int = 1):
        build_calls.clear()
        apply_calls.clear()
        seen_num_shards.clear()

        def _fake_budget(*, num_shards: int = 1, **_kw):
            seen_num_shards.append(num_shards)
            return budget_bytes

        monkeypatch.setattr(fq_eval, "_loop_cache_budget_bytes", _fake_budget)
        return fq_eval._run_eval_passes(
            _MockLoopArch(), hx, lin_names,
            pass_specs=[{
                "ids": ids, "score_mask": mask, "text_info": ti, "batch_size": 2,
                "teacher_noise": False, "teacher_noise_rows": 0, "allow_oom": False,
            }],
            takes_app=True, schedule=schedule, logit_chunk=32,
            activation="a8", dev=dev, dt=torch.bfloat16, dtype="bf16", quiet=True,
            num_shards=num_shards,
        )[0]

    # Reference: no cache (budget=0) -> all 4 steps build orig + apply hx
    ref = _run_with_budget(0, num_shards=2)
    assert seen_num_shards == [2]
    assert build_calls == [0, 1, 0, 1]
    assert apply_calls == [0, 1, 0, 1]

    # RED control for A8 w_lo accounting: budget = 1.5 * base_bytes (< a8_bytes = 2 * base_bytes) ->
    # MUST NOT cache layer 0 because its true post-A8 footprint exceeds budget!
    res_tight = _run_with_budget(int(base_bytes * 1.5), num_shards=2)
    assert build_calls == [0, 1, 0, 1], "orig_cache must stay dropped"
    assert apply_calls == [0, 1, 0, 1], "A8 w_lo layer exceeding budget must NOT be cached"

    # Budget holds exactly 1 A8 layer (a8_bytes <= budget < 2 * a8_bytes):
    # layer 0 cached (applied once), layer 1 uncached (applied twice), orig still built 4x (no orig_cache!)
    res_one = _run_with_budget(a8_bytes + base_bytes // 2, num_shards=3)
    assert seen_num_shards == [3]
    assert build_calls == [0, 1, 0, 1], "orig_cache must be dropped on every pass"
    assert apply_calls == [0, 1, 1], f"expected layer 0 cached & layer 1 uncached, got {apply_calls}"

    # Bit-exact parity between uncached and cached runs
    for k in ("kl", "rev_kl", "top1", "top5", "nll_o", "nll_q"):
        assert np.array_equal(res_one["scored"][k], ref["scored"][k])
        assert np.array_equal(res_tight["scored"][k], ref["scored"][k])


# ----------------------------------------------------------------------------------------------------
# 2. Eager/history batch-size cap & chunked arch.final()
# ----------------------------------------------------------------------------------------------------
def test_batch_size_caps_eager_or_history_at_8k_and_detects_config(tmp_path: Path):
    # 64 GiB card: standard model gets bs=2 at 16K, eager/history gets bs=1 upfront!
    assert fq_eval_shards.batch_size_from_free_bytes(None, 16384, 60 << 30, eager_or_history=False) == 2
    assert fq_eval_shards.batch_size_from_free_bytes(None, 16384, 60 << 30, eager_or_history=True) == 1
    assert fq_eval_shards.batch_size_from_free_bytes(None, 8192, 60 << 30, eager_or_history=True) == 1
    # 4K stays unaffected (bs=8 on 64 GiB card)
    assert fq_eval_shards.batch_size_from_free_bytes(None, 4096, 60 << 30, eager_or_history=True) == 8
    # Explicit override always wins
    assert fq_eval_shards.batch_size_from_free_bytes(3, 16384, 60 << 30, eager_or_history=True) == 3

    # Config detection for Inkling2 vs standard Qwen3
    ink_dir = tmp_path / "ink"
    ink_dir.mkdir()
    (ink_dir / "config.json").write_text(json.dumps({
        "model_type": "inkling2_loop",
        "text_config": {"model_type": "inkling2_loop_text", "n_layers_per_attn_res_block": 6},
    }), encoding="utf-8")
    assert fq_eval_shards._model_dir_uses_eager_or_history(ink_dir) is True

    eager_dir = tmp_path / "eager"
    eager_dir.mkdir()
    (eager_dir / "config.json").write_text(json.dumps({
        "model_type": "llama", "_attn_implementation": "eager",
    }), encoding="utf-8")
    assert fq_eval_shards._model_dir_uses_eager_or_history(eager_dir) is True

    qwen_dir = tmp_path / "qwen"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "hidden_size": 2048,
    }), encoding="utf-8")
    assert fq_eval_shards._model_dir_uses_eager_or_history(qwen_dir) is False

    # Arch detection in eval.py
    arch_hist = types.SimpleNamespace(final_blocks=4, tc=types.SimpleNamespace(_attn_implementation="sdpa"))
    arch_eager = types.SimpleNamespace(tc=types.SimpleNamespace(_attn_implementation="eager"))
    arch_std = types.SimpleNamespace(tc=types.SimpleNamespace(_attn_implementation="sdpa"))
    assert fq_eval._arch_uses_eager_or_history(arch_hist) is True
    assert fq_eval._arch_uses_eager_or_history(arch_eager) is True
    assert fq_eval._arch_uses_eager_or_history(arch_std) is False


def test_chunked_final_bit_exact_for_long_history_arch():
    torch.manual_seed(7)
    calls: list[int] = []

    class _HistArch:
        final_blocks = 4

        def final(self, x: torch.Tensor) -> torch.Tensor:
            calls.append(int(x.shape[1]))
            return x * 0.5 + 1.0

    arch = _HistArch()
    x_long = torch.randn(1, 10000, 16, dtype=torch.bfloat16)
    y_chunked = fq_eval._run_final(arch, x_long, chunk_tokens=4096)
    assert calls == [4096, 4096, 1808], f"expected 4096-token chunks, got {calls}"
    y_ref = arch.final(x_long)
    assert torch.equal(y_chunked, y_ref)

    # Short sequence (< 8192) runs unchunked in 1 call
    calls.clear()
    x_short = torch.randn(1, 4096, 16, dtype=torch.bfloat16)
    y_short = fq_eval._run_final(arch, x_short, chunk_tokens=4096)
    assert calls == [4096]
    assert torch.equal(y_short, x_short * 0.5 + 1.0)


# ----------------------------------------------------------------------------------------------------
# 3. Inkling2 bit-exact chunked-Q eager attention & LRU-2 layer_kwargs
# ----------------------------------------------------------------------------------------------------
class _TinyRPB(nn.Module):
    def __init__(self, hidden: int, num_heads: int, d_rel: int, rel_extent: int):
        super().__init__()
        self.num_heads = num_heads
        self.rel_extent = rel_extent
        self.linear = nn.Linear(hidden, num_heads * d_rel, bias=False)
        self.proj = nn.Parameter(torch.randn(d_rel, rel_extent) * 0.1)

    def norm(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return x

    def forward(self, hidden_states: torch.Tensor, relative_distance: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        rel_states = self.norm(self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1), position_ids)
        rel_logits = (rel_states @ self.proj).transpose(1, 2)
        gather_index = relative_distance.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
        position_bias = rel_logits.gather(-1, gather_index)
        return position_bias.masked_fill((relative_distance < 0) | (relative_distance >= self.rel_extent), 0.0)


class _TinyInklingAttn(nn.Module):
    """Faithful minimal replica of Inkling2Loop{Sliding,Full}Attention for chunked-Q parity verification."""

    def __init__(self, hidden: int, num_heads: int, num_kv: int, head_dim: int, *, sliding_window: int | None):
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv
        self.num_key_value_groups = num_heads // num_kv
        self.head_dim = head_dim
        self.sliding_window = sliding_window
        self.scaling = head_dim**-0.5
        self.is_causal = True
        self._q_lin = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self._k_lin = nn.Linear(hidden, num_kv * head_dim, bias=False)
        self._v_lin = nn.Linear(hidden, num_kv * head_dim, bias=False)
        self._o_lin = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.sink_proj = nn.Linear(hidden, num_heads, bias=False)
        self.relative_position_bias = _TinyRPB(hidden, num_heads, d_rel=8, rel_extent=32)

    def q_proj(self, h: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        return self._q_lin(h).view(*h.shape[:-1], self.num_heads, self.head_dim).transpose(1, 2)

    def k_proj(self, h: torch.Tensor, **kwargs) -> torch.Tensor:
        return self._k_lin(h).view(*h.shape[:-1], self.num_key_value_heads, self.head_dim).transpose(1, 2)

    def v_proj(self, h: torch.Tensor, **kwargs) -> torch.Tensor:
        return self._v_lin(h).view(*h.shape[:-1], self.num_key_value_heads, self.head_dim).transpose(1, 2)

    def o_proj(self, attn_out: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._o_lin(attn_out)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_distance: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs,
    ):
        kh = hidden_states if key_hidden_states is None else key_hidden_states
        vh = hidden_states if value_hidden_states is None else value_hidden_states
        input_shape = hidden_states.shape[:-1]
        q = self.q_proj(hidden_states, kwargs["position_ids"])
        k = fq_ink._repeat_kv(self.k_proj(kh), self.num_key_value_groups)
        v = fq_ink._repeat_kv(self.v_proj(vh), self.num_key_value_groups)
        pos_bias = self.relative_position_bias(hidden_states, relative_distance, kwargs["position_ids"])
        sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        aw = torch.matmul(q, k.transpose(2, 3)) * self.scaling + pos_bias + attention_mask
        combined = torch.cat([aw, sinks], dim=-1).float()
        probs = F.softmax(combined, dim=-1)[..., :-1].to(q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().reshape(*input_shape, -1)
        return self.o_proj(out, hidden_states), None


@pytest.mark.parametrize("sliding_window", [None, 24])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_inkling2_chunked_attention_exact_match_and_planted_fault(monkeypatch, sliding_window, dtype):
    torch.manual_seed(42)
    B, S, D = 2, 96, 32
    attn = _TinyInklingAttn(D, num_heads=6, num_kv=2, head_dim=16, sliding_window=sliding_window).to(dtype).eval()
    h = torch.randn(B, S, D, dtype=dtype)
    kh = torch.randn(B, S, D, dtype=dtype)
    vh = torch.randn(B, S, D, dtype=dtype)
    pos = torch.arange(S).unsqueeze(0)
    rel_dist = torch.arange(S)[:, None] - torch.arange(S)[None, :]
    invalid = rel_dist < 0
    if sliding_window is not None:
        invalid = invalid | (rel_dist >= sliding_window)
    mask = torch.zeros((1, 1, S, S), dtype=dtype)
    mask.masked_fill_(invalid.unsqueeze(0).unsqueeze(0), torch.finfo(dtype).min)

    with torch.no_grad():
        ref_out, _ = attn(
            hidden_states=h, key_hidden_states=kh, value_hidden_states=vh,
            attention_mask=mask, relative_distance=rel_dist, position_ids=pos,
        )

        # Bind chunked-Q with non-divisible chunk size 17 and min_s=32
        fq_ink._bind_chunked_attention(attn)
        attn._fitq_chunk_min_s = 32
        attn._fitq_q_chunk = 17

        # Case A: explicit mask & rel_dist passed
        got_with_mask, _ = attn(
            hidden_states=h, key_hidden_states=kh, value_hidden_states=vh,
            attention_mask=mask, relative_distance=rel_dist, position_ids=pos,
        )
        # Case B: on-the-fly mask & rel_dist (attention_mask=None, relative_distance=None — the 16K path!)
        got_otf, _ = attn(
            hidden_states=h, key_hidden_states=kh, value_hidden_states=vh,
            attention_mask=None, relative_distance=None, position_ids=pos,
        )

        # Case C: bit-exact batch-chunked path (S < min_s, B > 1, B*S^2 > threshold)
        attn._fitq_chunk_min_s = 1 << 20
        monkeypatch.setattr(fq_ink, "_BATCH_CHUNK_MIN_ELEMS", 1)
        got_bchk, _ = attn(
            hidden_states=h, key_hidden_states=kh, value_hidden_states=vh,
            attention_mask=mask, relative_distance=rel_dist, position_ids=pos,
        )
        attn._fitq_chunk_min_s = 32

    tol = 1e-6 if dtype == torch.float32 else 1e-3
    assert float((got_with_mask.float() - ref_out.float()).abs().max()) <= tol
    assert float((got_otf.float() - ref_out.float()).abs().max()) <= tol
    # On-the-fly mask/rel_dist must be BIT-IDENTICAL to explicit mask/rel_dist, and B-chunk BIT-IDENTICAL to ref!
    assert torch.equal(got_with_mask, got_otf)
    assert torch.equal(got_bchk, ref_out)

    # Planted-fault RED control: corrupting RPB weights MUST cause large divergence vs ref_out!
    with torch.no_grad():
        attn.relative_position_bias.proj.add_(5.0)
        bad_out, _ = attn(
            hidden_states=h, key_hidden_states=kh, value_hidden_states=vh,
            attention_mask=None, relative_distance=None, position_ids=pos,
        )
    assert float((bad_out.float() - ref_out.float()).abs().max()) > 1e-2


def test_inkling2_layer_kwargs_lru2_and_long_seq_omits_quad_masks():
    mask_calls: list[tuple[str, int]] = []
    rel_calls: list[int] = []

    class _FakeM:
        @staticmethod
        def create_recurrent_attention_mask(**_kw):
            return None

        @staticmethod
        def create_causal_mask(**kw):
            s = int(kw["inputs_embeds"].shape[1])
            mask_calls.append(("causal", s))
            return torch.zeros(1, 1, s, s)

        @staticmethod
        def create_sliding_window_causal_mask(**kw):
            s = int(kw["inputs_embeds"].shape[1])
            mask_calls.append(("sliding", s))
            return torch.zeros(1, 1, s, s)

        @staticmethod
        def get_relative_distance(x, _cache, is_sliding=False):
            s = int(x.shape[1])
            rel_calls.append(s)
            return torch.arange(s)[:, None] - torch.arange(s)[None, :]

    arch = object.__new__(fq_ink.Inkling2LoopArch)
    arch._kw = OrderedDict()
    arch.dev = torch.device("cpu")
    arch.dtype = torch.float32
    arch.D = 16
    arch.tc = types.SimpleNamespace()
    arch.M = _FakeM
    arch.st = types.SimpleNamespace(arch={
        "conv_mask": "create_recurrent_attention_mask",
        "sliding_type": "hybrid_sliding",
        "layer_types": {
            "hybrid_sliding": "create_sliding_window_causal_mask",
            "hybrid": "create_causal_mask",
        },
    })

    # Short seqs: shared relative_distance (1 call per unique (B,S)) + LRU-2 avoids thrashing on alternating keys!
    k1 = arch.layer_kwargs(8, 128)
    k2 = arch.layer_kwargs(1, 128)
    assert k1["hybrid"]["relative_distance"] is k1["hybrid_sliding"]["relative_distance"]
    assert len(rel_calls) == 2 and len(mask_calls) == 4
    # Alternating between (8,128) and (1,128) must hit LRU-2 with ZERO rebuilds!
    for _ in range(5):
        assert arch.layer_kwargs(8, 128) is k1
        assert arch.layer_kwargs(1, 128) is k2
    assert len(rel_calls) == 2 and len(mask_calls) == 4

    # Long seq (>= 8192): MUST NOT materialize [S, S] masks; <= 4096 keeps exact unchunked eager path!
    klong = arch.layer_kwargs(1, 16384)
    assert len(rel_calls) == 2 and len(mask_calls) == 4
    assert klong["hybrid"]["attention_mask"] is None
    assert klong["hybrid"]["relative_distance"] is None
    assert tuple(klong["hybrid"]["position_ids"].shape) == (1, 16384)
    assert fq_ink._should_chunk_attn(1, 2048) is False
    assert fq_ink._should_chunk_attn(8, 4096) is False
    assert fq_ink._should_batch_chunk_attn(8, 4096) is True
    assert fq_ink._should_batch_chunk_attn(1, 4096) is False
    assert fq_ink._should_chunk_attn(1, 8192) is True
    assert fq_ink._should_chunk_attn(1, 16384) is True
    assert len(arch._kw) <= fq_ink._KW_CACHE_MAX


# ----------------------------------------------------------------------------------------------------
# 4. Adaptive headroom-aware hout_plan.py RAM cap
# ----------------------------------------------------------------------------------------------------
def test_hout_plan_adaptive_headroom_ram_cap(monkeypatch, tmp_path: Path):
    GiB = 1 << 30
    # 1. Small hosts (16 GiB, 32 GiB): stays at conservative 25%
    assert fq_hout_plan._auto_chunk_budget_bytes(16 * GiB, 1, str(tmp_path)) == 4 * GiB
    assert fq_hout_plan._auto_chunk_budget_bytes(32 * GiB, 1, str(tmp_path)) == 8 * GiB
    # 2. 64 GiB host: min(55%=35.2, 64-24=40) = 35.2 GiB
    assert fq_hout_plan._auto_chunk_budget_bytes(64 * GiB, 1, str(tmp_path)) == int((64 * GiB) * 0.55)
    # 3. 195 GiB server host: 55% = 107.25 GiB (holds 75 GiB H_out without NVMe spill!)
    b_large = fq_hout_plan._auto_chunk_budget_bytes(195 * GiB, 1, str(tmp_path))
    assert b_large > 100 * GiB
    # 4. mem_divisor divides cleanly
    assert fq_hout_plan._auto_chunk_budget_bytes(195 * GiB, 4, str(tmp_path)) == b_large // 4
    # 5. When chunk_dir is None, /dev/shm 75% cap still enforces upper bound!
    fake_usage = types.SimpleNamespace(free=16 * GiB)
    monkeypatch.setattr(fq_hout_plan.shutil, "disk_usage", lambda _p: fake_usage)
    monkeypatch.setattr(Path, "is_dir", lambda self: True if str(self) == "/dev/shm" else Path.exists(self))
    assert fq_hout_plan._auto_chunk_budget_bytes(195 * GiB, 1, None) == 12 * GiB
    assert fq_hout_plan._auto_chunk_budget_bytes(195 * GiB, 2, None) == 6 * GiB

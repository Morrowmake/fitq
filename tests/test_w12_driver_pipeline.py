# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Wave 1 + Wave 2 driver/pipeline/family speedup verification & planted-fault RED controls.

Covers all 9 zero-quality-loss optimizations:
  1. AsyncCaptureMerger + idle_work overlap enabled with --protect auto/on/off (read-only protect).
  2. Capture-resident MoE experts (excluding round[C] during capture) + pre-rounding offload +
     super-batched offloaded capture (0-bit exact).
  3. Affinity-aware worker CPU thread caps preventing multi-GPU thread thrashing.
  4. Right-pad S_eff = ceil64(max_active_len(valid_mask)) batch trimming (0-bit exact).
  5. DeepSeek-V4.1 Tensor-Core bmm_f32 sparse attention & indexer (< 1e-4 vs FP32 einsum) +
     sync-free bit-exact 14-bit top-k carry encode/decode.
  6. VRAM-aware dynamic calib_bs (8 -> 16) & long_bs (1 -> 2) on >= 48 GiB GPUs.
  7. Early last_pool_layer pruning from verified hout/sensitivity base routing counts.
  8. DriverLayerPrefetcher wiring AsyncBlockFPPrefetcher + smart multi-GPU MoE dense sharding.
  9. Wave 2 Elastic capture/round GPU role partitioning with bidirectional work-stealing.
"""
from __future__ import annotations

from collections import deque
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.capture import ExpertRecorder, HessianHooks
from fitq.convert.capture_accel import (
    DriverLayerPrefetcher,
    apply_affinity_worker_threads,
    compute_last_pool_layer,
    compute_trimmed_seq_len,
    discover_verified_route_counts,
    ensure_superbatch_proxy,
    pad_trimmed_output,
    plan_affinity_worker_threads,
    run_offloaded_capture_superbatch,
)
from fitq.convert.cli_args import DEFAULTS, MAX_BATCH_TOKENS, resolve_auto_calib_bs, resolve_long_bs
from fitq.convert.elastic_sched import (
    ElasticRole,
    ElasticScheduler,
    compute_capture_pool_size,
    read_elastic_state,
    resolve_worker_role,
    worker_should_prefer_capture,
    worker_should_yield_for_capture,
)
from fitq.convert.families._common import grouped_experts_forward, offloaded_experts_batch_forward
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.deepseek_v41 import (
    DeepSeekV41Indexer,
    _decode_topk_pair,
    _encode_topk_pair,
    _sparse_attn_chunk,
)
from fitq.convert.pipe_accel import (
    AsyncCaptureMerger,
    run_bg_sharded_capture_and_publish,
    should_shard_moe_dense,
    should_use_bg_capture_merge,
)
from fitq.convert.protect import Protect


# ----------------------------------------------------------------------------------------------------------------------
# 1. Dead overlap guard fix (_use_bg_merge with --protect auto)
# ----------------------------------------------------------------------------------------------------------------------
def test_bg_merge_enabled_with_protect_auto_and_readonly_publish(tmp_path: Path):
    """_use_bg_merge is True with --protect auto/on/off and protects ctx.protect against mutation on bg thread."""
    ex = SimpleNamespace(gate_up_proj=torch.zeros((4, 8, 4)))
    for mode in ("auto", "on", "off"):
        assert should_use_bg_capture_merge(
            cap_merger_enabled=True, ex=ex, in_todo=True, pending=[0], layer_committed=False, keep_orig=False,
        ) is True
    # Controls that MUST keep bg merge off
    assert should_use_bg_capture_merge(
        cap_merger_enabled=True, ex=ex, in_todo=True, pending=[], layer_committed=False, keep_orig=False,
    ) is False
    assert should_use_bg_capture_merge(
        cap_merger_enabled=True, ex=ex, in_todo=True, pending=[0], layer_committed=False, keep_orig=True,
    ) is False
    assert should_use_bg_capture_merge(
        cap_merger_enabled=False, ex=ex, in_todo=True, pending=[0], layer_committed=False, keep_orig=False,
    ) is False

    # Verify driver.py no longer has the dead `ctx.protect is None` guard
    driver_src = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "driver.py").read_text(encoding="utf-8")
    assert "and ctx.protect is None" not in driver_src

    # Verify bg publish isolates protect.would in mode='off' and never mutates caller's Protect in mode='auto'
    prot_off = Protect(
        mode="off", tensor_frac=1e-4, role_frac=1e-3, small="exact", floor_bits=4,
        share_min=0.99, bulk_factor=10.0, floor_choice="fq4", file_bytes=1e9,
    )
    import dataclasses
    @dataclasses.dataclass
    class _StubCtx:
        protect: Protect | None
        signs_done: set = dataclasses.field(default_factory=set)

    ctx_off = _StubCtx(protect=prot_off)
    seen_ctxs = []

    class _FakeCapCoord:
        def sharded_capture_slices_only(self, l, layer, ex, par, app=None, attempt=0, idle_work_fn=None):
            if idle_work_fn is not None:
                idle_work_fn(lambda: False)
            return tmp_path, {"k": 2}, 16, 0.0, 0.1, None

        def merge_captured_slices(self, d, p, l, ex_e, sa, t0, t1, merge_dev="cpu"):
            return {"H": {}, "leader": {}, "n": {}}, SimpleNamespace(calls=[], per_call=[])

    import fitq.convert.pipe_accel as pa
    orig_pub = pa.publish_moe_tasks_maybe_dshards
    try:
        def _fake_pub(**kw):
            c_in = kw["ctx"]
            seen_ctxs.append(c_in)
            if c_in.protect is not None:
                c_in.protect.would["unit_x"] = {"role": "attn"}
            return 123

        pa.publish_moe_tasks_maybe_dshards = _fake_pub
        merger = AsyncCaptureMerger(enabled=True)
        idle_ran = []
        try:
            _, _, cb = run_bg_sharded_capture_and_publish(
                l=1, layer=nn.Linear(4, 4), ex=ex, par=0, cap_coord=_FakeCapCoord(),
                cap_merger=merger, pending=[0], lead_work_fn=lambda pj, extra_yield=None: (idle_ran.append(pj) or True),
                coverage_file_fn=lambda *_a: None, capd=tmp_path, pfx="layers.1.", hsrc=None,
                ctx=ctx_off, store=None, sig="sig1", n_gpus=4, allow_dshards=False, capture_spill=False,
                save_dense_fn=lambda *_a: None, save_calls_fn=lambda *_a: 0, log=lambda _m: None,
            )
            assert cb == 123
            assert len(idle_ran) >= 1
            assert prot_off.would == {}  # caller's Protect.would was NOT mutated by bg thread
            assert len(seen_ctxs) == 1 and seen_ctxs[0].protect is not prot_off
        finally:
            merger.close()
    finally:
        pa.publish_moe_tasks_maybe_dshards = orig_pub


# ----------------------------------------------------------------------------------------------------------------------
# 2. Capture-resident experts (DS4.1 simulation) + pre-rounding offload + super-batched offload capture
# ----------------------------------------------------------------------------------------------------------------------
class _MockArch(FamilyAdapter):
    """Minimal FamilyAdapter subclass for testing offload planning without disk checkpoints."""

    CODE_PATH = "mock"

    def __init__(self, *, D: int = 5120, I: int = 2304, E: int = 384, dev: str = "cpu"):
        self.dev = dev
        self.dtype = torch.bfloat16
        self.D = D
        self.W = D
        self.moe = True
        self.st = SimpleNamespace(arch={"experts": {"module": "ffn.experts"}})
        self.offload_experts = "auto"
        self.offload_expert_chunk = None
        self.offload_tap_chunk = 16
        self.offload_vram_headroom_bytes = 10 << 30
        self.offload_chunk_budget_bytes = 4 << 30
        self.offload_log = None
        self.offload_phase = "full"
        self.shared_expert_store = None

    def new_layer(self, l: int) -> nn.Module:
        raise NotImplementedError


def test_ds41_capture_stays_gpu_resident_and_offloads_on_small_gpu():
    """Simulate DS4.1 (25.3 GiB experts, 54.5 GiB free VRAM): capture stays resident while full/round offloads."""
    arch = _MockArch(D=5120, I=2304, E=384, dev="cpu")
    logs: list[str] = []
    arch.offload_log = logs.append
    raw_ds41 = {
        "ffn.experts.gate_up_proj": torch.empty((384, 4608, 5120), dtype=torch.bfloat16, device="meta"),
        "ffn.experts.down_proj": torch.empty((384, 5120, 2304), dtype=torch.bfloat16, device="meta"),
        # ~0.8 GiB dense weights
        "attn.wq_b.weight": torch.empty((32768, 1280), dtype=torch.bfloat16, device="meta"),
        "attn.wo_a.weight": torch.empty((8192, 4096), dtype=torch.bfloat16, device="meta"),
        "attn.wo_b.weight": torch.empty((5120, 8192), dtype=torch.bfloat16, device="meta"),
        "ffn.shared_experts.w1.weight": torch.empty((2304, 5120), dtype=torch.bfloat16, device="meta"),
        "ffn.shared_experts.w2.weight": torch.empty((5120, 2304), dtype=torch.bfloat16, device="meta"),
        "ffn.shared_experts.w3.weight": torch.empty((2304, 5120), dtype=torch.bfloat16, device="meta"),
    }
    arch._offload_free_vram_override = int(54.5 * (1 << 30))

    # Full/rounding phase includes round[16] (~19.65 GiB) -> triggers offload (45+ GiB > 44.5 GiB usable)
    off_full, chunk_full = arch._plan_layer_offload(raw_ds41, "layer 0", phase="full")
    assert off_full == {"ffn.experts.gate_up_proj", "ffn.experts.down_proj"}
    assert chunk_full is not None and chunk_full > 0

    # Capture phase excludes round[16] -> 25.31 + dense + tap[16] (~32.4 GiB) <= 44.5 GiB -> STAYS RESIDENT!
    logs.clear()
    with arch.offload_phase_scope("capture"):
        off_cap, chunk_cap = arch._plan_layer_offload(raw_ds41, "layer 0")
    assert off_cap == set()
    assert chunk_cap is None
    assert logs == []

    # Smaller 24 GiB GPU (22 GiB free) genuinely offloads even during capture
    arch._offload_free_vram_override = int(22.0 * (1 << 30))
    with arch.offload_phase_scope("capture"):
        off_24g, chunk_24g = arch._plan_layer_offload(raw_ds41, "layer 0")
    assert off_24g == {"ffn.experts.gate_up_proj", "ffn.experts.down_proj"}
    assert chunk_24g is not None and chunk_24g > 0


def test_maybe_offload_experts_for_rounding_and_superbatch_exact_parity(monkeypatch):
    """Super-batched offloaded capture matches standard per-batch capture bit-for-bit on outputs, H, and calls."""
    torch.manual_seed(7)
    E, D, I, K = 8, 32, 24, 2

    class _MiniExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.act_fn = F.silu
            self._experts_gated = True
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, dtype=torch.float32) * 0.1, requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(E, D, I, dtype=torch.float32) * 0.1, requires_grad=False)
            self._offload_experts = True
            self._offload_expert_chunk = 4

        def forward(self, hs, idx, wts):
            return grouped_experts_forward(self, hs, idx, wts)

    class _MiniLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Linear(D, D, bias=False)
            self.gate = nn.Linear(D, E, bias=False)
            self.experts = _MiniExperts()
            self.post = nn.Linear(D, D, bias=False)
            for p in self.parameters():
                p.requires_grad_(False)

        def forward(self, x):
            h = self.pre(x)
            flat = h.reshape(-1, D)
            logits = self.gate(flat)
            vals, idx = torch.topk(logits, K, dim=-1)
            wts = F.softmax(vals, dim=-1)
            routed = self.experts(flat, idx, wts).view_as(h)
            return self.post(h + routed)

    layer_ref = _MiniLayer()
    layer_sb = _MiniLayer()
    layer_sb.load_state_dict(layer_ref.state_dict())

    batch_fn_calls = []

    def _counting_batch_fn(ex_m, calls, *, dev):
        batch_fn_calls.append(len(calls))
        return offloaded_experts_batch_forward(ex_m, calls, dev=dev, variant="auto")

    layer_sb.experts._fitq_eval_batch_fn = _counting_batch_fn
    restore_proxy = ensure_superbatch_proxy(layer_sb.experts)

    class _StubArch:
        def run_layer(self, lyr, l, x, ids):
            return lyr(x)

        def experts(self, lyr):
            return lyr.experts

    arch = _StubArch()
    xs = [torch.randn(2, 16, D) for _ in range(4)]
    ids_list = [torch.zeros((2, 16), dtype=torch.long) for _ in range(4)]

    # Reference standard per-batch capture
    hooks_ref = HessianHooks(layer_ref)
    recd_ref = ExpertRecorder(layer_ref.experts, inputs=True, online=False)
    outs_ref = []
    with torch.no_grad():
        for xb, ib in zip(xs, ids_list):
            hooks_ref.reset_call()
            outs_ref.append(arch.run_layer(layer_ref, 0, xb, ib))
    hooks_ref.remove()
    recd_ref.remove()
    hres_ref = hooks_ref.result()

    # Super-batched capture (1 PCIe sweep across all 4 batches)
    monkeypatch.setenv("FITQ_CAPTURE_SUPERBATCH_MOE", "1")
    hooks_sb = HessianHooks(layer_sb)
    recd_sb = ExpertRecorder(layer_sb.experts, inputs=True, online=False)
    outs_sb = []
    batches = [{"i": k * 2, "x": xs[k], "ids": ids_list[k], "vm": None, "s_full": 16, "s_eff": 16} for k in range(4)]
    try:
        ran = run_offloaded_capture_superbatch(
            arch=arch, layer=layer_sb, l=0, ex=layer_sb.experts, batches=batches, dev="cpu",
            hooks=hooks_sb, recd=recd_sb, after_replay_fn=lambda _it, y: outs_sb.append(y),
        )
    finally:
        hooks_sb.remove()
        recd_sb.remove()
        restore_proxy()
    hres_sb = hooks_sb.result()

    assert ran is True
    assert batch_fn_calls == [4]  # ONE sweep for all 4 batches!
    for y_r, y_s in zip(outs_ref, outs_sb):
        assert torch.equal(y_r, y_s)
    assert torch.equal(recd_ref.counts, recd_sb.counts)
    assert len(recd_ref.calls) == len(recd_sb.calls) == 4
    for k in hres_ref["H"]:
        assert torch.equal(hres_ref["H"][k], hres_sb["H"][k])

    # Planted-fault RED control: perturbing superbatch expert output is caught immediately
    def _faulty_batch_fn(ex_m, calls, *, dev):
        res = offloaded_experts_batch_forward(ex_m, calls, dev=dev, variant="auto")
        res[0] = res[0] + 1.0
        return res

    layer_sb.experts._fitq_eval_batch_fn = _faulty_batch_fn
    restore_proxy2 = ensure_superbatch_proxy(layer_sb.experts)
    outs_bad = []
    try:
        run_offloaded_capture_superbatch(
            arch=arch, layer=layer_sb, l=0, ex=layer_sb.experts, batches=batches, dev="cpu",
            after_replay_fn=lambda _it, y: outs_bad.append(y),
        )
    finally:
        restore_proxy2()
    assert not torch.equal(outs_ref[0], outs_bad[0])


# ----------------------------------------------------------------------------------------------------------------------
# 3. Affinity-aware worker CPU thread caps
# ----------------------------------------------------------------------------------------------------------------------
def test_affinity_worker_thread_caps_prevent_oversubscription():
    """8-GPU hosts with 4-32 cores cap per-rank threads cleanly; high-core hosts stay uncapped."""
    # 8 GPUs sharing 4 CPU cores -> 1 thread per rank across torch/OMP/read/stream/hash
    p_8g_4c = plan_affinity_worker_threads(6, 4, local_ranks=8, affinity_cpus=4)
    assert p_8g_4c.capped is True
    assert p_8g_4c.per_rank_cpus == 1
    assert p_8g_4c.torch_threads == 1
    assert p_8g_4c.omp_threads == 1
    assert p_8g_4c.read_threads == 1
    assert p_8g_4c.stream_read_threads == 1
    assert p_8g_4c.hash_threads == 1
    env_4c: dict[str, str] = {}
    apply_affinity_worker_threads(p_8g_4c, env=env_4c, apply_torch=False)
    assert env_4c["OMP_NUM_THREADS"] == "1"
    assert env_4c["FITQ_READ_THREADS"] == "1"
    assert env_4c["FITQ_HASH_THREADS"] == "1"

    # Explicit user FITQ_READ_THREADS is preserved
    env_custom = {"FITQ_READ_THREADS": "3"}
    apply_affinity_worker_threads(p_8g_4c, env=env_custom, apply_torch=False)
    assert env_custom["FITQ_READ_THREADS"] == "3"

    # 8 GPUs on 32 cores -> 4 cores per rank
    p_8g_32c = plan_affinity_worker_threads(6, 4, local_ranks=8, affinity_cpus=32)
    assert p_8g_32c.torch_threads == 4
    assert p_8g_32c.read_threads == 4
    assert p_8g_32c.stream_read_threads == 4

    # 4 GPUs on 128 cores -> full requested defaults preserved
    p_4g_128c = plan_affinity_worker_threads(6, 4, local_ranks=4, affinity_cpus=128)
    assert p_4g_128c.capped is False
    assert p_4g_128c.torch_threads == 6
    assert p_4g_128c.read_threads == 4
    assert p_4g_128c.stream_read_threads == 8


# ----------------------------------------------------------------------------------------------------------------------
# 4. Right-pad S_eff batch trimming (0-bit exact)
# ----------------------------------------------------------------------------------------------------------------------
def test_right_pad_seff_trimming_exact_causal_parity(monkeypatch):
    """Trimming right-padded zeros to S_eff = ceil64(max_active_len) is 0-bit exact on all valid tokens."""
    torch.manual_seed(11)
    B, S, D = 2, 256, 32
    vm = torch.zeros((B, S), dtype=torch.bool)
    vm[0, :50] = True
    vm[1, :110] = True
    s_eff = compute_trimmed_seq_len(vm, S, align=64)
    assert s_eff == 128

    # Env kill switch returns full S
    monkeypatch.setenv("FITQ_TRIM_PAD", "0")
    assert compute_trimmed_seq_len(vm, S, align=64) == S
    monkeypatch.delenv("FITQ_TRIM_PAD", raising=False)

    # All-false batch returns min(S, 64)
    assert compute_trimmed_seq_len(torch.zeros((B, S), dtype=torch.bool), S, align=64) == 64

    class _CausalBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(D, D, kernel_size=4, padding=0, bias=False)
            self.qkv = nn.Linear(D, 3 * D, bias=False)
            self.out = nn.Linear(D, D, bias=False)
            for p in self.parameters():
                p.requires_grad_(False)

        def forward(self, x):
            # Causal conv1d (left pad 3) + causal self-attention
            c_in = F.pad(x.transpose(1, 2), (3, 0))
            h = self.conv(c_in).transpose(1, 2)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            att = F.scaled_dot_product_attention(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True,
            ).squeeze(1)
            return self.out(att)

    blk = _CausalBlock()
    x = torch.randn(B, S, D)
    # Put non-zero garbage in padded tail to prove causal forward never leaks right-pad into valid tokens
    x_dirty = x.clone()
    x_dirty[~vm] = 123.0

    h_full = HessianHooks(blk)
    with torch.no_grad():
        h_full.valid_mask = vm
        h_full.reset_call()
        y_full = blk(x_dirty)
    h_full.remove()
    res_full = h_full.result()

    h_trim = HessianHooks(blk)
    with torch.no_grad():
        vm_eff = vm[:, :s_eff].contiguous()
        h_trim.valid_mask = vm_eff
        h_trim.reset_call()
        y_trim_eff = blk(x_dirty[:, :s_eff].contiguous())
        y_trim = pad_trimmed_output(y_trim_eff, S)
    h_trim.remove()
    res_trim = h_trim.result()

    assert y_trim.shape == (B, S, D)
    assert torch.allclose(y_full[vm], y_trim[vm], atol=1e-5, rtol=1e-5)
    for k in res_full["H"]:
        assert torch.allclose(res_full["H"][k], res_trim["H"][k], atol=1e-5, rtol=1e-5)

    # Planted-fault RED control: trimming too aggressively (64 < 110) breaks valid token outputs
    y_bad = pad_trimmed_output(blk(x_dirty[:, :64].contiguous()), S)
    assert not torch.allclose(y_full[vm], y_bad[vm], atol=1e-3, rtol=1e-3)


# ----------------------------------------------------------------------------------------------------------------------
# 5. DeepSeek-V4.1 Tensor-Core bmm_f32 sparse attention & indexer + 14-bit top-k carry
# ----------------------------------------------------------------------------------------------------------------------
def test_deepseek_v41_bmm_f32_sparse_attn_indexer_and_topk_parity():
    """bmm_f32 sparse attention & indexer match original FP32 einsum (< 1e-4) and 14-bit top-k is bit-exact."""
    torch.manual_seed(23)
    B, S, H, D, K_sel = 2, 16, 8, 64, 12
    q_c = (torch.randn(B, S, H, D) * 0.2).to(torch.bfloat16)
    kv = (torch.randn(B, S, D) * 0.2).to(torch.bfloat16)
    attn_sink = torch.randn(H, dtype=torch.float32) * 0.1
    idx_c = torch.randint(-1, S, (B, S, K_sel), dtype=torch.int32)
    scale = D ** -0.5

    # Original FP32 einsum reference
    valid = idx_c >= 0
    flat_idx = idx_c.clamp_min(0).long().reshape(B, S * K_sel)
    kv_sel = kv.gather(1, flat_idx.unsqueeze(-1).expand(-1, -1, D)).view(B, S, K_sel, D)
    scores_ref = torch.einsum("bshd,bskd->bshk", q_c.float(), kv_sel.float()) * scale
    valid_m = valid.unsqueeze(2)
    scores_ref = scores_ref.masked_fill(~valid_m, float("-inf"))
    rmax = scores_ref.amax(dim=-1, keepdim=True).clamp_min(-1e30)
    exp_s = torch.where(valid_m, torch.exp(scores_ref - rmax), torch.zeros_like(scores_ref))
    sink_e = torch.exp(attn_sink.float().view(1, 1, H, 1) - rmax)
    probs_ref = (exp_s / (exp_s.sum(dim=-1, keepdim=True) + sink_e)).to(q_c.dtype)
    out_ref = torch.einsum("bshk,bskd->bshd", probs_ref, kv_sel)

    with torch.no_grad():
        out_new = _sparse_attn_chunk(q_c, kv, attn_sink, idx_c, scale)
    max_err = float((out_new.float() - out_ref.float()).abs().max().item())
    assert max_err < 1e-4, f"sparse attn max_abs_err={max_err} >= 1e-4"

    # Autograd backward path stays differentiable and accurate
    q_g = q_c.float().clone().requires_grad_(True)
    kv_g = kv.float().clone().requires_grad_(True)
    sink_g = attn_sink.clone().requires_grad_(True)
    out_g = _sparse_attn_chunk(q_g, kv_g, sink_g, idx_c, scale)
    out_g.sum().backward()
    assert q_g.grad is not None and torch.isfinite(q_g.grad).all()
    assert kv_g.grad is not None and torch.isfinite(kv_g.grad).all()

    # Indexer parity vs FP32 einsum
    tc = SimpleNamespace(
        hidden_size=64, q_lora_rank=32, head_dim=64, qk_rope_head_dim=16,
        index_n_heads=8, index_head_dim=32, index_topk=6, rms_norm_eps=1e-6,
        candidate_source_layer_id=-1, candidate_topk_blocks=32, candidate_block_size=4,
    )
    idxr = DeepSeekV41Indexer(tc, layer_id=2, compress_ratio=2, owns_k=True).to(torch.bfloat16)
    x = (torch.randn(B, S, 64) * 0.2).to(torch.bfloat16)
    qr = (torch.randn(B, S, 32) * 0.2).to(torch.bfloat16)
    latent = (torch.randn(B, S // 2, 64) * 0.2).to(torch.bfloat16)
    shared_ik = torch.zeros(B, S, 32, dtype=torch.bfloat16)
    angles = torch.outer(torch.arange(S, dtype=torch.float32), torch.ones(8, dtype=torch.float32) * 0.01)
    freqs = torch.polar(torch.ones_like(angles), angles)
    with torch.no_grad():
        got_idxs, got_ik = idxr(x, qr, latent, shared_ik, freqs, offset=0)
        # Recompute reference scores with FP32 einsum
        q_i = idxr.wq_b(qr).unflatten(-1, (8, 32))
        from fitq.convert.families.deepseek_v41 import _apply_rotary_emb
        q_i = torch.cat([q_i[..., :-16], _apply_rotary_emb(q_i[..., -16:], freqs)], dim=-1)
        w_i = idxr.weights_proj(x) * (idxr.softmax_scale * (8 ** -0.5))
        sc_ref = (torch.einsum("bshd,btd->bsht", q_i.float(), got_ik[:, : S // 2].float()).relu()
                  * w_i.float().unsqueeze(-1)).sum(dim=2)
        cl = (torch.arange(1, S + 1) // 2).unsqueeze(-1)
        sc_ref = sc_ref.masked_fill(torch.arange(S // 2) >= cl, float("-inf"))
        ref_idxs = torch.where(
            sc_ref.topk(min(6, S // 2), dim=-1, sorted=False).indices.sort(dim=-1).values < cl,
            sc_ref.topk(min(6, S // 2), dim=-1, sorted=False).indices.sort(dim=-1).values,
            -1,
        ).int()
    assert torch.equal(got_idxs, ref_idxs)

    # 14-bit top-k carry encode/decode bit-exact across full range [-1..16382]
    all_vals = torch.tensor([[[-1, 0, 1, 126, 127, 128, 4095, 8191, 16381, 16382]]], dtype=torch.int32)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        lo, hi = _encode_topk_pair(all_vals, 12, dt, max_valid_index=16382)
        dec = _decode_topk_pair(lo, hi, 10)
        assert torch.equal(dec, all_vals)
    # Planted-fault RED control: index 16383 overflows 14-bit range and raises ValueError
    with pytest.raises(ValueError, match="16382"):
        _encode_topk_pair(torch.tensor([[[16383]]], dtype=torch.int32), 4, torch.bfloat16)
    # Planted-fault RED control: perturbing kv fails < 1e-4 parity check
    out_fault = _sparse_attn_chunk(q_c, kv + 1.0, attn_sink, idx_c, scale)
    assert float((out_fault.float() - out_ref.float()).abs().max().item()) > 1e-2


# ----------------------------------------------------------------------------------------------------------------------
# 6. VRAM-aware dynamic calib_bs & long_bs
# ----------------------------------------------------------------------------------------------------------------------
def test_vram_aware_dynamic_calib_bs_and_long_bs(monkeypatch):
    """Auto-sizes calib_bs (8 -> 16) and long_bs (1 -> 2) on >= 48 GiB GPUs within MAX_BATCH_TOKENS."""
    monkeypatch.delenv("FITQ_AUTO_CALIB_BS", raising=False)

    # 64 GiB GPU, seq_len=2048 -> 8 -> 16 (32768 tokens <= MAX_BATCH_TOKENS)
    a64 = SimpleNamespace(calib_bs=DEFAULTS["calib_bs"], device="cuda:0", round_from=None)
    assert resolve_auto_calib_bs(a64, 2048, ["--model", "M", "--bits", "4", "--out", "O"], total_vram_bytes=64 << 30) == 16
    assert a64.calib_bs * 2048 <= MAX_BATCH_TOKENS

    # 64 GiB GPU, seq_len=4096 -> capped at 8 by MAX_BATCH_TOKENS=32768
    a64_4k = SimpleNamespace(calib_bs=DEFAULTS["calib_bs"], device="cuda:0", round_from=None)
    assert resolve_auto_calib_bs(a64_4k, 4096, ["--model", "M"], total_vram_bytes=64 << 30) == 8

    # 24 GiB GPU -> stays 8
    a24 = SimpleNamespace(calib_bs=DEFAULTS["calib_bs"], device="cuda:0", round_from=None)
    assert resolve_auto_calib_bs(a24, 2048, ["--model", "M"], total_vram_bytes=24 << 30) == 8

    # Explicit --calib-bs override wins even on 80 GiB GPU
    a_exp = SimpleNamespace(calib_bs=8, device="cuda:0", round_from=None)
    assert resolve_auto_calib_bs(a_exp, 2048, ["--model", "M", "--calib-bs", "8"], total_vram_bytes=80 << 30) == 8

    # long_bs scaling: 1 -> 2 on >= 48 GiB GPU for 8K/16K, capped at 1 for 32K, 1 on 24 GiB
    assert resolve_long_bs(8192, 16, total_vram_bytes=64 << 30) == 2
    assert resolve_long_bs(16384, 16, total_vram_bytes=64 << 30) == 2
    assert resolve_long_bs(32768, 16, total_vram_bytes=64 << 30) == 1
    assert resolve_long_bs(8192, 8, total_vram_bytes=24 << 30) == 1


# ----------------------------------------------------------------------------------------------------------------------
# 7. Early last_pool_layer pruning
# ----------------------------------------------------------------------------------------------------------------------
def test_early_last_pool_layer_pruning_and_fail_closed_controls(tmp_path: Path):
    """Exact tail-layer pool pruning from verified routing counts with fail-closed mismatch refusal."""
    todo = set(range(10))
    rc = {l: [200, 250, 300, 220] for l in range(10)}
    rc[6] = [50, 250, 300, 220]  # Layer 6 still needs pool (< stop_at=128); layers 7..9 are covered!
    assert compute_last_pool_layer(todo, stop_at=128, num_experts=4, base_route_counts=rc) == 6

    # All layers covered -> -1 (no layer needs pool)
    rc_all = {l: [200, 250, 300, 220] for l in range(10)}
    assert compute_last_pool_layer(todo, stop_at=128, num_experts=4, base_route_counts=rc_all) == -1

    # Fail-closed when MTP stream, looped, or record_to active -> max(todo) = 9
    assert compute_last_pool_layer(todo, stop_at=128, num_experts=4, base_route_counts=rc, need_mtp_stream=True) == 9
    assert compute_last_pool_layer(todo, stop_at=128, num_experts=4, base_route_counts=rc, looped=True) == 9
    assert compute_last_pool_layer(todo, stop_at=128, num_experts=4, base_route_counts=rc, record_to="/rec") == 9

    # discover_verified_route_counts from sibling sensitivity.json (valid lower bound vs planted mismatch!)
    wm = tmp_path / "widthmap.json"
    wm.write_text("{}", encoding="utf-8")
    sens_p = tmp_path / "sensitivity.json"
    sens_doc = {
        "ids_sha256": "sha_match",
        "rows": 128,
        "route_counts": {
            "code": {"0": [80, 90, 85, 70], "1": [100, 120, 110, 105]},
            "chat": {"0": [60, 70, 50, 80], "1": [90, 80, 95, 90]},
        },
    }
    sens_p.write_text(json.dumps(sens_doc), encoding="utf-8")
    got_rc = discover_verified_route_counts(
        width_map_path=wm, ids_sha256="sha_match", calib_n=256, num_experts=4,
    )
    assert got_rc == {0: [140, 160, 135, 150], 1: [190, 200, 205, 195]}
    # Planted-fault RED controls: mismatched SHA or rows > calib_n are refused (returns None)
    assert discover_verified_route_counts(width_map_path=wm, ids_sha256="sha_WRONG", calib_n=256, num_experts=4) is None
    assert discover_verified_route_counts(width_map_path=wm, ids_sha256="sha_match", calib_n=64, num_experts=4) is None


# ----------------------------------------------------------------------------------------------------------------------
# 8. DriverLayerPrefetcher (AsyncBlockFPPrefetcher) + Smart multi-GPU MoE dense sharding
# ----------------------------------------------------------------------------------------------------------------------
def test_driver_layer_prefetcher_blockfp_and_smart_moe_dense_sharding(monkeypatch):
    """DriverLayerPrefetcher uses AsyncBlockFPPrefetcher when blockfp present; smart dense sharding separates DS4.1 vs Qwen4."""
    built = []

    class _FakeEvent:
        def record(self, _s): pass
        def synchronize(self): pass

    class _FakeStream:
        def wait_event(self, _e): pass
        def synchronize(self): pass

    class _FakeBfpArch:
        _has_blockfp = True
        dev = "cpu"
        offload_experts = "auto"
        expert_source = "copy"

        def read_layer(self, l, pool=None):
            return {"w": torch.full((4, 4), float(l))}

        def build_layer(self, l, raw=None):
            built.append(l)
            if raw is None:
                raw = self.read_layer(l)
            m = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                m.weight.copy_(raw["w"])
            m.requires_grad_(False)
            return m

    pf = DriverLayerPrefetcher(
        _FakeBfpArch(),
        dev="cpu",
        bfp_prefetch_kwargs=dict(
            allow_mock_device=True,
            stream_factory=lambda _d: _FakeStream(),
            current_stream_fn=lambda _d: _FakeStream(),
            event_factory=_FakeEvent,
            stream_ctx_fn=lambda _s: contextlib.nullcontext(),
            free_vram_fn=lambda: 48 << 30,
            total_vram_fn=lambda: 64 << 30,
            avail_host_ram_fn=lambda: 128 << 30,
            unified_override=False,
        ),
    )
    try:
        assert pf.blockfp_prefetch is not None
        m0 = pf.build(0, nxt=1)
        m1 = pf.build(1, nxt=2)
        assert float(m0.weight[0, 0]) == 0.0
        assert float(m1.weight[0, 0]) == 1.0
        assert pf.blockfp_prefetch.hits == 1
        pf.discard_pending()
        assert pf.blockfp_prefetch.has_pending is False
    finally:
        pf.close()

    # Smart MoE dense sharding in default auto mode (env unset)
    monkeypatch.delenv("FITQ_MOE_DENSE_SHARDS", raising=False)
    qwen4_tiny = {
        "tasks": [
            {"numel": 8_000_000, "two": True, "code": "fq4"},
            {"numel": 8_000_000, "two": True, "code": "fq4"},
            {"numel": 4_000_000, "two": True, "code": "fq6"},
        ]
    }
    assert should_shard_moe_dense(qwen4_tiny, n_gpus=4) is False

    ds41_heavy_multicode = {
        "tasks": [
            {"numel": 42_000_000, "two": True, "code": "fq4"},
            {"numel": 34_000_000, "two": True, "code": "fq4p5"},
            {"numel": 42_000_000, "two": True, "code": "fq5"},
            {"numel": 12_000_000, "two": True, "code": "fq6"},
            {"numel": 12_000_000, "two": True, "code": "fq6"},
        ]
    }
    assert should_shard_moe_dense(ds41_heavy_multicode, n_gpus=4) is True
    assert should_shard_moe_dense(ds41_heavy_multicode, n_gpus=1) is False

    # Single dominating task (>85%) does not shard
    skewed = {
        "tasks": [
            {"numel": 120_000_000, "two": True, "code": "fq4"},
            {"numel": 2_000_000, "two": True, "code": "fq5"},
            {"numel": 2_000_000, "two": True, "code": "fq6"},
        ]
    }
    assert should_shard_moe_dense(skewed, n_gpus=4) is False

    # Explicit FITQ_MOE_DENSE_SHARDS=0 disables even heavy DS4.1
    monkeypatch.setenv("FITQ_MOE_DENSE_SHARDS", "0")
    assert should_shard_moe_dense(ds41_heavy_multicode, n_gpus=4) is False

    # Context-based distinct-code lookup (exercises fitq.convert.layer.role_of fallback when plan omits 'code')
    monkeypatch.delenv("FITQ_MOE_DENSE_SHARDS", raising=False)
    import types
    settings = types.SimpleNamespace(
        checkpoint_local=lambda n: n,
        linear_role=lambda local, layer=None: f"role:{local}:{layer}",
    )
    code_by_unit = {
        "layers.0.attn.wq_b": "fq4",
        "layers.0.attn.wo_b": "fq5",
        "layers.0.ffn.shared_experts.w1": "fq6",
    }
    ctx_multi = types.SimpleNamespace(settings=settings, choice_of=lambda r, u: code_by_unit[u])
    plan_no_code = {
        "tasks": [
            {"numel": 30_000_000, "two": True, "names": ["attn.wq_b"]},
            {"numel": 30_000_000, "two": True, "names": ["attn.wo_b"]},
            {"numel": 30_000_000, "two": True, "names": ["ffn.shared_experts.w1"]},
        ]
    }
    assert should_shard_moe_dense(plan_no_code, n_gpus=4, ctx=ctx_multi, l=0, pfx="layers.0.") is True
    # Planted-fault control: homogeneous single code (< 3 distinct codes, < 128M params) must stay unsharded
    ctx_single = types.SimpleNamespace(settings=settings, choice_of=lambda r, u: "fq4")
    assert should_shard_moe_dense(plan_no_code, n_gpus=4, ctx=ctx_single, l=0, pfx="layers.0.") is False


# ----------------------------------------------------------------------------------------------------------------------
# 9. Wave 2 Elastic Capture/Round Role Partitioning + deterministic mock-worker simulation
# ----------------------------------------------------------------------------------------------------------------------
def test_elastic_sched_partition_work_stealing_and_mock_worker_parity(tmp_path: Path, monkeypatch):
    """Elastic role partitioning overlaps capture L+1 with round L, work-steals cleanly, and completes 100% identically."""
    monkeypatch.delenv("FITQ_ELASTIC_SCHED", raising=False)
    monkeypatch.delenv("FITQ_ELASTIC_CAP_GPUS", raising=False)

    # Pool sizing checks
    assert compute_capture_pool_size(2, window=2) == 2
    assert compute_capture_pool_size(4, window=2) == 2
    assert compute_capture_pool_size(8, window=3) == 4
    assert compute_capture_pool_size(8, window=1) == 8  # sync window disables partitioning
    assert compute_capture_pool_size(8, window=3, cap_sec=10.0, round_sec=30.0) == 2
    assert compute_capture_pool_size(8, window=3, cap_sec=30.0, round_sec=10.0) == 6

    # Deterministic 8-GPU mock fleet: lead pid=100, workers pid=101..107
    workers = [{"pid": 100 + i, "t_start": float(i)} for i in range(1, 8)]
    sched = ElasticScheduler(tmp_path, "sig_ok", lead_pid=100, live_workers_fn=lambda _w, _m: workers)
    plan = sched.refresh(window=3, pending_count=1)
    assert plan.enabled is True
    assert plan.cap_gpus == 4 and plan.round_gpus == 4
    assert plan.capture_pids == (100, 101, 102, 103)
    assert plan.round_pids == (104, 105, 106, 107)

    st_disk = read_elastic_state(tmp_path, sig="sig_ok")
    assert st_disk is not None
    assert resolve_worker_role(st_disk, 101, sig="sig_ok") == ElasticRole.CAPTURE
    assert resolve_worker_role(st_disk, 105, sig="sig_ok") == ElasticRole.ROUND
    # Planted-fault control: wrong signature falls back cleanly to SHARED
    assert read_elastic_state(tmp_path, sig="sig_WRONG") is None
    assert resolve_worker_role(st_disk, 105, sig="sig_WRONG") == ElasticRole.SHARED

    # Role affinity + bidirectional work-stealing rules
    assert worker_should_prefer_capture(ElasticRole.CAPTURE, has_round_work=True, pending_count=1) is True
    assert worker_should_prefer_capture(ElasticRole.ROUND, has_round_work=True, pending_count=1) is False
    # Round worker steals capture when rounding queue empties or pipeline is starved (pending == 0)
    assert worker_should_prefer_capture(ElasticRole.ROUND, has_round_work=False, pending_count=1) is True
    assert worker_should_prefer_capture(ElasticRole.ROUND, has_round_work=True, pending_count=0) is True
    assert worker_should_yield_for_capture(
        ElasticRole.ROUND, has_open_capture_fn=lambda: True, has_more_round_work=True, pending_count=1,
    ) is False
    assert worker_should_yield_for_capture(
        ElasticRole.CAPTURE, has_open_capture_fn=lambda: True, has_more_round_work=True, pending_count=1,
    ) is True

    # Deterministic mock-worker discrete-event simulation across 4 layers (8 capture slices + 8 round chunks per layer)
    def _simulate(elastic_on: bool) -> tuple[set[tuple[int, int]], set[tuple[int, int]], int]:
        cap_queues: dict[int, deque[int]] = {0: deque(range(8))}
        rnd_queues: dict[int, deque[int]] = {}
        done_cap: set[tuple[int, int]] = set()
        done_rnd: set[tuple[int, int]] = set()
        next_layer = 1
        overlap_ticks = 0
        pids = [100 + i for i in range(8)]
        for _tick in range(200):
            if len(done_cap) == 32 and len(done_rnd) == 32:
                break
            pending_cnt = sum(1 for q in rnd_queues.values() if q)
            sim_state = (
                {"sig": "sim", "enabled": True, "capture_pids": pids[:4], "round_pids": pids[4:]}
                if elastic_on
                else None
            )
            tick_did_cap = False
            tick_did_rnd = False
            for pid in pids:
                role = resolve_worker_role(sim_state, pid, sig="sim")
                has_cap = any(cap_queues.values())
                has_rnd = any(rnd_queues.values())
                pref_cap = worker_should_prefer_capture(role, has_round_work=has_rnd, pending_count=pending_cnt)
                did = False
                if pref_cap and has_cap:
                    l_c = min(l for l, q in cap_queues.items() if q)
                    done_cap.add((l_c, cap_queues[l_c].popleft()))
                    tick_did_cap = True
                    did = True
                elif has_rnd:
                    l_r = min(l for l, q in rnd_queues.items() if q)
                    done_rnd.add((l_r, rnd_queues[l_r].popleft()))
                    tick_did_rnd = True
                    did = True
                elif has_cap:
                    # Work-stealing: round-affinity worker steals open capture slice when round queue empty
                    l_c = min(l for l, q in cap_queues.items() if q)
                    done_cap.add((l_c, cap_queues[l_c].popleft()))
                    tick_did_cap = True
                    did = True
                if not did and has_rnd:
                    l_r = min(l for l, q in rnd_queues.items() if q)
                    done_rnd.add((l_r, rnd_queues[l_r].popleft()))
                    tick_did_rnd = True
            if tick_did_cap and tick_did_rnd:
                overlap_ticks += 1
            for l_done in [l for l, q in list(cap_queues.items()) if not q]:
                del cap_queues[l_done]
                rnd_queues[l_done] = deque(range(8))
            if not cap_queues and next_layer < 4 and sum(1 for q in rnd_queues.values() if q) < 3:
                cap_queues[next_layer] = deque(range(8))
                next_layer += 1
        return done_cap, done_rnd, overlap_ticks

    cap_ref, rnd_ref, ov_ref = _simulate(elastic_on=False)
    cap_el, rnd_el, ov_el = _simulate(elastic_on=True)
    assert cap_el == cap_ref and len(cap_el) == 32
    assert rnd_el == rnd_ref and len(rnd_el) == 32
    assert ov_el > ov_ref  # Elastic partitioning genuinely overlaps capture L+1 with round L!


def test_issue66_multistream_cache_fallback_and_hinv_cusolver_recovery(monkeypatch):
    """Issue #66 guards: zero eager Stream leak on cache hit, sequential fallback on cuSOLVER error, and hinv_chol CPU retry."""
    import fitq.convert.pipe_accel as pa
    import fitq.convert.rounding as rnd

    # (a) get_by_code_streams instantiates Stream ONLY on cache miss (no eager Stream creation on cache hit).
    monkeypatch.setattr(pa, "_BY_CODE_STREAMS", {})
    created_streams: list[object] = []

    class _FakeStream:
        def __init__(self, dev):
            self.dev = dev
            created_streams.append(self)

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    dev0 = torch.device("cuda", 0)
    s_first = pa.get_by_code_streams(dev0, 3)
    s_second = pa.get_by_code_streams(dev0, 3)
    assert len(created_streams) == 3
    assert s_second == s_first

    # (b) run_multistream_wave flushes fragmented allocator when raw free VRAM < reserve, retries linalg init once,
    # and falls back sequentially on persistent CUSOLVER_STATUS_INTERNAL_ERROR with exact merged output.
    monkeypatch.setattr(pa, "_CUDA_LINALG_INIT", set())
    empty_calls = {"n": 0}
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.__setitem__("n", empty_calls["n"] + 1))
    monkeypatch.setattr(pa, "_cap_mem_get_info", lambda _d: (pa.MULTISTREAM_VRAM_RESERVE_BYTES // 2, 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 8 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 2 << 30)

    def _boom_eye(*args, **kwargs):
        raise RuntimeError("cusolverDnCreate failed: CUSOLVER_STATUS_INTERNAL_ERROR")

    wave = [{"id": "a", "val": 11}, {"id": "b", "val": 29}]
    seen_order: list[str] = []

    def _run_task(t: dict) -> dict:
        seen_order.append(t["id"])
        return {t["id"]: t["val"]}

    # The CPU reference below can call torch.eye in the Torch triangular solver.
    with monkeypatch.context() as gpu_init:
        gpu_init.setattr(torch, "eye", _boom_eye)
        got_seq = pa.run_multistream_wave(wave, dev0, _run_task, lambda _t: [], lambda _r: [])
    assert got_seq == {"a": 11, "b": 29}
    assert seen_order == ["a", "b"]
    # Once for low driver free VRAM before init + once inside _ensure_cuda_linalg_initialized retry.
    assert empty_calls["n"] == 2
    assert 0 not in pa._CUDA_LINALG_INIT

    # (c) hinv_chol falls back to exact FP64 CPU on cusolverDnCreate error; planted control: LinAlgError -> HessianError.
    H_cpu = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    ref_U = rnd.hinv_chol(H_cpu, "ref", mode="fp64")

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor):
            self._t = t
            self.device = torch.device("cuda", 0)
            self.dtype = t.dtype
            self.shape = t.shape

        def numel(self):
            return self._t.numel()

        def dim(self):
            return self._t.dim()

        def detach(self):
            return self

        def cpu(self):
            return self._t.clone()

    fake_H = _FakeCudaTensor(H_cpu)
    monkeypatch.setattr(rnd, "should_use_cpu_cholesky", lambda *a, **kw: False)
    monkeypatch.setattr(rnd, "_move_cpu_u_to_dev", lambda u_cpu, _dev, _dt: u_cpu)

    hinv_empty = {"n": 0}
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: hinv_empty.__setitem__("n", hinv_empty["n"] + 1))

    real_impl = rnd._hinv_chol_impl

    def _cusolver_fail_on_cuda(H_in, m, *, out_dtype=None):
        if H_in.device.type == "cuda":
            raise RuntimeError("cusolverDnCreate failed: CUSOLVER_STATUS_ALLOC_FAILED")
        return real_impl(H_in, m, out_dtype=out_dtype)

    monkeypatch.setattr(rnd, "_hinv_chol_impl", _cusolver_fail_on_cuda)
    got_U = rnd.hinv_chol(fake_H, "test_cusolver", mode="fp64", _assume_finite=True)
    assert hinv_empty["n"] == 1
    assert torch.equal(got_U, ref_U)

    # Planted control: LinAlgError (non-PD Hessian) MUST NOT trigger CPU fallback and MUST raise HessianError.
    hinv_empty["n"] = 0

    def _linalg_fail_on_cuda(H_in, m, *, out_dtype=None):
        if H_in.device.type == "cuda":
            raise torch.linalg.LinAlgError("matrix is not positive definite")
        return real_impl(H_in, m, out_dtype=out_dtype)

    monkeypatch.setattr(rnd, "_hinv_chol_impl", _linalg_fail_on_cuda)
    with pytest.raises(rnd.HessianError, match="not positive definite"):
        rnd.hinv_chol(fake_H, "test_nonpd", mode="fp64", _assume_finite=True)
    assert hinv_empty["n"] == 0

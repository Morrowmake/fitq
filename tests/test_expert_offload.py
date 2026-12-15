# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Within-layer MoE expert CPU-offload streaming tests:
  1. CLI registration & resume-safe signature invariance across driver, hout, hout_run, auto_sensitivity, quantize.
  2. Auto-trigger VRAM budget logic (simulated tight vs ample VRAM, never/always/auto, loud diagnostic logging).
  3. Exact forward & autograd backward parity across all expert kernels (grouped_experts_forward,
     hout.experts_grouped_forward seq/non-seq, inkling2.experts_forward_f32, ergo.ErgoExperts.forward)
     with planted-fault RED controls.
  4. Exact parity of ExpertRecorder, ExpertTap (staged & sub-chunked, unweighted & position-weighted),
     hout._ExpertStats, and layer.round_experts (one-sided & two-sided) with planted-fault RED controls.
  5. End-to-end synthetic MoE hout.build (dense + routed experts) + driver.main conversion parity
     (--offload-experts never vs --offload-experts always --offload-expert-chunk 3 -> 0 bit diffs).
  6. Giant-expert (>10 GiB CPU-resident) bounded-VRAM proof on CUDA (< 2 GiB peak GPU allocation across
     forward, autograd forward+backward, ExpertTap, and auto_sensitivity._rotated_standin_3d).
"""
from __future__ import annotations

import hashlib
import json
import os
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from tests._enc_guard import needs_trellis_encoder


def _test_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


class _SyntheticExperts(nn.Module):
    def __init__(self, E: int, D: int, I: int, *, dtype: torch.dtype, device: torch.device, seed: int = 0, swiglu_limit: float | None = None):
        super().__init__()
        self.num_experts = E
        self.swiglu_limit = swiglu_limit
        self.act_fn = F.silu
        g = torch.Generator().manual_seed(seed)
        self.gate_up_proj = nn.Parameter(
            (torch.randn(E, 2 * I, D, generator=g) * 0.05).to(device=device, dtype=dtype),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            (torch.randn(E, D, I, generator=g) * 0.05).to(device=device, dtype=dtype),
            requires_grad=False,
        )

    def _apply_gate(self, gu: torch.Tensor) -> torch.Tensor:
        g, u = gu.chunk(2, dim=-1)
        if self.swiglu_limit is not None:
            gf = g.float().clamp(max=self.swiglu_limit)
            uf = u.float().clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            return (F.silu(gf) * uf).to(gu.dtype)
        return self.act_fn(g) * u


def _clone_experts_to_cpu(ex: _SyntheticExperts, chunk_size: int) -> _SyntheticExperts:
    clone = _SyntheticExperts(
        ex.num_experts,
        ex.gate_up_proj.shape[2],
        ex.down_proj.shape[2],
        dtype=ex.gate_up_proj.dtype,
        device=torch.device("cpu"),
        swiglu_limit=ex.swiglu_limit,
    )
    clone.gate_up_proj.data.copy_(ex.gate_up_proj.detach().cpu())
    clone.down_proj.data.copy_(ex.down_proj.detach().cpu())
    clone._offload_experts = True
    clone._offload_expert_chunk = chunk_size
    return clone


def _make_routing(T: int, E: int, K: int, *, device: torch.device, dtype: torch.dtype, seed: int = 13, skip_chunk: tuple[int, int] | None = None):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(T, E, generator=g)
    if skip_chunk is not None:
        logits[:, skip_chunk[0] : skip_chunk[1]] = -1e9
    vals, idx = torch.topk(logits, K, dim=-1)
    wts = F.softmax(vals, dim=-1).to(device=device, dtype=dtype)
    return idx.to(device=device, dtype=torch.long), wts


def _make_synthetic_dsv41_128(out_dir: Path, *, E: int = 8, K: int = 2, n_layers: int = 2, seed: int = 19) -> Path:
    """Create a tiny self-contained DeepSeek-V4.1 MoE checkpoint with D=128, I=128 (BLK=128 two-sided ready)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    D, I_moe, V = 128, 128, 128
    n_heads, head_dim, rope_dim = 4, 64, 16
    q_rank, o_rank, o_groups = 32, 32, 2
    hc_mult = 4
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": V,
            "hidden_size": D,
            "moe_intermediate_size": I_moe,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_dim,
            "q_lora_rank": q_rank,
            "o_lora_rank": o_rank,
            "o_groups": o_groups,
            "sliding_window": 16,
            "compress_ratios": [0] * n_layers,
            "kv_source_layer_ids": [],
            "index_source_layer_ids": [],
            "candidate_source_layer_id": -1,
            "index_n_heads": 4,
            "index_head_dim": 32,
            "index_topk": 8,
            "n_routed_experts": E,
            "num_experts_per_tok": K,
            "scoring_func": "sqrtsoftplus",
            "gate_temp": 1.0,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "engram_layer_ids": [],
            "tie_word_embeddings": False,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    g = torch.Generator().manual_seed(seed)
    def rand(shape, dtype=torch.bfloat16, scale=0.05):
        return (torch.randn(shape, generator=g) * scale).to(dtype)

    mix_hc = (2 + hc_mult) * hc_mult
    tensors: dict[str, torch.Tensor] = {
        "embed.weight": rand((V, D)),
        "norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "head.weight": rand((V, D)),
    }
    for l in range(n_layers):
        p = f"layers.{l}."
        tensors[p + "attn_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "ffn_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "hc_attn_fn"] = rand((mix_hc, hc_mult * D), dtype=torch.float32, scale=0.02)
        tensors[p + "hc_ffn_fn"] = rand((mix_hc, hc_mult * D), dtype=torch.float32, scale=0.02)
        tensors[p + "hc_attn_base"] = torch.zeros(mix_hc, dtype=torch.float32)
        tensors[p + "hc_ffn_base"] = torch.zeros(mix_hc, dtype=torch.float32)
        tensors[p + "hc_attn_scale"] = torch.ones(3, dtype=torch.float32)
        tensors[p + "hc_ffn_scale"] = torch.ones(3, dtype=torch.float32)

        tensors[p + "attn.attn_sink"] = torch.zeros(n_heads, dtype=torch.float32)
        tensors[p + "attn.wq_a.weight"] = rand((q_rank, D))
        tensors[p + "attn.q_norm.weight"] = torch.ones(q_rank, dtype=torch.bfloat16)
        tensors[p + "attn.wq_b.weight"] = rand((n_heads * head_dim, q_rank))
        tensors[p + "attn.wkv.weight"] = rand((head_dim, D))
        tensors[p + "attn.kv_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[p + "attn.wo_a.weight"] = rand((o_groups * o_rank, (n_heads * head_dim) // o_groups))
        tensors[p + "attn.wo_b.weight"] = rand((D, o_groups * o_rank))

        tensors[p + "ffn.gate.weight"] = rand((E, D))
        tensors[p + "ffn.gate.bias"] = torch.zeros(E, dtype=torch.float32)
        tensors[p + "ffn.gate.bias_vl"] = torch.zeros(E, dtype=torch.float32)
        tensors[p + "ffn.shared_experts.w1.weight"] = rand((I_moe, D))
        tensors[p + "ffn.shared_experts.w2.weight"] = rand((D, I_moe))
        tensors[p + "ffn.shared_experts.w3.weight"] = rand((I_moe, D))
        for e in range(E):
            tensors[p + f"ffn.experts.{e}.w1.weight"] = rand((I_moe, D))
            tensors[p + f"ffn.experts.{e}.w2.weight"] = rand((D, I_moe))
            tensors[p + f"ffn.experts.{e}.w3.weight"] = rand((I_moe, D))
    save_file(tensors, str(out_dir / "model.safetensors"))
    return out_dir


# ---------------------------------------------------------------------------------------------------- 1. CLI & signature
def test_cli_options_and_plan_signature_invariance(tmp_path: Path):
    from fitq import quantize
    from fitq.budget import auto_sensitivity
    from fitq.convert import cli_args

    # Driver CLI accepts --offload-experts and --offload-expert-chunk
    a = cli_args.parser().parse_args([
        "--model", "M", "--bits", "4", "--out", "O",
        "--offload-experts", "always", "--offload-expert-chunk", "8",
    ])
    assert a.offload_experts == "always"
    assert a.offload_expert_chunk == 8
    a_def = cli_args.parser().parse_args(["--model", "M", "--bits", "4", "--out", "O"])
    assert a_def.offload_experts == "auto"
    assert a_def.offload_expert_chunk is None
    with pytest.raises(SystemExit):
        cli_args.parser().parse_args(["--model", "M", "--bits", "4", "--out", "O", "--offload-expert-chunk", "0"])

    # auto_sensitivity CLI
    sa = auto_sensitivity.parser().parse_args(["--out", "O", "--offload-experts", "never", "--offload-expert-chunk", "4"])
    assert sa.offload_experts == "never"
    assert sa.offload_expert_chunk == 4

    # quantize CLI & plan_signature invariance across offload modes
    m_dir = _make_synthetic_dsv41_128(tmp_path / "m_sig", E=4, n_layers=1)
    out_dir = tmp_path / "out_sig"
    text_dir = tmp_path / "calib_sig"
    text_dir.mkdir()
    torch.save(torch.randint(0, 128, (4, 32), dtype=torch.int64), text_dir / "tokens.pt")
    (text_dir / "manifest.json").write_text(json.dumps({"rows": 4, "base_rows": 4, "seq_len": 32}), encoding="utf-8")

    p_auto = quantize.build_plan(quantize.parser().parse_args([
        "--model", str(m_dir), "--text", str(text_dir), "--bits", "4", "--quality", "standard",
        "--out", str(out_dir), "--offload-experts", "auto",
    ]))
    p_always = quantize.build_plan(quantize.parser().parse_args([
        "--model", str(m_dir), "--text", str(text_dir), "--bits", "4", "--quality", "standard",
        "--out", str(out_dir), "--offload-experts", "always", "--offload-expert-chunk", "4",
    ]))
    p_never = quantize.build_plan(quantize.parser().parse_args([
        "--model", str(m_dir), "--text", str(text_dir), "--bits", "4", "--quality", "standard",
        "--out", str(out_dir), "--offload-experts", "never",
    ]))
    assert quantize.plan_signature(p_auto) == quantize.plan_signature(p_always) == quantize.plan_signature(p_never)
    conv_always = next(s for s in p_always["stages"] if s["name"] == "convert")
    assert "--offload-experts" in conv_always["argv"] and "always" in conv_always["argv"]
    assert "--offload-expert-chunk" in conv_always["argv"] and "4" in conv_always["argv"]
    conv_auto = next(s for s in p_auto["stages"] if s["name"] == "convert")
    assert "--offload-experts" not in conv_auto["argv"]


# ---------------------------------------------------------------------------------------------------- 2. Auto-trigger
def test_auto_trigger_vram_threshold_and_logging(tmp_path: Path):
    from fitq.convert.arch import load_arch

    m_dir = _make_synthetic_dsv41_128(tmp_path / "m_auto", E=16, n_layers=1)
    dev = _test_device()
    arch = load_arch(m_dir, str(dev), torch.bfloat16)
    logs: list[str] = []
    arch.offload_log = logs.append
    raw = arch.read_layer(0)

    # Layer has 16 experts * (2*128*128 + 128*128) * 2 bytes = 16 * 49152 * 2 = 1.5 MiB
    # 1) Tight simulated VRAM (200 MiB free, 199.5 MiB headroom -> 0.5 MiB usable < 1.5 MiB experts) -> MUST trigger!
    arch.configure_expert_offload("auto", chunk_size=None, vram_headroom_bytes=int(199.5 * (1 << 20)))
    arch._offload_free_vram_override = 200 * (1 << 20)
    logs.clear()
    off_names, chunk = arch._plan_layer_offload(raw, "layer 0")
    assert off_names == {"ffn.experts.gate_up_proj", "ffn.experts.down_proj"}
    assert chunk is not None and 1 <= chunk <= 16
    assert len(logs) == 1 and "[offload-experts]" in logs[0] and "layer 0" in logs[0]

    # Build layer and confirm experts stayed on CPU while dense weights moved to `dev`
    layer_off = arch.build_layer(0, raw)
    ex_off = arch.experts(layer_off)
    assert ex_off.gate_up_proj.device.type == "cpu"
    assert ex_off.down_proj.device.type == "cpu"
    assert getattr(ex_off, "_offload_experts", False) is True
    assert layer_off.attn.wq_a.weight.device.type == dev.type

    # 2) Ample simulated VRAM (64 GiB free, 10 GiB headroom -> 54 GiB usable >> 1.5 MiB) -> MUST stay OFF (0 overhead!)
    arch.configure_expert_offload("auto", chunk_size=None, vram_headroom_bytes=10 << 30)
    arch._offload_free_vram_override = 64 << 30
    logs.clear()
    off_names_fit, chunk_fit = arch._plan_layer_offload(raw, "layer 0")
    assert off_names_fit == set()
    assert chunk_fit is None
    assert logs == []
    layer_gpu = arch.build_layer(0, raw)
    ex_gpu = arch.experts(layer_gpu)
    assert ex_gpu.gate_up_proj.device.type == dev.type
    assert not getattr(ex_gpu, "_offload_experts", False)

    # 3) Simulated giant >64 GiB layer threshold (72 GiB experts on 64 GiB GPU)
    # 1024 experts * (6144*4096 + 4096*3072) * 2 bytes = 1024 * 72 MiB = 72.0 GiB on meta device!
    fake_raw = {
        "ffn.experts.gate_up_proj": torch.empty((1024, 6144, 4096), dtype=torch.bfloat16, device="meta"),
        "ffn.experts.down_proj": torch.empty((1024, 4096, 3072), dtype=torch.bfloat16, device="meta"),
    }
    arch.configure_expert_offload("auto", chunk_size=None, vram_headroom_bytes=10 << 30, chunk_budget_bytes=4 << 30)
    arch._offload_free_vram_override = 64 << 30
    logs.clear()
    off_giant, chunk_giant = arch._plan_layer_offload(fake_raw, "layer giant")
    assert off_giant == {"ffn.experts.gate_up_proj", "ffn.experts.down_proj"}
    # Each expert is (6144*4096 + 4096*3072)*2 = 72 MiB; 4 GiB / 72 MiB = 56 -> aligned to 16 -> 48
    assert chunk_giant is not None and 1 <= chunk_giant <= 64 and chunk_giant % 16 == 0
    assert "layer giant" in logs[0]

    # 4) never mode disables offload even when free VRAM is 0
    arch.configure_expert_offload("never")
    arch._offload_free_vram_override = 0
    assert arch._plan_layer_offload(fake_raw, "layer giant") == (set(), None)

    # 5) always mode forces offload with explicit chunk even on 1 TiB VRAM
    arch.configure_expert_offload("always", chunk_size=5)
    arch._offload_free_vram_override = 1 << 40
    off_alw, chunk_alw = arch._plan_layer_offload(raw, "layer 0")
    assert off_alw == {"ffn.experts.gate_up_proj", "ffn.experts.down_proj"}
    assert chunk_alw == 5


# ---------------------------------------------------------------------------------------------------- 3. Forward & backward parity + RED controls
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
def test_forward_and_backward_exact_parity_with_red_control(swiglu_limit):
    from fitq.convert.arch import grouped_experts_forward
    from fitq.convert.families.ergo import ErgoExperts
    from fitq.convert.families.inkling2 import experts_forward_f32
    from fitq.convert.hout import experts_grouped_forward

    dev = _test_device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    E, D, I, T, K = 16, 128, 128, 32, 4
    ex_gpu = _SyntheticExperts(E, D, I, dtype=dtype, device=dev, seed=42, swiglu_limit=swiglu_limit)
    ex_cpu = _clone_experts_to_cpu(ex_gpu, chunk_size=3)

    g = torch.Generator().manual_seed(101)
    x0 = (torch.randn(T, D, generator=g) * 0.5).to(device=dev, dtype=dtype)
    # Include an empty chunk [6, 9) with 0 routed tokens to test empty-chunk skipping
    idx, wts0 = _make_routing(T, E, K, device=dev, dtype=dtype, seed=202, skip_chunk=(6, 9))
    grad_y = (torch.randn(T, D, generator=g) * 0.3).to(device=dev, dtype=dtype)

    # (a) grouped_experts_forward: no_grad
    with torch.no_grad():
        y_gpu = grouped_experts_forward(ex_gpu, x0, idx, wts0)
        y_cpu = grouped_experts_forward(ex_cpu, x0, idx, wts0)
    assert y_cpu.device == y_gpu.device and y_cpu.dtype == y_gpu.dtype
    assert torch.allclose(y_cpu.float(), y_gpu.float(), atol=1e-2 if dtype == torch.bfloat16 else 1e-6, rtol=1e-2 if dtype == torch.bfloat16 else 1e-6)
    max_diff_gmm = float((y_cpu.float() - y_gpu.float()).abs().max())
    assert max_diff_gmm <= (1e-2 if dtype == torch.bfloat16 else 1e-6), f"grouped_experts_forward diff={max_diff_gmm}"

    # (b) grouped_experts_forward: enable_grad (loop path -> exact bit parity!)
    x_g = x0.clone().detach().requires_grad_(True)
    w_g = wts0.clone().detach().requires_grad_(True)
    x_c = x0.clone().detach().requires_grad_(True)
    w_c = wts0.clone().detach().requires_grad_(True)
    y_g = grouped_experts_forward(ex_gpu, x_g, idx, w_g)
    y_c = grouped_experts_forward(ex_cpu, x_c, idx, w_c)
    assert torch.equal(y_c, y_g), f"loop fwd mismatch max={float((y_c.float() - y_g.float()).abs().max())}"
    y_g.backward(grad_y)
    y_c.backward(grad_y)
    assert torch.equal(x_c.grad, x_g.grad), f"loop dx mismatch max={float((x_c.grad.float() - x_g.grad.float()).abs().max())}"
    assert torch.equal(w_c.grad, w_g.grad), f"loop dw mismatch max={float((w_c.grad.float() - w_g.grad.float()).abs().max())}"

    # (c) hout.experts_grouped_forward (both seq=True and seq=False, forward + backward)
    for seq in (True, False):
        ex_gpu._seq_sum = seq
        ex_cpu._seq_sum = seq
        with torch.no_grad():
            yg_ng = experts_grouped_forward(ex_gpu, x0, idx, wts0)
            yc_ng = experts_grouped_forward(ex_cpu, x0, idx, wts0)
        assert torch.equal(yc_ng, yg_ng), f"hout grouped no_grad seq={seq} mismatch"
        x_g = x0.clone().detach().requires_grad_(True)
        w_g = wts0.clone().detach().requires_grad_(True)
        x_c = x0.clone().detach().requires_grad_(True)
        w_c = wts0.clone().detach().requires_grad_(True)
        yg = experts_grouped_forward(ex_gpu, x_g, idx, w_g)
        yc = experts_grouped_forward(ex_cpu, x_c, idx, w_c)
        assert torch.equal(yc, yg), f"hout grouped fwd seq={seq} mismatch"
        yg.backward(grad_y)
        yc.backward(grad_y)
        assert torch.allclose(x_c.grad.float(), x_g.grad.float(), atol=1e-3 if dtype == torch.bfloat16 else 1e-5, rtol=1e-3 if dtype == torch.bfloat16 else 1e-5)
        assert torch.allclose(w_c.grad.float(), w_g.grad.float(), atol=1e-3 if dtype == torch.bfloat16 else 1e-5, rtol=1e-3 if dtype == torch.bfloat16 else 1e-5)
        if seq:
            assert torch.equal(x_c.grad, x_g.grad), "hout grouped_seq dx must be bit-identical"

    # (d) inkling2.experts_forward_f32 (forward + backward -> exact bit parity)
    x_g = x0.clone().detach().requires_grad_(True)
    w_g = wts0.clone().detach().requires_grad_(True)
    x_c = x0.clone().detach().requires_grad_(True)
    w_c = wts0.clone().detach().requires_grad_(True)
    yg = experts_forward_f32(ex_gpu, x_g, idx, w_g)
    yc = experts_forward_f32(ex_cpu, x_c, idx, w_c)
    assert torch.equal(yc, yg), "inkling2 experts_forward_f32 fwd mismatch"
    yg.backward(grad_y)
    yc.backward(grad_y)
    assert torch.equal(x_c.grad, x_g.grad), "inkling2 experts_forward_f32 dx mismatch"
    assert torch.equal(w_c.grad, w_g.grad), "inkling2 experts_forward_f32 dw mismatch"

    # (e) ErgoExperts.forward (with post_expert_norm, forward + backward -> exact bit parity)
    if swiglu_limit is None:
        tc_ergo = types.SimpleNamespace(num_experts=E, hidden_size=D, moe_intermediate_size=I, rms_norm_eps=1e-6)
        eg_gpu = ErgoExperts(tc_ergo).to(device=dev, dtype=dtype).eval().requires_grad_(False)
        eg_gpu.post_expert_norm.weight.data = torch.ones(E, D, device=dev, dtype=torch.float32)
        eg_gpu.gate_up_proj.data.copy_(ex_gpu.gate_up_proj[:, :I, :])
        eg_gpu.down_proj.data.copy_(ex_gpu.down_proj)
        eg_cpu = ErgoExperts(tc_ergo).to(device=dev, dtype=dtype).eval().requires_grad_(False)
        eg_cpu.post_expert_norm.weight.data.copy_(eg_gpu.post_expert_norm.weight.data)
        eg_cpu.gate_up_proj = nn.Parameter(eg_gpu.gate_up_proj.detach().cpu(), requires_grad=False)
        eg_cpu.down_proj = nn.Parameter(eg_gpu.down_proj.detach().cpu(), requires_grad=False)
        eg_cpu._offload_experts = True
        eg_cpu._offload_expert_chunk = 3
        x_g = x0.clone().detach().requires_grad_(True)
        w_g = wts0.clone().detach().requires_grad_(True)
        x_c = x0.clone().detach().requires_grad_(True)
        w_c = wts0.clone().detach().requires_grad_(True)
        yg = eg_gpu(x_g, idx, w_g)
        yc = eg_cpu(x_c, idx, w_c)
        assert torch.equal(yc, yg), "ErgoExperts fwd mismatch"
        yg.backward(grad_y)
        yc.backward(grad_y)
        assert torch.equal(x_c.grad, x_g.grad), "ErgoExperts dx mismatch"
        assert torch.equal(w_c.grad, w_g.grad), "ErgoExperts dw mismatch"

    # (f) Planted-fault RED control: corrupt 1 active expert -> parity MUST fail loudly!
    active_e = int(idx[0, 0].item())
    ex_bad = _clone_experts_to_cpu(ex_gpu, chunk_size=3)
    ex_bad.gate_up_proj.data[active_e] += 1.0
    with torch.no_grad():
        y_bad = grouped_experts_forward(ex_bad, x0, idx, wts0)
    assert not torch.allclose(y_bad.float(), y_gpu.float(), atol=1e-3, rtol=1e-3), "planted fault was not detected!"


# ---------------------------------------------------------------------------------------------------- 4. Capture, H_out stats, RoundExperts parity
@needs_trellis_encoder
def test_recorder_tap_hout_stats_and_round_experts_bit_exact():
    from fitq.convert.arch import grouped_experts_forward
    from fitq.convert.capture import ExpertRecorder, ExpertTap
    from fitq.convert.hout import _ExpertStats
    from fitq.convert.layer import LayerCtx, round_experts
    from fitq.format.codes import CodeChoice
    from fitq.format.hadamard import Rotations
    from fitq.format.records import PackedTensor, SignVector

    dev = _test_device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    E, D, I, T, K = 16, 128, 128, 64, 4
    ex_gpu = _SyntheticExperts(E, D, I, dtype=dtype, device=dev, seed=7)
    ex_gpu.forward = grouped_experts_forward.__get__(ex_gpu)
    ex_cpu = _clone_experts_to_cpu(ex_gpu, chunk_size=3)
    ex_cpu.forward = grouped_experts_forward.__get__(ex_cpu)

    g = torch.Generator().manual_seed(9)
    calls_in = []
    for _ in range(3):
        x = (torch.randn(T, D, generator=g) * 0.4).to(device=dev, dtype=dtype)
        idx, wts = _make_routing(T, E, K, device=dev, dtype=dtype, seed=int(torch.randint(0, 10000, (1,), generator=g)))
        dz = (torch.randn(T, D, generator=g) * 0.2).to(device=dev, dtype=dtype)
        calls_in.append((x, idx, wts, dz))

    # 1) ExpertRecorder parity
    rec_g = ExpertRecorder(ex_gpu)
    rec_c = ExpertRecorder(ex_cpu)
    with torch.no_grad():
        for x, idx, wts, _dz in calls_in:
            ex_gpu(x, idx, wts)
            ex_cpu(x, idx, wts)
    rec_g.remove()
    rec_c.remove()
    assert len(rec_g.calls) == len(rec_c.calls) == len(calls_in)
    assert torch.equal(rec_g.counts, rec_c.counts) and rec_g.ntok == rec_c.ntok
    for cg, cc in zip(rec_g.calls, rec_c.calls):
        for tg, tc in zip(cg, cc):
            assert torch.equal(tg, tc)

    # 2) _ExpertStats (H_out) parity
    st_g = _ExpertStats(ex_gpu, dev, limit=None, sums="ieee")
    st_c = _ExpertStats(ex_cpu, dev, limit=None, sums="ieee")
    for x, idx, wts, dz in calls_in:
        st_g.add(ex_gpu, x, idx, wts, dz)
        st_c.add(ex_cpu, x, idx, wts, dz)
    hx_g = st_g.result()
    hx_c = st_c.result()
    for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
        assert torch.equal(hx_c[k], hx_g[k]), f"_ExpertStats {k} mismatch"
    assert hx_c["ntok"] == hx_g["ntok"]

    # 3) ExpertTap parity (both staged E<=chunk and sub-chunked chunk=3 < tap_chunk=8, unweighted + weighted)
    for chunk_sz in (16, 3):
        ex_cpu._offload_expert_chunk = chunk_sz
        tap_g = ExpertTap(ex_gpu, list(range(8)), device=dev)
        tap_c = ExpertTap(ex_cpu, list(range(8)), device=dev)
        for x, idx, wts, _dz in calls_in:
            tap_g.feed(x, idx, wts)
            tap_c.feed(x, idx, wts)
        rg, rc = tap_g.result(), tap_c.result()
        for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
            assert torch.equal(rc[k], rg[k]), f"ExpertTap chunk={chunk_sz} {k} mismatch"

        pw = torch.linspace(0.5, 1.5, T, device=dev, dtype=torch.float32)
        tap_gw = ExpertTap(ex_gpu, list(range(8)), device=dev)
        tap_cw = ExpertTap(ex_cpu, list(range(8)), device=dev)
        for x, idx, wts, _dz in calls_in:
            tap_gw.feed(x, idx, wts, pw)
            tap_cw.feed(x, idx, wts, pw)
        rgw, rcw = tap_gw.result(), tap_cw.result()
        for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
            assert torch.equal(rcw[k], rgw[k]), f"ExpertTap weighted chunk={chunk_sz} {k} mismatch"

    # 4) round_experts parity (one-sided AND two-sided) -> 0 bit diffs!
    ex_cpu._offload_expert_chunk = 3
    choice = CodeChoice("t4", kernel="generic")
    for two_sided in (False, True):
        ctx_g = LayerCtx(choice=choice, rots=Rotations(0, str(dev)), device=str(dev), twosided=two_sided,
                         experts_twosided=two_sided, expert_chunk=4)
        ctx_c = LayerCtx(choice=choice, rots=Rotations(0, str(dev)), device=str(dev), twosided=two_sided,
                         experts_twosided=two_sided, expert_chunk=4)
        recs_g, _, _ = round_experts(ex_gpu, 0, "model.layers.0.", "L0", "", rec_g.calls, hx_g if two_sided else None,
                                     ctx_g, lambda _m: None, tap_chunk=8)
        recs_c, _, _ = round_experts(ex_cpu, 0, "model.layers.0.", "L0", "", rec_c.calls, hx_c if two_sided else None,
                                     ctx_c, lambda _m: None, tap_chunk=8)
        assert len(recs_g) == len(recs_c) and len(recs_g) > 0
        compared = 0
        for rg, rc in zip(recs_g, recs_c):
            assert type(rg) is type(rc)
            if isinstance(rg, SignVector):
                assert rg.key == rc.key and rg.block == rc.block and torch.equal(rg.neg, rc.neg)
            elif isinstance(rg, PackedTensor):
                assert rg.name == rc.name and rg.shape == rc.shape
                assert torch.equal(rg.states, rc.states), f"states mismatch for {rg.name} (two={two_sided})"
                assert torch.equal(rg.s_row, rc.s_row), f"s_row mismatch for {rg.name} (two={two_sided})"
                assert (rg.out_neg is None) == (rc.out_neg is None)
                if rg.out_neg is not None:
                    assert torch.equal(rg.out_neg, rc.out_neg)
                compared += 1
        assert compared == 2 * E

    # Planted-fault RED control on round_experts: perturb 1 expert weight -> records MUST differ!
    ex_bad = _clone_experts_to_cpu(ex_gpu, chunk_size=3)
    ex_bad.gate_up_proj.data[0].add_(0.25)
    ctx_b = LayerCtx(choice=choice, rots=Rotations(0, str(dev)), device=str(dev), twosided=False,
                     experts_twosided=False, expert_chunk=4)
    recs_b, _, _ = round_experts(ex_bad, 0, "model.layers.0.", "L0", "", rec_c.calls, None,
                                 ctx_b, lambda _m: None, tap_chunk=8)
    packed_c = [r for r in recs_c if isinstance(r, PackedTensor) and r.name.endswith(".0.gate_up")]
    packed_b = [r for r in recs_b if isinstance(r, PackedTensor) and r.name.endswith(".0.gate_up")]
    assert len(packed_c) == 1 and len(packed_b) == 1
    assert not torch.equal(packed_c[0].states, packed_b[0].states), "planted fault in round_experts was not detected!"


# ---------------------------------------------------------------------------------------------------- 5. End-to-end hout + driver parity
@needs_trellis_encoder
def test_end_to_end_hout_and_driver_conversion_bit_exact(tmp_path: Path):
    from fitq.convert import driver
    from fitq.format.reader import HxFile

    dev = _test_device()
    m_dir = _make_synthetic_dsv41_128(tmp_path / "m_e2e", E=8, K=2, n_layers=2, seed=31)
    ids = torch.randint(0, 128, (4, 16), dtype=torch.int64)
    calib_dir = tmp_path / "calib_e2e"
    calib_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ids, calib_dir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (calib_dir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": f"eo_{sha[:12]}",
        "rows": 4, "base_rows": 4, "seq_len": 16,
        "files": {"tokens.pt": {"rows": 4, "seq_len": 16, "ids_sha256": sha}},
    }), encoding="utf-8")

    # Run full driver.main (which spawns hout_run with CUBLAS_WORKSPACE_CONFIG=:4096:8, builds two-sided
    # dense + routed-expert H_out, captures activations, rounds all dense & expert tensors, and writes model.fitq)
    out_never = tmp_path / "out_never"
    out_always = tmp_path / "out_always"
    work_never = tmp_path / "work_never"
    work_always = tmp_path / "work_always"
    common = [
        "--model", str(m_dir),
        "--text", str(calib_dir),
        "--calib-n", "4",
        "--coverage", "none",
        "--bits", "4",
        "--kernel", "generic",
        "--calib-bs", "2",
        "--device", str(dev),
        "--moe-dense", "twosided",
        "--moe-experts", "twosided",
        "--hout-experts", "loop",
        "--protect", "off",
        "--quality-rows", "0",
        "--tap-chunk", "16",
        "--keep-work",
    ]
    driver.main([*common, "--out", str(out_never), "--work", str(work_never), "--offload-experts", "never"])
    driver.main([
        *common, "--out", str(out_always), "--work", str(work_always),
        "--offload-experts", "always", "--offload-expert-chunk", "3",
    ])

    # 1) Exact H_out parity (both dense and routed-expert statistics!)
    for l in range(2):
        dn = torch.load(work_never / "hout" / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)
        da = torch.load(work_always / "hout" / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)
        assert sorted(dn["dense"]) == sorted(da["dense"])
        for k in dn["dense"]:
            assert torch.equal(dn["dense"][k], da["dense"][k]), f"hout L{l} dense {k} mismatch"
        for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
            assert torch.equal(dn["experts"][k], da["experts"][k]), f"hout L{l} experts {k} mismatch"
        assert dn["experts"]["ntok"] == da["experts"]["ntok"]

    # 2) Exact model.fitq payload parity (0 bit diffs across all packed/plain/exact records!)
    fn = HxFile(out_never / "model.fitq")
    fa = HxFile(out_always / "model.fitq")
    try:
        assert fn.meta["weights_sha256"] == fa.meta["weights_sha256"], (
            f"model.fitq weights_sha256 mismatch: never={fn.meta['weights_sha256']} always={fa.meta['weights_sha256']}"
        )
        names_n = sorted(fn.tensors.keys())
        names_a = sorted(fa.tensors.keys())
        assert len(names_n) > 0 and names_n == names_a
        assert fn.meta["tensor_sha256"] == fa.meta["tensor_sha256"]
    finally:
        fn.close()
        fa.close()


# ---------------------------------------------------------------------------------------------------- 6. Giant-expert bounded VRAM proof
def test_giant_expert_bounded_vram_on_cuda():
    from fitq.budget.auto_sensitivity import _rotated_standin_3d
    from fitq.convert.arch import grouped_experts_forward
    from fitq.convert.capture import ExpertTap
    from fitq.convert.hout import experts_grouped_forward

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU VRAM peak measurement")

    dev = torch.device("cuda:0")
    # 144 experts * (2*3072*4096 + 4096*3072) * 2 bytes = 10.125 GiB in CPU RAM!
    # With chunk_size = 4, 1 chunk is only ~288 MiB on GPU -> peak GPU VRAM MUST stay < 2.0 GiB!
    E, D, I = 144, 4096, 3072
    ex = nn.Module()
    ex.num_experts = E
    ex.act_fn = F.silu
    ex.gate_up_proj = nn.Parameter(torch.zeros((E, 2 * I, D), dtype=torch.bfloat16, device="cpu"), requires_grad=False)
    ex.down_proj = nn.Parameter(torch.zeros((E, D, I), dtype=torch.bfloat16, device="cpu"), requires_grad=False)
    ex._offload_experts = True
    ex._offload_expert_chunk = 4
    total_cpu_gib = (ex.gate_up_proj.numel() * 2 + ex.down_proj.numel() * 2) / (1 << 30)
    assert total_cpu_gib > 10.0, f"expected > 10 GiB experts, got {total_cpu_gib:.2f} GiB"

    T, K = 64, 4
    x = torch.randn(T, D, device=dev, dtype=torch.bfloat16)
    idx, wts = _make_routing(T, E, K, device=dev, dtype=torch.bfloat16, seed=55)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    # 1) no_grad forward
    with torch.no_grad():
        y = grouped_experts_forward(ex, x, idx, wts)
    peak_fwd_gib = torch.cuda.max_memory_allocated(dev) / (1 << 30)
    del y

    # 2) hout grouped forward + backward (autograd)
    ex._seq_sum = True
    xg = x.detach().clone().requires_grad_(True)
    wg = wts.detach().clone().requires_grad_(True)
    yg = experts_grouped_forward(ex, xg, idx, wg)
    yg.backward(torch.ones_like(yg))
    peak_bwd_gib = torch.cuda.max_memory_allocated(dev) / (1 << 30)
    del xg, wg, yg

    # 3) ExpertTap on 2 experts with sub-chunk=1 (sub-chunked H2D streaming; 2 * (D^2 + 2*I^2) * 8B = 0.53 GiB Hessians)
    ex._offload_expert_chunk = 1
    tap = ExpertTap(ex, list(range(2)), device=dev)
    tap.feed(x, idx, wts)
    tap_res = tap.result()
    peak_tap_gib = torch.cuda.max_memory_allocated(dev) / (1 << 30)
    del tap_res, tap
    ex._offload_expert_chunk = 4

    # 4) auto_sensitivity._rotated_standin_3d on CPU-offloaded down_proj[0:16] with compute_dev=dev
    q_sub, err_sq, norm_sq, per_exp = _rotated_standin_3d(
        ex.down_proj[:16], bits=5, seed=0, rot_out=True, expert_batch=4, compute_dev=dev
    )
    assert q_sub.device.type == "cpu" and len(per_exp) == 16 and err_sq == 0.0 and norm_sq == 0.0
    peak_all_gib = torch.cuda.max_memory_allocated(dev) / (1 << 30)
    del q_sub, ex
    torch.cuda.empty_cache()

    print(
        f"\n[giant-expert] cpu_experts={total_cpu_gib:.3f} GiB "
        f"peak_fwd={peak_fwd_gib:.3f} GiB peak_bwd={peak_bwd_gib:.3f} GiB "
        f"peak_tap={peak_tap_gib:.3f} GiB peak_all={peak_all_gib:.3f} GiB",
        flush=True,
    )
    assert peak_fwd_gib < 2.0, f"giant-expert forward peak {peak_fwd_gib:.2f} GiB >= 2.0 GiB (experts={total_cpu_gib:.2f} GiB)"
    assert peak_bwd_gib < 2.0, f"giant-expert backward peak {peak_bwd_gib:.2f} GiB >= 2.0 GiB (experts={total_cpu_gib:.2f} GiB)"
    assert peak_tap_gib < 2.0, f"giant-expert ExpertTap peak {peak_tap_gib:.2f} GiB >= 2.0 GiB (experts={total_cpu_gib:.2f} GiB)"
    assert peak_all_gib < 2.0, f"giant-expert overall peak {peak_all_gib:.2f} GiB >= 2.0 GiB (experts={total_cpu_gib:.2f} GiB)"

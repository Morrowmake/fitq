# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for v1.0.3 PR-0 (16 GiB GPU foundation):
  1. FITQ_STANDIN_EXPERT_BATCH env cap, loud validation, and automatic tight-VRAM clamping in probe_math.py.
  2. FITQ_SENS_VRAM_RESERVE_GIB env override, loud validation, and proportional default in auto_sensitivity.py.
  3. fitq quantize --calib-bs CLI flag, upper-bound capping of _compute_calib_bs, and validation.
  4. wide_fp64_to_host policy + host-RAM UpstreamTap C/N accumulation and round_dense upstream_metric parity.
  5. int8_rows(..., need_record=False) + generic per-batch _embed_int8row_batch bit-exactness across
     plain, scaled, normed, and carry-packed embedding architectures (plus planted-fault RED control).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq import quantize as quant_mod
from fitq.budget import auto_sensitivity as sens
from fitq.budget import probe_math
from fitq.convert import capture, driver, layer as conv_layer, runner
from fitq.format.hadamard import Rotations
from fitq.format.tables import int8_rows

GIB = 1 << 30


# ---------------------------------------------------------------------------------------------------- 1. Standin expert batch
def test_standin_expert_batch_env_cap_and_loud_refusal(monkeypatch):
    """FITQ_STANDIN_EXPERT_BATCH caps expert batching with numerical parity and refuses <= 0 / non-int."""
    w = torch.randn(7, 32, 64, generator=torch.Generator().manual_seed(101)).to(torch.bfloat16)
    baseline = probe_math._rotated_standin_3d(w, bits=4, seed=13, expert_batch=7)

    batches: list[int] = []
    orig_signs = probe_math._rht_signs_batched

    def record_batch(count, *args):
        batches.append(int(count))
        return orig_signs(count, *args)

    monkeypatch.setattr(probe_math, "_rht_signs_batched", record_batch)
    monkeypatch.setenv("FITQ_STANDIN_EXPERT_BATCH", "2")
    bounded = probe_math._rotated_standin_3d(w, bits=4, seed=13, expert_batch=7)
    assert batches and max(batches) == 2
    torch.testing.assert_close(baseline[0], bounded[0], rtol=0, atol=5e-4)
    assert bounded[1:3] == pytest.approx(baseline[1:3], rel=1e-6)
    assert bounded[3] == pytest.approx(baseline[3], rel=1e-6)

    # Multi-spec path honors the same env cap
    batches.clear()
    multi = probe_math._rotated_standin_3d_multi(w, [(6.0, 2.88), (31.0, 3.85)], seed=13, expert_batch=7)
    assert len(multi) == 2
    assert batches and max(batches) == 2

    # Loud refusal on invalid values
    for bad in ("0", "-1", "-7", "abc", "", "1.5"):
        monkeypatch.setenv("FITQ_STANDIN_EXPERT_BATCH", bad)
        with pytest.raises(ValueError, match="positive integer"):
            probe_math._rotated_standin_3d(w, bits=4, seed=13, expert_batch=7)


def test_standin_expert_batch_auto_clamps_on_tight_vram(monkeypatch):
    """Automatic tight-VRAM (<= 20 GiB free) clamping protects 16 GiB GPUs without requiring env vars."""
    monkeypatch.delenv("FITQ_STANDIN_EXPERT_BATCH", raising=False)
    dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)

    # 64 GiB GPU with 45 GiB free (> 20 GiB): no clamping
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (45 * GIB, 64 * GIB))
    assert probe_math._resolve_standin_expert_batch(4096, 4096, 32, dev) == 32

    # 16 GiB GPU with 6 GiB free, 4096x4096 experts (512 MiB transient/expert):
    # headroom = 2.4 GiB -> usable = 3.6 GiB -> auto_step = 7 (< 32)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (6 * GIB, 16 * GIB))
    assert probe_math._resolve_standin_expert_batch(4096, 4096, 32, dev) == 7

    # 16 GiB GPU with 4 GiB free, 2048x2048 experts (128 MiB transient/expert):
    # headroom = 2.4 GiB -> usable = 1.6 GiB -> auto_step = 12
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (4 * GIB, 16 * GIB))
    assert probe_math._resolve_standin_expert_batch(2048, 2048, 32, dev) == 12

    # 16 GiB GPU with 2 GiB free (below headroom): floors safely at 1
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (2 * GIB, 16 * GIB))
    assert probe_math._resolve_standin_expert_batch(2048, 2048, 32, dev) == 1

    # Env cap stacks with automatic clamping (takes the stricter of the two)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (4 * GIB, 16 * GIB))
    monkeypatch.setenv("FITQ_STANDIN_EXPERT_BATCH", "4")
    assert probe_math._resolve_standin_expert_batch(2048, 2048, 32, dev) == 4

    # CPU device: never VRAM-clamped
    monkeypatch.delenv("FITQ_STANDIN_EXPERT_BATCH", raising=False)
    assert probe_math._resolve_standin_expert_batch(4096, 4096, 32, torch.device("cpu")) == 32

    # End-to-end _rotated_standin_3d_multi honors tight-VRAM auto-clamping (even with env unset)
    w = torch.randn(6, 32, 64, generator=torch.Generator().manual_seed(17), dtype=torch.bfloat16)
    seen_batches: list[int] = []
    orig_signs = probe_math._rht_signs_batched

    def spy_signs(count, *args):
        seen_batches.append(int(count))
        return orig_signs(count, *args)

    monkeypatch.setattr(probe_math, "_rht_signs_batched", spy_signs)
    monkeypatch.setattr(probe_math, "_resolve_standin_expert_batch", lambda *_a, **_k: 2)
    probe_math._rotated_standin_3d_multi(w, [(15.0, 3.55)], seed=5, expert_batch=32)
    assert seen_batches and max(seen_batches) == 2


# ---------------------------------------------------------------------------------------------------- 2. q-cache reserve
def test_qcache_reserve_gib_env_and_proportional_default(monkeypatch, tmp_path: Path):
    """FITQ_SENS_VRAM_RESERVE_GIB overrides reserve with loud validation; unset uses proportional_vram_reserve_gib."""
    monkeypatch.delenv("FITQ_SENS_VRAM_RESERVE_GIB", raising=False)
    assert sens._qcache_reserve_gib() == 6.0
    assert sens._qcache_reserve_gib(torch.device("cpu")) == 6.0

    dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for total_gib, want in ((16, 2.4), (24, 3.6), (48, 6.0), (64, 6.0), (80, 6.0)):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None, t=total_gib: ((t - 2) * GIB, t * GIB))
        assert sens._qcache_reserve_gib(dev) == pytest.approx(want, abs=1e-9)

    for raw, want in (("13", 13.0), ("0", 0.0), ("4.5", 4.5)):
        monkeypatch.setenv("FITQ_SENS_VRAM_RESERVE_GIB", raw)
        assert sens._qcache_reserve_gib(dev) == pytest.approx(want, abs=1e-9)

    for bad in ("nan", "inf", "-inf", "-0.1", "-5", "abc", ""):
        monkeypatch.setenv("FITQ_SENS_VRAM_RESERVE_GIB", bad)
        with pytest.raises(ValueError, match="finite, non-negative"):
            sens._qcache_reserve_gib(dev)

    # _TensorSpillStore honors explicit vram_reserve_gib when provided (e.g., from _qcache_reserve_gib)
    monkeypatch.delenv("FITQ_SENS_VRAM_RESERVE_GIB", raising=False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (10 * GIB, 16 * GIB))
    monkeypatch.setattr(sens, "_same_device", lambda _a, _b: True)
    monkeypatch.setattr(runner, "same_device", lambda _a, _b: True)

    seen_reserves: list[float] = []
    orig_budget = runner.vram_budget_bytes

    def spy_budget(d: torch.device, reserve_gib: float = 6.0) -> int:
        seen_reserves.append(float(reserve_gib))
        return orig_budget(d, reserve_gib=reserve_gib)

    monkeypatch.setattr(sens, "_vram_budget_bytes", spy_budget)
    monkeypatch.setattr(runner, "vram_budget_bytes", spy_budget)
    store = sens._TensorSpillStore(
        tmp_path / "qcache", mem_cap_bytes=1 << 20, vram_dev=dev, vram_cap_bytes=1 << 30, vram_reserve_gib=13.0
    )
    store.put(1, torch.zeros(4, 4, dtype=torch.float32))
    assert seen_reserves[-1] == pytest.approx(13.0, abs=1e-9)
    # 10 GiB free < 13 GiB reserve -> must spill to CPU RAM, NOT store in VRAM
    assert 1 not in store._vram and 1 in store._mem
    store.clear()


# ---------------------------------------------------------------------------------------------------- 3. --calib-bs CLI
def _write_minimal_model_and_calib(tmp_path: Path) -> tuple[Path, Path]:
    mdir = tmp_path / "model"
    mdir.mkdir()
    D, I, V, L = 256, 512, 1024, 2
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": L,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": V,
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(L):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([D, I], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    hdr = {k: {"dtype": dt, "shape": sh, "data_offsets": [0, 0]} for k, (sh, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)

    cdir = tmp_path / "calib"
    cdir.mkdir()
    ids = torch.randint(0, V, (8, 2048), generator=torch.Generator().manual_seed(3), dtype=torch.int64)
    torch.save(ids, cdir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (cdir / "manifest.json").write_text(
        json.dumps({
            "format": "fitq-calib-ingest/1",
            "text_id": f"cbs_{sha[:12]}",
            "rows": 8,
            "base_rows": 8,
            "seq_len": 2048,
            "files": {"tokens.pt": {"rows": 8, "seq_len": 2048, "ids_sha256": sha}},
        }),
        encoding="utf-8",
    )
    return mdir, cdir


def test_quantize_calib_bs_cli_cap_and_validation(tmp_path: Path, capsys, monkeypatch):
    """fitq quantize --calib-bs validates >= 1 and caps _compute_calib_bs(eff_seq_len) across single & multi-GPU plans."""
    mdir, cdir = _write_minimal_model_and_calib(tmp_path)

    def _plan(*extra: str) -> tuple[int, dict | None, str]:
        rc = quant_mod.main([
            "--model", str(mdir), "--bits", "4", "--quality", "fast",
            "--text", str(cdir), "--out", str(tmp_path / "out"), "--dry-run", *extra,
        ])
        cap = capsys.readouterr()
        return rc, (json.loads(cap.out) if rc == 0 else None), cap.err

    def _conv_bs(plan: dict) -> int:
        argv = next(s["argv"] for s in plan["stages"] if s["name"] == "convert")
        return int(argv[argv.index("--calib-bs") + 1])

    # Default at seq_len=2048 -> 8
    rc, plan, err = _plan()
    assert rc == 0 and plan is not None, err
    assert _conv_bs(plan) == 8

    # --calib-bs 2 caps down to 2 (single GPU)
    rc, plan, err = _plan("--calib-bs", "2")
    assert rc == 0 and plan is not None, err
    assert _conv_bs(plan) == 2

    # --calib-bs 2 propagates to multi-GPU lead and workers (mock 2 visible GPUs)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    rc, plan, err = _plan("--calib-bs", "2", "--gpus", "0,1")
    assert rc == 0 and plan is not None, err
    conv_st = next(s for s in plan["stages"] if s["name"] == "convert")
    lead_av = conv_st["multi_gpu"]["lead"]["argv"]
    work_av = conv_st["multi_gpu"]["workers"][0]["argv"]
    assert int(lead_av[lead_av.index("--calib-bs") + 1]) == 2
    assert int(work_av[work_av.index("--calib-bs") + 1]) == 2

    # --calib-bs 16 never exceeds _compute_calib_bs(2048) = 8
    rc, plan, err = _plan("--calib-bs", "16")
    assert rc == 0 and plan is not None, err
    assert _conv_bs(plan) == 8

    # Invalid values refused loudly
    for bad in ("0", "-1", "-8"):
        rc, plan, err = _plan("--calib-bs", bad)
        assert rc == 2 and plan is None
        assert "--calib-bs must be >= 1" in err


# ---------------------------------------------------------------------------------------------------- 4. Wide FP64 host offload
def test_wide_fp64_to_host_policy(monkeypatch):
    """wide_fp64_to_host offloads iff width >= 8192 and CUDA VRAM <= 20 GiB total or free VRAM insufficient."""
    dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)

    # Narrow matrix (< 8192) never offloads even on 16 GiB GPU
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (8 * GIB, 16 * GIB))
    assert runner.wide_fp64_to_host(dev, 4096) is False
    assert runner.wide_fp64_to_host(dev, 8191) is False

    # CPU never offloads
    assert runner.wide_fp64_to_host(torch.device("cpu"), 16384) is False

    # 16 GiB and 20 GiB GPUs offload any width >= 8192
    for total_gib in (16, 20):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None, t=total_gib: ((t - 2) * GIB, t * GIB))
        assert runner.wide_fp64_to_host(dev, 8192) is True
        assert runner.wide_fp64_to_host(dev, 17408) is True

    # 24 GiB GPU: ample free VRAM stays on GPU; tight free VRAM offloads
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (18 * GIB, 24 * GIB))
    assert runner.wide_fp64_to_host(dev, 17408, fp64_matrices=2) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (6 * GIB, 24 * GIB))
    assert runner.wide_fp64_to_host(dev, 17408, fp64_matrices=2) is True

    # 64 GiB GPU: ample free stays on GPU; tight free with 4 FP64 matrices (upstream_metric) offloads
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (40 * GIB, 64 * GIB))
    assert runner.wide_fp64_to_host(dev, 17408, fp64_matrices=4) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (10 * GIB, 64 * GIB))
    assert runner.wide_fp64_to_host(dev, 17408, fp64_matrices=4) is True


def test_upstream_tap_host_offload_bit_exact(monkeypatch):
    """UpstreamTap host-RAM C/N accumulation is bit-identical to on-device accumulation."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    class _TwoLin(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(32, 32, bias=False)
            self.b = nn.Linear(32, 16, bias=False)

        def forward(self, x):
            return self.b(F.silu(self.a(x)))

    g = torch.Generator().manual_seed(29)
    mod = _TwoLin().to(dev, dtype=torch.bfloat16)
    with torch.no_grad():
        mod.a.weight.copy_(torch.randn(32, 32, generator=g).to(dev, torch.bfloat16) * 0.1)
        mod.b.weight.copy_(torch.randn(16, 32, generator=g).to(dev, torch.bfloat16) * 0.1)

    xs = [torch.randn(2, 16, 32, generator=g).to(dev, torch.bfloat16) for _ in range(3)]
    xts = [x + (torch.randn(2, 16, 32, generator=g).to(dev, torch.bfloat16) * 0.05) for x in xs]
    leaders = {"a": "a", "b": "b"}

    def _run_tap(offload: bool) -> tuple[dict, dict[str, str]]:
        monkeypatch.setattr(capture, "wide_fp64_to_host", lambda *_a, **_k: offload)
        tap = capture.UpstreamTap(mod, leaders)
        try:
            for x, xt in zip(xs, xts):
                tap.pair(mod, x, xt)
            devs = {k: tap.C[k].device.type for k in tap.C}
            return tap.result(), devs
        finally:
            tap.remove()

    res_dev, devs_dev = _run_tap(False)
    res_host, devs_host = _run_tap(True)

    assert devs_dev == {"a": dev.type, "b": dev.type}
    assert devs_host == {"a": "cpu", "b": "cpu"}
    for k in ("a", "b"):
        assert torch.equal(res_dev[k]["C"], res_host[k]["C"])
        assert torch.equal(res_dev[k]["N"], res_host[k]["N"])


def test_round_dense_host_upstream_metric_parity(monkeypatch):
    """round_dense solving upstream_metric in host RAM matches GPU solve and logs host-RAM offload."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    class _MiniLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(32, 32, bias=False)

    g = torch.Generator().manual_seed(41)
    layer = _MiniLayer().to(dev, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.proj.weight.copy_(torch.randn(32, 32, generator=g).to(dev, torch.bfloat16) * 0.1)

    X = torch.randn(128, 32, generator=g, dtype=torch.float32)
    E = torch.randn(128, 32, generator=g, dtype=torch.float32) * 0.05
    H = (X.T @ X) / 128.0
    C = (X.T @ E) / 128.0
    N = (E.T @ E) / 128.0
    hres = {
        "H": {"proj": H},
        "leader": {"proj": "proj"},
        "n": {"proj": 128},
        "n_tok": 128,
        "up": {"proj": {"C": C, "N": N}},
    }

    st = types.SimpleNamespace(
        linear_roles={"proj": "attn"},
        linear_role=lambda n, _l=None: "attn",
        checkpoint_local=lambda n: n,
        onesided=(),
        experts_module="mlp.experts",
        shared_expert_inputs=(),
        protect={},
    )
    ctx = conv_layer.LayerCtx(
        choice="plain8",
        rots=Rotations(seed=0, device=str(dev)),
        device=str(dev),
        twosided=False,
        dense_twosided=False,
        up_lambda=1.0,
        up_rho=0.5,
        settings=st,
    )

    orig_um = conv_layer.upstream_metric

    def _run_round(offload: bool):
        logs: list[str] = []
        seen_h_devs: list[str] = []

        def spy_um(H_in, *args, **kwargs):
            seen_h_devs.append(H_in.device.type)
            return orig_um(H_in, *args, **kwargs)

        monkeypatch.setattr(conv_layer, "wide_fp64_to_host", lambda *_a, **_k: offload)
        monkeypatch.setattr(conv_layer, "upstream_metric", spy_um)
        recs, stats, _ = conv_layer.round_dense(
            layer, 0, "model.layers.0.", "L0", hres, None, ctx, log=logs.append
        )
        return recs, stats, logs, seen_h_devs

    recs_dev, stats_dev, logs_dev, devs_dev = _run_round(False)
    recs_host, stats_host, logs_host, devs_host = _run_round(True)

    assert devs_dev == [dev.type]
    if dev.type == "cuda":
        assert devs_host == ["cpu"]
        assert any("upstream correction in host RAM" in line for line in logs_host)
    assert not any("upstream correction in host RAM" in line for line in logs_dev)

    r_dev = next(r for r in recs_dev if getattr(r, "name", "") == "model.layers.0.proj.weight")
    r_host = next(r for r in recs_host if getattr(r, "name", "") == "model.layers.0.proj.weight")
    w_dev = r_dev.s_row.float()[:, None] * (r_dev.u8.long() - 128).float()
    w_host = r_host.s_row.float()[:, None] * (r_host.u8.long() - 128).float()
    torch.testing.assert_close(w_dev, w_host, rtol=1e-4, atol=1e-4)
    assert stats_host["model.layers.0.proj"]["upstream"]["corr"] == pytest.approx(
        stats_dev["model.layers.0.proj"]["upstream"]["corr"], rel=1e-5, abs=1e-6
    )


# ---------------------------------------------------------------------------------------------------- 5. Generic per-batch int8row
def test_int8_rows_need_record_false_and_generic_embed_batch_bit_exact():
    """int8_rows(need_record=False) skips record allocation; _embed_int8row_batch is bit-identical to full-table
    int8row across plain, scaled, normed, and carry-packed arch.embed implementations, with planted-fault RED control."""
    g = torch.Generator().manual_seed(73)
    V, D = 256, 64
    embed_w = (torch.randn(V, D, generator=g) * 0.25).to(torch.bfloat16)
    # Include duplicates and non-monotonic token indices
    batch_ids = torch.tensor([[5, 200, 5, 13, 0, 255], [200, 7, 7, 42, 13, 1]], dtype=torch.int64)

    # 1. int8_rows(need_record=False) returns (None, recon) bit-identical to need_record=True
    rec_full, recon_full = int8_rows("model.embed_tokens.weight", embed_w, need_record=True)
    rec_none, recon_none = int8_rows("model.embed_tokens.weight", embed_w, need_record=False)
    assert rec_full is not None and rec_none is None
    assert torch.equal(recon_full, recon_none)

    full_w_bf16 = recon_full.to(embed_w.device, embed_w.dtype)
    norm_w = (torch.randn(D, generator=g).abs() + 0.5).to(torch.float32)

    class _PlainArch:
        def __init__(self, w: torch.Tensor):
            self.embed_w = w

        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, self.embed_w)

    class _ScaledArch(_PlainArch):
        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, self.embed_w) * math.sqrt(D)

    class _NormedPackedArch(_PlainArch):
        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            e = F.embedding(ids, self.embed_w)
            e_n = (F.rms_norm(e.float(), (D,), eps=1e-6) * norm_w).to(e.dtype)
            return torch.cat([e_n, e_n * 0.5], dim=-1)

    class _CarryArch(_PlainArch):
        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            bsz, seqlen = ids.shape
            e = F.embedding(ids, self.embed_w)
            hc = 4
            pm = e.new_zeros((bsz, seqlen, hc))
            pm[:, :, 0] = 1.0
            return torch.cat([e.repeat(1, 1, hc), pm], dim=-1)

    for arch_cls in (_PlainArch, _ScaledArch, _NormedPackedArch, _CarryArch):
        arch = arch_cls(embed_w)
        orig_ref = arch.embed_w
        got = driver._embed_int8row_batch(arch, "model.embed_tokens.weight", batch_ids)
        assert arch.embed_w is orig_ref  # restored cleanly

        ref_arch = arch_cls(full_w_bf16)
        want = ref_arch.embed(batch_ids)
        assert torch.equal(got, want), f"{arch_cls.__name__}: per-batch int8row diverged from full-table int8row"

        # Empty batch edge case
        empty_ids = torch.empty((0, 4), dtype=torch.int64)
        got_empty = driver._embed_int8row_batch(arch, "model.embed_tokens.weight", empty_ids)
        want_empty = ref_arch.embed(empty_ids)
        assert got_empty.shape == want_empty.shape and got_empty.dtype == want_empty.dtype

    # Exception safety: arch.embed_w is restored even if arch.embed raises
    class _BoomArch(_PlainArch):
        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom")

    boom_arch = _BoomArch(embed_w)
    with pytest.raises(RuntimeError, match="boom"):
        driver._embed_int8row_batch(boom_arch, "model.embed_tokens.weight", batch_ids)
    assert boom_arch.embed_w is embed_w

    # Planted-fault RED control: quantizing POST-embed_norm/embed_scale output (naive shortcut) MUST diverge
    # from full-table int8row on _NormedPackedArch, proving pre-embed unique-row quantization is required!
    normed_arch = _NormedPackedArch(embed_w)
    want_normed = _NormedPackedArch(full_w_bf16).embed(batch_ids)
    raw_post = normed_arch.embed(batch_ids)
    _, bad_post_recon = int8_rows("model.embed_tokens.weight", raw_post.flatten(0, -2), need_record=False)
    bad_post = bad_post_recon.reshape(raw_post.shape).to(raw_post.dtype)
    assert not torch.equal(bad_post, want_normed)
    assert float((bad_post.float() - want_normed.float()).abs().max()) > 1e-4

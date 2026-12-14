# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit + synthetic multi-shard tests & planted-fault controls for T2:
  1. Multi-GPU row-sharded ``--clean-only`` (``--clean-shard``, ``--route-only-slice``, ``--clean-merge``).
  2. Origin-grouped wave-batched stream propagation (``--stream-wave-size``) on non-looped & looped/history models.
  3. Optional ``/dev/shm`` fast path for ``clean_cache`` with guaranteed cleanup on success & failure.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import auto_sensitivity, memory, probe_math
from fitq.convert.runtime import subprocess_orch


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_calib_dir(path: Path, *, rows: int = 24, seq_len: int = 8, vocab: int = 64) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(2026)
    ids = torch.randint(0, vocab, (rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, path / "tokens.pt")
    doms = ["code" if i % 2 == 0 else "chat" for i in range(rows)]
    (path / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "rows": rows,
        "base_rows": rows,
        "seq_len": seq_len,
        "row_categories": doms,
    }), encoding="utf-8")
    return path


def _make_moe_headers(
    mdir: Path, *, n_layers: int = 4, D: int = 32, I: int = 32, V: int = 64,
    n_experts: int = 8, top_k: int = 2, looped: bool = False,
) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": I, "moe_intermediate_size": I,
        "num_experts": n_experts, "num_experts_per_tok": top_k,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": D // 4,
        "vocab_size": V, "tie_word_embeddings": False,
    }
    if looped:
        cfg.update({"loop_count": 2, "loop_start": 1, "loop_end": 3})
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate.weight"] = ([n_experts, D], "BF16")
        tensors[p + "mlp.experts.gate_up_proj"] = ([n_experts, 2 * I, D], "BF16")
        tensors[p + "mlp.experts.down_proj"] = ([n_experts, D, I], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    _write_st_header(mdir / "model.safetensors", tensors)
    return mdir


class _SynthMoEExperts(nn.Module):
    def __init__(self, l_idx: int, E: int, D: int, I: int):
        super().__init__()
        g = torch.Generator().manual_seed(700 + l_idx)
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, generator=g) * 0.2)
        self.down_proj = nn.Parameter(torch.randn(E, D, I, generator=g) * 0.2)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x_flat)
        inter = self.down_proj.shape[-1]
        for e in range(self.num_experts):
            mask = idx_flat == e
            if not bool(mask.any()):
                continue
            tp, kp = torch.where(mask)
            gu = F.linear(x_flat[tp], self.gate_up_proj[e])
            h = self.act_fn(gu[:, :inter]) * gu[:, inter:]
            ye = F.linear(h, self.down_proj[e])
            out.index_add_(0, tp, ye * w_flat[tp, kp].unsqueeze(-1))
        return out.reshape(orig_shape)


class _SynthMoELayer(nn.Module):
    def __init__(self, l_idx: int, E: int, D: int, I: int, top_k: int = 2):
        super().__init__()
        torch.manual_seed(500 + l_idx)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(D, D, bias=False)
        self.self_attn.k_proj = nn.Linear(D, D // 2, bias=False)
        self.self_attn.v_proj = nn.Linear(D, D // 2, bias=False)
        self.self_attn.o_proj = nn.Linear(D, D, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(D, E, bias=False)
        self.mlp.experts = _SynthMoEExperts(l_idx, E, D, I)
        self._top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.self_attn.o_proj(self.self_attn.q_proj(x) * 0.05)
        h = x + a
        B, S, D = h.shape
        T = B * S
        logits = self.mlp.gate(h.reshape(T, D))
        vals, idx = torch.topk(logits, k=self._top_k, dim=-1)
        wts = F.softmax(vals.float(), dim=-1).to(h.dtype)
        m = self.mlp.experts(h.reshape(T, D), idx, wts).reshape(B, S, D) * 0.1
        return h + m


def _make_synth_moe_arch(
    *, n_layers: int = 4, D: int = 32, I: int = 32, V: int = 64, E: int = 8, top_k: int = 2,
    looped_history: bool = False,
):
    sched = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0)] if looped_history else [(l, 0) for l in range(n_layers)]

    class _Arch:
        def __init__(self):
            torch.manual_seed(42)
            self._emb = nn.Embedding(V, D)
            self._head = torch.randn(V, D) * 0.15
            self._layers = [_SynthMoELayer(l, E, D, I, top_k=top_k) for l in range(n_layers)]
            self.schedule = list(sched)
            self.layer_types = ["full_attention"] * n_layers
            self.read_pool = None
            self.dev = torch.device("cpu")
            self.has_history = bool(looped_history)

        def embed(self, ids):
            return self._emb(ids)

        def read_layer(self, l: int, pool=None):
            return {k: v.detach().clone() for k, v in self._layers[l].state_dict().items()}

        def build_layer(self, l: int, raw: dict | None = None):
            mod = _SynthMoELayer(l, E, D, I, top_k=top_k)
            mod.load_state_dict(raw if raw is not None else self._layers[l].state_dict())
            return mod

        def layer_prefix(self, l: int):
            return f"model.layers.{l}."

        def experts(self, mod):
            return mod.mlp.experts

        def router(self, mod):
            return mod.mlp.gate

        def run_layer(self, mod, l, x, ids, app: int | None = None):
            return mod(x)

        def final(self, x):
            return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def head_weight(self):
            return self._head

        def logits(self, h, W):
            return h @ W.T

        def history_refs(self, app_idx: int) -> dict[str, list[int]]:
            # Real multi-step residual history: depends on step 0, prior step, and step-2 when available.
            refs = sorted({0, max(0, app_idx - 1), app_idx})
            return {"h": refs}

        def history_pack(self, app_idx: int, slots: dict[int, torch.Tensor]) -> torch.Tensor:
            ks = sorted(slots.keys())
            cur = slots[ks[-1]]
            if len(ks) == 1:
                return cur
            prev_avg = sum(slots[k] for k in ks[:-1]) / float(len(ks) - 1)
            return cur + 0.05 * prev_avg

        def history_out(self, y: torch.Tensor) -> torch.Tensor:
            return y

    if not looped_history:
        # Remove history methods on non-history arch so arch_schedule_info sets has_history=False.
        del _Arch.history_refs, _Arch.history_pack, _Arch.history_out
    return _Arch


def _max_curve_diff(doc_a: dict, doc_b: dict) -> float:
    assert sorted(doc_a["units"].keys()) == sorted(doc_b["units"].keys())
    max_d = 0.0
    for uid, ua in doc_a["units"].items():
        ub = doc_b["units"][uid]
        for w, va in ua.items():
            max_d = max(max_d, abs(float(va) - float(ub[w])))
    return max_d


# ---------------------------------------------------------------------------------------------------- 1. Multi-GPU --clean-only
@pytest.mark.parametrize("looped_history", [False, True])
def test_parallel_clean_shards_match_single_gpu_and_planted_faults(tmp_path: Path, monkeypatch, looped_history: bool):
    """Multi-shard ``--clean-shard`` + ``--clean-merge`` matches single-worker ``--clean-only`` (<=1e-5) with RED controls."""
    import fitq.convert.arch as conv_arch

    mdir = _make_moe_headers(tmp_path / "m", n_layers=4, D=32, I=32, V=64, n_experts=6, top_k=2, looped=looped_history)
    tdir = _make_calib_dir(tmp_path / "t", rows=14, seq_len=8, vocab=64)
    ArchCls = _make_synth_moe_arch(n_layers=4, D=32, I=32, V=64, E=6, top_k=2, looped_history=looped_history)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchCls())

    cc_ref = tmp_path / "cc_ref"
    auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_ref", device="cpu", max_rows=6, max_tokens=8,
        route_rows=12, clean_cache_dir=cc_ref, clean_only=True,
    )
    meta_ref = json.loads((cc_ref / "clean_meta.json").read_text(encoding="utf-8"))

    # 3-shard parallel clean via os.pwrite -> merge_clean_shards
    cc_par = tmp_path / "cc_par"
    for i in range(3):
        auto_sensitivity.run_auto_sensitivity(
            mdir, tdir, tmp_path / f"out_s{i}", device="cpu", max_rows=6, max_tokens=8,
            route_rows=12, clean_cache_dir=cc_par, clean_shard=f"{i}/3",
        )
    # Planted-fault control A: missing shard file must FAIL loudly
    cc_missing = tmp_path / "cc_missing"
    import shutil
    shutil.copytree(cc_par, cc_missing)
    (cc_missing / "clean_shard_2.json").unlink()
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="missing clean_shard_2.json"):
        probe_math.merge_clean_shards(cc_missing, 3)

    # Planted-fault control B: signature mismatch on shard 1 must FAIL loudly
    cc_badsig = tmp_path / "cc_badsig"
    shutil.copytree(cc_par, cc_badsig)
    sd1 = json.loads((cc_badsig / "clean_shard_1.json").read_text(encoding="utf-8"))
    sd1["signature"]["seed"] = 999
    (cc_badsig / "clean_shard_1.json").write_text(json.dumps(sd1), encoding="utf-8")
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="signature mismatch"):
        probe_math.merge_clean_shards(cc_badsig, 3)

    # Planted-fault control C: truncated .tmp_h001.bin must FAIL loudly
    cc_trunc = tmp_path / "cc_trunc"
    shutil.copytree(cc_par, cc_trunc)
    (cc_trunc / ".tmp_h001.bin").write_bytes(b"\x00" * 16)
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="size"):
        probe_math.merge_clean_shards(cc_trunc, 3)

    # Planted-fault control D: overlapping row_range must FAIL loudly
    cc_ov = tmp_path / "cc_ov"
    shutil.copytree(cc_par, cc_ov)
    sd2 = json.loads((cc_ov / "clean_shard_2.json").read_text(encoding="utf-8"))
    sd2["row_range"] = [3, 6]
    (cc_ov / "clean_shard_2.json").write_text(json.dumps(sd2), encoding="utf-8")
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="contiguous partition"):
        probe_math.merge_clean_shards(cc_ov, 3)

    # Valid merge succeeds, renames all .tmp_h*.bin -> h*.bin, removes clean_shard_*.json
    m_res = probe_math.merge_clean_shards(cc_par, 3)
    assert Path(m_res["path"]).is_file()
    assert not list(cc_par.glob(".tmp_*"))
    assert not list(cc_par.glob("clean_shard_*.json"))

    meta_par = json.loads((cc_par / "clean_meta.json").read_text(encoding="utf-8"))
    assert meta_par == meta_ref, "merged clean_meta.json differs from single-GPU clean-only!"

    # Compare every h*.bin and h_final_norm.bin tensor within FP32 <= 1e-5
    all_files = [ent["file"] for ent in meta_ref["entries"].values()] + [meta_ref["final_norm"]["file"]]
    assert len(all_files) >= 6
    for fname in all_files:
        b_ref = (cc_ref / fname).read_bytes()
        b_par = (cc_par / fname).read_bytes()
        assert len(b_ref) == len(b_par) and len(b_ref) > 0
        t_ref = torch.frombuffer(bytearray(b_ref), dtype=torch.float32)
        t_par = torch.frombuffer(bytearray(b_par), dtype=torch.float32)
        assert float((t_ref - t_par).abs().max().item()) <= 1e-5, f"{fname} diverged!"

    # Edge case: more shards than KL rows (N=4 > B=2) still produces exact match!
    cc_small_ref = tmp_path / "cc_small_ref"
    auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_sref", device="cpu", max_rows=2, max_tokens=8,
        route_rows=6, clean_cache_dir=cc_small_ref, clean_only=True,
    )
    cc_small_par = tmp_path / "cc_small_par"
    for i in range(4):
        auto_sensitivity.run_auto_sensitivity(
            mdir, tdir, tmp_path / f"out_sp{i}", device="cpu", max_rows=2, max_tokens=8,
            route_rows=6, clean_cache_dir=cc_small_par, clean_shard=f"{i}/4",
        )
    probe_math.merge_clean_shards(cc_small_par, 4)
    assert json.loads((cc_small_par / "clean_meta.json").read_text()) == json.loads((cc_small_ref / "clean_meta.json").read_text())


def test_run_parallel_clean_adaptive_moe_waves_match_single_worker(tmp_path: Path, monkeypatch):
    """3-phase ``run_parallel_clean`` runs adaptive Phase-2 ``--route-only-slice`` waves and matches single-worker identically."""
    import fitq.convert.arch as conv_arch

    mdir = _make_moe_headers(tmp_path / "m_ad", n_layers=3, D=32, I=32, V=64, n_experts=16, top_k=2, looped=False)
    # 64 rows, 2 domains, E=16, seq_len=4 -> initial 16 rows has ~2 hits/expert/domain (<10), forcing Phase-2 adaptive waves!
    tdir = _make_calib_dir(tmp_path / "t_ad", rows=64, seq_len=4, vocab=64)
    ArchCls = _make_synth_moe_arch(n_layers=3, D=32, I=32, V=64, E=16, top_k=2, looped_history=False)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchCls())
    monkeypatch.setattr(auto_sensitivity, "ADAPTIVE_ROUTE_BATCH_ROWS", 12)

    cc_single = tmp_path / "cc_single_ad"
    auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_single_ad", device="cpu", max_rows=4, max_tokens=4,
        route_rows="auto", clean_cache_dir=cc_single, clean_only=True,
    )
    meta_single = json.loads((cc_single / "clean_meta.json").read_text(encoding="utf-8"))
    assert meta_single["route_rows_used"] > 16, "test setup must exercise adaptive routing beyond initial 16 rows!"

    # Run 3-phase run_parallel_clean across 2 simulated GPUs using in-process auto_sensitivity.main
    cc_par = tmp_path / "cc_par_ad"
    calls: list[list[str]] = []

    class _SyncProc:
        def __init__(self, rc: int):
            self._rc = rc
        def wait(self) -> int:
            return self._rc
        def poll(self) -> int:
            return self._rc

    def _fake_spawn(mod: str, argv: list[str], extra_env=None):
        assert mod == "fitq.budget.auto_sensitivity"
        calls.append(list(argv))
        return _SyncProc(auto_sensitivity.main(argv))

    def _fake_run(mod: str, argv: list[str], extra_env=None) -> int:
        assert mod == "fitq.budget.auto_sensitivity"
        calls.append(list(argv))
        return auto_sensitivity.main(argv)

    clean_argv = [
        "--model", str(mdir), "--text", str(tdir), "--out", str(tmp_path / "out_par_ad"),
        "--device", "cpu", "--max-rows", "4", "--max-tokens", "4",
        "--route-rows", "auto", "--clean-cache", str(cc_par), "--clean-only",
    ]
    rc = subprocess_orch.run_parallel_clean(
        "fitq.budget.auto_sensitivity", clean_argv, clean_cache_dir=cc_par, gpus=["0", "1"],
        adaptive_batch_rows=12, run_stage_fn=_fake_run, spawn_stage_fn=_fake_spawn,
    )
    assert rc == 0
    assert any("--clean-shard" in c for c in calls)
    route_calls = [c for c in calls if "--route-only-slice" in c]
    assert len(route_calls) >= 2, f"expected Phase-2 --route-only-slice waves, got calls={calls}"
    assert any("--clean-merge" in c for c in calls)

    meta_par = json.loads((cc_par / "clean_meta.json").read_text(encoding="utf-8"))
    assert meta_par == meta_single
    assert not list(cc_par.glob("clean_route_*.json"))
    for fname in [ent["file"] for ent in meta_single["entries"].values()] + [meta_single["final_norm"]["file"]]:
        t0 = torch.frombuffer(bytearray((cc_single / fname).read_bytes()), dtype=torch.float32)
        t1 = torch.frombuffer(bytearray((cc_par / fname).read_bytes()), dtype=torch.float32)
        assert float((t0 - t1).abs().max().item()) <= 1e-5


# ---------------------------------------------------------------------------------------------------- 2. Wave-batched propagation
@pytest.mark.parametrize("looped_history", [False, True])
@pytest.mark.parametrize("use_clean_cache", [False, True])
def test_wave_batched_propagation_exact_parity_and_3x_memory_drop(
    tmp_path: Path, monkeypatch, looped_history: bool, use_clean_cache: bool,
):
    """``--stream-wave-size 2`` matches full-batch sensitivity (<=1e-5) while cutting peak live stream memory >= 3x."""
    import fitq.convert.arch as conv_arch

    mdir = _make_moe_headers(tmp_path / "m_w", n_layers=4, D=32, I=32, V=64, n_experts=4, top_k=2, looped=looped_history)
    tdir = _make_calib_dir(tmp_path / "t_w", rows=8, seq_len=8, vocab=64)
    ArchCls = _make_synth_moe_arch(n_layers=4, D=32, I=32, V=64, E=4, top_k=2, looped_history=looped_history)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchCls())

    cc_dir = (tmp_path / "cc_w") if use_clean_cache else None
    if cc_dir is not None:
        auto_sensitivity.run_auto_sensitivity(
            mdir, tdir, tmp_path / "out_cc", device="cpu", max_rows=4, max_tokens=8,
            route_rows=4, clean_cache_dir=cc_dir, clean_only=True,
        )

    res_full = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_full", device="cpu", max_rows=4, max_tokens=8,
        route_rows=4, clean_cache_dir=cc_dir, stream_wave_size=128,
    )
    res_w2 = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_w2", device="cpu", max_rows=4, max_tokens=8,
        route_rows=4, clean_cache_dir=cc_dir, stream_wave_size=2,
    )

    assert res_full["stream_stats"]["num_waves"] == 1
    assert res_w2["stream_stats"]["num_waves"] >= 4
    assert _max_curve_diff(res_full["document"], res_w2["document"]) <= 1e-5
    assert res_full["document"]["route_counts"] == res_w2["document"]["route_counts"]
    assert res_full["document"]["routed_energy"] == res_w2["document"]["routed_energy"]
    assert res_full["document"]["expert_errors"] == res_w2["document"]["expert_errors"]

    # Peak live stream memory drops by >= 3x!
    peak_full_b = res_full["stream_stats"]["peak_live_bytes"]
    peak_w2_b = res_w2["stream_stats"]["peak_live_bytes"]
    peak_full_s = res_full["stream_stats"]["peak_live_slots"]
    peak_w2_s = res_w2["stream_stats"]["peak_live_slots"]
    assert peak_full_b > 0 and peak_w2_b > 0
    assert peak_full_b >= 3 * peak_w2_b, f"expected >=3x byte reduction, got full={peak_full_b} vs w2={peak_w2_b}"
    assert peak_full_s >= 3 * peak_w2_s, f"expected >=3x slot reduction, got full={peak_full_s} vs w2={peak_w2_s}"

    # Tight FITQ_SENS_STREAM_RAM_CAP_BYTES with stream_wave_size='auto' triggers waves automatically and stays exact!
    monkeypatch.setenv("FITQ_SENS_STREAM_RAM_CAP_BYTES", str(8 * 1024))
    res_auto_tight = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_auto_tight", device="cpu", max_rows=4, max_tokens=8,
        route_rows=4, clean_cache_dir=cc_dir, stream_wave_size="auto",
    )
    assert res_auto_tight["stream_stats"]["wave_size"] == 2
    assert res_auto_tight["stream_stats"]["num_waves"] >= 4
    assert _max_curve_diff(res_full["document"], res_auto_tight["document"]) <= 1e-5


def test_stream_wave_size_auto_clamping_and_validation():
    """``resolve_stream_wave_size`` divides RAM budget by ``num_shards``, caps auto waves at <= 12
    to prevent host RAM bloat on large servers, floors at 2 on tight hosts, and rejects invalid inputs."""
    slot_256m = 256 << 20
    # High-RAM host (e.g. 256-512 GiB server): auto wave size caps at 12 (explicit int still overrides)
    assert probe_math.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=64 << 30, slot_bytes=slot_256m,
        est_live_slots_per_stream=1, total_streams=40, has_history=False,
    ) == 12
    assert probe_math.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=64 << 30, slot_bytes=slot_256m,
        est_live_slots_per_stream=10, total_streams=40, has_history=True,
    ) == 12
    assert probe_math.resolve_stream_wave_size(
        24, stream_ram_cap_bytes=64 << 30, slot_bytes=slot_256m,
        est_live_slots_per_stream=1, total_streams=40, has_history=False,
    ) == 24
    # Multi-GPU num_shards division avoids N* overshoot on 64-128 GiB hosts
    assert probe_math.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=16 << 30, slot_bytes=slot_256m,
        est_live_slots_per_stream=1, total_streams=40, has_history=False, num_shards=4,
    ) == 12
    assert probe_math.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=64 << 30, slot_bytes=slot_256m,
        est_live_slots_per_stream=10, total_streams=40, has_history=True, num_shards=4,
    ) == 6
    # Tight host: dynamically sized & floored at 2
    assert probe_math.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=2 << 30, slot_bytes=slot_256m,
        est_live_slots_per_stream=1, total_streams=40, has_history=False,
    ) == 8
    assert probe_math.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=2 << 30, slot_bytes=slot_256m,
        est_live_slots_per_stream=10, total_streams=40, has_history=True,
    ) == 2
    # Invalid values raise loudly
    for bad in (0, -3, True, False, "bogus"):
        with pytest.raises(auto_sensitivity.AutoSensitivityError, match="--stream-wave-size"):
            probe_math.resolve_stream_wave_size(
                bad, stream_ram_cap_bytes=1 << 30, slot_bytes=1024,
                est_live_slots_per_stream=1, total_streams=4, has_history=False,
            )
    for bad_s in (0, -1, True, False):
        with pytest.raises(auto_sensitivity.AutoSensitivityError, match="num_shards"):
            probe_math.resolve_stream_wave_size(
                "auto", stream_ram_cap_bytes=1 << 30, slot_bytes=1024,
                est_live_slots_per_stream=1, total_streams=4, has_history=False, num_shards=bad_s,
            )


def test_wave_parity_planted_fault_control(tmp_path: Path, monkeypatch):
    """Planted-fault RED control: perturbing weights on one run MUST be caught by _max_curve_diff > 1e-4."""
    import fitq.convert.arch as conv_arch

    mdir = _make_moe_headers(tmp_path / "m_pf", n_layers=4, D=32, I=32, V=64, n_experts=4, top_k=2, looped=False)
    tdir = _make_calib_dir(tmp_path / "t_pf", rows=4, seq_len=8, vocab=64)
    ArchA = _make_synth_moe_arch(n_layers=4, D=32, I=32, V=64, E=4, top_k=2, looped_history=False)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchA())
    doc_a = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "oa", device="cpu", max_rows=4, max_tokens=8, route_rows=4, stream_wave_size=128,
    )["document"]

    class _MutArch(ArchA):
        def build_layer(self, l: int, raw: dict | None = None):
            mod = super().build_layer(l, raw=raw)
            if l == 1:
                with torch.no_grad():
                    mod.self_attn.q_proj.weight.mul_(15.0)
                    mod.mlp.experts.down_proj.mul_(10.0)
            return mod

    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: _MutArch())
    doc_b = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "ob", device="cpu", max_rows=4, max_tokens=8, route_rows=4, stream_wave_size=2,
    )["document"]
    assert _max_curve_diff(doc_a, doc_b) > 1e-4, "planted-fault control failed to detect mutated sensitivity!"


# ---------------------------------------------------------------------------------------------------- 3. /dev/shm fast path
def test_shm_clean_cache_fast_path_selection_and_guaranteed_cleanup(tmp_path: Path, monkeypatch):
    """``select_shm_clean_cache_dir`` gates on 1.5x headroom and ``run_parallel_shard_merge`` leaves 0 stale shm files."""
    mdir = _make_moe_headers(tmp_path / "m_shm", n_layers=4, D=32, I=32, V=64, n_experts=4, top_k=2, looped=True)
    est_b = memory.estimate_sens_clean_cache_bytes(mdir, max_rows=32, max_tokens=1024)
    # 4 layers + 2 extra loop apps = 6 apps -> ((6 + 1) * 32 + 32) * 32 * 1024 * 4 = 33,554,432 bytes
    assert est_b == 8 * 32 * 1024 * 32 * 4
    # Looped model with loop_layer_index_start/end + loop_num_passes (24 layers, 6..18 looped 3x -> 48 apps, ~15.10 GB)
    mdir_ink = tmp_path / "m_shm_loop_passes"
    mdir_ink.mkdir()
    (mdir_ink / "config.json").write_text(json.dumps({
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "loop_layer_index_start": 6,
            "loop_layer_index_end": 18,
            "loop_num_passes": 3,
        },
    }), encoding="utf-8")
    est_ink = memory.estimate_sens_clean_cache_bytes(mdir_ink, max_rows=32, max_tokens=1024)
    assert est_ink == (49 * 2304 + 2304) * 32 * 1024 * 4
    # Nested loop_config (core_start/core_end/num_passes) resolves identically
    mdir_lc = tmp_path / "m_shm_loop_cfg"
    mdir_lc.mkdir()
    (mdir_lc / "config.json").write_text(json.dumps({
        "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
        },
    }), encoding="utf-8")
    assert memory.estimate_sens_clean_cache_bytes(mdir_lc, max_rows=32, max_tokens=1024) == est_ink

    # Non-looped hc_count=4 model: (n_layers + 1) * (4 * D) + D
    mdir_hc = tmp_path / "m_shm_hc"
    mdir_hc.mkdir()
    (mdir_hc / "config.json").write_text(json.dumps({
        "text_config": {"hidden_size": 2048, "num_hidden_layers": 40, "hc_count": 4},
    }), encoding="utf-8")
    assert memory.estimate_sens_clean_cache_bytes(mdir_hc, max_rows=32, max_tokens=1024) == (41 * 8192 + 2048) * 32 * 1024 * 4

    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    req_cc = tmp_path / "sens" / "clean_cache"

    # Insufficient headroom (< 1.5x) with equal work-dir free space -> returns None
    assert subprocess_orch.select_shm_clean_cache_dir(
        req_cc, est_b, shm_root=fake_shm, free_bytes_fn=lambda _p: int(est_b * 1.4),
    ) is None
    # Below 1.5x, but /dev/shm has strictly more free space than work dir AND >= 1.15x AND RAM headroom -> selects /dev/shm
    got_fb = subprocess_orch.select_shm_clean_cache_dir(
        req_cc,
        est_b,
        shm_root=fake_shm,
        free_bytes_fn=lambda p: int(est_b * 1.30) if Path(p) == fake_shm else int(est_b * 0.90),
        avail_ram_fn=lambda: int(est_b * 1.40),
    )
    assert got_fb is not None and got_fb.parent == fake_shm and got_fb.name.startswith("fitq-clean-")
    # Same /dev/shm > work-dir case, but tight cgroup/host RAM (< 1.15x) -> refuses /dev/shm
    assert subprocess_orch.select_shm_clean_cache_dir(
        req_cc,
        est_b,
        shm_root=fake_shm,
        free_bytes_fn=lambda p: int(est_b * 1.30) if Path(p) == fake_shm else int(est_b * 0.90),
        avail_ram_fn=lambda: int(est_b * 1.10),
    ) is None
    # /dev/shm below 1.15x even when strictly larger than work dir -> refuses /dev/shm
    assert subprocess_orch.select_shm_clean_cache_dir(
        req_cc,
        est_b,
        shm_root=fake_shm,
        free_bytes_fn=lambda p: int(est_b * 1.10) if Path(p) == fake_shm else int(est_b * 0.50),
        avail_ram_fn=lambda: int(est_b * 4.00),
    ) is None
    # /dev/shm >= 1.15x but work dir has MORE free space -> stays on work dir
    assert subprocess_orch.select_shm_clean_cache_dir(
        req_cc,
        est_b,
        shm_root=fake_shm,
        free_bytes_fn=lambda p: int(est_b * 1.30) if Path(p) == fake_shm else int(est_b * 2.00),
        avail_ram_fn=lambda: int(est_b * 4.00),
    ) is None
    # Sufficient headroom (>= 1.5x) -> returns fake_shm/fitq-clean-...
    got_shm = subprocess_orch.select_shm_clean_cache_dir(
        req_cc, est_b, shm_root=fake_shm, free_bytes_fn=lambda _p: int(est_b * 2.0),
    )
    assert got_shm is not None and got_shm.parent == fake_shm and got_shm.name.startswith("fitq-clean-")
    # Env opt-out disables /dev/shm
    monkeypatch.setenv("FITQ_SENS_NO_SHM", "1")
    assert subprocess_orch.select_shm_clean_cache_dir(
        req_cc, est_b, shm_root=fake_shm, free_bytes_fn=lambda _p: int(est_b * 10.0),
    ) is None
    monkeypatch.delenv("FITQ_SENS_NO_SHM", raising=False)

    # Full run_parallel_shard_merge with fake_shm: verifies rewrite + 0 stale files on BOTH success & failure!
    sens_dir = tmp_path / "sens_run"
    cc_disk = sens_dir / "clean_cache"
    sh0, sh1 = sens_dir / "shard_0", sens_dir / "shard_1"
    seen_cc_paths: list[str] = []

    class _FakeProc:
        def __init__(self, rc: int = 0):
            self._rc = rc
        def wait(self) -> int:
            return self._rc
        def poll(self) -> int:
            return self._rc

    def _spawn_ok(mod: str, argv: list[str], extra_env=None):
        cc_val = subprocess_orch._extract_flag_value(argv, "--clean-cache")
        assert cc_val is not None
        seen_cc_paths.append(cc_val)
        cc_p = Path(cc_val)
        cc_p.mkdir(parents=True, exist_ok=True)
        if "--clean-shard" in argv:
            sh_i = int(argv[argv.index("--clean-shard") + 1].split("/")[0])
            (cc_p / f"clean_shard_{sh_i}.json").write_text(json.dumps({
                "format": probe_math.CLEAN_SHARD_FORMAT, "shard": sh_i, "num_shards": 2,
                "is_adaptive_route": False, "n_experts": 0, "adapt_pool_rows": 0,
            }), encoding="utf-8")
        return _FakeProc(0)

    def _run_ok(mod: str, argv: list[str], extra_env=None) -> int:
        if "--clean-merge" in argv:
            cc_p = Path(subprocess_orch._extract_flag_value(argv, "--clean-cache") or "")
            (cc_p / "clean_meta.json").write_text("{}", encoding="utf-8")
        elif "--merge" in argv:
            sens_dir.mkdir(parents=True, exist_ok=True)
            (sens_dir / "sensitivity.json").write_text(json.dumps({"units": [{"uid": "L0.attn"}]}), encoding="utf-8")
        return 0

    stage = {
        "name": "sensitivity",
        "module": "fitq.budget.auto_sensitivity",
        "multi_gpu": {
            "gpus": ["0", "1"],
            "clean_cache_dir": str(cc_disk),
            "clean_argv": ["--model", str(mdir), "--text", str(tmp_path), "--out", str(sens_dir),
                           "--max-rows", "4", "--max-tokens", "8", "--clean-cache", str(cc_disk), "--clean-only"],
            "shards": [
                {"gpu": "0", "shard": "0/2", "out": str(sh0), "argv": ["--shard", "0/2", "--clean-cache", str(cc_disk)]},
                {"gpu": "1", "shard": "1/2", "out": str(sh1), "argv": ["--shard", "1/2", "--clean-cache", str(cc_disk)]},
            ],
            "merge_argv": ["--merge", str(sh0), str(sh1), "--out", str(sens_dir)],
        },
    }
    rc = subprocess_orch.run_parallel_shard_merge(
        stage, run_stage_fn=_run_ok, spawn_stage_fn=_spawn_ok, shm_root=fake_shm,
    )
    assert rc == 0
    assert seen_cc_paths and all(Path(p).parent == fake_shm for p in seen_cc_paths), seen_cc_paths
    assert not cc_disk.exists(), "clean_cache should have stayed in /dev/shm, not on disk!"
    assert list(fake_shm.iterdir()) == [], f"stale files left in fake_shm after success: {list(fake_shm.iterdir())}"
    assert len(subprocess_orch._ACTIVE_SHM_DIRS) == 0

    # Failure control: shard exits non-zero -> fake_shm STILL has 0 stale files!
    def _spawn_fail(mod: str, argv: list[str], extra_env=None):
        cc_p = Path(subprocess_orch._extract_flag_value(argv, "--clean-cache") or "")
        cc_p.mkdir(parents=True, exist_ok=True)
        (cc_p / ".tmp_h000.bin").write_bytes(b"stale")
        return _FakeProc(1)

    rc_fail = subprocess_orch.run_parallel_shard_merge(
        stage, run_stage_fn=_run_ok, spawn_stage_fn=_spawn_fail, terminate_procs_fn=lambda _ps: None, shm_root=fake_shm,
    )
    assert rc_fail == 1
    assert list(fake_shm.iterdir()) == [], f"stale files leaked in fake_shm after failure: {list(fake_shm.iterdir())}"
    assert len(subprocess_orch._ACTIVE_SHM_DIRS) == 0

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for B3 bit-exact converter speedups:
  1. Code-aware multi-GPU expert load balancing with deterministic resume-safe chunk identities.
  2. Sensitivity bounded GPU hidden-state cache in _TensorSpillStore / auto_sensitivity (0-bit exact).
  3. Triangle-only symmetric dense H_out temp files (~50% disk reduction, backward-compatible, 0-bit exact)
     and resident-byte WritePool throttling (deadlock-free, byte-exact container output).
"""
from __future__ import annotations

import contextlib
import hashlib
import heapq
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from fitq.budget.sens_io import AutoSensitivityError, _TensorSpillStore
from fitq.convert import driver_workers, hout as fq_hout
from fitq.convert.layer import LayerCtx, _choice_cost_weight, plan_expert_tap_chunks
from fitq.convert.sources import HoutSource
from fitq.format.codes import CodeChoice, resolve_effort
from fitq.format.container import (
    DirectWriter,
    HxFormatError,
    Names,
    Plain8Tensor,
    WritePool,
    save_prepacked_source,
)
from fitq.format.hadamard import Rotations


# ----------------------------------------------------------------------------------------------------
# 1. Code-aware multi-GPU expert load balancing
# ----------------------------------------------------------------------------------------------------
def _sim_lpt_makespan(chunk_costs: list[int], n_gpus: int) -> tuple[int, float]:
    """Simulate dynamic multi-GPU claiming in queue order; returns (makespan, max/mean skew)."""
    loads = [0] * n_gpus
    heapq.heapify(loads)
    for c in chunk_costs:
        cur = heapq.heappop(loads)
        heapq.heappush(loads, cur + c)
    makespan = max(loads)
    mean = sum(loads) / float(n_gpus)
    return makespan, (makespan / mean if mean > 0 else 1.0)


def test_b3_code_aware_cost_weights_and_lpt_ordering():
    """Code-aware weights rank slow codes (fq4p5, fq1p5) ahead of fast codes (fq1, fq2, fq0p5),
    scale with beam & starts, separate distinct starts into pure buckets, preserve deterministic
    chunk identities across resume, and reduce multi-GPU makespan/skew vs beam-only scheduling."""
    c_fq0p5 = CodeChoice("fq0p5", effort="1x", snapshot="2.0-dev", starts=1)
    c_fq1 = CodeChoice("fq1", effort="1x", snapshot="2.0-dev", starts=1)
    c_fq1_s2 = CodeChoice("fq1", effort="1x", snapshot="2.0-dev", starts=2)
    c_fq1_s4 = CodeChoice("fq1", effort="1x", snapshot="2.0-dev", starts=4)
    c_fq1p5 = CodeChoice("fq1p5", effort="1x", snapshot="2.0-dev", starts=1)
    c_fq2 = CodeChoice("fq2", effort="1x", snapshot="2.0-dev", starts=1)
    c_fq3 = CodeChoice("fq3", effort="1x", snapshot="2.0-dev", starts=1)
    c_fq4 = CodeChoice("fq4", effort="1x", snapshot="2.0-dev", starts=1)
    c_fq4p5 = CodeChoice("fq4p5", effort="1x", snapshot="2.0-dev", starts=1)
    c_fq4p5_k512 = CodeChoice("fq4p5", effort="keep512", snapshot="2.0-dev", starts=1)

    # Measured ordering at default effort & equal beam
    assert _choice_cost_weight(c_fq4p5) > _choice_cost_weight(c_fq1p5)
    assert _choice_cost_weight(c_fq1p5) > _choice_cost_weight(c_fq4) > _choice_cost_weight(c_fq3)
    assert _choice_cost_weight(c_fq3) > _choice_cost_weight(c_fq2) > _choice_cost_weight(c_fq1)
    assert _choice_cost_weight(c_fq4p5) > 5 * _choice_cost_weight(c_fq1)

    # Linear in starts and monotonic in keep
    assert _choice_cost_weight(c_fq1_s2) == 2 * _choice_cost_weight(c_fq1)
    assert _choice_cost_weight(c_fq1_s4) == 4 * _choice_cost_weight(c_fq1)
    assert _choice_cost_weight(c_fq4p5) > _choice_cost_weight(c_fq4p5_k512)

    # FITQ 1.0 ordering preserved
    c_t2 = CodeChoice("t2", effort=resolve_effort("t2", "2x"), snapshot="1.0")
    c_t2p5 = CodeChoice("t2p5", effort=resolve_effort("t2p5", "2x"), snapshot="1.0")
    c_t4 = CodeChoice("t4", effort="keep512", snapshot="1.0")
    assert _choice_cost_weight(c_t2) > _choice_cost_weight(c_t2p5) > _choice_cost_weight(c_t4)

    # Distinct starts are NOT mixed in the same tap chunk
    pfx, xm = "model.layers.0.", "mlp.experts"
    wmap_s = {}
    for e in range(32):
        ch = c_fq1_s4 if (e % 2 == 0) else c_fq1
        wmap_s[f"{pfx}{xm}.{e}.gate_up"] = ch
        wmap_s[f"{pfx}{xm}.{e}.down"] = ch
    ctx_s = LayerCtx(choice=c_fq2, rots=Rotations(0, "cpu"), device="cpu", expert_chunk=8, width_choice=wmap_s)
    plans_s = plan_expert_tap_chunks(32, tap_chunk=16, expert_chunk=8, ctx=ctx_s, pfx=pfx, xm=xm)
    assert len(plans_s) == 2
    assert {ctx_s.choice_of("experts", f"{pfx}{xm}.{e}.gate_up").starts for e in plans_s[0][1]} == {4}
    assert {ctx_s.choice_of("experts", f"{pfx}{xm}.{e}.gate_up").starts for e in plans_s[1][1]} == {1}

    # Mixed-width Qwen4-like 256-expert layer: slow fq1p5 (K=512) & fq4p5 MUST schedule BEFORE fast fq1/fq2 (K=1024)
    E = 256
    spec_counts = [
        ((c_fq2, c_fq2), 96),
        ((c_fq1, c_fq2), 64),
        ((c_fq1p5, c_fq1p5), 32),
        ((c_fq4p5, c_fq4p5), 16),
        ((c_fq0p5, c_fq1), 48),
    ]
    wmap = {}
    ei = 0
    for (cgu, cdn), cnt in spec_counts:
        for _ in range(cnt):
            wmap[f"{pfx}{xm}.{ei}.gate_up"] = cgu
            wmap[f"{pfx}{xm}.{ei}.down"] = cdn
            ei += 1
    assert ei == E

    ctx = LayerCtx(choice=c_fq2, rots=Rotations(0, "cpu"), device="cpu", expert_chunk=8, width_choice=wmap)
    plans_a = plan_expert_tap_chunks(E, tap_chunk=16, expert_chunk=8, ctx=ctx, pfx=pfx, xm=xm)
    # Resume determinism: fresh LayerCtx produces byte-identical chunk IDs, expert lists, and sub-keys
    ctx_resume = LayerCtx(choice=c_fq2, rots=Rotations(0, "cpu"), device="cpu", expert_chunk=8, width_choice=dict(wmap))
    plans_b = plan_expert_tap_chunks(E, tap_chunk=16, expert_chunk=8, ctx=ctx_resume, pfx=pfx, xm=xm)
    assert plans_a == plans_b
    assert sorted(e for _, es, _ in plans_a for e in es) == list(range(E))

    # First chunk MUST be the heaviest fq4p5 bucket, followed by fq1p5 chunks
    first_code = ctx.choice_of("experts", f"{pfx}{xm}.{plans_a[0][1][0]}.gate_up").name
    second_code = ctx.choice_of("experts", f"{pfx}{xm}.{plans_a[1][1][0]}.gate_up").name
    assert first_code == "fq4p5"
    assert second_code == "fq1p5"

    # Compare true-cost 4-GPU makespan: code-aware LPT vs legacy beam-only LPT
    def _true_chunk_cost(es: list[int]) -> int:
        return sum(
            2 * _choice_cost_weight(ctx.choice_of("experts", f"{pfx}{xm}.{e}.gate_up"))
            + _choice_cost_weight(ctx.choice_of("experts", f"{pfx}{xm}.{e}.down"))
            for e in es
        )

    def _legacy_beam_cost(es: list[int]) -> int:
        return sum(
            int(ctx.choice_of("experts", f"{pfx}{xm}.{e}.gate_up").keep)
            + int(ctx.choice_of("experts", f"{pfx}{xm}.{e}.down").keep)
            for e in es
        )

    code_aware_costs = [_true_chunk_cost(es) for _, es, _ in plans_a]
    legacy_order = sorted(plans_a, key=lambda item: (-_legacy_beam_cost(item[1]), item[1][0]))
    legacy_costs = [_true_chunk_cost(es) for _, es, _ in legacy_order]

    ms_new, skew_new = _sim_lpt_makespan(code_aware_costs, n_gpus=4)
    ms_old, skew_old = _sim_lpt_makespan(legacy_costs, n_gpus=4)
    assert ms_new < ms_old, f"code-aware LPT ({ms_new}) must beat legacy beam-only ({ms_old})"
    assert skew_new < skew_old

    # Planted-fault RED control: reversed LPT (heaviest last) strictly worsens makespan
    ms_rev, skew_rev = _sim_lpt_makespan(list(reversed(code_aware_costs)), n_gpus=4)
    assert ms_rev > ms_new and skew_rev > skew_new


# ----------------------------------------------------------------------------------------------------
# 2. Sensitivity bounded GPU hidden-state cache
# ----------------------------------------------------------------------------------------------------
def test_b3_spill_store_vram_get_full_get_slice_and_eviction(tmp_path: Path, monkeypatch):
    """_TensorSpillStore serves get_full and get_slice directly from VRAM when resident, respects
    vram_cap_bytes with seamless CPU/disk fallback, supports overwrite without leaks, and evicts cleanly."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for VRAM spill store test")

    dev = torch.device("cuda:0")
    t0 = torch.randn((8, 16, 32), device=dev, dtype=torch.float32)
    t1 = torch.randn((8, 16, 32), device=dev, dtype=torch.float32)
    t2 = torch.randn((8, 16, 32), device=dev, dtype=torch.float32)
    tb = int(t0.numel()) * int(t0.element_size())

    # Allow exactly 2 tensors in VRAM, 1 tensor in CPU RAM, overflow to disk
    store = _TensorSpillStore(
        tmp_path / "spill",
        mem_cap_bytes=tb,
        prefix="s",
        vram_dev=dev,
        vram_cap_bytes=2 * tb,
        vram_reserve_gib=1.0,
    )
    try:
        k0 = store.alloc_slot(t0, copy_vram=True)
        k1 = store.alloc_slot(t1, copy_vram=False)
        assert store.vram_count == 2 and store.vram_bytes == 2 * tb and store.disk_count == 0
        assert store.can_keep_on_vram(tb) is False
        assert store.can_keep_on_vram(tb, replace_key=k0) is True

        # get_full & get_slice serve directly from GPU VRAM (0-bit exact)
        g0 = store.get_full(k0)
        assert g0.is_cuda and torch.equal(g0, t0)
        sl1 = store.get_slice(k1, 2, 6)
        assert sl1.is_cuda and torch.equal(sl1, t1[2:6])

        # 3rd tensor spills seamlessly to CPU RAM; 4th spills to disk
        k2 = store.alloc_slot(t2)
        assert store.vram_count == 2 and store.disk_count == 0
        g2 = store.get_full(k2)
        assert (not g2.is_cuda) and torch.equal(g2, t2.cpu())

        t3 = torch.randn((8, 16, 32), device=dev, dtype=torch.float32)
        k3 = store.alloc_slot(t3)
        assert store.disk_count == 1
        assert torch.equal(store.get_full(k3), t3.cpu())
        assert torch.equal(store.get_slice(k3, 1, 5), t3[1:5].cpu())

        # Overwrite k0 in place on VRAM
        t0_new = torch.randn((8, 16, 32), device=dev, dtype=torch.float32)
        store.put(k0, t0_new, overwrite_file=True, copy_vram=False)
        assert store.vram_count == 2 and store.vram_bytes == 2 * tb
        assert torch.equal(store.get_full(k0), t0_new)

        # Dynamic eviction moves VRAM entries to CPU/disk while preserving bit-exact reads
        freed = store.evict_vram_to_cpu()
        assert freed == 2 * tb and store.vram_count == 0 and store.vram_bytes == 0
        assert torch.equal(store.get_full(k0), t0_new.cpu())
        assert torch.equal(store.get_slice(k1, 3, 7), t1[3:7].cpu())
    finally:
        store.clear()


def _make_tiny_llama_model(root: Path, *, n_layers: int = 4, D: int = 64, I: int = 128, V: int = 128) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "vocab_size": V,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    g = torch.Generator().manual_seed(20261215)
    kv_d = (D // 4) * 2
    tensors = {
        "model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "self_attn.q_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.k_proj.weight"] = (torch.randn(kv_d, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.v_proj.weight"] = (torch.randn(kv_d, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.o_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.gate_proj.weight"] = (torch.randn(I, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.up_proj.weight"] = (torch.randn(I, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.down_proj.weight"] = (torch.randn(D, I, generator=g) * 0.05).to(torch.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_tiny_calib_dir(root: Path, *, n_rows: int = 4, seq_len: int = 32, vocab: int = 128) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(0, vocab, (n_rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, root / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    domains = ["wiki", "code", "math", "chat"][:n_rows]
    rows_meta = [{"row": i, "domain": domains[i % len(domains)], "tokens": seq_len} for i in range(n_rows)]
    (root / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"b3_{sha[:12]}",
        "rows": n_rows,
        "base_rows": n_rows,
        "seq_len": seq_len,
        "files": {"tokens.pt": {"rows": n_rows, "seq_len": seq_len, "ids_sha256": sha}},
        "row_meta": rows_meta,
    }, indent=2), encoding="utf-8")
    return root


def test_b3_auto_sensitivity_gpu_cache_zero_bit_parity_and_fault(tmp_path: Path, monkeypatch):
    """auto_sensitivity with bounded GPU hidden-state cache produces 0-bit exact sensitivity.json
    matching CPU-only stream store (FITQ_SENS_STREAM_VRAM_CAP_BYTES=0); invalid env refuses loudly."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for auto_sensitivity GPU hidden-state cache parity test")

    from fitq.budget.auto_sensitivity import run_auto_sensitivity

    mdir = _make_tiny_llama_model(tmp_path / "model", n_layers=4, D=64, I=128, V=128)
    cdir = _make_tiny_calib_dir(tmp_path / "calib", n_rows=4, seq_len=32, vocab=128)

    # Planted-fault RED control: negative env cap must refuse loudly
    monkeypatch.setenv("FITQ_SENS_STREAM_VRAM_CAP_BYTES", "-1")
    with pytest.raises(AutoSensitivityError, match="FITQ_SENS_STREAM_VRAM_CAP_BYTES"):
        run_auto_sensitivity(mdir, cdir, tmp_path / "out_bad", device="cuda:0", max_rows=4, seed=0)

    # Arm A: CPU/disk stream store (VRAM cache disabled)
    monkeypatch.setenv("FITQ_SENS_STREAM_VRAM_CAP_BYTES", "0")
    out_cpu = tmp_path / "out_cpu"
    run_auto_sensitivity(mdir, cdir, out_cpu, device="cuda:0", max_rows=4, seed=0)

    # Arm B: Bounded GPU hidden-state cache (auto)
    monkeypatch.delenv("FITQ_SENS_STREAM_VRAM_CAP_BYTES", raising=False)
    out_gpu = tmp_path / "out_gpu"
    run_auto_sensitivity(mdir, cdir, out_gpu, device="cuda:0", max_rows=4, seed=0)

    doc_cpu = json.loads((out_cpu / "sensitivity.json").read_text(encoding="utf-8"))
    doc_gpu = json.loads((out_gpu / "sensitivity.json").read_text(encoding="utf-8"))

    # Strip only wall-clock timing metadata, then demand 0-bit exact equality across all floats & fields!
    for d in (doc_cpu, doc_gpu):
        d.pop("elapsed_sec", None)
        if isinstance(d.get("timing"), dict):
            d.pop("timing", None)
    assert doc_gpu == doc_cpu, "sensitivity.json differed between CPU stream store and GPU hidden-state cache"
    assert len(doc_gpu.get("units", {})) > 0


# ----------------------------------------------------------------------------------------------------
# 3A. Triangle-only symmetric dense H_out temp files
# ----------------------------------------------------------------------------------------------------
def test_b3_hout_triu_pack_unpack_bit_exact_and_disk_savings(tmp_path: Path):
    """pack_sym_triu / unpack_sym_triu are 0-bit exact (incl. -0.0), cut dense H_out .pt disk bytes
    by ~50%, work through hout.build (unchunked, row-chunked carry, multi-draw) + HoutSource + dense
    shards, remain backward-compatible with legacy full-matrix dirs, and fail RED on planted corruption."""
    g = torch.Generator().manual_seed(77)
    for n in (1, 16, 127, 256, 513):
        for dt in (torch.float32, torch.float64):
            A = torch.randn((n, min(n, 32)), generator=g, dtype=dt)
            H = A @ A.T
            H = 0.5 * (H + H.T)
            if n >= 2:
                H[0, 1] = H[1, 0] = -0.0
            p = fq_hout.pack_sym_triu(H)
            assert p.shape == (n * (n + 1) // 2,)
            H2 = fq_hout.unpack_sym_triu(p, n)
            assert torch.equal(H, H2)
            view_dt = torch.int32 if dt == torch.float32 else torch.int64
            assert torch.equal(H.view(view_dt), H2.view(view_dt)), f"sign-bit mismatch at n={n} dt={dt}"

    # Planted-fault RED controls
    with pytest.raises(ValueError, match="2-D square"):
        fq_hout.pack_sym_triu(torch.zeros((4, 5)))
    with pytest.raises(ValueError, match="expected 1-D tensor"):
        fq_hout.unpack_sym_triu(torch.zeros((9,)), 4)

    # Real hout.build test on a 256-dim linear: verify ~50% disk reduction + 0-bit exact HoutSource + backward compat
    dim = 256
    layer_mod = nn.Module()
    layer_mod.proj = nn.Linear(dim, dim, bias=False)
    emb_w = torch.randn(32, dim, generator=g)
    head_w = torch.randn(32, dim, generator=g)
    ids = torch.randint(0, 32, (4, 8), generator=g, dtype=torch.int64)
    text_meta = {"text_id": "triu_t", "ids_sha256": fq_hout.ids_sha256(ids), "rows": 4}

    class _SymArch:
        model_type = "dummy"
        n_layers = 1
        W = dim
        D = dim
        dtype = torch.float32
        dev = torch.device("cpu")
        has_mtp = False
        no_grad_linears = ()
        ck = None
        st = type(
            "St",
            (),
            {
                "prefix": "model.layers.",
                "moe": False,
                "experts_module": "mlp.experts",
                "onesided": (),
                "shared_expert_inputs": (),
                "by_type": False,
                "code_file": "base.py",
                "arch": {"code_path": "base"},
                "linear_roles": {"proj": "attn"},
                "linear_roles_by_type": {},
                "checkpoint_local": staticmethod(lambda n: n),
                "layer_prefix": staticmethod(lambda l: f"model.layers.{l}."),
                "linear_role": staticmethod(lambda _n, layer=None: "attn"),
            },
        )()

        def identity(self):
            return {"model_type": "dummy", "n_layers": 1}

        def embed(self, x_ids):
            return torch.nn.functional.embedding(x_ids, emb_w)

        def build_layer(self, _l):
            return layer_mod

        def run_layer(self, lay, _l, x, _ids):
            return lay.proj(x)

        def final(self, x):
            return x

        def head_weight(self):
            return head_w

        def logits(self, x, W):
            return torch.nn.functional.linear(x, W)

        def experts(self, _lay):
            return None

        def ple_cache(self, _seq, _ids):
            return contextlib.nullcontext()

    out_triu = fq_hout.build(_SymArch(), ids, tmp_path / "hout_triu", seed=0, text=text_meta, experts="off", sums="ieee", log=lambda *_: None)
    raw = torch.load(out_triu / "layer000.pt", map_location="cpu", weights_only=True)
    assert raw[fq_hout.HOUT_DENSE_TRIU_KEY] == {"proj": dim}
    assert raw["dense"]["proj"].shape == (dim * (dim + 1) // 2,)

    # Load through HoutSource -> full 2-D [dim, dim] matrix
    hsrc_new = HoutSource(out_triu, legacy=False)
    H_new = hsrc_new.layer(0)["dense"]["proj"]
    assert H_new.shape == (dim, dim) and torch.equal(H_new, H_new.T)

    # Compare on-disk size against equivalent legacy full-matrix file AND verify backward-compatible HoutSource load
    legacy_dir = tmp_path / "hout_legacy_full"
    legacy_dir.mkdir()
    full_path = legacy_dir / "layer000.pt"
    torch.save({"dense": {"proj": H_new.clone()}}, full_path)
    full_sha = hashlib.sha256(full_path.read_bytes()).hexdigest()
    (legacy_dir / "manifest.json").write_text(json.dumps({"files": {"layer000.pt": full_sha}}), encoding="utf-8")

    triu_bytes = (out_triu / "layer000.pt").stat().st_size
    full_bytes = full_path.stat().st_size
    savings_pct = 100.0 * (1.0 - triu_bytes / float(full_bytes))
    assert savings_pct >= 45.0, f"expected >= 45% disk savings, got {savings_pct:.1f}% ({triu_bytes} vs {full_bytes})"

    hsrc_old = HoutSource(legacy_dir, legacy=False)
    H_old = hsrc_old.layer(0)["dense"]["proj"]
    assert torch.equal(H_new, H_old)

    # Row-chunked carry (row_chunk=2 on N=4) and multi-draw (labels=2) stay 0-bit exact
    out_chunk = fq_hout.build(_SymArch(), ids, tmp_path / "hout_chunk", seed=0, text=text_meta, experts="off", sums="ieee", row_chunk=2, log=lambda *_: None)
    H_chunk = HoutSource(out_chunk, legacy=False).layer(0)["dense"]["proj"]
    assert torch.equal(H_new, H_chunk)

    out_k2 = fq_hout.build(_SymArch(), ids, tmp_path / "hout_k2", seed=0, text=text_meta, experts="off", sums="ieee", labels=2, log=lambda *_: None)
    H_k2 = HoutSource(out_k2, legacy=False).layer(0)["dense"]["proj"]
    assert H_k2.shape == (dim, dim) and torch.equal(H_k2, H_k2.T)

    # Dense shard temp file pack/unpack round-trip + backward compatibility
    dcap = tmp_path / "dshards"
    dcap.mkdir()
    packed_d, dims = fq_hout.pack_dense_hout({"proj": H_new})
    torch.save({"__dense_triu__": dims, "dense": packed_d}, dcap / "t0_hout.pt")
    torch.save({"proj": H_new.clone()}, dcap / "t1_legacy_hout.pt")
    man = {"hres_meta": {"leader": {}, "n": {}}, "leader_files": {}}
    _, got_packed = driver_workers.load_dense_shard_inputs(dcap, man, {"leaders": [], "hout_file": "t0_hout.pt"})
    _, got_legacy = driver_workers.load_dense_shard_inputs(dcap, man, {"leaders": [], "hout_file": "t1_legacy_hout.pt"})
    assert torch.equal(got_packed["proj"], H_new)
    assert torch.equal(got_legacy["proj"], H_new)
    assert (dcap / "t0_hout.pt").stat().st_size < int(0.55 * (dcap / "t1_legacy_hout.pt").stat().st_size)


# ----------------------------------------------------------------------------------------------------
# 3B. Resident-byte WritePool throttle
# ----------------------------------------------------------------------------------------------------
def _make_prepacked_sources(root: Path, names_hdr: Names, n_files: int = 6, rows: int = 256, cols: int = 512) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    sources: list[Path] = []
    for l in range(n_files):
        rec = Plain8Tensor(
            name=f"model.layers.{l}.self_attn.q_proj.weight",
            layer=l,
            shape=(rows, cols),
            u8=torch.full((rows, cols), 64 + l, dtype=torch.uint8),
            s_row=torch.ones(rows, dtype=torch.float16),
            sign_in=None,
            rot_in=1,
            out_neg=None,
            rot_out=1,
            role="attn",
        )
        p = root / f"L{l:03d}.pt"
        save_prepacked_source(p, [rec], stats={}, names=names_hdr, write_sidecar=True)
        sources.append(p)
    return sources


def test_b3_writepool_resident_byte_throttle_and_bit_exact_output(tmp_path: Path, monkeypatch):
    """WritePool enforces max_resident_bytes across spawn workers, remains deadlock-free even when
    cap < single source file size, keeps metadata-only plan tiny, produces byte-identical model.fitq,
    and refuses invalid negative caps loudly."""
    names_hdr = Names.of({
        "embedding": "model.embed_tokens.weight",
        "experts": "mlp.experts",
        "head": "lm_head.weight",
        "layers": "model.layers.",
    })
    sources = _make_prepacked_sources(tmp_path / "src", names_hdr, n_files=6, rows=256, cols=512)
    one_sz = sources[0].stat().st_size
    assert one_sz > 100_000

    meta = {
        "format": "fitq",
        "snapshot": "1.0",
        "model_type": "qwen3",
        "partial": {"layers": list(range(6))},
        "names": {
            "embedding": "model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.layers.",
        },
    }

    def _run_write(out_path: Path, procs: int, max_res: int | None) -> tuple[str, dict[str, int]]:
        w = DirectWriter(out_path, names_hdr)
        try:
            with WritePool(w, sources, procs=procs, threads=1, max_resident_bytes=max_res) as pool:
                pool.plan(lambda _names: [])
                w.begin(meta)
                pool.put(lambda _names: [])
                peaks = dict(pool.peak_resident)
            w.finish()
        finally:
            w.abort()
        return hashlib.sha256(out_path.read_bytes()).hexdigest(), peaks

    # 1. Serial reference
    sha_ref, _ = _run_write(tmp_path / "ref.fitq", procs=1, max_res=0)

    # 2. Throttled 4-proc pool: cap = 1.5x one file -> peak resident during put MUST stay <= cap!
    cap = int(one_sz * 1.5)
    sha_cap, peaks_cap = _run_write(tmp_path / "cap.fitq", procs=4, max_res=cap)
    assert sha_cap == sha_ref, "throttled WritePool output must be byte-identical to serial reference"
    assert 0 < peaks_cap["put"] <= cap, f"peak resident {peaks_cap['put']} exceeded cap {cap}"
    assert peaks_cap["plan"] < one_sz, f"metadata-only plan should use sidecar sizes, got {peaks_cap['plan']}"

    # 3. Deadlock-free solo progress when cap < single source file size
    sha_solo, peaks_solo = _run_write(tmp_path / "solo.fitq", procs=3, max_res=1)
    assert sha_solo == sha_ref
    assert peaks_solo["put"] == one_sz

    # 4. Planted-fault RED controls: negative cap or invalid env var MUST refuse
    w_bad = DirectWriter(tmp_path / "bad.fitq", names_hdr)
    try:
        with pytest.raises(HxFormatError, match="max_resident_bytes"):
            WritePool(w_bad, sources, procs=2, threads=1, max_resident_bytes=-1)
        monkeypatch.setenv("FITQ_WRITE_POOL_MAX_RESIDENT_BYTES", "not_an_int")
        with pytest.raises(HxFormatError, match="FITQ_WRITE_POOL_MAX_RESIDENT_BYTES"):
            WritePool(w_bad, sources, procs=2, threads=1)
    finally:
        w_bad.abort()

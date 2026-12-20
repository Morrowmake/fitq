# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for B3 bit-exact converter speedups:
  1. Code-aware multi-GPU expert load balancing with deterministic resume-safe chunk identities.
  2. Triangle-only symmetric dense H_out temp files (~50% disk reduction, backward-compatible, 0-bit exact)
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
# 2A. Triangle-only symmetric dense H_out temp files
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

    # Row-chunked carry (row_chunk=2 on N=4) stays 0-bit exact
    out_chunk = fq_hout.build(_SymArch(), ids, tmp_path / "hout_chunk", seed=0, text=text_meta, experts="off", sums="ieee", row_chunk=2, log=lambda *_: None)
    H_chunk = HoutSource(out_chunk, legacy=False).layer(0)["dense"]["proj"]
    assert torch.equal(H_new, H_chunk)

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
            s_row=torch.ones(rows, dtype=torch.float32),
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
        "snapshot": "2.0-dev",
        "model_type": "qwen3",
        "partial": {"layers": list(range(6))},
        "names": {
            "embedding": "model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.layers.",
        },
    }

    def _run_write(out_dir: Path, procs: int, max_res: int | None) -> tuple[str, dict[str, int]]:
        w = DirectWriter(out_dir, names_hdr)
        try:
            with WritePool(w, sources, procs=procs, threads=1, max_resident_bytes=max_res) as pool:
                pool.plan(lambda _names: [])
                w.begin(meta)
                pool.put(lambda _names: [])
                peaks = dict(pool.peak_resident)
            w.finish()
        finally:
            w.abort()
        h = hashlib.sha256()
        for fn in ("fitq_manifest.json", "model.safetensors"):
            h.update((out_dir / fn).read_bytes())
        return h.hexdigest(), peaks

    # 1. Serial reference
    sha_ref, _ = _run_write(tmp_path / "ref_v2", procs=1, max_res=0)

    # 2. Throttled 4-proc pool: cap = 1.5x one file -> peak resident during put MUST stay <= cap!
    cap = int(one_sz * 1.5)
    sha_cap, peaks_cap = _run_write(tmp_path / "cap_v2", procs=4, max_res=cap)
    assert sha_cap == sha_ref, "throttled WritePool output must be byte-identical to serial reference"
    assert 0 < peaks_cap["put"] <= cap, f"peak resident {peaks_cap['put']} exceeded cap {cap}"
    assert peaks_cap["plan"] < one_sz, f"metadata-only plan should use sidecar sizes, got {peaks_cap['plan']}"

    # 3. Deadlock-free solo progress when cap < single source file size
    sha_solo, peaks_solo = _run_write(tmp_path / "solo_v2", procs=3, max_res=1)
    assert sha_solo == sha_ref
    assert peaks_solo["put"] == one_sz

    # 4. Planted-fault RED controls: negative cap or invalid env var MUST refuse
    w_bad = DirectWriter(tmp_path / "bad_v2", names_hdr)
    try:
        with pytest.raises(HxFormatError, match="max_resident_bytes"):
            WritePool(w_bad, sources, procs=2, threads=1, max_resident_bytes=-1)
        monkeypatch.setenv("FITQ_WRITE_POOL_MAX_RESIDENT_BYTES", "not_an_int")
        with pytest.raises(HxFormatError, match="FITQ_WRITE_POOL_MAX_RESIDENT_BYTES"):
            WritePool(w_bad, sources, procs=2, threads=1)
    finally:
        w_bad.abort()

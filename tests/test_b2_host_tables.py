# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""B2 verification suite: on-demand host lookup-table evaluation, streaming row packing, and short-ring V4 parity."""
from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.eval import _run_eval_pass
from fitq.eval_weights import HxTableRowCache, _apply_hx_layer, _hx_host_tables_ctx, _layer_quant_table_names
from fitq.format.codes import CodeChoice, set_snapshot
from fitq.format.container import DirectWriter, HxFile, Names
from fitq.format.records import ExactTensor
from fitq.format.tables import (
    TableRowsTensor,
    encode_table_streamed,
    int8_rows,
    packed_rows,
    row_words,
)
from fitq.format.writer import PrepackedRecord, pack_record


def _names_for_tiny() -> Names:
    return Names.of({
        "layers": "model.layers.",
        "experts": "mlp.experts",
        "embedding": "model.embed_tokens.weight",
        "head": "lm_head.weight",
    })


def _write_tiny_fitq(path: Path, records: list, *, snapshot: str = "2.0-dev") -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    names = _names_for_tiny()
    meta = {
        "snapshot": snapshot,
        "partial": None,
        "names": names.as_dict(),
        "model": {"model_type": "qwen4_exp"},
    }
    w = DirectWriter(path, names)
    for r in records:
        w.plan(r)
    w.begin(meta)
    for r in records:
        w.put(r)
    w.finish()
    return path


class _TinyNGram:
    """Minimal sharded host-side n-gram table matching the Qwen4ExpArch NGram interface."""

    def __init__(self, tables: list[torch.Tensor], names: list[str], *, heads: int = 2):
        self.tables = [t.detach().cpu().contiguous() for t in tables]
        self.names = list(names)
        self.rows = int(self.tables[0].shape[0])
        self.dim = int(self.tables[0].shape[1])
        self.heads = int(heads)
        self._cache = None

    def ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = input_ids.long().cpu()
        tot = self.rows * len(self.tables)
        h0 = (x * 13 + 7) % tot
        h1 = (x * 31 + 19) % tot
        return torch.stack([h0, h1], dim=-1)

    def _fetch_tensor(self, r: np.ndarray) -> torch.Tensor:
        if r.size == 0:
            return torch.empty((0, self.dim), dtype=self.tables[0].dtype)
        sh, lo = np.divmod(r, self.rows)
        out = torch.empty((r.size, self.dim), dtype=self.tables[0].dtype)
        for i in range(r.size):
            out[i] = self.tables[int(sh[i])][int(lo[i])]
        return out

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        r = self.ids(input_ids).reshape(-1).numpy()
        B, S = input_ids.shape
        u_r, inv = np.unique(r, return_inverse=True)
        t = self._fetch_tensor(u_r).index_select(0, torch.from_numpy(inv))
        return t.view(B, S, self.heads * self.dim)


class _TinyLayer(nn.Module):
    def __init__(self, d_model: int, w_proj: torch.Tensor, w_ple: torch.Tensor | None = None):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.proj.weight.data.copy_(w_proj)
        self.ple_proj = nn.Linear(w_ple.shape[1], d_model, bias=False) if w_ple is not None else None
        if self.ple_proj is not None:
            self.ple_proj.weight.data.copy_(w_ple)

    def forward(self, x: torch.Tensor, ple_vec: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj(x)
        if self.ple_proj is not None and ple_vec is not None:
            h = h + self.ple_proj(ple_vec)
        return F.silu(h)


class _TinyHostTableArch:
    """Minimal streaming architecture with a sharded host lookup table on layer 1."""

    def __init__(self, *, vocab: int = 48, d_model: int = 32, table_dim: int = 32,
                 n_shards: int = 4, rows_per_shard: int = 64, seed: int = 123, dtype: torch.dtype = torch.float32):
        g = torch.Generator().manual_seed(seed)
        self.dev = torch.device("cpu")
        self.dtype = dtype
        self.D = d_model
        self.W = d_model
        self.tied = False
        self.n_layers = 2
        self.ple_layers = [1]
        self.embed_name = "model.embed_tokens.weight"
        self.head_name = "lm_head.weight"
        self.embed_w = (torch.randn(vocab, d_model, generator=g) * 0.4).to(dtype)
        self._head_w = (torch.randn(vocab, d_model, generator=g) * 0.4).to(dtype)
        self._norm_w = torch.ones(d_model, dtype=dtype)
        self._w_proj = [
            (torch.randn(d_model, d_model, generator=g) * 0.25).to(dtype),
            (torch.randn(d_model, d_model, generator=g) * 0.25).to(dtype),
        ]
        self._w_ple = (torch.randn(d_model, 2 * table_dim, generator=g) * 0.8).to(dtype)
        self.shard_names = [
            f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight" for s in range(n_shards)
        ]
        self.shard_tables = [
            (torch.randn(rows_per_shard, table_dim, generator=g) * 1.2).to(dtype) for _ in range(n_shards)
        ]
        self._ngram = _TinyNGram(self.shard_tables, self.shard_names, heads=2)
        self.st = SimpleNamespace(
            prefix="model.",
            final_norm_name="model.norm.weight",
            embedding_name=self.embed_name,
            head_name=self.head_name,
            layer_prefix=lambda l: f"model.layers.{l}.",
            local_map={},
            arch={},
            caps=None,
            tp_sharding=None,
        )

    def layer_prefix(self, l: int) -> str:
        return f"model.layers.{l}."

    def ngram(self, l: int) -> _TinyNGram:
        assert l == 1
        return self._ngram

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes=None):
        yield

    def build_layer(self, l: int) -> nn.Module:
        return _TinyLayer(self.D, self._w_proj[l], self._w_ple if l == 1 else None)

    def experts(self, layer):
        return None

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.dev), self.embed_w)

    def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        ple_vec = self.ngram(l).embed(ids).to(device=x.device, dtype=x.dtype) if l == 1 else None
        return layer(x, ple_vec=ple_vec)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._norm_w

    def head_weight(self) -> torch.Tensor:
        return self._head_w

    def logits(self, x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return F.linear(x, W)

    def base_exact_records(self) -> list:
        return [
            ExactTensor(self.embed_name, self.embed_w, role="embedding"),
            ExactTensor(self.head_name, self._head_w, role="head"),
            ExactTensor("model.norm.weight", self._norm_w, role="norms"),
            ExactTensor("model.layers.0.proj.weight", self._w_proj[0], role="attn"),
            ExactTensor("model.layers.1.proj.weight", self._w_proj[1], role="attn"),
            ExactTensor("model.layers.1.ple_proj.weight", self._w_ple, role="ple_proj"),
        ]


def test_hx_table_row_cache_bounded_lru_and_ondemand_only(tmp_path: Path):
    """HxTableRowCache decodes ONLY touched rows via hx.table_rows, obeys max_bytes LRU cap, and matches table_values."""
    torch.manual_seed(11)
    names = [f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight" for s in range(4)]
    recs = [int8_rows(tn, torch.randn(64, 32), role="table")[0] for tn in names]
    f_path = _write_tiny_fitq(tmp_path / "lru_ckpt", recs)

    decoded_calls: list[tuple[str, list[int]]] = []
    with HxFile(f_path, device="cpu") as hx:
        orig_table_rows = hx.table_rows

        def _spy_table_rows(tname: str, idx):
            arr = np.asarray(idx, dtype=np.int64).reshape(-1).tolist()
            decoded_calls.append((tname, arr))
            return orig_table_rows(tname, idx)

        hx.table_rows = _spy_table_rows
        # 32 floats * 4 B = 128 B/row -> max_bytes = 2048 B holds at most 16 rows total across all shards
        cache = HxTableRowCache(hx, dtype=torch.float32, max_bytes=2048, per_shard_cap_bytes=1024)

        idx0 = np.array([3, 1, 3, 7], dtype=np.int64)
        got0 = cache.fetch(names[0], idx0)
        ref0 = hx.table_values(names[0])[torch.from_numpy(idx0)]
        assert torch.equal(got0, ref0)
        # Only unique touched rows [1, 3, 7] were decoded!
        assert decoded_calls[-1] == (names[0], [1, 3, 7])

        # Second fetch of same rows hits cache with ZERO new hx.table_rows calls
        n_calls_before = len(decoded_calls)
        got0_again = cache.fetch(names[0], np.array([7, 1], dtype=np.int64))
        assert len(decoded_calls) == n_calls_before
        assert torch.equal(got0_again, hx.table_values(names[0])[[7, 1]])

        # Touch 3 more shards with 8 rows each (1024 B each) -> forces LRU eviction keeping peak <= 2048 B
        for s in range(1, 4):
            q_ids = np.arange(8, dtype=np.int64)
            got_s = cache.fetch(names[s], q_ids)
            assert torch.equal(got_s, hx.table_values(names[s])[torch.from_numpy(q_ids)])

        st = cache.stats()
        assert st["peak_bytes"] <= 2048
        assert st["evictions"] >= 2
        assert st["cache_hits"] >= 2
        assert st["rows_decoded"] == 3 + 3 * 8

        # Planted fault permute_rows shifts idx -> (idx + 1) % R deterministically
        cache_perm = HxTableRowCache(hx, dtype=torch.float32, max_bytes=2048, permute_rows=True)
        got_p = cache_perm.fetch(names[0], np.array([0, 63], dtype=np.int64))
        ref_p = hx.table_values(names[0])[[1, 0]]
        assert torch.equal(got_p, ref_p)


@pytest.mark.parametrize("stored_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_eval_exact_host_table_uses_checkpoint_bytes(tmp_path: Path, stored_dtype):
    """An exact record can have a different precision or different values from the teacher."""
    arch = _TinyHostTableArch(dtype=torch.float32)
    ids = torch.randint(0, 48, (4, 16), generator=torch.Generator().manual_seed(99))
    score = torch.ones((4, 15), dtype=torch.bool)
    info = dict(source="synthetic", rows=4, seq_len=16, scored_tokens=60, total_valid_tokens=60,
                score_tokens_mode="all", unpacked_single_doc=True, row_lengths=[16]*4)
    stored = [tbl.to(stored_dtype) for tbl in arch.shard_tables]
    records = arch.base_exact_records()+[ExactTensor(name,tbl,role="table")
                                        for name,tbl in zip(arch.shard_names,stored)]
    file = _write_tiny_fitq(tmp_path/"different_exact",records)
    with HxFile(file,device="cpu") as hx, torch.no_grad():
        def evaluate(permute):
            return _run_eval_pass(
                arch, hx, hx.linear_names(), takes_app=False, schedule=[(0, 0), (1, 0)],
                ids=ids, score_mask=score, text_info=info, batch_size=2, logit_chunk=16,
                activation="a16", dev=torch.device("cpu"), dt=torch.float32, dtype="fp32",
                quiet=True, table_row_permute=permute,
            )
        normal, fault = evaluate(False), evaluate(True)
        kl = float(normal["scored"]["kl"].mean())
        shifted = float(fault["scored"]["kl"].mean())
        assert np.isfinite([kl, shifted]).all() and kl > 0
        assert shifted > max(.05, kl*10)
        assert normal["skipped_tables"] == [] and normal["tensors_applied"] == len(stored)
        for name, table in zip(arch.shard_names, stored):
            ix = [len(table)-1, 0, 1, 0]
            assert torch.equal(hx.table_rows(name, ix), table.float()[ix])
            assert hx.table_rows(name, []).shape == (0, table.shape[1])
            with pytest.raises(IndexError):
                hx.table_rows(name, [len(table)])


def test_eval_host_table_exact_vs_int8row_vs_planted_fault_red(tmp_path: Path):
    """Exact matches have KL=0. On-demand decoding and permutation controls cover both table kinds."""
    arch = _TinyHostTableArch(dtype=torch.float32)
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(0, 48, (4, 16), generator=g, dtype=torch.long)
    score_mask = torch.ones((4, 15), dtype=torch.bool)
    text_info = {
        "source": "synthetic",
        "rows": 4,
        "seq_len": 16,
        "scored_tokens": 60,
        "total_valid_tokens": 60,
        "score_tokens_mode": "all",
        "unpacked_single_doc": True,
        "row_lengths": [16] * 4,
    }

    # 1. Exact matching rows must still be read from the file, and must give zero KL.
    recs_exact = arch.base_exact_records() + [
        ExactTensor(tn, tbl, role="table") for tn, tbl in zip(arch.shard_names, arch.shard_tables)
    ]
    f_exact = _write_tiny_fitq(tmp_path / "exact_ckpt", recs_exact)
    with HxFile(f_exact, device="cpu") as hx, torch.no_grad():
        called = []
        orig_tr = hx.table_rows
        hx.table_rows = lambda *a, **kw: (called.append(a[0]), orig_tr(*a, **kw))[1]
        r_ex = _run_eval_pass(
            arch, hx, hx.linear_names(), takes_app=False, schedule=[(0, 0), (1, 0)],
            ids=ids, score_mask=score_mask, text_info=text_info, batch_size=2, logit_chunk=16,
            activation="a16", dev=torch.device("cpu"), dt=torch.float32, dtype="fp32",
            quiet=True,
        )
    assert set(called) == set(arch.shard_names)
    assert r_ex["skipped_tables"] == []
    assert float(r_ex["scored"]["kl"].max()) == 0.0

    # 2. Quantized int8row table checkpoint: decoded on-demand via hx.table_rows, exact match vs full-table ref
    q_recs = [int8_rows(tn, tbl, role="table")[0] for tn, tbl in zip(arch.shard_names, arch.shard_tables)]
    recs_i8 = arch.base_exact_records() + q_recs
    f_i8 = _write_tiny_fitq(tmp_path / "int8row_ckpt", recs_i8)

    with HxFile(f_i8, device="cpu") as hx, torch.no_grad():
        tr_calls = []
        orig_tr = hx.table_rows
        hx.table_rows = lambda tn, ix: (tr_calls.append((tn, len(ix))), orig_tr(tn, ix))[1]
        r_i8 = _run_eval_pass(
            arch, hx, hx.linear_names(), takes_app=False, schedule=[(0, 0), (1, 0)],
            ids=ids, score_mask=score_mask, text_info=text_info, batch_size=2, logit_chunk=16,
            activation="a16", dev=torch.device("cpu"), dt=torch.float32, dtype="fp32",
            quiet=True,
        )
        # Planted fault RED control: permute decoded row indices -> massive KL spike!
        r_fault = _run_eval_pass(
            arch, hx, hx.linear_names(), takes_app=False, schedule=[(0, 0), (1, 0)],
            ids=ids, score_mask=score_mask, text_info=text_info, batch_size=2, logit_chunk=16,
            activation="a16", dev=torch.device("cpu"), dt=torch.float32, dtype="fp32",
            quiet=True,
            table_row_permute=True,
        )
        # Manual reference: materialize full dequantized tables and run forward directly
        full_dec = [hx.table_values(tn) for tn in arch.shard_names]

    assert len(tr_calls) > 0
    assert r_i8["skipped_tables"] == []
    assert r_i8["tensors_applied"] == 4
    kl_i8 = float(r_i8["scored"]["kl"].mean())
    kl_fault = float(r_fault["scored"]["kl"].mean())
    assert kl_i8 > 1e-6, f"expected non-zero int8row table KL, got {kl_i8}"
    assert kl_fault > max(0.05, 50.0 * kl_i8), (
        f"planted fault must spike KL dramatically: int8row={kl_i8:.6e}, fault={kl_fault:.6e}"
    )

    # Verify bit-identical logits/KL against manual full-table dequantized forward!
    with torch.no_grad():
        h_o = arch.embed(ids)
        l0 = arch.build_layer(0)
        l1 = arch.build_layer(1)
        h_o = arch.run_layer(l0, 0, h_o, ids)
        h_q = h_o.clone()
        h_o = arch.run_layer(l1, 1, h_o, ids)
        orig_tables = arch._ngram.tables
        try:
            arch._ngram.tables = full_dec
            h_q = arch.run_layer(l1, 1, h_q, ids)
        finally:
            arch._ngram.tables = orig_tables
        lo_o = F.linear(arch.final(h_o), arch.head_weight())[:, :-1, :].float()
        lo_q = F.linear(arch.final(h_q), arch.head_weight())[:, :-1, :].float()
        lp_o = F.log_softmax(lo_o, dim=-1)
        lp_q = F.log_softmax(lo_q, dim=-1)
        kl_ref = (lp_o.exp() * (lp_o - lp_q)).sum(dim=-1).numpy()
    np.testing.assert_allclose(r_i8["scored"]["kl"], kl_ref, rtol=1e-5, atol=1e-6)


def test_unhandled_arch_reports_skipped_tables_honestly(tmp_path: Path):
    """If an architecture lacks host-table binding, quantized tables are reported in skipped_tables (fail-loud)."""
    tname = "model.layers.1.custom_table.weight"
    rec = int8_rows(tname, torch.randn(32, 32), role="table")[0]
    f_path = _write_tiny_fitq(tmp_path / "unhandled_ckpt", [rec])
    dummy_arch = SimpleNamespace(layer_prefix=lambda l: f"model.layers.{l}.", st=None, experts=lambda _: None)
    dummy_layer = nn.Identity()

    with HxFile(f_path, device="cpu") as hx:
        assert _layer_quant_table_names(dummy_arch, hx, 1) == [tname]
        with _hx_host_tables_ctx(dummy_arch, hx, 1, (), dtype=torch.float32) as (handled, cache):
            assert handled == []
            assert cache is None
            skipped: list[str] = []
            applied, _ = _apply_hx_layer(
                dummy_arch, dummy_layer, 1, hx, hx.linear_names(),
                activation="a16", skipped_tables=skipped, handled_tables=set(handled),
            )
    assert applied == 0
    assert skipped == [tname]


def test_engram_host_table_binding_hy_and_ds(tmp_path: Path):
    """_hx_host_tables_ctx binds HyV4Flash and DeepSeekV41 single-table Engram fetchers cleanly and restores on exit."""
    torch.manual_seed(5)
    for attr_name, suffix in (
        ("_read_engram_rows_np", "engram_layer.multi_head_embedding.embedding.weight"),
        ("_fetch_engram_rows_np", "engram.embed.weight"),
    ):
        tname = f"model.layers.2.{suffix}"
        raw = torch.randn(48, 32)
        rec = int8_rows(tname, raw, role="table")[0]
        f_path = _write_tiny_fitq(tmp_path / f"{attr_name}_ckpt", [rec])

        sentinel_orig = lambda lid, u: np.zeros((len(u), 32), dtype=np.float32)
        arch = SimpleNamespace(
            layer_prefix=lambda l: f"model.layers.{l}.",
            engram_layout=SimpleNamespace(layer_ids=[2], head_dim=32),
            engram_hasher=None,
            _engram_row_cache={2: "orig_cache_obj"},
        )
        setattr(arch, attr_name, sentinel_orig)

        with HxFile(f_path, device="cpu") as hx:
            expected = hx.table_values(tname)
            with _hx_host_tables_ctx(arch, hx, 2, (), dtype=torch.float32) as (handled, _):
                assert handled == [tname]
                assert 2 not in arch._engram_row_cache
                idx = np.array([0, 17, 47], dtype=np.int64)
                got = getattr(arch, attr_name)(2, idx)
                np.testing.assert_allclose(got, expected[torch.from_numpy(idx)].numpy(), rtol=0.0, atol=0.0)
            assert getattr(arch, attr_name) is sentinel_orig
            assert arch._engram_row_cache[2] == "orig_cache_obj"


def test_encode_table_streamed_prepack_cpu_bit_exact(tmp_path: Path):
    """Streaming prepack for int8row is 0-bit identical to TableRowsTensor + pack_record."""
    torch.manual_seed(17)
    E = torch.randn(192, 64, dtype=torch.float32)
    E[7].zero_()
    names = _names_for_tiny()
    tname = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"

    for choice in ("int8row",):
        t_rec = encode_table_streamed(tname, (192, 64), lambda r0, r1: E[r0:r1], choice, device="cpu", chunk_rows=37)
        ref_pre = pack_record(t_rec, names)
        got_pre = encode_table_streamed(
            tname, (192, 64), lambda r0, r1: E[r0:r1], choice, device="cpu", chunk_rows=37, prepack=True, names=names,
        )
        assert isinstance(got_pre, PrepackedRecord)
        assert got_pre.entry == ref_pre.entry
        assert got_pre.sha256 == ref_pre.sha256
        assert set(got_pre.parts) == set(ref_pre.parts)
        for p in ref_pre.parts:
            assert torch.equal(got_pre.parts[p], ref_pre.parts[p])

        out_p = _write_tiny_fitq(tmp_path / f"pre_{choice}_ckpt", [got_pre])
        with HxFile(out_p, device="cpu") as hx:
            ref_vals = int8_rows(tname, E, role="table")[1]
            assert torch.equal(hx.table_values(tname), ref_vals)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FITQ 2.0 V=4 kernels")
def test_short_ring_v4_gpu_0bit_parity_all_10_codes():
    """Short-ring V=4 fast kernel matches fitq2_enc reference with 0-bit diff across ALL 10 codes & nsteps."""
    from fitq.convert.runtime.build import load as load_ext

    set_snapshot("2.0-dev")
    v4_codes = ("fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")
    ext_ref = load_ext("fitq2_enc")
    ext_fast = load_ext("fitq2_v4_fused")

    g = torch.Generator(device="cuda").manual_seed(2026)
    for cname in v4_codes:
        cc = CodeChoice(cname)
        pm = cc.pm
        f2 = pm.fitq2
        # Test short rings (8..56) and full ring (64) across starts=(1, 2, 4)
        for nsteps in (8, 12, 16, 24, 32, 48, 56, 64):
            if nsteps * pm.kS_c < pm.L:
                continue
            X = torch.randn(24, nsteps, 4, generator=g, device="cuda", dtype=torch.float32)
            # Edge cases: all-zero, constant, and high-amplitude outlier rows
            X[0].zero_()
            X[1].fill_(0.5)
            X[2].fill_(-2.5)
            X[3] *= 6.0
            for starts in (1, 2, 4):
                args = (
                    X, int(pm.keep), int(starts), int(f2["mode_id"]), int(pm.V), int(pm.L),
                    int(pm.kS_c), int(pm.f_bits), int(pm.sc), int(pm.delta), int(f2["max_c"]),
                    float(pm.centre), float(pm.unit),
                )
                st_ref, stat_ref = ext_ref.encode_tiles(*args)
                st_fast, stat_fast = ext_fast.encode_tiles(*args)
                assert torch.equal(stat_fast, stat_ref), (
                    f"{cname} nsteps={nsteps} starts={starts}: status mismatch"
                )
                assert torch.equal(st_fast, st_ref), (
                    f"{cname} nsteps={nsteps} starts={starts}: states differ from reference "
                    f"({int((st_fast != st_ref).sum())} mismatched steps)"
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FITQ 2.0 packedrow encode")
def test_streamed_prepack_packedrow_gpu_0bit_parity_and_eval(tmp_path: Path):
    """Streaming prepack for fq4/fq6 across d=(128,256,384) is 0-bit exact, ~4x smaller in RAM, and enters eval logits."""
    set_snapshot("2.0-dev")
    names = _names_for_tiny()
    tname = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    g = torch.Generator().manual_seed(42)

    for cname in ("fq4", "fq6", "fq2"):
        cc = CodeChoice(cname)
        for d in (128, 256, 384):
            R = 160
            E = torch.randn(R, d, generator=g, dtype=torch.float32)
            E[0].zero_()
            E[1].fill_(1.0)
            t_raw = encode_table_streamed(
                tname, (R, d), lambda r0, r1: E[r0:r1], cc, device="cuda", chunk_rows=64, prepack=False,
            )
            assert isinstance(t_raw, TableRowsTensor)
            ref_pre = pack_record(t_raw, names)

            got_pre = encode_table_streamed(
                tname, (R, d), lambda r0, r1: E[r0:r1], cc, device="cuda", chunk_rows=64, prepack=True, names=names,
            )
            assert isinstance(got_pre, PrepackedRecord)
            assert got_pre.entry == ref_pre.entry
            assert got_pre.sha256 == ref_pre.sha256
            assert torch.equal(got_pre.parts["scale"], ref_pre.parts["scale"])
            assert torch.equal(got_pre.parts["streams"], ref_pre.parts["streams"])

            # Verify exact ~4x host buffer reduction for 4-bit V=4 (streams uint8 vs int64 states)
            raw_bytes = int(t_raw.data.numel()) * int(t_raw.data.element_size())
            pre_bytes = int(got_pre.parts["streams"].numel())
            assert pre_bytes == R * row_words(d, cc.V, cc.kS) * 4
            if cname == "fq4":
                assert raw_bytes == 4 * pre_bytes

            out_p = _write_tiny_fitq(tmp_path / f"{cname}_d{d}_ckpt", [got_pre])
            with HxFile(out_p, device="cpu") as hx:
                _, recon_gpu = packed_rows(tname, E, role="table", device="cuda", choice=cc, need_recon=True)
                idx = [0, 1, 7, 159]
                assert torch.equal(hx.table_rows(tname, idx), recon_gpu.cpu()[idx])

    # End-to-end eval with packedrow (fq4) host table on _TinyHostTableArch (d=128)
    arch = _TinyHostTableArch(d_model=32, table_dim=128, n_shards=4, rows_per_shard=64, dtype=torch.float32)
    cc_fq4 = CodeChoice("fq4")
    q_recs = [
        encode_table_streamed(
            tn, tuple(tbl.shape), lambda r0, r1, _t=tbl: _t[r0:r1], cc_fq4,
            device="cuda", chunk_rows=32, prepack=True, names=names,
        )
        for tn, tbl in zip(arch.shard_names, arch.shard_tables)
    ]
    f_fq4 = _write_tiny_fitq(tmp_path / "tiny_fq4_table_ckpt", arch.base_exact_records() + q_recs)
    ids = torch.randint(0, 48, (4, 16), generator=g, dtype=torch.long)
    score_mask = torch.ones((4, 15), dtype=torch.bool)
    text_info = {
        "source": "synthetic", "rows": 4, "seq_len": 16, "scored_tokens": 60, "total_valid_tokens": 60,
        "score_tokens_mode": "all", "unpacked_single_doc": True, "row_lengths": [16] * 4,
    }
    with HxFile(f_fq4, device="cpu") as hx, torch.no_grad():
        r_fq4 = _run_eval_pass(
            arch, hx, hx.linear_names(), takes_app=False, schedule=[(0, 0), (1, 0)],
            ids=ids, score_mask=score_mask, text_info=text_info, batch_size=2, logit_chunk=16,
            activation="a16", dev=torch.device("cpu"), dt=torch.float32, dtype="fp32",
            quiet=True,
        )
        r_fq4_fault = _run_eval_pass(
            arch, hx, hx.linear_names(), takes_app=False, schedule=[(0, 0), (1, 0)],
            ids=ids, score_mask=score_mask, text_info=text_info, batch_size=2, logit_chunk=16,
            activation="a16", dev=torch.device("cpu"), dt=torch.float32, dtype="fp32",
            quiet=True,
            table_row_permute=True,
        )
    assert r_fq4["skipped_tables"] == []
    assert r_fq4["tensors_applied"] == 4
    kl_fq4 = float(r_fq4["scored"]["kl"].mean())
    kl_fq4_fault = float(r_fq4_fault["scored"]["kl"].mean())
    assert kl_fq4 > 1e-5
    assert kl_fq4_fault > max(0.05, 5.0 * kl_fq4)

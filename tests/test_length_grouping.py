# SPDX-License-Identifier: Apache-2.0
"""Row identities through stratification, batching and shard-local execution."""
import json
from types import SimpleNamespace

import pytest
import torch

from fitq.budget import fisher_sens
from fitq.budget.sens_fast import fisher_forward, fisher_forward_groups
from fitq.budget.shard_split import shard_whole_batch_positions
from fitq.convert import hout
from fitq.convert.families import load_arch
from fitq.convert.hout_hin_cache import DenseHinEmitter
from fitq.convert.length_batches import capture_base
from fitq.convert.runtime import capshard, streamio
from fitq.convert.runtime.workers import Stream
from fitq.convert.sources import ids_sha256
from tests.test_hout_carry_unlink import _make_tiny_dense_model
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir


def test_session_ids_follow_selected_rows_across_shards(tmp_path):
    model = _make_tiny_qwen35_moe_dir(tmp_path / "model", D=32, V=64, E=4)
    text = _make_calib_dir(tmp_path / "cal", n_rows=6, seq_len=12, vocab=64)
    manifest = text / "manifest.json"
    doc = json.loads(manifest.read_text())
    doc.update(row_categories=["b", "b", "b", "a", "a", "a"],
               row_doc_ids=["shared", 0, "unused", "shared", "a1", "unused"])
    manifest.write_text(json.dumps(doc))
    sessions = {}
    for shard in range(2):
        out = tmp_path / f"shard{shard}"
        fisher_sens.run_fisher_sensitivity(model, text, out, device="cpu", max_rows=4,
                                           max_tokens=12, n_probes=1, shard=f"{shard}/2")
        result = json.loads((out / f"shard_{shard}_of_2.json").read_text())
        sessions.update(zip(result["row_global_ids"], result["row_session_ids"], strict=True))
    # Round robin selects source rows 3, 0, 4, 1. The first two share one session.
    assert sessions == {0: "shared", 1: "shared", 2: "a1", 3: "0"}


def test_skewed_fisher_forward_restores_logical_states_across_shards(monkeypatch):
    lengths = [18, 129, 24, 126, 101, 103, 107, 110, 4, 127, 3, 125, 19, 104, 13]
    ids = torch.arange(len(lengths))[:, None].expand(-1, max(lengths)).contiguous()
    x = ids.float().unsqueeze(-1) + torch.arange(ids.shape[1])[None, :, None]
    expected = x + ids.unsqueeze(-1)
    valid = torch.arange(ids.shape[1]) < torch.tensor(lengths)[:, None]
    monkeypatch.setenv("FITQ_TRIM_PAD", "1")
    seen = {}
    for n in (1, 2, 3):
        calls = []

        def layer(h, tok):
            calls.append((tuple(tok[:, 0].tolist()), tok.shape[1]))
            return h + tok.unsqueeze(-1)

        for k in range(n):
            rows = shard_whole_batch_positions(len(ids), k, n, 4)
            lens = [lengths[i] for i in rows]
            groups = fisher_forward_groups(lens, 4, "cpu")
            output = fisher_forward(x[rows, :max(lens)], ids[rows, :max(lens)], groups, layer)
            assert torch.equal(output[valid[rows, :max(lens)]], expected[rows][valid[rows]])
        seen[n] = sorted(calls)
    assert seen[1] == seen[2] == seen[3]
    assert ((4, 5, 6, 7), 110) in seen[1]  # no extra launches for small gaps
    assert sum(len(rows) * s for rows, s in seen[1]) < 4 * (129 + 110 + 127) + 3 * 104
    monkeypatch.setenv("FITQ_TRIM_PAD", "0")
    assert len(fisher_forward_groups(lengths, 4, "cpu")) == 4


def test_capture_shard_layout_and_trimmed_carry(tmp_path, monkeypatch):
    monkeypatch.setenv("FITQ_TRIM_PAD", "1")
    bs, n, s = 2, 9, 192
    ids = torch.arange(n * s).reshape(n, s)
    vm = torch.arange(s) < torch.tensor([5, 170, 50, 144, 9, 170, 19, 187, 1])[:, None]
    vm[1, 10:115] = False  # last valid token, not the count, determines the prefix
    args = SimpleNamespace(calib_bs=bs, capture_shards=2, ad_cap=0)
    sig, rec = {}, {}
    grouped, mask = capture_base(ids, vm, args, sig, rec)
    order = sig["base_row_order"]
    assert sig == rec and order == [1, 3, 0, 2, 5, 7, 4, 6, 8]
    assert torch.equal(mask, vm[order])
    slices = capshard.slices(n, bs, args.capture_shards)
    assert all(sorted(order[a:b]) == list(range(a, b)) for a, b in slices)
    st = Stream(tmp_path, "base", grouped, 1, torch.float32, valid_mask=mask)
    lens = streamio.stream_valid_seq_lens(st)
    assert lens == [192, 192, 64, 64, 192, 192, 64, 64, 64]
    with streamio.stream_writer(st, 1, bs=bs, dev="cpu", seq_lens=lens) as writer:
        for i in range(0, n, bs):
            width = max(lens[i:i + bs])
            writer.put(i, grouped[i:i + bs, :width].float().unsqueeze(-1))
    with streamio.stream_reader(st, 1, bs=bs, dev="cpu", seq_lens=lens) as reader:
        for i, j, h, _ in reader:
            for r in range(i, j):
                assert torch.equal(h[r - i, :lens[r], 0], ids[order[r], :lens[r]])
    # A cap samples a prefix. Empty rows can form zero-width disk batches. Preserve both.
    args.ad_cap = 1
    assert capture_base(ids, vm, args, {}, {})[0] is ids
    args.ad_cap = 0
    vm[0] = False
    assert capture_base(ids, vm, args, {}, {})[0] is ids


def test_hout_grouped_resume_preserves_draws_masks_and_cache(tmp_path, monkeypatch):
    model = _make_tiny_dense_model(tmp_path, n_layers=1)
    n, s, row0, seed = 7, 129, 11, 7
    ids = torch.randint(0, 120, (n, s), generator=torch.Generator().manual_seed(9))
    vm = torch.arange(s) < torch.tensor([32, 129, 12, 128, 19, 105, 60])[:, None]
    kl = torch.arange(s).expand_as(ids) % 3 != 0
    posw = {"rec": {"name": "test"}, "sqrt": torch.arange(n * s).float().reshape(n, s) / 1024}
    scales = torch.tensor([0.25, 0.5, 0.0, 1.0, 1.5, 0.5, 1.0])
    meta = dict(text_id="test", ids_sha256=ids_sha256(ids), rows=n)
    real_grad, real_json = hout.sampled_grad, hout._atomic_json
    observed, draws = {}, []
    real_multinomial = torch.multinomial

    def sample(*args, **kwargs):
        labels = real_multinomial(*args, **kwargs)
        draws.append(labels.clone())
        return labels

    def observe(logits, gen_seed, scale, valid_mask):
        draws.clear()
        result = real_grad(logits, gen_seed, scale, valid_mask)
        observed[gen_seed] = (torch.cat(draws), scale.clone(), valid_mask.clone())
        return result

    monkeypatch.setattr(torch, "multinomial", sample)
    monkeypatch.setattr(hout, "sampled_grad", observe)

    def build(name, chunk=5):
        arch = load_arch(model, device="cpu")
        work = tmp_path / (name + "_work")
        with DenseHinEmitter(arch, ids, tmp_path / (name + "_hin"), work,
                             model_id="tiny", row_chunk=5, valid_mask=vm, log=lambda _: None) as cache:
            out = hout.build(arch, ids, tmp_path / name, seed, meta, work, row0=row0, experts="off",
                             row_chunk=chunk, posw=posw, valid_mask=vm, kl_mask=kl,
                             domain_scales=scales, log=lambda _: None)
            cache.finalize()
        return torch.load(out / "layer000.pt", weights_only=False)["dense"]

    monkeypatch.setenv("FITQ_TRIM_PAD", "0")
    monkeypatch.setenv("FITQ_HOUT_BATCH_ROWS", "1")
    reference = build("reference")
    baseline = observed.copy()
    observed.clear()

    def crash(path, doc):
        real_json(path, doc)
        if doc.get("phase") == "head":
            raise RuntimeError("interrupt after writing grouped activations")

    monkeypatch.setenv("FITQ_TRIM_PAD", "1")
    monkeypatch.setenv("FITQ_HOUT_BATCH_ROWS", "2")
    clean = build("clean")
    observed.clear()
    monkeypatch.setattr(hout, "_atomic_json", crash)
    with pytest.raises(RuntimeError, match="interrupt after"):
        build("resumed")
    monkeypatch.setattr(hout, "_atomic_json", real_json)
    state = tmp_path / "resumed_work/state.json"
    stored = json.loads(state.read_text())
    assert stored["row_layout"]["order"] == [1, 3, 0, 2, 4, 5, 6]
    # Planted fault: swapping saved rows would pair gradients with the wrong activations.
    bad = json.loads(state.read_text())
    bad["row_layout"]["order"].reverse()
    state.write_text(json.dumps(bad))
    with pytest.raises(hout.HoutError, match="row layout"):
        build("resumed")
    state.write_text(json.dumps(stored))
    actual = build("resumed", chunk=4)  # checkpoint retains its original chunk size
    assert baseline.keys() == observed.keys() == {seed * hout.SEED_MUL + row0 + i for i in range(n)}
    for key in baseline:
        assert all(torch.equal(a, b) for a, b in zip(baseline[key], observed[key], strict=True))
    assert actual.keys() == reference.keys() == clean.keys()
    for name, gram in actual.items():
        assert torch.equal(gram, clean[name])
        # Isolated row GEMMs sum the same terms in a different floating-point order.
        torch.testing.assert_close(gram, reference[name], atol=1e-6, rtol=1e-5)


def test_skewed_fisher_tiny_moe_matches_original_batches(tmp_path, monkeypatch):
    model = _make_tiny_qwen35_moe_dir(tmp_path / "model", D=32, V=64, E=4)
    text = _make_calib_dir(tmp_path / "cal", n_rows=6, seq_len=96, vocab=64)
    vm = torch.arange(96) < torch.tensor([8, 96, 16, 13, 90, 10])[:, None]
    torch.save(vm, text / "valid_mask.pt")
    monkeypatch.setenv("FITQ_FISHER_FWD_BS", "4")
    monkeypatch.setenv("FITQ_FISHER_BWD_BS", "2")

    def run(mode):
        monkeypatch.setenv("FITQ_TRIM_PAD", mode)
        return fisher_sens.run_fisher_sensitivity(
            model, text, tmp_path / mode, device="cpu", max_rows=6, max_tokens=96, n_probes=1,
        )["document"]

    original, grouped = run("0"), run("1")
    assert original["route_counts"] == grouped["route_counts"]
    for uid, curve in original["units"].items():
        assert grouped["units"][uid] == pytest.approx(curve, rel=1e-5, abs=1e-7)

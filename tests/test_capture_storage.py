# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
from types import SimpleNamespace
import weakref

import pytest
import torch

from fitq.convert.runtime import capshard as cap


@pytest.mark.parametrize("fault", ["asymmetric", "truncated", "layout", "dirty", None])
def test_packed_accum(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(cap, "_shm_accum_dir", lambda d, *_: d / "accum")
    monkeypatch.setattr(cap, "_REDUCE_CHUNK_ELEMS", 13)
    plan = cap.make_plan(l=0, parity=0, k=2, bs=2, n_base=4, n_pool=0, stats=True,
                         inputs=False, spill=False, stop_at=None, sig="capture", up=True)
    cap.open_plan(tmp_path, plan)
    matrix = torch.eye(7, dtype=torch.float64)
    matrix[0, 1] = matrix[1, 0] = .25
    expected = matrix.clone()
    original = cap._reduce_bin
    last = []

    def check_lifetime(path, meta, x, *args):
        if last:
            assert last.pop()() is None
        last.append(weakref.ref(x))
        return original(path, meta, x, *args)

    monkeypatch.setattr(cap, "_reduce_bin", check_lifetime)
    for j in range(2):
        hooks = SimpleNamespace(H={"a": matrix.clone()}, n={"a": 2}, leader={"a": "a"}, total_tokens=lambda: 2)
        if j:
            if fault == "asymmetric":
                hooks.H["a"][4, 1] = .125
            expected += hooks.H["a"]
        tap = SimpleNamespace(C={"a": matrix.clone()}, N={"a": matrix.clone()}, n={"a": 2})
        folder = cap.reduce_slice_stats(tmp_path, plan, j, hooks, tap)
        assert last[-1]() is None
        h = folder / "H_0000.bin"
        assert h.stat().st_size == (49 if j and fault == "asymmetric" else 28) * 8
        assert (folder / "C_0000.bin").stat().st_size == 49 * 8
        assert (folder / "N_0000.bin").stat().st_size == 28 * 8

    if fault in ("truncated", "layout", "dirty"):
        if fault == "truncated":
            (folder / "N_0000.bin").write_bytes(b"x")
        elif fault == "layout":
            h.with_suffix(".layout.json").write_text("{}")
        else:
            h.with_suffix(".dirty").touch()
        with pytest.raises(cap.AccumCorruptError):
            cap.finalize_accum(tmp_path, plan, "cpu")
        return
    got = cap.finalize_accum(tmp_path, plan, "cpu")
    assert torch.equal(got["H"]["a"].view(torch.int32), (expected / 4).float().view(torch.int32))
    for key in ("C", "N"):
        assert torch.equal(got["up"]["a"][key].view(torch.int32), (matrix / 2).float().view(torch.int32))
    matrix[0, 6] = -0.
    assert not cap._is_symmetric(matrix)


def test_continuation_priority_and_long_padding(monkeypatch):
    import random
    from fitq.text import ingest
    from fitq.text.long_calib import select_long_context_rows

    tok = SimpleNamespace(pad_token_id=0)
    docs = ["100", "200", "300"]
    monkeypatch.setattr(ingest, "_encode_batch", lambda _, batch: [list(range(int(t), int(t)+80)) for t in batch])

    def pack(limit):
        return ingest._pack_single_bucket(docs, tok, 8, random.Random(22), max_rows=limit,
                                          raw_burn_in=0, doc_ids=docs)
    full = pack(None)
    assert [r[0] for r in full[0][3:6]] == [r[0]+8 for r in full[0][:3]]
    for cap_rows in range(1, 25):
        assert pack(cap_rows) == tuple(col[:cap_rows] for col in full)

    texts = [str(i) for i in range(1, 101)]
    rows, lengths, _, _ = select_long_context_rows(
        {"a": texts}, {"a": [None]*100}, {"a": [None]*100}, tok,
        long_rows=3, long_seq_len=64, min_seq_len=8, seed=3, pad_id=0,
        encode_batch=lambda _, batch: [[int(t)]*17 for t in batch], doc_kl_mask=lambda *args: [True]*17,
    )
    assert lengths == [17]*3 and len({row[0] for row in rows}) == 3
    assert all(row == [row[0]]*17 + [0]*47 for row in rows)

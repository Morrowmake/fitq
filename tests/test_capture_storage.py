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
        cap.save_partial(tmp_path, j, dict(plan=cap.plan_id(plan), slice=j, reduced=True))
        assert cap.open_plan(tmp_path, plan)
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
        assert not cap._accum_healthy_for_resume(tmp_path, plan)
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


def test_mixed_block_storage():
    from fitq.convert.hout_plan import pack_expert_blocks, unpack_expert_blocks, HoutError
    from fitq.convert.hout_reduce import _sum_dense_inplace

    x = torch.eye(128).expand(2, 1, -1, -1).clone()
    full = dict(Rg=x, Ru=x, Rd=x, Ad=x[0], gsum=torch.ones(2), n=torch.ones(2).long(), ntok=1)
    packed = pack_expert_blocks(full)
    assert packed["Rg"].shape == (2, 1, 8256)
    assert torch.equal(unpack_expert_blocks(packed)["Rg"], x)
    with pytest.raises(HoutError):
        unpack_expert_blocks(dict(packed, Rg=packed["Rg"][..., :-1]))
    bad = x.clone()
    bad[0, 0, 7, 2] = -0.
    mixed = pack_expert_blocks(dict(full, Rg=bad))
    assert "Rg" not in mixed["block_triu_v1"]
    acc = dict(dense={}, experts=packed)
    _sum_dense_inplace(acc, dict(dense={}, experts=pack_expert_blocks(full)))
    assert torch.equal(unpack_expert_blocks(acc["experts"])["Rg"], x*2)
    _sum_dense_inplace(acc, dict(dense={}, experts=mixed))
    assert torch.equal(acc["experts"]["Rg"], x*2 + bad)


@pytest.mark.parametrize("active", [0, 1, 7, 8, 9, 17])
def test_sample_blocks(monkeypatch, active):
    from fitq.convert import hout

    monkeypatch.setattr(hout, "GRAD_BLOCK", 8)
    x = torch.randn(37, 17).bfloat16()
    scale = torch.rand(37)
    mask = (torch.arange(37) % 2 == 0) & (torch.arange(37) < 2*active)
    g, ce = hout.sampled_grad(x, 31, scale, mask)
    ref, expected = hout.sampled_grad(x[mask], 31, scale[mask])
    assert ce == expected and torch.equal(g[mask].view(torch.int16), ref.view(torch.int16))
    assert not g[~mask].view(torch.int16).any()


def test_tap_replacement(tmp_path):
    from fitq.convert.capture import _read_tap, _tap_identity, _packed_snapshot, pack_sym_f64

    x = torch.randn(3, 32, 32).double()
    path = tmp_path / "prior.pt"
    torch.save(_packed_snapshot(x), path)
    identity = _tap_identity(path)
    assert torch.equal(_read_tap(path, identity), pack_sym_f64(x))
    path.write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="changed"):
        _read_tap(path, identity)


def test_history_slots_across_restarts(tmp_path):
    from fitq.convert.families.inkling2 import Inkling2LoopArch
    from fitq.convert.runtime import carry, streamio
    from fitq.convert.runtime.workers import Stream

    arch = Inkling2LoopArch.__new__(Inkling2LoopArch)
    arch.D, arch.dev, arch.dtype, arch.n_layers = 16, "cpu", torch.bfloat16, 24
    arch.tc = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18,
                              loop_num_passes=3, n_layers_per_attn_res_block=6)
    arch._init_conversion_mapping = lambda: None
    arch._init_carry()
    ids = torch.zeros(5, 8, dtype=torch.long)

    def reopen():
        s = Stream(tmp_path, "base", ids, arch.W, arch.dtype)
        carry.configure(s, arch, "sig")
        return s

    st = reopen()
    hist = {i: torch.randn(5, 8, 16).bfloat16() for i in range(len(arch.schedule)+1)}
    saved = None
    for gen in range(1, len(arch.schedule)+1):
        parity = gen % 2
        value = arch.history_pack(gen, hist)
        for bounds in ((0, 2), (2, 5)):
            with streamio.stream_writer(st, parity, 2, "cpu", rows=bounds, generation=gen) as out:
                for i in range(*bounds, 2):
                    out.put(i, value[i:min(i+2, bounds[1])])
            st = reopen()
            carry.verify_partial(st, gen, parity, bounds)
        with streamio.stream_reader(st, parity, 3, "cpu", generation=gen) as src:
            got = torch.cat([x for _, _, x, _ in src])
        assert torch.equal(value.view(torch.int16), got.view(torch.int16))
        if saved is not None:
            assert saved == st.path(1-parity).read_bytes()
        saved = st.path(parity).read_bytes()
        with streamio.stream_writer(st, parity, 3, "cpu", generation=gen, compact_io=True) as out:
            assert out.compact == (gen in st.carry)
            for i in range(0, len(value), 3):
                out.put(i, value[i:i+3])
        assert st.path(parity).read_bytes() == saved
        with streamio.stream_reader(st, parity, 2, "cpu", generation=gen, compact_io=True) as src:
            pieces = []
            for _, _, x, h in src:
                assert (h is None) == (gen in st.carry)
                pieces.append(x)
            assert torch.equal(torch.cat(pieces).view(torch.int16), value.view(torch.int16))
        if gen == 7:
            (tmp_path / "fault.bin").touch()
            layout = st.carry[gen]
            assert layout.size < layout.row_bytes
            for mode in ("unused", "duplicate"):
                row = value[0].clone().view(8, -1, 16)
                pos = next(j for j, k in enumerate(layout.indices)
                           if (k is None if mode == "unused" else k is not None and j != layout.first[k]))
                row[0, pos, 0] = -0.
                with pytest.raises(ValueError):
                    layout.write(0, row.view(torch.uint8).numpy(), memoryview(bytearray(layout.size)))
                with pytest.raises(RuntimeError, match="writer thread failed") as exc:
                    with streamio.RowWriter(tmp_path / "fault.bin", value.shape, arch.dtype, 1, "cpu",
                                            carry=layout, compact_io=True) as out:
                        out.put(0, row.reshape(1, 8, -1))
                assert "history slot" in str(exc.value.__cause__)
    assert torch.equal(st.h[parity].view(torch.int16), value.view(torch.int16))
    with st.path(1-parity).open("r+b") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="invalid resumed"):
        carry.verify_partial(st, gen-1, 1-parity, (0, 2))
    with pytest.raises(ValueError, match="digest"):
        with streamio.stream_reader(st, 1-parity, 2, "cpu", generation=gen-1, compact_io=True) as src:
            next(iter(src))


def test_expert_only_reads(tmp_path, monkeypatch):
    import json
    from fitq.convert import hout, hout_fast
    from fitq.convert.layer import shared_down_hout_from_dense
    from fitq.convert.sources import HoutSource, InputError, file_sha256

    dense = {"mlp.shared_expert.down_proj": 3*torch.eye(16),
             "mlp.shared_expert.up_proj": torch.eye(16), "self_attn.o_proj": torch.eye(32)}
    packed, dims = hout.pack_dense_hout(dense)
    files = {}
    for name in ("mtp.pt", "layer000.pt"):
        torch.save(dict(dense=packed, dense_triu=dims), tmp_path / name)
        files[name] = file_sha256(tmp_path / name)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(files=files)))
    src = HoutSource(tmp_path, legacy=False)
    seen = []
    original = hout_fast.unpack_sym_triu_fast

    def spy(t, n):
        seen.append(n)
        return original(t, n)

    monkeypatch.setattr(hout_fast, "unpack_sym_triu_fast", spy)
    for obj in (src.layer(0, packed_dense=True), src.mtp(packed_dense=True)):
        got = shared_down_hout_from_dense(obj["dense"], 16, triu=obj["dense_triu"])
        assert torch.equal(got, dense["mlp.shared_expert.down_proj"])
    assert seen == [16, 16]
    (tmp_path / "mtp.pt").write_bytes(b"bad")
    with pytest.raises(InputError, match="sha256"):
        src.mtp(packed_dense=True)


def test_capture_output_receipt(tmp_path):
    from fitq.convert.runtime.streamio import RowWriter

    path = tmp_path / "rows"
    path.write_bytes(bytes(64))
    plan = cap.make_plan(0, 0, 1, 2, 2, 0, True, False, False, None, "x")
    streams = {"base": SimpleNamespace(path=lambda _: path, N=2, nbytes=64)}
    with RowWriter(path, (2, 2, 4), torch.float32, 2, "cpu", rows=(0, 2)) as w:
        w.put(0, torch.ones(2, 2, 4))
    cap.save_partial(tmp_path, 0, dict(plan=cap.plan_id(plan), slice=0,
                                     receipts={"base": (w.end_row, w.digest.hexdigest())}))
    assert cap.outputs_intact(tmp_path, plan, streams)
    path.write_bytes(bytes(64))
    assert not cap.outputs_intact(tmp_path, plan, streams)


def test_quota_replay_proof(tmp_path):
    plan = cap.make_plan(0, 0, 2, 1, 2, 6, True, True, True, 5, "run")
    before = torch.tensor([4, 1])
    first = torch.tensor([1, 1])
    rec = SimpleNamespace(counts=before, per_call=[first, first])
    log = cap.CallLog(rec, tmp_path, plan, 0)
    log._base_frozen = True
    log._online_base_meta = {"n": before}
    log.ntok["pool"] = [2, 2]
    cap.save_slice_counts(cap.base_counts_path(tmp_path, 0), before, plan=plan)
    cap.save_slice_counts(cap.base_counts_path(tmp_path, 1), before*0, plan=dict(plan, epoch=2))
    log.check_replay()
    assert not log.replay
    cap.save_slice_counts(cap.base_counts_path(tmp_path, 1), before*0, plan=plan)
    log.check_replay()
    assert rec._replay_pool
    part = dict(calls=dict(replay=log.replay, base_gram=log._online_base_meta), plan=cap.plan_id(plan),
                pool_per_call=rec.per_call)
    cap._validate_replay([part], [2], before, 5)
    with pytest.raises(cap.AccumCorruptError):
        cap._validate_replay([part], [1], before, 5)
    with pytest.raises(cap.AccumCorruptError):
        cap._validate_replay([part], [2], before+1, 5)


@pytest.mark.parametrize("weighted", [True, False])
def test_compact_tail(weighted):
    from fitq.convert.capture import CompactTail, ExpertTap
    from tests.test_calib_contract_p0 import _MiniExperts

    ex = _MiniExperts(E=3)
    start = torch.tensor([5, 4, 0])
    calls = []
    for _ in range(3):
        ids = torch.tensor([[0, 0], [0, 1], [0, 2], [1, 2], [0, 0]])
        calls.append((torch.randn(5, 8), ids, torch.rand(5, 2), torch.rand(5) if weighted else None))
    compact = list(CompactTail(SimpleNamespace(n=start, topup_quota=5, tail_calls=calls)))
    assert [len(c[0]) for c in compact] == [3, 2, 2]
    for subset in ([0, 1, 2], [2, 0]):
        taps = []
        for batch in (calls, compact):
            tap = ExpertTap(ex, subset)
            tap.app_n.copy_(start[subset])
            for ci, (x, idx, w, pw, *mapping) in enumerate(batch):
                tap.feed(x, idx, w, pw, call_idx=ci, topup_quota=5, tail_rows=mapping[0] if mapping else None)
            taps.append(tap.result())
        for key in ("R", "Rd", "Ad", "gbar", "n"):
            assert torch.equal(taps[0][key].view(torch.uint8), taps[1][key].view(torch.uint8))
    calls[0][1][0, 0] = 3
    with pytest.raises(RuntimeError, match="expert index"):
        list(CompactTail(SimpleNamespace(n=start, topup_quota=5, tail_calls=calls)))


@pytest.mark.parametrize("mode", ["full", "masked", "tail", "low", "dense_error", "expert_error"])
def test_concurrent_reductions(tmp_path, monkeypatch, mode):
    import threading
    import numpy as np
    from fitq.convert import expert_tap_fast as et, runner

    monkeypatch.setattr(cap, "_shm_accum_dir", lambda d, *_: d / "accum")
    monkeypatch.setattr(et, "_choose_etap_storage_dir", lambda d, *_: (d, False))
    monkeypatch.setattr(runner, "host_ram_status_bytes", lambda: (0, 0, 0 if mode == "low" else 1 << 40))
    d = tmp_path / "dense"
    quota = 5
    plan = cap.make_plan(0, 0, 2, 1, 2, 4, True, True, True, quota, "merge")
    cap.open_plan(d, plan)
    nd, ni, count = et._triu_layout(2, 257, 63)
    parts, sources = [], []
    expected = np.zeros(count, dtype=np.float64)
    rng = np.random.default_rng(134)

    for j in range(2):
        hooks = SimpleNamespace(H={"a": torch.eye(3, dtype=torch.float64)}, n={"a": 2},
                                leader={"a": "a"}, total_tokens=lambda: 2)
        cap.reduce_slice_stats(d, plan, j, hooks, None)
        cap.save_partial(d, j, dict(plan=cap.plan_id(plan), slice=j, reduced=True))
        folder = tmp_path / str(j)
        folder.mkdir()
        calls = dict(dir=str(j), format=et.ONLINE_GRAM_FORMAT)
        base = torch.tensor([3 if mode == "masked" else 2, 0])
        pc = [torch.tensor([1, 1])] * 2 if mode in ("masked", "tail") else []
        parts.append(dict(calls=calls, plan=cap.plan_id(plan), base_per_call=[base], base_ntok=[2],
                          pool_per_call=pc, pool_ntok=[2]*len(pc), pool_calls=len(pc)))
        for key in (["base_gram", "pool_gram"] if pc else ["base_gram"]):
            src = folder / (key + ".bin")
            sources.append(src)
            data = rng.normal(size=count).astype(np.float32)
            data.tofile(src)
            if key == "base_gram":
                expected += data
            elif mode == "masked":
                for off, length in ((nd * 2, nd), (nd * 3 + ni, ni)):
                    expected[off:off+length] += data[off:off+length]
            calls[key] = dict(bin=str(src), E=2, D=257, I=63, N=2, Wsum=1.5,
                              n=base if key == "base_gram" else sum(pc),
                              dtype="float32", gsum=torch.ones(2))
        calls["pool_shards"] = [dict(file=str(i)) for i in range(len(pc))]

    barrier = threading.Barrier(2, timeout=5)
    dense, expert = cap.finalize_accum, cap._merge_online_gram_calls

    def checked(fn, fault):
        def work(*args, **kwargs):
            barrier.wait()
            out = fn(*args, **kwargs)
            if mode == fault:
                raise RuntimeError(fault)
            return out
        return work

    if mode != "low":
        monkeypatch.setattr(cap, "finalize_accum", checked(dense, "dense_error"))
        monkeypatch.setattr(cap, "_merge_online_gram_calls", checked(expert, "expert_error"))
    args = d, plan, "cpu", parts, 2, tmp_path, quota
    if mode.endswith("_error"):
        with pytest.raises(RuntimeError, match=mode):
            cap.finalize_reduced(*args)
        assert cap.open_plan(d, plan) and all(p.exists() for p in sources)
        assert not list(tmp_path.rglob("*.etap_gram.bin"))
        mode = "full"
    hres, recd = cap.finalize_reduced(*args)
    assert torch.equal(hres["H"]["a"], torch.eye(3) * .5)
    if mode == "low":
        assert recd is None and all(p.exists() for p in sources)
        return
    if mode != "tail":
        expected = (expected * (1. / 3.)).astype(np.float32)
    assert recd.calls.bin_path.read_bytes() == expected.tobytes()
    assert recd.calls.has_tail_calls == (mode == "tail")
    assert not any(p.exists() for p in sources)
    assert cap.read_accum_state(d) == cap.AccumState.FINALIZED


def test_history_transfer_budget_and_delayed_event(tmp_path, monkeypatch):
    import hashlib
    import threading
    from fitq.convert.runtime import compat, streamio

    monkeypatch.setattr(compat, "mem_get_info", lambda _: (1024, 1 << 30))
    assert not streamio._compact_transfer(object(), True, "cuda")
    monkeypatch.setattr(compat, "mem_get_info", lambda _: (2 << 30, 4 << 30))
    monkeypatch.setattr(streamio, "_IS_HIP", False)
    assert streamio._compact_transfer(object(), True, "cuda")
    path = tmp_path / "rows"
    path.write_bytes(bytes(64))
    layout = SimpleNamespace(size=48, digest=lambda i, data: hashlib.sha256(data).digest())
    checked = threading.Event()
    with streamio.RowWriter(path, (1, 1, 64), torch.uint8, 1, "cpu", carry=layout, compact_io=True) as w:
        buf = w.free.get()
        buf.fill_(1)

        def complete():
            assert path.read_bytes() == bytes(64)
            buf[:16].fill_(17)
            buf[47] = 0
            checked.set()

        w.work.put((0, 64, buf, SimpleNamespace(synchronize=complete)))
    payload = bytes([17] * 16)
    assert checked.is_set() and path.read_bytes() == payload + hashlib.sha256(payload).digest() + bytes(16)


@pytest.mark.parametrize("err_code", ["EDQUOT", "ENOSPC"])
def test_open_etap_triu_bin_falls_back_to_disk_and_cleans_shm_on_quota(tmp_path, monkeypatch, err_code):
    import errno as _errno
    import os as _os
    from fitq.convert import expert_tap_fast as et

    code = getattr(_errno, err_code, _errno.ENOSPC)
    fake_shm = tmp_path / "fitq-etap-99999-test"
    spill_dir = tmp_path / "disk_spill"
    fake_shm.mkdir()
    monkeypatch.setattr(et, "_choose_etap_storage_dir", lambda _d, _n, _t: (fake_shm, True))
    real_alloc = et._allocate_file_bytes
    calls = {"n": 0}

    def _flaky_alloc(path, nbytes):
        calls["n"] += 1
        if str(path).startswith(str(fake_shm)):
            # Simulate posix_fallocate failing with EDQUOT/ENOSPC on tmpfs quota.
            raise OSError(code, "Disk quota exceeded")
        return real_alloc(path, nbytes)

    monkeypatch.setattr(et, "_allocate_file_bytes", _flaky_alloc)
    store_dir, bp, in_shm, mm = et.open_etap_triu_bin(spill_dir, "base_gram.bin", 64, torch.float32, "tag")
    assert calls["n"] == 2
    assert not in_shm
    assert store_dir == spill_dir
    assert bp == spill_dir / "base_gram.bin"
    assert not fake_shm.exists(), "failed /dev/shm/fitq-etap-* dir must be unlinked on fallback"
    mm.fill_(3.25)
    assert torch.all(mm == 3.25)

    # Also verify _allocate_file_bytes itself propagates EDQUOT/ENOSPC from posix_fallocate and unlinks partial file.
    if hasattr(_os, "posix_fallocate"):
        bad_p = tmp_path / "bad_alloc.bin"
        monkeypatch.setattr(_os, "posix_fallocate", lambda fd, off, n: (_ for _ in ()).throw(OSError(code, "quota")))
        with pytest.raises(OSError) as ei:
            real_alloc(bad_p, 4096)
        assert ei.value.errno == code
        assert not bad_p.exists()


def test_choose_etap_storage_dir_respects_cgroup_shm_budget(tmp_path, monkeypatch):
    from fitq.convert import expert_tap_fast as et
    from fitq.convert.runtime import stream_budget as sb

    spill_dir = tmp_path / "spill"
    monkeypatch.setattr(sb, "can_use_shm_for_bytes", lambda *a, **kw: False)
    store_dir, in_shm = et._choose_etap_storage_dir(spill_dir, 1 << 30, "tag")
    assert not in_shm
    assert store_dir == spill_dir


def test_teardown_auto_shm_streams_always_unlinks_shm_and_cleans_partial_tmp(tmp_path, monkeypatch):
    import errno as _errno
    import json as _json
    import shutil as _shutil
    from fitq.convert import assembly as asm

    shm_dir = tmp_path / "fitq-streams-12345-deadbeef"
    shm_dir.mkdir()
    src = shm_dir / "base.h0.bin"
    src.write_bytes(b"ABCD" * 16)
    tdir = tmp_path / "transient"
    state_p = tmp_path / "state.json"
    state_p.write_text(_json.dumps({"next": 2, "parity": 0, "phase": "trunk"}))

    class _FakeStream:
        nbytes = 64
        h = {}

        def path(self, par):
            return src

    def _boom_copy(s, d):
        # Create partial temp file, then fail with ENOSPC.
        from pathlib import Path as _P
        _P(d).write_bytes(b"partial")
        raise OSError(_errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(_shutil, "copyfile", _boom_copy)
    streams = {"base": _FakeStream()}
    asm.teardown_auto_shm_streams(
        shm_dir, streams, tdir, state_path=state_p, exit_phases=("done",), persist=True,
    )
    assert not shm_dir.exists(), "auto /dev/shm/fitq-streams-* must be unlinked even if disk persist fails"
    disk_dir = tdir / "streams"
    assert not list(disk_dir.glob("*.tmp")), "partial .tmp files must be removed on copyfile OSError"

    # Also prove teardown_auto_shm_streams still unlinks shm_dir if persist raises unexpectedly.
    shm_dir2 = tmp_path / "fitq-streams-12345-cafebabe"
    shm_dir2.mkdir()
    monkeypatch.setattr(asm, "persist_active_shm_streams_to_disk", lambda *a, **kw: (_ for _ in ()).throw(OSError(_errno.EDQUOT, "quota")))
    with pytest.raises(OSError):
        asm.teardown_auto_shm_streams(
            shm_dir2, {}, tdir, state_path=state_p, exit_phases=("done",), persist=True,
        )
    assert not shm_dir2.exists()

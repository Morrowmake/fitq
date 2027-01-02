# SPDX-License-Identifier: Apache-2.0
"""Per-neuron output shares of routed experts, recorded by the sensitivity stage on request (--record-shares)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from fitq.budget import expert_contrib as ctb
from fitq.convert import expert_fired as ef
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _make_calib_dir,
    _make_tiny_moe_ling3,
)

P = "model.layers.1.mlp.experts."


def _case(seed=0, E=3, I=6, D=4, counts=(5, 0, 7)):
    g = torch.Generator().manual_seed(seed)
    down = torch.randn((E, D, I), generator=g)
    rows = sum(counts)
    h = torch.randn((rows, I), generator=g)
    h[:, 2] = 0.0                               # neuron 2 never fires
    h[1, 4] = 0.0
    down[0, :, 5] = 0.0                         # a dead column: share 0 although h is not
    y = torch.cat([h[s:s + c] @ down[e].T for e, (s, c) in enumerate(zip([0, 5, 5], counts))])
    return h, y, down, list(counts)


def _by_loop(h, y, down, counts, valid=None):
    E, _, I = down.shape
    mx, sq, n = torch.zeros(E, I), torch.zeros(E, I, dtype=torch.float64), [0] * E
    s = 0
    for e, c in enumerate(counts):
        for t in range(s, s + c):
            if valid is not None and not bool(valid[t]):
                continue
            n[e] += 1
            yn = float(y[t].norm())
            for j in range(I):
                num = abs(float(h[t, j])) * float(down[e, :, j].norm())
                v = 0.0 if num == 0 else (math.inf if yn == 0 else num / yn)
                mx[e, j] = max(float(mx[e, j]), v)
                sq[e, j] += v * v
        s += c
    rms = torch.tensor([[math.sqrt(float(sq[e, j]) / max(n[e], 1)) for j in range(I)] for e in range(E)])
    return mx, rms, n


def test_shares_match_a_plain_loop_and_merge_like_one_pass(tmp_path: Path):
    h, y, down, counts = _case()
    valid = torch.ones(h.shape[0], dtype=torch.bool)
    valid[3] = valid[8] = False
    acc = ctb.ContribAccum(3, 6)
    acc.note_sorted(h, down, counts, valid=valid)
    mx, rms, n = _by_loop(h, y, down, counts, valid)
    assert acc.tokens.tolist() == n == [4, 0, 6]
    assert torch.allclose(acc.max, mx, rtol=1e-5, atol=0) and torch.allclose(acc.rms(), rms, rtol=1e-5, atol=0)
    assert bool((acc.max[:, 2] == 0).all()) and float(acc.max[0, 5]) == 0.0 and not bool(acc.max[1].any())
    # The bound the shares are for: every token's shares add up to at least 1.
    assert bool((acc.max.sum(dim=1)[[0, 2]] >= 1.0).all())

    # Two passes over halves of the tokens (two shards, or a resumed shard) give the same as one pass.
    a, b = ctb.ContribAccum(3, 6), ctb.ContribAccum(3, 6)
    a.note_sorted(h[[0, 1, 5, 6, 7]], down, [2, 0, 3])
    b.note_sorted(h[[2, 3, 4, 8, 9, 10, 11]], down, [3, 0, 4])
    whole = ctb.ContribAccum(3, 6)
    whole.note_sorted(h, down, counts)
    for d, acc_i in (("s0", a), ("s1", b), ("one", whole)):
        ctb.save_file(tmp_path / d / ctb.FILE_NAME, {"1": acc_i})
    ctb.merge([tmp_path / "s0", tmp_path / "s1"], tmp_path / "merged", required=True)
    got, want = load_file(str(tmp_path / "merged" / ctb.FILE_NAME)), load_file(str(tmp_path / "one" / ctb.FILE_NAME))
    assert sorted(got) == ["share_max.1", "share_rms.1", "tokens.1"]
    assert torch.equal(got["share_max.1"], want["share_max.1"]) and torch.equal(got["tokens.1"], want["tokens.1"])
    assert torch.allclose(got["share_rms.1"], want["share_rms.1"], rtol=1e-5, atol=0)
    a.add(b.state())
    # y is a float32 product over the rows of each call, so two passes round it differently from one
    assert torch.allclose(a.max, whole.max, rtol=1e-5, atol=0) and torch.allclose(a.sumsq, whole.sumsq, rtol=1e-5)
    # a shard without shares: no merged file, the one an earlier merge left goes, and a merge that needs them refuses
    ctb.merge([tmp_path / "s0", tmp_path / "nothing"], tmp_path / "merged")
    assert not (tmp_path / "merged" / ctb.FILE_NAME).exists()
    with pytest.raises(OSError, match="--record-shares"):
        ctb.merge([tmp_path / "s0", tmp_path / "nothing"], tmp_path / "merged", required=True)


def test_zero_activation_is_zero_and_zero_output_is_infinite():
    down = torch.zeros((1, 2, 3))
    down[0, 0, 0], down[0, 0, 1] = 1.0, -1.0        # neurons 0 and 1 cancel when they fire alike
    down[0, 1, 2] = 2.0
    h = torch.tensor([[3.0, 3.0, 0.0],              # y = 0 with two non-zero terms: infinite shares
                      [0.0, 0.0, 0.0],              # nothing fires: y = 0, every share 0
                      [1.0, 0.0, 1.0]])
    acc = ctb.ContribAccum(1, 3)
    acc.note_sorted(h, down, [3])
    assert acc.max[0, :2].tolist() == [math.inf, math.inf] and acc.rms()[0, :2].tolist() == [math.inf, math.inf]
    assert float(acc.max[0, 2]) == pytest.approx(2.0 / math.sqrt(5.0)) and not bool(torch.isnan(acc.max).any())
    assert float(acc.rms()[0, 2]) == pytest.approx(math.sqrt((4.0 / 5.0) / 3.0))


def _hashes(folder: Path, skip=()) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())
            if p.is_file() and p.name not in skip}


def test_sensitivity_stage_records_shares_and_changes_nothing_else(tmp_path: Path, monkeypatch, capsys):
    from fitq.budget import fisher_sens

    W = 128
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True, moe_intermediate_size=W)
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    t[P + "2.up_proj.weight"][5] = 0.0          # never fires
    t[P + "1.down_proj.weight"][:, 9] = 0.0     # fires, but adds nothing
    save_file(t, str(f))
    calib_dir = _make_calib_dir(tmp_path / "cal", rows=4, seq_len=16)
    kw = dict(device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7)

    plain = tmp_path / "plain"
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, plain, **kw)
    assert not (plain / ctb.FILE_NAME).exists()
    one = tmp_path / "one"
    orig_finish = ef.finish
    fired: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _cap_finish(result, accs, rep, log):
        for ls, a in (accs or {}).items():
            if a.fired is not None:
                fired[str(ls)] = (a.fired.detach().cpu().clone(), a.routed.detach().cpu().clone())
        return orig_finish(result, accs, rep, log)

    monkeypatch.setattr(ef, "finish", _cap_finish)
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, one, record_shares=True, **kw)
    assert _hashes(one, skip=(ctb.FILE_NAME,)) == _hashes(plain)    # the firing flags among them: recorded always

    c = load_file(str(one / ctb.FILE_NAME))
    assert sorted(k.split(".", 1)[1] for k in c if k.startswith("share_max.")) == sorted(fired) == ["1"]
    for ls, (fl, routed) in fired.items():
        mx, rms, tok = c[f"share_max.{ls}"], c[f"share_rms.{ls}"], c[f"tokens.{ls}"]
        assert tuple(mx.shape) == tuple(fl.shape) and torch.equal(tok, routed)
        assert bool(torch.isfinite(mx).all()) and bool((rms <= mx * (1 + 1e-6)).all()) and bool((mx >= 0).all())
        assert not bool((mx > 0)[~fl.bool()].any())                  # no share without firing
        assert bool((mx.sum(dim=1)[routed > 0] >= 1.0 - 1e-4).all()) # a token's shares add up to at least 1
    hit = fired["1"][1] > 0
    assert bool(hit[1]) and bool(hit[2])
    assert float(c["share_max.1"][2, 5]) == 0.0 and float(c["share_max.1"][1, 9]) == 0.0
    assert bool(fired["1"][0][1, 9]) and float(c["share_max.1"][1, 8]) > 0.0

    # A run without the option into the same folder: the shares of the earlier run go, the rest is the same bytes.
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, one, **kw)
    assert _hashes(one) == _hashes(plain)

    # Two shards merged: the largest share exactly, the mean square weighted by tokens.
    for i in range(2):
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / f"sh{i}", shard=f"{i}/2", record_shares=True, **kw)
        assert ctb.FILE_NAME not in _hashes(tmp_path / f"sh{i}")
        assert (tmp_path / f"sh{i}" / f"shard_{i}_of_2.{ctb.FILE_NAME}").is_file()
    merge = ["--merge", str(tmp_path / "sh0"), str(tmp_path / "sh1"), "--out", str(tmp_path / "merged")]
    assert fisher_sens.main([*merge, "--record-shares"]) == 0
    m = load_file(str(tmp_path / "merged" / ctb.FILE_NAME))
    assert sorted(m) == sorted(c)
    for k in c:
        if k.startswith("share_rms."):
            assert torch.allclose(m[k], c[k], rtol=1e-4, atol=1e-7), k
        elif k.startswith("tokens."):
            assert torch.equal(m[k], c[k]), k
        else:
            assert torch.allclose(m[k], c[k], rtol=1e-5, atol=0), k


    # Both shards written to one directory keep their own shares: the merge gives the same file.
    for i in range(2):
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "both", shard=f"{i}/2", record_shares=True, **kw)
    jsons = [str(tmp_path / "both" / f"shard_{i}_of_2.json") for i in range(2)]
    assert sorted(p.name for p in (tmp_path / "both").glob(f"*{ctb.FILE_NAME}")) == [
        f"shard_0_of_2.{ctb.FILE_NAME}", f"shard_1_of_2.{ctb.FILE_NAME}"]
    assert fisher_sens.main(["--merge", *jsons, "--out", str(tmp_path / "both"), "--record-shares"]) == 0
    assert (tmp_path / "both" / ctb.FILE_NAME).read_bytes() == (tmp_path / "merged" / ctb.FILE_NAME).read_bytes()

    # A merge that is refused changes nothing: the same shard twice is refused by the stage, and
    # the shares and the result of the earlier merge stay as they were (with and without the option).
    kept = {n: (tmp_path / "merged" / n).read_bytes() for n in (ctb.FILE_NAME, "sensitivity.json")}
    twice = ["--merge", str(tmp_path / "sh0"), str(tmp_path / "sh0"), "--out", str(tmp_path / "merged")]
    for extra in (["--record-shares"], []):
        assert fisher_sens.main([*twice, *extra]) == 2
        assert "merge_fisher_shards: expected shard IDs" in capsys.readouterr().err
        assert {n: (tmp_path / "merged" / n).read_bytes() for n in kept} == kept
    # A shard run without the option has no shares. A merge that was asked for them refuses; one that was not works
    # as before, and the shares an earlier merge left beside the merged result are removed, not kept as its own.
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "bare1", shard="1/2", **kw)
    assert not list((tmp_path / "bare1").glob(f"*{ctb.FILE_NAME}"))
    stale = ["--merge", str(tmp_path / "sh0"), str(tmp_path / "bare1"), "--out", str(tmp_path / "merged")]
    assert fisher_sens.main([*stale, "--record-shares"]) != 0
    assert (tmp_path / "merged" / ctb.FILE_NAME).is_file()
    assert fisher_sens.main(stale) == 0
    assert not (tmp_path / "merged" / ctb.FILE_NAME).exists() and (tmp_path / "merged" / "sensitivity.json").is_file()


@pytest.mark.parametrize("stop_after,old_checkpoint", [(1, False), (1, True), (2, False)])
def test_a_resumed_run_records_the_same_shares_or_refuses_a_checkpoint_without_them(tmp_path: Path, monkeypatch, capsys,
                                                                                    stop_after, old_checkpoint):
    """Interrupted after the first of two chunks, or after the last one (nothing is left to run): the same shares
    as an uninterrupted run, although an earlier run left a file that only looks complete. A checkpoint written
    without shares is refused; the same run without the option continues and removes that file."""
    from fitq.budget import fisher_sens

    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True, moe_intermediate_size=128)
    calib_dir = _make_calib_dir(tmp_path / "cal", rows=4, seq_len=16)
    kw = dict(device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7, chunk_rows=2)
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "whole", record_shares=True, **kw)
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / ctb.FILE_NAME).write_bytes((tmp_path / "whole" / ctb.FILE_NAME).read_bytes()[:-1])
    save, calls = fisher_sens._save_chunk_ckpt, []

    def save_then_stop(*a, extra=None, **k):
        if old_checkpoint:                                          # as a run without the option wrote it
            extra = {x: v for x, v in (extra or {}).items() if x != "contrib"} or None
        save(*a, extra=extra, **k)
        calls.append(k["done_rows"])
        if len(calls) == stop_after:
            raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(fisher_sens, "_save_chunk_ckpt", save_then_stop)
        with pytest.raises(KeyboardInterrupt):
            fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "cut", record_shares=True, **kw)
    assert not (tmp_path / "cut" / "sensitivity.json").exists()
    capsys.readouterr()
    if old_checkpoint:
        with pytest.raises(fisher_sens.FisherSensitivityError, match="written without --record-shares"):
            fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "cut", record_shares=True, **kw)
        assert not (tmp_path / "cut" / "sensitivity.json").exists()
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "cut", **kw)
        assert _hashes(tmp_path / "cut") == _hashes(tmp_path / "whole", skip=(ctb.FILE_NAME,))
        return
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "cut", record_shares=True, **kw)
    assert f"resumed mid-shard checkpoint: done_rows={2 * stop_after}/4" in capsys.readouterr().out
    assert _hashes(tmp_path / "cut") == _hashes(tmp_path / "whole")


def test_the_output_is_recomputed_from_the_activations():
    """One definition of y in both stages: the float32 product of the activations and the down weights."""
    from fitq.convert.clean_dead_shares import ShareAccum, token_shares

    h, y, down, counts = _case()
    acc = ctb.ContribAccum(3, 6)
    acc.note_sorted(h, down, counts)
    conv = ShareAccum(3, 6, down=lambda j: down[j])
    s0 = 0
    for e, c in enumerate(counts):
        conv.note(e, h[s0:s0 + c])
        s0 += c
    assert torch.equal(acc.max, conv.share) and acc.tokens.tolist() == conv.routed.tolist() == counts
    assert torch.equal(token_shares(h[:5], down[0]).amax(dim=0), acc.max[0])
    assert torch.allclose(acc.max, _by_loop(h, y, down, counts)[0], rtol=1e-5, atol=0)

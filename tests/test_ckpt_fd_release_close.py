"""Checkpoint.close() while a shard fd is borrowed: the fd must close on release.

The release path of the shard-handle LRU closes an in-flight handle that close() marked
closed while borrowed — previously _close_handle early-returned on `closed` and the fd
leaked (one fd per close-while-borrowed shard; large sharded sources open hundreds of
shards). These tests pin the fd contract via an os.close spy (fd NUMBERS get reused by
later opens, so post-close fstat on a recorded number is unreliable): open while
borrowed, closed exactly once after release (both drop_read_cache settings), no
double-close, and the normal LRU/eviction path unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import fitq.convert.ckpt as ckpt_mod
from fitq.convert.ckpt import Checkpoint


@pytest.fixture
def close_spy(monkeypatch):
    closed: list[int] = []
    real = os.close

    def spy(fd: int) -> None:
        closed.append(fd)
        real(fd)

    monkeypatch.setattr(ckpt_mod.os, "close", spy)
    return closed


def _make_shards(root: Path, n: int = 3) -> Path:
    mdir = root / "hf"
    mdir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        save_file({f"w{i}": torch.zeros(4, dtype=torch.float32)}, mdir / f"shard{i}.safetensors")
    return mdir


def _fd_open(fd: int) -> bool:
    try:
        os.fstat(fd)
        return True
    except OSError:
        return False


@pytest.mark.parametrize("drop", [False, True])
def test_close_while_borrowed_fd_closes_on_release(tmp_path, close_spy, drop):
    cp = Checkpoint(_make_shards(tmp_path))
    fn = sorted(set(cp.map.values()))[0]
    with cp._borrow_fd(fn) as fd:
        assert _fd_open(fd)  # in-flight: valid
        cp.drop_read_cache = drop
        cp.close()  # marks the borrowed handle closed; must NOT close the in-flight fd
        assert _fd_open(fd)  # still borrowed -> still open
        assert close_spy == []  # close() itself closed nothing
    assert close_spy.count(fd) == 1  # released -> fd actually closed, exactly once (the fix)
    assert cp.open_shard_count == 0


def test_no_double_close_and_shard_usable_after(tmp_path, close_spy):
    cp = Checkpoint(_make_shards(tmp_path))
    fn = sorted(set(cp.map.values()))[0]
    with cp._borrow_fd(fn) as fd:
        cp.close()
        cp.close()  # second close(): no exception, nothing to do
    assert close_spy.count(fd) == 1  # no double close
    close_spy.clear()  # phase boundary: the next os.open may reuse fd numbers
    with cp._borrow_fd(fn) as fd2:  # the shard remains borrowable afterwards
        assert _fd_open(fd2)
        assert close_spy == []  # nothing closed while borrowed (list cleared: fd numbers reuse)
    assert close_spy == []  # released idle handle stays cached in the fresh LRU
    cp.close()  # and close() reclaims idle handles
    assert close_spy.count(fd2) == 1


def test_normal_lru_path_unchanged(tmp_path, close_spy):
    cp = Checkpoint(_make_shards(tmp_path), max_open_shards=1)
    fns = sorted(set(cp.map.values()))
    with cp._borrow_fd(fns[0]) as fd0:
        pass  # released while idle: stays cached in the LRU (max_open_shards=1)
    assert fd0 not in close_spy
    with cp._borrow_fd(fns[1]) as fd1:  # forces eviction of fns[0]'s idle handle
        assert _fd_open(fd1)
        assert close_spy.count(fd0) == 1  # evicted idle handle was closed (before this open)
        close_spy.clear()  # phase boundary: the next os.open may reuse fd numbers
    assert close_spy == []  # fns[1] released idle: still cached
    cp.close()
    assert close_spy.count(fd1) == 1

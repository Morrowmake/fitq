# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-GPU chunk store, dense/capture shard coordinators, and worker loop for ``fitq.convert.driver``."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
import dataclasses
import gc
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import torch

from fitq.convert import clean_dead_shares as _cds
from fitq.convert.capture import ExpertRecorder, HessianHooks, UpstreamTap, load_calls, spill_dir
from fitq.convert.capture_accel import (
    AffinityThreadPlan,
    DriverLayerPrefetcher,
    apply_affinity_worker_threads,
    can_superbatch_offloaded_capture,
    compute_trimmed_seq_len,
    ensure_superbatch_proxy,
    get_affinity_cpu_count,
    infer_local_worker_ranks,
    pad_trimmed_output,
    plan_affinity_worker_threads,
    run_offloaded_capture_superbatch,
)
from fitq.convert.cli_args import _mtp_ctx, resolve_long_bs
from fitq.convert.dense_io import (
    cleanup_dense_shard_blob_dir,
    estimate_layer_raw_bytes,
    load_dense_shard_blobs,
    write_dense_shard_blobs,
)
from fitq.convert.elastic_sched import (
    read_elastic_state,
    resolve_worker_role,
    worker_should_prefer_capture,
    worker_should_yield_for_capture,
)
from fitq.convert.dense_row_shard import validate_loaded_dense_part
from fitq.convert.moe_pipe import AsyncPartSaver
from fitq.convert.enc import pmvit
from fitq.convert.layer import (
    assemble_dense_tasks,
    plan_dense_tasks,
    plan_expert_tap_chunks,
    round_dense,
    round_experts,
    shared_down_hout_from_dense,
)
from fitq.convert.runner import available_host_ram_bytes, free_cuda_mem, release_pinned_host_cache
from fitq.convert.runtime import capshard, prof
from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info
from fitq.convert.runtime.streamio import stream_reader, stream_valid_seq_lens, stream_writer
from fitq.convert.runtime.workers import (
    WORKER_EXIT_PHASES,
    RunPhase,
    TaskStatus,
    claim_file,
    claim_owner,
    claims_lock,
    is_claimable,
    live_workers,
    load_dense_task,
    pid_alive,
    save_part,
    task_status,
)
from fitq.convert.sources import InputError


def _part_saver_is_inflight(saver: AsyncPartSaver | None, part_dir: Path, key: str) -> bool:
    """True when ``(part_dir, key)`` is currently queued in ``saver`` (avoids redundant re-claims)."""
    if saver is None:
        return False
    inf = getattr(saver, "_inflight", None)
    if inf is None:
        return False
    return (part_dir, key) in inf[1]


def _part_saver_poll_error(saver: AsyncPartSaver | None) -> None:
    """Non-blocking error propagation when an async part save future has completed."""
    if saver is None:
        return
    inf = getattr(saver, "_inflight", None)
    if inf is not None and inf[0].done():
        saver.flush()


class Pending(Exception):
    """Expert chunks of a layer are still with card workers (the lead goes on with the next layer)."""


def _est_part_obj_bytes(obj) -> int:
    if not isinstance(obj, dict):
        return 0
    if isinstance(obj.get("multi_outputs"), list):
        return sum(_est_part_obj_bytes(sub) for sub in obj["multi_outputs"])
    total = 0
    for rec in obj.get("records") or ():
        if hasattr(rec, "est_bytes") and hasattr(rec, "materialize"):
            total += int(rec.est_bytes)
            continue
        total += sum(int(t.nbytes) for t in getattr(rec, "parts", {}).values())
        for attr in ("states", "u8", "u6", "s_row", "neg", "out_neg", "tensor", "data", "scale"):
            t = getattr(rec, attr, None)
            if isinstance(t, torch.Tensor):
                total += int(t.numel()) * int(t.element_size())
    return total


class ChunkStore:
    """Resumable per-step part store (``<work>/layers/<name>.parts/<key>.pt`` + encoder counts)."""

    def __init__(
        self, name: str, *, work: Path, budget_min: float | None = None,
        t0: float = 0.0, log: Callable[[str], None] = print, on_active: Callable[[], None] | None = None,
        part_saver: AsyncPartSaver | None = None, expert_names=None,
    ):
        self.expert_names = expert_names
        self.dir = work / "layers" / f"{name}.parts"
        self.dir.mkdir(exist_ok=True)
        self.budget_min, self.t0, self.log, self._on_active = budget_min, t0, log, on_active
        self._part_saver = part_saver
        self.secs: list[float] = []
        self.t, self.c0 = time.time(), None

    def flush(self) -> None:
        if self._part_saver is not None:
            self._part_saver.flush()

    def is_open(self, tag: str, keys: list[str]) -> bool:
        """Fast check whether ``tag`` still has unsaved parts and a claimable lock."""
        if all(
            (self.dir / f"{k}.pt").exists()
            or _part_saver_is_inflight(self._part_saver, self.dir, k)
            for k in keys
        ):
            return False
        return is_claimable(self.dir / f"{tag}.claim", [self.dir / f"{k}.pt" for k in keys])

    def load(self, key: str):
        if self._part_saver is not None:
            self._part_saver.flush_key(self.dir, key)
        p = self.dir / f"{key}.pt"
        from fitq.format.writer import load_layer_part
        return load_layer_part(p, self.expert_names) if p.exists() else None

    def before(self) -> None:
        if self.budget_min and self.secs and (time.time() - self.t0 + max(self.secs)) / 60 > self.budget_min:
            self.flush()
            self.log(f"budget: stopping inside a step before its part {len(self.secs) + 1} of this run (parts saved, rerun to resume)")
            sys.exit(3)
        self.t = time.time()
        self.c0 = dict(pmvit.COUNTS)

    def _write_part(self, key: str, obj, enc: dict) -> None:
        if isinstance(obj, dict) and isinstance(obj.get("multi_outputs"), list):
            from fitq.format.expert_pack_async import materialize_part_records
            new_subs = []
            changed = False
            for sub in obj["multi_outputs"]:
                if isinstance(sub, dict) and isinstance(sub.get("records"), list) and any(hasattr(r, "materialize") for r in sub["records"]):
                    new_subs.append(dict(sub, records=materialize_part_records(sub["records"])))
                    changed = True
                else:
                    new_subs.append(sub)
            if changed:
                obj = dict(obj, multi_outputs=new_subs)
        elif isinstance(obj, dict) and isinstance(obj.get("records"), list):
            if any(hasattr(r, "materialize") for r in obj["records"]):
                from fitq.format.expert_pack_async import materialize_part_records
                obj = dict(obj, records=materialize_part_records(obj["records"]))
        atomic_write_json(self.dir / f"{key}.enc.json", enc)
        got = save_part(self.dir / f"{key}.pt", obj)
        if got == "conflict":
            self.log(f"  WARNING {self.dir.name}/{key}: saved first by another process with different bytes; the first "
                     f"copy stays ({key}.pt.conflict.json)")
        elif got == "same":
            self.log(f"  {self.dir.name}/{key}: saved first by another process, same bytes (this copy dropped)")

    def save(self, key: str, obj) -> None:
        c0 = self.c0 if self.c0 is not None else dict(pmvit.COUNTS)
        enc = {k: pmvit.COUNTS[k] - c0[k] for k in pmvit.COUNTS}
        self.secs.append(time.time() - self.t)
        self.c0 = None
        if self._part_saver is not None:
            self._part_saver.submit(
                lambda _k=key, _o=obj, _e=enc: self._write_part(_k, _o, _e),
                {(self.dir, key)},
                est_bytes=_est_part_obj_bytes(obj),
            )
        else:
            self._write_part(key, obj, enc)
        if self._on_active is not None:
            self._on_active()

    def record_enc(self, key: str) -> None:
        """Record encoder counts for a part committed directly to ``L###.pt`` without an intermediate ``.pt`` write."""
        c0 = self.c0 if self.c0 is not None else dict(pmvit.COUNTS)
        enc = {k: pmvit.COUNTS[k] - c0[k] for k in pmvit.COUNTS}
        atomic_write_json(self.dir / f"{key}.enc.json", enc)
        self.secs.append(time.time() - self.t)
        self.c0 = None
        if self._on_active is not None:
            self._on_active()

    def save_batch(self, items: list[tuple[str, object]]) -> None:
        """Save multiple sub-chunks rounded in one merged batch, attributing encoder counts once."""
        if not items:
            return
        c0 = self.c0 if self.c0 is not None else dict(pmvit.COUNTS)
        tot_enc = {k: pmvit.COUNTS[k] - c0[k] for k in pmvit.COUNTS}
        zero_enc = {k: 0 for k in pmvit.COUNTS}
        per_sec = (time.time() - self.t) / len(items)
        self.secs.extend([per_sec] * len(items))
        self.c0 = None
        batch_payload = [(key, obj, tot_enc if idx == 0 else zero_enc) for idx, (key, obj) in enumerate(items)]
        if self._part_saver is not None:
            est_b = sum(_est_part_obj_bytes(obj) for _, obj, _ in batch_payload)
            keys_set = {(self.dir, key) for key, _, _ in batch_payload}

            def _write_all(_bp=batch_payload) -> None:
                for key, obj, enc in _bp:
                    self._write_part(key, obj, enc)

            self._part_saver.submit(_write_all, keys_set, est_bytes=est_b)
        else:
            for key, obj, enc in batch_payload:
                self._write_part(key, obj, enc)
        if self._on_active is not None:
            self._on_active()


class SharedChunkStore(ChunkStore):
    """Multi-GPU ``ChunkStore`` coordinating claims across lead and ``--worker`` processes."""

    def __init__(self, name: str, lead: bool, defer: bool = False, **kwargs):
        super().__init__(name, **kwargs)
        self.lead, self.defer = lead, defer
        self.gate = None
        self._poll_backoff = 0.02

    def is_open(self, tag: str, keys: list[str]) -> bool:
        """Fast check whether ``tag`` still has unsaved parts and a claimable lock."""
        if all(
            (self.dir / f"{k}.pt").exists()
            or _part_saver_is_inflight(self._part_saver, self.dir, k)
            for k in keys
        ):
            return False
        return is_claimable(self.dir / f"{tag}.claim", [self.dir / f"{k}.pt" for k in keys])

    def load(self, key: str):
        if self._part_saver is not None:
            self._part_saver.flush_key(self.dir, key)
        if self.lead:
            return super().load(key)
        return {"records": [], "stats": {}, "orig": {}} if (self.dir / f"{key}.pt").exists() else None

    def _owner(self, p: Path):
        return claim_owner(p)

    def claim(self, tag: str) -> bool:
        if self.gate is not None and not self.gate():
            return False
        got = claim_file(self.dir / f"{tag}.claim")
        if got and self._on_active is not None:
            self._on_active()
        return got

    def release_claim(self, tag: str) -> bool:
        """Atomically release a claim held by this process so sibling GPUs can pick up unfinished sub-chunks."""
        p = self.dir / f"{tag}.claim"
        try:
            with claims_lock(self.dir):
                if p.exists() and claim_owner(p) == "me":
                    p.unlink(missing_ok=True)
                    return True
                return False
        except FileNotFoundError:
            return False

    def poll(self, tag: str, keys: list) -> tuple[str, list | None]:
        if not self.lead:
            return ("done", [])
        st_t = task_status(self.dir / f"{tag}.claim", [self.dir / f"{k}.pt" for k in keys])
        if st_t == TaskStatus.DONE:
            self._poll_backoff = 0.02
            return ("done", [super(SharedChunkStore, self).load(k) for k in keys])
        if st_t in (TaskStatus.OPEN, TaskStatus.CLAIMED_SELF, TaskStatus.STALE) and self.claim(tag):
            self._poll_backoff = 0.02
            self.log(f"  {self.dir.name}: chunk {tag} taken over (its card worker stopped)")
            return ("taken_over", None)
        return ("pending", None)

    def wait_tick(self, tag: str, keys: list, poll_sec: float | None = None, block: bool = False) -> None:
        if not self.lead:
            return
        if self.defer and not block:
            raise Pending(self.dir.name)
        if self.budget_min and (time.time() - self.t0) / 60 > self.budget_min:
            self.log("budget: stopping while waiting for card workers (parts saved, rerun to resume)")
            sys.exit(3)
        if poll_sec is None:
            sec = self._poll_backoff
            self._poll_backoff = min(0.25, self._poll_backoff * 2.0)
        else:
            sec = poll_sec
        time.sleep(sec)

    def wait(self, tag: str, keys: list, poll_sec: float | None = None, block: bool = False):
        if not self.lead:
            return []
        self._poll_backoff = 0.02
        while True:
            status, got = self.poll(tag, keys)
            if status == "done":
                return got
            if status == "taken_over":
                return None
            self.wait_tick(tag, keys, poll_sec=poll_sec, block=block)


def enc_total(work: Path, name: str, log: Callable[[str], None] = print) -> dict:
    """Sum encoder counts across saved parts ``<name>.parts/*.enc.json`` -> ``layers/<name>.enc.json``."""
    d = work / "layers" / f"{name}.parts"
    cached = work / "layers" / f"{name}.enc.json"
    pts = sorted(d.glob("*.pt")) if d.exists() else []
    encs = sorted(d.glob("*.enc.json")) if (d.exists() and not pts) else []
    if not pts and not encs and cached.is_file():
        return json.loads(cached.read_text())
    tot = {k: 0 for k in pmvit.COUNTS} | {"parts_uncounted": 0}
    if pts:
        for p in pts:
            j = p.with_name(p.name[:-3] + ".enc.json")
            if j.exists():
                for k, v in json.loads(j.read_text()).items():
                    tot[k] = tot.get(k, 0) + v
            else:
                tot["parts_uncounted"] += 1
    else:
        for j in encs:
            for k, v in json.loads(j.read_text()).items():
                tot[k] = tot.get(k, 0) + v
    atomic_write_json(cached, tot)
    frac = tot["trunc_reruns"] / tot["seqs"] if tot["seqs"] else 0.0
    log(f"{name}: encoder {tot['seqs']} sequences, {tot['trunc_reruns']} truncation re-runs ({100 * frac:.4f} %)"
        + (f", {tot['parts_uncounted']} parts uncounted" if tot["parts_uncounted"] else ""))
    return tot


def save_calls_file(calls, cp: Path, capture_spill: bool) -> int:
    """Atomically persist recorded expert calls (spilled index or in-memory torch object) and return byte size."""
    cp.parent.mkdir(parents=True, exist_ok=True)
    _ps = prof.start("capture.save_calls")
    try:
        if capture_spill:
            calls.write_index(cp)
            return sum(s["bytes"] for s in calls.shards)
        atomic_torch_save(calls, cp)
        return cp.stat().st_size
    finally:
        prof.stop(_ps)


from fitq.convert.driver_dense_shards import (  # noqa: F401 (re-exported for driver & tests)
    _copy_task_meta,
    _load_or_build_dense_plan,
    _task_row_slices,
    dense_stage_sharded,
    dense_stage_sharded_multi,
    drain_dense_shards_block,
    load_dense_shard_inputs,
    post_dense_shards,
)


class CaptureShardCoordinator:
    """Multi-GPU ``--capture-shards K > 1`` coordinator for forward capture and ``comp_advance`` slices."""

    sidecar_store = None

    def __init__(
        self, *, a, arch, dev: str, work: Path, tdir: Path, capd: Path, sig: str, todo: set[int],
        streams: dict, emb_q: dict, up_on: bool, t0: float, log: Callable[[str], None],
        worker_active: Callable[[], None], comp_input: Callable, comp_advance_rows: Callable,
        apply_layer_dense_records: Callable, upstream_report: Callable, resolve_cover_stop_at: Callable,
        need_mtp_stream: bool = True, last_pool_layer: int | None = None, sidecar_store=None,
    ):
        self.a, self.arch, self.dev = a, arch, dev
        self.work, self.capd, self.sig, self.todo = work, capd, sig, todo
        self.streams, self.emb_q, self.up_on = streams, emb_q, up_on
        self.sidecar_store = sidecar_store
        self.t0, self.log, self.worker_active = t0, log, worker_active
        self.comp_input, self.comp_advance_rows = comp_input, comp_advance_rows
        self.apply_layer_dense_records, self.upstream_report = apply_layer_dense_records, upstream_report
        self.resolve_cover_stop_at = resolve_cover_stop_at
        self.need_mtp_stream = bool(need_mtp_stream)
        self.last_pool_layer = last_pool_layer if last_pool_layer is not None else (max(todo) if todo else None)
        self._last_pool_pruned_layer: int | None = None
        self.enabled, self.shard_root = a.capture_shards > 1, tdir / "capshard"
        self._active_accum_dirs: set[Path] = set()
        self.last_stream_receipts: dict | None = None
        self.last_sidecar_receipts: dict | None = None
        self.last_capture_slice_secs: dict[int | str, float] = {}

    @staticmethod
    def _drop_accum_dir(d: Path) -> None:
        capshard.cleanup_accum(d)
        shutil.rmtree(d, ignore_errors=True)

    def cleanup_active_accums(self) -> None:
        for ad in list(self._active_accum_dirs):
            self._drop_accum_dir(ad)
            self._active_accum_dirs.discard(ad)

    def card_lock(self):
        if not self.dev.startswith("cuda"):
            return contextlib.nullcontext()
        import fcntl
        self.shard_root.mkdir(parents=True, exist_ok=True)
        f = open(self.shard_root / f"card.{torch.cuda.get_device_properties(torch.device(self.dev)).uuid}.lock", "a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            return None
        return f

    def _take_shard_slice(self, d: Path, k: int, done_fn: Callable[[Path, int], Path], run: Callable[[int], None],
                          plan: dict | None = None) -> bool:
        if not d.is_dir() or (plan is not None and capshard.read_plan(d) != plan):
            return False
        if plan is not None and plan.get("format") == capshard.FORMAT and capshard.read_accum_state(d) != capshard.AccumState.ACTIVE:
            return False
        open_ = [j for j in range(k) if is_claimable(d / f"s{j:03d}.claim", done_fn(d, j))]
        if not open_:
            return False
        lk = self.card_lock()
        if lk is None:
            return False
        with lk:
            for j in open_:
                if not d.is_dir() or (plan is not None and capshard.read_plan(d) != plan):
                    return False
                if plan is not None and plan.get("format") == capshard.FORMAT and capshard.read_accum_state(d) != capshard.AccumState.ACTIVE:
                    return False
                if (claim_file(d / f"s{j:03d}.claim") and not done_fn(d, j).exists()
                        and (plan is None or capshard.read_plan(d) == plan)):
                    self.worker_active()
                    run(j)
                    return True
        return False

    def prune_spill(self, l: int, used: set) -> None:
        capshard.prune_spill(self.capd, f"L{l:03d}", used, pid_alive)

    @torch.no_grad()
    def capture_slice(self, l: int, layer, ex, plan: dict, j: int, who: str) -> None:
        from fitq.convert.runtime import carry
        from fitq.convert.runtime.sidecar import stream_seq_lens_for_io
        use_sidecar = self.sidecar_store is not None
        expected = (
            carry.SIDECAR_VERSION
            if use_sidecar
            else (carry.VERSION if hasattr(self.streams["base"], "carry") else None)
        )
        if plan.get("carry_storage") != expected:
            raise InputError("capture plan and stream history layout differ")
        app_s = plan.get("app")
        ai_s = int(app_s) if app_s is not None else l
        app_kw_s = {"app": int(app_s)} if app_s is not None else {}
        t0, d, par, bs = time.time(), capshard.layer_dir(self.shard_root, l, app_s), plan["parity"], plan["calib_bs"]
        if ai_s > 0 and self.emb_q:
            self.emb_q.clear()
        hooks = HessianHooks(layer) if plan["stats"] else None
        with_up = bool(plan.get("up") and hooks is not None)
        utap: dict = {}
        sp = spill_dir(self.capd, f"L{l:03d}") if plan["spill"] and ex is not None else None
        plan_ad_cap = int(plan.get("ad_cap") or 0)
        slice_ad_cap = ((plan_ad_cap + int(plan["k"]) - 1) // int(plan["k"])) if plan_ad_cap > 0 else 0
        restore_sb_proxy = ensure_superbatch_proxy(ex) if ex is not None else (lambda: None)
        recd = ExpertRecorder(ex, inputs=plan["inputs"], spill=sp, ad_cap=slice_ad_cap) if ex is not None else None
        receipts = {}
        sidecar_receipts: dict[str, dict] = {}
        trimmed_receipts: set[str] = set()
        clog = capshard.CallLog(recd, d, plan, j)
        _ps = prof.start("capture.slice")
        stream_order = ("base", "long", "pool") if "long" in plan else ("base", "pool")
        slice_ids = [self.streams[nm].ids[plan[nm][j][0]:plan[nm][j][1]]
                     for nm in stream_order if nm in self.streams and plan[nm][j][0] < plan[nm][j][1]]
        def _release_slice_resources() -> None:
            if recd is not None:
                if hasattr(recd.calls, "flush"):
                    recd.calls.flush(raise_on_error=False)
                if getattr(recd, "_online", None) is not None:
                    recd._online.release_gpu()
                    recd._online = None
                recd._on_stop_at_cb = None
            if sp is not None:
                from fitq.convert.expert_tap_fast import cleanup_etap_shm_loc

                cleanup_etap_shm_loc(sp)
                shutil.rmtree(sp, ignore_errors=True)

        def _handle_corrupt(exc: Exception) -> bool:
            """Flag corrupt (if `d` still holds `plan`) before releasing GPU accumulators and spill.

            Returns True if the caller (lead) should re-raise; False if the slice should be dropped cleanly.
            """
            same_plan = capshard.read_plan(d) == plan
            if same_plan:
                capshard.mark_accum_corrupt(d, str(exc))
            _release_slice_resources()
            if same_plan:
                self.log(f"{who}: L{l:03d} capture slice {j}: shared accumulator corrupted ({exc}); flagging reset")
                return who == "lead"
            self.log(f"{who}: L{l:03d} capture slice {j}: plan changed during capture ({exc}); dropped")
            return False

        try:
            base_counts_j: torch.Tensor | None = None
            xslice_cache: dict = {}
            pool_early_stopped = False
            with self.arch.ple_cache([l], *slice_ids):
                for name in stream_order:
                    r0, r1 = plan[name][j]
                    if name == "long":
                        if "t" in utap:
                            utap["t"].remove()
                    elif name == "pool":
                        if "t" in utap:
                            utap["t"].remove()
                        if hooks is not None:
                            hooks.remove()
                        if recd is not None:
                            base_counts_j = recd.counts.clone()
                            capshard.save_slice_counts(capshard.base_counts_path(d, j), base_counts_j, plan=plan)
                            recd.stop_at = plan["stop_at"]
                    if r0 == r1:
                        if name == "pool" and recd is not None and base_counts_j is not None:
                            capshard.save_slice_counts(
                                capshard.pool_counts_path(d, j),
                                torch.zeros_like(base_counts_j),
                                early_stopped=False,
                            )
                        continue
                    st_s = self.streams[name]
                    bs_s = int(plan["long_bs"]) if name == "long" else bs
                    up_this = with_up and name == "base"
                    clog_part = "base" if name in ("base", "long") else "pool"
                    seq_full = int(st_s.ids.shape[1])
                    has_carry_s = (
                        ai_s in getattr(st_s, "carry", {})
                        or (ai_s + 1) in getattr(st_s, "carry", {})
                    )
                    sl_s = None if has_carry_s else (stream_seq_lens_for_io(st_s) if use_sidecar else stream_valid_seq_lens(st_s))
                    use_sb = bool(
                        can_superbatch_offloaded_capture(ex, recd=recd, with_up=up_this, device=self.dev)
                        and (r1 - r0) > bs_s
                    )
                    sb_max_m = 4 if name == "pool" else 8
                    src = stream_reader(st_s, par, bs_s, self.dev, rows=(r0, r1), generation=ai_s,
                                        compact_io=not up_this,
                                        reclaim_consumed=bool(plan.get("reclaim_input")),
                                        seq_lens=sl_s) if ai_s > 0 else None
                    csrc = (stream_reader(self.streams["comp"], par, bs_s, self.dev, rows=(r0, r1), drop=False)
                            if (up_this and ai_s > 0) else None)
                    def _embed_s(ids_in: torch.Tensor) -> torch.Tensor:
                        return self.arch.sidecar_embed(ids_in, seq_full) if use_sidecar else self.arch.embed(ids_in)

                    with (stream_writer(st_s, 1 - par, bs_s, self.dev, rows=(r0, r1), generation=ai_s+1,
                                        compact_io=True, seq_lens=sl_s) as out,
                          (self.sidecar_store.open_step(
                              name, ai_s, bs_s, self.dev, rows=(r0, r1), seq_lens=sl_s,
                              skip_writers=bool(name == "pool" and plan.get("last_pool_layer")),
                          ) if use_sidecar else contextlib.nullcontext()) as step_io,
                          (src or contextlib.nullcontext()), (csrc or contextlib.nullcontext())):
                        it = iter(src) if src is not None else None
                        cit = iter(csrc) if csrc is not None else None

                        def _check_pool_stop() -> bool:
                            nonlocal pool_early_stopped
                            if name == "pool" and recd is not None and recd.on and base_counts_j is not None:
                                own_pool = recd.counts - base_counts_j
                                if capshard.cross_slice_pool_met(
                                    d, int(plan["k"]), j, base_counts_j, own_pool, plan["stop_at"],
                                    cache=xslice_cache,
                                    wait_for_siblings=bool(plan.get("last_pool_layer")),
                                ):
                                    recd.on = False
                                    pool_early_stopped = True
                                    if plan.get("last_pool_layer"):
                                        return True
                            elif name == "pool" and pool_early_stopped and plan.get("last_pool_layer"):
                                return True
                            return False

                        def _run_one_batch(i_b: int, rows_b: slice, x_b, hx_b, vm_raw) -> None:
                            s_eff = compute_trimmed_seq_len(vm_raw, seq_full)
                            ids_b = st_s.ids[rows_b]
                            if s_eff < seq_full:
                                ids_in = ids_b[:, :s_eff].contiguous()
                                vm_in = vm_raw[:, :s_eff].contiguous() if vm_raw is not None else None
                                if x_b is None:
                                    x_in = _embed_s(ids_in)
                                elif int(x_b.shape[1]) == s_eff:
                                    x_in = x_b
                                else:
                                    x_in = x_b[:, :s_eff].contiguous()
                            else:
                                ids_in = ids_b
                                vm_in = vm_raw
                                x_in = x_b if x_b is not None else _embed_s(ids_in)
                            sc_in = step_io.next_inputs(s_eff) if step_io is not None else None
                            sc_out: dict[str, torch.Tensor] | None = {} if (step_io is not None and step_io.has_writers) else None
                            if hooks is not None:
                                hooks.valid_mask = vm_in
                                hooks.reset_call()
                            if recd is not None:
                                recd.valid_mask = vm_in
                            clog.before()
                            tap = utap.get("t")
                            if up_this and tap is not None:
                                tap.valid_mask = vm_in
                                tap.first()
                            sc_cm = self.arch.bind_sidecar(sc_in, sc_out, seq_full, valid_mask=vm_in) if use_sidecar else contextlib.nullcontext()
                            with sc_cm:
                                y_eff = self.arch.run_layer(layer, l, x_in, ids_in, **app_kw_s)
                            if up_this:
                                fwd = lambda h: self.arch.run_layer(layer, l, h, ids_in, **app_kw_s)  # noqa: E731
                                xt_raw = next(cit)[2] if cit is not None else self.comp_input(l, par, rows_b)
                                xt = xt_raw[:, :s_eff].contiguous() if s_eff < seq_full else xt_raw
                                hooks.on = False
                                if recd is not None:
                                    recd.on = False
                                try:
                                    if tap is None:
                                        tap = utap["t"] = UpstreamTap(layer, dict(hooks.leader), force_fp64=hooks._force_fp64)
                                        tap.valid_mask = vm_in
                                        x0_up = self.arch.embed(ids_in) if l == 0 else (
                                            hx_b.to(self.dev) if (s_eff < seq_full and int(hx_b.shape[1]) == s_eff)
                                            else (hx_b[:, :s_eff].contiguous().to(self.dev) if s_eff < seq_full else hx_b.to(self.dev))
                                        )
                                        tap.pair(fwd, x0_up, xt)
                                    else:
                                        tap.valid_mask = vm_in
                                        tap.second(fwd, xt)
                                finally:
                                    hooks.on = True
                                    if recd is not None:
                                        recd.on = True
                            clog.after(clog_part)
                            if step_io is not None and sc_out is not None:
                                step_io.put_outputs(i_b, sc_out)
                            out.put(i_b, y_eff if out.seq_lens is not None else pad_trimmed_output(y_eff, seq_full))

                        if use_sb:
                            sb_buf: list[dict] = []
                            sb_bytes = 0
                            sb_cap_bytes = 2 << 30
                            stopped_early = False

                            def _flush_sb() -> None:
                                nonlocal use_sb, sb_bytes
                                if not sb_buf:
                                    return
                                ran = False
                                if len(sb_buf) >= 2:
                                    ran = run_offloaded_capture_superbatch(
                                        arch=self.arch, layer=layer, l=l, ex=ex, batches=sb_buf, dev=self.dev,
                                        hooks=hooks, recd=recd, app_kw=app_kw_s,
                                        should_stop_fn=_check_pool_stop,
                                        before_replay_fn=lambda _it: clog.before(),
                                        after_replay_fn=lambda it, y_full: (
                                            clog.after(clog_part),
                                            out.put(it["i"], y_full),
                                        ),
                                    )
                                if not ran:
                                    use_sb = False
                                    for item in sb_buf:
                                        if _check_pool_stop():
                                            break
                                        x_dev = item["x"].to(self.dev) if item["x"].device != torch.device(self.dev) else item["x"]
                                        if hooks is not None:
                                            hooks.valid_mask = item["vm"]
                                            hooks.reset_call()
                                        if recd is not None:
                                            recd.valid_mask = item["vm"]
                                        clog.before()
                                        sc_out_f: dict[str, torch.Tensor] | None = {} if (step_io is not None and step_io.has_writers) else None
                                        sc_cm_f = (
                                            self.arch.bind_sidecar(
                                                {k: v.to(self.dev) for k, v in (item.get("sc_in") or {}).items()},
                                                sc_out_f,
                                                seq_full,
                                                valid_mask=item["vm"],
                                            )
                                            if use_sidecar
                                            else contextlib.nullcontext()
                                        )
                                        with sc_cm_f:
                                            y_e = self.arch.run_layer(layer, l, x_dev, item["ids"], **app_kw_s)
                                        clog.after(clog_part)
                                        if step_io is not None and sc_out_f is not None:
                                            step_io.put_outputs(item["i"], sc_out_f)
                                        out.put(item["i"], y_e if out.seq_lens is not None else pad_trimmed_output(y_e, item["s_full"]))
                                sb_buf.clear()
                                sb_bytes = 0

                            for i in range(r0, r1, bs_s):
                                if _check_pool_stop():
                                    stopped_early = True
                                    break
                                rows = slice(i, min(r1, i + bs_s))
                                vm_b = st_s.valid_mask[rows] if getattr(st_s, "valid_mask", None) is not None else None
                                x_raw, hx_raw = (next(it)[2:] if it is not None else (None, None))
                                if not use_sb:
                                    _run_one_batch(i, rows, x_raw, hx_raw, vm_b)
                                    continue
                                s_eff = compute_trimmed_seq_len(vm_b, seq_full)
                                ids_in = st_s.ids[rows][:, :s_eff].contiguous() if s_eff < seq_full else st_s.ids[rows]
                                vm_in = (vm_b[:, :s_eff].contiguous() if (vm_b is not None and s_eff < seq_full) else vm_b)
                                x_cpu = (
                                    (x_raw.detach().cpu() if int(x_raw.shape[1]) == s_eff else (x_raw[:, :s_eff].contiguous().cpu() if s_eff < seq_full else x_raw.detach().cpu()))
                                    if x_raw is not None
                                    else _embed_s(ids_in).detach().cpu()
                                )
                                item_d = {
                                    "i": i, "x": x_cpu, "ids": ids_in, "vm": vm_in, "s_full": seq_full, "s_eff": s_eff,
                                    "keep_trimmed": out.seq_lens is not None,
                                }
                                if use_sidecar and step_io is not None:
                                    sc_in_b = {k: v.detach().cpu() for k, v in step_io.next_inputs(s_eff).items()}
                                    item_d["sc_in"] = sc_in_b
                                    item_d["sc_seq_len"] = seq_full
                                    item_d["sc_want_out"] = step_io.has_writers
                                    item_d["on_sc_out"] = step_io.put_outputs
                                    sb_bytes += sum(int(v.numel()) * int(v.element_size()) for v in sc_in_b.values())
                                sb_buf.append(item_d)
                                sb_bytes += int(x_cpu.numel()) * int(x_cpu.element_size())
                                if len(sb_buf) >= sb_max_m or sb_bytes >= sb_cap_bytes:
                                    _flush_sb()
                            if not stopped_early:
                                _flush_sb()
                        else:
                            for i in range(r0, r1, bs_s):
                                if _check_pool_stop():
                                    break
                                rows = slice(i, min(r1, i + bs_s))
                                vm_b = st_s.valid_mask[rows] if getattr(st_s, "valid_mask", None) is not None else None
                                x_raw, hx_raw = (next(it)[2:] if it is not None else (None, None))
                                _run_one_batch(i, rows, x_raw, hx_raw, vm_b)
                    if out.digest is not None:
                        receipts[name] = (out.end_row, out.digest.hexdigest())
                        if out.seq_lens is not None:
                            trimmed_receipts.add(name)
                    if step_io is not None and step_io.written_receipts:
                        sidecar_receipts[name] = dict(step_io.written_receipts)
                    if name == "pool" and recd is not None and base_counts_j is not None:
                        capshard.save_slice_counts(
                            capshard.pool_counts_path(d, j),
                            recd.counts - base_counts_j,
                            early_stopped=pool_early_stopped,
                        )
        except capshard.AccumCorruptError as e:
            if _handle_corrupt(e):
                raise
            return
        finally:
            if "t" in utap:
                utap["t"].remove()
            if hooks is not None:
                hooks.remove()
            if recd is not None:
                recd.remove()
                if sp is not None:
                    recd.calls.flush(raise_on_error=False)
            restore_sb_proxy()
            prof.stop(_ps)
        if sp is not None:
            recd.calls.flush()
        if capshard.read_plan(d) != plan:
            _release_slice_resources()
            self.log(f"{who}: L{l:03d} capture slice {j}: the plan changed meanwhile, dropped")
            return
        reduced = False
        if plan["stats"] and hooks is not None:
            try:
                reduced = capshard.reduce_slice_stats(d, plan, j, hooks, utap.get("t")) is not None
            except capshard.AccumCorruptError as e:
                if _handle_corrupt(e):
                    raise
                return
        if capshard.read_plan(d) != plan:
            _release_slice_resources()
            self.log(f"{who}: L{l:03d} capture slice {j}: the plan epoch changed during reduction, dropped")
            return
        try:
            part_obj = capshard.partial(plan, j, hooks, recd, clog, sp, reduced=reduced, by=who, receipts=receipts,
                                        host=platform.node(), pid=os.getpid(), sec=round(time.time() - t0, 1))
            if trimmed_receipts:
                part_obj["trimmed_receipts"] = sorted(trimmed_receipts)
            if sidecar_receipts:
                part_obj["sidecar_receipts"] = sidecar_receipts
            capshard.save_partial(d, j, part_obj)
        except capshard.AccumCorruptError as e:
            if _handle_corrupt(e):
                raise
            return
        except FileNotFoundError:
            if capshard.read_plan(d) != plan:
                _release_slice_resources()
                self.log(f"{who}: L{l:03d} capture slice {j}: the plan directory was removed during save, dropped")
                return
            raise
        self.log(f"{who}: L{l:03d} capture slice {j}/{plan['k']}: base rows {plan['base'][j]}, pool rows "
                 f"{plan['pool'][j]} ({len(clog.ntok['pool'])} of {clog.batches['pool']} pool calls recorded) in "
                 f"{time.time() - t0:.0f}s")

    def sharded_capture_slices_only(
        self,
        l: int,
        layer,
        ex,
        par: int,
        app: int | None = None,
        *,
        attempt: int = 0,
        idle_work_fn=None,
    ):
        """Run sharded forward capture slices for layer ``l`` until all ``k`` partials exist on disk.

        Returns ``(d, plan, stop_at, t0, t1, corrupt_err)`` so the caller can run ``merge_captured_slices``
        synchronously or offload the pure-CPU merge + task publishing to a background host thread.
        """
        t0, ai_cur = time.time(), (int(app) if app is not None else l)
        if attempt == 0:
            for p in self.shard_root.glob("L[0-9]*") if self.shard_root.exists() else ():
                p_ord = capshard._dir_ordinal(p.name)
                if p_ord is not None and p_ord != ai_cur:
                    capshard.cleanup_accum(p)
                    shutil.rmtree(p, ignore_errors=True)
        stop_at = (self.resolve_cover_stop_at(self.a.moe_cover_n, self.a.coverage, ex.gate_up_proj.shape[2])
                   if ex is not None and "pool" in self.streams else None)
        want_up = bool(self.up_on and l in self.todo
                       and not (self.work / "layers" / f"L{l:03d}.pt").exists())
        d = capshard.layer_dir(self.shard_root, l, app)
        self._active_accum_dirs.add(d)
        long_st = self.streams.get("long")
        n_long = long_st.N if long_st is not None else 0
        long_bs = resolve_long_bs(int(long_st.ids.shape[1]), self.a.calib_bs, device=self.dev) if long_st is not None else 1
        eff_last_pool = getattr(self, "last_pool_layer", None)
        if eff_last_pool is None and self.todo:
            eff_last_pool = max(self.todo)
        can_prune_pool = bool(app is None and not self.need_mtp_stream and not getattr(self.a, "record_to", None))
        last_pool_l = bool(can_prune_pool and eff_last_pool is not None and l >= int(eff_last_pool))
        skip_pool_l = bool(can_prune_pool and eff_last_pool is not None and l > int(eff_last_pool))
        self._last_pool_pruned_layer = int(l) if skip_pool_l else None
        n_pool_plan = 0 if skip_pool_l else (self.streams["pool"].N if "pool" in self.streams else 0)
        reclaim_in = bool(
            getattr(self.a, "low_disk", False) and not getattr(self.a, "keep_work", False)
            and not getattr(self.a, "record_to", None) and ai_cur > 0
        )
        plan = capshard.make_plan(l, par, self.a.capture_shards, self.a.calib_bs, self.streams["base"].N,
                                  n_pool_plan, l in self.todo,
                                  l in self.todo, bool(self.a.capture_spill and l in self.todo), stop_at,
                                  self.sig, up=want_up, app=app, epoch=attempt,
                                  n_long=n_long, long_bs=long_bs, last_pool_layer=last_pool_l,
                                  reclaim_input=reclaim_in,
                                  ad_cap=int(getattr(self.a, "ad_cap", 0) or 0))
        if self.sidecar_store is not None:
            from fitq.convert.runtime import carry
            plan["carry_storage"] = carry.SIDECAR_VERSION
        elif app is not None and hasattr(self.streams["base"], "carry"):
            from fitq.convert.runtime import carry
            plan["carry_storage"] = carry.VERSION
        if self.sidecar_store is not None and capshard.read_plan(d) != plan:
            self.sidecar_store.prepare_sharded_step(ai_cur, skip_pool=bool(plan.get("last_pool_layer")))
        kept = capshard.open_plan(d, plan)
        if kept and not capshard.outputs_intact(d, plan, self.streams, sidecar_store=self.sidecar_store):
            capshard.write_accum_state(d, capshard.AccumState.CORRUPT, reason="missing or altered stream rows")
            kept = capshard.open_plan(d, plan)
        if self.sidecar_store is not None:
            self.sidecar_store.prepare_sharded_step(ai_cur, skip_pool=bool(plan.get("last_pool_layer")))
        if self.a.record_to and l in self.todo:
            self.prune_spill(l, capshard.spill_dirs_used(d, plan) if kept else set())
        done0 = [j for j in range(plan["k"]) if capshard.part_path(d, j).exists()]
        if done0:
            self.log(f"layer {l}: capture slices {done0} kept from an earlier job (same plan)")
        def _capture_wait_ready() -> bool:
            return (
                all(capshard.part_path(d, j).exists() for j in range(plan["k"]))
                or capshard.read_accum_state(d) == capshard.AccumState.CORRUPT
            )

        def _can_run_idle_work() -> bool:
            if idle_work_fn is None:
                return False
            dev_t = torch.device(self.dev)
            if dev_t.type != "cuda" or not torch.cuda.is_available():
                return True
            try:
                from fitq.convert.runtime.compat import is_unified_memory_device
                free_b, _ = torch.cuda.mem_get_info(dev_t)
                cached_free_b = max(0, int(torch.cuda.memory_reserved(dev_t)) - int(torch.cuda.memory_allocated(dev_t)))
                avail_b = int(free_b) + cached_free_b
                layer_gpu_b = sum(
                    int(p.numel()) * int(p.element_size())
                    for p in layer.parameters()
                    if p.device.type == "cuda"
                )
                min_need = max(8 << 30, int(layer_gpu_b * 2.5))
                if avail_b < min_need:
                    return False
                if is_unified_memory_device(dev_t):
                    from fitq.convert.runner import available_host_ram_bytes
                    host_avail = available_host_ram_bytes(fallback=None)
                    if host_avail is not None and int(host_avail) < max(24 << 30, min_need):
                        return False
                return True
            except Exception:
                return False

        corrupt_err = None
        wait_sleep = 0.02
        while not all(capshard.part_path(d, j).exists() for j in range(plan["k"])):
            if capshard.read_accum_state(d) == capshard.AccumState.CORRUPT:
                corrupt_err = "lock-verified dirty matrix accumulator"
                break
            try:
                if self._take_shard_slice(d, plan["k"], capshard.part_path,
                                          lambda j: self.capture_slice(l, layer, ex, plan, j, "lead"), plan=plan):
                    wait_sleep = 0.02
                    continue
            except capshard.AccumCorruptError as e:
                corrupt_err = str(e)
                break
            if self.a.budget_min and (time.time() - self.t0) / 60 > self.a.budget_min:
                capshard.cleanup_accum(d)
                shutil.rmtree(d, ignore_errors=True)
                self._active_accum_dirs.discard(d)
                self.log("budget: stopping while waiting for capture slices (rerun to resume)")
                sys.exit(3)
            if _can_run_idle_work() and idle_work_fn(_capture_wait_ready):
                wait_sleep = 0.02
                continue
            time.sleep(wait_sleep)
            wait_sleep = min(0.10, wait_sleep * 1.5)
        return d, plan, stop_at, t0, time.time(), corrupt_err

    def merge_captured_slices(
        self,
        d: Path,
        plan: dict,
        l: int,
        ex_num_experts: int | None,
        stop_at: int | None,
        t0: float,
        t1: float,
        *,
        merge_dev: str | torch.device | None = None,
    ):
        """Merge completed capture partials (safe on a pure-CPU background thread when ``merge_dev='cpu'``)."""
        dev_m = self.dev if merge_dev is None else merge_dev
        _ps = prof.start("capture.merge")
        try:
            parts = capshard.load_partials(d, plan, None)
            recd = None
            if plan["stats"]:
                need_reduced = [
                    p for p in parts
                    if plan["base"][int(p["slice"])][1] > plan["base"][int(p["slice"])][0]
                    or (plan.get("long") and plan["long"][int(p["slice"])][1] > plan["long"][int(p["slice"])][0])
                ]
                if need_reduced and all(p.get("reduced") for p in need_reduced):
                    hres, recd = capshard.finalize_reduced(d, plan, dev_m, parts, ex_num_experts, self.capd, stop_at)
                elif any(p.get("reduced") for p in parts):
                    raise capshard.AccumCorruptError(f"layer {l}: mixed reduced and unreduced non-empty capture partials")
                else:
                    hsum = capshard.HessianSum()
                    for p in parts:
                        hsum.add(p)
                        p["H"] = None
                    hres = hsum.result(dev_m)
                    del hsum
                    capshard.cleanup_accum(d, include_etap=False)
            else:
                hres = None
                capshard.cleanup_accum(d, include_etap=False)
            if hres is not None and "up" in hres:
                self.upstream_report(l, hres["up"], hres)
            if ex_num_experts is not None:
                if recd is None:
                    recd = capshard.merge_routing(parts, int(ex_num_experts), stop_at)
                    calls = capshard.merge_calls(parts, recd.keep, self.capd, stop_at=stop_at)
                    recd.calls = calls if calls is not None else []
                    keep_dirs: set[Path] = set()
                    if getattr(recd.calls, "bin_path", None) is not None:
                        keep_dirs.add(Path(recd.calls.bin_path).parent)
                    if getattr(recd.calls, "shm_dir", None) is not None:
                        keep_dirs.add(Path(recd.calls.shm_dir))
                    capshard.cleanup_accum(d, keep_dirs=keep_dirs)
                self._active_accum_dirs.discard(d)
                freed = capshard.drop_unkept(parts, recd.keep, self.capd)
                if self.a.record_to and l in self.todo:
                    self.prune_spill(l, {p["calls"]["dir"] for p in parts if p["calls"] is not None and "dir" in p["calls"]})
                if self._last_pool_pruned_layer == int(l) and stop_at is not None and int(recd.counts.min()) < int(stop_at):
                    raise RuntimeError(
                        f"layer {l}: pool pass was pruned via base routing counts, but actual min expert count "
                        f"{int(recd.counts.min())} < stop_at={int(stop_at)} (stale/mismatched routing counts)"
                    )
                rec_pool = sum(len(p["pool_per_call"]) for p in parts)
                self.log(f"  layer {l}: pool calls taken {sum(recd.keep)} (serial rule) of {rec_pool} recorded by the slices "
                         f"of {sum(p['pool_calls'] for p in parts)}"
                         + (f"; {freed / 1e9:.2f} GB of surplus shards deleted" if freed else ""))
            else:
                capshard.cleanup_accum(d)
                self._active_accum_dirs.discard(d)
            by: dict[str, list[str]] = {}
            per_worker_sec: dict[int | str, float] = {}
            for p in parts:
                wkey: int | str = f"{p['host']}:{int(p.get('pid') or 0)}" if p.get("host") else int(p.get("pid") or 0)
                by.setdefault(f"{p['by']}:{p['pid']}", []).append(f"{p['slice']}:{p['sec']:.0f}s")
                per_worker_sec[wkey] = per_worker_sec.get(wkey, 0.0) + max(0.0, float(p.get("sec") or 0.0))
            self.last_capture_slice_secs = per_worker_sec
            self.log(f"layer {l}: captured in {self.a.capture_shards} slices in {t1 - t0:.0f}s, merged in {time.time() - t1:.1f}s "
                     f"({'; '.join(f'{k} {v}' for k, v in by.items())})")
            from fitq.convert.runtime.stream_budget import build_capshard_stream_receipts
            _step_out = int(plan.get("app", plan["layer"])) + 1
            self.last_stream_receipts = build_capshard_stream_receipts(
                _step_out, 1 - int(plan["parity"]), plan, parts, self.streams
            )
            self.last_sidecar_receipts = (
                self.sidecar_store.merge_sharded_receipts(_step_out - 1, plan, parts)
                if self.sidecar_store is not None
                else None
            )
            del parts
            return hres, recd
        finally:
            prof.stop(_ps)

    def sharded_capture(self, l: int, layer, ex, par: int, app: int | None = None, *, idle_work_fn=None):
        ex_e = int(ex.gate_up_proj.shape[0]) if ex is not None else None
        for attempt in range(2):
            d, plan, stop_at, t0, t1, corrupt_err = self.sharded_capture_slices_only(
                l, layer, ex, par, app=app, attempt=attempt, idle_work_fn=idle_work_fn,
            )
            if corrupt_err is not None:
                if attempt == 0 and not plan.get("reclaim_input"):
                    self.log(f"layer {l}: shared Gram accumulator corrupted ({corrupt_err}); resetting layer capture cleanly")
                    capshard.cleanup_accum(d)
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                raise RuntimeError(f"layer {l}: shared Gram accumulator corrupted ({corrupt_err}); aborting")
            try:
                return self.merge_captured_slices(d, plan, l, ex_e, stop_at, t0, t1)
            except capshard.AccumCorruptError as e:
                if attempt == 0 and not plan.get("reclaim_input"):
                    self.log(f"layer {l}: shared Gram accumulator error ({e}); resetting layer capture cleanly")
                    capshard.cleanup_accum(d)
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                raise

    @torch.no_grad()
    def comp_advance_slice(self, l: int, layer, cplan: dict, j: int, who: str) -> None:
        t0, cd = time.time(), capshard.comp_dir(self.shard_root, l)
        r0, r1 = cplan["rows"][j]
        _ps = prof.start("capture.comp_slice")
        try:
            self.comp_advance_rows(l, layer, cplan["parity"], (r0, r1))
        finally:
            prof.stop(_ps)
        if l == 0:
            self.emb_q.clear()
        if capshard.read_plan(cd) != cplan:
            return
        try:
            capshard.save_comp_done(cd, j, {"by": who, "host": platform.node(), "pid": os.getpid(),
                                            "slice": j, "sec": round(time.time() - t0, 1)})
        except FileNotFoundError:
            if capshard.read_plan(cd) != cplan:
                return
            raise
        self.log(f"{who}: L{l:03d} comp_advance slice {j}/{cplan['k']}: rows {[r0, r1]} in {time.time() - t0:.1f}s")

    def sharded_comp_advance(self, l: int, layer, par: int) -> None:
        t0 = time.time()
        cplan = capshard.make_comp_plan(l, par, self.a.capture_shards, self.a.calib_bs,
                                        self.streams["comp"].N, l in self.todo, self.sig)
        cd = capshard.comp_dir(self.shard_root, l)
        capshard.open_plan(cd, cplan)
        wait_sleep = 0.02
        while not all(capshard.comp_done_path(cd, j).exists() for j in range(cplan["k"])):
            if self._take_shard_slice(cd, cplan["k"], capshard.comp_done_path,
                                      lambda j: self.comp_advance_slice(l, layer, cplan, j, "lead"), plan=cplan):
                wait_sleep = 0.02
                continue
            if self.a.budget_min and (time.time() - self.t0) / 60 > self.a.budget_min:
                self.log("budget: stopping while waiting for comp_advance slices (rerun to resume)")
                sys.exit(3)
            time.sleep(wait_sleep)
            wait_sleep = min(0.10, wait_sleep * 1.5)
        self.log(f"layer {l}: comp_advance in {self.a.capture_shards} slices in {time.time() - t0:.1f}s")

    def has_open_capture(self) -> bool:
        """Fast check whether any capture or comp_advance slice is currently claimable by a worker."""
        if not self.enabled or not self.shard_root.exists():
            return False
        for d in sorted(self.shard_root.glob("L[0-9]*")):
            plan = capshard.read_plan(d)
            if plan is None or plan.get("sig") != self.sig:
                continue
            fmt = plan.get("format")
            if fmt == capshard.FORMAT and capshard.read_accum_state(d) != capshard.AccumState.ACTIVE:
                continue
            done_fn = (capshard.comp_done_path if fmt == capshard.COMP_FORMAT
                       else capshard.part_path if fmt == capshard.FORMAT else None)
            if done_fn is None:
                continue
            if any(is_claimable(d / f"s{j:03d}.claim", done_fn(d, j)) for j in range(int(plan["k"]))):
                return True
        return False

    def capture_work(self, clock, get_worker_layer: Callable[[int], object], clear_worker_layer: Callable[[], None],
                     who: str = "worker") -> bool:
        if not self.enabled or not self.shard_root.exists():
            return False
        for d in sorted(self.shard_root.glob("L[0-9]*")):
            plan = capshard.read_plan(d)
            if plan is None or plan.get("sig") != self.sig:
                continue
            fmt, l = plan.get("format"), int(plan["layer"])
            box: dict = {}
            if fmt == capshard.COMP_FORMAT:
                def run_c(j):
                    clear_worker_layer()
                    box["layer"] = self.arch.build_layer(l)
                    if plan.get("in_todo"):
                        self.apply_layer_dense_records(l, box["layer"])
                    with clock.phase("capture"):
                        self.comp_advance_slice(l, box["layer"], plan, j, who)
                got = self._take_shard_slice(d, plan["k"], capshard.comp_done_path, run_c, plan=plan)
            elif fmt == capshard.FORMAT:
                if capshard.read_accum_state(d) != capshard.AccumState.ACTIVE:
                    continue
                def run_s(j):
                    with self.arch.offload_phase_scope("capture"):
                        lyr = get_worker_layer(l) if self.a.worker else self.arch.build_layer(l)
                    if not self.a.worker:
                        box["layer"] = lyr
                    with clock.phase("capture"):
                        self.capture_slice(l, lyr, self.arch.experts(lyr), plan, j, who)
                got = self._take_shard_slice(d, plan["k"], capshard.part_path, run_s, plan=plan)
            else:
                continue
            if box:
                del box["layer"]
                free_cuda_mem(torch.device(self.dev), min_free_gib=16.0)
            if got:
                return True
        return False


_LIBC_MALLOC_TRIM = None


def _malloc_trim() -> None:
    """Ask glibc to return freed multi-GB CPU arenas to the OS (no-op off Linux)."""
    global _LIBC_MALLOC_TRIM
    if _LIBC_MALLOC_TRIM is False:
        return
    if _LIBC_MALLOC_TRIM is None:
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            fn = getattr(libc, "malloc_trim", None)
            _LIBC_MALLOC_TRIM = fn if fn is not None else False
        except Exception:
            _LIBC_MALLOC_TRIM = False
            return
    if _LIBC_MALLOC_TRIM:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


class WorkerCoordinator:
    """Owns worker layer caching, ``work_layer``, ``work_dense_shards``, and the ``--worker`` main loop."""

    def __init__(
        self, *, a, arch, st, ctx, hsrc, dev: str, work: Path, tdir: Path, capd: Path, sig: str,
        todo: set[int], last_app: int, ends_too: bool, mtp_choice, head_choice, clock, t0: float,
        log: Callable[[str], None], worker_active: Callable[[], None], shared_store_cls: Callable,
        dense_part_fn: Callable, cap_coord: CaptureShardCoordinator,
        lead_gate_fn: Callable[[], bool] | None = None,
        mtp_experts_choice=None,
        multi_plan=None,
    ):
        self.a, self.arch, self.st, self.ctx, self.hsrc = a, arch, st, ctx, hsrc
        self.dev, self.work, self.tdir, self.capd = dev, work, tdir, capd
        self.sig, self.todo, self.last_app, self.ends_too = sig, todo, last_app, ends_too
        self.mtp_choice, self.mtp_experts_choice, self.head_choice, self.clock = mtp_choice, mtp_experts_choice, head_choice, clock
        self.multi_plan = multi_plan
        self.t0, self.log, self.worker_active = t0, log, worker_active
        self.shared_store_cls, self.dense_part_fn = shared_store_cls, dense_part_fn
        self.cap_coord, self.lead_gate_fn = cap_coord, lead_gate_fn
        self._cache_lru: OrderedDict[int, object] = OrderedDict()
        self._layer_est_cache: dict[int, int] = {}
        self._prefetcher = (
            DriverLayerPrefetcher(arch, dev=dev, thread_prefix="fitq-w-prefetch")
            if (getattr(a, "worker", False) and getattr(a, "mode", "streamed") == "streamed")
            else None
        )
        self._part_saver = AsyncPartSaver(thread_prefix="fitq-w-partsave")

    def _should_use_dense_only_for_wide_hout(self, layer_idx: int, hd: dict | None) -> bool:
        """True when skipping GPU routed experts during dense rounding lets a wide 2D H_out stay on GPU instead of CPU."""
        if not isinstance(hd, dict) or not hd:
            return False
        dev_t = torch.device(self.dev)
        if dev_t.type != "cuda" or not torch.cuda.is_available():
            return False
        max_w = 0
        for v in hd.values():
            if isinstance(v, torch.Tensor) and v.ndim == 2 and int(v.shape[0]) == int(v.shape[1]):
                max_w = max(max_w, int(v.shape[0]))
        if max_w < 8192:
            return False
        try:
            _, total_b = _cap_mem_get_info(dev_t)
        except Exception:
            return False
        if int(total_b) <= (20 << 30):
            return False
        est_exp = int(self._est_layer_bytes(layer_idx))
        if est_exp <= 0:
            return False
        # Match runner.wide_fp64_to_host(dev, max_w, fp64_matrices=3) + Hoq already allocated on GPU (w*w*8)
        need_with_hoq = 4 * max_w * max_w * 8 + max_w * max_w * 4
        headroom_b = min(4 << 30, max(2 << 30, int(int(total_b) * 0.15)))
        req_b = need_with_hoq + headroom_b
        # Reserve ~4 GiB for dense weights + CUDA context; skip experts ONLY when skipping flips CPU -> GPU.
        dense_overhead = 4 << 30
        fits_without_experts = (int(total_b) - dense_overhead) >= req_b
        fits_with_experts = (int(total_b) - dense_overhead - est_exp) >= req_b
        return bool(fits_without_experts and not fits_with_experts)

    def _est_layer_bytes(self, layer_idx: int) -> int:
        est = self._layer_est_cache.get(layer_idx)
        if est is None:
            from fitq.convert.shared_experts import estimate_layer_expert_bytes

            est = max(
                int(estimate_layer_raw_bytes(self.arch, layer_idx)),
                int(estimate_layer_expert_bytes(self.arch)),
            )
            self._layer_est_cache[layer_idx] = est
        return est if est > 0 else (2 << 30)

    def _max_cache_slots(self, layer_idx: int) -> int:
        """Return ``3`` (matching ``window=3``) or ``2`` when RAM and VRAM comfortably fit, else ``1``."""
        raw_env = os.environ.get("FITQ_WORKER_LAYER_CACHE_SLOTS", "").strip()
        if raw_env:
            try:
                return max(1, min(3, int(raw_env)))
            except ValueError:
                pass
        est_b = self._est_layer_bytes(layer_idx)
        avail_ram = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        n_workers = max(1, int(self._active_n_workers_hint()))
        per_worker_ram = None if avail_ram is None else (int(avail_ram) // n_workers)
        if per_worker_ram is not None and per_worker_ram < (2 * est_b + (4 << 30)):
            return 1
        want = 3 if (per_worker_ram is None or per_worker_ram >= (3 * est_b + (8 << 30))) else 2
        dev_t = torch.device(self.dev)
        if dev_t.type == "cuda" and torch.cuda.is_available():
            try:
                free_vram, _ = _cap_mem_get_info(dev_t)
                if int(free_vram) < max(8 << 30, 3 * est_b):
                    return 1
                if int(free_vram) < max(12 << 30, 4 * est_b):
                    want = min(want, 2)
            except Exception:
                return 1
        return want

    def is_cached(self, blk: object) -> bool:
        return any(v is blk for v in self._cache_lru.values())

    def flush_parts(self) -> None:
        self._part_saver.flush()

    def flush_parts_for(self, part_dir: Path) -> None:
        self._part_saver.flush_dir(part_dir)

    def poll_part_errors(self) -> None:
        _part_saver_poll_error(self._part_saver)

    def _active_n_workers_hint(self) -> int:
        if not (getattr(self.a, "worker", False) or getattr(self.a, "expert_workers", False)):
            return 1
        cap_k = int(getattr(self.a, "capture_shards", 1) or 1)
        idle_min = max(1.0, float(getattr(self.a, "lead_claim_idle_min", 5.0) or 5.0))
        return max(1, cap_k, len(live_workers(self.work, idle_min)) + 1)

    def _acquire_layer(self, layer_idx: int):
        return self.get_layer(layer_idx)

    def _next_prefetch_layer(self, cur_l: int) -> int | None:
        nxt = int(cur_l) + 1
        if nxt in self.todo and not (self.work / "layers" / f"L{nxt:03d}.pt").exists():
            # When a shared expert store is active, avoid N-1 workers prematurely reading raw next-layer
            # safetensors experts before the lead publishes L{nxt:03d}.bin (eliminates N x staging RAM).
            store = getattr(self.arch, "shared_expert_store", None)
            if self.a.worker and store is not None and not store.has_layer(nxt):
                return None
            return nxt
        return None

    def _reclaim_evicted_layer_mem(self, *, clear_hsrc: bool = False) -> None:
        """Break cyclic module refs and drop C++ encoder workspaces BEFORE releasing CUDA allocator cache."""
        if clear_hsrc and self.hsrc is not None and hasattr(self.hsrc, "clear_cache"):
            self.hsrc.clear_cache()
        from fitq.convert.enc.pmvit import clear_workspaces
        clear_workspaces()
        gc.collect()
        dev_t = torch.device(self.dev)
        if dev_t.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            release_pinned_host_cache()
        else:
            free_cuda_mem(dev_t, min_free_gib=16.0)
        _malloc_trim()

    def evict_committed_layer(self) -> None:
        """Drop any cached layer(s) whose ``L###.pt`` is already committed on disk."""
        evicted = False
        for cl in list(self._cache_lru.keys()):
            if (self.work / "layers" / f"L{int(cl):03d}.pt").exists():
                self._cache_lru.pop(cl, None)
                evicted = True
        if evicted:
            self._reclaim_evicted_layer_mem()

    def clear_layer(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.discard_pending()
        if self._cache_lru:
            self._cache_lru.clear()
            self._reclaim_evicted_layer_mem(clear_hsrc=True)
        elif self.hsrc is not None and hasattr(self.hsrc, "clear_cache"):
            self.hsrc.clear_cache()

    def prepare_for_layer(self, layer_idx: int) -> bool:
        """Evict cached layer(s) before building ``layer_idx`` so full VRAM headroom is visible to offload planning."""
        li = int(layer_idx)
        self.evict_committed_layer()
        if li in self._cache_lru:
            return False
        if self._prefetcher is not None:
            bfp = self._prefetcher.blockfp_prefetch
            if bfp is not None and bfp.pending_layer not in (None, li):
                bfp.discard_pending()
        max_slots = self._max_cache_slots(li)
        evicted = False
        while len(self._cache_lru) >= max_slots:
            self._cache_lru.popitem(last=False)
            evicted = True
        if evicted:
            self._reclaim_evicted_layer_mem(clear_hsrc=(max_slots <= 1))
        return evicted

    def put_layer(self, layer_idx: int, blk: object) -> bool:
        """Store an already-built layer in the LRU cache when RAM/VRAM headroom permits."""
        li = int(layer_idx)
        if li in self._cache_lru:
            self._cache_lru[li] = blk
            self._cache_lru.move_to_end(li)
            return True
        self.evict_committed_layer()
        max_slots = self._max_cache_slots(li)
        evicted = False
        if max_slots < 2 and self._cache_lru:
            self.clear_layer()
        while len(self._cache_lru) >= max_slots:
            self._cache_lru.popitem(last=False)
            evicted = True
        if evicted:
            self._reclaim_evicted_layer_mem()
        self._cache_lru[li] = blk
        return True

    def get_layer(self, layer_idx: int):
        li = int(layer_idx)
        cached = self._cache_lru.get(li)
        if cached is not None:
            self._cache_lru.move_to_end(li)
            nxt_hit = self._next_prefetch_layer(li)
            if nxt_hit is not None and self.hsrc is not None and not getattr(self.hsrc, "legacy", True):
                self.hsrc.prefetch(nxt_hit, unpack_dense=False)
            return cached
        self.prepare_for_layer(li)
        max_slots = self._max_cache_slots(li)
        nxt = self._next_prefetch_layer(li) if max_slots > 1 else None
        blk_new = (self._prefetcher.build(li, nxt) if self._prefetcher is not None
                   else self.arch.build_layer(li))
        if nxt is not None and self.hsrc is not None and not getattr(self.hsrc, "legacy", True):
            self.hsrc.prefetch(nxt, unpack_dense=False)
        self._cache_lru[li] = blk_new
        return blk_new

    def close(self) -> None:
        try:
            self._part_saver.close()
        finally:
            self.clear_layer()
            if self._prefetcher is not None:
                self._prefetcher.close()

    def work_layer(self, name: str, who: str = "worker", *, should_yield=None) -> bool:
        self.poll_part_errors()
        l = -1 if name == "MTP" else int(name[1:])
        if (self.work / "layers" / f"{name}.pt").exists():
            return False
        store = self.shared_store_cls(name, lead=False, part_saver=self._part_saver)
        if who == "lead" and self.lead_gate_fn is not None:
            store.gate = self.lead_gate_fn
        blk, hl, did = None, None, False
        try:
            if (l >= 0 and (self.capd / f"{name}.dense.pt").exists()
                    and not (store.dir / "dense.pt").exists()
                    and not _part_saver_is_inflight(self._part_saver, store.dir, "dense")
                    and store.claim("dense") and not (store.dir / "dense.pt").exists()):
                hres = load_dense_task(self.capd / f"{name}.dense.pt")
                if hres is not None:
                    t = time.time()
                    try:
                        hl = self.hsrc.layer(l) if self.hsrc is not None else {"dense": None, "experts": None}
                    except InputError:
                        if (self.work / "layers" / f"{name}.pt").exists():
                            return did
                        raise
                    build_dense = getattr(self.arch, "build_dense_rounding_layer", None)
                    has_moe_calls = bool(self.arch.moe and (self.capd / f"{name}.calls.pt").exists())
                    wide_dense_gpu = bool(
                        build_dense is not None
                        and not self.ctx.up_on
                        and has_moe_calls
                        and self._should_use_dense_only_for_wide_hout(l, hl.get("dense"))
                    )
                    use_dense_only = bool(
                        build_dense is not None and not self.ctx.up_on and (not has_moe_calls or wide_dense_gpu)
                    )
                    if use_dense_only:
                        self.clear_layer()
                        blk = build_dense(l)
                    else:
                        blk = self.get_layer(l)
                    with self.clock.phase("rounding"):
                        store.before()
                        dp = self.dense_part_fn(blk, l, hres, hl["dense"], dataclasses.replace(self.ctx, signs_done=set()))
                    hl = None
                    if use_dense_only:
                        blk = None
                        self._reclaim_evicted_layer_mem(clear_hsrc=True)
                    task = dict(by=who, host=platform.node(), pid=os.getpid(), sec=round(time.time() - t, 1))
                    atomic_write_json(store.dir / "dense.task.json", task)
                    store.save("dense", dp)
                    del dp
                    self.log(f"{who}: {name} dense task {task['sec']:.0f}s")
                    del hres
                    did = True
                    if should_yield is not None and should_yield():
                        return did
            if self.arch.moe:
                E = self.st.value(self.arch.tc, "num_experts")
                if l >= 0:
                    pfx_t, ctx_t = self.arch.layer_prefix(l), self.ctx
                else:
                    _ml, _kp = self.arch.mtp_records
                    _no_mtp_h = bool(self.hsrc is not None and self.hsrc.fisher_hout_no_mtp())
                    pfx_t = self.st.drafting["prefix"] + _kp
                    ctx_t = _mtp_ctx(
                        self.ctx, self.mtp_choice, self.a, force_onesided=_no_mtp_h,
                        mtp_experts_choice=getattr(self, "mtp_experts_choice", None),
                    )
                tp_w = plan_expert_tap_chunks(E, self.a.tap_chunk, self.a.expert_chunk, ctx_t, pfx_t, self.st.experts_module)
                taps = [f"t{c0:04d}" for c0, _, _ in tp_w]
                keys_of = {f"t{c0:04d}": ks for c0, _, ks in tp_w}
                open_ = [
                    t for t in taps
                    if not all(
                        (store.dir / f"{k}.pt").exists() or _part_saver_is_inflight(self._part_saver, store.dir, k)
                        for k in keys_of[t]
                    )
                    and is_claimable(store.dir / f"{t}.claim", [store.dir / f"{k}.pt" for k in keys_of[t]])
                ]
                calls = None
                index = self.capd / f"{name}.calls.pt"
                if open_ and index.is_file():
                    try:
                        calls = load_calls(index)
                    except FileNotFoundError as exc:
                        # The index may disappear after commit. A still-published
                        # broken index cannot make progress by polling.
                        if index.is_file() and not (self.work / "layers" / f"{name}.pt").is_file():
                            raise InputError(f"{name}: lost capture backing, resume conversion: {exc}") from exc
                shared_dn_hout = None
                if calls is not None:
                    try:
                        if l >= 0:
                            blk = blk if blk is not None else self.get_layer(l)
                            if hl is None:
                                hl = self.hsrc.layer(l, packed_dense=True) if self.hsrc is not None else {"experts": None}
                            exb, hx = self.arch.experts(blk), hl["experts"]
                            shared_dn_hout = shared_down_hout_from_dense(
                                hl.get("dense"), int(exb.gate_up_proj.shape[2]), self.st, l, triu=hl.get("dense_triu")
                            )
                            hl["dense"] = None
                            args = (l, self.arch.layer_prefix(l), f"L{l}", "", dataclasses.replace(self.ctx, signs_done=set()))
                        else:
                            self.clear_layer()
                            blk = self.arch.build_mtp()
                            _no_mtp_h = bool(self.hsrc is not None and self.hsrc.fisher_hout_no_mtp())
                            hm_w = (
                                self.hsrc.mtp(packed_dense=True)
                                if (self.hsrc is not None and not _no_mtp_h)
                                else {"dense": None, "experts": None}
                            )
                            hx = hm_w["experts"]
                            exb = self.arch.experts(self.arch.mtp_layer(blk))
                            ml, kp = self.arch.mtp_records
                            shared_dn_hout = shared_down_hout_from_dense(
                                hm_w.get("dense"), int(exb.gate_up_proj.shape[2]), self.st, ml, kp=kp,
                                triu=hm_w.get("dense_triu"),
                            )
                            del hm_w
                            args = (
                                ml, self.st.drafting["prefix"] + kp, "MTP", kp,
                                _mtp_ctx(
                                    self.ctx, self.mtp_choice, self.a, force_onesided=_no_mtp_h,
                                    mtp_experts_choice=getattr(self, "mtp_experts_choice", None),
                                ),
                            )
                    except InputError:
                        if (self.work / "layers" / f"{name}.pt").exists():
                            calls = None
                        else:
                            raise
                if calls is not None:
                    prior_etap = prior_etap_apps = None
                    if l >= 0 and (self.capd / f"{name}.etap.json").is_file():
                        em = json.loads((self.capd / f"{name}.etap.json").read_text())
                        if em.get("sig") != self.sig:
                            raise RuntimeError(f"{name}.etap.json: signature mismatch")
                        prior_etap = Path(em["etap_dir"])
                        prior_etap_apps = list(em["apps"])
                    self.log(f"{who}: {name}, {len(open_)} open expert chunks")
                    if l >= 0 and hasattr(self.arch, "maybe_offload_experts_for_rounding"):
                        self.arch.maybe_offload_experts_for_rounding(blk, l, where=f"{who} {name}")
                    hall_p = (self.capd / f"{name}.hall.pt") if (l >= 0 and not self.a.record_to) else None
                    with self.clock.phase("rounding"):
                        mp = getattr(self, "multi_plan", None)
                        _cds_conv = _cds.Converter(args[4], self.a, self.log)
                        if mp is not None and l >= 0:
                            from fitq.convert.multi_round import round_experts_multi
                            worker_ctxs = [dataclasses.replace(c_i, signs_done=set()) for c_i in mp.all_ctxs(self.ctx)]
                            _cds_conv.measured(round_experts_multi)(
                                exb, *args[:4], calls, hx, worker_ctxs, self.log, tap_chunk=self.a.tap_chunk,
                                chunks=store, shared_down_hout=shared_dn_hout,
                                prior_etap=prior_etap, prior_etap_sig=(self.sig if prior_etap is not None else None),
                                prior_etap_apps=prior_etap_apps, should_yield=should_yield,
                                hall_path=hall_p, n_workers_hint=self._active_n_workers_hint(),
                            )
                        else:
                            _cds_conv.measured(round_experts)(
                                exb, *args[:4], calls, hx, args[4], self.log, tap_chunk=self.a.tap_chunk,
                                chunks=store, shared_down_hout=shared_dn_hout,
                                prior_etap=prior_etap, prior_etap_sig=(self.sig if prior_etap is not None else None),
                                prior_etap_apps=prior_etap_apps, should_yield=should_yield,
                                hall_path=hall_p, n_workers_hint=self._active_n_workers_hint())
                    del exb, calls, shared_dn_hout
                    did = True
        finally:
            # Keep AsyncPartSaver writes in flight across work_layer calls (errors propagate on poll/close/flush)
            self.poll_part_errors()
            if blk is not None and not (l >= 0 and self.is_cached(blk)):
                del blk, hl
                free_cuda_mem(torch.device(self.dev), min_free_gib=16.0)
        return did

    def work_dense_shards(self, who: str = "worker", *, only_layer: int | None = None, gate=None, should_yield=None) -> bool:
        self.poll_part_errors()
        if not self.capd.exists() or self.a.record_to:
            return False
        did = False
        for mp in sorted(self.capd.glob("L[0-9]*.dshards/manifest_*.json")):
            dcap = mp.parent
            try:
                man = json.loads(mp.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if man.get("sig") != self.sig:
                continue
            l = int(man["layer"])
            if (only_layer is not None and l != only_layer) or l not in self.todo or (self.work / "layers" / f"L{l:03d}.pt").exists():
                continue
            store = self.shared_store_cls(f"L{l:03d}", lead=False, part_saver=self._part_saver)
            if gate is not None:
                store.gate = gate
            open_tasks = [
                mt for mt in man.get("tasks", [])
                if not _part_saver_is_inflight(self._part_saver, store.dir, mt["tag"])
                and is_claimable(store.dir / f"{mt['tag']}.claim", store.dir / f"{mt['tag']}.pt")
            ]
            if not open_tasks:
                continue
            blk, pfx = None, self.arch.layer_prefix(l)
            try:
                for mt in open_tasks:
                    if not mp.is_file() or (self.work / "layers" / f"L{l:03d}.pt").exists():
                        break
                    tag = mt["tag"]
                    if ((store.dir / f"{tag}.pt").exists()
                            or _part_saver_is_inflight(self._part_saver, store.dir, tag)
                            or not store.claim(tag)
                            or (store.dir / f"{tag}.pt").exists()):
                        continue
                    try:
                        hres_sub, hout_sub = load_dense_shard_inputs(dcap, man, mt, hsrc=self.hsrc)
                    except (FileNotFoundError, InputError):
                        if (self.work / "layers" / f"L{l:03d}.pt").exists() or not mp.is_file():
                            break
                        raise
                    if blk is None:
                        blk = self.get_layer(l)
                    t0 = time.time()
                    with self.clock.phase("rounding"):
                        store.before()
                        mp_plan = getattr(self, "multi_plan", None)
                        if man.get("multi_output") and mp_plan is not None:
                            from fitq.convert.multi_round import round_dense_multi
                            worker_ctxs = [dataclasses.replace(c_i, signs_done=set()) for c_i in mp_plan.all_ctxs(self.ctx)]
                            outs = round_dense_multi(
                                blk, l, pfx, f"L{l}", hres_sub, hout_sub, worker_ctxs, self.log,
                                only=set(mt["names"]),
                            )
                            part_payload = {"multi_outputs": [{"records": r_i, "stats": s_i, "orig": o_i} for r_i, s_i, o_i in outs]}
                        else:
                            r, s, o = round_dense(blk, l, pfx, f"L{l}", hres_sub, hout_sub,
                                                  dataclasses.replace(self.ctx, signs_done=set()), self.log,
                                                  only=set(mt["names"]), row_slices=_task_row_slices(mt))
                            part_payload = {"records": r, "stats": s, "orig": o}
                    store.save(tag, part_payload)
                    rr_sfx = f"[{mt['row_range'][0]}:{mt['row_range'][1]}]" if mt.get("row_range") is not None else ""
                    self.log(f"{who}: L{l:03d} dense shard {tag} ({','.join(mt['names'])}{rr_sfx}) {time.time() - t0:.1f}s")
                    del hres_sub, hout_sub, part_payload
                    did = True
                    if who == "worker" and self.cap_coord.has_open_capture():
                        return True
                    if should_yield is not None and should_yield():
                        return True
            finally:
                self.poll_part_errors()
                if blk is not None and not self.is_cached(blk):
                    del blk
                    free_cuda_mem(torch.device(self.dev), min_free_gib=16.0)
        return did

    def run_worker_loop(self, state_p: Path) -> None:
        from fitq.convert.assembly import encode_tables, is_striped_table
        from fitq.convert.ends import work_head_chunks
        from fitq.format.codes import CodeChoice

        idle0, beat_t, idle_sleep = None, time.time(), 0.02
        try:
            while True:
                self.poll_part_errors()
                e_state = read_elastic_state(self.work, sig=self.sig)
                e_role = resolve_worker_role(e_state, os.getpid(), sig=self.sig, host=platform.node())
                pend = sorted({p.name.split(".")[0] for g in ("*.calls.pt", "*.dense.pt") for p in self.capd.glob(g)}
                              if self.capd.exists() and not self.a.record_to else ())
                pend = [n for n in pend if (n == "MTP" or int(n[1:]) in self.todo)
                        and not (self.work / "layers" / f"{n}.pt").exists()]
                dshards_open = any(
                    int(mp.parent.name[1:].split(".")[0]) in self.todo
                    and not (self.work / "layers" / f"{mp.parent.name.split('.')[0]}.pt").exists()
                    for mp in self.capd.glob("L[0-9]*.dshards/manifest_*.json")
                ) if self.capd.exists() and not self.a.record_to else False
                e_pending_cnt = max(len(pend), int((e_state or {}).get("pending_count", 0)))
                prefer_cap = worker_should_prefer_capture(
                    e_role, has_round_work=bool(pend or dshards_open), pending_count=e_pending_cnt,
                )
                if prefer_cap and self.cap_coord.capture_work(self.clock, self.get_layer, self.clear_layer):
                    idle0 = None
                    idle_sleep = 0.02
                    continue
                if self.work_dense_shards():
                    idle0 = None
                    idle_sleep = 0.02
                    continue
                if (not self.a.record_to and self.head_choice not in ("int8row", "exact")
                        and (self.capd / "HEAD.dshards" / "manifest.json").is_file()):
                    self.clear_layer()
                    if work_head_chunks(self.arch, self.ctx, self.a, self.head_choice,
                                        self.shared_store_cls("HEAD", lead=False), self.capd / "HEAD.dshards",
                                        self.sig, self.log):
                        idle0 = None
                        idle_sleep = 0.02
                        continue
                if (not self.a.record_to and self.a.vision not in ("exact", "omit", "int8", "plain8", "int8row")
                        and (self.capd / "VISION.dshards" / "manifest.json").is_file()):
                    from fitq.convert.vision_cache import work_vision_chunks
                    self.clear_layer()
                    if work_vision_chunks(self.arch, self.a, self.shared_store_cls("VISION", lead=False),
                                          self.capd / "VISION.dshards", self.sig, self.log, dev=self.dev):
                        idle0 = None
                        idle_sleep = 0.02
                        continue
                did = False
                cap_yield = (
                    (lambda _r=e_role, _pc=e_pending_cnt: worker_should_yield_for_capture(
                        _r, has_open_capture_fn=self.cap_coord.has_open_capture,
                        has_more_round_work=True, pending_count=_pc,
                    ))
                    if self.cap_coord.enabled
                    else None
                )
                for name in pend:
                    if prefer_cap and self.cap_coord.capture_work(self.clock, self.get_layer, self.clear_layer):
                        did = True
                        break
                    if self.work_layer(name, should_yield=cap_yield):
                        did = True
                        if cap_yield is not None and cap_yield():
                            break
                if not did and not prefer_cap and self.cap_coord.capture_work(self.clock, self.get_layer, self.clear_layer):
                    did = True
                if did:
                    idle0 = None
                    idle_sleep = 0.02
                    continue
                self.evict_committed_layer()
                dshards_left = any(
                    int(mp.parent.name[1:].split(".")[0]) in self.todo
                    and not (self.work / "layers" / f"{mp.parent.name.split('.')[0]}.pt").exists()
                    for mp in self.capd.glob("L[0-9]*.dshards/manifest_*.json")
                ) if self.capd.exists() and not self.a.record_to else False
                try:
                    cur_state = json.loads(state_p.read_text())
                except (OSError, json.JSONDecodeError):
                    time.sleep(idle_sleep)
                    idle_sleep = min(0.5, idle_sleep * 2.0)
                    continue
                cur_phase = cur_state.get("phase")
                if (cur_phase == RunPhase.TABLES.value and self.ends_too
                        and getattr(self.a, "table_choice", None) is not None
                        and not pend and not dshards_left):
                    tables = [k for k in sorted(self.arch.ck.map) if self.st.classify(k)[0] == "table"]
                    has_striped = any(is_striped_table(self.arch, k, self.a.table_choice) for k in tables)
                    if (len(tables) > 1 and (isinstance(self.a.table_choice, CodeChoice) or self.a.table_choice == "int8row")) or has_striped:
                        self.clear_layer()
                        self.flush_parts()
                        encode_tables(
                            self.arch, self.st, tables, self.a, self.dev, self.clock,
                            lambda name: self.shared_store_cls(name, lead=False),
                            self.log, worker_state=state_p,
                        )
                        return
                if cur_phase is not None:
                    can_exit = (cur_phase in WORKER_EXIT_PHASES) and not pend and not dshards_left
                else:
                    mtp_left = (self.ends_too and self.arch.has_mtp and self.mtp_choice is not None
                                and not self.a.record_to and not (self.work / "layers" / "MTP.pt").exists())
                    head_left = (self.ends_too and self.head_choice not in ("int8row", "exact")
                                 and not self.a.record_to and not (self.work / "layers" / "HEAD.done").exists())
                    can_exit = (cur_state["next"] > self.last_app and not pend and not dshards_left
                                and not mtp_left and not head_left)
                if can_exit:
                    self.flush_parts()
                    self.log(f"worker: no work left (phase={cur_phase})")
                    return
                if self.a.budget_min and (time.time() - self.t0) / 60 > self.a.budget_min - 1:
                    self.log("worker: budget reached while idle")
                    sys.exit(3)
                idle0 = idle0 or time.time()
                if time.time() - beat_t > 60:
                    self.worker_active()
                    beat_t = time.time()
                if self.a.idle_exit_min is not None and (time.time() - idle0) / 60 > self.a.idle_exit_min:
                    self.log(f"worker: idle {self.a.idle_exit_min} min, card released (exit 3)")
                    sys.exit(3)
                time.sleep(idle_sleep)
                max_sleep = 0.5 if (time.time() - idle0) > 5.0 else 0.15
                idle_sleep = min(max_sleep, idle_sleep * 2.0)
        finally:
            self.close()

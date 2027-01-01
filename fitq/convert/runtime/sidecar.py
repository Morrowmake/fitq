# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Reusable, family-agnostic write-once sidecar storage for carried activations (``sidecar-v1``).

Any architecture with long-lived carried tensors that outlive a single layer step (e.g.,
loop carry buffers or attention-residual block snapshots) can adopt this store by declaring a
``sidecar_plan(seq_len) -> list[SidecarSlot]`` and implementing ``sidecar_stream_width``,
``sidecar_embed``, and ``bind_sidecar``.

Lifecycle contract:
  1. Each named slot ``<tdir>/sidecars/<stream>/<slot.name>.bin`` is a raw ``[N, S, width]``
     tensor file written ONCE at ``slot.produced_at`` via bounded-RAM overlapped ``RowWriter``
     with ``POSIX_FADV_DONTNEED`` write-behind cache eviction and atomic ``.tmp -> rename``
     publish (serial capture) or pre-allocated disjoint slices (``--capture-shards``).
  2. Consuming steps ``step in slot.read_at`` open ONLY the slots they read via overlapped
     ``RowReader`` (``drop=True``), keeping host RAM, SSD I/O, PCIe traffic, and GPU activation
     memory minimal.
  3. Committed cryptographic ``StreamDigest`` receipts are saved in ``state["sidecar_receipts"]``
     atomically with ``state["next"] = step + 1``, and every live slot (``produced_at < step <= last_read_at``)
     is fail-closed verified on crash-resume.
  4. Consumed slots (``last_read_at < next_step``) are unlinked strictly AFTER ``state.json``
     durably commits past their last consumer.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import torch

from fitq.convert.runtime.atomic import tmp_tag
from fitq.convert.runtime.streamio import (
    RowReader,
    RowWriter,
    digest_stream_rows,
    stream_valid_seq_lens,
)

SIDECAR_VERSION = "sidecar-v1"
SIDECAR_DIRNAME = "sidecars"


@dataclass(frozen=True)
class SidecarSlot:
    """Family-agnostic lifecycle and geometry descriptor for one write-once sidecar tensor."""

    name: str                        # unique filename stem per stream (e.g. "kv_000", "block_0")
    width: int                       # elements per token stored in this sidecar file
    produced_at: int                 # application index that writes this slot
    read_at: tuple[int, ...]         # application indices that read this slot
    last_read_at: int                # max(read_at); unlinked strictly AFTER next > last_read_at commits
    kind: str = ""                   # optional family-defined semantic tag (e.g. "kv", "sel", "cycle", "block")
    index: int = 0                   # optional family-defined ordinal
    wide_offset: int | None = None   # optional stock wide-stream element offset (for migration tools)
    wide_width: int | None = None    # optional stock wide-stream element width (for migration tools)


def supports_sidecar(arch) -> bool:
    """True when ``arch`` implements the write-once sidecar carry protocol."""
    return (
        callable(getattr(arch, "sidecar_plan", None))
        and callable(getattr(arch, "sidecar_stream_width", None))
        and callable(getattr(arch, "sidecar_embed", None))
        and callable(getattr(arch, "bind_sidecar", None))
    )


def sidecar_root(tdir: Path) -> Path:
    return Path(tdir) / SIDECAR_DIRNAME


def sidecar_path(tdir: Path, stream_name: str, slot_name: str) -> Path:
    return sidecar_root(tdir) / stream_name / f"{slot_name}.bin"


def stream_seq_lens_for_io(st) -> list[int] | None:
    """Return aligned per-row active sequence lengths when safe for trimmed I/O, else ``None``.

    Matches ``compute_trimmed_seq_len(..., align=64)`` batch-for-batch provided every row has
    at least one active token (``all(v > 0)``).
    """
    sl = stream_valid_seq_lens(st)
    if sl is None or any(v <= 0 for v in sl):
        return None
    return sl


def live_slots(plan: list[SidecarSlot], step: int) -> list[SidecarSlot]:
    """Slots already produced before ``step`` and still needed by ``step`` or a later application."""
    s = int(step)
    return [slot for slot in plan if slot.produced_at < s <= slot.last_read_at]


def read_slots(plan: list[SidecarSlot], step: int) -> list[SidecarSlot]:
    """Slots read by application ``step``."""
    s = int(step)
    return [slot for slot in plan if s in slot.read_at]


def write_slots(plan: list[SidecarSlot], step: int) -> list[SidecarSlot]:
    """Slots written by application ``step``."""
    s = int(step)
    return [slot for slot in plan if slot.produced_at == s]


def dead_slots(plan: list[SidecarSlot], next_step: int) -> list[SidecarSlot]:
    """Slots whose last consumer has already committed (``last_read_at < next_step``)."""
    ns = int(next_step)
    return [slot for slot in plan if slot.last_read_at < ns]


def _ensure_sparse_file(path: Path, nbytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    want = int(nbytes)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        if os.fstat(fd).st_size != want:
            os.ftruncate(fd, want)
    finally:
        os.close(fd)


def _pad_seq(t: torch.Tensor, seq_full: int) -> torch.Tensor:
    if int(t.shape[1]) == int(seq_full):
        return t
    out = t.new_zeros((int(t.shape[0]), int(seq_full), *t.shape[2:]))
    out[:, : int(t.shape[1])] = t
    return out


class SidecarStepIO:
    """Context manager opening overlapped sidecar ``RowReader``s and ``RowWriter``s for one stream step.

    Readers and writers are keyed by ``slot.name`` so families may read or write arbitrarily many
    slots in a single step (e.g., attention-residual block snapshots or looped-layer carry slots).
    """

    def __init__(
        self,
        store: "SidecarStore",
        stream_name: str,
        step: int,
        bs: int,
        dev,
        *,
        rows: tuple[int, int] | None = None,
        seq_lens: list[int] | None = None,
        skip_writers: bool = False,
    ):
        self.store = store
        self.stream_name = stream_name
        self.step = int(step)
        self.bs = int(bs)
        self.dev = dev
        self.rows = rows
        self.seq_lens = seq_lens
        st = store.streams[stream_name]
        self.N = int(st.N)
        self.S = int(st.ids.shape[1])
        plan = store.plans[stream_name]
        self._rslots = read_slots(plan, self.step)
        self._wslots = [] if skip_writers else write_slots(plan, self.step)
        self._readers: dict[str, tuple[SidecarSlot, RowReader, Any]] = {}
        self._writers: dict[str, tuple[SidecarSlot, RowWriter, Path | None, Path]] = {}
        self.written_receipts: dict[str, dict[str, Any]] = {}

    def __enter__(self) -> "SidecarStepIO":
        try:
            for slot in self._rslots:
                if slot.name in self._readers:
                    raise RuntimeError(f"sidecar step {self.step}: duplicate reader slot {slot.name!r}")
                p = sidecar_path(self.store.tdir, self.stream_name, slot.name)
                rdr = RowReader(
                    p, (self.N, self.S, slot.width), self.store.dtype, self.bs, self.dev,
                    drop=True, rows=self.rows, seq_lens=self.seq_lens,
                )
                self._readers[slot.name] = (slot, rdr, iter(rdr))
            for slot in self._wslots:
                if slot.name in self._writers:
                    raise RuntimeError(f"sidecar step {self.step}: duplicate writer slot {slot.name!r}")
                final_p = sidecar_path(self.store.tdir, self.stream_name, slot.name)
                nbytes = self.store.slot_nbytes(self.stream_name, slot)
                if self.rows is None:
                    tmp_p = final_p.with_name(f"{slot.name}.bin.{tmp_tag()}.tmp")
                    _ensure_sparse_file(tmp_p, nbytes)
                    wr = RowWriter(
                        tmp_p, (self.N, self.S, slot.width), self.store.dtype, self.bs, self.dev,
                        rows=None, compute_digest=True, seq_lens=self.seq_lens, force_drop=True,
                    )
                    self._writers[slot.name] = (slot, wr, tmp_p, final_p)
                else:
                    if not final_p.exists() or final_p.stat().st_size != nbytes:
                        _ensure_sparse_file(final_p, nbytes)
                    wr = RowWriter(
                        final_p, (self.N, self.S, slot.width), self.store.dtype, self.bs, self.dev,
                        rows=self.rows, compute_digest=True, seq_lens=self.seq_lens, force_drop=True,
                    )
                    self._writers[slot.name] = (slot, wr, None, final_p)
            return self
        except BaseException:
            self._abort_all()
            raise

    @property
    def has_readers(self) -> bool:
        return bool(self._readers)

    @property
    def has_writers(self) -> bool:
        return bool(self._writers)

    def next_inputs(self, s_eff: int) -> dict[str, torch.Tensor]:
        """Advance all sidecar readers by one batch and return ``{slot.name: tensor[B, s_eff, w]}`` on device."""
        if not self._readers:
            return {}
        out: dict[str, torch.Tensor] = {}
        for sname, (_slot, _rdr, it) in self._readers.items():
            x = next(it)[2]
            if int(x.shape[1]) > int(s_eff):
                x = x[:, : int(s_eff)].contiguous()
            out[sname] = x
        return out

    def put_outputs(self, i0: int, out_box: dict[str, torch.Tensor]) -> None:
        """Write every produced sidecar tensor for the batch starting at row ``i0``."""
        if not self._writers:
            return
        for sname, (_slot, wr, _tmp_p, _final_p) in self._writers.items():
            if sname not in out_box:
                raise RuntimeError(
                    f"sidecar step {self.step} ({self.stream_name}): layer did not produce expected slot {sname!r}"
                )
            t = out_box[sname]
            wr.put(i0, t if wr.seq_lens is not None else _pad_seq(t, self.S))

    def _abort_all(self) -> None:
        for _slot, rdr, _it in self._readers.values():
            try:
                rdr.close()
            except Exception:
                pass
        self._readers.clear()
        for _slot, wr, tmp_p, _final_p in self._writers.values():
            try:
                wr.__exit__(RuntimeError, RuntimeError("aborted"), None)
            except Exception:
                pass
            if tmp_p is not None:
                try:
                    tmp_p.unlink(missing_ok=True)
                except OSError:
                    pass
        self._writers.clear()

    def __exit__(self, et, ev, tb) -> None:
        if et is not None:
            self._abort_all()
            return
        r0 = 0 if self.rows is None else int(self.rows[0])
        try:
            for _slot, rdr, _it in self._readers.values():
                rdr.close()
            self._readers.clear()
            for _sname, (slot, wr, tmp_p, final_p) in self._writers.items():
                wr.close()
                if tmp_p is not None:
                    os.replace(tmp_p, final_p)
                digest = wr.digest.hexdigest() if wr.digest is not None else ""
                rec: dict[str, Any] = {
                    "produced_at": int(slot.produced_at),
                    "last_read_at": int(slot.last_read_at),
                    "nbytes": int(self.store.slot_nbytes(self.stream_name, slot)),
                    "n_rows": int(self.N),
                    "width": int(slot.width),
                    "slices": [[r0, int(wr.end_row), str(digest)]],
                }
                if wr.seq_lens is not None:
                    rec["trimmed"] = True
                self.written_receipts[slot.name] = rec
            self._writers.clear()
        except BaseException:
            self._abort_all()
            raise


class SidecarStore:
    """Lifecycle manager for all write-once carry sidecars under ``<tdir>/sidecars/``."""

    def __init__(self, tdir: Path, arch, streams: dict[str, Any], dtype: torch.dtype):
        self.tdir = Path(tdir)
        self.arch = arch
        self.streams = streams
        self.dtype = dtype
        self.elem_size = int(torch.empty((), dtype=dtype).element_size())
        self.plans: dict[str, list[SidecarSlot]] = {
            name: list(arch.sidecar_plan(int(st.ids.shape[1])))
            for name, st in streams.items()
        }

    def slot_nbytes(self, stream_name: str, slot: SidecarSlot) -> int:
        st = self.streams[stream_name]
        return int(st.N) * int(st.ids.shape[1]) * int(slot.width) * self.elem_size

    def open_step(
        self,
        stream_name: str,
        step: int,
        bs: int,
        dev,
        *,
        rows: tuple[int, int] | None = None,
        seq_lens: list[int] | None = None,
        skip_writers: bool = False,
    ) -> SidecarStepIO:
        return SidecarStepIO(
            self, stream_name, step, bs, dev, rows=rows, seq_lens=seq_lens, skip_writers=skip_writers
        )

    def prepare_sharded_step(self, step: int, *, skip_pool: bool = False) -> None:
        """Pre-allocate output sidecar files for sharded capture slices without truncating intact files."""
        for name, plan in self.plans.items():
            if skip_pool and name == "pool":
                continue
            for slot in write_slots(plan, step):
                p = sidecar_path(self.tdir, name, slot.name)
                _ensure_sparse_file(p, self.slot_nbytes(name, slot))

    def cleanup_stale_temps(self) -> None:
        root = sidecar_root(self.tdir)
        if not root.is_dir():
            return
        for p in root.rglob("*.tmp"):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def record_committed_sidecars(state: dict, step_receipts: dict[str, dict[str, Any]] | None) -> None:
        """Merge newly written sidecar receipts into ``state['sidecar_receipts']`` before ``save_state``."""
        if not step_receipts:
            return
        root = state.setdefault("sidecar_receipts", {})
        for stream_name, slots_map in step_receipts.items():
            if not slots_map:
                continue
            dst = root.setdefault(stream_name, {})
            for slot_name, rec in slots_map.items():
                dst[slot_name] = rec

    def merge_sharded_receipts(self, step: int, plan: dict, parts: list[dict]) -> dict[str, dict[str, Any]]:
        """Combine per-slice sidecar receipts from ``capshard`` partials into committed receipt records."""
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for part in parts:
            srecs = part.get("sidecar_receipts") or {}
            for sname, slots_map in srecs.items():
                for slot_name, rec in slots_map.items():
                    grouped.setdefault(sname, {}).setdefault(slot_name, []).append(rec)
        out: dict[str, dict[str, Any]] = {}
        for sname, slots_map in grouped.items():
            if sname not in self.plans:
                continue
            by_slot = {s.name: s for s in write_slots(self.plans[sname], step)}
            for slot_name, entries in slots_map.items():
                slot = by_slot.get(slot_name)
                if slot is None:
                    continue
                slices = sorted((sl for e in entries for sl in (e.get("slices") or ())), key=lambda item: int(item[0]))
                trimmed = any(bool(e.get("trimmed")) for e in entries)
                rec: dict[str, Any] = {
                    "produced_at": int(slot.produced_at),
                    "last_read_at": int(slot.last_read_at),
                    "nbytes": int(self.slot_nbytes(sname, slot)),
                    "n_rows": int(self.streams[sname].N),
                    "width": int(slot.width),
                    "slices": slices,
                }
                if trimmed:
                    rec["trimmed"] = True
                out.setdefault(sname, {})[slot_name] = rec
        return out

    def reclaim_dead_sidecars(
        self,
        next_step: int,
        state: dict,
        *,
        keep_work: bool = False,
        drop_streams: set[str] | frozenset[str] = frozenset(),
    ) -> int:
        """Unlink sidecars whose last consumer has already committed (``last_read_at < next_step``),
        plus all sidecars belonging to any permanently retired stream in ``drop_streams``.

        MUST ONLY be called strictly AFTER ``state.json`` durably commits ``next == next_step``.
        """
        if keep_work:
            return 0
        reclaimed = 0
        rec_root = state.get("sidecar_receipts")
        for sname, plan in self.plans.items():
            s_recs = rec_root.get(sname) if isinstance(rec_root, dict) else None
            to_drop = plan if sname in drop_streams else dead_slots(plan, next_step)
            for slot in to_drop:
                p = sidecar_path(self.tdir, sname, slot.name)
                if p.is_file():
                    try:
                        st = p.stat()
                        blocks = getattr(st, "st_blocks", None)
                        reclaimed += (int(blocks) * 512) if blocks is not None else int(st.st_size)
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                if isinstance(s_recs, dict):
                    s_recs.pop(slot.name, None)
            if isinstance(s_recs, dict) and not s_recs and isinstance(rec_root, dict):
                rec_root.pop(sname, None)
        return reclaimed

    def verify_live_sidecars(self, state: dict, step: int, req_names: list[str], *, ctx_desc: str = "") -> None:
        """Fail-closed integrity check for every live sidecar slot required at or after ``step``."""
        desc = ctx_desc or f"at step {step}"
        rec_root = state.get("sidecar_receipts")
        if not isinstance(rec_root, dict):
            rec_root = {}
        for sname in req_names:
            if sname not in self.plans:
                continue
            st_obj = self.streams[sname]
            S = int(st_obj.ids.shape[1])
            N = int(st_obj.N)
            live = live_slots(self.plans[sname], step)
            if not live:
                continue
            s_recs = rec_root.get(sname)
            if not isinstance(s_recs, dict):
                raise SystemExit(
                    f"resuming {desc}: missing sidecar_receipts for stream {sname!r}; "
                    f"convert again in a new work directory"
                )
            for slot in live:
                p = sidecar_path(self.tdir, sname, slot.name)
                exp_nbytes = self.slot_nbytes(sname, slot)
                if not p.is_file():
                    raise SystemExit(
                        f"resuming {desc}: required sidecar {p} is missing; "
                        f"convert again in a new work directory"
                    )
                try:
                    actual_sz = int(p.stat().st_size)
                except OSError as exc:
                    raise SystemExit(f"resuming {desc}: cannot stat sidecar {p}: {exc}") from exc
                if actual_sz != exp_nbytes:
                    raise SystemExit(
                        f"resuming {desc}: sidecar {p} size {actual_sz} != expected {exp_nbytes}; "
                        f"convert again in a new work directory"
                    )
                entry = s_recs.get(slot.name)
                if not isinstance(entry, dict):
                    raise SystemExit(
                        f"resuming {desc}: sidecar {p} has no committed receipt in state.json; "
                        f"convert again in a new work directory"
                    )
                if (
                    int(entry.get("nbytes", -1)) != exp_nbytes
                    or int(entry.get("n_rows", -1)) != N
                    or int(entry.get("width", -1)) != int(slot.width)
                ):
                    raise SystemExit(
                        f"resuming {desc}: sidecar {p} receipt metadata mismatch "
                        f"(expected nbytes={exp_nbytes}, n_rows={N}, width={slot.width})"
                    )
                slices = sorted(entry.get("slices") or (), key=lambda it: int(it[0]))
                if not slices:
                    raise SystemExit(f"resuming {desc}: sidecar {p} has empty committed receipt")
                is_trimmed = bool(entry.get("trimmed", False))
                sl_trim = None
                if is_trimmed:
                    sl_trim = stream_valid_seq_lens(st_obj)
                    if sl_trim is None:
                        raise SystemExit(
                            f"resuming {desc}: sidecar {p} has trimmed receipt but no active valid_mask"
                        )
                tok_bytes = int(slot.width) * self.elem_size
                row_bytes = S * tok_bytes
                cursor = 0
                for r0, end_row, want in slices:
                    r0_i, end_i = int(r0), int(end_row)
                    if r0_i != cursor or not (0 <= r0_i <= end_i <= N):
                        raise SystemExit(
                            f"resuming {desc}: sidecar {p} receipt slices do not cover [0, {N}) contiguously"
                        )
                    got = digest_stream_rows(p, r0_i, end_i, row_bytes, tok_bytes, str(want), seq_lens=sl_trim)
                    if got != str(want):
                        raise SystemExit(
                            f"resuming {desc}: sidecar {p} failed integrity check for rows [{r0_i}, {end_i}) "
                            f"(corrupt, truncated, or punched sidecar file; convert again in a new work directory)"
                        )
                    cursor = end_i
                if cursor != N:
                    raise SystemExit(
                        f"resuming {desc}: sidecar {p} receipt only covers [0, {cursor}) of {N} rows"
                    )

    def verify_sharded_partial(
        self,
        part: dict,
        step: int,
        *,
        skip_pool: bool = False,
        cap_plan: dict | None = None,
    ) -> bool:
        """Verify sidecar slices written by one ``capshard`` partial during resume check."""
        srecs = part.get("sidecar_receipts") or {}
        slice_idx = int(part.get("slice", -1))
        for sname, plan in self.plans.items():
            if skip_pool and sname == "pool":
                continue
            exp_range: tuple[int, int] | None = None
            if cap_plan is not None:
                if sname not in cap_plan:
                    continue
                ranges = cap_plan[sname]
                if not (0 <= slice_idx < len(ranges)):
                    return False
                r_start, r_stop = int(ranges[slice_idx][0]), int(ranges[slice_idx][1])
                if r_start == r_stop:
                    continue
                exp_range = (r_start, r_stop)
            wslots = write_slots(plan, step)
            if not wslots:
                continue
            st_obj = self.streams[sname]
            S = int(st_obj.ids.shape[1])
            part_slots = srecs.get(sname) or {}
            for slot in wslots:
                entry = part_slots.get(slot.name)
                if not isinstance(entry, dict):
                    return False
                p = sidecar_path(self.tdir, sname, slot.name)
                if not p.is_file() or int(p.stat().st_size) != self.slot_nbytes(sname, slot):
                    return False
                is_trimmed = bool(entry.get("trimmed", False))
                sl_trim = stream_valid_seq_lens(st_obj) if is_trimmed else None
                if is_trimmed and sl_trim is None:
                    return False
                slices = sorted(entry.get("slices") or (), key=lambda it: int(it[0]))
                if not slices:
                    return False
                tok_bytes = int(slot.width) * self.elem_size
                row_bytes = S * tok_bytes
                cursor = exp_range[0] if exp_range is not None else None
                for r0, end_row, want in slices:
                    r0_i, end_i = int(r0), int(end_row)
                    if cursor is not None:
                        if r0_i != cursor or not (exp_range[0] <= r0_i <= end_i <= exp_range[1]):
                            return False
                        cursor = end_i
                    got = digest_stream_rows(
                        p, r0_i, end_i, row_bytes, tok_bytes, str(want), seq_lens=sl_trim
                    )
                    if got != str(want):
                        return False
                if exp_range is not None and cursor != exp_range[1]:
                    return False
        return True


def select_carry_storage(
    state: dict,
    arch,
    *,
    resumed: bool,
    looped: bool,
    up_on: bool,
    keep_work: bool,
    has_layers: bool,
    record_to: bool,
    round_from: bool,
    stream_dirs: bool,
) -> bool:
    """Negotiate ``state['carry_storage']`` once on fresh runs and validate on resume; return ``sidecar_mode``."""
    from fitq.convert.runtime import carry

    if (
        not resumed
        and not up_on
        and not keep_work
        and not has_layers
        and not record_to
        and not round_from
        and not stream_dirs
        and carry.supported(arch)
    ):
        if supports_sidecar(arch):
            state["carry_storage"] = SIDECAR_VERSION
        elif looped:
            state["carry_storage"] = carry.VERSION
    cs = state.get("carry_storage")
    if cs is not None and cs not in (carry.VERSION, SIDECAR_VERSION):
        raise SystemExit(f"unknown stream history storage: {cs!r}")
    sidecar_mode = cs == SIDECAR_VERSION
    if sidecar_mode and not supports_sidecar(arch):
        raise SystemExit("sidecar-v1 carry storage requires an architecture supporting sidecar carry")
    return sidecar_mode


def open_carry_streams(
    *,
    roots,
    tdir: Path,
    arch,
    state: dict,
    sig: str,
    base,
    base_vm,
    long_ids,
    long_vm,
    pool,
    pool_vm,
    up_on: bool,
    is_worker: bool,
    sidecar_mode: bool,
    stream_cls=None,
) -> tuple[dict[str, Any], "SidecarStore | None"]:
    """Allocate ping-pong ``Stream`` objects and attach either ``SidecarStore`` or legacy ``carry`` layouts."""
    from fitq.convert.runtime import carry
    if stream_cls is None:
        from fitq.convert.runtime.workers import Stream as stream_cls

    def _w(seq_len: int) -> int:
        return int(arch.sidecar_stream_width(seq_len)) if sidecar_mode else int(arch.W)

    streams: dict[str, Any] = {
        "base": stream_cls(roots, "base", base, _w(int(base.shape[1])), arch.dtype, valid_mask=base_vm)
    }
    if long_ids is not None:
        streams["long"] = stream_cls(roots, "long", long_ids, _w(int(long_ids.shape[1])), arch.dtype, valid_mask=long_vm)
    if pool.shape[0]:
        streams["pool"] = stream_cls(roots, "pool", pool, _w(int(pool.shape[1])), arch.dtype, valid_mask=pool_vm)
    if up_on:
        streams["comp"] = stream_cls(roots, "comp", base, _w(int(base.shape[1])), arch.dtype, valid_mask=base_vm)

    store: SidecarStore | None = None
    cs = state.get("carry_storage")
    if cs == SIDECAR_VERSION:
        store = SidecarStore(tdir, arch, streams, arch.dtype)
        if not is_worker:
            store.cleanup_stale_temps()
    elif cs == carry.VERSION:
        for stream in streams.values():
            carry.configure(stream, arch, sig)
    return streams, store

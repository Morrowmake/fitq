# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Exact 0-bit row-block sharding for wide dense linears across multi-GPU dense workers.

Mathematical precision invariants:
  - One-sided linears (``onesided`` / ``plain8`` / ``plain6`` / any linear without ``H_out``):
    every ``tr``-row tile block (``tr = 16``) is mathematically independent given input Hessian ``H``.
    Aligning split boundaries to ``ROW_SHARD_ALIGN = 128`` (exact multiple of ``tr = 16``, output
    Hadamard block ``V.b <= 128``, and canonical FP32 SGEMM row-chunk ``ROW_GEMM_CHUNK = 128``)
    guarantees 100% 0-bit SHA-256 identical packed streams, ``s_row`` scales, and ``out_neg`` signs
    across 1-GPU unsplit and 2/4/8-GPU row-sharded execution on both CPU and CUDA.
  - Two-sided linears with 3D block-diagonal ``H_out`` (shape ``[nb, blk, blk]``, ``blk % 16 == 0``):
    blocks along ``nb`` are 100% independent once global diagonal normalization is applied; splitting
    on exact ``blk``-row boundaries preserves 0-bit exact parity.
  - Two-sided linears with full dense 2D ``H_out`` (shape ``[m, m]``): NEVER split or approximated;
    kept 100% atomic and scheduled largest-first (LPT) so heavy MLPs start ahead of attention.
"""
from __future__ import annotations

import math
import os

import torch

from fitq.format.records import PackedTensor, Plain8Tensor

ROW_SHARD_TR = 16
ROW_SHARD_ALIGN = 128
ROW_GEMM_CHUNK = 128
ROW_SHARD_MIN_ROWS = 4096


def resolve_min_row_shard_rows(min_rows: int | None = None) -> int:
    """Resolve the minimum output-row threshold for automatic dense row-block sharding."""
    if min_rows is not None:
        v = int(min_rows)
        if v < ROW_SHARD_TR:
            raise ValueError(f"min_row_shard_rows must be >= {ROW_SHARD_TR}, got {v}")
        return v
    raw = os.environ.get("FITQ_DENSE_ROW_SHARD_MIN_ROWS", "").strip()
    if raw:
        v = int(raw)
        if v < ROW_SHARD_TR:
            raise ValueError(f"FITQ_DENSE_ROW_SHARD_MIN_ROWS must be >= {ROW_SHARD_TR}, got {v}")
        return v
    return ROW_SHARD_MIN_ROWS


def mm_row_invariant(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    chunk_m: int = ROW_GEMM_CHUNK,
) -> torch.Tensor:
    """Row-count-invariant ``A @ B`` via fixed ``chunk_m``-row blocks along dim 0.

    Prevents cuBLAS / BLAS ``M``-heuristic kernel switches from introducing 1-ULP drift when a matrix
    is stacked (e.g. ``gate+up``) vs unstacked vs row-sharded across GPUs on ``chunk_m``-aligned
    boundaries. When ``A.shape[0] <= chunk_m``, executes a single ``A @ B`` with zero extra overhead.
    """
    m = int(A.shape[0])
    if m == 0:
        return A @ B
    A_c = A if A.is_contiguous() else A.contiguous()
    if m <= chunk_m:
        return A_c @ B
    out = torch.empty((m, int(B.shape[1])), dtype=A_c.dtype, device=A_c.device)
    for r0 in range(0, m, chunk_m):
        r1 = min(m, r0 + chunk_m)
        torch.mm(A_c[r0:r1], B, out=out[r0:r1])
    return out


def sub_mm_row_invariant(
    dst: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    chunk_m: int = ROW_GEMM_CHUNK,
) -> None:
    """In-place ``dst -= A @ B`` using fixed ``chunk_m``-row blocks (0-bit ``M``-invariant & zero temp alloc)."""
    m = int(A.shape[0])
    if m == 0:
        return
    A_c = A if A.is_contiguous() else A.contiguous()
    s0, s1 = dst.stride()
    can_addmm = (
        dst.dtype == A_c.dtype == B.dtype
        and ((s1 == 1 and s0 >= dst.shape[1]) or (s0 == 1 and s1 >= dst.shape[0]))
    )
    if m <= chunk_m:
        if can_addmm:
            dst.addmm_(A_c, B, beta=1.0, alpha=-1.0)
        else:
            dst.sub_(A_c @ B)
        return
    if can_addmm:
        for r0 in range(0, m, chunk_m):
            r1 = min(m, r0 + chunk_m)
            dst[r0:r1].addmm_(A_c[r0:r1], B, beta=1.0, alpha=-1.0)
        return
    n = int(B.shape[1])
    buf = torch.empty((chunk_m, n), dtype=A_c.dtype, device=A_c.device)
    for r0 in range(0, m, chunk_m):
        r1 = min(m, r0 + chunk_m)
        rc = r1 - r0
        tmp = buf if rc == chunk_m else buf[:rc]
        torch.mm(A_c[r0:r1], B, out=tmp)
        dst[r0:r1].sub_(tmp)


def detect_hout_block_size(hout, name: str, m_out: int) -> int | None:
    """Return block size ``blk`` if ``hout`` provides a valid 3D block-diagonal ``[nb, blk, blk]`` tensor/shape."""
    if not isinstance(hout, dict) or name not in hout:
        return None
    v = hout[name]
    if isinstance(v, torch.Tensor):
        shp = tuple(int(s) for s in v.shape)
    elif isinstance(v, (tuple, list)) and all(isinstance(s, int) for s in v):
        shp = tuple(int(s) for s in v)
    else:
        return None
    if len(shp) != 3:
        return None
    nb, blk, blk2 = shp
    if nb < 1 or blk != blk2 or blk < ROW_SHARD_TR or (blk % ROW_SHARD_TR) != 0:
        return None
    if nb * blk != int(m_out):
        return None
    return blk


def row_shard_alignment(m_out: int, *, hout_blk: int | None = None) -> int:
    """Return the exact row alignment unit dividing ``m_out`` for 0-bit row-block sharding."""
    if hout_blk is not None:
        if m_out % hout_blk != 0 or hout_blk % ROW_SHARD_TR != 0:
            raise ValueError(f"3D H_out block size {hout_blk} must divide m_out={m_out} and be a multiple of {ROW_SHARD_TR}")
        return int(hout_blk)
    if m_out % ROW_SHARD_ALIGN == 0:
        return ROW_SHARD_ALIGN
    if m_out % ROW_SHARD_TR == 0:
        return ROW_SHARD_TR
    raise ValueError(f"row-sharded dense linear m_out={m_out} is not divisible by {ROW_SHARD_TR}")


def compute_row_slices(
    m_out: int,
    n_slices: int,
    *,
    align: int = ROW_SHARD_ALIGN,
    min_slice_rows: int | None = None,
) -> list[tuple[int, int]]:
    """Deterministically partition ``[0, m_out)`` into ``<= n_slices`` balanced ``align``-aligned row slices."""
    if m_out <= 0 or (m_out % align) != 0:
        raise ValueError(f"compute_row_slices: m_out={m_out} must be a positive multiple of align={align}")
    n_blocks = m_out // align
    req = max(1, int(n_slices))
    if min_slice_rows is not None and min_slice_rows > align:
        min_blocks = math.ceil(int(min_slice_rows) / align)
        max_k = max(1, n_blocks // max(1, min_blocks))
    else:
        max_k = n_blocks
    k = max(1, min(req, n_blocks, max_k))
    base, rem = divmod(n_blocks, k)
    slices: list[tuple[int, int]] = []
    cur = 0
    for i in range(k):
        nb_i = base + (1 if i < rem else 0)
        nxt = cur + nb_i * align
        slices.append((cur, nxt))
        cur = nxt
    assert cur == m_out and len(slices) == k
    return slices


def plan_row_sharded_dense_tasks(
    entries: list[dict],
    *,
    stage: int,
    n_gpus: int,
    min_rows: int = ROW_SHARD_MIN_ROWS,
) -> list[dict]:
    """Build LPT-ordered dense tasks with exact row-block sharding for wide shardable linears.

    - When ``n_gpus < 2`` or no shardable linear has ``m >= min_rows``, preserves exact unsplit grouping
      and code-aware LPT ordering.
    - When ``n_gpus >= 2``, wide 1-sided linears and wide 3D block-diagonal 2-sided linears (``m >= min_rows``)
      are split into balanced ``align``-aligned row slices targeting ``>= 2 * n_gpus`` heavy tasks so all
      4-8 GPUs stay saturated with minimal tail bubble.
    - Full dense 2D ``H_out`` linears (``two=True`` and ``hout_blk is None``) are NEVER split and stay
      100% atomic, scheduled largest-first (LPT).
    """
    if not entries:
        return []

    n_g = max(1, int(n_gpus))
    wide_idx: set[int] = set()
    if n_g >= 2:
        for ei, e in enumerate(entries):
            two = bool(e["two"])
            hout_blk = e.get("hout_blk")
            shardable = (not two) or (hout_blk is not None)
            if not shardable:
                continue
            m_out = int(e["m"])
            if m_out < int(min_rows):
                continue
            align = row_shard_alignment(m_out, hout_blk=hout_blk)
            if m_out // align >= 2:
                wide_idx.add(ei)

    groups: list[dict] = []
    one_groups: dict = {}

    # Compute slice counts for wide shardable linears so total heavy tasks >= 2 * n_gpus
    slice_counts: dict[int, int] = {}
    if wide_idx:
        target_heavy = max(2 * n_g, len(wide_idx) * 2)
        total_wide_cost = sum(max(1, int(entries[ei]["cost"])) for ei in wide_idx)
        # Keep each slice large enough to saturate GPU SMs while scaling cleanly to 4-8 GPUs
        for ei in sorted(wide_idx):
            e = entries[ei]
            m_out = int(e["m"])
            align = row_shard_alignment(m_out, hout_blk=e.get("hout_blk"))
            min_sl = max(align, min(1024, max(align, int(min_rows) // 4)))
            max_sl = max(1, m_out // min_sl)
            prop = int(round(target_heavy * (max(1, int(e["cost"])) / float(max(1, total_wide_cost)))))
            k_i = max(2, min(max_sl, prop))
            slice_counts[ei] = k_i

    for ei, e in enumerate(entries):
        name = e["name"]
        leader = e["leader"]
        numel = int(e["numel"])
        cost = int(e["cost"])
        two = bool(e["two"])
        first_idx = int(e["first_idx"])
        hout_blk = e.get("hout_blk")

        if ei in wide_idx:
            m_out = int(e["m"])
            n_in = int(e["n"])
            align = row_shard_alignment(m_out, hout_blk=hout_blk)
            min_sl = max(align, min(1024, max(align, int(min_rows) // 4)))
            slices = compute_row_slices(m_out, slice_counts[ei], align=align, min_slice_rows=min_sl)
            if len(slices) >= 2:
                k_sl = len(slices)
                for si, (r0, r1) in enumerate(slices):
                    rows_i = r1 - r0
                    sl_numel = rows_i * n_in
                    sl_cost = max(1, (cost * rows_i + m_out - 1) // m_out)
                    groups.append({
                        "names": [name],
                        "leaders": [leader],
                        "numel": sl_numel,
                        "cost": sl_cost,
                        "first_idx": first_idx,
                        "slice_idx": si,
                        "num_slices": k_sl,
                        "row_range": [int(r0), int(r1)],
                        "full_rows": m_out,
                        "two": two,
                        "hout_blk": hout_blk,
                    })
                continue

        if two:
            groups.append({
                "names": [name],
                "leaders": [leader],
                "numel": numel,
                "cost": cost,
                "first_idx": first_idx,
                "slice_idx": 0,
                "two": True,
                "hout_blk": hout_blk,
            })
        else:
            gkey = (e["key"], e["batch_key"])
            grp = one_groups.get(gkey)
            if grp is None:
                grp = {
                    "names": [name],
                    "leaders": [leader],
                    "numel": numel,
                    "cost": cost,
                    "first_idx": first_idx,
                    "slice_idx": 0,
                    "two": False,
                    "hout_blk": None,
                }
                one_groups[gkey] = grp
                groups.append(grp)
            else:
                grp["names"].append(name)
                if leader not in grp["leaders"]:
                    grp["leaders"].append(leader)
                grp["numel"] += numel
                grp["cost"] += cost

    # Strict LPT largest-first ordering (with deterministic tie-break by layer order + slice index)
    groups.sort(key=lambda g: (-g["cost"], -g["numel"], g["first_idx"], g.get("slice_idx", 0)))
    tasks: list[dict] = []
    for ti, g in enumerate(groups):
        rr = g.get("row_range")
        if rr is not None:
            tag = f"d{stage:02d}_{ti:04d}_r{rr[0]:06d}_{rr[1]:06d}"
        else:
            tag = f"d{stage:02d}_{ti:04d}"
        t = {
            "tag": tag,
            "names": list(g["names"]),
            "leaders": list(g["leaders"]),
            "numel": int(g["numel"]),
            "cost": int(g["cost"]),
            "two": bool(g["two"]),
        }
        if rr is not None:
            t["row_range"] = [int(rr[0]), int(rr[1])]
            t["full_rows"] = int(g["full_rows"])
            t["slice_idx"] = int(g["slice_idx"])
            t["num_slices"] = int(g["num_slices"])
        if g.get("hout_blk") is not None:
            t["hout_blk"] = int(g["hout_blk"])
        tasks.append(t)
    return tasks


def validate_loaded_dense_part(mt: dict, part: dict) -> None:
    """Loudly validate a resumed dense shard part against its manifest task spec (catches tampered/corrupt slices)."""
    if not isinstance(part, dict) or not isinstance(part.get("records"), list) or not isinstance(part.get("stats"), dict):
        raise ValueError(f"dense shard {mt.get('tag')}: corrupt part payload (missing records/stats)")
    rr = mt.get("row_range")
    if rr is None:
        return
    r0, r1 = int(rr[0]), int(rr[1])
    full_rows = int(mt["full_rows"])
    expect_rows = r1 - r0
    tensor_recs = [r for r in part["records"] if isinstance(r, (PackedTensor, Plain8Tensor))]
    if len(tensor_recs) != 1:
        raise ValueError(
            f"dense row-shard {mt['tag']}: expected exactly 1 tensor record, got {len(tensor_recs)}"
        )
    rec = tensor_recs[0]
    if int(rec.shape[0]) != expect_rows:
        raise ValueError(
            f"dense row-shard {mt['tag']}: tensor rows {rec.shape[0]} != expected slice height {expect_rows}"
        )
    unit = rec.name[:-len(".weight")] if rec.name.endswith(".weight") else rec.name
    st = part["stats"].get(unit)
    meta = st.get("_row_slice") if isinstance(st, dict) else None
    if not isinstance(meta, dict):
        raise ValueError(f"dense row-shard {mt['tag']}: missing _row_slice metadata for {unit}")
    got_rr = meta.get("row_range")
    if got_rr != [r0, r1] or int(meta.get("full_rows", -1)) != full_rows:
        raise ValueError(
            f"dense row-shard {mt['tag']}: slice metadata {got_rr}/{meta.get('full_rows')} "
            f"!= manifest {[r0, r1]}/{full_rows}"
        )


def assemble_row_sliced_record(
    unit: str,
    name: str,
    slices: list[tuple[object, dict, torch.Tensor | None]],
    *,
    expected_num_slices: int | None = None,
) -> tuple[object, dict, torch.Tensor | None]:
    """Deterministically validate and concatenate row-sliced records of one dense linear into a single record.

    Refuses loudly on missing slices, overlapping/gapped ranges, mismatched dtypes/codes/rotations/shapes,
    non-finite scales, or runaway combined quantization error.
    """
    if not slices:
        raise ValueError(f"dense row-shard assembly for {unit}: no slices provided")

    annotated: list[tuple[int, int, int, object, dict, torch.Tensor | None]] = []
    full_rows_set: set[int] = set()
    for rec, st, orig_s in slices:
        meta = st.get("_row_slice") if isinstance(st, dict) else None
        if not isinstance(meta, dict) or "row_range" not in meta or "full_rows" not in meta:
            raise ValueError(f"dense row-shard assembly for {unit}: slice missing _row_slice metadata")
        rr = meta["row_range"]
        if not (isinstance(rr, (list, tuple)) and len(rr) == 2):
            raise ValueError(f"dense row-shard assembly for {unit}: invalid row_range {rr!r}")
        r0, r1 = int(rr[0]), int(rr[1])
        frows = int(meta["full_rows"])
        if r0 < 0 or r1 <= r0 or r1 > frows:
            raise ValueError(f"dense row-shard assembly for {unit}: out-of-bounds row_range [{r0}, {r1}) for {frows}")
        full_rows_set.add(frows)
        annotated.append((r0, r1, frows, rec, st, orig_s))

    if len(full_rows_set) != 1:
        raise ValueError(f"dense row-shard assembly for {unit}: conflicting full_rows {sorted(full_rows_set)}")
    full_rows = next(iter(full_rows_set))
    if expected_num_slices is not None and len(annotated) != int(expected_num_slices):
        raise ValueError(
            f"dense row-shard assembly for {unit}: got {len(annotated)} slices, expected {int(expected_num_slices)}"
        )

    annotated.sort(key=lambda x: (x[0], x[1]))
    cursor = 0
    for r0, r1, _, _, _, _ in annotated:
        if r0 != cursor:
            raise ValueError(
                f"dense row-shard assembly for {unit}: non-contiguous row slice [{r0}, {r1}) (expected start {cursor})"
            )
        cursor = r1
    if cursor != full_rows:
        raise ValueError(
            f"dense row-shard assembly for {unit}: slices cover {cursor} rows != full_rows {full_rows}"
        )

    rec0 = annotated[0][3]
    rec_cls = type(rec0)
    if rec_cls not in (PackedTensor, Plain8Tensor):
        raise ValueError(f"dense row-shard assembly for {unit}: unsupported record type {rec_cls.__name__}")
    n_in = int(rec0.shape[1])

    s_rows: list[torch.Tensor] = []
    out_negs: list[torch.Tensor] = []
    has_out_neg = rec0.out_neg is not None
    payloads: list[torch.Tensor] = []
    orig_parts: list[torch.Tensor] = []
    has_orig = annotated[0][5] is not None

    wmse_num = 0.0
    wmse_den = 0.0
    proxy_num = 0.0
    proxy_den = 0.0
    proxy2_num = 0.0
    proxy2_den = 0.0
    has_proxy2 = False
    sec_tot = 0.0

    for r0, r1, _, rec, st, orig_s in annotated:
        rows_i = r1 - r0
        if type(rec) is not rec_cls:
            raise ValueError(f"dense row-shard assembly for {unit}: mixed record types {rec_cls.__name__} vs {type(rec).__name__}")
        if (
            rec.name != rec0.name
            or int(rec.layer) != int(rec0.layer)
            or rec.role != rec0.role
            or int(rec.shape[0]) != rows_i
            or int(rec.shape[1]) != n_in
            or rec.sign_in != rec0.sign_in
            or int(rec.rot_in) != int(rec0.rot_in)
            or int(rec.rot_out) != int(rec0.rot_out)
        ):
            raise ValueError(f"dense row-shard assembly for {unit}: metadata/shape mismatch on slice [{r0}, {r1})")
        if rec.s_row.dtype != rec0.s_row.dtype or tuple(rec.s_row.shape) != (rows_i,):
            raise ValueError(
                f"dense row-shard assembly for {unit}: s_row shape/dtype {tuple(rec.s_row.shape)}/{rec.s_row.dtype} "
                f"!= expected ({rows_i},)/{rec0.s_row.dtype}"
            )
        if not bool(torch.isfinite(rec.s_row).all()):
            raise ValueError(f"dense row-shard assembly for {unit}: non-finite s_row in slice [{r0}, {r1})")
        s_rows.append(rec.s_row)

        if (rec.out_neg is not None) != has_out_neg:
            raise ValueError(f"dense row-shard assembly for {unit}: inconsistent out_neg presence across slices")
        if has_out_neg:
            if rec.out_neg.dtype != rec0.out_neg.dtype or tuple(rec.out_neg.shape) != (rows_i,):
                raise ValueError(
                    f"dense row-shard assembly for {unit}: out_neg shape {tuple(rec.out_neg.shape)} != ({rows_i},)"
                )
            out_negs.append(rec.out_neg)

        if rec_cls is PackedTensor:
            if rec.code != rec0.code:
                raise ValueError(f"dense row-shard assembly for {unit}: code mismatch across slices")
            if rows_i % ROW_SHARD_TR != 0 or n_in % ROW_SHARD_TR != 0:
                raise ValueError(f"dense row-shard assembly for {unit}: packed slice shape {(rows_i, n_in)} not tile-aligned")
            if rec.states.dtype != rec0.states.dtype or rec.states.ndim != 3:
                raise ValueError(f"dense row-shard assembly for {unit}: states dtype/ndim mismatch on slice [{r0}, {r1})")
            if int(rec.states.shape[0]) != rows_i // ROW_SHARD_TR or int(rec.states.shape[1]) != n_in // ROW_SHARD_TR or int(rec.states.shape[2]) != int(rec0.states.shape[2]):
                raise ValueError(
                    f"dense row-shard assembly for {unit}: states shape {tuple(rec.states.shape)} "
                    f"!= expected ({rows_i // ROW_SHARD_TR}, {n_in // ROW_SHARD_TR}, {rec0.states.shape[2]})"
                )
            payloads.append(rec.states)
        elif rec_cls is Plain8Tensor:
            if rec.u8.dtype != torch.uint8 or tuple(rec.u8.shape) != (rows_i, n_in):
                raise ValueError(
                    f"dense row-shard assembly for {unit}: u8 shape/dtype {tuple(rec.u8.shape)}/{rec.u8.dtype} "
                    f"!= expected ({rows_i}, {n_in})/uint8"
                )
            payloads.append(rec.u8)
        else:
            if rec.u6.dtype != torch.uint8 or tuple(rec.u6.shape) != (rows_i, n_in):
                raise ValueError(
                    f"dense row-shard assembly for {unit}: u6 shape/dtype {tuple(rec.u6.shape)}/{rec.u6.dtype} "
                    f"!= expected ({rows_i}, {n_in})/uint8"
                )
            payloads.append(rec.u6)

        if (orig_s is not None) != has_orig:
            raise ValueError(f"dense row-shard assembly for {unit}: inconsistent orig tensor presence across slices")
        if has_orig:
            if tuple(orig_s.shape) != (rows_i, n_in):
                raise ValueError(f"dense row-shard assembly for {unit}: orig shape {tuple(orig_s.shape)} != ({rows_i}, {n_in})")
            orig_parts.append(orig_s)

        meta = st["_row_slice"]
        wmse_num += float(meta["wmse_num"])
        wmse_den += float(meta["wmse_den"])
        proxy_num += float(meta["proxy_num"])
        proxy_den += float(meta["proxy_den"])
        if "proxy2_num" in meta and "proxy2_den" in meta:
            has_proxy2 = True
            proxy2_num += float(meta["proxy2_num"])
            proxy2_den += float(meta["proxy2_den"])
        sec_tot += float(st.get("sec", 0.0))

    s_full = torch.cat(s_rows, dim=0).contiguous()
    out_neg_full = torch.cat(out_negs, dim=0).contiguous() if has_out_neg else None
    payload_full = torch.cat(payloads, dim=0).contiguous()
    orig_full = torch.cat(orig_parts, dim=0).contiguous() if has_orig else None

    wmse = float(wmse_num / max(wmse_den, 1e-30))
    proxy = 0.0 if proxy_den <= 0.0 and proxy_num <= 0.0 else (
        float("inf") if proxy_den <= 0.0 else float(proxy_num / proxy_den)
    )
    if (not (math.isfinite(proxy) and math.isfinite(wmse))) or (wmse > 1.0 and proxy > 1.0):
        raise ValueError(
            f"{unit}: runaway quantization error across assembled row slices "
            f"(wmse={wmse:.4g}, proxy={proxy:.4g}); refusing to write damaged tensor"
        )

    st0 = {k: v for k, v in annotated[0][4].items() if k != "_row_slice"}
    st_full = dict(st0)
    st_full["shape"] = [full_rows, n_in]
    st_full["proxy"] = proxy
    st_full["wmse"] = wmse
    st_full["sec"] = sec_tot
    if has_proxy2:
        st_full["proxy2"] = float(proxy2_num / max(proxy2_den, 1e-30))

    common = dict(
        name=rec0.name,
        layer=rec0.layer,
        shape=(full_rows, n_in),
        s_row=s_full,
        sign_in=rec0.sign_in,
        rot_in=rec0.rot_in,
        out_neg=out_neg_full,
        rot_out=rec0.rot_out,
        role=rec0.role,
        stats=st_full,
    )
    if rec_cls is PackedTensor:
        rec_full = PackedTensor(code=rec0.code, states=payload_full, **common)
    else:
        rec_full = Plain8Tensor(u8=payload_full, **common)
    return rec_full, st_full, orig_full

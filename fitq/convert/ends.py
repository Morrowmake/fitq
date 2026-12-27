# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""The two ends of the model: output layer and embedding.

- Output layer, default `--head plain8`: one plain 8-bit copy: u8 per weight
  (q = u - 128), fp16 scale per vocabulary row = fp16(absmax / 127), rounded with LDLQ on the head Hessian
  H = E[x x^T] of the final-norm output over the base text rows; input Hadamard rotation (key 'head.in'), rot_out = 1
  (no output rotation, no output signs).
  `--head plain6`: the same LDLQ with the plain 6-bit kind (u6, fp16 scale per row = fp16(absmax / 31),
  fitq.convert.quantizers.Plain6Quantizer) as a `plain6` record.
  `--head packed4` or `--head CODE[:EFFORT]`: the same LDLQ, one-sided, with that packed code (packed4 = the file's
  4-bit code at its default effort: t4 in FITQ 1.0) as a `packed` record, rot_out = 1.
  Rows are rounded in chunks of `head_chunk` rows (rows are independent given H; the chunk size is recorded); every
  chunk is saved when done (`store`), so the output layer resumes inside itself across jobs with the same result.
- Embedding: int8 rows by default (fitq.format.tables.int8_rows: fp16 scale = absmax / 127, round-to-nearest-even,
  |q| <= 127, stored u = q + 128); `emb_rec` = the record of another `--embedding` storage (int6row, exact, or
  rows in any code: packed4row / packedrow, made by fitq.convert.driver's embedding_record).
"""
from __future__ import annotations

import torch

from fitq.convert.capture import _mm32
from fitq.convert.quantizers import Plain8Quantizer
from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector
from fitq.convert.rounding import ldlq, precompute_ldlq
from fitq.format.tables import int8_rows
from fitq.convert.twosided import Item, _Capture, round_items


@torch.no_grad()
def head_hessian_sums(arch, stream, parity: int, bs: int, dev, *, sidecar_store=None) -> tuple[torch.Tensor, int]:
    """the head Hessian's raw sum S = sum x x^T over every row's final-norm output (fp64) and its token count n;
    H = S / n (head_hessian). The sum is what is kept (save_head_hessian): more rows can be added to it later.

    Uses exact BF16xBF16->FP32 Tensor Core products (_mm32) with FP64 cross-batch accumulation on CUDA BF16
    (16x-200x faster than FP64 DGEMM) and stream_reader prefetching when stream is file-backed."""
    import contextlib

    D = arch.D
    H = torch.zeros(D, D, dtype=torch.float64, device=dev)
    n = 0
    use_tc = torch.device(dev).type == "cuda"

    vm_all = getattr(stream, "valid_mask", None)

    def _accum(chunk: torch.Tensor, vm_chunk: torch.Tensor | None = None) -> None:
        nonlocal H, n
        x = arch.final(chunk)
        if use_tc and x.dtype == torch.bfloat16:
            from fitq.convert.syrk import syrk_gram
            X2 = x.reshape(-1, D)
            if vm_chunk is not None:
                X2 = X2[vm_chunk.reshape(-1).to(X2.device, dtype=torch.bool)]
                if X2.shape[0] == 0:
                    return
            H.add_(syrk_gram(X2))
            n += int(X2.shape[0])
        else:
            X = x.reshape(-1, D)
            if vm_chunk is not None:
                X = X[vm_chunk.reshape(-1).to(X.device, dtype=torch.bool)]
                if X.shape[0] == 0:
                    return
            X = X.double()
            H += X.T @ X
            n += int(X.shape[0])

    if hasattr(stream, "path") and callable(stream.path):
        from fitq.convert.runtime.sidecar import stream_seq_lens_for_io
        from fitq.convert.runtime.streamio import stream_reader, stream_valid_seq_lens

        use_sc = sidecar_store is not None and stream.name in getattr(sidecar_store, "plans", {})
        sl_h = stream_seq_lens_for_io(stream) if use_sc else stream_valid_seq_lens(stream)
        step_final = len(arch.schedule)
        seq_full = int(stream.ids.shape[1]) if hasattr(stream, "ids") else int(stream.h[parity].shape[1])
        with (
            stream_reader(stream, parity, bs, dev, seq_lens=sl_h) as rdr,
            (
                sidecar_store.open_step(stream.name, step_final, bs, dev, seq_lens=sl_h, skip_writers=True)
                if use_sc
                else contextlib.nullcontext()
            ) as step_io,
        ):
            for _i0, _i1, chunk, _h in rdr:
                vm_c = vm_all[_i0:_i1] if vm_all is not None else None
                if vm_c is not None and int(chunk.shape[1]) < int(vm_c.shape[1]):
                    vm_c = vm_c[:, : int(chunk.shape[1])]
                if step_io is not None:
                    sc_in = step_io.next_inputs(int(chunk.shape[1]))
                    with arch.bind_sidecar(sc_in, None, seq_full, valid_mask=vm_c):
                        _accum(chunk, vm_c)
                else:
                    _accum(chunk, vm_c)
    else:
        for i in range(0, stream.N, bs):
            _accum(stream.h[parity][i:i + bs].to(dev), vm_all[i:i + bs] if vm_all is not None else None)
    return H, max(1, n)


@torch.no_grad()
def run_mtp_stream(
    arch,
    mtp_mod,
    stream,
    parity: int,
    row_bs: int,
    dev,
    *,
    hooks,
    recd=None,
    sidecar_store=None,
) -> None:
    """Feed one trunk-output stream through the MTP block, binding terminal sidecars if configured."""
    import contextlib

    use_sc = sidecar_store is not None and stream.name in getattr(sidecar_store, "plans", {})
    step_final = len(arch.schedule)
    seq_full = int(stream.ids.shape[1])
    with (
        sidecar_store.open_step(stream.name, step_final, row_bs, dev, skip_writers=True)
        if use_sc
        else contextlib.nullcontext()
    ) as step_io:
        for i in range(0, stream.N, row_bs):
            rows = slice(i, min(stream.N, i + row_bs))
            vm_raw = stream.valid_mask[rows] if getattr(stream, "valid_mask", None) is not None else None
            vm_mtp = (vm_raw[:, :-1] & vm_raw[:, 1:]) if (vm_raw is not None and vm_raw.shape[1] > 1) else vm_raw
            hooks.valid_mask = vm_mtp
            hooks.reset_call()
            if recd is not None:
                recd.valid_mask = vm_mtp
            if step_io is not None:
                sc_in = step_io.next_inputs(seq_full)
                with arch.bind_sidecar(sc_in, None, seq_full, valid_mask=vm_raw):
                    h_mtp = arch.mtp_input(stream.h[parity][rows].to(dev))
            else:
                h_mtp = arch.mtp_input(stream.h[parity][rows].to(dev))
            arch.run_mtp(mtp_mod, h_mtp, stream.ids[rows].to(dev))


HEAD_HESSIAN_NAME = "head_hessian.pt"


def save_head_hessian(work_dir, S: torch.Tensor, n: int, rows: int, seq_len: int | None, log) -> None:
    """Keep the head Hessian next to the work directory's other inputs so subsequent runs can reuse it cleanly.
    Stores {He, Ho, ne, no, rows, stride, D, ...} with He = S, Ho = 0, ne = n, no = 0.
    Written once, atomically; an existing file is never replaced."""
    from pathlib import Path
    import os
    p = Path(work_dir) / HEAD_HESSIAN_NAME
    if p.exists():
        return
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    try:
        torch.save(dict(He=S.double().cpu(), Ho=torch.zeros_like(S, dtype=torch.float64, device="cpu"), ne=int(n), no=0,
                        rows=int(rows), stride=1, rows_of=int(rows), seq_len=seq_len, D=int(S.shape[0]),
                        split_rel_frobenius=None, split_norm_ratio=None, text_id=None, ids_sha256=None,
                        source="fitq.convert.ends.convert_ends (single sum over every base row)"), tmp)
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    log(f"  head Hessian kept: {p} ({int(n)} tokens)")


@torch.no_grad()
def _head_precompute(Hq: torch.Tensor, damp: float, head_choice):
    """Precompute shared LDLQ Cholesky factor for lm_head chunks (bit-exact)."""
    if head_choice is None:
        return precompute_ldlq(Hq, damp, 1, "lm_head")
    q_probe = head_choice.quantizer("lm_head")
    res = precompute_ldlq(Hq, damp, q_probe.block_cols, "lm_head")
    del q_probe
    return res


@torch.no_grad()
def _round_head_chunk(
    W_full: torch.Tensor,
    r0: int,
    head_chunk: int,
    U,
    Hq: torch.Tensor,
    Hd: torch.Tensor,
    head_chol,
    head_choice,
    ctx,
    a,
    dev,
    *,
    n_tok: int = 0,
) -> dict:
    """Round one [r0:r0+head_chunk] slice of lm_head (100% bit-identical to serial convert_ends)."""
    Din = int(W_full.shape[1])
    Wc = W_full[r0:r0 + head_chunk].to(dev, torch.float32)
    Wr = U.fwd(Wc.double()).float()                     # W U^T row-wise (rot_out = 1)
    fp32_s = bool(getattr(ctx, "fp32_scales", False))
    use_srow_refit = bool(fp32_s and int(n_tok) >= 2048)
    s_dt = torch.float32 if fp32_s else torch.float16
    if head_choice is None:
        q = Plain8Quantizer("lm_head", fp32_scales=fp32_s)
        cap = _Capture(q, Wr.shape[0], Din)
        Q = ldlq(Wr, Hq, q, damp=ctx.damp, lazy=ctx.lazy, what="lm_head", precomputed=head_chol, inplace=True)
        got = dict(codes=cap.u8.cpu(), s=q.s.view(-1).to(s_dt).cpu())
    elif head_chol is not None:
        q = head_choice.quantizer("lm_head", fp32_scales=fp32_s, srow_refit=use_srow_refit)
        cap = _Capture(q, Wr.shape[0], Din)
        Q = ldlq(Wr, Hq, q, damp=ctx.damp, lazy=ctx.lazy, what="lm_head", precomputed=head_chol, inplace=True)
        st_dtype = torch.int64 if getattr(head_choice.pm, "is_split", False) else torch.int32
        got = dict(codes=cap.states.to(st_dtype).cpu(), s=q.s.view(-1).to(s_dt).cpu())
    else:
        q = head_choice.quantizer("lm_head", fp32_scales=fp32_s, srow_refit=use_srow_refit)
        r = round_items([Item(name="lm_head", W=Wr, H=Hq, q=q, consume_w=True)],
                        damp=ctx.damp, lazy=ctx.lazy)["lm_head"]
        Q = r.Q
        st_dtype = torch.int64 if getattr(head_choice.pm, "is_split", False) else torch.int32
        got = dict(codes=r.states.to(st_dtype).cpu(), s=r.s.to(s_dt).cpu())
    Qo = U.inv(Q.double()).float()
    dW = Wc - Qo
    got.update(err_num=float(((dW @ Hd) * dW).sum()), err_den=float(((Wc @ Hd) * Wc).sum()))
    return got


@torch.no_grad()
def work_head_chunks(arch, ctx, a, head_choice, store, head_cap_dir, sig: str, log, who: str = "worker") -> bool:
    """Card worker helper: claim and round open lm_head row chunks posted under `head_cap_dir`."""
    import json
    import time
    from pathlib import Path

    d = Path(head_cap_dir)
    mp = d / "manifest.json"
    if not mp.is_file():
        return False
    try:
        man = json.loads(mp.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if man.get("sig") != sig:
        return False
    from fitq.convert.runtime.workers import is_claimable

    keys = list(man.get("keys") or [])
    head_chunk = int(man["head_chunk"])
    open_keys = [
        k for k in keys
        if is_claimable(store.dir / f"{k}.claim", store.dir / f"{k}.pt")
    ]
    if not open_keys:
        return False
    in_p = d / "head.in.pt"
    if not in_p.is_file():
        return False
    try:
        inp = torch.load(in_p, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        return False
    dev = ctx.device
    Hq = inp["Hq"].to(dev)
    Hd = inp["Hd"].to(dev)
    n_tok = int(inp.get("n_tok", 0))
    del inp
    W = arch.head_weight()
    Din = int(W.shape[1])
    U = ctx.rots.get("HEAD.in.lm_head", Din)
    head_chol = _head_precompute(Hq, ctx.damp, head_choice)
    did = False
    try:
        for key in open_keys:
            if not mp.is_file():
                break
            if (store.dir / f"{key}.pt").exists():
                continue
            if not store.claim(key) or (store.dir / f"{key}.pt").exists():
                continue
            r0 = int(key[len("rows"):])
            t0 = time.time()
            store.before()
            got = _round_head_chunk(W, r0, head_chunk, U, Hq, Hd, head_chol, head_choice, ctx, a, dev, n_tok=n_tok)
            store.save(key, got)
            log(f"{who}: HEAD chunk {key} ({time.time() - t0:.1f}s)")
            did = True
    finally:
        del Hq, Hd, head_chol, W
        if str(dev).startswith("cuda"):
            torch.cuda.empty_cache()
    return did


@torch.no_grad()
def convert_ends(arch, stream, parity: int, ctx, a, log, head_choice=None, store=None, emb_rec=None,
                 *, head_cap_dir=None, sig: str | None = None, long_stream=None, long_bs: int = 1,
                 sidecar_store=None) -> dict:
    """head_choice: None = plain 8-bit head, 'plain6' = plain 6-bit head, else the fitq.format.codes.CodeChoice of a packed
    head. store: the chunk store of the output layer (load(key) / before() / save(key, obj), as the layers'
    ChunkStore; when SharedChunkStore with `head_cap_dir` + `sig`, row chunks are shared with `--worker` GPUs)."""
    import json
    import os
    import shutil
    from pathlib import Path

    dev = ctx.device
    records, stats = [], {}
    W = arch.head_weight()
    V, Din = W.shape
    if head_choice in ("int8row", "exact"):
        if head_choice == "int8row":
            h_rec, _ = int8_rows(arch.st.head_name, W, role="head")
            log(f"  output layer: int8row (non-rotated per-row int8), shape [{V}, {Din}]")
        else:
            h_rec = ExactTensor(name=arch.st.head_name, tensor=W.cpu(), role="head")
            log(f"  output layer: exact ({W.dtype}), shape [{V}, {Din}]")
        records.append(h_rec)
        stats["lm_head"] = dict(role="head", shape=[V, Din], kind=head_choice, tied=arch.tied, source=arch.head_name)
        if emb_rec is None:   # the default: int8 rows
            emb_rec, _ = int8_rows(arch.st.embedding_name, arch.ck.get(arch.st.embedding_name))
        records.append(emb_rec)
        ekind = getattr(emb_rec, "kind", "exact")
        stats["embed_tokens"] = dict(role="embedding", shape=list(getattr(emb_rec, "shape", None) or emb_rec.tensor.shape),
                                     **({} if ekind == "int8row" else {"kind": ekind}))
        code = (emb_rec.code or {}).get("code") if ekind == "packedrow" else None
        log(f"  embedding: {ekind}" + (f" ({code})" if code else ""))
        return {"records": records, "stats": stats}
    if V % 16 != 0 or Din % 16 != 0:
        hlbl = "plain8" if head_choice is None else getattr(head_choice, "name", head_choice)
        raise ValueError(
            f"--head {hlbl}: lm_head shape {(V, Din)} is not divisible by 16 "
            f"(required for plain8/plain6/packed codes); use --head int8row or --head exact"
        )
    U = ctx.rots.get("HEAD.in.lm_head", Din)     # input-rotation key of the output layer ('.in.' key; sign record)
    if U.b > 1:
        records.append(SignVector(key="HEAD.in.lm_head", neg=(U.signs < 0).cpu(), block=U.b))
    Hq = Hd = None   # the head Hessian: computed only when a row chunk is still to round (a resumed write needs none)
    head_chol = None # S1: precomputed (dead, U, Ubinv) shared across all V / head_chunk chunks (bit-exact!)
    n_tok_head = 0
    claim = getattr(store, "claim", None)
    sharded = claim is not None and head_cap_dir is not None and sig is not None
    r0s = list(range(0, V, a.head_chunk))
    keys = [f"rows{r0:07d}" for r0 in r0s]

    def _ensure_hessian():
        nonlocal Hq, Hd, head_chol, n_tok_head
        if Hq is not None:
            return
        if stream is None:
            raise RuntimeError(
                "lm_head Hessian requires input stream, but streams/ is unavailable "
                "(HEAD.done exists yet one or more work/layers/HEAD.parts/*.pt chunks are missing)"
            )
        S, n_tok = head_hessian_sums(arch, stream, parity, a.calib_bs, dev, sidecar_store=sidecar_store)
        if long_stream is not None:
            S_l, n_l = head_hessian_sums(arch, long_stream, parity, max(1, int(long_bs)), dev, sidecar_store=sidecar_store)
            S = S + S_l
            n_tok = int(n_tok) + int(n_l)
        n_tok_head = int(n_tok)
        if getattr(a, "work_dir", None):   # tests and tools call convert_ends without a work directory
            save_head_hessian(a.work_dir, S, n_tok, stream.N, None, log)
        H = (S / n_tok).float()
        Hq = U.fwd(U.fwd(H.double()).T).T.float().to(dev)
        Hd = H.to(dev)
        del H, S
        head_chol = _head_precompute(Hq, ctx.damp, head_choice)

    parts_by_key: dict[str, dict] = {}
    if sharded and len(r0s) > 1 and any(store.load(k) is None for k in keys):
        _ensure_hessian()
        hcap = Path(head_cap_dir)
        hcap.mkdir(parents=True, exist_ok=True)
        in_p = hcap / "head.in.pt"
        in_tmp = hcap / f"head.in.{os.getpid()}.tmp"
        torch.save({"Hq": Hq.cpu(), "Hd": Hd.cpu(), "n_tok": n_tok_head}, in_tmp)
        os.replace(in_tmp, in_p)
        man_p = hcap / "manifest.json"
        man_tmp = hcap / f"manifest.{os.getpid()}.tmp"
        man_tmp.write_text(json.dumps({"sig": sig, "head_chunk": int(a.head_chunk), "V": int(V), "Din": int(Din),
                                       "keys": keys}))
        os.replace(man_tmp, man_p)
        deferred: list[tuple[int, str]] = []
        try:
            for r0, key in zip(r0s, keys):
                got = store.load(key)
                if got is not None:
                    parts_by_key[key] = got
                    continue
                if claim(key) and store.load(key) is None:
                    store.before()
                    got = _round_head_chunk(W, r0, a.head_chunk, U, Hq, Hd, head_chol, head_choice, ctx, a, dev, n_tok=n_tok_head)
                    store.save(key, got)
                    parts_by_key[key] = got
                else:
                    deferred.append((r0, key))
            for r0, key in deferred:
                got_list = store.wait(key, [key], poll_sec=1.0)
                if got_list is None:
                    store.before()
                    got = _round_head_chunk(W, r0, a.head_chunk, U, Hq, Hd, head_chol, head_choice, ctx, a, dev, n_tok=n_tok_head)
                    store.save(key, got)
                    parts_by_key[key] = got
                else:
                    parts_by_key[key] = got_list[0]
        finally:
            shutil.rmtree(hcap, ignore_errors=True)
        parts = [parts_by_key[k] for k in keys]
    else:
        parts = []
        for r0, key in zip(r0s, keys):
            got = store.load(key) if store is not None else None
            if got is None:
                _ensure_hessian()
                if store is not None:
                    store.before()
                got = _round_head_chunk(W, r0, a.head_chunk, U, Hq, Hd, head_chol, head_choice, ctx, a, dev, n_tok=n_tok_head)
                if store is not None:
                    store.save(key, got)
            parts.append(got)
    codes, s_row = torch.cat([p["codes"] for p in parts]), torch.cat([p["s"] for p in parts])
    err_num, err_den = sum(p["err_num"] for p in parts), sum(p["err_den"] for p in parts)
    kind = "plain8" if head_choice is None else "packed"
    st = dict(role="head", shape=[V, Din], proxy=err_num / max(err_den, 1e-30), head_chunk=a.head_chunk,
              tied=arch.tied, source=arch.head_name, kind=kind)
    stats["lm_head"] = st
    common = dict(name=arch.st.head_name, layer=-1, shape=(V, Din), s_row=s_row,
                  sign_in=("HEAD.in.lm_head" if U.b > 1 else None), rot_in=U.b,
                  out_neg=None, rot_out=1, role="head", stats=st)
    if head_choice is None:
        records.append(Plain8Tensor(u8=codes, **common))
    else:
        records.append(PackedTensor(code=head_choice.describe(), states=codes, **common))
    what = "plain 8-bit" if kind == "plain8" else head_choice.name + " (packed)"
    log(f"  output layer: {what}, LDLQ on the head Hessian, proxy {st['proxy']:.4g}")
    if emb_rec is None:   # the default: int8 rows
        emb_rec, _ = int8_rows(arch.st.embedding_name, arch.ck.get(arch.st.embedding_name))
    records.append(emb_rec)
    kind = getattr(emb_rec, "kind", "exact")   # a TableRowsTensor's kind, or an ExactTensor (--embedding exact)
    stats["embed_tokens"] = dict(role="embedding", shape=list(getattr(emb_rec, "shape", None) or emb_rec.tensor.shape),
                                 **({} if kind == "int8row" else {"kind": kind}))
    code = (emb_rec.code or {}).get("code") if kind == "packedrow" else None
    log(f"  embedding: {kind}" + (f" ({code})" if code else ""))
    return {"records": records, "stats": stats}

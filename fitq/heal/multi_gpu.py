# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU-staged multi-GPU data-parallel FITQ 2.0 FP32 ``s_row`` healing.

Architecture:
  - Spawns ``N`` isolated worker processes (1 per GPU), each pinned to a single physical GPU via
    ``CUDA_VISIBLE_DEVICES`` set *before* importing ``torch`` so direct GPU-to-GPU P2P and NCCL
    are never invoked (safe on PLX switches and heterogeneous PCIe topologies).
  - Shards BF16 TeacherCache extraction across all ``N`` GPUs (``N``x speedup).
  - Shards validation passes across all ``N`` GPUs (``N``x speedup).
  - Reduces tiny FP32 ``s_row`` gradients (14–128 MB) strictly in CPU shared memory in deterministic
    fixed rank order ``0 + 1 + ... + N-1``, keeping bit-exact parameter & AdamW parity across ranks.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import time
import traceback
from typing import Any


def _compute_stream_layer_sync_flags(
    peer_plans: list[dict[str, Any]],
    *,
    batch_rows: int,
    world_size: int,
    n_train_rows: int,
    all_train_rows_nonempty: bool = True,
) -> tuple[bool, bool, bool]:
    """Return ``(train_sync, val_sync, guard_val_sync)`` only when all ranks agree on exact layer call counts."""
    if world_size <= 1 or not peer_plans or not all(bool(p.get("stream")) for p in peer_plans):
        return False, False, False
    same_micro = len({int(p["micro_bs"]) for p in peer_plans}) == 1
    same_ckpt = len({tuple(bool(c) for c in p["ckpt"]) for p in peer_plans}) == 1
    train_sync = bool(
        same_micro
        and same_ckpt
        and all_train_rows_nonempty
        and int(batch_rows) > 0
        and int(n_train_rows) >= int(batch_rows)
        and (int(batch_rows) % int(world_size) == 0)
    )
    val_sync = len({int(p["val_iters"]) for p in peer_plans}) == 1 and int(peer_plans[0]["val_iters"]) > 0
    gval_sync = len({int(p["gval_iters"]) for p in peer_plans}) == 1 and int(peer_plans[0]["gval_iters"]) > 0
    return train_sync, val_sync, gval_sync


def _row_ranges(n_total: int, world_size: int) -> list[tuple[int, int]]:
    base = n_total // world_size
    rem = n_total % world_size
    out: list[tuple[int, int]] = []
    cur = 0
    for r in range(world_size):
        sz = base + (1 if r < rem else 0)
        out.append((cur, cur + sz))
        cur += sz
    return out


def _dp_worker_main(
    rank: int,
    world_size: int,
    gpu_id: str,
    orig_dir_s: str,
    quant_dir_s: str,
    tcache_path_s: str,
    tcache_inputs_s: str | None,
    work_dir_s: str,
    run_id: str,
    cfg_dict: dict[str, Any],
    barrier: Any,
    result_queue: Any,
) -> None:
    """Isolated 1-GPU worker process. Sets ``CUDA_VISIBLE_DEVICES`` BEFORE importing ``torch``."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    shm_grads = None
    shm_sum = None
    healer = None
    offload_q_dir = Path(work_dir_s) / f"heal_offload_q_{run_id}"
    tcache_shx_dir = Path(work_dir_s) / f"tcache_shx_{run_id}"
    try:
        import gc
        import hashlib
        import numpy as np
        import torch

        from fitq.convert.runtime.compat import disable_matmul_tf32
        from fitq.convert.shared_experts import cleanup_shared_experts_at, resolve_shared_experts_store
        from fitq.heal.engine import (
            Fitq2SRowHealer,
            HealConfig,
            aggregate_val_shards,
            assemble_teacher_cache,
            compute_teacher_ref_activations_shard,
            plan_vram_config,
            run_controls_abc,
            train_srow_healing,
        )
        from fitq.heal.teacher import load_teacher_cache, save_teacher_cache

        disable_matmul_tf32()
        orig_p = Path(orig_dir_s)
        quant_p = Path(quant_dir_s)
        tcache_p = Path(tcache_path_s)
        work_p = Path(work_dir_s)
        cfg = HealConfig(**cfg_dict)
        if cfg.trust_remote_code:
            os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)

        # ------------------------------------------------------------------
        # Phase 1: Sharded TeacherCache extraction across all N GPUs
        # (with SharedExpertStore so N ranks share ONE read-only expert layer)
        # ------------------------------------------------------------------
        if tcache_inputs_s is not None and not tcache_p.is_file():
            inp = torch.load(tcache_inputs_s, weights_only=False)
            all_ids = inp["all_ids"]
            all_sm = inp["all_sm"]
            ranges = _row_ranges(int(all_ids.shape[0]), world_size)
            r0, r1 = ranges[rank]
            shard_p = work_p / f"tcache_shard_{run_id}_r{rank}.pt"
            tcache_shx_sig = hashlib.sha256(f"tcache:{run_id}:{orig_p}".encode("utf-8")).hexdigest()[:24]
            if r1 > r0:
                ref_sh, _ple_sh, st_sh = compute_teacher_ref_activations_shard(
                    orig_p,
                    all_ids[r0:r1],
                    all_sm[r0:r1],
                    device=dev,
                    eval_bs=max(1, int(cfg.eval_bs)) if cfg.eval_bs is not None else 4,
                    rank_label=f"r{rank}/gpu{gpu_id}",
                    shared_experts_dir=tcache_shx_dir,
                    shared_experts_sig=tcache_shx_sig,
                )
            else:
                ref_sh = torch.empty((0, 0), dtype=torch.bfloat16)
                st_sh = {"elapsed_s": 0.0, "peak_vram_gib": 0.0}
            torch.save({"ref": ref_sh, "stats": st_sh, "r0": r0, "r1": r1}, shard_p)
            barrier.wait()

            if rank == 0:
                cleanup_shared_experts_at(tcache_shx_dir)
                try:
                    if tcache_shx_dir.exists():
                        import shutil as _shutil
                        _shutil.rmtree(tcache_shx_dir, ignore_errors=True)
                except Exception:
                    pass
                ref_parts = []
                meta_st: dict[str, Any] = {}
                for k in range(world_size):
                    sp = work_p / f"tcache_shard_{run_id}_r{k}.pt"
                    obj = torch.load(sp, weights_only=False)
                    if obj["r1"] > obj["r0"]:
                        ref_parts.append(obj["ref"])
                        if not meta_st:
                            meta_st = dict(obj["stats"])
                    try:
                        sp.unlink()
                    except OSError:
                        pass
                ref_all = torch.cat(ref_parts, dim=0).contiguous()
                meta_st["n_gpus_teacher"] = world_size
                if inp.get("fingerprint") is not None:
                    meta_st["fingerprint"] = inp["fingerprint"]
                for k_meta in (
                    "requested_train_rows",
                    "requested_val_rows",
                    "requested_seq_len",
                    "requested_guard_rows",
                    "guard_fp",
                ):
                    if k_meta in inp and inp[k_meta] is not None:
                        meta_st[k_meta] = inp[k_meta]
                tcache_obj = assemble_teacher_cache(
                    orig_p,
                    inp["tr_ids"],
                    inp["tr_sm"],
                    inp["tr_cats"],
                    inp["va_ids"],
                    inp["va_sm"],
                    inp["va_cats"],
                    ref_all,
                    None,
                    meta_extra=meta_st,
                    guard_ids=inp.get("gu_ids"),
                    guard_sm=inp.get("gu_sm"),
                    guard_cats=inp.get("gu_cats"),
                )
                save_teacher_cache(tcache_obj, tcache_p)
                del tcache_obj, ref_parts, ref_all
            barrier.wait()
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        # Memory-mapped read-only load so N worker ranks share ONE physical copy of ref_final_act
        tcache = load_teacher_cache(tcache_p)

        # ------------------------------------------------------------------
        # Phase 2: Adaptive VRAM + Host RAM plan + Load Healer on this GPU
        # ------------------------------------------------------------------
        local_bs = max(1, (cfg.batch_rows + world_size - 1) // world_size)
        vplan = plan_vram_config(
            orig_p,
            quant_p,
            device=dev,
            local_batch_rows=local_bs,
            seq_len=cfg.seq_len,
            cfg=cfg,
            world_size=world_size,
        )
        if rank == 0:
            print(
                f"[fitq heal {world_size}-GPU DP] plan: mode={vplan['weight_mode']} "
                f"(free_vram={vplan['free_vram_gib']:.1f}/{vplan['total_vram_gib']:.1f} GiB, "
                f"host_ram_avail={vplan['host_ram_avail_gib']:.1f} GiB, q={vplan['q_bytes_gib']:.1f} GiB, "
                f"unified={vplan['unified_memory']}) -> est_vram={vplan['est_vram_gib']:.1f} GiB, "
                f"est_host_ram={vplan['est_host_ram_gib']:.1f} GiB, micro_bs={vplan['micro_bs']}, "
                f"ckpt={vplan['n_checkpointed_layers']}/{vplan['n_layers']}L, eval_bs={vplan['eval_bs']}, "
                f"logit_chunk={vplan['logit_chunk']}",
                flush=True,
            )

        # In offload mode across N GPUs, share ONE read-only uint8 q copy across all ranks via SharedExpertStore!
        offload_q_store = None
        if vplan["offload_q"] and world_size > 1:
            q_sig = hashlib.sha256(f"healq:{run_id}:{quant_p}".encode("utf-8")).hexdigest()[:24]
            if rank == 0:
                offload_q_dir.mkdir(parents=True, exist_ok=True)
                offload_q_store, _ = resolve_shared_experts_store(
                    tdir=offload_q_dir,
                    work=offload_q_dir,
                    sig=q_sig,
                    est_layer_bytes=max(1, int(vplan["q_bytes_gib"] * (1 << 30))),
                    is_worker=False,
                    pipeline_slots=1,
                )
            barrier.wait()
            if rank != 0:
                offload_q_store, _ = resolve_shared_experts_store(
                    tdir=offload_q_dir,
                    work=offload_q_dir,
                    sig=q_sig,
                    est_layer_bytes=max(1, int(vplan["q_bytes_gib"] * (1 << 30))),
                    is_worker=True,
                    pipeline_slots=1,
                )

        healer = Fitq2SRowHealer(
            orig_p,
            quant_p,
            device=dev,
            offload_q=vplan["offload_q"],
            stream_packed=vplan["stream_packed"],
            pin_offload_q=vplan["pin_offload_q"],
            shared_q_store=offload_q_store,
            ckpt_mask=vplan["ckpt_mask"],
            quiet=(rank != 0),
        )
        ps = healer.srow_parameters()
        n_params = sum(int(p.numel()) for p in ps)

        # ------------------------------------------------------------------
        # Phase 3: Create CPU Shared Memory Buffers for Exact Grad Reduction
        # ------------------------------------------------------------------
        shm_meta_p = work_p / f"dp_shm_{run_id}.json"
        if rank == 0:
            n_bytes_g = max(4, world_size * n_params * 4)
            n_bytes_s = max(4, n_params * 4)
            shm_grads = shared_memory.SharedMemory(create=True, size=n_bytes_g)
            shm_sum = shared_memory.SharedMemory(create=True, size=n_bytes_s)
            shm_tmp = shm_meta_p.with_name(f"{shm_meta_p.name}.tmp")
            shm_tmp.write_text(
                json.dumps({"grads": shm_grads.name, "sum": shm_sum.name, "n_params": n_params}),
                encoding="utf-8",
            )
            os.replace(shm_tmp, shm_meta_p)
        barrier.wait()
        shm_meta = json.loads(shm_meta_p.read_text(encoding="utf-8"))
        if rank != 0:
            shm_grads = shared_memory.SharedMemory(name=shm_meta["grads"], create=False)
            shm_sum = shared_memory.SharedMemory(name=shm_meta["sum"], create=False)
        assert shm_grads is not None and shm_sum is not None
        np_grads = np.ndarray((world_size, n_params), dtype=np.float32, buffer=shm_grads.buf)
        np_sum = np.ndarray((n_params,), dtype=np.float32, buffer=shm_sum.buf)

        def _cpu_staged_grad_sync(params_list: list[Any]) -> None:
            g_cpu = healer.flat_srow_grads_cpu(params_list)
            if n_params > 0:
                np_grads[rank, :] = g_cpu.numpy()
            barrier.wait()
            if rank == 0 and n_params > 0:
                # Deterministic fixed rank order 0 + 1 + ... + N-1 in CPU RAM (0 P2P!)
                acc = np.array(np_grads[0, :], dtype=np.float32, copy=True)
                for k in range(1, world_size):
                    acc += np_grads[k, :]
                np_sum[:] = acc
            barrier.wait()
            if n_params > 0:
                healer.load_flat_srow_grads(params_list, torch.from_numpy(np.array(np_sum, copy=True)))

        val_counter = [0]
        n_val = int(tcache["val"]["ids"].shape[0])
        v_ranges = _row_ranges(n_val, world_size)
        vr0, vr1 = v_ranges[rank]
        my_val_rows = list(range(vr0, vr1))

        guard_val_cache_pre = tcache.get("guard_val")
        if guard_val_cache_pre is not None:
            gr0_pre, gr1_pre = _row_ranges(int(guard_val_cache_pre["ids"].shape[0]), world_size)[rank]
            n_my_gval = gr1_pre - gr0_pre
        else:
            n_my_gval = 0

        # Exchange per-rank plans so stream-mode layer-sync only engages when every rank has identical loop counts.
        _eb_local = max(1, int(vplan["eval_bs"]))
        _my_sync_meta = {
            "stream": bool(vplan["stream_packed"]),
            "micro_bs": int(vplan["micro_bs"]),
            "ckpt": [bool(c) for c in vplan["ckpt_mask"]],
            "val_iters": (len(my_val_rows) + _eb_local - 1) // _eb_local if my_val_rows else 0,
            "gval_iters": (n_my_gval + _eb_local - 1) // _eb_local if n_my_gval else 0,
        }
        _sp = work_p / f"sync_{run_id}_r{rank}.json"
        _sp.write_text(json.dumps(_my_sync_meta), encoding="utf-8")
        try:
            barrier.wait()
            _peer_plans = [
                json.loads((work_p / f"sync_{run_id}_r{k}.json").read_text(encoding="utf-8"))
                for k in range(world_size)
            ]
            barrier.wait()
        finally:
            try:
                _sp.unlink()
            except OSError:
                pass
        _tr_sm = tcache["train"]["score_mask"]
        _n_train_rows = int(_tr_sm.shape[0])
        _all_tr_nonempty = bool((_tr_sm.sum(dim=1) > 0).all().item()) if _n_train_rows > 0 else False
        train_layer_sync, val_layer_sync, gval_layer_sync = _compute_stream_layer_sync_flags(
            _peer_plans,
            batch_rows=cfg.batch_rows,
            world_size=world_size,
            n_train_rows=_n_train_rows,
            all_train_rows_nonempty=_all_tr_nonempty,
        )
        if train_layer_sync or val_layer_sync or gval_layer_sync:
            healer.attach_layer_sync_barrier(barrier)

        def _sharded_val_eval() -> dict[str, Any]:
            tag = val_counter[0]
            val_counter[0] += 1
            prev_sync = healer._layer_sync_active
            healer._layer_sync_active = val_layer_sync
            try:
                local_ev = healer.eval_val(
                    tcache["val"],
                    row_indices=my_val_rows,
                    eval_bs=vplan["eval_bs"],
                    logit_chunk=vplan["logit_chunk"],
                )
            finally:
                healer._layer_sync_active = prev_sync
            vp = work_p / f"val_{run_id}_{tag}_r{rank}.json"
            vp.write_text(json.dumps(local_ev), encoding="utf-8")
            barrier.wait()
            shards = [
                json.loads((work_p / f"val_{run_id}_{tag}_r{k}.json").read_text(encoding="utf-8"))
                for k in range(world_size)
            ]
            barrier.wait()
            try:
                vp.unlink()
            except OSError:
                pass
            return aggregate_val_shards(shards)

        # ------------------------------------------------------------------
        # Phase 4: Sharded B0 Eval + Optional Controls + DP Training
        # ------------------------------------------------------------------
        b0_val = _sharded_val_eval()
        if rank == 0:
            print(
                f"[fitq heal {world_size}-GPU DP] B0 val_kl={b0_val['overall_kl']:.6f} "
                f"macro={b0_val['domain_macro_kl']:.6f} top1={b0_val['top1_match_pct']:.2f}% "
                f"({b0_val['elapsed_s']:.1f}s sharded)",
                flush=True,
            )

        controls = None
        if cfg.run_controls:
            if rank == 0:
                controls = run_controls_abc(
                    healer,
                    tcache["train"],
                    tcache["val"],
                    b0_val,
                    eval_bs=vplan["eval_bs"],
                    logit_chunk=vplan["logit_chunk"],
                )
            barrier.wait()

        guard_val_cache = tcache.get("guard_val")
        guard_val_eval_fn = None
        if guard_val_cache is not None:
            n_gval = int(guard_val_cache["ids"].shape[0])
            gr0, gr1 = _row_ranges(n_gval, world_size)[rank]
            my_gval_rows = list(range(gr0, gr1))

            def _sharded_guard_val_eval() -> dict[str, Any]:
                tag = val_counter[0]
                val_counter[0] += 1
                prev_sync = healer._layer_sync_active
                healer._layer_sync_active = gval_layer_sync
                try:
                    local_ev = healer.eval_val(
                        guard_val_cache,
                        row_indices=my_gval_rows,
                        eval_bs=vplan["eval_bs"],
                        logit_chunk=vplan["logit_chunk"],
                    )
                finally:
                    healer._layer_sync_active = prev_sync
                vp = work_p / f"gval_{run_id}_{tag}_r{rank}.json"
                vp.write_text(json.dumps(local_ev), encoding="utf-8")
                barrier.wait()
                shards = [
                    json.loads((work_p / f"gval_{run_id}_{tag}_r{k}.json").read_text(encoding="utf-8"))
                    for k in range(world_size)
                ]
                barrier.wait()
                try:
                    vp.unlink()
                except OSError:
                    pass
                return aggregate_val_shards(shards)

            guard_val_eval_fn = _sharded_guard_val_eval

        healer._layer_sync_active = train_layer_sync
        try:
            summary, best_snap = train_srow_healing(
                healer,
                tcache["train"],
                tcache["val"],
                b0_val,
                cfg=cfg,
                micro_bs=vplan["micro_bs"],
                eval_bs=vplan["eval_bs"],
                logit_chunk=vplan["logit_chunk"],
                rank=rank,
                world_size=world_size,
                grad_sync_fn=_cpu_staged_grad_sync,
                val_eval_fn=_sharded_val_eval,
                guard_val_cache=guard_val_cache,
                guard_val_eval_fn=guard_val_eval_fn,
                guard_max_regress_pct=cfg.guard_max_regress_pct,
                eval_ckpt_dir=work_p / "eval_ckpts",
            )
        finally:
            healer._layer_sync_active = False

        # Verify bit-exact parameter sync across all ranks!
        healer.load_snapshot(best_snap, alpha=1.0)
        param_sha = healer.srow_param_checksum(ps)

        scales_path = None
        if rank == 0:
            healed_scales = healer.export_all_scales_fp32()
            scales_path = str(work_p / f"healed_scales_{run_id}.pt")
            torch.save(healed_scales, scales_path)

        barrier.wait()
        result_queue.put({
            "ok": True,
            "rank": rank,
            "gpu_id": gpu_id,
            "param_sha": param_sha,
            "peak_vram_gib": summary["peak_vram_gib"],
            "summary": summary if rank == 0 else None,
            "vram_plan": {k: v for k, v in vplan.items() if k != "ckpt_mask"} if rank == 0 else None,
            "controls": controls if rank == 0 else None,
            "scales_path": scales_path,
        })
    except BaseException as exc:
        result_queue.put({
            "ok": False,
            "rank": rank,
            "gpu_id": gpu_id,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        try:
            barrier.abort()
        except Exception:
            pass
    finally:
        if healer is not None:
            try:
                healer.close()
            except Exception:
                pass
        if shm_grads is not None:
            try:
                shm_grads.close()
                if rank == 0:
                    shm_grads.unlink()
            except Exception:
                pass
        if shm_sum is not None:
            try:
                shm_sum.close()
                if rank == 0:
                    shm_sum.unlink()
            except Exception:
                pass
        if rank == 0:
            try:
                (Path(work_dir_s) / f"dp_shm_{run_id}.json").unlink(missing_ok=True)
            except Exception:
                pass
            try:
                from fitq.convert.shared_experts import cleanup_shared_experts_at
                import shutil as _shutil

                for _sd in (tcache_shx_dir, offload_q_dir):
                    cleanup_shared_experts_at(_sd)
                    if _sd.exists():
                        _shutil.rmtree(_sd, ignore_errors=True)
            except Exception:
                pass


def heal_checkpoint_multi_gpu(
    orig_dir: Path,
    quant_dir: Path,
    *,
    out_dir: Path | None,
    in_place: bool,
    text_path: Path | str | None,
    val_path: Path | str | None,
    guard_text_path: Path | str | None = None,
    teacher_cache_path: Path | str | None,
    work_dir: Path,
    gpus: list[str],
    cfg: Any,
) -> Any:
    """Orchestrate CPU-staged multi-GPU data-parallel healing across ``gpus``."""
    from dataclasses import asdict
    import torch

    from fitq.format.container import refuse_ragged_decoder_layers
    from fitq.heal.engine import HealResult, load_train_val_tokens, prepare_train_val_splits
    from fitq.heal.patcher import patch_fitq2_srow
    from fitq.heal.teacher import (
        _align_seq_width,
        _path_content_fingerprint,
        load_guard_val_tokens,
        teacher_cache_fingerprint,
        teacher_cache_is_current,
    )

    t_total0 = time.time()
    world_size = len(gpus)
    if world_size < 2:
        raise ValueError(f"heal_checkpoint_multi_gpu requires >= 2 GPUs, got {gpus!r}")
    refuse_ragged_decoder_layers(quant_dir, "fitq heal")

    work_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{os.getpid()}_{int(time.time() * 1000) % 1000000}"
    tcache_p = Path(teacher_cache_path) if teacher_cache_path is not None else (work_dir / f"teacher_cache_{orig_dir.name}.pt")
    tcache_inputs_p: Path | None = None

    explicit_reuse = (
        teacher_cache_path is not None
        and text_path is None
        and val_path is None
        and guard_text_path is None
        and teacher_cache_is_current(
            tcache_p,
            expected_orig_dir=orig_dir,
            expected_seq_len=cfg.seq_len,
            expected_train_rows=cfg.train_rows,
            expected_val_rows=cfg.val_rows,
        )
    )
    if not explicit_reuse:
        tr_src, va_src = prepare_train_val_splits(
            text_path, val_path, work_dir,
            train_rows=cfg.train_rows, val_rows=cfg.val_rows, seed=42,
        )
        want_fp = teacher_cache_fingerprint(
            orig_dir, tr_src, va_src,
            train_rows=cfg.train_rows, val_rows=cfg.val_rows, seq_len=cfg.seq_len, seed=42,
            guard_src=guard_text_path, guard_rows=cfg.guard_rows,
        )
        if not teacher_cache_is_current(tcache_p, expected_fingerprint=want_fp, expected_orig_dir=orig_dir):
            if tcache_p.is_file():
                print(f"[TeacherCache] Invalidating stale/mismatched cache: {tcache_p}", flush=True)
                tcache_p.unlink()
            tr_ids, tr_sm, tr_cats, va_ids, va_sm, va_cats = load_train_val_tokens(
                orig_dir,
                tr_src,
                va_src,
                train_rows=cfg.train_rows,
                val_rows=cfg.val_rows,
                seq_len=cfg.seq_len,
                trust_remote_code=cfg.trust_remote_code,
            )
            gu_ids = gu_sm = gu_cats = None
            if guard_text_path is not None:
                gu_ids, gu_sm, gu_cats = load_guard_val_tokens(
                    orig_dir,
                    Path(guard_text_path),
                    guard_rows=cfg.guard_rows,
                    seq_len=cfg.seq_len,
                    trust_remote_code=cfg.trust_remote_code,
                )
                max_s = max(int(tr_ids.shape[1]), int(va_ids.shape[1]), int(gu_ids.shape[1]))
                tr_ids, tr_sm = _align_seq_width(tr_ids, tr_sm, max_s)
                va_ids, va_sm = _align_seq_width(va_ids, va_sm, max_s)
                gu_ids, gu_sm = _align_seq_width(gu_ids, gu_sm, max_s)
                all_ids = torch.cat([tr_ids, va_ids, gu_ids], dim=0).contiguous()
                all_sm = torch.cat([tr_sm, va_sm, gu_sm], dim=0).contiguous()
            else:
                all_ids = torch.cat([tr_ids, va_ids], dim=0).contiguous()
                all_sm = torch.cat([tr_sm, va_sm], dim=0).contiguous()
            tcache_inputs_p = work_dir / f"tcache_inputs_{run_id}.pt"
            torch.save(
                {
                    "fingerprint": want_fp,
                    "requested_train_rows": int(cfg.train_rows),
                    "requested_val_rows": int(cfg.val_rows),
                    "requested_seq_len": int(cfg.seq_len),
                    "requested_guard_rows": int(cfg.guard_rows) if guard_text_path is not None else 0,
                    "guard_fp": _path_content_fingerprint(Path(guard_text_path)) if guard_text_path is not None else None,
                    "tr_ids": tr_ids,
                    "tr_sm": tr_sm,
                    "tr_cats": tr_cats,
                    "va_ids": va_ids,
                    "va_sm": va_sm,
                    "va_cats": va_cats,
                    "gu_ids": gu_ids,
                    "gu_sm": gu_sm,
                    "gu_cats": gu_cats,
                    "all_ids": all_ids,
                    "all_sm": all_sm,
                },
                tcache_inputs_p,
            )

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(world_size)
    result_q = ctx.Queue()
    cfg_dict = asdict(cfg)

    procs = []
    for r, gid in enumerate(gpus):
        p = ctx.Process(
            target=_dp_worker_main,
            args=(
                r,
                world_size,
                str(gid),
                str(orig_dir),
                str(quant_dir),
                str(tcache_p),
                str(tcache_inputs_p) if tcache_inputs_p is not None else None,
                str(work_dir),
                run_id,
                cfg_dict,
                barrier,
                result_q,
            ),
            name=f"fitq-heal-r{r}",
        )
        p.start()
        procs.append(p)

    results: list[dict[str, Any]] = []
    received_ranks: set[int] = set()
    shm_meta_p = work_dir / f"dp_shm_{run_id}.json"
    try:
        while len(results) < world_size:
            try:
                item = result_q.get(timeout=5.0)
                results.append(item)
                if isinstance(item, dict) and "rank" in item:
                    received_ranks.add(int(item["rank"]))
                if isinstance(item, dict) and not item.get("ok"):
                    try:
                        barrier.abort()
                    except Exception:
                        pass
                continue
            except queue.Empty:
                pass

            dead_unreported: list[str] = []
            for r, p in enumerate(procs):
                if r not in received_ranks and not p.is_alive():
                    # Drain queue in case the worker enqueued its result just before exiting
                    try:
                        while True:
                            item = result_q.get_nowait()
                            results.append(item)
                            if isinstance(item, dict) and "rank" in item:
                                received_ranks.add(int(item["rank"]))
                    except queue.Empty:
                        pass
                    if r not in received_ranks:
                        dead_unreported.append(
                            f"Rank {r} (GPU {gpus[r]}, pid={p.pid}) exited unexpectedly with exitcode={p.exitcode}"
                        )
            if dead_unreported:
                try:
                    barrier.abort()
                except Exception:
                    pass
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                raise RuntimeError(
                    "Multi-GPU fitq heal worker died unexpectedly (SIGKILL/OOM/segfault):\n"
                    + "\n".join(dead_unreported)
                )
    finally:
        try:
            barrier.abort()
        except Exception:
            pass
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
        # Always clean up POSIX SharedMemory segments tracked in dp_shm_<run_id>.json
        # even if rank 0 was SIGKILL/OOM-killed before running its finally block.
        if shm_meta_p.is_file():
            try:
                shm_meta = json.loads(shm_meta_p.read_text(encoding="utf-8"))
                for key in ("grads", "sum"):
                    seg_name = shm_meta.get(key)
                    if seg_name:
                        try:
                            seg = shared_memory.SharedMemory(name=str(seg_name), create=False)
                            try:
                                seg.unlink()
                            finally:
                                seg.close()
                        except FileNotFoundError:
                            pass
                        except Exception:
                            pass
            except Exception:
                pass
            finally:
                shm_meta_p.unlink(missing_ok=True)
        shm_meta_p.with_name(f"{shm_meta_p.name}.tmp").unlink(missing_ok=True)
        if tcache_inputs_p is not None:
            tcache_inputs_p.unlink(missing_ok=True)
        try:
            from fitq.convert.shared_experts import cleanup_shared_experts_at
            import shutil as _shutil

            for _sd in (work_dir / f"tcache_shx_{run_id}", work_dir / f"heal_offload_q_{run_id}"):
                cleanup_shared_experts_at(_sd)
                if _sd.exists():
                    _shutil.rmtree(_sd, ignore_errors=True)
        except Exception:
            pass

    failed = [r for r in results if not r.get("ok")]
    if failed:
        err_msg = "\n".join(f"Rank {r['rank']} (GPU {r['gpu_id']}): {r.get('error')}\n{r.get('traceback', '')}" for r in failed)
        raise RuntimeError(f"Multi-GPU fitq heal failed:\n{err_msg}")

    results.sort(key=lambda r: int(r["rank"]))
    shas = [r["param_sha"] for r in results]
    if len(set(shas)) != 1:
        raise RuntimeError(f"Multi-GPU parameter sync mismatch across ranks: {shas}")

    r0 = results[0]
    summary = r0["summary"]
    vram_plan = r0["vram_plan"]
    controls = r0["controls"]
    peak_vram = max(float(r["peak_vram_gib"]) for r in results)
    scales_p = Path(r0["scales_path"])
    healed_scales = torch.load(scales_p, weights_only=False)
    scales_p.unlink(missing_ok=True)

    patch_rcpt = None
    if out_dir is not None or in_place:
        patch_rcpt = patch_fitq2_srow(
            quant_dir,
            out_dir,
            healed_scales,
            in_place=in_place,
            write_sha256=True,
        )
        print(
            f"[fitq heal {world_size}-GPU DP] Patched +0 B FP32 s_row ({patch_rcpt['patched_packed_scales']} tensors, "
            f"sharded={patch_rcpt['sharded']}, verify_errors=0) -> {patch_rcpt['out_path']} ({patch_rcpt['elapsed_s']:.1f}s)",
            flush=True,
        )

    return HealResult(
        ok=True,
        b0_val_kl=summary["b0_val_kl"],
        best_val_kl=summary["best_val_kl"],
        best_val_kl_delta_pct=summary["best_val_kl_delta_pct"],
        best_step=summary["best_step"],
        best_alpha=summary["best_alpha"],
        steps_run=summary["steps_run"],
        n_gpus=world_size,
        sec_per_step=summary["sec_per_step"],
        train_elapsed_s=summary["elapsed_s"],
        total_elapsed_s=round(time.time() - t_total0, 2),
        peak_vram_gib=peak_vram,
        vram_plan=vram_plan,
        alpha_sweep=summary["alpha_sweep"],
        trace=summary["trace"],
        patch_receipt=patch_rcpt,
        controls=controls,
        guard_b0_kl=summary.get("guard_b0_kl"),
        guard_best_kl=summary.get("guard_best_kl"),
        guard_rejected=summary.get("guard_rejected"),
    )

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-suite single-pass evaluation and bounded-RAM hidden-state spill for ``fitq eval``.

Evaluates multiple named evaluation suites (``--suite NAME=SRC``) in ONE shared streaming walk
over the model layers so BF16 safetensors reads, FITQ weight decoding/unrotation, and host-side
PLE/Engram table lookups happen once per layer instead of ``N`` times, while preserving bit-for-bit
(0.0 diff) parity with running ``fitq eval`` separately on each suite.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np
import torch

from fitq.convert.runner import available_host_ram_bytes
from fitq.convert.runtime.compat import disable_matmul_tf32
from fitq.convert.runtime.subprocess_orch import spawn_stage, terminate_procs
from fitq.eval_shards import (
    EVAL_SHARD_FORMAT,
    OOM_PASS2_WARNING,
    _check_merged_score_masks,
    _reconstruct_pass_from_shards,
    _slice_optional_list,
    _verify_shard_tokens,
    balance_cross_pass_ranges,
    compute_batch_aligned_ranges,
    load_shard_payload,
    model_identity_digests,
    original_weight_files,
    pack_pass_result,
    parse_eval_gpus,
    parse_shard_spec,
    parse_stagger_seconds,
    resolve_single_gpu_device,
    row_slice_sha256,
    save_shard_payload,
    slice_compute_cost,
)
from fitq.eval_text import (
    EvalError,
    _load_eval_tokens,
    format_eval_report,
    resolve_eval_mask_modes,
    split_mixed_length_eval_tensors,
)
from fitq.eval_weights import (
    _CompactHiddenBuffer,
    _batch_active_widths,
    _hidden_buffer,
    _should_compact_hidden,
    reader_device,
)
from fitq.format.container import HxFile, refuse_ragged_decoder_layers, resolve_weights_path
from fitq.plan import PlanError, resolve_model_dir
from fitq.text.ingest import (
    IngestError,
    StructuredDoc,
    _fingerprint_sources,
    _load_plan_structured_documents,
    _load_tokenizer,
    parse_text_specs,
)

MULTISUITE_REPORT_FORMAT = "fitq-eval-multisuite/1"
MULTISUITE_SHARD_PLAN_FORMAT = "fitq-eval-multisuite-shard-plan/1"
_SUITE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def compute_hidden_ram_budget_bytes(
    *,
    num_shards: int = 1,
    max_host_ram_bytes: int | None = None,
) -> int:
    """Compute conservative host-RAM budget for CPU-resident eval hidden states.

    Honors ``--max-host-ram`` / ``FITQ_MAX_HOST_RAM_BYTES``, Linux cgroup ``memory.max`` /
    ``memory.limit_in_bytes``, and ``num_shards`` so multi-suite evaluations never exhaust host RAM.
    """
    raw_override = os.environ.get("FITQ_EVAL_HIDDEN_RAM_BYTES", "").strip()
    if raw_override:
        try:
            ov = int(raw_override)
            if ov >= 0:
                return ov
        except ValueError:
            pass
    avail = available_host_ram_bytes(
        fallback=8 << 30,
        use_sysconf_fallback=True,
        max_host_ram_bytes=max_host_ram_bytes,
    )
    if avail is None or avail <= 0:
        return 0
    per_shard = int(avail) // max(1, int(num_shards))
    return max(0, int(per_shard * 0.35))


def _fadvise_dontneed(fd: int) -> None:
    if sys.platform == "linux" and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


class HiddenStateSpillStore:
    """Bit-exact temporary disk spill store for CPU hidden-state tensors exceeding RAM budget.

    Serializes raw tensor bytes through a ``torch.uint8`` view (lossless across bf16/fp16/fp32/fp64),
    omitting unwritten right-padding beyond each batch's active token width, and unconditionally
    deletes all temporary files on ``close()``.
    """

    def __init__(self, *, base_dir: str | Path | None = None) -> None:
        self._base_dir = str(base_dir) if base_dir is not None else None
        self._td: tempfile.TemporaryDirectory[str] | None = None
        self._meta: dict[str, tuple[Path, tuple[int, ...], torch.dtype, list[int], bool]] = {}
        self.spilled_keys: set[str] = set()
        self.spill_writes: int = 0
        self.spill_reads: int = 0
        self.bytes_written: int = 0

    def _ensure_dir(self) -> Path:
        if self._td is None:
            if self._base_dir is not None:
                Path(self._base_dir).mkdir(parents=True, exist_ok=True)
            self._td = tempfile.TemporaryDirectory(prefix="fitq_eval_spill_", dir=self._base_dir)
        return Path(self._td.name)

    def save(
        self,
        key: str,
        tensor: torch.Tensor,
        *,
        row_lens: list[int] | None,
        eff_bs: int,
    ) -> None:
        t_cpu = tensor.detach().cpu()
        shape = tuple(int(d) for d in t_cpu.shape)
        dtype = t_cpu.dtype
        n, s_max = shape[0], shape[1]
        widths = _batch_active_widths(n, s_max, row_lens, eff_bs)
        flat_mode = all(w == s_max for w in widths)
        spill_dir = self._ensure_dir()
        path = spill_dir / f"{key}.bin"
        nbytes = 0
        with open(path, "wb") as fh:
            if isinstance(t_cpu, _CompactHiddenBuffer) and list(t_cpu._widths) == widths:
                raw = t_cpu._data.contiguous().reshape(-1).view(torch.uint8).numpy()
                fh.write(memoryview(raw))
                nbytes = int(raw.nbytes)
            elif flat_mode and not isinstance(t_cpu, _CompactHiddenBuffer):
                raw = t_cpu.contiguous().reshape(-1).view(torch.uint8).numpy()
                fh.write(memoryview(raw))
                nbytes = int(raw.nbytes)
            else:
                for r, w in enumerate(widths):
                    row_raw = t_cpu[r, :w].contiguous().reshape(-1).view(torch.uint8).numpy()
                    fh.write(memoryview(row_raw))
                    nbytes += int(row_raw.nbytes)
            fh.flush()
            _fadvise_dontneed(fh.fileno())
        self._meta[key] = (path, shape, dtype, widths, flat_mode)
        self.spilled_keys.add(key)
        self.spill_writes += 1
        self.bytes_written += nbytes

    def load(self, key: str, *, row_lens: list[int] | None) -> torch.Tensor | _CompactHiddenBuffer:
        if key not in self._meta:
            raise EvalError(f"Missing spilled hidden-state key: {key!r}")
        path, shape, dtype, widths, flat_mode = self._meta[key]
        sample = torch.empty((1, 1, *shape[2:]), dtype=dtype)
        use_compact = (not flat_mode) and _should_compact_hidden(shape[0], shape[1], widths)
        if use_compact:
            out: torch.Tensor | _CompactHiddenBuffer = _CompactHiddenBuffer.zeros(
                shape[0], shape[1], sample, "cpu", widths, batch_size=1,
            )
        else:
            out = _hidden_buffer(shape[0], shape[1], sample, "cpu", row_lens)
        tok_bytes = math.prod(shape[2:]) * sample.element_size()
        with open(path, "rb") as fh:
            if isinstance(out, _CompactHiddenBuffer):
                buf = memoryview(out._data.reshape(-1).view(torch.uint8).numpy())
                got = fh.readinto(buf)
                if got != len(buf):
                    raise EvalError(f"Truncated hidden-state spill file {path}: read {got} != {len(buf)} bytes")
            elif flat_mode:
                buf = memoryview(out.reshape(-1).view(torch.uint8).numpy())
                got = fh.readinto(buf)
                if got != len(buf):
                    raise EvalError(f"Truncated hidden-state spill file {path}: read {got} != {len(buf)} bytes")
            else:
                for r, w in enumerate(widths):
                    expected = int(w) * tok_bytes
                    if expected == 0:
                        continue
                    dst_row = out[r, :w]
                    buf = memoryview(dst_row.reshape(-1).view(torch.uint8).numpy())
                    got = fh.readinto(buf)
                    if got != expected:
                        raise EvalError(
                            f"Truncated hidden-state spill file {path} at row {r}: read {got} != {expected} bytes"
                        )
            _fadvise_dontneed(fh.fileno())
        self.spill_reads += 1
        return out

    def drop(self, key: str) -> None:
        entry = self._meta.pop(key, None)
        if entry is not None:
            entry[0].unlink(missing_ok=True)

    def stats(self) -> dict[str, int]:
        return {
            "spilled_keys": len(self.spilled_keys),
            "spill_writes": int(self.spill_writes),
            "spill_reads": int(self.spill_reads),
            "bytes_written": int(self.bytes_written),
        }

    def close(self) -> None:
        self._meta.clear()
        if self._td is not None:
            self._td.cleanup()
            self._td = None


def _validate_suite_name(name: str) -> str:
    clean = str(name).strip()
    if not clean or clean in (".", "..") or "/" in clean or "\\" in clean or not _SUITE_NAME_RE.match(clean):
        raise EvalError(
            f"Invalid suite name {name!r}: expected alphanumeric identifier (matching [A-Za-z0-9][A-Za-z0-9._-]*) "
            "with no path separators."
        )
    return clean


def _validate_and_resolve_suite_source(
    suite_name: str,
    raw_src: str,
    *,
    default_source_fn: Callable[[], str | None],
) -> str:
    src = str(raw_src).strip()
    if not src:
        raise EvalError(f"Suite {suite_name!r} has an empty source path")
    if src.lower() == "default" and not Path(src).expanduser().exists():
        def_ev = default_source_fn()
        if def_ev is None:
            raise EvalError(
                f"Suite {suite_name!r} requested bundled 'default' eval set, but no bundled default eval file was found."
            )
        return str(def_ev)

    # Check local path existence upfront (allow hf:... and cat=hf:... specs without local files)
    probe = src
    if probe.startswith("hf:"):
        return src
    if "=" in probe and not Path(probe).expanduser().exists():
        _cat, maybe_val = probe.split("=", 1)
        val_s = maybe_val.strip()
        if val_s.startswith("hf:"):
            return src
        if val_s.lower() == "default" and not Path(val_s).expanduser().exists():
            def_ev = default_source_fn()
            if def_ev is None:
                raise EvalError(f"Suite {suite_name!r} requested 'default', but no bundled default eval file exists.")
            return f"{_cat.strip()}={def_ev}"
        probe = val_s
    if not Path(probe).expanduser().exists():
        raise EvalError(f"Suite {suite_name!r} source path not found: {probe}")
    return src


def parse_suite_specs(
    suites: Sequence[str] | Mapping[str, str | Sequence[str]],
    *,
    default_source_fn: Callable[[], str | None] | None = None,
) -> list[tuple[str, list[str]]]:
    """Parse and validate multi-suite specifications (``NAME=SRC`` list or ``{name: src}`` mapping).

    Refuses empty suite lists, malformed/duplicate names, and missing local source paths upfront.
    """
    if default_source_fn is None:
        from fitq import eval as fq_eval

        default_source_fn = fq_eval.default_eval_source

    if not suites:
        raise EvalError("At least one suite must be provided via --suite NAME=SRC")

    out: list[tuple[str, list[str]]] = []
    seen: set[str] = set()

    if isinstance(suites, Mapping):
        for raw_name, raw_val in suites.items():
            name = _validate_suite_name(str(raw_name))
            if name in seen:
                raise EvalError(f"Duplicate suite name {name!r}; every suite must have a unique name.")
            seen.add(name)
            if isinstance(raw_val, (str, Path)):
                specs_raw = [str(raw_val)]
            elif isinstance(raw_val, Sequence) and not isinstance(raw_val, (bytes, bytearray)):
                specs_raw = [str(v) for v in raw_val]
            else:
                raise EvalError(f"Suite {name!r}: expected path string or sequence of specs, got {type(raw_val).__name__}")
            if not specs_raw:
                raise EvalError(f"Suite {name!r} has no source specs")
            resolved = [_validate_and_resolve_suite_source(name, s, default_source_fn=default_source_fn) for s in specs_raw]
            out.append((name, resolved))
        return out

    if isinstance(suites, (str, bytes, bytearray)):
        raise EvalError("Expected sequence of 'NAME=SRC' suite specs or mapping, got single string")

    for raw_item in suites:
        spec_s = str(raw_item).strip()
        if "=" not in spec_s:
            raise EvalError(
                f"Invalid --suite {raw_item!r}: expected 'NAME=SRC' (e.g. --suite wiki=wiki.jsonl or --suite default=default)"
            )
        raw_name, raw_src = spec_s.split("=", 1)
        name = _validate_suite_name(raw_name)
        if name in seen:
            raise EvalError(f"Duplicate suite name {name!r}; every --suite must have a unique name.")
        seen.add(name)
        resolved_src = _validate_and_resolve_suite_source(name, raw_src, default_source_fn=default_source_fn)
        out.append((name, [resolved_src]))
    return out


def _needs_tokenizer(text_specs: list[str]) -> bool:
    if len(text_specs) != 1:
        return True
    p = Path(text_specs[0])
    if p.is_file() and p.suffix == ".pt":
        return False
    if p.is_dir() and (p / "tokens.pt").is_file():
        return False
    return True


def prepare_eval_suite(
    text_specs: list[str],
    orig_dir: Path,
    *,
    rows: int | None,
    eff_rows: int,
    preset_key: str | None,
    seq_len: int | None,
    no_long: bool,
    domain_weights: str | dict[str, float] | None,
    score_mode: str,
    kl_mask_mode: str,
    trust_remote_code: bool,
    tokenizer_box: list[Any],
    quiet: bool,
    suite_label: str | None = None,
) -> dict[str, Any]:
    """Load and split evaluation tensors for one suite identically to single-suite ``evaluate_checkpoint``."""
    from fitq import eval as fq_eval

    is_bundled = fq_eval._is_bundled_default_eval(text_specs)
    want_dual_pass = (
        is_bundled
        and seq_len is None
        and rows is None
        and domain_weights is None
        and not bool(no_long)
    )
    bundled_standard_only = (
        is_bundled
        and bool(no_long)
        and domain_weights is None
    )

    preloaded: tuple[list[dict], list[StructuredDoc]] | None = None
    has_v4_long = False
    n_std_docs = 0
    n_long_docs = 0
    active_long_sds: list[str] = []
    if want_dual_pass or bundled_standard_only:
        try:
            parsed_b = parse_text_specs(text_specs)
            src_meta_b, plan_items_b = _fingerprint_sources(parsed_b)
            max_chars_b = max(64 << 20, max(fq_eval.EVAL_PRESETS["full"], 420) * fq_eval.DEFAULT_LONG_EVAL_SEQ_LEN * 16)
            docs_b = _load_plan_structured_documents(plan_items_b, max_chars_per_source=max_chars_b)
            preloaded = (src_meta_b, docs_b)
            long_set = set(fq_eval.LONG_EVAL_SUB_DOMAINS)
            active_long_sds = sorted({str(d.sub_domain) for d in docs_b if d.sub_domain in long_set})
            n_long_docs = sum(1 for d in docs_b if d.sub_domain in long_set)
            n_std_docs = len(docs_b) - n_long_docs
            has_v4_long = n_long_docs > 0 and n_std_docs > 0
        except IngestError as e:
            raise EvalError(f"Failed to ingest evaluation text: {e}") from None

    dual_pass = want_dual_pass and has_v4_long
    if tokenizer_box[0] is None and (dual_pass or _needs_tokenizer(text_specs)):
        tokenizer_box[0] = _load_tokenizer(orig_dir, trust_remote_code=trust_remote_code)
    tok_cached = tokenizer_box[0] if (dual_pass or _needs_tokenizer(text_specs) or tokenizer_box[0] is not None) else None

    eval_warnings: list[str] = []
    pfx = f"[{suite_label}] " if suite_label else ""

    def _warn(msg: str) -> None:
        eval_warnings.append(msg)
        if not quiet:
            print(f"WARNING: {pfx}{msg}", file=sys.stderr)

    pass1_seq_cap = fq_eval.DEFAULT_EVAL_SEQ_LEN if seq_len is None else int(seq_len)
    pass2_seq_cap = fq_eval.DEFAULT_LONG_EVAL_SEQ_LEN
    try:
        cfg_p = orig_dir / "config.json"
        if cfg_p.is_file():
            cfg_obj = json.loads(cfg_p.read_text(encoding="utf-8"))
            tc_obj = cfg_obj.get("text_config") if isinstance(cfg_obj.get("text_config"), dict) else cfg_obj
            raw_mpe = tc_obj.get("max_position_embeddings") or cfg_obj.get("max_position_embeddings")
            if raw_mpe is not None:
                mpe = int(raw_mpe)
                if mpe > 0 and mpe < pass1_seq_cap:
                    pass1_seq_cap = mpe
                    _warn(f"Capping standard eval pass to model max_position_embeddings={mpe}.")
                if dual_pass and mpe > 0 and mpe < pass2_seq_cap:
                    pass2_seq_cap = mpe
                    _warn(f"Capping long-context pass to model max_position_embeddings={mpe}.")
    except (OSError, ValueError, TypeError):
        pass

    if dual_pass or (bundled_standard_only and has_v4_long):
        if rows is None and preset_key == "full":
            p1_per_sd: int | None = None
            p1_max_rows = max(1, n_std_docs)
        else:
            p1_per_sd = None
            p1_max_rows = fq_eval.DEFAULT_EVAL_ROWS if rows is None else int(rows)
        ids_1, _vm_1, score_mask_1, text_info_1 = _load_eval_tokens(
            text_specs,
            orig_dir,
            max_rows=p1_max_rows,
            seq_len=pass1_seq_cap,
            domain_weights=None,
            score_tokens=score_mode,
            kl_mask=kl_mask_mode,
            trust_remote_code=trust_remote_code,
            tokenizer=tok_cached,
            exclude_sub_domains=fq_eval.LONG_EVAL_SUB_DOMAINS,
            per_sub_domain=p1_per_sd,
            _preloaded=preloaded,
        )
    else:
        ids_1, _vm_1, score_mask_1, text_info_1 = _load_eval_tokens(
            text_specs,
            orig_dir,
            max_rows=eff_rows,
            seq_len=pass1_seq_cap,
            domain_weights=domain_weights,
            score_tokens=score_mode,
            kl_mask=kl_mask_mode,
            trust_remote_code=trust_remote_code,
            tokenizer=tok_cached,
            _preloaded=preloaded,
        )

    ids_2: torch.Tensor | None = None
    score_mask_2: torch.Tensor | None = None
    text_info_2: dict | None = None
    if dual_pass:
        if preset_key == "full":
            p2_per_sd: int | None = None
            p2_max_rows = max(1, n_long_docs)
        else:
            n_active_long_sd = max(1, len(active_long_sds))
            p2_per_sd = max(1, (fq_eval.DEFAULT_LONG_EVAL_ROWS + n_active_long_sd - 1) // n_active_long_sd)
            p2_max_rows = fq_eval.DEFAULT_LONG_EVAL_ROWS
        ids_2, _vm_2, score_mask_2, text_info_2 = _load_eval_tokens(
            text_specs,
            orig_dir,
            max_rows=p2_max_rows,
            seq_len=pass2_seq_cap,
            domain_weights=None,
            score_tokens=score_mode,
            kl_mask=kl_mask_mode,
            trust_remote_code=trust_remote_code,
            tokenizer=tok_cached,
            include_sub_domains=fq_eval.LONG_EVAL_SUB_DOMAINS,
            per_sub_domain=p2_per_sd,
            override_category="long_context",
            _preloaded=preloaded,
        )
    elif ids_2 is None:
        ids_1, score_mask_1, text_info_1, ids_2, score_mask_2, text_info_2 = split_mixed_length_eval_tensors(
            ids_1, score_mask_1, text_info_1, short_cap=fq_eval.DEFAULT_EVAL_SEQ_LEN,
        )
        if ids_2 is not None:
            dual_pass = True

    if not text_info_1.get("unpacked_single_doc", False):
        _warn(
            "Evaluating pre-packed token tensor (not raw documents): cross-document stitching and "
            "system/user prompt tokens are not masked, which can inflate KL on chat or hybrid linear-attention/SSM "
            "models. Pass raw .jsonl/.txt for clean single-document assistant-token evaluation."
        )
    if (skipped_na_1 := int(text_info_1.get("skipped_no_asst_docs") or 0)) > 0:
        _warn(
            f"Skipped {skipped_na_1} chat document(s) whose prompt exceeded --seq-len {pass1_seq_cap} "
            "(leaving 0 assistant tokens inside the window; increase --seq-len to include them)."
        )
    if (trunc_lc_1 := int(text_info_1.get("truncated_long_context_docs") or 0)) > 0 and pass1_seq_cap < fq_eval.DEFAULT_LONG_EVAL_SEQ_LEN:
        _warn(
            f"Truncated {trunc_lc_1} long_context document(s) to --seq-len {pass1_seq_cap} "
            "(pass --seq-len 8192 or 16384 to evaluate full long-context spans)."
        )
    if dual_pass and text_info_2 is not None and (skipped_na_2 := int(text_info_2.get("skipped_no_asst_docs") or 0)) > 0:
        _warn(
            f"Skipped {skipped_na_2} chat document(s) in 16K pass whose prompt exceeded {pass2_seq_cap} tokens."
        )

    return {
        "name": suite_label,
        "text_specs": list(text_specs),
        "ids_1": ids_1,
        "score_mask_1": score_mask_1,
        "text_info_1": text_info_1,
        "ids_2": ids_2,
        "score_mask_2": score_mask_2,
        "text_info_2": text_info_2,
        "dual_pass": bool(dual_pass and ids_2 is not None and score_mask_2 is not None and text_info_2 is not None),
        "eval_warnings": eval_warnings,
        "warn_fn": _warn,
    }


def _resolve_suite_flip_path(dump_flips: str | Path | None, suite_name: str) -> Path | None:
    if dump_flips is None:
        return None
    p = Path(dump_flips)
    if p.suffix.lower() == ".jsonl":
        return p.with_name(f"{p.stem}_{suite_name}{p.suffix}")
    return p / f"{suite_name}_flips.jsonl"


# ----------------------------------------------------------------------------------------------------------------------
# Multi-GPU Sharding for Multi-Suite Single-Pass Eval
# ----------------------------------------------------------------------------------------------------------------------
def _compute_multisuite_plan_signature(
    *,
    orig_model: Path,
    quant_model: Path,
    activation: str,
    sim_tp: int,
    dtype: str,
    suite_plans: list[dict[str, Any]],
) -> str:
    payload = {
        "format": MULTISUITE_SHARD_PLAN_FORMAT,
        "orig_model": str(orig_model.resolve()),
        "quant_model": str(quant_model.resolve()),
        "activation": str(activation),
        **({"sim_tp": int(sim_tp)} if int(sim_tp) != 1 else {}),
        "dtype": str(dtype),
        "suites": [
            {
                "name": sp["name"],
                "score_tokens_mode": sp["score_tokens_mode"],
                "kl_mask_mode": sp["kl_mask_mode"],
                "dual_pass": bool(sp["dual_pass"]),
                "pass1": {
                    "trimmed_ids_sha256": str(sp["pass1"]["trimmed_ids_sha256"]),
                    "total_rows": int(sp["pass1"]["total_rows"]),
                    "seq_len": int(sp["pass1"]["seq_len"]),
                    "eff_bs": int(sp["pass1"]["eff_bs"]),
                },
                "pass2": (
                    {
                        "trimmed_ids_sha256": str(sp["pass2"]["trimmed_ids_sha256"]),
                        "total_rows": int(sp["pass2"]["total_rows"]),
                        "seq_len": int(sp["pass2"]["seq_len"]),
                        "eff_bs": int(sp["pass2"]["eff_bs"]),
                    }
                    if sp.get("pass2") is not None
                    else None
                ),
            }
            for sp in suite_plans
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _save_multisuite_shard_plan(
    plan_dir: Path,
    *,
    plan_meta: dict[str, Any],
    tensor_dict: dict[str, torch.Tensor],
) -> Path:
    from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json

    plan_dir.mkdir(parents=True, exist_ok=True)
    tensors_path = plan_dir / "plan_tensors.pt"
    atomic_torch_save({k: v.detach().cpu().contiguous() for k, v in tensor_dict.items()}, tensors_path)
    meta_path = plan_dir / "plan_meta.json"
    atomic_write_json(meta_path, {**plan_meta, "tensors_file": tensors_path.name}, sort_keys=True)
    return meta_path


def _load_multisuite_shard_plan(plan_meta_path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    mp = Path(plan_meta_path)
    if not mp.is_file():
        raise EvalError(f"Multi-suite shard plan metadata not found: {mp}")
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise EvalError(f"Failed to read multi-suite shard plan {mp}: {e}") from None
    if not isinstance(meta, dict) or meta.get("format") != MULTISUITE_SHARD_PLAN_FORMAT:
        raise EvalError(f"Invalid multi-suite shard plan format in {mp}")
    tp = mp.parent / str(meta.get("tensors_file", "plan_tensors.pt"))
    if not tp.is_file():
        raise EvalError(f"Multi-suite shard plan tensors file not found: {tp}")
    tensors = torch.load(tp, weights_only=True)
    if not isinstance(tensors, dict):
        raise EvalError(f"Invalid multi-suite shard plan tensors payload in {tp}")
    return meta, tensors


def merge_multisuite_shard_payloads(
    shard_paths: list[Path],
    *,
    plan_meta: dict[str, Any],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any] | None, list[str], bool]], int]:
    """Validate and merge all multi-suite shard ``.npz`` payloads into exact per-suite pass dicts."""
    if not shard_paths:
        raise EvalError("No multi-suite eval shard files provided to merge")
    loaded = [load_shard_payload(Path(p)) for p in shard_paths]
    expected_m = int(plan_meta["num_shards"])
    if expected_m < 1 or len(loaded) != expected_m:
        raise EvalError(f"Eval shard count mismatch: found {len(loaded)} shard(s), expected {expected_m}")

    by_idx: dict[int, tuple[dict[str, Any], dict[str, np.ndarray]]] = {}
    for meta, arrs in loaded:
        s_idx = meta.get("shard_idx")
        s_num = meta.get("num_shards")
        if isinstance(s_idx, bool) or not isinstance(s_idx, int) or s_idx < 0 or s_idx >= expected_m:
            raise EvalError(f"Invalid shard_idx {s_idx!r} (expected 0..{expected_m - 1})")
        if isinstance(s_num, bool) or not isinstance(s_num, int) or s_num != expected_m:
            raise EvalError(f"Shard {s_idx} num_shards={s_num!r} != expected {expected_m}")
        if s_idx in by_idx:
            raise EvalError(f"Duplicate eval shard_idx {s_idx}")
        by_idx[s_idx] = (meta, arrs)

    ordered = [by_idx[i] for i in range(expected_m)]
    ref_meta = ordered[0][0]
    is_multi_host = bool(plan_meta.get("multi_host", False))
    id_keys = ("orig_config_sha256", "quant_weights_sha256", "orig_weight_files") if is_multi_host else ("orig_model", "quant_model")
    for key in ("plan_signature", *id_keys, "activation", "dtype", "layers_evaluated"):
        if key not in ref_meta:
            raise EvalError(f"Multi-suite eval shard 0 missing required metadata key {key!r}")
        for s_idx, (meta, _arrs) in enumerate(ordered[1:], start=1):
            if meta.get(key) != ref_meta.get(key):
                raise EvalError(
                    f"Multi-suite shard metadata mismatch on {key!r}: shard 0 has {ref_meta.get(key)!r} "
                    f"!= shard {s_idx} {meta.get(key)!r}"
                )
    for key in ("plan_signature", *id_keys, "activation", "dtype"):
        if ref_meta.get(key) != plan_meta.get(key):
            raise EvalError(
                f"Multi-suite shard {key!r} mismatch vs plan: got {ref_meta.get(key)!r} != expected {plan_meta.get(key)!r}"
            )
    if int(ref_meta.get("sim_tp", 1)) != int(plan_meta.get("sim_tp", 1)):
        raise EvalError(
            f"Multi-suite shard 'sim_tp' mismatch vs plan: got {ref_meta.get('sim_tp', 1)!r} != expected {plan_meta.get('sim_tp', 1)!r}"
        )

    ref_in_samples = list(ref_meta.get("suite_in_sample_warnings") or ())
    if len(ref_in_samples) != len(plan_meta["suites"]):
        raise EvalError("Multi-suite shard suite_in_sample_warnings length mismatch")
    for s_idx, (meta, _arrs) in enumerate(ordered[1:], start=1):
        if list(meta.get("suite_in_sample_warnings") or ()) != ref_in_samples:
            raise EvalError(f"Multi-suite shard {s_idx} suite_in_sample_warnings mismatch vs shard 0")

    active_ta: tuple[int, int, int | None] | None = None
    for s_idx, (meta, _arrs) in enumerate(ordered):
        passes = meta.get("passes") or {}
        if any(isinstance(pm, dict) and pm.get("status") == "ok" for pm in passes.values()):
            blk = int(meta["a8_block_size"]) if meta.get("a8_block_size") is not None else None
            triple = (int(meta["tensors_applied"]), int(meta["a8_matrices"]), blk)
            if active_ta is None:
                active_ta = triple
            elif triple != active_ta:
                raise EvalError(
                    f"Multi-suite shard {s_idx} (tensors_applied, a8_matrices, a8_block_size)={triple} != {active_ta}"
                )

    suite_results: list[tuple[dict[str, Any], dict[str, Any] | None, list[str], bool]] = []
    for si, sp in enumerate(plan_meta["suites"]):
        p1_key = str(sp["pass1_key"])
        r1, p1_oom = _reconstruct_pass_from_shards(ordered, pass_key=p1_key, prefix=p1_key, expected_pass=sp["pass1"])
        if p1_oom or r1 is None:
            raise EvalError(f"Multi-suite shard hit OOM on primary pass {p1_key!r} (suite={sp['name']!r})")
        merge_warns: list[str] = []
        r2: dict[str, Any] | None = None
        if sp.get("dual_pass") and sp.get("pass2") is not None:
            p2_key = str(sp["pass2_key"])
            r2, p2_oom = _reconstruct_pass_from_shards(ordered, pass_key=p2_key, prefix=p2_key, expected_pass=sp["pass2"])
            if p2_oom:
                merge_warns.append(OOM_PASS2_WARNING)
        suite_results.append((r1, r2, merge_warns, bool(ref_in_samples[si])))

    return suite_results, int(ref_meta["layers_evaluated"])


def _build_multisuite_shard_plan(
    *,
    orig_dir: Path,
    quant_path: Path,
    prepared_suites: list[dict[str, Any]],
    suite_row_lens: list[tuple[list[int], list[int]]],
    num_shards: int,
    eff_bs: int,
    activation: str,
    sim_tp: int,
    dtype: str,
    collect_flips: bool,
    max_host_ram_bytes: int | None,
    multi_host: bool = False,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Build balanced cross-pass multi-suite shard plan metadata + packed token/mask tensors."""
    def _build_pass_plan(
        ids_p: torch.Tensor,
        ti_p: dict[str, Any],
        rl_p: list[int],
        pass_name: str | None,
        ranges: list[tuple[int, int]],
    ) -> dict[str, Any]:
        n_p, s_p = int(ids_p.shape[0]), int(ids_p.shape[1])
        return {
            "pass_name": pass_name,
            "total_rows": n_p,
            "seq_len": s_p,
            "eff_bs": eff_bs,
            "trimmed_ids_sha256": str(ti_p["trimmed_ids_sha256"]),
            "ids_sha256": str(ti_p.get("ids_sha256", ti_p["trimmed_ids_sha256"])),
            "sha256": str(ti_p["sha256"]),
            "ranges": [[int(a), int(b)] for a, b in ranges],
            "row_token_sha256s": [row_slice_sha256(ids_p, rl_p, a, b) for a, b in ranges],
            "row_lengths": rl_p,
            "row_categories": ti_p.get("row_categories"),
            "row_sub_domains": ti_p.get("row_sub_domains"),
            "row_sub_langs": ti_p.get("row_sub_langs"),
            "score_tokens_mode": str(ti_p["score_tokens_mode"]),
            "unpacked_single_doc": bool(ti_p.get("unpacked_single_doc", False)),
        }

    raw_pass_ranges: list[list[tuple[int, int]]] = []
    raw_pass_costs: list[list[float]] = []
    suite_pass_slots: list[tuple[int, int | None]] = []
    for s, (rl1, rl2) in zip(prepared_suites, suite_row_lens):
        n1, s1 = int(s["ids_1"].shape[0]), int(s["ids_1"].shape[1])
        r1 = compute_batch_aligned_ranges(n1, num_shards, eff_bs, row_lens=rl1)
        idx1 = len(raw_pass_ranges)
        raw_pass_ranges.append(r1)
        raw_pass_costs.append([slice_compute_cost(a, b, eff_bs, rl1, s1) for a, b in r1])
        idx2: int | None = None
        if s["dual_pass"] and s["ids_2"] is not None and s["score_mask_2"] is not None and s["text_info_2"] is not None:
            n2, s2 = int(s["ids_2"].shape[0]), int(s["ids_2"].shape[1])
            r2 = compute_batch_aligned_ranges(n2, num_shards, eff_bs, row_lens=rl2)
            idx2 = len(raw_pass_ranges)
            raw_pass_ranges.append(r2)
            raw_pass_costs.append([slice_compute_cost(a, b, eff_bs, rl2, s2) for a, b in r2])
        suite_pass_slots.append((idx1, idx2))

    balanced_ranges = balance_cross_pass_ranges(raw_pass_ranges, raw_pass_costs)

    suite_plans: list[dict[str, Any]] = []
    tensor_dict: dict[str, torch.Tensor] = {}
    for si, (s, (rl1, rl2), (idx1, idx2)) in enumerate(zip(prepared_suites, suite_row_lens, suite_pass_slots)):
        sname = str(s["name"])
        p1_key = f"s{si}_p1"
        p1_name = f"{sname}:standard_4k" if s["dual_pass"] else sname
        p1_plan = _build_pass_plan(s["ids_1"], s["text_info_1"], rl1, p1_name, balanced_ranges[idx1])
        tensor_dict[f"{p1_key}_ids"] = s["ids_1"]
        tensor_dict[f"{p1_key}_mask"] = s["score_mask_1"]

        p2_key: str | None = None
        p2_plan: dict[str, Any] | None = None
        if idx2 is not None:
            p2_key = f"s{si}_p2"
            p2_plan = _build_pass_plan(s["ids_2"], s["text_info_2"], rl2, f"{sname}:long_16k", balanced_ranges[idx2])
            tensor_dict[f"{p2_key}_ids"] = s["ids_2"]
            tensor_dict[f"{p2_key}_mask"] = s["score_mask_2"]

        km_val = str(
            s["text_info_1"].get("kl_mask_mode", "off" if str(s["text_info_1"]["score_tokens_mode"]) == "all" else "auto")
        )
        suite_plans.append({
            "name": sname,
            "score_tokens_mode": str(s["text_info_1"]["score_tokens_mode"]),
            "kl_mask_mode": km_val,
            "dual_pass": bool(p2_plan is not None),
            "pass1_key": p1_key,
            "pass2_key": p2_key,
            "pass1": p1_plan,
            "pass2": p2_plan,
        })

    plan_sig = _compute_multisuite_plan_signature(
        orig_model=orig_dir,
        quant_model=quant_path,
        activation=activation,
        sim_tp=int(sim_tp),
        dtype=dtype,
        suite_plans=suite_plans,
    )
    plan_meta: dict[str, Any] = {
        "format": MULTISUITE_SHARD_PLAN_FORMAT,
        "plan_signature": plan_sig,
        "orig_model": str(orig_dir.resolve()),
        "quant_model": str(quant_path.resolve()),
        "activation": activation,
        "sim_tp": int(sim_tp),
        "dtype": dtype,
        "num_shards": int(num_shards),
        "collect_flips": bool(collect_flips),
        **({"max_host_ram_bytes": int(max_host_ram_bytes)} if max_host_ram_bytes is not None else {}),
        "suites": suite_plans,
    }
    if multi_host:
        orig_cfg_sha, quant_w_sha = model_identity_digests(orig_dir, quant_path)
        plan_meta["multi_host"] = True
        plan_meta["orig_config_sha256"] = orig_cfg_sha
        plan_meta["quant_weights_sha256"] = quant_w_sha
        plan_meta["orig_weight_files"] = original_weight_files(orig_dir)
    return plan_meta, tensor_dict


def run_sharded_multisuite_eval(
    *,
    gpu_ids: list[str],
    orig_dir: Path,
    quant_path: Path,
    prepared_suites: list[dict[str, Any]],
    batch_size: int | None,
    logit_chunk: int,
    activation: str,
    sim_tp: int = 1,
    dtype: str,
    model_settings: str | Path | None,
    trust_remote_code: bool,
    extract_row_lens_fn: Callable[[torch.Tensor, dict], list[int]],
    quiet: bool = False,
    shard_tmp_dir: str | Path | None = None,
    collect_flips: bool = False,
    max_host_ram_bytes: int | None = None,
    ref_cache: str | Path | Any | None = "auto",
    worker_device_env_fn: Callable[[str], tuple[str, dict[str, str]]] | None = None,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any] | None, list[str], bool]], int, int] | None:
    """Orchestrate multi-GPU sharded multi-suite single-pass ``fitq eval`` across ``gpu_ids``."""
    from fitq import eval_shards as fq_shards

    stagger_s = parse_stagger_seconds()
    eff_bs = int(batch_size) if batch_size is not None else 1
    if eff_bs < 1:
        raise EvalError(f"--batch-size must be >= 1, got {batch_size}")

    max_active = 0
    suite_row_lens: list[tuple[list[int], list[int]]] = []
    for s in prepared_suites:
        rl1 = extract_row_lens_fn(s["ids_1"], s["text_info_1"])
        raw1 = compute_batch_aligned_ranges(int(s["ids_1"].shape[0]), len(gpu_ids), eff_bs, row_lens=rl1)
        max_active = max(max_active, sum(1 for a, b in raw1 if b > a))
        rl2: list[int] = []
        if s["dual_pass"] and s["ids_2"] is not None and s["text_info_2"] is not None:
            rl2 = extract_row_lens_fn(s["ids_2"], s["text_info_2"])
            raw2 = compute_batch_aligned_ranges(int(s["ids_2"].shape[0]), len(gpu_ids), eff_bs, row_lens=rl2)
            max_active = max(max_active, sum(1 for a, b in raw2 if b > a))
        suite_row_lens.append((rl1, rl2))

    if max_active <= 1:
        return None

    m_spawn = max_active
    use_gpus = list(gpu_ids[:m_spawn])
    plan_meta, tensor_dict = _build_multisuite_shard_plan(
        orig_dir=orig_dir,
        quant_path=quant_path,
        prepared_suites=prepared_suites,
        suite_row_lens=suite_row_lens,
        num_shards=m_spawn,
        eff_bs=eff_bs,
        activation=activation,
        sim_tp=sim_tp,
        dtype=dtype,
        collect_flips=collect_flips,
        max_host_ram_bytes=max_host_ram_bytes,
        multi_host=False,
    )
    suite_plans = plan_meta["suites"]

    if not quiet:
        suite_desc = ", ".join(
            f"{sp['name']}({sp['pass1']['total_rows']}@{sp['pass1']['seq_len']}"
            + (f"+{sp['pass2']['total_rows']}@{sp['pass2']['seq_len']}" if sp.get("pass2") else "")
            + ")"
            for sp in suite_plans
        )
        print(
            f"[fitq eval] multi-suite sharding {len(suite_plans)} suite(s) [{suite_desc}] "
            f"across {m_spawn} GPU(s) ({','.join(use_gpus)}), batch_size={eff_bs}",
            flush=True,
        )

    tmp_base: str | None = None
    if shard_tmp_dir is not None:
        base_p = Path(shard_tmp_dir)
        base_p.mkdir(parents=True, exist_ok=True)
        tmp_base = str(base_p)

    dev_env_fn = fq_shards._default_worker_device_and_env if worker_device_env_fn is None else worker_device_env_fn

    prev_sigterm = None
    install_sigterm = hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread()
    if install_sigterm:
        def _on_sigterm(_signum, _frame):
            raise SystemExit(143)
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        with tempfile.TemporaryDirectory(prefix="fitq_eval_ms_shards_", dir=tmp_base) as td:
            td_path = Path(td)
            try:
                plan_meta_path = _save_multisuite_shard_plan(td_path, plan_meta=plan_meta, tensor_dict=tensor_dict)
                shard_paths = [td_path / f"shard_{k}_of_{m_spawn}.npz" for k in range(m_spawn)]
                procs: list[tuple[int, str, subprocess.Popen]] = []
                try:
                    for k, gid in enumerate(use_gpus):
                        if k > 0 and stagger_s > 0.0:
                            time.sleep(stagger_s)
                        w_dev, w_env = dev_env_fn(gid)
                        from fitq.eval_ref_cache import EvalRefCache as _EvalRefCache

                        rc_arg = (
                            ("auto" if ref_cache.mode == "auto" else str(ref_cache.cache_dir))
                            if isinstance(ref_cache, _EvalRefCache)
                            else ("auto" if ref_cache is None else str(ref_cache))
                        )
                        worker_argv = [
                            "--orig", str(orig_dir),
                            "--quant", str(quant_path),
                            "--activation", activation,
                            "--sim-tp", str(int(sim_tp)),
                            "--dtype", dtype,
                            "--logit-chunk", str(int(logit_chunk)),
                            "--device", w_dev,
                            "--ref-cache", rc_arg,
                            "--_shard", f"{k}/{m_spawn}",
                            "--_shard-plan", str(plan_meta_path),
                            "--_shard-out", str(shard_paths[k]),
                        ]
                        if model_settings is not None:
                            worker_argv.extend(["--model-settings", str(model_settings)])
                        if trust_remote_code:
                            worker_argv.append("--trust-remote-code")
                        if quiet:
                            worker_argv.append("--_quiet")
                        proc = spawn_stage("fitq.eval", worker_argv, extra_env=w_env)
                        procs.append((k, gid, proc))

                    pending = list(procs)
                    while pending:
                        still_running: list[tuple[int, str, subprocess.Popen]] = []
                        for k, gid, proc in pending:
                            rc = proc.poll()
                            if rc is None:
                                still_running.append((k, gid, proc))
                            elif rc != 0:
                                terminate_procs([p for _, _, p in procs if p is not proc])
                                raise EvalError(
                                    f"fitq eval multi-suite shard {k}/{m_spawn} (gpu={gid}) failed with exit code {rc}"
                                )
                        pending = still_running
                        if pending:
                            try:
                                pending[0][2].wait(timeout=0.2)
                            except subprocess.TimeoutExpired:
                                pass
                except BaseException:
                    terminate_procs([p for _, _, p in procs])
                    raise

                suite_results, layers_evaluated = merge_multisuite_shard_payloads(shard_paths, plan_meta=plan_meta)
                return suite_results, layers_evaluated, m_spawn
            finally:
                from fitq.convert.shared_experts import cleanup_shared_experts_at

                cleanup_shared_experts_at(td_path)
    finally:
        if install_sigterm and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def run_multisuite_shard_worker(
    *,
    shard_spec: str,
    shard_out: Path,
    shard_plan: Path,
    orig_dir: Path,
    quant_path: Path,
    activation: str,
    sim_tp: int = 1,
    dtype: str,
    dev: torch.device,
    dt: torch.dtype,
    dev_str: str,
    logit_chunk: int,
    model_settings: str | Path | None,
    trust_remote_code: bool = False,
    ref_cache: str | Path | Any | None = "auto",
    quiet: bool,
    run_passes_fn: Callable[..., list[dict[str, Any] | None]],
    check_overlap_fn: Callable[..., bool],
) -> Path:
    """Execute one multi-suite shard worker (ALL suites in ONE layer loop) and save its compact ``.npz``."""
    from fitq.convert.families import load_arch

    disable_matmul_tf32()
    k, m = parse_shard_spec(shard_spec)
    plan_meta, plan_tensors = _load_multisuite_shard_plan(shard_plan)
    is_multi_host = bool(plan_meta.get("multi_host", False))
    orig_cfg_sha, quant_w_sha = model_identity_digests(orig_dir, quant_path) if is_multi_host else (None, None)

    if int(plan_meta.get("num_shards", -1)) != m:
        raise EvalError(f"Shard worker num_shards mismatch: --_shard {shard_spec!r} vs plan num_shards={plan_meta.get('num_shards')}")
    if is_multi_host:
        if orig_cfg_sha != plan_meta.get("orig_config_sha256"):
            raise EvalError(
                f"Multi-host shard orig config.json SHA-256 mismatch: {orig_cfg_sha!r} != {plan_meta.get('orig_config_sha256')!r}"
            )
        if quant_w_sha != plan_meta.get("quant_weights_sha256"):
            raise EvalError(
                f"Multi-host shard quant weights SHA-256 mismatch: {quant_w_sha!r} != {plan_meta.get('quant_weights_sha256')!r}"
            )
        files = original_weight_files(orig_dir)
        expected = plan_meta.get("orig_weight_files")
        if not isinstance(expected, dict):
            raise EvalError("Multi-host shard plan missing original weight files; use the same FITQ version on all hosts")
        if files != expected:
            changed = sorted(k for k in files.keys() | expected.keys() if files.get(k) != expected.get(k))
            raise EvalError(f"Multi-host shard original weight files mismatch: {changed}; check for a stale index")
    else:
        if str(orig_dir.resolve()) != str(plan_meta.get("orig_model")):
            raise EvalError(f"Shard worker orig_model mismatch: {orig_dir.resolve()} != {plan_meta.get('orig_model')}")
        if str(quant_path.resolve()) != str(plan_meta.get("quant_model")):
            raise EvalError(f"Shard worker quant_model mismatch: {quant_path.resolve()} != {plan_meta.get('quant_model')}")
    if activation != str(plan_meta.get("activation")):
        raise EvalError(f"Shard worker activation mismatch: {activation!r} != {plan_meta.get('activation')!r}")
    if int(sim_tp) != int(plan_meta.get("sim_tp", 1)):
        raise EvalError(f"Shard worker sim_tp mismatch: {sim_tp!r} != {plan_meta.get('sim_tp', 1)!r}")
    if dtype != str(plan_meta.get("dtype")):
        raise EvalError(f"Shard worker dtype mismatch: {dtype!r} != {plan_meta.get('dtype')!r}")

    suite_plans = plan_meta["suites"]
    row_shas: dict[str, str] = {}
    for sp in suite_plans:
        for name in ("pass1", "pass2") if sp.get("dual_pass") else ("pass1",):
            key = str(sp[f"{name}_key"])
            row_shas[key] = _verify_shard_tokens(sp[name], plan_tensors.get(f"{key}_ids"), k, key)

    arch = load_arch(orig_dir, device=dev, dtype=dt, settings=model_settings)
    arch.expert_taps_alloc = False
    if quiet:
        arch.offload_log = lambda _m: None
    if (
        not is_multi_host
        and os.name == "posix"
        and m >= 2
        and getattr(arch, "moe", False)
        and hasattr(arch, "configure_shared_experts")
        and getattr(arch, "offload_experts", "auto") != "never"
    ):
        from fitq.convert.shared_experts import attach_peer_shared_experts, estimate_layer_expert_bytes

        est_b = estimate_layer_expert_bytes(arch)
        slot_b = int(est_b * 1.5) if (activation == "a8" and dt == torch.bfloat16) else est_b
        attach_peer_shared_experts(
            arch,
            shard_plan.parent,
            sig=str(plan_meta["plan_signature"])[:24],
            est_layer_bytes=slot_b,
            max_blobs=(2 if est_b >= (8 << 30) else 3),
            log=(lambda _m: None) if (quiet or est_b < (4 << 30)) else print,
        )
        arch.shared_expert_shard = (int(k), int(m))
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    schedule = list(getattr(arch, "schedule", [(l, 0) for l in range(arch.n_layers)]))

    suite_in_sample: list[bool] = []
    fused_specs: list[dict[str, Any]] = []
    pass_slot_map: dict[str, tuple[int, bool]] = {}  # pass_key -> (fused_idx, allow_oom)

    def _make_slice_spec(p_plan: dict[str, Any], p_ids: torch.Tensor, p_mask: torch.Tensor, r0: int, r1: int, allow_oom: bool) -> dict[str, Any]:
        ids_s = p_ids[r0:r1].contiguous()
        mask_s = p_mask[r0:r1].contiguous()
        row_lens_s = [int(x) for x in p_plan["row_lengths"][r0:r1]]
        ti_s = {
            "rows": r1 - r0,
            "seq_len": int(p_plan["seq_len"]),
            "scored_tokens": int(mask_s.sum().item()),
            "total_valid_tokens": int(sum(max(0, ln - 1) for ln in row_lens_s)),
            "score_tokens_mode": str(p_plan["score_tokens_mode"]),
            "unpacked_single_doc": bool(p_plan["unpacked_single_doc"]),
            "row_lengths": row_lens_s,
        }
        base_pname = p_plan.get("pass_name")
        pname_tag = f"{base_pname}:shard{k}/{m}" if base_pname else f"shard{k}/{m}"
        return {
            "ids": ids_s,
            "score_mask": mask_s,
            "text_info": ti_s,
            "batch_size": int(p_plan["eff_bs"]),
            "pass_name": pname_tag,
            "allow_oom": allow_oom,
        }

    with HxFile(quant_path, device=reader_device(dev)) as hx:
        lin_names = hx.linear_names()
        for sp in suite_plans:
            p1_plan = sp["pass1"]
            suite_in_sample.append(bool(check_overlap_fn(
                quant_path,
                str(p1_plan["sha256"]),
                ids_sha256=p1_plan.get("ids_sha256"),
                trimmed_ids_sha256=p1_plan.get("trimmed_ids_sha256"),
                hx_meta=hx.header.get("meta"),
            )))
            p1_key = str(sp["pass1_key"])
            r0_1, r1_1 = int(p1_plan["ranges"][k][0]), int(p1_plan["ranges"][k][1])
            if r1_1 > r0_1:
                pass_slot_map[p1_key] = (len(fused_specs), False)
                fused_specs.append(_make_slice_spec(
                    p1_plan, plan_tensors[f"{p1_key}_ids"], plan_tensors[f"{p1_key}_mask"], r0_1, r1_1, allow_oom=False,
                ))
            if sp.get("dual_pass") and sp.get("pass2") is not None:
                p2_plan = sp["pass2"]
                p2_key = str(sp["pass2_key"])
                r0_2, r1_2 = int(p2_plan["ranges"][k][0]), int(p2_plan["ranges"][k][1])
                if r1_2 > r0_2:
                    pass_slot_map[p2_key] = (len(fused_specs), True)
                    fused_specs.append(_make_slice_spec(
                        p2_plan, plan_tensors[f"{p2_key}_ids"], plan_tensors[f"{p2_key}_mask"], r0_2, r1_2, allow_oom=True,
                    ))

        fused_res: list[dict[str, Any] | None] = []
        if fused_specs:
            sig_params = inspect.signature(run_passes_fn).parameters
            passes_extra: dict[str, Any] = {}
            if "num_shards" in sig_params:
                passes_extra["num_shards"] = m
            if "sim_tp" in sig_params:
                passes_extra["sim_tp"] = int(sim_tp)
            if bool(plan_meta.get("collect_flips")) and "collect_flips" in sig_params:
                passes_extra["collect_flips"] = True
            if "max_host_ram_bytes" in sig_params and plan_meta.get("max_host_ram_bytes") is not None:
                passes_extra["max_host_ram_bytes"] = int(plan_meta["max_host_ram_bytes"])
            if "spill_tmp_dir" in sig_params:
                passes_extra["spill_tmp_dir"] = shard_plan.parent
            if "ref_cache_store" in sig_params:
                from fitq.eval_ref_cache import resolve_ref_cache as _resolve_ref_cache

                passes_extra["ref_cache_store"] = _resolve_ref_cache(ref_cache, quiet=quiet)
            if "orig_dir" in sig_params:
                passes_extra["orig_dir"] = orig_dir
            if "model_settings" in sig_params:
                passes_extra["model_settings"] = model_settings
            if "trust_remote_code" in sig_params:
                passes_extra["trust_remote_code"] = bool(trust_remote_code)
            fused_res = run_passes_fn(
                arch, hx, lin_names,
                pass_specs=fused_specs,
                takes_app=takes_app, schedule=schedule,
                logit_chunk=logit_chunk, activation=activation,
                dev=dev, dt=dt, dtype=dtype,
                orig_name=orig_dir.name, quant_name=quant_path.name, dev_str=dev_str, quiet=quiet,
                release_untied_embed=True,
                **passes_extra,
            )

    passes_meta: dict[str, Any] = {}
    all_arrays: dict[str, np.ndarray] = {}
    tensors_applied = a8_matrices = 0
    a8_block_size: int | None = None
    skipped_tables: list[str] = []

    def _pack_one(p_key: str, p_plan: dict[str, Any]) -> None:
        nonlocal tensors_applied, a8_matrices, a8_block_size
        r0, r1 = int(p_plan["ranges"][k][0]), int(p_plan["ranges"][k][1])
        if p_key in pass_slot_map:
            f_idx, allow_oom = pass_slot_map[p_key]
            res_p = fused_res[f_idx]
            status = "ok" if res_p is not None else ("oom" if allow_oom else "empty")
        else:
            res_p, status = None, "empty"
        if res_p is not None:
            tensors_applied = int(res_p["tensors_applied"])
            a8_matrices = int(res_p["a8_matrices"])
            if res_p.get("a8_block_size") is not None:
                a8_block_size = int(res_p["a8_block_size"])
            for st_name in res_p.get("skipped_tables") or ():
                if st_name not in skipped_tables:
                    skipped_tables.append(str(st_name))
        pm_out, arrs_out = pack_pass_result(
            p_key,
            res_p,
            pass_name=p_plan.get("pass_name"),
            status=status,
            total_rows=int(p_plan["total_rows"]),
            seq_len=int(p_plan["seq_len"]),
            eff_bs=int(p_plan["eff_bs"]),
            trimmed_ids_sha256=str(p_plan["trimmed_ids_sha256"]),
            r0=r0,
            r1=r1,
            row_token_sha256=row_shas[p_key],
            row_lengths=[int(x) for x in p_plan["row_lengths"][r0:r1]],
            row_categories=_slice_optional_list(p_plan.get("row_categories"), r0, r1),
            row_sub_domains=_slice_optional_list(p_plan.get("row_sub_domains"), r0, r1),
            row_sub_langs=_slice_optional_list(p_plan.get("row_sub_langs"), r0, r1),
        )
        passes_meta[p_key] = pm_out
        all_arrays.update(arrs_out)

    for sp in suite_plans:
        _pack_one(str(sp["pass1_key"]), sp["pass1"])
        if sp.get("dual_pass") and sp.get("pass2") is not None:
            _pack_one(str(sp["pass2_key"]), sp["pass2"])

    shard_meta: dict[str, Any] = {
        "format": EVAL_SHARD_FORMAT,
        "multisuite": True,
        "shard_idx": k,
        "num_shards": m,
        "plan_signature": str(plan_meta["plan_signature"]),
        "orig_model": str(orig_dir.resolve()),
        "quant_model": str(quant_path.resolve()),
        **(
            {"orig_config_sha256": orig_cfg_sha, "quant_weights_sha256": quant_w_sha, "orig_weight_files": files}
            if is_multi_host
            else {}
        ),
        "activation": activation,
        "sim_tp": int(sim_tp),
        "dtype": dtype,
        "layers_evaluated": len(schedule),
        "tensors_applied": tensors_applied,
        "a8_matrices": a8_matrices,
        **({"a8_block_size": int(a8_block_size)} if a8_block_size is not None else {}),
        "skipped_tables": skipped_tables,
        "suite_in_sample_warnings": suite_in_sample,
        "warnings": [],
        "passes": passes_meta,
    }
    save_shard_payload(shard_out, shard_meta, all_arrays)
    return shard_out


# ----------------------------------------------------------------------------------------------------------------------
# Multi-Suite Single-Pass Coordinator
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_suites(
    orig_model: str | Path,
    quant_model: str | Path,
    suites: Sequence[str] | Mapping[str, str | Sequence[str]],
    *,
    rows: int | None = None,
    preset: str | None = None,
    seq_len: int | None = None,
    no_long: bool = False,
    batch_size: int | None = None,
    logit_chunk: int = 256,
    domain_weights: str | dict[str, float] | None = None,
    score_tokens: str = "auto",
    kl_mask: str = "auto",
    activation: str = "a8",
    sim_tp: int = 1,
    device: str = "auto",
    gpus: str | None = None,
    dtype: str = "bf16",
    model_settings: str | Path | None = None,
    trust_remote_code: bool = False,
    tokenizer: Any = None,
    quiet: bool = False,
    shard_tmp_dir: str | Path | None = None,
    dump_flips: str | Path | None = None,
    max_host_ram_bytes: int | None = None,
    table_row_permute: bool = False,
    table_row_hook: Callable[[str, np.ndarray, int], np.ndarray] | None = None,
    table_cache_bytes: int | None = None,
    spill_stats_out: dict[str, int] | None = None,
    ref_cache: str | Path | Any | None = "auto",
) -> dict[str, Any]:
    """Evaluate multiple named suites in ONE shared streaming pass over the model layers.

    Returns a ``fitq-eval-multisuite/1`` dict whose ``suites[name]`` entries are standard
    ``fitq-eval/1`` reports bit-for-bit identical to separate ``evaluate_checkpoint`` runs.
    """
    from fitq import eval as fq_eval

    disable_matmul_tf32()
    t0 = time.time()
    parsed_suites = parse_suite_specs(suites, default_source_fn=fq_eval.default_eval_source)
    eff_rows = fq_eval.resolve_eval_rows(rows, preset)
    preset_key = str(preset).strip().lower() if preset is not None else None
    activation = str(activation).strip().lower()
    if activation not in fq_eval.ACTIVATION_ROUTES:
        raise EvalError(f"Unsupported activation route {activation!r}: expected one of {fq_eval.ACTIVATION_ROUTES}")
    sim_tp = int(sim_tp)
    if sim_tp < 1:
        raise EvalError(f"--sim-tp must be >= 1, got {sim_tp}")
    if sim_tp > 1 and activation != "a8":
        raise EvalError(f"--sim-tp {sim_tp} requires --activation a8 (got {activation!r})")
    score_mode, kl_mask_mode = resolve_eval_mask_modes(score_tokens, kl_mask)
    if batch_size is not None and int(batch_size) < 1:
        raise EvalError(f"--batch-size must be >= 1, got {batch_size}")
    from fitq.eval_ref_cache import resolve_ref_cache as _resolve_ref_cache

    ref_cache_store = _resolve_ref_cache(ref_cache, quiet=quiet)
    gpu_ids = parse_eval_gpus(gpus, device=device)
    if trust_remote_code:
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"

    try:
        orig_dir = resolve_model_dir(orig_model)
    except PlanError as e:
        raise EvalError(str(e)) from None

    quant_path = resolve_weights_path(quant_model)
    if not quant_path.is_file():
        raise EvalError(f"FITQ weights file not found: {quant_path}")
    refuse_ragged_decoder_layers(quant_path, "fitq eval")

    dt = torch.bfloat16 if dtype == "bf16" else torch.float32

    tokenizer_box: list[Any] = [tokenizer]
    prepared_suites: list[dict[str, Any]] = []
    for suite_name, text_specs in parsed_suites:
        prepared_suites.append(prepare_eval_suite(
            text_specs,
            orig_dir,
            rows=rows,
            eff_rows=eff_rows,
            preset_key=preset_key,
            seq_len=seq_len,
            no_long=no_long,
            domain_weights=domain_weights,
            score_mode=score_mode,
            kl_mask_mode=kl_mask_mode,
            trust_remote_code=trust_remote_code,
            tokenizer_box=tokenizer_box,
            quiet=quiet,
            suite_label=suite_name,
        ))
    tokenizer_box[0] = None

    # Multi-GPU sharded multi-suite execution
    if len(gpu_ids) >= 2:
        sharded = run_sharded_multisuite_eval(
            gpu_ids=gpu_ids,
            orig_dir=orig_dir,
            quant_path=quant_path,
            prepared_suites=prepared_suites,
            batch_size=batch_size,
            logit_chunk=logit_chunk,
            activation=activation,
            sim_tp=sim_tp,
            dtype=dtype,
            model_settings=model_settings,
            trust_remote_code=trust_remote_code,
            extract_row_lens_fn=fq_eval._extract_row_lens,
            quiet=quiet,
            shard_tmp_dir=shard_tmp_dir,
            collect_flips=(dump_flips is not None),
            max_host_ram_bytes=max_host_ram_bytes,
            ref_cache=ref_cache,
        )
        if sharded is not None:
            suite_pass_res, layers_eval_s, eff_shards = sharded
            used_gpus = list(gpu_ids[:eff_shards])
            return _assemble_sharded_multisuite_report(
                prepared_suites=prepared_suites, suite_pass_res=suite_pass_res, layers_eval=layers_eval_s,
                orig_dir=orig_dir, quant_path=quant_path, dev_str=f"cuda:{','.join(used_gpus)}",
                dtype=dtype, activation=activation, sim_tp=sim_tp, preset_key=preset_key,
                t0=t0, dump_flips=dump_flips, quiet=quiet, gpus=used_gpus,
            )

    # Single-device execution (ONE model load, ONE HxFile open, ONE _run_eval_passes layer walk)
    if gpu_ids:
        if not torch.cuda.is_available():
            raise EvalError(
                f"--gpus {gpus!r} requested CUDA execution, but torch.cuda.is_available() is False"
            )
        dev_str = resolve_single_gpu_device(gpu_ids[0])
    else:
        if device == "auto":
            from fitq.probe import detect_best_device

            dev_str = detect_best_device()
        else:
            dev_str = device
    dev = torch.device(dev_str)

    from fitq.convert.families import load_arch

    arch = load_arch(orig_dir, device=dev, dtype=dt, settings=model_settings)
    arch.expert_taps_alloc = False
    if quiet:
        arch.offload_log = lambda _m: None
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    schedule = list(getattr(arch, "schedule", [(l, 0) for l in range(arch.n_layers)]))

    with HxFile(quant_path, device=reader_device(dev)) as hx:
        lin_names = hx.linear_names()
        suite_in_sample: list[bool] = []
        pass_specs: list[dict[str, Any]] = []
        suite_pass_indices: list[tuple[int, int | None]] = []

        for s in prepared_suites:
            in_samp = fq_eval._check_calib_overlap(
                quant_path,
                s["text_info_1"]["sha256"],
                ids_sha256=s["text_info_1"].get("ids_sha256"),
                trimmed_ids_sha256=s["text_info_1"].get("trimmed_ids_sha256"),
                hx_meta=hx.header.get("meta"),
            )
            suite_in_sample.append(bool(in_samp))
            if in_samp and not quiet:
                print(
                    f"WARNING: [{s['name']}] evaluation text hash matches the checkpoint's calibration text "
                    "(results are in-sample, not held-out).",
                    file=sys.stderr,
                )
            p1_idx = len(pass_specs)
            pass_specs.append({
                "ids": s["ids_1"],
                "score_mask": s["score_mask_1"],
                "text_info": s["text_info_1"],
                "batch_size": batch_size,
                "pass_name": (f"{s['name']}:standard_4k" if s["dual_pass"] else str(s["name"])),
                "allow_oom": False,
            })
            p2_idx: int | None = None
            if s["dual_pass"] and s["ids_2"] is not None and s["score_mask_2"] is not None and s["text_info_2"] is not None:
                p2_idx = len(pass_specs)
                pass_specs.append({
                    "ids": s["ids_2"],
                    "score_mask": s["score_mask_2"],
                    "text_info": s["text_info_2"],
                    "batch_size": batch_size,
                    "pass_name": f"{s['name']}:long_16k",
                    "allow_oom": True,
                })
            suite_pass_indices.append((p1_idx, p2_idx))

        pass_results = fq_eval._run_eval_passes(
            arch, hx, lin_names,
            pass_specs=pass_specs,
            takes_app=takes_app, schedule=schedule,
            logit_chunk=logit_chunk, activation=activation, sim_tp=sim_tp,
            dev=dev, dt=dt, dtype=dtype,
            orig_name=orig_dir.name, quant_name=quant_path.name, dev_str=dev_str, quiet=quiet,
            release_untied_embed=True,
            collect_flips=(dump_flips is not None),
            table_row_permute=table_row_permute,
            table_row_hook=table_row_hook,
            table_cache_bytes=table_cache_bytes,
            max_host_ram_bytes=max_host_ram_bytes,
            spill_tmp_dir=shard_tmp_dir,
            spill_stats_out=spill_stats_out,
            ref_cache_store=ref_cache_store,
            orig_dir=orig_dir,
            model_settings=model_settings,
            trust_remote_code=trust_remote_code,
        )

    reports_by_name = {}
    for s, in_samp, (p1_idx, p2_idx) in zip(prepared_suites, suite_in_sample, suite_pass_indices):
        r1 = pass_results[p1_idx]
        assert r1 is not None
        r2: dict[str, Any] | None = pass_results[p2_idx] if p2_idx is not None else None
        if p2_idx is not None and r2 is None:
            s["warn_fn"](OOM_PASS2_WARNING)
        reports_by_name[s["name"]] = fq_eval._build_eval_report(
            r1=r1,
            r2=r2,
            ids_1=s["ids_1"],
            ids_2=s["ids_2"],
            text_info_1=s["text_info_1"],
            text_info_2=s["text_info_2"],
            orig_dir=orig_dir,
            quant_path=quant_path,
            dev_str=dev_str,
            dtype=dtype,
            activation=activation,
            sim_tp=sim_tp,
            preset_key=preset_key,
            in_sample_warning=in_samp,
            layers_evaluated=len(schedule),
            eval_warnings=s["eval_warnings"],
            warn_fn=s["warn_fn"],
            t0=t0,
            dump_flips=_resolve_suite_flip_path(dump_flips, s["name"]),
        )

    first_rep = next(iter(reports_by_name.values()))
    return {
        "format": MULTISUITE_REPORT_FORMAT,
        "orig_model": first_rep["orig_model"],
        "quant_model": first_rep["quant_model"],
        "device": dev_str,
        "dtype": dtype,
        "activation_route": activation,
        "suite_names": list(reports_by_name.keys()),
        "suite_count": len(reports_by_name),
        "layers_evaluated": int(len(schedule)),
        "elapsed_s": round(time.time() - t0, 2),
        "suites": reports_by_name,
    }


def format_multisuite_report(ms_report: dict[str, Any]) -> str:
    """Render per-suite reports followed by a compact multi-suite summary table."""
    suites: dict[str, dict[str, Any]] = ms_report.get("suites") or {}
    blocks: list[str] = []
    for name, rep in suites.items():
        blocks.append(f">>> Suite: {name}\n" + format_eval_report(rep))
    summary = [
        "",
        "FITQ Multi-Suite Single-Pass Summary",
        "=" * 92,
        f"  Original model:   {ms_report.get('orig_model', '-')}",
        f"  Quantized model:  {ms_report.get('quant_model', '-')}",
        f"  Suites evaluated: {ms_report.get('suite_count', len(suites))} in 1 layer walk ({ms_report.get('layers_evaluated', 0)} layer passes, {float(ms_report.get('elapsed_s', 0.0)):.1f}s)",
        "-" * 92,
        f"  {'Suite':<18s} {'Docs':>4s} {'Tokens':>9s} {'KL mean':>9s} {'KL macro':>9s} {'RevKL':>9s} {'Top-1':>7s} {'HC flips':>12s} {'dPPL':>7s}",
    ]
    for name, rep in suites.items():
        m = rep["metrics"]
        docs = int(m.get("doc_count", rep.get("text", {}).get("rows", 0)))
        toks = int(rep.get("tokens_evaluated", 0))
        kmac = f"{m['kl_macro_mean']:.5f}" if isinstance(m.get("kl_macro_mean"), (int, float)) else "-"
        rkl = f"{m['rev_kl_mean']:.5f}" if isinstance(m.get("rev_kl_mean"), (int, float)) else "-"
        hc_s = f"{m['hc_flip_rate'] * 100:.3f}% ({m['hc_flips']})"
        summary.append(
            f"  {name:<18s} {docs:>4d} {toks:>9,d} {m['kl_mean']:>9.5f} {kmac:>9s} {rkl:>9s} "
            f"{m['top1_match'] * 100:>6.2f}% {hc_s:>12s} {m['rel_delta_ppl_pct']:>+6.2f}%"
        )
    summary.append("=" * 92)
    return "\n\n".join(blocks) + "\n" + "\n".join(summary)


def _assemble_sharded_multisuite_report(
    *,
    prepared_suites: list[dict[str, Any]],
    suite_pass_res: list[tuple[dict[str, Any], dict[str, Any] | None, list[str], bool]],
    layers_eval: int,
    orig_dir: Path,
    quant_path: Path,
    dev_str: str,
    dtype: str,
    activation: str,
    sim_tp: int,
    preset_key: str | None,
    t0: float,
    dump_flips: str | Path | None,
    quiet: bool,
    gpus: list[str] | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from fitq import eval as fq_eval

    reports_by_name: dict[str, dict[str, Any]] = {}
    for s, (r1_s, r2_s, merge_warns, in_sample_s) in zip(prepared_suites, suite_pass_res):
        _check_merged_score_masks(r1_s, r2_s, s["score_mask_1"], s["score_mask_2"])
        for w_m in merge_warns:
            s["warn_fn"](w_m)
        if in_sample_s and not quiet:
            print(
                f"WARNING: [{s['name']}] evaluation text hash matches the checkpoint's calibration text "
                "(results are in-sample, not held-out).",
                file=sys.stderr,
            )
        reports_by_name[s["name"]] = fq_eval._build_eval_report(
            r1=r1_s, r2=r2_s, ids_1=s["ids_1"], ids_2=s["ids_2"],
            text_info_1=s["text_info_1"], text_info_2=s["text_info_2"],
            orig_dir=orig_dir, quant_path=quant_path, dev_str=dev_str, dtype=dtype,
            activation=activation, sim_tp=sim_tp, preset_key=preset_key,
            in_sample_warning=in_sample_s, layers_evaluated=layers_eval,
            eval_warnings=s["eval_warnings"], warn_fn=s["warn_fn"], t0=t0,
            gpus=gpus, dump_flips=_resolve_suite_flip_path(dump_flips, s["name"]),
        )
    first_rep = next(iter(reports_by_name.values()))
    out = {
        "format": MULTISUITE_REPORT_FORMAT,
        "orig_model": first_rep["orig_model"],
        "quant_model": first_rep["quant_model"],
        "device": dev_str,
        "dtype": dtype,
        "activation_route": activation,
        "suite_names": list(reports_by_name.keys()),
        "suite_count": len(reports_by_name),
        "layers_evaluated": int(layers_eval),
        "elapsed_s": round(time.time() - t0, 2),
        "suites": reports_by_name,
    }
    if gpus is not None:
        out["gpus"] = gpus
    if extra_fields:
        out.update(extra_fields)
    return out


@torch.no_grad()
def evaluate_suites_multihost(
    orig_model: str | Path,
    quant_model: str | Path,
    suites: Sequence[str] | Mapping[str, str | Sequence[str]] | None,
    *,
    shard_spec: str,
    shard_dir: str | Path,
    rows: int | None = None,
    preset: str | None = None,
    seq_len: int | None = None,
    no_long: bool = False,
    batch_size: int | None = None,
    logit_chunk: int = 256,
    domain_weights: str | dict[str, float] | None = None,
    score_tokens: str = "auto",
    kl_mask: str = "auto",
    activation: str = "a8",
    sim_tp: int = 1,
    device: str = "auto",
    dtype: str = "bf16",
    model_settings: str | Path | None = None,
    trust_remote_code: bool = False,
    tokenizer: Any = None,
    quiet: bool = False,
    dump_flips: str | Path | None = None,
    max_host_ram_bytes: int | None = None,
    ref_cache: str | Path | Any | None = "auto",
    poll_interval_s: float = 1.0,
    timeout_s: float = 7200.0,
) -> dict[str, Any] | None:
    """Run deterministic multi-host sharded multi-suite ``fitq eval`` over a shared directory.

    Shard ``0/M`` (lead) builds ``plan_meta.json`` + ``plan_tensors.pt``, evaluates its slice,
    waits for peer ``shard_k_of_M.npz`` receipts, merges them via ``merge_multisuite_shard_payloads``,
    and returns the standard ``fitq-eval-multisuite/1`` report. Peer shards ``k/M`` (``k > 0``)
    wait for ``plan_meta.json``, verify model digests, write their shard receipt, and return ``None``.
    """
    from fitq import eval as fq_eval

    disable_matmul_tf32()
    t0 = time.time()
    k, m = parse_shard_spec(shard_spec)
    sdir = Path(shard_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    plan_meta_path = sdir / "plan_meta.json"
    shard_out = sdir / f"shard_{k}_of_{m}.npz"

    activation = str(activation).strip().lower()
    if activation not in fq_eval.ACTIVATION_ROUTES:
        raise EvalError(f"Unsupported activation route {activation!r}: expected one of {fq_eval.ACTIVATION_ROUTES}")
    sim_tp = int(sim_tp)
    if sim_tp < 1 or (sim_tp > 1 and activation != "a8"):
        raise EvalError(f"Invalid --sim-tp {sim_tp} with --activation {activation!r}")
    if trust_remote_code:
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"
    try:
        orig_dir = resolve_model_dir(orig_model)
    except PlanError as e:
        raise EvalError(str(e)) from None
    quant_path = resolve_weights_path(quant_model)
    if not quant_path.is_file():
        raise EvalError(f"FITQ weights file not found: {quant_path}")

    if device == "auto":
        from fitq.probe import detect_best_device
        dev_str = detect_best_device()
    else:
        dev_str = device
    dev = torch.device(dev_str)
    dt = torch.bfloat16 if dtype == "bf16" else torch.float32
    poll_s = max(0.01, float(poll_interval_s))
    deadline = t0 + max(0.05, float(timeout_s))

    prepared_suites: list[dict[str, Any]] = []
    preset_key = str(preset).strip().lower() if preset is not None else None
    plan_meta: dict[str, Any] = {}

    if k == 0:
        stale = [
            p.name for p in sorted(sdir.iterdir())
            if p.name in ("plan_meta.json", "plan_tensors.pt")
            or (p.name.startswith("shard_") and p.name.endswith(".npz"))
        ]
        if stale:
            raise EvalError(
                f"Multi-host eval --shard-dir {sdir} already contains stale shard/plan file(s) {stale}; "
                "use a fresh directory so peers cannot race on prior plans"
            )
        if not suites:
            raise EvalError("Multi-host eval shard 0 requires --suite NAME=SRC")
        parsed_suites = parse_suite_specs(suites, default_source_fn=fq_eval.default_eval_source)
        eff_rows = fq_eval.resolve_eval_rows(rows, preset)
        score_mode, kl_mask_mode = resolve_eval_mask_modes(score_tokens, kl_mask)
        eff_bs = int(batch_size) if batch_size is not None else 1
        if eff_bs < 1:
            raise EvalError(f"--batch-size must be >= 1, got {batch_size}")
        tokenizer_box: list[Any] = [tokenizer]
        for suite_name, text_specs in parsed_suites:
            prepared_suites.append(prepare_eval_suite(
                text_specs, orig_dir, rows=rows, eff_rows=eff_rows, preset_key=preset_key,
                seq_len=seq_len, no_long=no_long, domain_weights=domain_weights,
                score_mode=score_mode, kl_mask_mode=kl_mask_mode,
                trust_remote_code=trust_remote_code, tokenizer_box=tokenizer_box,
                quiet=quiet, suite_label=suite_name,
            ))
        tokenizer_box[0] = None
        suite_row_lens = [
            (
                fq_eval._extract_row_lens(s["ids_1"], s["text_info_1"]),
                fq_eval._extract_row_lens(s["ids_2"], s["text_info_2"])
                if (s["dual_pass"] and s["ids_2"] is not None and s["text_info_2"] is not None)
                else [],
            )
            for s in prepared_suites
        ]
        plan_meta, tensor_dict = _build_multisuite_shard_plan(
            orig_dir=orig_dir, quant_path=quant_path, prepared_suites=prepared_suites,
            suite_row_lens=suite_row_lens, num_shards=m, eff_bs=eff_bs,
            activation=activation, sim_tp=sim_tp, dtype=dtype,
            collect_flips=(dump_flips is not None), max_host_ram_bytes=max_host_ram_bytes,
            multi_host=True,
        )
        _save_multisuite_shard_plan(sdir, plan_meta=plan_meta, tensor_dict=tensor_dict)
    else:
        while not plan_meta_path.is_file():
            if time.time() >= deadline:
                raise EvalError(f"Multi-host eval shard {k}/{m} timed out waiting for {plan_meta_path}")
            time.sleep(poll_s)

    run_multisuite_shard_worker(
        shard_spec=f"{k}/{m}", shard_out=shard_out, shard_plan=plan_meta_path,
        orig_dir=orig_dir, quant_path=quant_path, activation=activation, sim_tp=sim_tp,
        dtype=dtype, dev=dev, dt=dt, dev_str=dev_str, logit_chunk=logit_chunk,
        model_settings=model_settings, trust_remote_code=trust_remote_code,
        ref_cache=ref_cache, quiet=quiet,
        run_passes_fn=fq_eval._run_eval_passes, check_overlap_fn=fq_eval._check_calib_overlap,
    )
    if k != 0:
        return None

    shard_paths = [sdir / f"shard_{i}_of_{m}.npz" for i in range(m)]
    for p in shard_paths[1:]:
        while not p.is_file():
            if time.time() >= deadline:
                raise EvalError(f"Multi-host eval lead timed out waiting for peer shard {p.name}")
            time.sleep(poll_s)

    suite_pass_res, layers_eval = merge_multisuite_shard_payloads(shard_paths, plan_meta=plan_meta)
    return _assemble_sharded_multisuite_report(
        prepared_suites=prepared_suites, suite_pass_res=suite_pass_res, layers_eval=layers_eval,
        orig_dir=orig_dir, quant_path=quant_path, dev_str=f"{dev_str} (x{m} hosts)",
        dtype=dtype, activation=activation, sim_tp=sim_tp, preset_key=preset_key,
        t0=t0, dump_flips=dump_flips, quiet=quiet,
        extra_fields={"multi_host": True, "num_shards": m},
    )


def run_multisuite_cli(a, *, max_host_ram_bytes: int | None, eff_gpus: str | None) -> int:
    """Handle ``--suite`` and multi-host ``--shard K/M --shard-dir DIR`` CLI execution."""
    mh_shard = getattr(a, "mh_shard", None)
    shard_dir = getattr(a, "shard_dir", None)
    if (mh_shard is None) != (shard_dir is None):
        print("fitq eval: error: --shard and --shard-dir must be provided together", file=sys.stderr)
        return 2
    if a.text:
        print(
            "fitq eval: error: Cannot combine --suite with --eval-set/--text; pass all datasets via --suite NAME=SRC",
            file=sys.stderr,
        )
        return 2
    try:
        if mh_shard is not None:
            ms_report = evaluate_suites_multihost(
                a.orig, a.quant, a.suites, shard_spec=mh_shard, shard_dir=shard_dir,
                rows=a.rows, preset=("full" if a.full else None), seq_len=a.seq_len,
                no_long=bool(a.no_long), batch_size=1, logit_chunk=a.logit_chunk,
                domain_weights=a.domain_weights, score_tokens=a.score_tokens,
                activation=a.activation, sim_tp=int(a.sim_tp), device=a.device, dtype=a.dtype,
                model_settings=a.model_settings, trust_remote_code=a.trust_remote_code,
                quiet=a.json, dump_flips=a.dump_flips, max_host_ram_bytes=max_host_ram_bytes,
                ref_cache=a.ref_cache, timeout_s=float(getattr(a, "shard_timeout", 7200.0)),
            )
            if ms_report is None:
                return 0
        else:
            ms_report = evaluate_suites(
                a.orig, a.quant, a.suites, rows=a.rows, preset=("full" if a.full else None), seq_len=a.seq_len,
                no_long=bool(a.no_long), batch_size=1, logit_chunk=a.logit_chunk,
                domain_weights=a.domain_weights, score_tokens=a.score_tokens,
                activation=a.activation, sim_tp=int(a.sim_tp), device=a.device, gpus=eff_gpus, dtype=a.dtype,
                model_settings=a.model_settings, trust_remote_code=a.trust_remote_code, quiet=a.json,
                shard_tmp_dir=(Path(a.out_dir) if a.out_dir else (Path(a.out).parent if a.out else None)),
                dump_flips=a.dump_flips, max_host_ram_bytes=max_host_ram_bytes, ref_cache=a.ref_cache,
            )
    except (EvalError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"fitq eval: error: {e}", file=sys.stderr)
        return 2

    if a.out_dir or a.out:
        from fitq.convert.runtime.atomic import atomic_write_json

        if a.out_dir:
            out_dir_p = Path(a.out_dir)
            out_dir_p.mkdir(parents=True, exist_ok=True)
            for s_name, s_rep in ms_report["suites"].items():
                atomic_write_json(out_dir_p / f"{s_name}.json", s_rep, indent=2, trailing_newline=True)
        if a.out:
            atomic_write_json(a.out, ms_report, indent=2, trailing_newline=True)

    if a.json:
        print(json.dumps(ms_report, indent=2))
    else:
        print(format_multisuite_report(ms_report))
    return 0

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Auto-generated Hugging Face model card (``README.md``) for converted FITQ 2.0 checkpoints.

Writes a clean, path-free ``README.md`` with valid YAML frontmatter, an explicit loader
warning (plain ``transformers.from_pretrained()`` does not load FITQ weights yet), and an
exact quantization summary computed directly from ``fitq_manifest.json``.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from fitq.budget import memory as mem
from fitq.convert.a8 import a8_block_size_for
from fitq.convert.runtime.atomic import atomic_write_text
from fitq.format import codes as fitq_codes
from fitq.format import header as hx
from fitq.format.hadamard import (
    TP_COL_SHARDED_SUFFIXES,
    TP_ROW_SHARDED_SUFFIXES,
    is_fused_gate_up_name,
    native_tp_compatibility,
)

MODEL_CARD_MARKER = "<!-- fitq-generated-model-card -->"
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_HF_CACHE_MODELS_RE = re.compile(r"(?:^|[\\/])models--([A-Za-z0-9._-]+)--([A-Za-z0-9._-]+)(?:[\\/]|$)")
_LOCAL_ROOT_PREFIXES = frozenset({
    "home", "users", "mnt", "tmp", "var", "opt", "etc", "root", "data", "srv", "Volumes", "private",
})
_YAML_SAFE_SCALAR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+ -]*$")


def _yaml_scalar(value: str) -> str:
    """Format a single-line YAML scalar safely without pulling in PyYAML."""
    s = str(value).strip()
    if s and _YAML_SAFE_SCALAR_RE.match(s) and s.lower() not in ("true", "false", "null", "yes", "no", "on", "off"):
        return s
    return json.dumps(s, ensure_ascii=False)


def _clean_repo_or_name(raw: str | Path | None) -> str | None:
    """Extract a clean HF repo ID (``org/model``) or folder basename; never return local filesystem paths."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # Detect Hugging Face hub cache layout: .../models--<org>--<repo>/snapshots/<rev>
    m_cache = _HF_CACHE_MODELS_RE.search(s)
    if m_cache:
        return f"{m_cache.group(1)}/{m_cache.group(2)}"
    # Direct HF repo ID (org/model) — never a local absolute/relative path or drive path
    if (
        _HF_REPO_ID_RE.match(s)
        and not s.startswith((".", "~", "/"))
        and ".." not in s
        and s.split("/", 1)[0].lower() not in {p.lower() for p in _LOCAL_ROOT_PREFIXES}
    ):
        return s
    # Otherwise reduce any filesystem path strictly to its clean basename
    s_norm = s.replace("\\", "/").rstrip("/")
    if not s_norm:
        return None
    parts = [p for p in s_norm.split("/") if p and p not in (".", "..")]
    if not parts:
        return None
    # Strip Windows drive letters like "C:"
    if len(parts) == 1 and parts[0].endswith(":"):
        return None
    leaf = parts[-1]
    if leaf == hx.MANIFEST_NAME and len(parts) >= 2:
        leaf = parts[-2]
    if ":" in leaf:
        return None
    return leaf


def infer_base_model(
    source_model_dir: Path | str | None,
    *,
    out_dir: Path | str | None = None,
    base_model_hint: str | None = None,
) -> str:
    """Infer a clean, path-free ``base_model`` identifier (HF repo ID or clean folder name)."""
    # 1. Explicit hint if it's an HF repo ID
    if base_model_hint:
        cleaned = _clean_repo_or_name(base_model_hint)
        if cleaned and "/" in cleaned:
            return cleaned
    # 2. Hugging Face hub cache layout on source_model_dir
    if source_model_dir is not None:
        m_cache = _HF_CACHE_MODELS_RE.search(str(source_model_dir))
        if m_cache:
            return f"{m_cache.group(1)}/{m_cache.group(2)}"
    # 3. Source or output config.json _name_or_path (only when it's a clean HF repo ID, never a local path)
    for d in (source_model_dir, out_dir):
        if d is None:
            continue
        cfg_p = Path(d) / "config.json"
        if not cfg_p.is_file():
            continue
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(cfg, dict):
            nop = cfg.get("_name_or_path")
            if isinstance(nop, str) and nop.strip():
                cleaned_nop = _clean_repo_or_name(nop)
                if cleaned_nop and "/" in cleaned_nop:
                    return cleaned_nop
    # 4. Clean basename from explicit hint, source_model_dir, or out_dir
    for cand in (base_model_hint, source_model_dir, out_dir):
        cleaned = _clean_repo_or_name(cand)
        if cleaned:
            return cleaned
    return "unknown-model"


def parse_source_license(source_model_dir: Path | str | None) -> str | None:
    """Parse ``license`` from source ``README.md`` YAML frontmatter if present and clean."""
    if source_model_dir is None:
        return None
    readme_p = Path(source_model_dir) / "README.md"
    if not readme_p.is_file():
        return None
    try:
        lines = readme_p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    if not lines or lines[0].strip() != "---":
        return None
    fm_lines: list[str] = []
    for ln in lines[1:]:
        if ln.strip() in ("---", "..."):
            break
        fm_lines.append(ln)
    else:
        return None
    for ln in fm_lines:
        if ln.startswith((" ", "\t")):
            continue
        key, sep, rest = ln.partition(":")
        if not sep or key.strip().lower() != "license":
            continue
        val = rest.strip()
        if not val:
            return None
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            val = val[1:-1].strip()
        else:
            val = val.split("#", 1)[0].strip()
        if not val or val.startswith(("[", "{", "|", ">")) or "/" in val or "\\" in val:
            return None
        return val
    return None


def _is_col_sharded_tensor(name: str) -> bool:
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    return stem.endswith(TP_COL_SHARDED_SUFFIXES)


def _is_row_sharded_tensor(name: str) -> bool:
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    return stem.endswith(TP_ROW_SHARDED_SUFFIXES)


def _is_fused_gate_up_tensor(name: str, shape: list, tensors: dict) -> bool:
    if not is_fused_gate_up_name(name):
        return False
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    if stem.endswith(".gate_up"):
        down_name = (
            name[: -len(".gate_up")] + ".down"
            if name.endswith(".gate_up")
            else stem[: -len(".gate_up")] + ".down.weight"
        )
        down_e = tensors.get(down_name)
        if isinstance(down_e, dict):
            dsh = down_e.get("shape")
            if isinstance(dsh, list) and len(dsh) >= 2 and int(dsh[-1]) == int(shape[-2]):
                return False
    return True


def summarize_manifest_for_model_card(out_dir: Path | str) -> dict[str, Any]:
    """Read ``fitq_manifest.json`` in ``out_dir`` and compute exact model-card quantization metrics."""
    folder = Path(out_dir)
    man_path = hx.resolve_weights_path(folder)
    _, hdr, _ = hx.read_header_text(man_path)
    meta = hdr.get("meta") or {}
    tensors = hdr.get("tensors") or {}
    snap = str(meta.get("snapshot") or "2.0")
    shards = meta.get("shards") or []

    code_counts: Counter[str] = Counter()
    code_params: Counter[str] = Counter()
    code_bpw: dict[str, float] = {}
    text_coded_bits_sum = 0.0
    text_coded_params = 0
    gpu_bytes = 0
    gpu_params = 0
    host_table_bytes = 0
    host_table_formats: set[str] = set()
    vision_bytes = 0
    vision_params = 0
    mtp_bytes = 0
    mtp_params = 0
    has_vision = False
    has_mtp = False
    col_sharded: list[tuple[int, int]] = []
    row_sharded: list[tuple[int, int]] = []
    fused_gate_up: list[tuple[int, int]] = []

    for name, e in sorted(tensors.items()):
        kind = str(e.get("kind") or "")
        role = str(e.get("role") or "other")
        shape = e.get("shape") or []
        numel = int(math.prod(int(x) for x in shape)) if shape else 0
        parts = e.get("parts") or {}

        part_bytes = 0
        for pname in sorted(parts):
            try:
                _, _, _, nb, _ = hx.safetensors_part_spec(name, e, pname, snapshot=snap)
                part_bytes += int(nb)
            except Exception:
                pass

        is_table = role in ("table", "table_const")
        is_vis = mem.is_vision_name(name, role)
        is_mtp = role in ("mtp", "mtp_experts", "mtp_fc")
        if is_vis:
            has_vision = True
            vision_bytes += part_bytes
            if kind != "signs":
                vision_params += numel
        elif is_mtp:
            has_mtp = True
            mtp_bytes += part_bytes
            if kind != "signs":
                mtp_params += numel

        if is_table:
            host_table_bytes += part_bytes
            if kind == "packedrow":
                c = str(e.get("code") or "")
                host_table_formats.add(f"packedrow ({c})" if c else "packedrow")
            else:
                host_table_formats.add(kind)
        else:
            gpu_bytes += part_bytes
            if kind != "signs":
                gpu_params += numel

        if kind == "packed":
            c = str(e.get("code") or "")
            if c in fitq_codes.CODES_20:
                cb = float(fitq_codes.CODES_20[c]["bits"])
                code_counts[c] += 1
                code_params[c] += numel
                code_bpw[c] = cb
                if not is_table and not is_vis and not is_mtp:
                    text_coded_bits_sum += cb * numel
                    text_coded_params += numel
        elif kind == "plain8":
            code_counts["plain8"] += 1
            code_params["plain8"] += numel
            code_bpw["plain8"] = 8.0
            if not is_table and not is_vis and not is_mtp:
                text_coded_bits_sum += 8.0 * numel
                text_coded_params += numel
        elif kind == "packedrow" and not is_table:
            c = str(e.get("code") or "")
            if c in fitq_codes.CODES_20:
                cb = float(fitq_codes.CODES_20[c]["bits"])
                code_counts[c] += 1
                code_params[c] += numel
                code_bpw[c] = cb
                if not is_vis and not is_mtp:
                    text_coded_bits_sum += cb * numel
                    text_coded_params += numel

        if kind in ("packed", "plain8") and isinstance(shape, list) and len(shape) >= 2:
            if _is_col_sharded_tensor(name):
                col_sharded.append((int(shape[-1]), int(e.get("rot_in") or 1)))
            if _is_fused_gate_up_tensor(name, shape, tensors):
                fused_gate_up.append((int(shape[-2]), int(e.get("rot_out") or 1)))
            elif _is_row_sharded_tensor(name):
                row_sharded.append((int(shape[-2]), int(e.get("rot_out") or 1)))

    try:
        a8_blk = a8_block_size_for(snap, meta=meta)
    except ValueError:
        a8_blk = 128
    native_tp = native_tp_compatibility(
        col_sharded, row_sharded=row_sharded, fused_gate_up=fused_gate_up, a8_block_size=a8_blk,
    )

    total_coded_params = sum(code_params.values())
    codes_detail = []
    for c in sorted(code_counts, key=lambda k: (code_bpw.get(k, 99.0), k)):
        p_cnt = int(code_params[c])
        codes_detail.append({
            "code": c,
            "bits_per_weight": code_bpw[c],
            "tensors": int(code_counts[c]),
            "params": p_cnt,
            "share_pct": round((100.0 * p_cnt / total_coded_params), 2) if total_coded_params > 0 else 0.0,
        })

    man_bytes = man_path.stat().st_size if man_path.is_file() else 0
    total_disk_bytes = man_bytes + sum(int(s.get("bytes") or 0) for s in shards)
    eff_gpu_bpw = round((gpu_bytes * 8.0) / float(gpu_params), 2) if gpu_params > 0 else 0.0
    text_gpu_bytes = max(0, gpu_bytes - vision_bytes - mtp_bytes)
    text_gpu_params = max(0, gpu_params - vision_params - mtp_params)
    text_gpu_bpw = round((text_gpu_bytes * 8.0) / float(text_gpu_params), 2) if text_gpu_params > 0 else eff_gpu_bpw
    text_coded_bpw = (
        round(text_coded_bits_sum / float(text_coded_params), 2)
        if text_coded_params > 0
        else text_gpu_bpw
    )

    return {
        "snapshot": snap,
        "shards": len(shards),
        "total_disk_bytes": total_disk_bytes,
        "gpu_weight_bytes": gpu_bytes,
        "gpu_weight_params": gpu_params,
        "text_gpu_weight_bytes": text_gpu_bytes,
        "text_gpu_weight_params": text_gpu_params,
        "text_gpu_bpw": text_gpu_bpw,
        "text_coded_bpw": text_coded_bpw,
        "effective_gpu_bpw": eff_gpu_bpw,
        "host_table_bytes": host_table_bytes,
        "host_table_formats": sorted(host_table_formats),
        "has_vision": has_vision,
        "vision_bytes": vision_bytes,
        "has_mtp": has_mtp,
        "mtp_bytes": mtp_bytes,
        "codes": codes_detail,
        "native_tp": native_tp,
        "a8_block_size": a8_blk,
    }


def _fmt_size(nbytes: int) -> str:
    gb = float(nbytes) / float(mem.GB)
    gib = float(nbytes) / float(mem.GIB)
    if gb >= 0.1:
        return f"{gb:.2f} GB ({gib:.2f} GiB)"
    mb = float(nbytes) / 1e6
    return f"{mb:.2f} MB"


def render_model_card(
    summary: dict[str, Any],
    *,
    base_model: str,
    license_id: str | None = None,
) -> str:
    """Render complete Hugging Face model card Markdown with YAML frontmatter."""
    pipeline_tag = "image-text-to-text" if summary.get("has_vision") else "text-generation"
    fm: list[str] = [
        "---",
        f"base_model: {_yaml_scalar(base_model)}",
        "base_model_relation: quantized",
    ]
    if license_id:
        fm.append(f"license: {_yaml_scalar(license_id)}")
    fm.extend([
        f"pipeline_tag: {pipeline_tag}",
        "tags:",
        "  - fitq",
        "  - quantized",
        "---",
    ])

    eff_bpw = float(summary.get("effective_gpu_bpw") or 0.0)
    text_bpw = float(summary.get("text_gpu_bpw") or eff_bpw)
    coded_bpw = float(summary.get("text_coded_bpw") or text_bpw)
    raw_target = summary.get("target_bpw")
    title_bpw = float(raw_target) if raw_target is not None else coded_bpw
    title_name = base_model.split("/")[-1]
    tp_list = summary.get("native_tp") or [1]
    tp_str = ", ".join(f"TP={n}" for n in tp_list)
    shards_n = int(summary.get("shards") or 1)
    shard_s = f"{shards_n} shard" if shards_n == 1 else f"{shards_n} shards"
    gpu_b = int(summary.get("gpu_weight_bytes") or 0)
    text_b = int(summary.get("text_gpu_weight_bytes") if summary.get("text_gpu_weight_bytes") is not None else gpu_b)
    vis_b = int(summary.get("vision_bytes") or 0)
    mtp_b = int(summary.get("mtp_bytes") or 0)
    aux_b = vis_b + mtp_b

    lines = [
        *fm,
        "",
        f"# {title_name} (FITQ 2.0 — {title_bpw:.2f} bpw)",
        "",
        "## Quantization Summary",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| **Base Model** | `{base_model}` |",
        f"| **Format** | FITQ 2.0 (`{summary.get('snapshot', '2.0')}`, {shard_s}) |",
    ]
    if raw_target is not None:
        lines.append(f"| **Target Bitrate** | `{title_bpw:.2f} bpw` |")
    if aux_b > 0 and text_b < gpu_b:
        aux_parts = []
        if vis_b > 0:
            aux_parts.append(f"{_fmt_size(vis_b)} vision")
        if mtp_b > 0:
            aux_parts.append(f"{_fmt_size(mtp_b)} MTP drafter")
        aux_desc = " + ".join(aux_parts)
        lines.append(f"| **Text-Only GPU Weight Size** | {_fmt_size(text_b)} (`{text_bpw:.2f} bpw` incl. scales) |")
        lines.append(f"| **Total GPU Weight Size** | {_fmt_size(gpu_b)} (`{eff_bpw:.2f} bpw`, includes {aux_desc}) |")
    else:
        lines.append(f"| **Effective GPU Bitrate** | `{eff_bpw:.2f} bpw` |")
        lines.append(f"| **GPU Weight Size** | {_fmt_size(gpu_b)} |")
    host_b = int(summary.get("host_table_bytes") or 0)
    if host_b > 0:
        ht_fmt = ", ".join(f"`{f}`" for f in (summary.get("host_table_formats") or [])) or "host table"
        lines.append(f"| **Host Tables** | {_fmt_size(host_b)} ({ht_fmt}) |")
    lines.extend([
        f"| **Total On-Disk Size** | {_fmt_size(int(summary.get('total_disk_bytes') or 0))} |",
        f"| **Native TP Compatibility** | {tp_str} |",
        f"| **Activation Quantization** | Block-{summary.get('a8_block_size') or 128} dynamic `A8` |",
    ])

    codes = summary.get("codes") or []
    if codes:
        lines.extend([
            "",
            "### Codes Used",
            "",
            "| Code | Exact Bits / Weight | Tensors | Weight Share |",
            "|---|---:|---:|---:|",
        ])
        for c in codes:
            lines.append(
                f"| `{c['code']}` | `{float(c['bits_per_weight']):.2f} bpw` | "
                f"{int(c['tensors']):,} | {float(c['share_pct']):.1f}% |"
            )

    lines.extend([
        "",
        "## Integrity Verification",
        "",
        "```bash",
        "fitq verify .",
        "```",
        "",
        "Created with [FITQ](https://github.com/Morrowmake/fitq).",
        "",
        MODEL_CARD_MARKER,
        "",
    ])
    return "\n".join(lines)


def write_model_card(
    out_dir: Path | str,
    *,
    source_model_dir: Path | str | None = None,
    base_model_hint: str | None = None,
) -> Path | None:
    """Atomically write ``<out_dir>/README.md`` unless an unrelated hand-authored ``README.md`` already exists.

    Returns the written ``Path`` or ``None`` if an unrelated existing ``README.md`` was preserved.
    """
    folder = Path(out_dir)
    readme_p = folder / "README.md"
    if readme_p.exists():
        try:
            existing = readme_p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return None
        if MODEL_CARD_MARKER not in existing:
            return None

    summary = summarize_manifest_for_model_card(folder)
    base_model = infer_base_model(source_model_dir, out_dir=folder, base_model_hint=base_model_hint)
    license_id = parse_source_license(source_model_dir)
    content = render_model_card(summary, base_model=base_model, license_id=license_id)
    atomic_write_text(readme_p, content)
    return readme_p

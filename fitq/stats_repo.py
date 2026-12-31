# SPDX-License-Identifier: Apache-2.0
"""Per-model calibration statistics repository export, verification, and loading.

Repository layout (avoids root JSON scanner collisions by keeping ONLY ``sensitivity.json`` at root):
  - ``sensitivity.json``        Unchanged ``fitq-sensitivity/2`` numeric payload with sanitized model identity
  - ``meta/recipe.json``        Schema, model/panel/tokenizer digests, FITQ recipe/solver/file digests
  - ``meta/fisher_rows.json``   Exact selected Fisher row IDs (and optional positions/domains/counts)
  - ``prepared/<render-id>/``   Optional exact tokenized model-specific view & masks
  - ``hout/``                   Default lossless upper-triangle safetensors ``H_out`` (optional at load time:
                                omitting ``hout/`` still allows standalone root ``sensitivity.json`` loading)
"""
from __future__ import annotations

import argparse
import copy
import errno
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any

from fitq import __version__ as FITQ_VERSION
from fitq.convert.runtime.atomic import atomic_write_json, atomic_write_text

STATS_RECIPE_SCHEMA = "fitq-stats-recipe/1"
PREPARED_MANIFEST_FORMAT = "fitq-quant-panel-prepared/1"
HOUT_SAFETENSORS_FORMAT = "fitq-hout-safetensors/1"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")

_LOCAL_FILE_EXTS = frozenset({
    ".jsonl", ".txt", ".json", ".csv", ".tsv", ".parquet", ".pt", ".pth", ".bin",
    ".gz", ".bz2", ".xz", ".tar", ".zip", ".md", ".yaml", ".yml", ".safetensors",
})
_TOKENIZER_DIGEST_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "special_tokens_map.json",
    "chat_template.jinja",
)
_NUMERIC_SENS_SECTIONS = frozenset({
    "units",
    "domain_units",
    "expert_fisher",
    "route_counts",
    "routed_energy",
    "domain_signed_diagnostics",
    "domain_scored_tokens",
    "expert_errors",
})
_ABS_LOCAL_PATH_RE = re.compile(
    r"(?:^|[\s'\"])(?:/" + r"Users/|/home/|/mnt/|/var/|/tmp/|/data/|/srv/|/opt/|[A-Za-z]:\\)"
)


class StatsRepoError(ValueError):
    """Hard refusal for invalid, incomplete, mismatched, or corrupted model stats repositories."""


_IO_CHUNK_BYTES = 256 * 1024
_ENOMEM_MAX_RETRIES = 40
_ENOMEM_BACKOFF_STEP_S = 0.05
_ENOMEM_BACKOFF_MAX_S = 2.0
_FADVISE_INTERVAL_BYTES = 16 << 20
_O_BINARY = getattr(os, "O_BINARY", 0)


def _sha256_fadvise_enabled() -> bool:
    """Only evict in ``file_sha256`` when explicitly opted in via ``FITQ_CONVERT_FADVISE_DONTNEED``."""
    raw = os.environ.get("FITQ_CONVERT_FADVISE_DONTNEED", "").strip().lower()
    return raw in ("1", "on", "true", "yes")


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _lseek_restore(fd: int, pos: int) -> None:
    try:
        os.lseek(fd, pos, os.SEEK_SET)
    except OSError as e:
        if e.errno != errno.ESPIPE:
            raise


def file_sha256(path: Path | str, *, chunk_bytes: int = _IO_CHUNK_BYTES) -> str:
    """Pure-Python streaming SHA-256 helper (<=256 KiB bounded reads with transient ENOMEM retry; zero torch/numpy)."""
    cs = max(1, min(int(chunk_bytes), _IO_CHUNK_BYTES))
    h = hashlib.sha256()
    fd = os.open(str(path), os.O_RDONLY | _O_BINARY)
    pos = 0
    retries = 0
    last_evicted = 0
    next_fadvise = _FADVISE_INTERVAL_BYTES
    allow_evict = _sha256_fadvise_enabled()
    evicted = False
    try:
        while True:
            try:
                b = os.read(fd, cs)
                if not b:
                    break
                h.update(b)
                pos += len(b)
                retries = 0
                if allow_evict and pos >= next_fadvise:
                    _fadvise_dontneed(fd, last_evicted, pos - last_evicted)
                    last_evicted = pos
                    evicted = True
                    while next_fadvise <= pos:
                        next_fadvise += _FADVISE_INTERVAL_BYTES
            except OSError as e:
                if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                    retries += 1
                    _fadvise_dontneed(fd, 0, 0)
                    last_evicted = pos
                    evicted = True
                    _lseek_restore(fd, pos)
                    time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                    continue
                raise
        if evicted and pos > last_evicted:
            _fadvise_dontneed(fd, last_evicted, 0)
    finally:
        os.close(fd)
    return h.hexdigest()


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_HEX_RE.match(val))


def _is_commit_sha(val: str) -> bool:
    return len(val) == 40 and all(ch in "0123456789abcdefABCDEF" for ch in val)


def _snapshot_sha_from_path(path: Path, *, levels_up: int = 1) -> str | None:
    try:
        cand = path.parents[levels_up - 1].name.strip()
    except IndexError:
        return None
    if _is_commit_sha(cand):
        return cand.lower()
    return None


def _looks_like_local_path(val: str) -> bool:
    s = val.strip()
    if not s:
        return False
    if os.path.isabs(s) or bool(_WIN_DRIVE_RE.match(s)):
        return True
    return bool(_ABS_LOCAL_PATH_RE.search(s))


def _validate_single_segment(name: str, label: str) -> str:
    s = str(name).strip()
    if not s or s in (".", "..") or "/" in s or "\\" in s or "\x00" in s or _WIN_DRIVE_RE.match(s):
        raise StatsRepoError(f"invalid {label} {name!r}: must be a single safe path segment")
    return s


def _validate_rel_repo_path(rel: str, *, allow_prefix: str | None = None, label: str = "path") -> str:
    s = str(rel).strip()
    if not s or "\\" in s or "\x00" in s or s.startswith("/") or _WIN_DRIVE_RE.match(s):
        raise StatsRepoError(f"unsafe {label} {rel!r}: must be a relative POSIX path without traversal")
    parts = s.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise StatsRepoError(f"unsafe {label} {rel!r}: path traversal or empty segment rejected")
    norm = "/".join(parts)
    if allow_prefix is not None and not norm.startswith(allow_prefix):
        raise StatsRepoError(f"unsafe {label} {rel!r}: expected path under {allow_prefix!r}")
    return norm


def _is_missing_hub_entry(exc: BaseException) -> bool:
    return type(exc).__name__ in ("EntryNotFoundError", "LocalEntryNotFoundError", "FileNotFoundError")


def _hf_offline_env_enabled() -> bool:
    """True when ``HF_HUB_OFFLINE`` requests offline-only Hugging Face Hub access."""
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def _is_offline_mode_error(exc: BaseException) -> bool:
    """True when ``exc`` (or its exception chain) is a Hugging Face ``OfflineModeIsEnabled`` error."""
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ == "OfflineModeIsEnabled":
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def is_stats_repo_dir(path: Path | str) -> bool:
    """True when ``path`` is a local directory containing ``meta/recipe.json``."""
    p = Path(path)
    return p.is_dir() and (p / "meta" / "recipe.json").is_file()


def _is_valid_hf_stats_repo_part(repo_part: str, *, explicit_hf: bool) -> bool:
    if "\\" in repo_part or ":" in repo_part:
        return False
    if repo_part.count("/") != 1:
        return False
    org, repo = repo_part.split("/", 1)
    if not org or not repo or org.startswith(".") or repo.startswith("."):
        return False
    if any(ch.isspace() for ch in org) or any(ch.isspace() for ch in repo):
        return False
    if not explicit_hf and Path(repo).suffix.lower() in _LOCAL_FILE_EXTS:
        return False
    return True


def parse_hf_stats_repo_spec(
    src: str | Path,
    *,
    error_cls: type[Exception] = StatsRepoError,
) -> tuple[str, str | None] | None:
    """Parse ``[hf:]owner/repo[@revision]`` for a Hugging Face stats repository, else return ``None``."""
    s = str(src).strip()
    if not s:
        return None
    explicit_hf = s.startswith("hf:")
    if not explicit_hf:
        if "\\" in s or _WIN_DRIVE_RE.match(s):
            return None
        if Path(s).exists() or s.startswith(("/", ".", "~")):
            return None
    body = s[3:].strip() if explicit_hf else s
    if not body:
        raise error_cls(f"invalid HuggingFace stats repository spec: {src!r}")
    if not explicit_hf and Path(body).suffix.lower() in _LOCAL_FILE_EXTS:
        return None

    has_at = "@" in body
    if has_at:
        repo_part, raw_rev = body.split("@", 1)
    else:
        repo_part, raw_rev = body, None

    if not _is_valid_hf_stats_repo_part(repo_part, explicit_hf=explicit_hf):
        if explicit_hf:
            raise error_cls(f"invalid HuggingFace stats repository ID in {src!r} (expected owner/repo)")
        return None

    revision: str | None = None
    if has_at:
        assert raw_rev is not None
        rev = raw_rev.strip()
        if not rev or any(ch.isspace() for ch in rev) or ".." in rev or "\\" in rev:
            raise error_cls(f"invalid revision in HuggingFace stats repository spec: {src!r}")
        revision = rev

    org, repo = repo_part.split("/", 1)
    return f"{org}/{repo}", revision


def is_hf_stats_repo_spec(src: str | Path) -> bool:
    """True iff ``src`` is a Hugging Face ``[hf:]owner/repo[@revision]`` stats repo identifier."""
    s = str(src).strip()
    if not s:
        return False
    if s.startswith("hf:"):
        return True
    if "\\" in s or _WIN_DRIVE_RE.match(s) or Path(s).exists() or s.startswith(("/", ".", "~")):
        return False
    try:
        return parse_hf_stats_repo_spec(s, error_cls=ValueError) is not None
    except ValueError:
        # parse_hf_stats_repo_spec only raises for non-hf: specs when repo_part is a valid owner/repo
        # with a malformed @revision (e.g. "owner/repo@"), so callers treat it as an HF spec and fail closed.
        return True


def list_hf_stats_files(
    repo_id: str,
    *,
    revision: str | None = None,
) -> tuple[list[str], str | None]:
    """Return ``(files, resolved_sha)`` for a Hugging Face dataset repository (mockable seam)."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo_id=repo_id, revision=revision, files_metadata=False)
    siblings = getattr(info, "siblings", None) or ()
    files = [str(s.rfilename) for s in siblings if getattr(s, "rfilename", None)]
    sha = getattr(info, "sha", None)
    return files, (str(sha) if isinstance(sha, str) and sha.strip() else None)


def download_hf_stats_file(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    cache_dir: Path | str | None = None,
) -> Path:
    """Download one file from a Hugging Face stats dataset repository (mockable seam)."""
    from huggingface_hub import hf_hub_download

    eff_local_only = bool(local_files_only) or _hf_offline_env_enabled()
    kw: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "repo_type": "dataset",
        "local_files_only": eff_local_only,
    }
    if revision is not None:
        kw["revision"] = revision
    if cache_dir is not None:
        kw["cache_dir"] = str(cache_dir)
    return Path(hf_hub_download(**kw))


def _materialize_cached_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        try:
            if dst.resolve() == src.resolve():
                return
        except OSError:
            pass
        dst.unlink(missing_ok=True)
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def download_hf_stats_repo(
    repo_id: str,
    *,
    revision: str | None = None,
    include_hout: bool = False,
    include_prepared: bool = False,
    cache_dir: Path | str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Download a model calibration statistics repository from Hugging Face Hub into a local cache directory.

    When ``include_hout=False`` (default for standalone sensitivity/planning), downloads ONLY
    ``sensitivity.json``, ``meta/recipe.json``, and ``meta/fisher_rows.json`` (plus optional
    ``prepared/**`` if ``include_prepared=True``) — never pulling ``hout/`` tensors.

    When ``local_files_only=True``, performs ZERO ``list_hf_stats_files`` / ``HfApi`` calls:
    fetches required root and ``meta/`` files directly from local HF cache and discovers any
    requested ``prepared/`` or ``hout/`` files from ``meta/recipe.json`` and ``hout/manifest.json``.
    """
    base_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get("FITQ_CACHE_DIR") or (Path.home() / ".cache" / "fitq")) / "stats_repos"
    )
    safe_repo = repo_id.replace("/", "__")

    def _make_local_root(eff_rev: str) -> Path:
        safe_rev = re.sub(r"[^A-Za-z0-9._-]+", "_", eff_rev)
        lr = base_cache / safe_repo / safe_rev
        lr.mkdir(parents=True, exist_ok=True)
        return lr

    eff_local_only = bool(local_files_only) or _hf_offline_env_enabled()

    def _dl(rel: str, *, dl_rev: str | None, force_local_only: bool = False) -> Path:
        safe_rel = _validate_rel_repo_path(rel, label="HuggingFace stats file")
        use_local = True if force_local_only else eff_local_only
        try:
            return Path(
                download_hf_stats_file(
                    repo_id,
                    safe_rel,
                    revision=dl_rev,
                    local_files_only=use_local,
                    cache_dir=cache_dir,
                )
            )
        except Exception as exc:
            if not use_local and _is_offline_mode_error(exc):
                raise
            rev_s = f"@{dl_rev}" if dl_rev else ""
            raise StatsRepoError(
                f"failed to download {safe_rel!r} from HuggingFace stats repo {repo_id}{rev_s}: {exc}"
            ) from None

    def _download_offline() -> Path:
        sens_dl = _dl("sensitivity.json", dl_rev=revision, force_local_only=True)
        recipe_dl = _dl("meta/recipe.json", dl_rev=revision, force_local_only=True)
        eff_rev = (
            _snapshot_sha_from_path(sens_dl, levels_up=1)
            or _snapshot_sha_from_path(recipe_dl, levels_up=2)
            or revision
            or "main"
        )
        local_root = _make_local_root(eff_rev)
        _materialize_cached_file(sens_dl, local_root / "sensitivity.json")
        _materialize_cached_file(recipe_dl, local_root / "meta" / "recipe.json")

        try:
            recipe = json.loads(recipe_dl.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StatsRepoError(f"{recipe_dl}: unreadable cached meta/recipe.json ({exc})") from None
        if not isinstance(recipe, dict):
            raise StatsRepoError(f"{recipe_dl}: meta/recipe.json must be a JSON object")

        files_map = recipe.get("files") if isinstance(recipe.get("files"), dict) else {}
        if "meta/fisher_rows.json" in files_map:
            fr_dl = _dl("meta/fisher_rows.json", dl_rev=revision, force_local_only=True)
            _materialize_cached_file(fr_dl, local_root / "meta" / "fisher_rows.json")
        else:
            try:
                fr_dl = Path(
                    download_hf_stats_file(
                        repo_id,
                        "meta/fisher_rows.json",
                        revision=revision,
                        local_files_only=True,
                        cache_dir=cache_dir,
                    )
                )
                _materialize_cached_file(fr_dl, local_root / "meta" / "fisher_rows.json")
            except Exception as exc:
                if not _is_missing_hub_entry(exc):
                    raise StatsRepoError(
                        f"failed to load cached 'meta/fisher_rows.json' for {repo_id}: {exc}"
                    ) from None

        if include_prepared:
            prep_rec = recipe.get("prepared") if isinstance(recipe.get("prepared"), dict) else {}
            mpath_raw = prep_rec.get("manifest_path") if prep_rec.get("included") is not False else None
            if isinstance(mpath_raw, str) and mpath_raw.strip():
                pm_rel = _validate_rel_repo_path(mpath_raw, allow_prefix="prepared/", label="prepared manifest_path")
                pm_dl = _dl(pm_rel, dl_rev=revision, force_local_only=True)
                _materialize_cached_file(pm_dl, local_root / pm_rel)
                try:
                    pman = json.loads(pm_dl.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise StatsRepoError(f"{pm_dl}: unreadable cached prepared manifest ({exc})") from None
                if isinstance(pman, dict) and isinstance(pman.get("files"), dict):
                    pm_parent = PurePosixPath(pm_rel).parent.as_posix()
                    for fname in sorted(pman["files"].keys()):
                        safe_f = _validate_rel_repo_path(fname, label="prepared file")
                        rel_f = _validate_rel_repo_path(
                            f"{pm_parent}/{safe_f}", allow_prefix="prepared/", label="prepared file",
                        )
                        f_dl = _dl(rel_f, dl_rev=revision, force_local_only=True)
                        _materialize_cached_file(f_dl, local_root / rel_f)

        if include_hout:
            hout_rec = recipe.get("hout") if isinstance(recipe.get("hout"), dict) else {}
            hman_raw = hout_rec.get("manifest_path") or "hout/manifest.json"
            hman_rel = _validate_rel_repo_path(str(hman_raw), allow_prefix="hout/", label="hout manifest_path")
            try:
                hman_dl = Path(
                    download_hf_stats_file(
                        repo_id,
                        hman_rel,
                        revision=revision,
                        local_files_only=True,
                        cache_dir=cache_dir,
                    )
                )
            except Exception as exc:
                raise StatsRepoError(
                    f"HuggingFace stats repo {repo_id}: H_out requested but {hman_rel} is absent in local cache ({exc})"
                ) from None
            _materialize_cached_file(hman_dl, local_root / hman_rel)
            try:
                hman = json.loads(hman_dl.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise StatsRepoError(f"{hman_dl}: unreadable cached hout/manifest.json ({exc})") from None
            if not isinstance(hman, dict) or not isinstance(hman.get("files"), dict) or not hman["files"]:
                raise StatsRepoError(f"{hman_dl}: cached hout/manifest.json declares no H_out files")
            hman_parent = PurePosixPath(hman_rel).parent.as_posix()
            for sname in sorted(hman["files"].keys()):
                safe_s = _validate_rel_repo_path(sname, label="H_out shard")
                rel_s = _validate_rel_repo_path(f"{hman_parent}/{safe_s}", allow_prefix="hout/", label="H_out shard")
                s_dl = _dl(rel_s, dl_rev=revision, force_local_only=True)
                _materialize_cached_file(s_dl, local_root / rel_s)
        return local_root

    if eff_local_only:
        return _download_offline()

    try:
        repo_files, resolved_sha = list_hf_stats_files(repo_id, revision=revision)
    except Exception as exc:
        if _is_offline_mode_error(exc):
            return _download_offline()
        rev_s = f"@{revision}" if revision else ""
        raise StatsRepoError(f"failed to list HuggingFace stats repo {repo_id}{rev_s}: {exc}") from None

    file_set = set(repo_files)
    for req in ("sensitivity.json", "meta/recipe.json"):
        if req not in file_set:
            raise StatsRepoError(f"HuggingFace stats repo {repo_id}: missing required file {req!r}")

    want_files: list[str] = ["sensitivity.json", "meta/recipe.json"]
    if "meta/fisher_rows.json" in file_set:
        want_files.append("meta/fisher_rows.json")
    if include_prepared:
        for f in sorted(f for f in repo_files if f.startswith("prepared/")):
            want_files.append(_validate_rel_repo_path(f, allow_prefix="prepared/", label="prepared repo file"))
    if include_hout:
        if "hout/manifest.json" not in file_set:
            raise StatsRepoError(
                f"HuggingFace stats repo {repo_id}: H_out requested but hout/manifest.json is absent"
            )
        want_files.append("hout/manifest.json")
        for f in sorted(
            f for f in repo_files
            if f.startswith("hout/") and f != "hout/manifest.json" and f.endswith(".safetensors")
        ):
            want_files.append(_validate_rel_repo_path(f, allow_prefix="hout/", label="H_out repo file"))

    # Pass caller's revision (None / branch / tag / SHA) so huggingface_hub populates refs/<rev>
    # for subsequent local_files_only=True offline loads.
    downloaded: list[tuple[str, Path]] = []
    try:
        for rel in want_files:
            safe_rel = _validate_rel_repo_path(rel, label="HuggingFace stats file")
            downloaded.append((safe_rel, _dl(safe_rel, dl_rev=revision)))
    except Exception as exc:
        if _is_offline_mode_error(exc):
            return _download_offline()
        raise

    sens_snap = _snapshot_sha_from_path(downloaded[0][1], levels_up=1) if downloaded else None
    eff_rev = sens_snap or resolved_sha or revision or "main"
    local_root = _make_local_root(eff_rev)
    for safe_rel, dl_path in downloaded:
        _materialize_cached_file(dl_path, local_root / safe_rel)
    return local_root


def _sanitize_meta_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _sanitize_meta_value(v) for k, v in val.items() if k not in ("dir", "path", "emit_hout_dir", "coverage_pad_source")}
    if isinstance(val, list):
        return [_sanitize_meta_value(v) for v in val]
    if isinstance(val, str) and _looks_like_local_path(val):
        return Path(val).name
    return val


def sanitize_sensitivity_doc(doc: dict[str, Any], *, model_repo: str) -> dict[str, Any]:
    """Return a copy of ``sensitivity.json`` with local filesystem paths sanitized and numeric payload untouched."""
    if not isinstance(doc, dict):
        raise StatsRepoError("sensitivity payload must be a JSON object")
    mr = str(model_repo).strip()
    if not mr or _looks_like_local_path(mr):
        raise StatsRepoError(f"model_repo must be a public model identifier (e.g. org/model), got {model_repo!r}")
    out: dict[str, Any] = {}
    for k, v in doc.items():
        if k in _NUMERIC_SENS_SECTIONS:
            out[k] = copy.deepcopy(v)
        elif k == "model":
            out[k] = mr
        elif k in ("dir", "path", "emit_hout_dir", "coverage_pad_source"):
            continue
        else:
            out[k] = _sanitize_meta_value(copy.deepcopy(v))
    out["model"] = mr
    return out


def _collect_tokenizer_meta(
    model_dir: Path | None,
    *,
    calib_manifest: dict[str, Any] | None = None,
    prepared_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tok_meta: dict[str, Any] = {}
    for src_man in (prepared_manifest, calib_manifest):
        if isinstance(src_man, dict) and isinstance(src_man.get("tokenizer"), dict):
            tok_meta = copy.deepcopy(src_man["tokenizer"])
            break
    files_sha: dict[str, str] = dict(tok_meta.get("files_sha256") or {})
    if model_dir is not None and model_dir.is_dir():
        for fname in _TOKENIZER_DIGEST_FILES:
            fp = model_dir / fname
            if fp.is_file():
                files_sha[fname] = file_sha256(fp)
    if files_sha:
        tok_meta["files_sha256"] = dict(sorted(files_sha.items()))
    # Never leak local directory basenames if they look like paths; keep only portable fields
    tok_meta.pop("model_name", None)
    return tok_meta


def _read_model_config_meta(model_dir: Path | None) -> dict[str, Any]:
    if model_dir is None or not model_dir.is_dir():
        return {}
    cfg_p = model_dir / "config.json"
    if not cfg_p.is_file():
        return {}
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StatsRepoError(f"{cfg_p}: unreadable config.json ({exc})") from None
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    meta: dict[str, Any] = {"config_sha256": file_sha256(cfg_p)}
    mt = tc.get("model_type") or cfg.get("model_type")
    if isinstance(mt, str) and mt.strip():
        meta["model_type"] = mt.strip()
    nl = tc.get("num_hidden_layers") or cfg.get("num_hidden_layers")
    if isinstance(nl, int) and not isinstance(nl, bool) and nl > 0:
        meta["n_layers"] = int(nl)
    for ek in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
        ev = tc.get(ek) if tc.get(ek) is not None else cfg.get(ek)
        if isinstance(ev, int) and not isinstance(ev, bool) and ev > 0:
            meta["n_experts"] = int(ev)
            break
    return meta


def _resolve_fisher_rows_doc(
    fisher_rows: list[str] | dict[str, Any] | Path | str | None,
    sens_doc: dict[str, Any],
    *,
    calib_dir: Path | None = None,
) -> dict[str, Any]:
    expected_rows = sens_doc.get("rows")
    if isinstance(fisher_rows, (str, Path)):
        p = Path(fisher_rows)
        if not p.is_file():
            raise StatsRepoError(f"fisher_rows file not found: {p}")
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict) or not isinstance(loaded.get("ids"), list):
            raise StatsRepoError(f"{p}: fisher_rows JSON must be an object with an 'ids' list")
        doc = copy.deepcopy(loaded)
    elif isinstance(fisher_rows, dict):
        if not isinstance(fisher_rows.get("ids"), list):
            raise StatsRepoError("fisher_rows dict must contain an 'ids' list")
        doc = copy.deepcopy(fisher_rows)
    elif isinstance(fisher_rows, list):
        doc = {"rows": len(fisher_rows), "ids": [str(x) for x in fisher_rows]}
    elif calib_dir is not None and (calib_dir / "manifest.json").is_file():
        man = json.loads((calib_dir / "manifest.json").read_text(encoding="utf-8"))
        row_ids = man.get("row_ids") or man.get("row_doc_ids")
        if not isinstance(row_ids, list) or not row_ids:
            raise StatsRepoError(f"{calib_dir}: manifest lacks row_ids/row_doc_ids to build meta/fisher_rows.json")
        n_sel = int(expected_rows) if isinstance(expected_rows, int) and expected_rows > 0 else len(row_ids)
        base_n = min(len(row_ids), int(man.get("base_rows") or len(row_ids)))
        from fitq.text.schema import extract_row_domains, stratified_row_indices

        domains = extract_row_domains(man, base_n)
        raw_unb = man.get("row_is_unbroken")
        raw_sds = man.get("row_sub_domains")
        kl_ok = None
        kl_p = calib_dir / "kl_mask.pt"
        if kl_p.is_file():
            import torch
            from fitq.budget.probe_math import _sens_kl_mask_tiers
            from fitq.text.kl_mask import effective_window_thresholds

            full_kl = torch.load(kl_p, map_location="cpu", weights_only=True).to(torch.bool).contiguous()
            vm_p = calib_dir / "valid_mask.pt"
            if vm_p.is_file():
                full_vm = torch.load(vm_p, map_location="cpu", weights_only=True).to(torch.bool).contiguous()
                if tuple(full_vm.shape) == tuple(full_kl.shape):
                    full_kl = (full_kl & full_vm).contiguous()
            if full_kl.ndim == 2 and int(full_kl.shape[1]) >= 2:
                full_seq = int(full_kl.shape[1])
                sens_seq = sens_doc.get("seq_len")
                if isinstance(sens_seq, int) and not isinstance(sens_seq, bool) and sens_seq >= 2:
                    seq = max(2, min(int(sens_seq), full_seq))
                else:
                    seq = full_seq
                min_pref, _ = effective_window_thresholds(seq)
                kl_ok = _sens_kl_mask_tiers(full_kl, base_n, seq, min_pref)
        chosen = stratified_row_indices(
            domains,
            max_rows=min(n_sel, base_n),
            is_unbroken=([bool(x) for x in raw_unb[:base_n]] if isinstance(raw_unb, list) and len(raw_unb) >= base_n else None),
            sub_domains=(list(raw_sds[:base_n]) if isinstance(raw_sds, list) and len(raw_sds) >= base_n else None),
            kl_mask_ok=kl_ok,
        )
        sel_ids = [str(row_ids[i]) for i in chosen]
        dom_counts: dict[str, int] = {}
        for i in chosen:
            dom_counts[domains[i]] = dom_counts.get(domains[i], 0) + 1
        doc = {
            "rows": len(sel_ids),
            "ids": sel_ids,
            "positions": [int(i) for i in chosen],
            "domains": dict(sorted(dom_counts.items())),
        }
    elif isinstance(sens_doc.get("row_ids"), list) and sens_doc["row_ids"]:
        ids_s = [str(x) for x in sens_doc["row_ids"]]
        doc = {"rows": len(ids_s), "ids": ids_s}
    else:
        raise StatsRepoError(
            "meta/fisher_rows.json requires exact selected Fisher row IDs: pass fisher_rows or calib_dir"
        )

    ids_list = doc["ids"]
    if not ids_list or not all(isinstance(x, str) and x.strip() for x in ids_list):
        raise StatsRepoError("meta/fisher_rows.json 'ids' must be a non-empty list of non-empty strings")
    doc["rows"] = len(ids_list)
    if isinstance(expected_rows, int) and expected_rows > 0 and len(ids_list) != expected_rows:
        raise StatsRepoError(
            f"meta/fisher_rows.json has {len(ids_list)} row IDs, but sensitivity.json declares rows={expected_rows}"
        )
    return doc


def _export_calib_dir_to_prepared(
    calib_dir: Path,
    dst_prepared_subdir: Path,
    *,
    model_repo: str,
    model_revision: str | None = None,
    panel_repo: str | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Export a FITQ ``calib_dir`` (``tokens.pt`` + masks) into a portable flat ``prepared/<render-id>/`` view."""
    import torch
    from safetensors.torch import save_file

    mp = calib_dir / "manifest.json"
    if not mp.is_file() or not (calib_dir / "tokens.pt").is_file():
        raise StatsRepoError(f"{calib_dir}: missing manifest.json or tokens.pt for prepared export")
    man = json.loads(mp.read_text(encoding="utf-8"))
    ids = torch.load(calib_dir / "tokens.pt", map_location="cpu", weights_only=True).to(torch.int64).contiguous()
    n_rows, seq_len = int(ids.shape[0]), int(ids.shape[1])
    vm_p = calib_dir / "valid_mask.pt"
    km_p = calib_dir / "kl_mask.pt"
    vm = (
        torch.load(vm_p, map_location="cpu", weights_only=True).to(torch.bool).contiguous()
        if vm_p.is_file()
        else torch.ones((n_rows, seq_len), dtype=torch.bool)
    )
    km = (
        torch.load(km_p, map_location="cpu", weights_only=True).to(torch.bool).contiguous()
        if km_p.is_file()
        else torch.ones((n_rows, seq_len), dtype=torch.bool)
    )
    km = (km & vm).contiguous()
    row_lens = man.get("row_lengths") or [int(vm[r].sum().item()) for r in range(n_rows)]
    base_rows = int(man.get("base_rows") or n_rows)
    row_ids = man.get("row_ids") or man.get("row_doc_ids") or [f"row_{r}" for r in range(n_rows)]
    row_cats = man.get("row_categories") or ["general"] * n_rows

    flat_ids: list[torch.Tensor] = []
    flat_tgt: list[torch.Tensor] = []
    offsets = [0]
    row_records: list[dict[str, Any]] = []

    def _append_row(stream_name: str, rid_s: str, domain_s: str, r_ids: torch.Tensor, r_tgt: torch.Tensor) -> None:
        rl = int(r_ids.numel())
        flat_ids.append(r_ids)
        flat_tgt.append(r_tgt)
        row_records.append({
            "ordinal": len(row_records),
            "id": rid_s,
            "stream": stream_name,
            "domain": domain_s,
            "tokens": rl,
            "offset": offsets[-1],
            "file": "tokens-00000.safetensors",
            "mask_tokens": int(r_tgt.sum().item()),
            "predictable_targets": int(r_tgt[1:].sum().item()) if rl > 1 else 0,
            "input_ids_sha256": hashlib.sha256(r_ids.numpy().tobytes()).hexdigest(),
            "target_sha256": hashlib.sha256(r_tgt.numpy().tobytes()).hexdigest(),
        })
        offsets.append(offsets[-1] + rl)

    n_base = min(base_rows, n_rows)
    for r in range(n_base):
        rl = int(row_lens[r])
        _append_row(
            "base",
            str(row_ids[r]),
            str(row_cats[r]),
            ids[r, :rl].contiguous(),
            km[r, :rl].to(torch.uint8).contiguous(),
        )

    # Preserve optional long-context stream (tokens_long.pt + valid_mask_long.pt + kl_mask_long.pt) when present.
    n_long = 0
    long_tok_p = calib_dir / "tokens_long.pt"
    if long_tok_p.is_file():
        long_ids = torch.load(long_tok_p, map_location="cpu", weights_only=True).to(torch.int64).contiguous()
        if long_ids.ndim == 2 and int(long_ids.shape[0]) > 0:
            n_long, l_seq = int(long_ids.shape[0]), int(long_ids.shape[1])
            lvm_p = calib_dir / "valid_mask_long.pt"
            lkm_p = calib_dir / "kl_mask_long.pt"
            lvm = (
                torch.load(lvm_p, map_location="cpu", weights_only=True).to(torch.bool).contiguous()
                if lvm_p.is_file()
                else torch.ones((n_long, l_seq), dtype=torch.bool)
            )
            lkm = (
                (torch.load(lkm_p, map_location="cpu", weights_only=True).to(torch.bool).contiguous() & lvm).contiguous()
                if lkm_p.is_file()
                else torch.zeros((n_long, l_seq), dtype=torch.bool)
            )
            long_lens = man.get("long_row_lengths") or [int(lvm[r].sum().item()) for r in range(n_long)]
            long_rids = man.get("long_row_ids") or [f"long_{r}" for r in range(n_long)]
            long_cats = man.get("long_row_categories") or ["general"] * n_long
            for r in range(n_long):
                rl = int(long_lens[r])
                _append_row(
                    "long",
                    str(long_rids[r]),
                    str(long_cats[r]),
                    long_ids[r, :rl].contiguous(),
                    lkm[r, :rl].to(torch.uint8).contiguous(),
                )

    n_reserve = max(0, n_rows - n_base)
    for r in range(n_base, n_rows):
        rl = int(row_lens[r])
        _append_row(
            "reserve",
            str(row_ids[r]),
            str(row_cats[r]),
            ids[r, :rl].contiguous(),
            km[r, :rl].to(torch.uint8).contiguous(),
        )

    dst_prepared_subdir.mkdir(parents=True, exist_ok=True)
    cat_ids = torch.cat(flat_ids, dim=0) if flat_ids else torch.empty((0,), dtype=torch.int64)
    cat_tgt = torch.cat(flat_tgt, dim=0) if flat_tgt else torch.empty((0,), dtype=torch.uint8)
    off_t = torch.tensor(offsets, dtype=torch.int64)
    st_path = dst_prepared_subdir / "tokens-00000.safetensors"
    st_tmp = st_path.with_name(f".{st_path.name}.{os.getpid()}.tmp")
    try:
        save_file({"input_ids": cat_ids, "offsets": off_t, "target": cat_tgt}, str(st_tmp))
        os.replace(st_tmp, st_path)
    except BaseException:
        st_tmp.unlink(missing_ok=True)
        raise

    rows_path = dst_prepared_subdir / "rows.jsonl"
    atomic_write_text(rows_path, "\n".join(json.dumps(rr, sort_keys=False) for rr in row_records) + "\n")

    tok_meta = _collect_tokenizer_meta(model_dir, calib_manifest=man)
    stream_rows: dict[str, int] = {"base": n_base, "reserve": n_reserve}
    if n_long > 0:
        stream_rows["long"] = n_long
    prep_man: dict[str, Any] = {
        "format": PREPARED_MANIFEST_FORMAT,
        "dataset": panel_repo or "calibration",
        "checkpoint": model_repo,
        "revision": model_revision,
        "tokenizer": tok_meta,
        "rows": len(row_records),
        "stream_rows": stream_rows,
        "active_tokens": int(cat_ids.numel()),
        "files": {
            "rows.jsonl": {"bytes": int(rows_path.stat().st_size), "sha256": file_sha256(rows_path)},
            "tokens-00000.safetensors": {"bytes": int(st_path.stat().st_size), "sha256": file_sha256(st_path)},
        },
    }
    pm_path = dst_prepared_subdir / "manifest.json"
    atomic_write_json(pm_path, prep_man, indent=2, sort_keys=True, trailing_newline=True)
    return {
        "manifest_path": pm_path,
        "manifest_sha256": file_sha256(pm_path),
        "manifest": prep_man,
    }


def export_stats_repo(
    sensitivity_path: Path | str,
    out_dir: Path | str,
    *,
    model_repo: str,
    model_dir: Path | str | None = None,
    model_revision: str | None = None,
    panel_repo: str | None = None,
    panel_revision: str | None = None,
    recipe_id: str | None = None,
    fisher_rows: list[str] | dict[str, Any] | Path | str | None = None,
    calib_dir: Path | str | None = None,
    prepared_dir: Path | str | None = None,
    prepared_render_id: str | None = None,
    hout_dir: Path | str | None = None,
    include_hout: bool = True,
    hout_omit_reason: str | None = None,
    solver: str = "dp_polish",
    fitq_commit: str | None = None,
) -> dict[str, Any]:
    """Export a clean per-model calibration statistics repository directory.

    Places ONLY ``sensitivity.json`` at the root, metadata under ``meta/recipe.json`` and
    ``meta/fisher_rows.json``, optional tokenized view under ``prepared/``, and default
    lossless upper-triangle safetensors under ``hout/``.
    """
    if prepared_render_id is not None:
        prepared_render_id = _validate_single_segment(prepared_render_id, "prepared_render_id")
    sp = Path(sensitivity_path)
    if sp.is_dir():
        sp = sp / "sensitivity.json"
    if not sp.is_file():
        raise StatsRepoError(f"sensitivity.json not found at {sp}")
    try:
        raw_sens = json.loads(sp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StatsRepoError(f"{sp}: unreadable JSON ({exc})") from None

    sens_doc = sanitize_sensitivity_doc(raw_sens, model_repo=model_repo)
    mdir = Path(model_dir) if model_dir is not None else None
    cdir = Path(calib_dir) if calib_dir is not None else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)

    # 1. Root sensitivity.json ONLY (never write other *.json files at root!)
    out_sens = out / "sensitivity.json"
    atomic_write_json(out_sens, sens_doc, indent=2, sort_keys=True, trailing_newline=True)
    sens_sha = file_sha256(out_sens)
    sens_bytes = int(out_sens.stat().st_size)

    # 2. meta/fisher_rows.json
    fr_doc = _resolve_fisher_rows_doc(fisher_rows, sens_doc, calib_dir=cdir)
    out_fr = out / "meta" / "fisher_rows.json"
    atomic_write_json(out_fr, fr_doc, indent=2, sort_keys=True, trailing_newline=True)
    fr_sha = file_sha256(out_fr)
    fr_bytes = int(out_fr.stat().st_size)

    # 3. Optional prepared/
    calib_manifest = None
    if cdir is not None and (cdir / "manifest.json").is_file():
        try:
            calib_manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            calib_manifest = None

    prepared_rec: dict[str, Any] = {"included": False}
    prepared_manifest: dict[str, Any] | None = None
    if prepared_dir is not None:
        p_src = Path(prepared_dir)
        if not p_src.is_dir():
            raise StatsRepoError(f"prepared_dir not found: {p_src}")
        rid = _validate_single_segment(prepared_render_id or p_src.name, "prepared_render_id")
        if (p_src / "manifest.json").is_file():
            dst_sub = out / "prepared" / rid
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(p_src, dst_sub)
            pm_rel = f"prepared/{rid}/manifest.json"
        else:
            # Copy prepared/ tree preserving its single <render_id>/ subdir
            subdirs = sorted(d for d in p_src.iterdir() if d.is_dir() and (d / "manifest.json").is_file())
            if len(subdirs) != 1:
                raise StatsRepoError(f"{p_src}: expected manifest.json or a single <render-id>/ subdir")
            rid = _validate_single_segment(subdirs[0].name, "prepared_render_id")
            dst_sub = out / "prepared" / rid
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(subdirs[0], dst_sub)
            pm_rel = f"prepared/{rid}/manifest.json"
        prepared_manifest = json.loads((out / pm_rel).read_text(encoding="utf-8"))
        prepared_rec = {
            "included": True,
            "render_id": rid,
            "manifest_path": pm_rel,
            "manifest_sha256": file_sha256(out / pm_rel),
        }
    elif cdir is not None and prepared_render_id is not None:
        dst_sub = out / "prepared" / prepared_render_id
        pres = _export_calib_dir_to_prepared(
            cdir,
            dst_sub,
            model_repo=model_repo,
            model_revision=model_revision,
            panel_repo=panel_repo,
            model_dir=mdir,
        )
        prepared_manifest = pres["manifest"]
        prepared_rec = {
            "included": True,
            "render_id": prepared_render_id,
            "manifest_path": f"prepared/{prepared_render_id}/manifest.json",
            "manifest_sha256": pres["manifest_sha256"],
        }

    # 4. Deterministic recipe_id
    eff_recipe_id = recipe_id or hashlib.sha256(
        json.dumps(
            {
                "model": model_repo,
                "model_revision": model_revision,
                "panel": panel_repo,
                "panel_revision": panel_revision,
                "sensitivity_sha256": sens_sha,
                "fisher_rows_sha256": fr_sha,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]

    # 5. Model identity metadata (also passed to hout export to sanitize legacy string local paths)
    model_meta = {"repo": model_repo, "revision": model_revision, **_read_model_config_meta(mdir)}
    if "n_layers" not in model_meta and isinstance(sens_doc.get("n_layers"), int):
        model_meta["n_layers"] = int(sens_doc["n_layers"])
    if "n_experts" not in model_meta and isinstance(sens_doc.get("n_experts"), int):
        model_meta["n_experts"] = int(sens_doc["n_experts"])

    # 6. Default lossless upper-triangle hout/ (or explicit omission)
    hout_rec: dict[str, Any]
    if hout_dir is not None and include_hout:
        from fitq.convert.hout_pack import HoutPackError, export_hout_to_safetensors

        try:
            hres = export_hout_to_safetensors(
                hout_dir,
                out / "hout",
                recipe_id=eff_recipe_id,
                model_identity=model_meta,
            )
        except HoutPackError as exc:
            raise StatsRepoError(f"failed exporting hout/: {exc}") from None
        hout_rec = {
            "included": True,
            "format": HOUT_SAFETENSORS_FORMAT,
            "manifest_path": "hout/manifest.json",
            "manifest_sha256": hres["manifest_sha256"],
            "files": len(hres["manifest"]["files"]),
            "packing": hres["manifest"].get("packing"),
        }
    else:
        hout_rec = {
            "included": False,
            "reason": hout_omit_reason or "Output curvature tensors (hout/) omitted from this stats package.",
        }

    # 7. meta/recipe.json

    tok_meta = _collect_tokenizer_meta(mdir, calib_manifest=calib_manifest, prepared_manifest=prepared_manifest)
    if fitq_commit is None:
        try:
            from fitq.convert.runtime.version import version as _fitq_ver

            v_info = _fitq_ver()
            fitq_commit = v_info["commit"] + ("+dirty" if v_info.get("dirty") else "")
        except Exception:
            fitq_commit = "unknown"

    recipe_doc: dict[str, Any] = {
        "schema": STATS_RECIPE_SCHEMA,
        "sensitivity_schema": str(sens_doc.get("schema") or sens_doc.get("format") or "fitq-sensitivity/2"),
        "recipe_id": eff_recipe_id,
        "model": model_meta,
        "panel": {
            "repo": panel_repo,
            "revision": panel_revision,
        },
        "tokenizer": tok_meta,
        "fitq": {
            "version": FITQ_VERSION,
            "commit": fitq_commit,
            "fitq_format": str(sens_doc.get("fitq_format") or "2.0"),
            "method": sens_doc.get("method"),
            "solver": str(solver),
            "ref_spec": sens_doc.get("ref_spec"),
            "specs": sens_doc.get("specs"),
            "rows": sens_doc.get("rows"),
            "seq_len": sens_doc.get("seq_len"),
            "probes": sens_doc.get("probes"),
            "seed": sens_doc.get("seed"),
            "aggregation": sens_doc.get("aggregation"),
            "domain_weighting": sens_doc.get("domain_weighting"),
            "expert_accum_mode": sens_doc.get("expert_accum_mode"),
            "within_layer_mode": sens_doc.get("within_layer_mode"),
        },
        "files": {
            "sensitivity.json": {"bytes": sens_bytes, "sha256": sens_sha},
            "meta/fisher_rows.json": {"bytes": fr_bytes, "sha256": fr_sha},
        },
        "prepared": prepared_rec,
        "hout": hout_rec,
    }
    recipe_path = out / "meta" / "recipe.json"
    atomic_write_json(recipe_path, recipe_doc, indent=2, sort_keys=True, trailing_newline=True)

    return {
        "dir": str(out),
        "recipe_id": eff_recipe_id,
        "sensitivity_path": str(out_sens),
        "recipe_path": str(recipe_path),
        "fisher_rows_path": str(out_fr),
        "hout_dir": str(out / "hout") if hout_rec.get("included") else None,
        "prepared_dir": str((out / prepared_rec["manifest_path"]).parent) if prepared_rec.get("included") else None,
        "recipe": recipe_doc,
    }


def _find_prepared_manifest(root: Path, recipe: dict[str, Any]) -> tuple[Path | None, str | None]:
    prep_rec = recipe.get("prepared")
    if isinstance(prep_rec, dict):
        if prep_rec.get("included") is False:
            return None, None
        mpath = prep_rec.get("manifest_path")
        msha = prep_rec.get("manifest_sha256")
        if prep_rec.get("included") is True:
            if not isinstance(mpath, str) or not mpath.strip():
                raise StatsRepoError(f"{root}: included prepared view requires manifest_path")
            if not _is_sha256_hex(msha):
                raise StatsRepoError(f"{root}: included prepared view requires a valid manifest_sha256")
        if isinstance(mpath, str) and mpath.strip():
            safe_mpath = _validate_rel_repo_path(mpath, allow_prefix="prepared/", label="prepared manifest_path")
            return root / safe_mpath, (str(msha) if msha else None)
    prep_root = root / "prepared"
    if prep_root.is_dir():
        if (prep_root / "manifest.json").is_file():
            return prep_root / "manifest.json", None
        cands = sorted(d / "manifest.json" for d in prep_root.iterdir() if d.is_dir() and (d / "manifest.json").is_file())
        if len(cands) == 1:
            return cands[0], None
        if len(cands) > 1:
            raise StatsRepoError(f"{prep_root}: multiple prepared views found without recipe prepared.manifest_path")
    return None, None


def _verify_prepared_manifest(
    pm_path: Path,
    *,
    expected_sha: str | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    if not pm_path.is_file():
        raise StatsRepoError(f"prepared manifest missing: {pm_path}")
    if expected_sha is not None:
        if not _is_sha256_hex(expected_sha):
            raise StatsRepoError(f"{pm_path}: prepared manifest_sha256 must be a valid 64-hex SHA-256 digest")
        if file_sha256(pm_path) != expected_sha:
            raise StatsRepoError(f"{pm_path}: prepared manifest SHA-256 mismatch")
    try:
        pman = json.loads(pm_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StatsRepoError(f"{pm_path}: unreadable prepared manifest ({exc})") from None
    if not isinstance(pman, dict):
        raise StatsRepoError(f"{pm_path}: prepared manifest must be a JSON object")

    pdir = pm_path.parent
    files = pman.get("files")
    safe_files: list[str] = []
    if isinstance(files, dict):
        for fname, fmeta in sorted(files.items()):
            safe_f = _validate_rel_repo_path(fname, label="prepared file")
            safe_files.append(safe_f)
            fp = pdir / safe_f
            if not fp.is_file():
                raise StatsRepoError(f"{pdir}: prepared file {safe_f!r} declared in manifest is missing")
            if isinstance(fmeta, dict):
                if fmeta.get("bytes") is not None and int(fp.stat().st_size) != int(fmeta["bytes"]):
                    raise StatsRepoError(f"{fp}: byte size mismatch against prepared manifest")
                want_sha = fmeta.get("sha256")
            elif isinstance(fmeta, str):
                want_sha = fmeta
            else:
                want_sha = None
            if not _is_sha256_hex(want_sha):
                raise StatsRepoError(
                    f"{pm_path}: files[{fname!r}] must specify a valid 64-hex SHA-256 digest"
                )
            if file_sha256(fp) != want_sha:
                raise StatsRepoError(f"{fp}: SHA-256 mismatch against prepared manifest")

    # Verify tokenizer file digests against model_dir when provided
    tok_rec = pman.get("tokenizer")
    if model_dir is not None and isinstance(tok_rec, dict):
        fshas = tok_rec.get("files_sha256")
        if isinstance(fshas, dict):
            for tfname, want_sha in sorted(fshas.items()):
                tfp = model_dir / tfname
                if not tfp.is_file():
                    raise StatsRepoError(
                        f"{pm_path}: tokenizer file {tfname!r} pinned by prepared view is missing in {model_dir}"
                    )
                got_sha = file_sha256(tfp)
                if got_sha != str(want_sha):
                    raise StatsRepoError(
                        f"{pm_path}: tokenizer file {tfname!r} changed ({got_sha[:12]}... != {str(want_sha)[:12]}...)"
                    )

    # Verify the declared flat token/mask payload.
    tok_files = sorted(f for f in safe_files if f.endswith(".safetensors"))
    if tok_files:
        import torch
        from safetensors.torch import load_file

        def _is_int_tensor(t: torch.Tensor) -> bool:
            return not (t.is_floating_point() or t.is_complex() or t.dtype == torch.bool)

        def _is_mask_tensor(t: torch.Tensor) -> bool:
            return not (t.is_floating_point() or t.is_complex())

        for tf in tok_files:
            loaded = load_file(str(pdir / tf), device="cpu")
            if "input_ids" not in loaded or "offsets" not in loaded:
                raise StatsRepoError(f"{pdir / tf}: missing input_ids or offsets tensor")
            ids_t = loaded["input_ids"]
            offs_t = loaded["offsets"]
            if not _is_int_tensor(ids_t) or not _is_int_tensor(offs_t):
                raise StatsRepoError(
                    f"{pdir / tf}: input_ids ({ids_t.dtype}) and offsets ({offs_t.dtype}) must have integer dtypes"
                )
            if ids_t.ndim != 1 or offs_t.ndim != 1 or int(offs_t.numel()) < 2:
                raise StatsRepoError(f"{pdir / tf}: invalid input_ids/offsets rank")
            if ids_t.numel() > 0 and int(ids_t.min().item()) < 0:
                raise StatsRepoError(f"{pdir / tf}: input_ids contains negative token ID ({int(ids_t.min().item())})")
            if int(offs_t[0].item()) != 0 or int(offs_t[-1].item()) != int(ids_t.numel()):
                raise StatsRepoError(f"{pdir / tf}: offsets endpoints do not match input_ids length")
            if bool((offs_t[1:] <= offs_t[:-1]).any().item()):
                raise StatsRepoError(f"{pdir / tf}: offsets must be strictly increasing")
            if "target" in loaded:
                tgt_t = loaded["target"]
                if not _is_mask_tensor(tgt_t):
                    raise StatsRepoError(f"{pdir / tf}: target mask must have integer or bool dtype, got {tgt_t.dtype}")
                if tuple(tgt_t.shape) != tuple(ids_t.shape):
                    raise StatsRepoError(f"{pdir / tf}: target shape mismatch")
                if tgt_t.numel() > 0 and (int(tgt_t.min().item()) < 0 or int(tgt_t.max().item()) > 1):
                    raise StatsRepoError(f"{pdir / tf}: target mask must be binary {{0, 1}}")
            if "valid" in loaded:
                val_t = loaded["valid"]
                if not _is_mask_tensor(val_t):
                    raise StatsRepoError(f"{pdir / tf}: valid mask must have integer or bool dtype, got {val_t.dtype}")
                if tuple(val_t.shape) != tuple(ids_t.shape):
                    raise StatsRepoError(f"{pdir / tf}: valid mask shape mismatch")
                if val_t.numel() > 0 and (int(val_t.min().item()) < 0 or int(val_t.max().item()) > 1):
                    raise StatsRepoError(f"{pdir / tf}: valid mask must be binary {{0, 1}}")
                if "target" in loaded and bool(((loaded["target"] > 0) & (val_t == 0)).any().item()):
                    raise StatsRepoError(f"{pdir / tf}: target mask marks positions outside valid mask")
    else:
        raise StatsRepoError(f"{pm_path}: prepared manifest must declare a safetensors token file")
    return pman


def _verify_model_and_tokenizer_bindings(
    root: Path,
    recipe: dict[str, Any],
    sens_doc: dict[str, Any],
    *,
    model_dir: Path | None,
    model_repo: str | None = None,
) -> None:
    rec_model = recipe.get("model")
    rec_model_repo = rec_model.get("repo") if isinstance(rec_model, dict) else (str(rec_model) if isinstance(rec_model, str) else None)
    if model_repo is not None and rec_model_repo is not None and str(model_repo).strip() != str(rec_model_repo).strip():
        raise StatsRepoError(
            f"{root}: stats repo is for model {rec_model_repo!r}, requested {model_repo!r}"
        )

    if model_dir is None:
        return
    mdir = Path(model_dir)
    if not mdir.is_dir():
        raise StatsRepoError(f"model_dir not found: {mdir}")

    cur_cfg = _read_model_config_meta(mdir)
    if isinstance(rec_model, dict):
        want_cfg_sha = rec_model.get("config_sha256")
        if want_cfg_sha:
            if not cur_cfg.get("config_sha256"):
                raise StatsRepoError(f"{root}: model_dir {mdir} missing config.json required by recipe")
            if cur_cfg["config_sha256"] != str(want_cfg_sha):
                raise StatsRepoError(
                    f"{root}: model config.json changed ({cur_cfg['config_sha256'][:12]}... != {str(want_cfg_sha)[:12]}...)"
                )
        for key in ("model_type", "n_layers", "n_experts"):
            want_v = rec_model.get(key)
            got_v = cur_cfg.get(key)
            if want_v is not None and got_v is not None and want_v != got_v:
                raise StatsRepoError(f"{root}: model {key} mismatch (stats={want_v!r} vs model={got_v!r})")

    for key in ("n_layers", "n_experts"):
        want_v = sens_doc.get(key)
        got_v = cur_cfg.get(key)
        if isinstance(want_v, int) and want_v > 0 and isinstance(got_v, int) and got_v > 0 and want_v != got_v:
            raise StatsRepoError(f"{root}: sensitivity {key}={want_v} does not match model {key}={got_v}")

    tok_rec = recipe.get("tokenizer")
    if isinstance(tok_rec, dict):
        fshas = tok_rec.get("files_sha256")
        if isinstance(fshas, dict):
            for fname, want_sha in sorted(fshas.items()):
                fp = mdir / fname
                if not fp.is_file():
                    raise StatsRepoError(f"{root}: tokenizer file {fname!r} pinned by recipe is missing in {mdir}")
                got_sha = file_sha256(fp)
                if got_sha != str(want_sha):
                    raise StatsRepoError(
                        f"{root}: tokenizer file {fname!r} changed ({got_sha[:12]}... != {str(want_sha)[:12]}...)"
                    )


def verify_stats_repo(
    repo_dir: Path | str,
    *,
    model_dir: Path | str | None = None,
    model_repo: str | None = None,
    require_hout: bool = False,
    require_prepared: bool = False,
    verify_hout: bool | None = None,
    verify_hout_tensors: bool = False,
    verify_prepared: bool = True,
    required_layers: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Strictly verify a model calibration statistics repository directory and return validated metadata."""
    root = Path(repo_dir)
    if not root.is_dir():
        raise StatsRepoError(f"stats repository directory not found: {root}")

    recipe_p = root / "meta" / "recipe.json"
    if not recipe_p.is_file():
        raise StatsRepoError(f"{root}: missing meta/recipe.json")
    try:
        recipe = json.loads(recipe_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StatsRepoError(f"{recipe_p}: unreadable JSON ({exc})") from None
    if not isinstance(recipe, dict):
        raise StatsRepoError(f"{recipe_p}: meta/recipe.json must be a JSON object")
    if recipe.get("schema") != STATS_RECIPE_SCHEMA:
        raise StatsRepoError(
            f"{recipe_p}: unsupported or missing schema {recipe.get('schema')!r} "
            f"(expected {STATS_RECIPE_SCHEMA!r})"
        )
    files_map = recipe.get("files")
    if not isinstance(files_map, dict):
        raise StatsRepoError(f"{recipe_p}: missing 'files' digest mapping")

    sens_entry = files_map.get("sensitivity.json")
    want_sens_sha = (
        sens_entry.get("sha256")
        if isinstance(sens_entry, dict)
        else (sens_entry if isinstance(sens_entry, str) else None)
    )
    if not _is_sha256_hex(want_sens_sha):
        raise StatsRepoError(
            f"{recipe_p}: files['sensitivity.json'] must specify a valid 64-hex SHA-256 digest"
        )

    # Root layout check: sensitivity.json MUST sit at root (and no other root *.json collision)
    sens_p = root / "sensitivity.json"
    if not sens_p.is_file():
        raise StatsRepoError(f"{root}: missing root sensitivity.json")
    extra_root_json = sorted(f.name for f in root.glob("*.json") if f.is_file() and f.name != "sensitivity.json")
    if extra_root_json:
        raise StatsRepoError(
            f"{root}: unexpected root JSON file(s) {extra_root_json} alongside sensitivity.json "
            "(place metadata under meta/ to avoid root sensitivity scanner collisions)"
        )

    got_sens_sha = file_sha256(sens_p)
    if got_sens_sha != want_sens_sha:
        raise StatsRepoError(
            f"{sens_p}: SHA-256 mismatch against meta/recipe.json "
            f"({got_sens_sha[:12]}... != {str(want_sens_sha)[:12]}...)"
        )
    try:
        sens_doc = json.loads(sens_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StatsRepoError(f"{sens_p}: unreadable sensitivity.json ({exc})") from None
    if not isinstance(sens_doc, dict) or not isinstance(sens_doc.get("units"), dict) or not sens_doc["units"]:
        raise StatsRepoError(f"{sens_p}: invalid sensitivity.json payload (missing non-empty 'units')")

    # Check meta/fisher_rows.json
    fr_p = root / "meta" / "fisher_rows.json"
    fr_entry = files_map.get("meta/fisher_rows.json")
    want_fr_sha = (
        fr_entry.get("sha256")
        if isinstance(fr_entry, dict)
        else (fr_entry if isinstance(fr_entry, str) else None)
    )
    if fr_entry is not None and not _is_sha256_hex(want_fr_sha):
        raise StatsRepoError(
            f"{recipe_p}: files['meta/fisher_rows.json'] must specify a valid 64-hex SHA-256 digest"
        )
    fr_doc: dict[str, Any] | None = None
    if fr_p.is_file() or want_fr_sha is not None:
        if not fr_p.is_file():
            raise StatsRepoError(f"{root}: meta/recipe.json references meta/fisher_rows.json but file is missing")
        if want_fr_sha is not None:
            got_fr_sha = file_sha256(fr_p)
            if got_fr_sha != want_fr_sha:
                raise StatsRepoError(
                    f"{fr_p}: SHA-256 mismatch against meta/recipe.json "
                    f"({got_fr_sha[:12]}... != {want_fr_sha[:12]}...)"
                )
        try:
            fr_doc = json.loads(fr_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StatsRepoError(f"{fr_p}: unreadable JSON ({exc})") from None
        if not isinstance(fr_doc, dict) or not isinstance(fr_doc.get("ids"), list) or not fr_doc["ids"]:
            raise StatsRepoError(f"{fr_p}: invalid fisher_rows.json (missing non-empty 'ids')")
        if isinstance(sens_doc.get("rows"), int) and len(fr_doc["ids"]) != int(sens_doc["rows"]):
            raise StatsRepoError(
                f"{fr_p}: row ID count ({len(fr_doc['ids'])}) != sensitivity.json rows ({sens_doc['rows']})"
            )

    mdir = Path(model_dir) if model_dir is not None else None
    _verify_model_and_tokenizer_bindings(root, recipe, sens_doc, model_dir=mdir, model_repo=model_repo)

    # Optional prepared/ view verification
    prep_man: dict[str, Any] | None = None
    prep_dir_res: Path | None = None
    if require_prepared or verify_prepared:
        pm_path, pm_sha = _find_prepared_manifest(root, recipe)
        if pm_path is None:
            if require_prepared:
                raise StatsRepoError(f"{root}: prepared/ view required but not present")
        else:
            prep_man = _verify_prepared_manifest(pm_path, expected_sha=pm_sha, model_dir=mdir)
            prep_dir_res = pm_path.parent

    # Optional / required hout/ verification (skipped completely when verify_hout=False so root-only
    # sensitivity/planning/info never hashes multi-GB hout/ shards on disk).
    eff_verify_hout = (
        bool(require_hout or verify_hout_tensors)
        if verify_hout is None
        else bool(verify_hout or require_hout or verify_hout_tensors)
    )
    hout_rec = recipe.get("hout") if isinstance(recipe.get("hout"), dict) else {}
    hout_dir = root / "hout"
    hout_man_p = hout_dir / "manifest.json"
    hout_available = hout_man_p.is_file()
    hout_man: dict[str, Any] | None = None

    if require_hout and not hout_available:
        reason = hout_rec.get("reason") or "hout/ directory is absent"
        raise StatsRepoError(
            f"{root}: H_out required but unavailable ({reason}); "
            "compute H_out locally or opt explicitly into one-sided rounding"
        )

    if eff_verify_hout and hout_available:
        want_hman_sha = hout_rec.get("manifest_sha256")
        if want_hman_sha is not None or hout_rec.get("included") is True:
            if not _is_sha256_hex(want_hman_sha):
                raise StatsRepoError(f"{recipe_p}: hout.manifest_sha256 must be a valid 64-hex SHA-256 digest")
            if file_sha256(hout_man_p) != want_hman_sha:
                raise StatsRepoError(f"{hout_man_p}: SHA-256 mismatch against meta/recipe.json")
        try:
            hout_man = json.loads(hout_man_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StatsRepoError(f"{hout_man_p}: unreadable JSON ({exc})") from None
        if not isinstance(hout_man, dict):
            raise StatsRepoError(f"{hout_man_p}: manifest must be a JSON object")
        if recipe.get("recipe_id") and hout_man.get("recipe_id") and str(hout_man["recipe_id"]) != str(recipe["recipe_id"]):
            raise StatsRepoError(
                f"{hout_man_p}: recipe_id {hout_man['recipe_id']!r} != meta/recipe.json {recipe['recipe_id']!r}"
            )
        if mdir is not None and isinstance(hout_man.get("model"), dict):
            cur_cfg = _read_model_config_meta(mdir)
            h_cfg_sha = hout_man["model"].get("config_sha256")
            if h_cfg_sha and cur_cfg.get("config_sha256") and str(h_cfg_sha) != cur_cfg["config_sha256"]:
                raise StatsRepoError(
                    f"{hout_man_p}: H_out model config_sha256 does not match {mdir}"
                )
        hfiles = hout_man.get("files")
        if not isinstance(hfiles, dict) or not hfiles:
            raise StatsRepoError(f"{hout_man_p}: manifest declares no H_out files")
        present_layers: set[int] = set()
        for fname, fmeta in sorted(hfiles.items()):
            safe_fname = _validate_rel_repo_path(fname, label="H_out shard")
            fp = hout_dir / safe_fname
            if not fp.is_file():
                raise StatsRepoError(f"{hout_dir}: missing H_out shard {safe_fname!r}")
            if isinstance(fmeta, dict):
                if fmeta.get("bytes") is not None and int(fp.stat().st_size) != int(fmeta["bytes"]):
                    raise StatsRepoError(f"{fp}: byte size mismatch against hout/manifest.json")
                want_hsha = fmeta.get("sha256")
            elif isinstance(fmeta, str):
                want_hsha = fmeta
            else:
                want_hsha = None
            if not _is_sha256_hex(want_hsha):
                raise StatsRepoError(
                    f"{hout_man_p}: files[{fname!r}] must specify a valid 64-hex SHA-256 digest"
                )
            if file_sha256(fp) != want_hsha:
                raise StatsRepoError(f"{fp}: SHA-256 mismatch against hout/manifest.json")
            if isinstance(fmeta, dict):
                if isinstance(fmeta.get("layer"), int):
                    present_layers.add(int(fmeta["layer"]))
                if verify_hout_tensors and hout_man.get("format") == HOUT_SAFETENSORS_FORMAT:
                    from fitq.convert.hout_pack import HoutPackError, load_hout_safetensors_layer

                    try:
                        load_hout_safetensors_layer(
                            fp, fmeta, unpack=True, verify=True, verify_file_sha=False,
                        )
                    except HoutPackError as exc:
                        raise StatsRepoError(f"{fp}: tensor verification failed: {exc}") from None
        if required_layers is not None:
            missing_l = sorted(int(l) for l in required_layers if int(l) not in present_layers)
            if missing_l:
                raise StatsRepoError(f"{hout_dir}: missing H_out layer(s) {missing_l}")
        elif isinstance(sens_doc.get("n_layers"), int) and int(sens_doc["n_layers"]) > 0 and present_layers:
            n_l = int(sens_doc["n_layers"])
            missing_l = [l for l in range(n_l) if l not in present_layers]
            if missing_l:
                raise StatsRepoError(f"{hout_dir}: incomplete H_out layers (missing {missing_l[:8]})")

    return {
        "dir": str(root),
        "sensitivity_path": str(sens_p),
        "recipe_path": str(recipe_p),
        "recipe": recipe,
        "fisher_rows": fr_doc,
        "prepared_dir": str(prep_dir_res) if prep_dir_res is not None else None,
        "prepared_manifest": prep_man,
        "hout_available": hout_available,
        "hout_dir": str(hout_dir) if hout_available else None,
        "hout_manifest": hout_man,
    }


def load_stats_repo(
    source: Path | str,
    *,
    model_dir: Path | str | None = None,
    model_repo: str | None = None,
    include_hout: bool = False,
    include_prepared: bool = False,
    verify_hout: bool | None = None,
    verify_hout_tensors: bool = False,
    verify_prepared: bool = True,
    cache_dir: Path | str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Load and verify a local or Hugging Face model calibration statistics repository.

    Defaults to standalone root-only loading (``include_hout=False``) so offline re-budgeting
    and sensitivity planning never require downloading ``hout/``.
    """
    eff_local_only = bool(local_files_only) or _hf_offline_env_enabled()
    parsed_hf = parse_hf_stats_repo_spec(source, error_cls=StatsRepoError)
    if parsed_hf is not None:
        repo_id, rev = parsed_hf
        local_root = download_hf_stats_repo(
            repo_id,
            revision=rev,
            include_hout=include_hout,
            include_prepared=include_prepared,
            cache_dir=cache_dir,
            local_files_only=eff_local_only,
        )
    else:
        local_root = Path(source)
    return verify_stats_repo(
        local_root,
        model_dir=model_dir,
        model_repo=model_repo,
        require_hout=include_hout,
        require_prepared=include_prepared,
        verify_hout=verify_hout,
        verify_hout_tensors=verify_hout_tensors,
        # A root-only Hub download intentionally omits prepared files advertised by the recipe.
        verify_prepared=verify_prepared and (parsed_hf is None or (local_root / "prepared").is_dir()),
    )


def resolve_stats_repo_sensitivity(
    spec: Path | str,
    *,
    model_dir: Path | str | None = None,
    cache_dir: Path | str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve ``--sensitivity`` (legacy local file/dir, local model stats repo, or HF stats repo) root-only."""
    if is_hf_stats_repo_spec(spec):
        res = load_stats_repo(
            spec,
            model_dir=model_dir,
            include_hout=False,
            verify_hout=False,
            verify_prepared=False,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return Path(res["dir"])
    p = Path(spec)
    if is_stats_repo_dir(p):
        verify_stats_repo(p, model_dir=model_dir, require_hout=False, verify_hout=False, verify_prepared=False)
        return p
    return p


def resolve_stats_repo_hout(
    spec: Path | str,
    *,
    model_dir: Path | str | None = None,
    cache_dir: Path | str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve ``--hout`` (legacy local hout dir, safetensors hout dir, local stats repo, or HF stats repo)."""
    if is_hf_stats_repo_spec(spec):
        res = load_stats_repo(
            spec,
            model_dir=model_dir,
            include_hout=True,
            verify_hout=True,
            verify_prepared=False,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        assert res["hout_dir"] is not None
        return Path(res["hout_dir"])
    p = Path(spec)
    if is_stats_repo_dir(p):
        res = verify_stats_repo(p, model_dir=model_dir, require_hout=True, verify_hout=True, verify_prepared=False)
        assert res["hout_dir"] is not None
        return Path(res["hout_dir"])
    return p


def resolve_quantize_hout_dir(
    hout_spec: Path | str | None,
    *,
    work_dir: Path,
    model_dir: Path | str | None = None,
    dry_run: bool = False,
    local_files_only: bool = False,
    error_cls: type[Exception] = StatsRepoError,
) -> Path:
    """Resolve ``fitq quantize --hout`` (local dir, local stats repo, HF stats repo, or default work dir)."""
    if not hout_spec:
        return work_dir / "hout"
    if is_stats_repo_dir(hout_spec):
        try:
            return resolve_stats_repo_hout(hout_spec, model_dir=model_dir, local_files_only=local_files_only)
        except StatsRepoError as exc:
            raise error_cls(str(exc)) from None
    if is_hf_stats_repo_spec(hout_spec):
        try:
            parse_hf_stats_repo_spec(hout_spec, error_cls=StatsRepoError)
        except StatsRepoError as exc:
            raise error_cls(str(exc)) from None
        if dry_run:
            return Path(hout_spec)
        try:
            return resolve_stats_repo_hout(hout_spec, model_dir=model_dir, local_files_only=local_files_only)
        except StatsRepoError as exc:
            raise error_cls(str(exc)) from None
    return Path(hout_spec)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq stats",
        description="Export, verify, and inspect per-model FITQ calibration statistics repositories.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("export", help="Export sensitivity.json + meta/ + optional prepared/ + lossless hout/ repo")
    pe.add_argument("--sensitivity", required=True, help="Input sensitivity.json file or directory")
    pe.add_argument("--out", required=True, help="Output model calibration statistics repository directory")
    pe.add_argument("--model-repo", required=True, help="Public model repository ID (e.g. org/model-bf16)")
    pe.add_argument("--model", default=None, help="Optional local model directory for config/tokenizer digests")
    pe.add_argument("--model-revision", default=None, help="Pinned model revision/commit SHA")
    pe.add_argument("--panel-repo", default=None, help="Calibration panel repository ID")
    pe.add_argument("--panel-revision", default=None, help="Pinned calibration panel revision")
    pe.add_argument("--recipe-id", default=None, help="Optional explicit recipe ID (default: deterministic hash)")
    pe.add_argument("--fisher-rows", default=None, help="Path to fisher_rows.json with exact selected row IDs")
    pe.add_argument("--calib", default=None, help="Optional prebuilt calibration dir (for fisher_rows / prepared export)")
    pe.add_argument("--prepared", default=None, help="Optional existing prepared/ view directory to include")
    pe.add_argument("--prepared-render-id", default=None, help="Render ID subdirectory name under prepared/")
    pe.add_argument("--hout", default=None, help="Optional H_out directory to export as lossless upper-triangle safetensors")
    pe.add_argument("--no-hout", action="store_true", help="Omit hout/ even if --hout is specified")
    pe.add_argument("--hout-omit-reason", default=None, help="Reason recorded in meta/recipe.json when hout/ is omitted")

    pv = sub.add_parser("verify", help="Verify a local or Hugging Face calibration statistics repository")
    pv.add_argument("path", help="Local stats repository directory or HF repo ID (owner/repo[@rev])")
    pv.add_argument("--model", default=None, help="Optional local model directory to verify config/tokenizer match")
    pv.add_argument("--model-repo", default=None, help="Optional expected public model repo ID")
    pv.add_argument("--require-hout", action="store_true", help="Require hout/ presence and verify all shard SHA-256s")
    pv.add_argument("--verify-tensors", action="store_true", help="Verify exact bit-level tensor reconstruction digests")
    pv.add_argument("--offline", action="store_true", help="Load Hugging Face stats repos from local cache only (no network)")
    pv.add_argument("--json", action="store_true", dest="as_json", help="Print verification summary as JSON")

    pi = sub.add_parser("info", help="Print metadata summary for a calibration statistics repository")
    pi.add_argument("path", help="Local stats repository directory or HF repo ID (owner/repo[@rev])")
    pi.add_argument("--offline", action="store_true", help="Load Hugging Face stats repos from local cache only (no network)")
    pi.add_argument("--json", action="store_true", dest="as_json", help="Print summary as JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.cmd == "export":
            res = export_stats_repo(
                a.sensitivity,
                a.out,
                model_repo=a.model_repo,
                model_dir=a.model,
                model_revision=a.model_revision,
                panel_repo=a.panel_repo,
                panel_revision=a.panel_revision,
                recipe_id=a.recipe_id,
                fisher_rows=a.fisher_rows,
                calib_dir=a.calib,
                prepared_dir=a.prepared,
                prepared_render_id=a.prepared_render_id,
                hout_dir=a.hout,
                include_hout=not bool(a.no_hout),
                hout_omit_reason=a.hout_omit_reason,
            )
            print(json.dumps({
                "dir": res["dir"],
                "recipe_id": res["recipe_id"],
                "hout_included": bool(res["hout_dir"]),
                "prepared_included": bool(res["prepared_dir"]),
            }, indent=2))
            return 0
        if a.cmd == "verify":
            res = load_stats_repo(
                a.path,
                model_dir=a.model,
                model_repo=a.model_repo,
                include_hout=bool(a.require_hout or a.verify_tensors),
                verify_hout=True,
                verify_hout_tensors=bool(a.verify_tensors),
                verify_prepared=True,
                local_files_only=bool(a.offline),
            )
            summary = {
                "dir": res["dir"],
                "recipe_id": res["recipe"].get("recipe_id"),
                "hout_available": res["hout_available"],
                "prepared_dir": res["prepared_dir"],
                "fisher_rows": (res["fisher_rows"] or {}).get("rows"),
            }
            if a.as_json:
                print(json.dumps(summary, indent=2))
            else:
                print(
                    f"[fitq stats] verified {res['dir']} "
                    f"(recipe={summary['recipe_id']}, fisher_rows={summary['fisher_rows']}, "
                    f"hout={'yes' if res['hout_available'] else 'no'})"
                )
            return 0
        if a.cmd == "info":
            res = load_stats_repo(
                a.path,
                include_hout=False,
                verify_hout=False,
                verify_prepared=False,
                local_files_only=bool(a.offline),
            )
            if a.as_json:
                print(json.dumps(res["recipe"], indent=2))
            else:
                rec = res["recipe"]
                print(f"recipe_id: {rec.get('recipe_id')}")
                print(f"model:     {rec.get('model')}")
                print(f"hout:      {rec.get('hout')}")
                print(f"prepared:  {rec.get('prepared')}")
            return 0
    except (StatsRepoError, OSError) as exc:
        print(f"fitq stats: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

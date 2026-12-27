# SPDX-License-Identifier: Apache-2.0
"""Hugging Face calibration dataset resolution, spec parsing, and vocabulary/mask validation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

CALIBRATION_FILENAMES: tuple[str, ...] = ("calibration.jsonl", "calibration.jsonl.gz")

LOCAL_FILE_EXTS = frozenset({
    ".jsonl", ".txt", ".json", ".csv", ".tsv", ".parquet", ".pt", ".pth", ".bin",
    ".gz", ".bz2", ".xz", ".tar", ".zip", ".md", ".yaml", ".yml",
})


@dataclass(frozen=True)
class HFDatasetSpec:
    """Parsed Hugging Face dataset specification (``[hf:]owner/repo[@revision][:subset[:split]]``)."""

    repo_id: str
    revision: str | None = None
    subset: str | None = None
    split: str | None = None


def _is_valid_hf_repo_part(repo_part: str, *, explicit_hf: bool) -> bool:
    if "\\" in repo_part:
        return False
    if repo_part.count("/") != 1:
        return False
    org, repo = repo_part.split("/", 1)
    if not org or not repo or org.startswith(".") or repo.startswith("."):
        return False
    if any(ch.isspace() for ch in org) or any(ch.isspace() for ch in repo):
        return False
    if not explicit_hf and Path(repo).suffix.lower() in LOCAL_FILE_EXTS:
        return False
    return True


def parse_hf_dataset_spec(
    src: str,
    *,
    error_cls: type[Exception] = ValueError,
) -> HFDatasetSpec | None:
    """Parse ``src`` as an HF dataset spec, returning ``None`` for local paths or non-HF strings.

    Supports:
      - ``owner/repo`` and ``owner/repo@revision``
      - ``hf:owner/repo`` and ``hf:owner/repo@revision``
      - ``[hf:]owner/repo[@revision]:subset[:split]``

    Missing local file paths like ``data/calib.jsonl``, ``data/calib@2026.jsonl``, ``./foo/bar``,
    ``/abs/path``, Windows-style backslash paths, or multi-segment paths ``a/b/c`` return ``None``.
    Malformed explicit ``hf:`` specs or invalid ``@`` revisions on valid ``owner/repo`` IDs raise
    ``error_cls``.
    """
    s = str(src).strip()
    if not s:
        return None
    explicit_hf = s.startswith("hf:")
    if not explicit_hf:
        if "\\" in s:
            return None
        if Path(s).exists():
            return None
        if s.startswith(("/", ".", "~")):
            return None

    body = s[3:].strip() if explicit_hf else s
    if not body:
        raise error_cls(f"invalid HuggingFace dataset specification: {src!r}")

    parts = body.split(":", 2)
    head = parts[0].strip()
    subset = (parts[1].strip() or None) if len(parts) >= 2 else None
    split = (parts[2].strip() or None) if len(parts) == 3 else None

    if not explicit_hf and Path(head).suffix.lower() in LOCAL_FILE_EXTS:
        return None

    has_at = "@" in head
    if has_at:
        repo_part, raw_rev = head.split("@", 1)
    else:
        repo_part, raw_rev = head, None

    if not _is_valid_hf_repo_part(repo_part, explicit_hf=explicit_hf):
        if explicit_hf:
            raise error_cls(f"invalid HuggingFace dataset repo ID in {src!r} (expected owner/repo)")
        return None

    revision: str | None = None
    if has_at:
        assert raw_rev is not None
        rev = raw_rev.strip()
        if not rev or any(ch.isspace() for ch in rev) or ".." in rev or "\\" in rev:
            raise error_cls(f"invalid HuggingFace dataset revision in {src!r}")
        revision = rev

    org, repo = repo_part.split("/", 1)
    return HFDatasetSpec(
        repo_id=f"{org}/{repo}",
        revision=revision,
        subset=subset,
        split=split,
    )


def is_hf_dataset_spec(src: str) -> bool:
    """True iff ``src`` is an explicit ``hf:...`` spec or an extensionless ``owner/repo[@rev]`` Hub ID."""
    s = str(src).strip()
    if not s:
        return False
    if s.startswith("hf:"):
        return True
    if "\\" in s or Path(s).exists() or s.startswith(("/", ".", "~")):
        return False
    try:
        return parse_hf_dataset_spec(s) is not None
    except ValueError:
        # parse_hf_dataset_spec only raises for non-hf: specs when repo_part is a valid owner/repo
        # with a malformed @revision (e.g. "owner/repo@"), so callers treat it as an HF spec and fail closed.
        return True


def find_local_calibration_jsonl(directory: Path | str) -> Path | None:
    """Return ``calibration.jsonl`` or ``calibration.jsonl.gz`` at the root of ``directory`` when present."""
    d = Path(directory)
    if not d.is_dir():
        return None
    for fname in CALIBRATION_FILENAMES:
        cand = d / fname
        if cand.is_file():
            return cand
    return None


def list_hf_dataset_files(
    repo_id: str,
    *,
    revision: str | None = None,
) -> tuple[list[str], str | None]:
    """Return ``(repo_files, resolved_sha)`` for a Hugging Face dataset repository."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo_id=repo_id, revision=revision, files_metadata=False)
    siblings = getattr(info, "siblings", None) or ()
    files = [str(s.rfilename) for s in siblings if getattr(s, "rfilename", None)]
    sha = getattr(info, "sha", None)
    return files, (str(sha) if isinstance(sha, str) and sha.strip() else None)


def download_hf_calibration_file(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    cache_dir: Path | str | None = None,
) -> Path:
    """Download (or retrieve from local HF cache) a single file from a Hugging Face dataset repo."""
    from huggingface_hub import hf_hub_download

    kw: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "repo_type": "dataset",
        "local_files_only": bool(local_files_only),
    }
    if revision is not None:
        kw["revision"] = revision
    if cache_dir is not None:
        kw["cache_dir"] = str(cache_dir)
    return Path(hf_hub_download(**kw))


def _is_fatal_hub_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name in ("RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError", "BadRequestError"):
        return True
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if isinstance(status, int) and status in (401, 403, 404):
        return True
    return False


def _is_missing_entry_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    return name in ("EntryNotFoundError", "LocalEntryNotFoundError", "FileNotFoundError")


def _is_commit_sha(val: str) -> bool:
    return len(val) == 40 and all(ch in "0123456789abcdefABCDEF" for ch in val)


def _snapshot_sha_from_path(path: Path) -> str | None:
    cand = path.parent.name.strip()
    if _is_commit_sha(cand):
        return cand.lower()
    return None


def _find_cached_snapshot_calibration_file(
    repo_id: str,
    *,
    cache_dir: Path | str | None = None,
) -> tuple[Path, str, str] | None:
    """Scan local HF Hub dataset snapshot directories for an unpinned offline fallback."""
    try:
        from huggingface_hub import constants as hf_constants
        from huggingface_hub.file_download import repo_folder_name
    except ImportError:
        return None
    base_cache = Path(cache_dir) if cache_dir is not None else Path(hf_constants.HF_HUB_CACHE)
    snap_root = base_cache / repo_folder_name(repo_id=repo_id, repo_type="dataset") / "snapshots"
    if not snap_root.is_dir():
        return None
    candidates: list[tuple[float, str, int, Path, str]] = []
    for snap_dir in snap_root.iterdir():
        if not snap_dir.is_dir():
            continue
        sha = snap_dir.name.strip()
        if not _is_commit_sha(sha):
            continue
        for prio, fname in enumerate(CALIBRATION_FILENAMES):
            fp = snap_dir / fname
            if fp.is_file():
                try:
                    mtime = fp.stat().st_mtime
                except OSError:
                    mtime = 0.0
                candidates.append((mtime, sha.lower(), -prio, fp, fname))
                break
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    _, best_sha, _, best_path, best_fname = candidates[0]
    return best_path, best_sha, best_fname


def resolve_hf_calibration_repo(
    spec: HFDatasetSpec,
    *,
    local_files_only: bool = False,
    cache_dir: Path | str | None = None,
    error_cls: type[Exception] = ValueError,
) -> tuple[Path, dict[str, Any]] | None:
    """Resolve a Hugging Face calibration dataset repo containing ``calibration.jsonl[.gz]``.

    Returns ``(local_path, meta)`` when the repo provides a native ``calibration.jsonl`` or
    ``calibration.jsonl.gz`` file, or ``None`` when the spec targets a ``:subset[:split]`` or a
    generic HF dataset without a root calibration JSONL file (allowing fallback to ``datasets``).
    Raises ``error_cls`` on missing repositories, bad revisions, or access errors.
    """
    if spec.subset is not None or spec.split is not None:
        return None

    if not local_files_only:
        try:
            files, resolved_sha = list_hf_dataset_files(spec.repo_id, revision=spec.revision)
        except ImportError:
            return None
        except Exception as exc:
            if _is_fatal_hub_error(exc):
                rev_note = f"@{spec.revision}" if spec.revision else ""
                raise error_cls(
                    f"failed to resolve HuggingFace calibration dataset {spec.repo_id}{rev_note}: {exc}"
                ) from None
            # Offline or transient network failure: try local HF Hub cache before falling back.
            files, resolved_sha = None, None  # type: ignore[assignment]
        if files is not None:
            file_set = set(files)
            picked = next((fn for fn in CALIBRATION_FILENAMES if fn in file_set), None)
            if picked is None:
                return None
            try:
                # Pass spec.revision (None / branch / tag / SHA) so huggingface_hub populates
                # refs/<rev> alongside snapshots/<sha>, enabling subsequent offline cache hits.
                local_path = download_hf_calibration_file(
                    spec.repo_id,
                    picked,
                    revision=spec.revision,
                    local_files_only=False,
                    cache_dir=cache_dir,
                )
            except Exception as exc:
                rev_note = f"@{spec.revision}" if spec.revision else ""
                raise error_cls(
                    f"failed to download {picked} from HuggingFace dataset {spec.repo_id}"
                    f"{rev_note}: {exc}"
                ) from None
            eff_rev = _snapshot_sha_from_path(local_path) or resolved_sha or spec.revision
            return local_path, {
                "repo_id": spec.repo_id,
                "revision": eff_rev,
                "filename": picked,
            }

    # Local-only cache lookup (either explicitly requested or offline fallback)
    for fname in CALIBRATION_FILENAMES:
        try:
            local_path = download_hf_calibration_file(
                spec.repo_id,
                fname,
                revision=spec.revision,
                local_files_only=True,
                cache_dir=cache_dir,
            )
            if local_path.is_file():
                eff_rev = _snapshot_sha_from_path(local_path) or spec.revision
                return local_path, {
                    "repo_id": spec.repo_id,
                    "revision": eff_rev,
                    "filename": fname,
                }
        except ImportError:
            return None
        except Exception as exc:
            if _is_missing_entry_error(exc):
                continue
            if _is_fatal_hub_error(exc):
                raise error_cls(
                    f"failed to resolve cached HuggingFace dataset {spec.repo_id}: {exc}"
                ) from None
            continue

    if spec.revision is None:
        cached = _find_cached_snapshot_calibration_file(spec.repo_id, cache_dir=cache_dir)
        if cached is not None:
            local_path, snap_sha, fname = cached
            return local_path, {
                "repo_id": spec.repo_id,
                "revision": snap_sha,
                "filename": fname,
            }
    return None


def effective_vocab_size(tok: Any) -> int | None:
    """Return the effective vocabulary upper bound (base vocab + added tokens) for ``tok``.

    Handles tokenizers whose added special tokens (including ``EOS == PAD``) carry IDs
    ``>= tok.vocab_size`` so validation never falsely rejects valid added token IDs.
    """
    bounds: list[int] = []
    vs = getattr(tok, "vocab_size", None)
    if isinstance(vs, int) and not isinstance(vs, bool) and vs > 0:
        bounds.append(int(vs))
    if hasattr(tok, "__len__"):
        try:
            ln = len(tok)
            if isinstance(ln, int) and not isinstance(ln, bool) and ln > 0:
                bounds.append(int(ln))
        except Exception:
            pass
    atd = getattr(tok, "added_tokens_decoder", None)
    if isinstance(atd, dict) and atd:
        int_keys = [int(k) for k in atd.keys() if isinstance(k, int) and not isinstance(k, bool) and k >= 0]
        if int_keys:
            bounds.append(max(int_keys) + 1)
    ate = getattr(tok, "added_tokens_encoder", None)
    if isinstance(ate, dict) and ate:
        int_vals = [int(v) for v in ate.values() if isinstance(v, int) and not isinstance(v, bool) and v >= 0]
        if int_vals:
            bounds.append(max(int_vals) + 1)
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
        raw = getattr(tok, attr, None)
        if isinstance(raw, (list, tuple)):
            for x in raw:
                if isinstance(x, int) and not isinstance(x, bool) and x >= 0:
                    bounds.append(int(x) + 1)
        elif isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            bounds.append(int(raw) + 1)
    return max(bounds) if bounds else None


def validate_token_ids_and_masks(
    ids: Any,
    valid_mask: Any,
    kl_mask: Any,
    *,
    row_lengths: list[int],
    effective_vocab: int | None,
    pad_id: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> None:
    """Validate token ID bounds against ``effective_vocab`` and explicit mask invariants.

    Explicitly verifies ``valid_mask`` against ``row_lengths`` (never inferring validity from
    ``ids != pad_id`` so ``EOS == PAD`` tokens inside active spans stay valid) and enforces
    ``kl_mask <= valid_mask``.
    """
    import torch

    if not (isinstance(ids, torch.Tensor) and ids.ndim == 2 and ids.dtype == torch.int64):
        raise error_cls(f"tokens must be a 2D int64 tensor, got {type(ids).__name__}")
    n_rows, seq_len = int(ids.shape[0]), int(ids.shape[1])
    if len(row_lengths) != n_rows:
        raise error_cls(f"row_lengths length ({len(row_lengths)}) != rows ({n_rows})")
    if not (isinstance(valid_mask, torch.Tensor) and tuple(valid_mask.shape) == (n_rows, seq_len)):
        raise error_cls(f"valid_mask shape mismatch for tokens {(n_rows, seq_len)}")
    if not (isinstance(kl_mask, torch.Tensor) and tuple(kl_mask.shape) == (n_rows, seq_len)):
        raise error_cls(f"kl_mask shape mismatch for tokens {(n_rows, seq_len)}")

    vm = valid_mask.to(torch.bool)
    km = kl_mask.to(torch.bool)

    if bool((km & ~vm).any().item()):
        raise error_cls("kl_mask marks positions outside valid_mask")

    for r, rl in enumerate(row_lengths):
        rli = int(rl)
        if rli < 1 or rli > seq_len:
            raise error_cls(f"row {r}: invalid active length {rli} for seq_len={seq_len}")
        if not bool(vm[r, :rli].all().item()) or (rli < seq_len and bool(vm[r, rli:].any().item())):
            raise error_cls(f"row {r}: valid_mask does not match explicit active length {rli}")

    if effective_vocab is not None:
        ev = int(effective_vocab)
        if ev <= 0:
            raise error_cls(f"effective_vocab must be positive, got {ev}")
        if pad_id is not None and not (0 <= int(pad_id) < ev):
            raise error_cls(f"pad_token_id ({pad_id}) outside effective vocabulary [0, {ev})")
        if ids.numel() > 0:
            lo = int(ids.min().item())
            hi = int(ids.max().item())
            if lo < 0 or hi >= ev:
                raise error_cls(
                    f"token IDs out of effective vocabulary range [0, {ev}): min={lo}, max={hi}"
                )

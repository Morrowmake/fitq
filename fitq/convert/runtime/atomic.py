# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Shared atomic file-writing helpers (per-PID .tmp + os.replace) for metadata and checkpoints."""
from __future__ import annotations

import errno
import gzip
import json
import os
import platform
import re
from pathlib import Path
import sys
from typing import Any


def fadvise_dontneed_enabled() -> bool:
    """True unless explicitly disabled via ``FITQ_CONVERT_FADVISE_DONTNEED=0|off|false|no``."""
    raw = os.environ.get("FITQ_CONVERT_FADVISE_DONTNEED", "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def evict_page_cache(path: str | Path, *, sync: bool = False) -> bool:
    """Best-effort Linux ``POSIX_FADV_DONTNEED`` hint to drop read-once/write-once artifact page cache.

    When ``sync=True`` (write-side paths), calls ``os.fdatasync(fd)`` first so dirty pages are
    flushed before ``POSIX_FADV_DONTNEED`` rather than being silently skipped by the kernel.
    """
    if (
        sys.platform != "linux"
        or not fadvise_dontneed_enabled()
        or not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"))
    ):
        return False
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        if sync:
            if hasattr(os, "fdatasync"):
                os.fdatasync(fd)
            else:
                os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except OSError:
        return False
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def sanitize_host(host: str | None) -> str:
    """Return a dot-free, filesystem-safe hostname tag for cross-host temp/lock/worker filenames."""
    raw = str(host or "").strip()
    tag = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    return tag or "host"


def host_tag() -> str:
    """Filesystem-safe tag of the current host."""
    return sanitize_host(platform.node())


def fsync_file(path: str | Path) -> None:
    """Flush dirty MAP_SHARED mmap pages to network filesystems (e.g. NFSv4) before lock release."""
    fd = os.open(str(path), os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


_ENABLED_ENV = frozenset({"1", "on", "true", "yes"})


def multi_host_enabled() -> bool:
    """True when multi-host execution is opted in via ``FITQ_MULTI_HOST=1|on|true|yes``."""
    return os.environ.get("FITQ_MULTI_HOST", "").strip().lower() in _ENABLED_ENV


def tmp_tag() -> str:
    """Per-process temp-name tag: ``<host>.<pid>`` under ``FITQ_MULTI_HOST=1``, ``<pid>`` otherwise."""
    return f"{host_tag()}.{os.getpid()}" if multi_host_enabled() else str(os.getpid())


def _tmp_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.{tmp_tag()}.tmp")


# Errnos signalling "this filesystem cannot hardlink" (exFAT, some FUSE/network mounts)
NO_HARDLINK_ERRNOS = frozenset({
    e for _name in ("EPERM", "EOPNOTSUPP", "ENOTSUP", "ENOSYS")
    if (e := getattr(errno, _name, None)) is not None
})


def publish_new(tmp: Path, path: Path) -> bool:
    """Publish ``tmp`` at ``path`` with create-if-absent semantics.

    Prefers ``os.link`` (atomic create-if-absent). Filesystems without hardlink support
    (exFAT, some FUSE mounts) raise EPERM/EOPNOTSUPP/ENOTSUP/ENOSYS from ``os.link``;
    there, fall back to an exists-check + ``os.replace`` (atomic on POSIX). Returns True
    when the rename fallback published, False when the hardlink path published.
    """
    try:
        os.link(tmp, path)
        return False
    except OSError as e:
        if e.errno not in NO_HARDLINK_ERRNOS:
            raise
        if path.exists():
            raise FileExistsError(errno.EEXIST, "Destination exists", str(path)) from None
        os.replace(tmp, path)
        return True


def atomic_write_bytes(path: str | Path, data: bytes | bytearray | memoryview) -> Path:
    """Write raw bytes atomically via a per-PID temp file and os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(p)
    try:
        tmp.write_bytes(data)
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return p


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    """Write UTF-8 text atomically via a per-PID temp file and os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(p)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return p


def atomic_write_json(path: str | Path, obj: Any, *, indent: int | None = None, sort_keys: bool = False,
                      trailing_newline: bool = False, default: Any = None) -> Path:
    """Serialize JSON and write atomically via a per-PID temp file and os.replace."""
    s = json.dumps(obj, indent=indent, sort_keys=sort_keys, default=default)
    if trailing_newline:
        s += "\n"
    return atomic_write_text(path, s)


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Save a PyTorch object atomically via a per-PID temp file and os.replace."""
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(p)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return p


def atomic_write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> Path:
    """Atomically write JSONL or gzipped JSONL via per-PID temp file and ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    is_gz = path.name.lower().endswith(".gz")
    try:
        if is_gz:
            with open(tmp, "wb") as raw_f:
                with gzip.GzipFile(filename=path.stem, mode="wb", fileobj=raw_f, compresslevel=6, mtime=0) as gz:
                    for rec in records:
                        gz.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                raw_f.flush()
                os.fsync(raw_f.fileno())
        else:
            with open(tmp, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path

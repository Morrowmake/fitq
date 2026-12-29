# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 manifest, layout, bit-packing, validation, and sidecar metadata helpers."""
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from fitq.convert.runtime.atomic import fadvise_dontneed_enabled as _fadvise_dontneed_enabled
from fitq.format.hadamard import RHT, unrotate_weight
from fitq.format.records import (
    ExactTensor,
    PackedTensor,
    Plain8Tensor,
    SignVector,
)
from fitq.format.tables import (
    PACKED_ROW_KINDS,
    TABLE_KINDS,
    TableRowsTensor,
    check_packedrow_pad_bits,
    packed_row_kind,
    packed_row_qvalues,
    pieces,
    row_words,
)


class _LazyTorch:
    """Lazy proxy for ``torch`` so header-only tools (``fitq plan``, ``fitq verify``) run with zero torch."""
    _mod = None

    def __getattr__(self, name: str):
        if _LazyTorch._mod is None:
            import torch as _t
            _LazyTorch._mod = _t
        return getattr(_LazyTorch._mod, name)


torch: Any = _LazyTorch()

FORMAT_NAME = "FITQ"
FORMAT_VERSION_20 = 2
FORMAT_VERSION = FORMAT_VERSION_20
FILE_EXT = ".fitq"
SHARD_EXT = ".fitq.shard"

from fitq.format.safetensors_v2 import (  # noqa: E402
    ALIGN_V2,
    MANIFEST_NAME,
    PAD_TENSOR_PREFIX,
    QUANT_METHOD,
    SAFETENSORS_EXT,
    SAFETENSORS_INDEX_NAME,
    SAFETENSORS_SINGLE_NAME,
    SHARD_ALIGN_V2,
    SHARD_PAD_TENSOR,
    TILE_ORDER_V2,
    build_safetensors_index,
    build_safetensors_shard_layout,
    check_safetensors_index,
    index_name_for_shards,
    inject_quantization_config,
    is_pad_tensor_name,
    plan_safetensors_shards,
    quantization_config_dict,
    read_manifest_text,
    read_safetensors_header,
    render_config_with_quantization_config,
    safetensors_part_map_for_entry,
    safetensors_part_spec,
)

SHARD_GROUP_ORDER = ("native", "core", "experts", "mtp", "vision", "tables")
FP32_NORMAL_MIN = float(np.finfo(np.float32).tiny)
V2_STRIP_RECORD_KEYS = ("L", "kS", "V", "centre", "s_row_dtype")

ALIGN = 64                   # internal writer spool alignment
TILE = 16
ROW_CHUNK = 8192             # rows per unrotation block of a large matrix (= the converter's head_chunk)
ROW_CHUNK_ABOVE = 1 << 26    # matrices with more elements than this are unrotated in row blocks

WRITER_META_KEYS_10 = ("signature", "tensor_sha256", "weights_sha256")
READER_META_KEYS = ("file_bytes",)
WRITE_SNAPSHOTS = ("2.0-dev", "2.0")
KNOWN_REQUIRED_FEATURES_V2 = frozenset({"exact_block_float", "ragged_expert_intermediate"})   # block_float, ragged experts
OPTIONAL_COMMON_KEYS = ("shard",)
PLAN_SIDECAR_FORMAT = "fitq-plan-sidecar/1"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
STATS_NAME = "fitq_stats.json"
SIG_PATTERN = b'"signature":"'

WEIGHTS_NAME = "model" + FILE_EXT

SOURCE_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "tokenizer.model", "spiece.model", "tekken.json", "tiktoken.model",
    "chat_template.jinja", "chat_template.json", "added_tokens.json",
    "special_tokens_map.json", "vocab.json", "merges.txt",
    "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json", "LICENSE",
)
SOURCE_REQUIRED = ("config.json",)
SOURCE_TOKENIZER_ANY = ("tokenizer.json", "tokenizer.model", "spiece.model", "tekken.json", "tiktoken.model", "vocab.json")


def container_version_for_snapshot(snapshot: str | None) -> int:
    """Return container version 2 for FITQ 2.0 snapshots; refuse FITQ 1.0 and retired snapshots."""
    if isinstance(snapshot, str) and snapshot in WRITE_SNAPSHOTS:
        return FORMAT_VERSION_20
    raise HxFormatError(
        f"unsupported FITQ snapshot {snapshot!r}: this release supports FITQ 2.0 only ({WRITE_SNAPSHOTS}). "
        f"Legacy FITQ 1.0 is archived separately."
    )


def is_v2_manifest_path(path: Path | str) -> bool:
    """True when ``path`` names a FITQ 2.0 ``fitq_manifest.json`` file."""
    p = Path(path)
    return p.name == MANIFEST_NAME or p.suffix == ".json"


is_v2_manifest = is_v2_manifest_path


def resolve_weights_path(path) -> Path:
    """Resolve a FITQ 2.0 model folder, ``fitq_manifest.json``, or sibling ``*.safetensors`` shard.

    Refuses legacy FITQ 1.0 ``.fitq`` binary files and mixed v1/v2 folders with a clear error message.
    """
    p = Path(path)
    if not p.is_dir():
        if p.suffix == FILE_EXT:
            raise HxFormatError(
                f"{p}: legacy FITQ 1.0 {FILE_EXT} binary files are not supported (FITQ 1.0 is archived separately); "
                f"expected a FITQ 2.0 folder or {MANIFEST_NAME}"
            )
        if p.suffix == SAFETENSORS_EXT and (p.parent / MANIFEST_NAME).is_file():
            return p.parent / MANIFEST_NAME
        return p
    manifest = p / MANIFEST_NAME
    legacy = sorted(c for c in p.iterdir() if c.is_file() and c.name.endswith(FILE_EXT))
    if manifest.is_file() and legacy:
        names = [MANIFEST_NAME] + [c.name for c in legacy]
        raise HxFormatError(f"{p}: ambiguous FITQ folder: mixed v1 and v2 files ({names})")
    if manifest.is_file():
        return manifest
    if legacy:
        names = [c.name for c in legacy]
        raise HxFormatError(
            f"{p}: legacy FITQ 1.0 binary file(s) {names} are not supported (FITQ 1.0 is archived separately); "
            f"expected FITQ 2.0 {MANIFEST_NAME} + .safetensors"
        )
    return manifest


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


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0, *, sync: bool = False) -> None:
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        if sync:
            if hasattr(os, "fdatasync"):
                os.fdatasync(fd)
            else:
                os.fsync(fd)
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def _lseek_restore(fd: int, pos: int) -> None:
    try:
        os.lseek(fd, pos, os.SEEK_SET)
    except OSError as e:
        if e.errno != errno.ESPIPE:
            raise


def read_bytes_chunked(path: Path | str, *, chunk_bytes: int = _IO_CHUNK_BYTES) -> bytearray:
    """Read a file into a bytearray in bounded <=256 KiB chunks with transient ENOMEM retry.

    Avoids single-syscall allocation failures on bounded-buffer filesystems (such as WSL 9P,
    VirtIO-FS, or network mounts).
    """
    cs = max(1, min(int(chunk_bytes), _IO_CHUNK_BYTES))
    fd = os.open(str(path), os.O_RDONLY | _O_BINARY)
    pos = 0
    retries = 0
    last_evicted = 0
    next_fadvise = _FADVISE_INTERVAL_BYTES
    allow_evict = _fadvise_dontneed_enabled()
    evicted = False
    try:
        st_size = 0
        try:
            st = os.fstat(fd)
            if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                st_size = int(st.st_size)
        except OSError:
            st_size = 0
        out = bytearray(st_size)
        while True:
            try:
                b = os.read(fd, cs)
                if not b:
                    break
                nb = len(b)
                if pos + nb <= len(out):
                    out[pos : pos + nb] = b
                elif pos < len(out):
                    head = len(out) - pos
                    out[pos:] = b[:head]
                    out.extend(b[head:])
                else:
                    out.extend(b)
                pos += nb
                retries = 0
                if allow_evict and pos >= next_fadvise:
                    _fadvise_dontneed(fd, last_evicted, pos - last_evicted, sync=False)
                    last_evicted = pos
                    evicted = True
                    while next_fadvise <= pos:
                        next_fadvise += _FADVISE_INTERVAL_BYTES
            except OSError as e:
                if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                    retries += 1
                    _fadvise_dontneed(fd, 0, 0, sync=False)
                    last_evicted = pos
                    evicted = True
                    _lseek_restore(fd, pos)
                    time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                    continue
                raise
        if pos < len(out):
            del out[pos:]
        if evicted and pos > last_evicted:
            _fadvise_dontneed(fd, last_evicted, 0, sync=False)
    finally:
        os.close(fd)
    return out


def _write_chunks_fd(fd: int, chunks, *, cs: int, hasher: Any = None) -> int:
    file_pos = 0
    last_evicted = 0
    next_fadvise = _FADVISE_INTERVAL_BYTES
    allow_evict = _fadvise_dontneed_enabled()
    evicted = False
    for buf in chunks:
        mv = memoryview(buf).cast("B")
        pos = 0
        n = len(mv)
        retries = 0
        while pos < n:
            end = min(n, pos + cs)
            try:
                got = os.write(fd, mv[pos:end])
                if not got:
                    raise OSError(errno.EIO, "short write")
                got_i = int(got)
                if hasher is not None:
                    hasher.update(mv[pos : pos + got_i])
                pos += got_i
                file_pos += got_i
                retries = 0
                if allow_evict and file_pos >= next_fadvise:
                    _fadvise_dontneed(fd, last_evicted, file_pos - last_evicted, sync=True)
                    last_evicted = file_pos
                    evicted = True
                    while next_fadvise <= file_pos:
                        next_fadvise += _FADVISE_INTERVAL_BYTES
            except OSError as e:
                if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                    retries += 1
                    _fadvise_dontneed(fd, 0, 0, sync=True)
                    last_evicted = file_pos
                    evicted = True
                    _lseek_restore(fd, file_pos)
                    time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                    continue
                raise
    if evicted and file_pos > last_evicted:
        _fadvise_dontneed(fd, last_evicted, 0, sync=True)
    return file_pos


def write_chunks_chunked(
    path: Path | str,
    chunks,
    *,
    chunk_bytes: int = _IO_CHUNK_BYTES,
) -> tuple[int, str]:
    """Stream ``chunks`` to ``path`` in bounded <=256 KiB writes with transient ENOMEM retry, returning ``(bytes, sha256)``."""
    cs = max(1, min(int(chunk_bytes), _IO_CHUNK_BYTES))
    h = hashlib.sha256()
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _O_BINARY, 0o666)
    try:
        total = _write_chunks_fd(fd, chunks, cs=cs, hasher=h)
    finally:
        os.close(fd)
    return total, h.hexdigest()


def write_bytes_chunked(
    path: Path | str,
    data: bytes | bytearray | memoryview,
    *,
    chunk_bytes: int = _IO_CHUNK_BYTES,
) -> None:
    """Write ``data`` to ``path`` in bounded <=256 KiB chunks with transient ENOMEM retry.

    Avoids single-syscall allocation failures on bounded-buffer filesystems (such as WSL 9P,
    VirtIO-FS, or network mounts).
    """
    cs = max(1, min(int(chunk_bytes), _IO_CHUNK_BYTES))
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _O_BINARY, 0o666)
    try:
        _write_chunks_fd(fd, (data,), cs=cs, hasher=None)
    finally:
        os.close(fd)


def file_sha256(path: Path | str, *, chunk_bytes: int = _IO_CHUNK_BYTES) -> str:
    """Return lowercase hex SHA-256 of ``path`` via bounded <=256 KiB reads with transient ENOMEM retry."""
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
                    _fadvise_dontneed(fd, last_evicted, pos - last_evicted, sync=False)
                    last_evicted = pos
                    evicted = True
                    while next_fadvise <= pos:
                        next_fadvise += _FADVISE_INTERVAL_BYTES
            except OSError as e:
                if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                    retries += 1
                    _fadvise_dontneed(fd, 0, 0, sync=False)
                    last_evicted = pos
                    evicted = True
                    _lseek_restore(fd, pos)
                    time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                    continue
                raise
        if evicted and pos > last_evicted:
            _fadvise_dontneed(fd, last_evicted, 0, sync=False)
    finally:
        os.close(fd)
    return h.hexdigest()


_file_sha256 = file_sha256


def _file_entry(p: Path) -> dict:
    path = Path(p)
    return {"bytes": int(path.stat().st_size), "sha256": file_sha256(path)}


def _has_auto_map(model_dir: Path) -> bool:
    """True when any source JSON config declares a HuggingFace ``auto_map`` (custom tokenizer/processor code)."""
    for name in ("tokenizer_config.json", "processor_config.json", "config.json"):
        p = model_dir / name
        if not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(doc, dict) and isinstance(doc.get("auto_map"), dict) and doc["auto_map"]:
            return True
    return False


def source_files_meta(model_dir) -> dict:
    """meta.source_files of a source model directory."""
    d = Path(model_dir)
    missing = [n for n in SOURCE_REQUIRED if not (d / n).is_file()]
    if missing:
        raise HxFormatError(f"{d}: required source files missing: {missing}")
    if not any((d / n).is_file() for n in SOURCE_TOKENIZER_ANY):
        raise HxFormatError(
            f"{d}: no tokenizer file found (expected at least one of {list(SOURCE_TOKENIZER_ANY)})"
        )
    out = {n: _file_entry(d / n) for n in SOURCE_FILES if (d / n).is_file()}
    if _has_auto_map(d):
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix == ".py" and re.fullmatch(r"[A-Za-z0-9_.\-]+", p.name) and p.name not in out:
                out[p.name] = _file_entry(p)
    return out


def copy_source_files(model_dir, folder, entries: dict) -> None:
    """Copies the source files into the output folder byte-exact (checked against `entries` after the copy)."""
    import shutil
    for n in entries:
        shutil.copyfile(Path(model_dir) / n, Path(folder) / n)
    check_source_files({"source_files": entries}, str(folder), Path(folder))


def check_source_files(meta: dict, what: str, folder: Path | None = None) -> None:
    """meta.source_files well formed; with `folder`: every listed file is there with its bytes and sha256."""
    sf = meta.get("source_files")
    if sf is None:
        return
    if not isinstance(sf, dict) or not all(
            isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9_.\-]+", n)
            and n not in (".", "..", MANIFEST_NAME)
            and not n.endswith(FILE_EXT) and not n.endswith(SHARD_EXT)
            and not n.endswith(SAFETENSORS_EXT) and not n.endswith(SAFETENSORS_EXT + ".index.json")
            and isinstance(e, dict) and set(e) == {"bytes", "sha256"} and _int(e["bytes"])
            and isinstance(e["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", e["sha256"]) for n, e in sf.items()):
        raise HxFormatError(
            f"{what}: meta.source_files must map plain non-weights file names to {{bytes (integer), "
            f"sha256 (lowercase hex)}}"
        )
    if folder is None:
        return
    for n, e in sf.items():
        p = folder / n
        if not p.is_file():
            raise HxFormatError(f"{what}: source file {n} is missing beside {MANIFEST_NAME} (a model is a folder)")
        if _file_entry(p) != e:
            raise HxFormatError(f"{what}: source file {n} differs from the manifest's record (bytes / sha256)")


DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2,
    "U32": 4, "I32": 4, "U64": 8, "I64": 8, "F16": 2,
    "BF16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1,
    "F8_E8M0": 1,
}

_DTYPES_CACHE: dict | None = None
_DTYPE_NAMES_CACHE: dict | None = None


def _dtypes() -> dict:
    global _DTYPES_CACHE, _DTYPE_NAMES_CACHE
    if _DTYPES_CACHE is None:
        _DTYPES_CACHE = {
            "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "U16": torch.uint16, "I16": torch.int16,
            "U32": torch.uint32, "I32": torch.int32, "U64": torch.uint64, "I64": torch.int64, "F16": torch.float16,
            "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64, "F8_E4M3": torch.float8_e4m3fn,
            "F8_E5M2": torch.float8_e5m2,
        }
        _DTYPE_NAMES_CACHE = {v: k for k, v in _DTYPES_CACHE.items()}
        _DTYPES_CACHE["F8_E8M0"] = getattr(torch, "float8_e8m0fnu", torch.uint8)   # its bytes on torch < 2.7
        _DTYPE_NAMES_CACHE.setdefault(_DTYPES_CACHE["F8_E8M0"], "F8_E8M0")          # torch.uint8 stays "U8"
    return _DTYPES_CACHE


def _dtype_names() -> dict:
    _dtypes()
    assert _DTYPE_NAMES_CACHE is not None
    return _DTYPE_NAMES_CACHE


def __getattr__(name: str):
    if name == "DTYPES":
        return _dtypes()
    if name == "DTYPE_NAMES":
        return _dtype_names()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


KIND_KEYS_V2 = {
    "packed": ("code", "effort", "rot_in", "rot_out", "sign_in", "tile_order", "unit"),
    "plain8": ("rot_in", "rot_out", "sign_in"),
    "int8row": (),
    "packedrow": ("code", "effort", "unit"),
    "exact": ("dtype",),
    "signs": ("block", "n"),
}
KIND_KEYS = KIND_KEYS_V2
COMMON_KEYS = ("kind", "layer", "parts", "role", "shape")
MATRIX_KINDS = ("packed", "plain8")
RETIRED_10 = ("plain6", "int6row", "packed4row", "nvfp4", "mxfp8")
_KEY_LAYER_RE = re.compile(r"^L(\d+)\.")


class Names:
    """A checkpoint's explicit record naming convention (``meta.names``): decoder-layer prefix (``layers``),
    routed experts module (``experts``), embedding weight name (``embedding``), and output head name (``head``)."""

    KEYS = ("embedding", "experts", "head", "layers")
    _EXPERT_PROJ_CANON = {
        "gate_up": "gate_up",
        "gate_proj": "gate",
        "gate": "gate",
        "up_proj": "up",
        "up": "up",
        "down_proj": "down",
        "down": "down",
    }

    @classmethod
    def canon_expert_proj(cls, raw: str) -> str:
        """Normalize fused (``gate_up``/``up``/``down``) or unfused (``gate_proj``/``up_proj``/``down_proj``) names."""
        return cls._EXPERT_PROJ_CANON[raw]

    def __init__(self, layers: str, experts: str, embedding: str, head: str):
        if not all(isinstance(x, str) and x for x in (layers, experts, embedding, head)):
            raise HxFormatError(
                f"names: layers / experts / embedding / head must be non-empty strings, got "
                f"{(layers, experts, embedding, head)!r}"
            )
        self.layers, self.experts, self.embedding, self.head = layers, experts, embedding, head
        p, x = re.escape(layers), re.escape(experts)
        _ex_proj = r"(gate_up|gate_proj|up_proj|down_proj|gate|up|down)(?:\.weight)?"
        self.layer_re = re.compile("^" + p + r"(\d+)\.")
        self.lin_re = re.compile("^" + p + r"(\d+)\.(.+)\.weight$")
        self.expert_re = re.compile("^" + p + r"(\d+)\." + x + r"\.(\d+)\." + _ex_proj + "$")
        self.mtp_expert_re = re.compile(r"^mtp[._]layers\.(\d+)\." + x + r"\.(\d+)\." + _ex_proj + "$")
        self.short_expert_re = re.compile(x + r"\.(\d+)\." + _ex_proj)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.KEYS}

    def __eq__(self, other) -> bool:
        return isinstance(other, Names) and self.as_dict() == other.as_dict()

    def __repr__(self) -> str:
        return f"Names({self.as_dict()})"

    def layer_of(self, name: str) -> int:
        """l for a name '<layers><l>.…', else -1 (the record's `layer` field)."""
        m = self.layer_re.match(name)
        return int(m.group(1)) if m else -1

    def meta(self) -> dict:
        """Always explicit all four keys in FITQ 2.0."""
        return self.as_dict()

    @classmethod
    def of(cls, d: dict) -> "Names":
        if not isinstance(d, dict) or sorted(d) != list(cls.KEYS):
            raise HxFormatError(f"meta.names must be an object with exactly the keys {list(cls.KEYS)}, got {d!r}")
        return cls(**d)

    @classmethod
    def of_meta(cls, meta) -> "Names":
        """Require explicit ``meta.names`` in every FITQ 2.0 manifest (no implicit default)."""
        if not isinstance(meta, dict) or meta.get("names") is None:
            raise HxFormatError(
                "meta.names: missing (FITQ 2.0 requires explicit meta.names with no implicit default)"
            )
        return cls.of(meta["names"])


NAMES_01 = Names(
    "model.language_model.layers.", "mlp.experts",
    "model.language_model.embed_tokens.weight", "lm_head.weight",
)


class HxFormatError(ValueError):
    """Any violation of the FITQ 2.0 format (writer or reader): always a hard error."""


def canonical_json(obj) -> str:
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except ValueError as e:
        raise HxFormatError(f"manifest is not canonical JSON (NaN / inf are not allowed): {e}") from None


def _align(x: int) -> int:
    return -(-x // ALIGN) * ALIGN


def _pow2(b) -> bool:
    return isinstance(b, int) and not isinstance(b, bool) and b > 0 and b & (b - 1) == 0


def _layer_of_key(key: str) -> int:
    m = _KEY_LAYER_RE.match(key)
    return int(m.group(1)) if m else -1


def _check_little_endian():
    if sys.byteorder != "little":
        raise HxFormatError("the FITQ writer / reader runs on little-endian hosts only")


_CHOICES: dict = {}


def code_choice(code: str, effort: str | None = None, snapshot: str | None = None):
    """fitq.format.codes.CodeChoice(code, effort) (cached)."""
    from fitq.format.codes import SNAPSHOT, CodeChoice, code_info, load_spec
    snap = snapshot or SNAPSHOT
    try:
        code_info(code, snap)
    except ValueError as e:
        raise HxFormatError(str(e)) from None
    if not (effort is None or isinstance(effort, str)):
        raise HxFormatError(f"code {code}: effort {effort!r} must be a string")
    key = (code, snap, effort or load_spec(code, snap).DEFAULT_EFFORT, effort is None)
    if key not in _CHOICES:
        try:
            _CHOICES[key] = CodeChoice(code, effort, snapshot=snap, spec_meaning=effort is None)
        except ValueError as e:
            raise HxFormatError(str(e)) from None
    return _CHOICES[key]


def record_choice(cd: dict, snapshot: str | None = None):
    """fitq.format.codes.choice_of_record(cd) (cached)."""
    from fitq.format.codes import SNAPSHOT, choice_of_record, code_info, read_code_set
    raw_code = cd.get("code")
    try:
        snap = snapshot or (
            read_code_set(raw_code, SNAPSHOT, V=cd.get("V"), centre=cd.get("centre"))
            if isinstance(raw_code, str) else SNAPSHOT
        )
        code_info(raw_code, snap)
    except ValueError as e:
        raise HxFormatError(str(e)) from None
    effort = cd.get("effort")
    if not isinstance(effort, str):
        raise HxFormatError(f"code {raw_code}: effort {effort!r} must be a string")
    key = ("record", raw_code, effort, snap, json.dumps([cd.get("setting"), cd.get("effort_std")], sort_keys=True))
    if key not in _CHOICES:
        try:
            _CHOICES[key] = choice_of_record(
                dict(code=raw_code, effort=effort, setting=cd.get("setting"),
                     effort_std=cd.get("effort_std"), V=cd.get("V"), centre=cd.get("centre")),
                snap,
            )
        except (ValueError, KeyError, TypeError) as e:
            raise HxFormatError(f"code {raw_code} effort {effort!r}: {e}") from None
    return _CHOICES[key]


def stored_unit(cc) -> float:
    """The unit as stored in the manifest: fp32(unit) (the decoder's value)."""
    return float(np.float32(cc.unit))


def check_stored_unit(name: str, unit) -> None:
    """The stored unit must be finite, > 0, and exact IEEE-754 binary32."""
    if not isinstance(unit, float) or not math.isfinite(unit) or unit <= 0:
        raise HxFormatError(f"{name}: unit {unit!r} must be a finite number > 0")
    if float(np.float32(unit)) != unit:
        raise HxFormatError(f"{name}: unit {unit!r} must be exactly an fp32 value")


def words_per_stream(V: int, kS: int) -> int:
    nbits = (256 // V) * kS
    if 256 % V or nbits % 32:
        raise HxFormatError(f"V {V}, kS {kS}: a 256-weight stream is not a whole number of 32-bit words")
    return nbits // 32


# ------------------------------------------------------------------------------------------------ streams and bits
def states_from_symbols(sym: torch.Tensor, kS: int, L: int) -> torch.Tensor:
    """state_t = the L-bit window of the circular stream ending at bit (t + 1) kS (newest bits low)."""
    n = sym.shape[-1]
    if n * kS < L:
        raise HxFormatError(f"stream of {n * kS} bits is shorter than the state length L {L}")
    st = sym.clone()
    for j in range(1, -(-L // kS)):
        st |= torch.roll(sym, j, dims=-1) << (j * kS)
    return st & ((1 << L) - 1)


def symbols_to_words(sym: torch.Tensor, kS: int) -> np.ndarray:
    """sym int64 [T, nsteps] (values < 2^kS) -> uint32 [T, words] (MSB-first stream bits)."""
    T, n = sym.shape
    W = -(-n * kS // 32)
    if T == 0 or W == 0:
        return np.empty((T, W), np.uint32)
    arr = sym.numpy()
    if kS == 8 and (n & 3) == 0:
        return np.ascontiguousarray(arr.astype(np.uint8, copy=False)).view(">u4").astype(np.uint32)
    if kS == 16 and (n & 1) == 0:
        s = arr.astype(np.uint32, copy=False)
        return np.ascontiguousarray((s[:, 0::2] << np.uint32(16)) | s[:, 1::2])
    if kS == 4 and (n & 7) == 0:
        s = arr.astype(np.uint8, copy=False)
        return np.ascontiguousarray((s[:, 0::2] << np.uint8(4)) | s[:, 1::2]).view(">u4").astype(np.uint32)
    if kS == 12 and (n & 7) == 0:
        g = arr.astype(np.uint32, copy=False).reshape(T, n // 8, 8)
        out32 = np.empty((T, n // 8, 3), np.uint32)
        out32[:, :, 0] = (g[:, :, 0] << np.uint32(20)) | (g[:, :, 1] << np.uint32(8)) | (g[:, :, 2] >> np.uint32(4))
        out32[:, :, 1] = ((g[:, :, 2] & np.uint32(0xF)) << np.uint32(28)) | (g[:, :, 3] << np.uint32(16)) | (g[:, :, 4] << np.uint32(4)) | (g[:, :, 5] >> np.uint32(8))
        out32[:, :, 2] = ((g[:, :, 5] & np.uint32(0xFF)) << np.uint32(24)) | (g[:, :, 6] << np.uint32(12)) | g[:, :, 7]
        return out32.reshape(T, W)
    if kS == 6 and (n & 15) == 0:
        g = arr.astype(np.uint32, copy=False).reshape(T, n // 16, 16)
        out32 = np.empty((T, n // 16, 3), np.uint32)
        out32[:, :, 0] = (
            (g[:, :, 0] << np.uint32(26)) | (g[:, :, 1] << np.uint32(20)) | (g[:, :, 2] << np.uint32(14))
            | (g[:, :, 3] << np.uint32(8)) | (g[:, :, 4] << np.uint32(2)) | (g[:, :, 5] >> np.uint32(4))
        )
        out32[:, :, 1] = (
            ((g[:, :, 5] & np.uint32(0xF)) << np.uint32(28)) | (g[:, :, 6] << np.uint32(22)) | (g[:, :, 7] << np.uint32(16))
            | (g[:, :, 8] << np.uint32(10)) | (g[:, :, 9] << np.uint32(4)) | (g[:, :, 10] >> np.uint32(2))
        )
        out32[:, :, 2] = (
            ((g[:, :, 10] & np.uint32(0x3)) << np.uint32(30)) | (g[:, :, 11] << np.uint32(24)) | (g[:, :, 12] << np.uint32(18))
            | (g[:, :, 13] << np.uint32(12)) | (g[:, :, 14] << np.uint32(6)) | g[:, :, 15]
        )
        return out32.reshape(T, W)
    if kS == 10 and (n & 15) == 0:
        g = arr.astype(np.uint32, copy=False).reshape(T, n // 16, 16)
        out32 = np.empty((T, n // 16, 5), np.uint32)
        out32[:, :, 0] = (g[:, :, 0] << np.uint32(22)) | (g[:, :, 1] << np.uint32(12)) | (g[:, :, 2] << np.uint32(2)) | (g[:, :, 3] >> np.uint32(8))
        out32[:, :, 1] = ((g[:, :, 3] & np.uint32(0xFF)) << np.uint32(24)) | (g[:, :, 4] << np.uint32(14)) | (g[:, :, 5] << np.uint32(4)) | (g[:, :, 6] >> np.uint32(6))
        out32[:, :, 2] = ((g[:, :, 6] & np.uint32(0x3F)) << np.uint32(26)) | (g[:, :, 7] << np.uint32(16)) | (g[:, :, 8] << np.uint32(6)) | (g[:, :, 9] >> np.uint32(4))
        out32[:, :, 3] = ((g[:, :, 9] & np.uint32(0xF)) << np.uint32(28)) | (g[:, :, 10] << np.uint32(18)) | (g[:, :, 11] << np.uint32(8)) | (g[:, :, 12] >> np.uint32(2))
        out32[:, :, 4] = ((g[:, :, 12] & np.uint32(0x3)) << np.uint32(30)) | (g[:, :, 13] << np.uint32(20)) | (g[:, :, 14] << np.uint32(10)) | g[:, :, 15]
        return out32.reshape(T, W)
    sT = np.ascontiguousarray(arr.T)
    out = np.empty((W, T), np.int64)
    for w in range(W):
        acc = np.zeros(T, np.int64)
        for t in range(32 * w // kS, min(n, (32 * w + 31) // kS + 1)):
            sh = 32 * (w + 1) - (t + 1) * kS
            acc |= (sT[t] << sh) if sh >= 0 else (sT[t] >> -sh)
        out[w] = acc
    return np.ascontiguousarray((out & 0xFFFFFFFF).astype(np.uint32).T)


def words_to_symbols(words: torch.Tensor, kS: int, n: int | None = None) -> torch.Tensor:
    """words int64 [T, W] (uint32 values) -> symbols int64 [T, n] (non-zero pad bits -> HxFormatError)."""
    T, W = words.shape
    dev = words.device
    n = W * 32 // kS if n is None else n
    bits = ((words.unsqueeze(-1) >> torch.arange(31, -1, -1, dtype=torch.int64, device=dev)) & 1).reshape(T, W * 32)
    if W * 32 != n * kS:
        if -(-n * kS // 32) != W:
            raise HxFormatError(f"a ring of {n} steps x {kS} bits is not held in {W} words")
        bad = bits[:, n * kS:].any(1)
        if bool(bad.any()):
            raise HxFormatError(f"ring {int(bad.nonzero()[0, 0])}: non-zero pad bits after the ring's {n * kS} bits")
    return (bits[:, :n * kS].reshape(T, n, kS) << torch.arange(kS - 1, -1, -1, dtype=torch.int64, device=dev)).sum(-1)


def pack_signs(neg: torch.Tensor) -> np.ndarray:
    """bool [n] -> u32 LE words, bit i = bit (i mod 32) of word i // 32 (LSB-first), bit 1 = multiply by -1."""
    n = neg.numel()
    b = np.packbits(neg.cpu().numpy().astype(np.uint8), bitorder="little")
    out = np.zeros(4 * (-(-n // 32)), np.uint8)
    out[:b.size] = b
    return out


def unpack_signs(raw: np.ndarray, n: int, what: str) -> torch.Tensor:
    """u8 bytes of the sign words -> bool [n]; unused bits must be zero."""
    bits = np.unpackbits(np.asarray(raw, np.uint8), bitorder="little")
    if bits[n:].any():
        raise HxFormatError(f"{what}: unused sign bits beyond n = {n} are not zero")
    return torch.from_numpy(bits[:n].astype(bool))


_CHUNK_TILES = 16384


def _states_int64(states: torch.Tensor, name: str) -> torch.Tensor:
    if states.dtype == torch.int32:
        return states.long() & 0xFFFFFFFF
    if states.dtype == torch.int64:
        return states
    raise HxFormatError(f"{name}: states must be int32 (uint32 windows) or int64, got {states.dtype}")


def check_and_pack_rings(name: str, st: torch.Tensor, L: int, kS: int, where) -> np.ndarray:
    """st int64 [B, n] = B tail-biting rings of n steps -> uint32 [B, ceil(n kS / 32)]."""
    B, n = st.shape
    out = np.empty((B, -(-n * kS // 32)), np.uint32)
    mS = (1 << kS) - 1
    mH = (1 << max(L - kS, 0)) - 1
    for a in range(0, B, _CHUNK_TILES):
        s = st[a:a + _CHUNK_TILES]
        sym = s & mS
        if L >= 63 or n * kS < L or bool(((s >> L) != 0).any()) \
                or bool(((s >> kS) != (torch.roll(s, 1, dims=1) & mH)).any()):
            rng = (s < 0) | (s >= (1 << L))
            if bool(rng.any()):
                i, t = rng.nonzero()[0].tolist()
                raise HxFormatError(
                    f"{name}: {where(a + i)} step {t}: state {int(s[i, t])} is not an L = {L} bit value"
                )
            bad = states_from_symbols(sym, kS, L) != s
            if bool(bad.any()):
                i, t = bad.nonzero()[0].tolist()
                raise HxFormatError(
                    f"{name}: {where(a + i)}: not tail-biting: state of step {t} is not the L = {L} "
                    f"bit window of the stream ending at bit {(t + 1) * kS}"
                )
        out[a:a + _CHUNK_TILES] = symbols_to_words(sym, kS)
    return out


def rings_to_states(words: torch.Tensor, L: int, kS: int, n: int | None = None) -> torch.Tensor:
    """words int64 [B, W] (uint32 values; each row one ring) -> states int64 [B, n]."""
    n = words.shape[1] * 32 // kS if n is None else n
    out = torch.empty(words.shape[0], n, dtype=torch.int64, device=words.device)
    for a in range(0, words.shape[0], _CHUNK_TILES):
        out[a:a + _CHUNK_TILES] = states_from_symbols(words_to_symbols(words[a:a + _CHUNK_TILES], kS, n), kS, L)
    return out


def check_and_pack_streams(name: str, states: torch.Tensor, L: int, kS: int, V: int, N: int, K: int) -> np.ndarray:
    """Packed matrix: check every tile's tail-biting state sequence and pack uint32 [ntiles, words]."""
    ns = 256 // V
    want = (N // TILE, K // TILE, ns)
    if tuple(states.shape) != want:
        raise HxFormatError(f"{name}: states shape {tuple(states.shape)}, expected {want} (tiles row-major, steps)")
    words_per_stream(V, kS)
    st = _states_int64(states.cpu(), name).reshape(-1, ns)
    return check_and_pack_rings(name, st, L, kS, lambda i: f"tile (row, col) {divmod(i, K // TILE)}")


def streams_to_states(words: np.ndarray, L: int, kS: int, V: int, N: int, K: int, *, device=None) -> torch.Tensor:
    """u32 words [ntiles * words] -> states int64 [N/16, K/16, 256/V]."""
    W = words_per_stream(V, kS)
    if device is not None and torch.device(device).type != "cpu":
        w = torch.from_numpy(np.ascontiguousarray(words, np.uint32).view(np.int32)).to(device).to(torch.int64) & 0xFFFFFFFF
        w = w.reshape(-1, W)
    else:
        w = torch.from_numpy(np.asarray(words, np.uint32).astype(np.int64)).reshape(-1, W)
    return rings_to_states(w, L, kS).reshape(N // TILE, K // TILE, 256 // V)


def check_and_pack_rows(name: str, states: torch.Tensor, L: int, kS: int, V: int, R: int, d: int) -> np.ndarray:
    """packedrow: states [R, d / V] -> uint32 [R, row_words(d, V, kS)]."""
    if tuple(states.shape) != (R, d // V):
        raise HxFormatError(f"{name}: states shape {tuple(states.shape)}, expected {(R, d // V)}")
    nf, r = pieces(d)
    ns = 256 // V
    st = _states_int64(states.cpu(), name)
    out = []
    if nf:
        full = st[:, :nf * ns].reshape(R * nf, ns)
        out.append(
            check_and_pack_rings(name, full, L, kS, lambda i: f"row {i // nf} piece {i % nf}")
            .reshape(R, nf * ns * kS // 32)
        )
    if r:
        out.append(
            check_and_pack_rings(name, st[:, nf * ns:].contiguous(), L, kS, lambda i: f"row {i} tail ring ({r} values)")
        )
    return np.concatenate(out, 1)


def rows_to_states(words: np.ndarray, L: int, kS: int, V: int, R: int, d: int) -> torch.Tensor:
    """packedrow: u32 words [R * row_words(d, V, kS)] -> states int64 [R, d / V]."""
    nf, r = pieces(d)
    ns, W = 256 // V, words_per_stream(V, kS)
    arr = np.asarray(words, np.uint32).reshape(R, row_words(d, V, kS))
    if r:
        check_packedrow_pad_bits(arr, d, V=V, kS=kS, is_split=False, what="packedrow")
    w = torch.from_numpy(arr.astype(np.int64))
    out = []
    if nf:
        out.append(rings_to_states(w[:, :nf * W].reshape(R * nf, W), L, kS).reshape(R, nf * ns))
    if r:
        out.append(rings_to_states(w[:, nf * W:].contiguous(), L, kS, r // V))
    return torch.cat(out, 1)


# ------------------------------------------------------------------------------------------------ split-trellis streams
def split_ring_words(n_steps: int, kS_c: int, f_bits: int) -> tuple[int, int]:
    """(W_c, W_f) word counts for a split-trellis ring of n_steps steps (multiple of 4)."""
    if n_steps <= 0 or n_steps % 4:
        raise HxFormatError(f"split ring n_steps {n_steps}: must be a positive multiple of 4")
    W_c = -(-n_steps * kS_c // 32)
    if f_bits == 1:
        W_f = -(-n_steps // 8)
    elif f_bits == 2:
        W_f = n_steps // 4
    elif f_bits == 3:
        W_f = -(-3 * n_steps // 8)
    elif f_bits == 4:
        W_f = n_steps // 2
    else:
        raise HxFormatError(f"split ring f_bits {f_bits}: expected 1, 2, 3 or 4")
    return W_c, W_f


def pack_fine_words(f_pack: np.ndarray, f_bits: int, name: str) -> np.ndarray:
    """f_pack uint32 [B, n_steps] (each entry = f0 | f1<<4 | f2<<8 | f3<<12) -> planar fine u32 [B, W_f]."""
    B, n_steps = f_pack.shape
    lim = (1 << f_bits) - 1
    bad_mask = np.uint32(~(lim | (lim << 4) | (lim << 8) | (lim << 12)) & 0xFFFFFFFF)
    if np.any(f_pack & bad_mask):
        raise HxFormatError(f"{name}: fine bits out of range for f_bits = {f_bits}")
    fw = ((f_pack & np.uint32(0xF))
          | ((f_pack & np.uint32(0xF0)) << np.uint32(4))
          | ((f_pack & np.uint32(0xF00)) << np.uint32(8))
          | ((f_pack & np.uint32(0xF000)) << np.uint32(12))).astype(np.uint32)
    if f_bits == 1:
        ng, rem = divmod(n_steps, 8)
        W_f = ng + (1 if rem else 0)
        out = np.zeros((B, W_f), np.uint32)
        if ng:
            g = fw[:, :8 * ng].reshape(B, ng, 8)
            acc = g[:, :, 0].copy()
            for s in range(1, 8):
                acc |= g[:, :, s] << np.uint32(s)
            out[:, :ng] = acc
        if rem:
            assert rem == 4
            h = fw[:, 8 * ng:]
            out[:, ng] = h[:, 0] | (h[:, 1] << np.uint32(1)) | (h[:, 2] << np.uint32(2)) | (h[:, 3] << np.uint32(3))
        return np.ascontiguousarray(out)
    if f_bits == 2:
        g = fw.reshape(B, n_steps // 4, 4)
        return np.ascontiguousarray(
            g[:, :, 0] | (g[:, :, 1] << np.uint32(2))
            | (g[:, :, 2] << np.uint32(4)) | (g[:, :, 3] << np.uint32(6))
        )
    if f_bits == 4:
        g = fw.reshape(B, n_steps // 2, 2)
        return np.ascontiguousarray(g[:, :, 0] | (g[:, :, 1] << np.uint32(4)))
    if f_bits == 3:
        ng, rem = divmod(n_steps, 8)
        W_f = 3 * ng + (2 if rem else 0)
        out = np.empty((B, W_f), np.uint32)
        if ng:
            g = fw[:, :8 * ng].reshape(B, ng, 8)
            u0 = g[:, :, 0] | (g[:, :, 1] << np.uint32(3)) | ((g[:, :, 6] & np.uint32(0x03030303)) << np.uint32(6))
            u1 = (g[:, :, 2] | (g[:, :, 3] << np.uint32(3))
                  | ((g[:, :, 6] & np.uint32(0x04040404)) << np.uint32(4))
                  | ((g[:, :, 7] & np.uint32(0x01010101)) << np.uint32(7)))
            u2 = g[:, :, 4] | (g[:, :, 5] << np.uint32(3)) | ((g[:, :, 7] & np.uint32(0x06060606)) << np.uint32(5))
            out[:, :3 * ng] = np.stack([u0, u1, u2], axis=2).reshape(B, 3 * ng)
        if rem:
            assert rem == 4
            h = fw[:, 8 * ng:]
            out[:, 3 * ng + 0] = h[:, 0] | (h[:, 1] << np.uint32(3))
            out[:, 3 * ng + 1] = h[:, 2] | (h[:, 3] << np.uint32(3))
        return np.ascontiguousarray(out)
    raise HxFormatError(f"{name}: unsupported f_bits {f_bits}")


def _unpack_fine_lanes(wf: np.ndarray, n_steps: int, f_bits: int, name: str) -> np.ndarray:
    """Planar fine words to one uint32 per step, with one fine value per byte."""
    B = wf.shape[0]
    wf = np.asarray(wf, np.uint32)
    if f_bits == 1:
        ng, rem = divmod(n_steps, 8)
        fw = np.empty((B, n_steps), np.uint32)
        if ng:
            g = wf[:, :ng]
            fw[:, :8 * ng] = np.stack(
                [(g >> np.uint32(s)) & np.uint32(0x01010101) for s in range(8)], axis=2
            ).reshape(B, 8 * ng)
        if rem:
            assert rem == 4
            u = wf[:, ng]
            if np.any(u & np.uint32(0xF0F0F0F0)):
                raise HxFormatError(f"{name}: non-zero fine pad bits in f_bits=1 half-group tail")
            for s in range(4):
                fw[:, 8 * ng + s] = (u >> np.uint32(s)) & np.uint32(0x01010101)
    elif f_bits == 2:
        fw = np.stack([(wf >> np.uint32(2 * s)) & np.uint32(0x03030303) for s in range(4)], axis=2).reshape(B, n_steps)
    elif f_bits == 4:
        fw = np.stack(
            [wf & np.uint32(0x0F0F0F0F), (wf >> np.uint32(4)) & np.uint32(0x0F0F0F0F)], axis=2
        ).reshape(B, n_steps)
    elif f_bits == 3:
        ng, rem = divmod(n_steps, 8)
        fw = np.empty((B, n_steps), np.uint32)
        if ng:
            g = wf[:, :3 * ng].reshape(B, ng, 3)
            u0, u1, u2 = g[:, :, 0], g[:, :, 1], g[:, :, 2]
            m7 = np.uint32(0x07070707)
            s0 = u0 & m7
            s1 = (u0 >> np.uint32(3)) & m7
            s2 = u1 & m7
            s3 = (u1 >> np.uint32(3)) & m7
            s4 = u2 & m7
            s5 = (u2 >> np.uint32(3)) & m7
            s6 = ((u0 >> np.uint32(6)) & np.uint32(0x03030303)) | ((u1 >> np.uint32(4)) & np.uint32(0x04040404))
            s7 = ((u1 >> np.uint32(7)) & np.uint32(0x01010101)) | ((u2 >> np.uint32(5)) & np.uint32(0x06060606))
            fw[:, :8 * ng] = np.stack([s0, s1, s2, s3, s4, s5, s6, s7], axis=2).reshape(B, 8 * ng)
        if rem:
            assert rem == 4
            u0, u1 = wf[:, 3 * ng + 0], wf[:, 3 * ng + 1]
            if np.any((u0 | u1) & np.uint32(0xC0C0C0C0)):
                raise HxFormatError(f"{name}: non-zero fine pad bits in f_bits=3 half-group tail")
            m7 = np.uint32(0x07070707)
            fw[:, 8 * ng + 0] = u0 & m7
            fw[:, 8 * ng + 1] = (u0 >> np.uint32(3)) & m7
            fw[:, 8 * ng + 2] = u1 & m7
            fw[:, 8 * ng + 3] = (u1 >> np.uint32(3)) & m7
    else:
        raise HxFormatError(f"{name}: unsupported f_bits {f_bits}")
    return fw


def unpack_fine_words(wf: np.ndarray, n_steps: int, f_bits: int, name: str) -> np.ndarray:
    """Planar fine uint32 [B, W_f] -> f_pack int64 [B, n_steps] (f0 | f1<<4 | f2<<8 | f3<<12)."""
    fw = _unpack_fine_lanes(wf, n_steps, f_bits, name)
    fp = ((fw & np.uint32(0xF))
          | ((fw >> np.uint32(4)) & np.uint32(0xF0))
          | ((fw >> np.uint32(8)) & np.uint32(0xF00))
          | ((fw >> np.uint32(12)) & np.uint32(0xF000)))
    return fp.astype(np.int64)


_SPLIT_PACK_CHUNK_TILES = 4096


def check_and_pack_split_rings(name: str, st: torch.Tensor, L: int, kS_c: int, f_bits: int, where) -> np.ndarray:
    """st int64 [B, n_steps] -> uint32 [B, W_c + W_f] (coarse words followed by planar fine words)."""
    if st.dtype != torch.int64:
        raise HxFormatError(f"{name}: split-trellis states must be int64, got {st.dtype}")
    batch, steps = st.shape
    if not (st.device.type == "cpu" and 0 < kS_c <= L <= 32 and steps * kS_c >= L
            and steps % 4 == 0 and 1 <= f_bits <= 4):
        return _pack_split_rings_reference(name, st, L, kS_c, f_bits, where)

    wc, wf = split_ring_words(steps, kS_c, f_bits)
    out = np.empty((batch, wc + wf), dtype=np.uint32)
    values = st.numpy()
    state_excess = np.uint32(0xFFFFFFFF ^ ((1 << L) - 1))
    overlap_mask = np.uint32((1 << (L - kS_c)) - 1)
    symbol_mask = np.uint32((1 << kS_c) - 1)
    for start in range(0, batch, _SPLIT_PACK_CHUNK_TILES):
        states = values[start:start + _SPLIT_PACK_CHUNK_TILES]
        coarse = states.astype(np.uint32)
        if (np.any(states >> 48)
                or (state_excess and np.any(coarse & state_excess))
                or np.any((coarse[:, 1:] >> kS_c) != (coarse[:, :-1] & overlap_mask))
                or np.any((coarse[:, 0] >> kS_c) != (coarse[:, -1] & overlap_mask))):
            # Preserve error ordering and the reported ring/step on malformed input.
            return _pack_split_rings_reference(name, st, L, kS_c, f_bits, where)

        part = out[start:start + len(states)]
        coarse &= symbol_mask
        part[:, :wc] = symbols_to_words(torch.from_numpy(coarse), kS_c)
        fine = (states >> 32).astype(np.uint32)
        try:
            part[:, wc:] = pack_fine_words(fine, f_bits, name)
        except HxFormatError:
            return _pack_split_rings_reference(name, st, L, kS_c, f_bits, where)
    return out


def _pack_split_rings_reference(name: str, st: torch.Tensor, L: int, kS_c: int, f_bits: int, where) -> np.ndarray:
    if bool(((st < 0) | ((st >> 48) != 0)).any()):
        raise HxFormatError(f"{name}: split-trellis state has non-zero bits above bit 47")
    coarse = st & 0xFFFFFFFF
    wc = check_and_pack_rings(name, coarse, L, kS_c, where)
    fp = ((st >> 32) & 0xFFFF).numpy().astype(np.uint32)
    wf = pack_fine_words(fp, f_bits, name)
    return np.ascontiguousarray(np.concatenate([wc, wf], axis=1))


def _unpack_fine_words_torch(wf: torch.Tensor, n_steps: int, f_bits: int, name: str) -> torch.Tensor:
    """Planar fine int64 (unsigned u32 values) [B, W_f] -> f_pack int64 [B, n_steps] on ``wf.device``."""
    B = wf.shape[0]
    if f_bits == 1:
        ng, rem = divmod(n_steps, 8)
        fw = torch.empty((B, n_steps), dtype=torch.int64, device=wf.device)
        if ng:
            g = wf[:, :ng]
            fw[:, :8 * ng] = torch.stack([(g >> s) & 0x01010101 for s in range(8)], dim=2).reshape(B, 8 * ng)
        if rem:
            assert rem == 4
            u = wf[:, ng]
            if bool((u & 0xF0F0F0F0).any()):
                raise HxFormatError(f"{name}: non-zero fine pad bits in f_bits=1 half-group tail")
            for s in range(4):
                fw[:, 8 * ng + s] = (u >> s) & 0x01010101
    elif f_bits == 2:
        fw = torch.stack([(wf >> (2 * s)) & 0x03030303 for s in range(4)], dim=2).reshape(B, n_steps)
    elif f_bits == 4:
        fw = torch.stack([wf & 0x0F0F0F0F, (wf >> 4) & 0x0F0F0F0F], dim=2).reshape(B, n_steps)
    elif f_bits == 3:
        ng, rem = divmod(n_steps, 8)
        fw = torch.empty((B, n_steps), dtype=torch.int64, device=wf.device)
        if ng:
            g = wf[:, :3 * ng].reshape(B, ng, 3)
            u0, u1, u2 = g[:, :, 0], g[:, :, 1], g[:, :, 2]
            m7 = 0x07070707
            s0 = u0 & m7
            s1 = (u0 >> 3) & m7
            s2 = u1 & m7
            s3 = (u1 >> 3) & m7
            s4 = u2 & m7
            s5 = (u2 >> 3) & m7
            s6 = ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)
            s7 = ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)
            fw[:, :8 * ng] = torch.stack([s0, s1, s2, s3, s4, s5, s6, s7], dim=2).reshape(B, 8 * ng)
        if rem:
            assert rem == 4
            u0, u1 = wf[:, 3 * ng + 0], wf[:, 3 * ng + 1]
            if bool(((u0 | u1) & 0xC0C0C0C0).any()):
                raise HxFormatError(f"{name}: non-zero fine pad bits in f_bits=3 half-group tail")
            m7 = 0x07070707
            fw[:, 8 * ng + 0] = u0 & m7
            fw[:, 8 * ng + 1] = (u0 >> 3) & m7
            fw[:, 8 * ng + 2] = u1 & m7
            fw[:, 8 * ng + 3] = (u1 >> 3) & m7
    else:
        raise HxFormatError(f"{name}: unsupported f_bits {f_bits}")
    return (fw & 0xF) | ((fw >> 4) & 0xF0) | ((fw >> 8) & 0xF00) | ((fw >> 12) & 0xF000)


def split_rings_to_states(
    words: np.ndarray, L: int, kS_c: int, f_bits: int, n_steps: int, name: str, *, device=None,
) -> torch.Tensor:
    """words uint32 [B, W_c + W_f] -> int64 [B, n_steps] (coarse state | fine_pack << 32)."""
    W_c, W_f = split_ring_words(n_steps, kS_c, f_bits)
    if words.shape[1] != W_c + W_f:
        raise HxFormatError(f"{name}: split ring has {words.shape[1]} words, expected {W_c + W_f}")
    if device is not None and torch.device(device).type != "cpu":
        w_dev = torch.from_numpy(np.ascontiguousarray(words, np.uint32).view(np.int32)).to(device).to(torch.int64) & 0xFFFFFFFF
        wc = w_dev[:, :W_c]
        fp = _unpack_fine_words_torch(w_dev[:, W_c:], n_steps, f_bits, name)
    else:
        fp = torch.from_numpy(unpack_fine_words(words[:, W_c:], n_steps, f_bits, name))
        wc = torch.from_numpy(np.asarray(words[:, :W_c], np.uint32).astype(np.int64))
    coarse = rings_to_states(wc, L, kS_c, n_steps)
    return coarse | (fp << 32)


def check_and_pack_split_streams(name: str, states: torch.Tensor, cc, N: int, K: int) -> np.ndarray:
    ns = 256 // cc.V
    want = (N // TILE, K // TILE, ns)
    if tuple(states.shape) != want:
        raise HxFormatError(f"{name}: states shape {tuple(states.shape)}, expected {want} (tiles row-major, steps)")
    words_per_stream(cc.V, cc.kS)
    st = states.cpu().reshape(-1, ns)
    return check_and_pack_split_rings(
        name, st, cc.L, cc.pm.kS_c, cc.pm.f_bits, lambda i: f"tile (row, col) {divmod(i, K // TILE)}",
    )


def split_streams_to_states(words: np.ndarray, cc, N: int, K: int, name: str, *, device=None) -> torch.Tensor:
    W = words_per_stream(cc.V, cc.kS)
    w = np.asarray(words, np.uint32).reshape(-1, W)
    return split_rings_to_states(w, cc.L, cc.pm.kS_c, cc.pm.f_bits, 256 // cc.V, name, device=device).reshape(
        N // TILE, K // TILE, 256 // cc.V
    )


def check_and_pack_split_rows(name: str, states: torch.Tensor, cc, R: int, d: int) -> np.ndarray:
    if tuple(states.shape) != (R, d // cc.V):
        raise HxFormatError(f"{name}: states shape {tuple(states.shape)}, expected {(R, d // cc.V)}")
    nf, r = pieces(d)
    ns = 256 // cc.V
    st = states.cpu()
    out = []
    if nf:
        W_c, W_f = split_ring_words(ns, cc.pm.kS_c, cc.pm.f_bits)
        full = st[:, :nf * ns].reshape(R * nf, ns)
        out.append(
            check_and_pack_split_rings(
                name, full, cc.L, cc.pm.kS_c, cc.pm.f_bits, lambda i: f"row {i // nf} piece {i % nf}",
            ).reshape(R, nf * (W_c + W_f))
        )
    if r:
        out.append(
            check_and_pack_split_rings(
                name, st[:, nf * ns:].contiguous(), cc.L, cc.pm.kS_c, cc.pm.f_bits,
                lambda i: f"row {i} tail ring ({r} values)",
            )
        )
    return np.ascontiguousarray(np.concatenate(out, axis=1))


def split_rows_to_states(words: np.ndarray, cc, R: int, d: int, name: str) -> torch.Tensor:
    nf, r = pieces(d)
    ns, W = 256 // cc.V, words_per_stream(cc.V, cc.kS)
    w = np.asarray(words, np.uint32).reshape(R, row_words(d, cc.V, cc.kS))
    if r:
        check_packedrow_pad_bits(w, d, cc, what=name)
    out = []
    if nf:
        out.append(
            split_rings_to_states(w[:, :nf * W].reshape(R * nf, W), cc.L, cc.pm.kS_c, cc.pm.f_bits, ns, name)
            .reshape(R, nf * ns)
        )
    if r:
        out.append(split_rings_to_states(w[:, nf * W:], cc.L, cc.pm.kS_c, cc.pm.f_bits, r // cc.V, name))
    return torch.cat(out, 1)


def check_and_pack_input_major_streams(name: str, states: torch.Tensor, cc, N: int, K: int) -> np.ndarray:
    """Validate tile states and pack little-endian words in FITQ 2.0 input-major order."""
    nr, nc, ns = N // TILE, K // TILE, 256 // cc.V
    want = (nr, nc, ns)
    if tuple(states.shape) != want:
        raise HxFormatError(f"{name}: states shape {tuple(states.shape)}, expected {want} (tiles row-major, steps)")
    W = words_per_stream(cc.V, cc.kS)
    pm = cc.pm
    states = states.cpu()
    step = max(1, _CHUNK_TILES // nc)
    out = np.empty((nc, nr, W), dtype="<u4") if step < nr else None
    try:
        for first in range(0, nr, step):
            end = min(first + step, nr)
            strip = states[first:end].reshape(-1, ns)

            def where(i):
                return f"tile (row, col) {(first + i // nc, i % nc)}"

            if pm.is_split:
                words = check_and_pack_split_rings(name, strip, cc.L, pm.kS_c, pm.f_bits, where)
            else:
                words = check_and_pack_rings(name, _states_int64(strip, name), cc.L, cc.kS, where)
            tiles = words.reshape(end - first, nc, W).transpose(1, 0, 2)
            if out is None:
                return np.ascontiguousarray(tiles, dtype="<u4")
            out[:, first:end] = tiles
    except HxFormatError:
        # The whole-matrix path gives malformed input the same error precedence
        # and tile/ring diagnostics as before, even across strip boundaries.
        del out, strip
        if pm.is_split:
            check_and_pack_split_streams(name, states, cc, N, K)
        else:
            check_and_pack_streams(name, states, cc.L, cc.kS, cc.V, N, K)
        raise
    return out


def transpose_tile_words_to_input_major(words: np.ndarray, N: int, K: int, W: int) -> np.ndarray:
    """Transpose packed 16x16 tile words from row-major ``[N/16, K/16, W]`` to FITQ 2.0 input-major ``[K/16, N/16, W]``."""
    return np.ascontiguousarray(np.asarray(words, dtype=np.uint32).reshape(N // TILE, K // TILE, W).transpose(1, 0, 2))


def transpose_tile_words_from_input_major(words: np.ndarray, N: int, K: int, W: int) -> np.ndarray:
    """Transpose packed 16x16 tile words from FITQ 2.0 input-major ``[K/16, N/16, W]`` back to row-major ``[N/16, K/16, W]``."""
    return np.ascontiguousarray(np.asarray(words, dtype=np.uint32).reshape(K // TILE, N // TILE, W).transpose(1, 0, 2))


def untile(vals: torch.Tensor) -> torch.Tensor:
    """[N/16, K/16, nsteps, V] -> [N, K]."""
    R, C = vals.shape[:2]
    return vals.reshape(R, C, TILE, TILE).permute(0, 2, 1, 3).reshape(R * TILE, C * TILE)


def dequant_packed(q: torch.Tensor, centre: float, unit: float, s_row: torch.Tensor) -> torch.Tensor:
    """W~ fp32 [N, K] from u8 values q [N, K] (int64) and fp32/fp16 row scales."""
    s = s_row.float()[:, None]
    c32 = torch.tensor(centre, dtype=torch.float32)
    u32 = torch.tensor(unit, dtype=torch.float32)
    return ((q.float() - c32) * u32) * s


def dequant_u8(u8: torch.Tensor, scale: torch.Tensor, centre: int = 128) -> torch.Tensor:
    """fp32(scale) * fp32(u - centre) (plain8 and int8row tables)."""
    if u8.dtype == torch.uint8 and type(centre) is int and 0 <= centre <= 255:
        # Byte values and their differences from a byte-sized centre are exact in FP32.
        centred = u8.float().sub_(centre)
    else:
        centred = (u8.long() - centre).float()
    return scale.float()[:, None] * centred


def rht_from_signs(n: int, block: int, neg: torch.Tensor | None, device) -> RHT:
    """An fitq.format.hadamard.RHT with stored sign bits (neg None: block 1, all +1 = identity)."""
    r = RHT.__new__(RHT)
    r.n, r.b = n, block
    r.signs = (torch.ones(n) if neg is None else 1.0 - 2.0 * neg.float()).to(device=device, dtype=torch.float32)
    r._signs_cache = {}
    return r


# ------------------------------------------------------------------------------------------------ sizes
def _sign_bytes(n: int) -> int:
    return 4 * (-(-n // 32))


def entry_code_params(
    e: dict,
    snapshot: str = "2.0",
    *,
    version: int | None = None,
) -> tuple[Any, int, int, int, float]:
    """Resolve ``(cc, L, kS, V, centre)`` for a FITQ 2.0 ``packed`` or ``packedrow`` entry."""
    from fitq.format.codes import is_legacy_10_code, read_code_set
    code = e.get("code")
    if is_legacy_10_code(code):
        raise HxFormatError(
            f"FITQ 1.0 code {code!r} is forbidden in FITQ 2.0 (use fq0p5..fq6; FITQ 1.0 is archived separately)"
        )
    try:
        c_snap = read_code_set(code, snapshot, V=e.get("V"), centre=e.get("centre"))
    except ValueError as err:
        raise HxFormatError(str(err)) from None
    cc = code_choice(code, snapshot=c_snap)
    L = int(e["L"]) if "L" in e else int(cc.L)
    kS = int(e["kS"]) if "kS" in e else int(cc.kS)
    V = int(e["V"]) if "V" in e else int(cc.V)
    centre = float(e["centre"]) if "centre" in e else float(cc.centre)
    return cc, L, kS, V, centre


def _strip_v2_entry(e: dict) -> dict:
    """Strip redundant code constants and mandatory ``s_row_dtype`` when emitting FITQ 2.0 manifest entries."""
    return {k: v for k, v in e.items() if k not in V2_STRIP_RECORD_KEYS}


def part_sizes(e: dict, *, version: int = FORMAT_VERSION_20, snapshot: str = "2.0") -> dict:
    """{part name: byte count} of a FITQ 2.0 tensor entry by the format rules."""
    kind, shape = e["kind"], e["shape"]
    if kind in MATRIX_KINDS:
        N, K = shape
        d = {"s_row": 4 * N}
        if kind == "packed":
            _, _, kS, V, _ = entry_code_params(e, snapshot=snapshot, version=FORMAT_VERSION_20)
            d["streams"] = (N // TILE) * (K // TILE) * 4 * words_per_stream(V, kS)
        else:
            d["u8"] = N * K
        if e["rot_out"] > 1:
            d["out_signs"] = _sign_bytes(N)
        return d
    if kind in TABLE_KINDS:
        R, dd = shape
        if kind in PACKED_ROW_KINDS:
            _, _, kS, V, _ = entry_code_params(e, snapshot=snapshot, version=FORMAT_VERSION_20)
            return {"scale": 2 * R, "streams": 4 * R * row_words(dd, V, kS)}
        return {"scale": 2 * R, "u8": R * dd}
    if kind == "exact":
        if e["dtype"] not in DTYPE_ITEMSIZE:
            raise HxFormatError(f"unknown exact dtype {e['dtype']!r}; known: {sorted(DTYPE_ITEMSIZE)}")
        if math.prod(shape) == 0:
            raise HxFormatError(f"exact shape {shape}: a tensor with zero elements cannot be stored")
        return {"data": math.prod(shape) * DTYPE_ITEMSIZE[e["dtype"]]}
    if kind == "signs":
        return {"bits": _sign_bytes(e["n"])}
    raise HxFormatError(f"unknown or retired FITQ 2.0 tensor kind {kind!r}; known: {sorted(KIND_KEYS_V2)}")


def record_fields(rec) -> tuple[str, dict]:
    """(name, the size-relevant header fields) of a record, from the record alone."""
    if isinstance(rec, PackedTensor):
        return rec.name, dict(
            kind="packed", shape=list(rec.shape), code=str(rec.code["code"]),
            V=int(rec.code["V"]), kS=int(rec.code["kS"]), rot_out=int(rec.rot_out),
        )
    if isinstance(rec, Plain8Tensor):
        return rec.name, dict(kind="plain8", shape=list(rec.shape), rot_out=int(rec.rot_out))
    if isinstance(rec, TableRowsTensor):
        f: dict[str, Any] = dict(kind=rec.kind, shape=list(rec.shape))
        if rec.kind in PACKED_ROW_KINDS:
            f.update(code=str(rec.code["code"]), V=int(rec.code["V"]), kS=int(rec.code["kS"]))
        return rec.name, f
    if isinstance(rec, ExactTensor):
        dnames = _dtype_names()
        if rec.tensor.dtype not in dnames:
            raise HxFormatError(f"{rec.name}: dtype {rec.tensor.dtype} has no safetensors name")
        return rec.name, dict(kind="exact", shape=list(rec.tensor.shape), dtype=rec.dtype or dnames[rec.tensor.dtype])
    if isinstance(rec, SignVector):
        return rec.key, dict(kind="signs", shape=[rec.neg.numel()], n=rec.neg.numel())
    raise HxFormatError(f"not a FITQ 2.0 record of fitq.format.records: {type(rec).__name__}")


def expected_size(path_or_header) -> int:
    """Exact canonical ASCII JSON byte length of a FITQ 2.0 ``fitq_manifest.json``."""
    hdr = path_or_header if isinstance(path_or_header, dict) else header(path_or_header)[1]
    ver = int(hdr.get("version", 0))
    if ver != FORMAT_VERSION_20:
        raise HxFormatError(
            f"unsupported container version {ver} (expected {FORMAT_VERSION_20}; FITQ 1.0 is archived separately)"
        )
    return len(canonical_json(hdr).encode("ascii"))


def expected_shard_sizes(path_or_header) -> list[int]:
    """Minimum valid 16 KiB-aligned per-shard safetensors byte sizes from the format rules."""
    hdr = path_or_header if isinstance(path_or_header, dict) else header(path_or_header)[1]
    shards = (hdr.get("meta") or {}).get("shards")
    if not isinstance(shards, list) or not shards:
        return []
    ver = int(hdr.get("version", 0))
    if ver != FORMAT_VERSION_20:
        raise HxFormatError(f"unsupported container version {ver} (expected {FORMAT_VERSION_20})")
    snap = str((hdr.get("meta") or {}).get("snapshot", "2.0"))
    per_shard_payload = [0] * len(shards)
    for n in sorted(hdr["tensors"]):
        e = hdr["tensors"][n]
        si = e.get("shard")
        if not _int(si) or si < 0 or si >= len(shards):
            raise HxFormatError(f"tensor {n!r}: invalid shard index {si!r} for {len(shards)} shard(s)")
        ps = part_sizes(e, version=ver, snapshot=snap)
        for pn in sorted(ps):
            _, _, _, st_nb, _ = safetensors_part_spec(n, e, pn, snapshot=snap)
            per_shard_payload[si] += int(st_nb)
    out: list[int] = []
    for si, sm in enumerate(shards):
        doff = int(sm["data_offset"]) if isinstance(sm, dict) and _int(sm.get("data_offset")) else ALIGN_V2
        min_end = doff + per_shard_payload[si]
        out.append(((min_end + SHARD_ALIGN_V2 - 1) // SHARD_ALIGN_V2) * SHARD_ALIGN_V2)
    return out


def classify_shard_group(name: str, entry: dict) -> str:
    """Deterministic storage group for sharded FITQ 2.0 checkpoints (native/core/experts/mtp/vision/tables)."""
    role = str(entry.get("role") or "")
    if role == "vision" or name.startswith("VISION.") or str(entry.get("sign_in") or "").startswith("VISION."):
        return "vision"
    if role in ("table", "table_const"):
        return "tables"
    if (
        role in ("mtp", "mtp_fc", "mtp_experts")
        or name.startswith(("mtp.", "MTP."))
        or ".mtp." in name
        or str(entry.get("sign_in") or "").startswith("MTP.")
    ):
        return "mtp"
    if role == "experts":
        return "experts"
    if entry.get("kind") == "signs" and (".experts." in name or ".in.experts" in name):
        return "experts"
    if entry.get("kind") == "exact" or role in ("embedding", "embed", "norm", "norms", "router", "gate", "lm_head_norm"):
        return "native"
    return "core"


def check_shards_meta(
    meta: dict,
    tensors: dict,
    what: str,
    *,
    required_features: list[str] | None = None,
    version: int | None = None,
) -> list[dict]:
    """Validate FITQ 2.0 safetensors shard metadata (``meta.shards`` + per-tensor ``shard`` indices)."""
    ver = int(version) if version is not None else FORMAT_VERSION_20
    if ver != FORMAT_VERSION_20:
        raise HxFormatError(
            f"{what}: unsupported container version {ver} (expected {FORMAT_VERSION_20}; FITQ 1.0 is archived separately)"
        )
    if required_features is None:
        check_required_features(meta, what, version=ver)
    if "shards" not in meta:
        raise HxFormatError(f"{what}: FITQ 2.0 manifest requires non-empty meta.shards")
    shards = meta["shards"]
    if not isinstance(shards, list) or not shards:
        raise HxFormatError(f"{what}: meta.shards must be a non-empty list")
    seen_files: set[str] = set()
    out: list[dict] = []
    for idx, s in enumerate(shards):
        if not isinstance(s, dict):
            raise HxFormatError(f"{what}: meta.shards[{idx}] must be an object")
        extra_k = set(s) - {"file", "bytes", "data_offset", "sha256", "group"}
        if extra_k:
            raise HxFormatError(f"{what}: meta.shards[{idx}] has unknown key(s) {sorted(extra_k)}")
        fn = s.get("file")
        nb = s.get("bytes")
        doff = s.get("data_offset")
        sha = s.get("sha256")
        grp = s.get("group")
        if (
            not isinstance(fn, str)
            or not re.fullmatch(r"[A-Za-z0-9_.\-]+", fn)
            or fn in (".", "..")
            or not fn.endswith(SAFETENSORS_EXT)
        ):
            raise HxFormatError(
                f"{what}: meta.shards[{idx}].file {fn!r} must be a plain filename ending in {SAFETENSORS_EXT!r}"
            )
        if fn in seen_files:
            raise HxFormatError(f"{what}: duplicate shard filename {fn!r} in meta.shards")
        seen_files.add(fn)
        if not _int(nb) or nb <= 0 or (nb % SHARD_ALIGN_V2) != 0:
            raise HxFormatError(
                f"{what}: meta.shards[{idx}].bytes must be a positive multiple of {SHARD_ALIGN_V2}, got {nb!r}"
            )
        if not _int(doff) or doff <= 0 or (doff % ALIGN_V2) != 0 or doff >= nb:
            raise HxFormatError(
                f"{what}: meta.shards[{idx}].data_offset must be a {ALIGN_V2}-aligned int in (0, bytes), got {doff!r}"
            )
        if not isinstance(sha, str) or not _HEX64_RE.match(sha):
            raise HxFormatError(
                f"{what}: meta.shards[{idx}].sha256 must be 64 lowercase hex digits, got {sha!r}"
            )
        if grp is not None and not (isinstance(grp, str) and grp):
            raise HxFormatError(f"{what}: meta.shards[{idx}].group must be a non-empty string when present")
        out.append(s)
    n_shards = len(out)
    counts = [0] * n_shards
    for n, e in tensors.items():
        if not isinstance(e, dict):
            continue
        si = e.get("shard")
        if not _int(si) or si < 0 or si >= n_shards:
            raise HxFormatError(f"{what}: tensor {n!r} must declare int 'shard' in 0..{n_shards - 1}, got {si!r}")
        counts[si] += 1
    empty = [i for i, c in enumerate(counts) if c == 0]
    if empty:
        raise HxFormatError(f"{what}: empty shard(s) with zero assigned tensors: {empty}")
    return out


def read_header_text(path) -> tuple[int, dict, bytes]:
    """Read FITQ 2.0 ``fitq_manifest.json`` (refuses legacy ``.fitq`` binary files)."""
    p = resolve_weights_path(path)
    if is_v2_manifest_path(p):
        return read_manifest_text(p)
    raise HxFormatError(
        f"{p}: expected FITQ 2.0 {MANIFEST_NAME} + .safetensors (legacy FITQ 1.0 .fitq binaries are archived separately)"
    )


def header(path) -> tuple[int, dict]:
    """(manifest_len, manifest_dict) of a FITQ 2.0 model folder or ``fitq_manifest.json``."""
    H, hdr, _ = read_header_text(path)
    return H, hdr


# ------------------------------------------------------------------------------------------------ writer
def _as_bytes(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu().contiguous()
    return t.reshape(-1).view(torch.uint8).numpy() if t.numel() else np.zeros(0, np.uint8)


def _check_scale(
    name: str,
    what: str,
    s: torch.Tensor,
    n: int,
    *,
    allow_fp32: bool = False,
    require_fp32: bool = False,
):
    want_dtypes = (torch.float32,) if require_fp32 else ((torch.float16, torch.float32) if allow_fp32 else (torch.float16,))
    if s.dtype not in want_dtypes:
        want_str = "fp32" if require_fp32 else ("fp16 or fp32" if allow_fp32 else "fp16")
        raise HxFormatError(f"{name}: {what} must be {want_str}, got {s.dtype}")
    if tuple(s.shape) != (n,):
        raise HxFormatError(f"{name}: {what} shape {tuple(s.shape)}, expected ({n},)")
    bad = ~torch.isfinite(s) | (s == 0)
    if s.dtype == torch.float32:
        bad = bad | (s.abs() < FP32_NORMAL_MIN)
    if bool(bad.any()):
        i = int(bad.nonzero()[0, 0])
        raise HxFormatError(
            f"{name}: {what}[{i}] = {float(s[i])}: scales must be finite, non-zero normal values ({int(bad.sum())} bad of {n})"
        )


def _check_matrix_rot(name: str, rec, N: int, K: int):
    if not (_pow2(rec.rot_in) and K % rec.rot_in == 0):
        raise HxFormatError(f"{name}: rot_in {rec.rot_in} is not a power of two dividing K = {K}")
    if not (_pow2(rec.rot_out) and N % rec.rot_out == 0):
        raise HxFormatError(f"{name}: rot_out {rec.rot_out} is not a power of two dividing N = {N}")
    if (rec.sign_in is None) != (rec.rot_in == 1):
        raise HxFormatError(f"{name}: sign_in {rec.sign_in!r} with rot_in {rec.rot_in} (signs iff rot_in > 1)")
    if (rec.out_neg is None) != (rec.rot_out == 1):
        raise HxFormatError(
            f"{name}: out_neg {'missing' if rec.out_neg is None else 'given'} with rot_out "
            f"{rec.rot_out} (output signs iff rot_out > 1)"
        )
    if rec.out_neg is not None and (rec.out_neg.dtype != torch.bool or tuple(rec.out_neg.shape) != (N,)):
        raise HxFormatError(f"{name}: out_neg must be bool [{N}], got {rec.out_neg.dtype} {tuple(rec.out_neg.shape)}")


def _check_shape16(name: str, shape) -> tuple[int, int]:
    if len(shape) != 2 or any(int(x) <= 0 or int(x) % TILE for x in shape):
        raise HxFormatError(f"{name}: shape {tuple(shape)}: a packed / plain 8-bit matrix needs N, K multiples of 16")
    return int(shape[0]), int(shape[1])


def _code_fields(name: str, cd: dict):
    """(CodeChoice, header code keys) of a record's code dict (CodeChoice.describe())."""
    cc = record_choice(cd)
    for k in ("unit", "centre", "L", "kS", "V"):
        if cd.get(k) != getattr(cc, k):
            raise HxFormatError(
                f"{name}: code field {k} = {cd.get(k)!r} differs from {cc.name} effort "
                f"{cc.effort} (keep {cc.keep})'s {getattr(cc, k)!r}"
            )
    return cc, dict(
        code=cc.name, effort=cc.effort, unit=stored_unit(cc), centre=float(cc.centre),
        L=int(cc.L), kS=int(cc.kS), V=int(cc.V),
    )


def _u32_bytes(w: np.ndarray) -> np.ndarray:
    return w.reshape(-1).astype("<u4").view(np.uint8)


def _check_refs(entries: dict) -> None:
    for name, e in entries.items():
        if e["kind"] not in MATRIX_KINDS or e["sign_in"] is None:
            continue
        s = entries.get(e["sign_in"])
        if s is None or s["kind"] != "signs":
            raise HxFormatError(f"{name}: sign_in {e['sign_in']!r} is not a stored sign vector")
        if s["n"] != e["shape"][1] or s["block"] != e["rot_in"]:
            raise HxFormatError(
                f"{name}: sign_in {e['sign_in']!r} has n {s['n']} block {s['block']}, the "
                f"tensor needs n = K = {e['shape'][1]}, block = rot_in = {e['rot_in']}"
            )


def _close_checks(entries: dict, meta, what: str, names: Names) -> None:
    """Every check of a checkpoint's records and meta before its manifest is laid out."""
    if not isinstance(meta, dict):
        raise HxFormatError("meta must be a dict")
    clash = [k for k in dict.fromkeys(WRITER_META_KEYS_10 + ("sizes",) + READER_META_KEYS) if k in meta]
    if clash:
        raise HxFormatError(f"meta keys {clash} are written by the writer / reader, not the converter")
    if not entries:
        raise HxFormatError("no tensors added")
    if Names.of_meta(meta) != names:
        raise HxFormatError(
            f"meta.names {meta.get('names')!r} differs from the names the records were written with ({names.meta()!r})"
        )
    _check_refs(entries)
    check_block_float(entries, meta, what)
    _check_snapshot(entries, meta, what)
    check_ragged_experts(meta, entries, what, names)
    check_partial(meta, entries, what)
    check_source_files(meta, what)


def check_block_float(entries: dict, meta: dict, what: str) -> None:
    """The rules of block-scaled exact records (``fitq.format.block_float.check``)."""
    from fitq.format.block_float import check
    check(entries, meta, what)


def check_required_features(meta: dict, what: str, *, version: int = FORMAT_VERSION_20) -> list[str]:
    """Validate meta.required_features and meta.optional_extensions and refuse unknown features."""
    if "optional_extensions" in meta and not isinstance(meta["optional_extensions"], dict):
        raise HxFormatError(f"{what}: meta.optional_extensions must be a JSON object when present")
    if "required_features" not in meta:
        return []
    rf = meta["required_features"]
    if not (isinstance(rf, list) and all(isinstance(x, str) and x for x in rf) and rf == sorted(set(rf))):
        raise HxFormatError(f"{what}: meta.required_features must be a sorted list of distinct non-empty strings, got {rf!r}")
    unknown = [x for x in rf if x not in KNOWN_REQUIRED_FEATURES_V2]
    if unknown:
        raise HxFormatError(
            f"{what}: unsupported required_features {unknown} for FITQ 2.0 (supports {sorted(KNOWN_REQUIRED_FEATURES_V2)})"
        )
    return rf


RAGGED_FEATURE = "ragged_expert_intermediate"
RAGGED_BLOCK = 128


def expert_records(tensors: dict, names: "Names") -> dict[str, dict[int, dict[str, str]]]:
    """``{layer key: {expert: {projection: record name}}}`` of the routed-expert matrices. The layer key is that of
    the ragged summary: ``"<l>"`` for a decoder layer, ``"mtp.<i>"`` for a drafting layer."""
    out: dict[str, dict[int, dict[str, str]]] = {}
    for name, e in tensors.items():
        if not isinstance(e, dict) or e.get("kind") not in MATRIX_KINDS:
            continue
        m = names.expert_re.match(name)
        g = m or names.mtp_expert_re.match(name)
        if g is None:
            continue
        key = f"{'' if m else 'mtp.'}{int(g.group(1))}"
        out.setdefault(key, {}).setdefault(int(g.group(2)), {})[names.canon_expert_proj(g.group(3))] = name
    return out


def _matrix_shape(tensors: dict, name: str) -> tuple[int, int]:
    shape = tensors[name].get("shape")
    if not (isinstance(shape, (list, tuple)) and len(shape) == 2 and all(_int(x) and x > 0 for x in shape)):
        raise HxFormatError(f"{name}: shape {shape!r} is not [N, K] with N, K positive")
    return int(shape[0]), int(shape[1])


def _ragged_summary(meta: dict, what: str) -> dict:
    """The ``layers`` of a well-formed ``meta.ragged_expert_intermediate``; ``{}`` when neither the feature nor the
    summary is there."""
    F, B = RAGGED_FEATURE, RAGGED_BLOCK
    flagged = F in (meta.get("required_features") or [])
    if flagged != (F in meta):
        raise HxFormatError(
            f"{what}: meta.required_features lists {F!r} but meta.{F} is missing" if flagged
            else f"{what}: meta.{F} is present but meta.required_features does not list {F!r}"
        )
    if not flagged:
        return {}
    s = meta[F]
    if not (isinstance(s, dict) and set(s) == {"align_blocks", "block", "layers"}):
        raise HxFormatError(f"{what}: meta.{F} must be an object with exactly align_blocks, block and layers")
    for k, v in (("block", B), ("align_blocks", 1)):
        if not (_int(s[k]) and s[k] == v):
            raise HxFormatError(f"{what}: meta.{F}.{k} must be {v}, got {s[k]!r}")
    if meta.get("a8_block_size", B) not in (B, None):
        raise HxFormatError(f"{what}: meta.{F} needs meta.a8_block_size {B} (or null), got {meta['a8_block_size']!r}")
    if not (isinstance(s["layers"], dict) and s["layers"]):
        raise HxFormatError(f"{what}: meta.{F}.layers must be a non-empty object")
    for key, lay in s["layers"].items():
        w = f"{what}: meta.{F}.layers[{key!r}]"
        if not re.fullmatch(r"(?:mtp\.)?(?:0|[1-9]\d*)", key):
            raise HxFormatError(f"{w}: the key must be '<l>' or 'mtp.<i>' in decimal without padding")
        if not (isinstance(lay, dict) and set(lay) == {"blocks", "full_blocks"} and isinstance(lay["blocks"], list)):
            raise HxFormatError(f"{w}: must be an object with exactly blocks (a list) and full_blocks")
        full = lay["full_blocks"]
        if not (_int(full) and full >= 1):
            raise HxFormatError(f"{w}: full_blocks must be an integer >= 1, got {full!r}")
        for e, n in enumerate(lay["blocks"]):
            if not (_int(n) and 1 <= n <= full):
                raise HxFormatError(f"{w}: blocks[{e}] = {n!r} is not an integer in 1..{full} (full_blocks)")
        if all(n == full for n in lay["blocks"]):
            raise HxFormatError(f"{w}: no expert is narrower than full_blocks {full}; the layer must not be listed")
    return s["layers"]


def check_ragged_experts(
    meta: dict, tensors: dict, what: str, names: "Names | None" = None, *, config_width: int | None = None,
) -> dict:
    """Validate ``meta.ragged_expert_intermediate`` against the routed-expert records (FORMAT.md 1.4) and return
    its ``layers`` (``{}`` without the feature).

    ``config_width``: the routed-expert width of the model config, when the caller knows it. Every listed layer's
    ``full_blocks`` and every expert of an unlisted layer must then agree with it. Without it nothing in the
    manifest tells the full width of an unlisted layer.
    """
    F, B = RAGGED_FEATURE, RAGGED_BLOCK
    listed = _ragged_summary(meta, what)
    recs = expert_records(tensors, Names.of_meta(meta) if names is None else names)
    for key, lay in listed.items():
        ex, blocks = recs.get(key, {}), lay["blocks"]
        if sorted(ex) != list(range(len(blocks))):
            raise HxFormatError(
                f"{what}: meta.{F}.layers[{key!r}]: blocks has {len(blocks)} entries, the layer's records hold "
                f"{len(ex)} experts; need one entry per expert 0..E-1"
            )
        if config_width not in (None, B * lay["full_blocks"]):
            raise HxFormatError(
                f"{what}: meta.{F}.layers[{key!r}]: full_blocks {lay['full_blocks']} is {B * lay['full_blocks']} "
                f"neurons, the model config has {config_width}"
            )
    for key, ex in recs.items():
        where = f"{what}: layer {key}"
        blocks = listed[key]["blocks"] if key in listed else None
        width = {e: _matrix_shape(tensors, pr["down"])[1] for e, pr in sorted(ex.items()) if "down" in pr}
        if blocks is None:
            lo, hi = min(width.values(), default=0), max(width.values(), default=0)
            if lo != hi and (listed or all(v % B == 0 for v in width.values())):
                raise HxFormatError(
                    f"{where}: its experts have between {lo} and {hi} intermediate neurons, which needs the {F} "
                    f"feature and an entry for the layer in meta.{F}"
                )
            if config_width is not None and width and (lo, hi) != (config_width, config_width):
                raise HxFormatError(
                    f"{where}: its experts have {lo if lo != config_width else hi} intermediate neurons, the model "
                    f"config has {config_width}, but meta.{F} does not list the layer"
                )
        else:
            for e, n in enumerate(blocks):
                _check_listed_expert(tensors, ex[e], width.get(e), B * n, f"{where} expert {e}")
        if not listed and config_width is None:
            continue
        halves = set()   # rows per neuron of the fused records: 2 (gate, up) or 1 (ungated), the same in a layer
        for e, w in width.items():
            for p in sorted(set(ex[e]) - {"down"}):
                rows = _matrix_shape(tensors, ex[e][p])[0]
                h = 2 if p == "gate_up" and rows == 2 * w else 1
                if p == "gate_up":
                    halves.add(h)
                if rows != h * w or len(halves) > 1:
                    raise HxFormatError(
                        f"{where} expert {e}: {ex[e][p]} has {rows} rows for {w} neurons (one row per neuron, or "
                        f"two in every fused gate_up of the layer)"
                    )
    return listed


def _check_listed_expert(tensors: dict, pr: dict, width: int | None, want: int, where: str) -> None:
    """One expert of a listed layer: ``want`` columns of ``down`` and 128-wide rotations on the intermediate side.
    (That ``down``'s sign record has its width and block is checked for every matrix.)"""
    if width is None or len(pr) < 2:
        raise HxFormatError(f"{where}: needs a down record and a gate_up, gate or up record")
    if width != want:
        raise HxFormatError(f"{where}: {pr['down']} has {width} columns, meta.{RAGGED_FEATURE} says {want}")
    for p, name in sorted(pr.items()):
        side = "rot_in" if p == "down" else "rot_out"
        if tensors[name].get(side) != RAGGED_BLOCK:
            raise HxFormatError(f"{where}: {name} needs {side} {RAGGED_BLOCK}, has {tensors[name].get(side)!r}")


def _check_snapshot(entries: dict, meta: dict, what: str) -> None:
    """Validate FITQ 2.0 meta.snapshot, code set, required_features, FP32 linear scales, and table rules."""
    from fitq.format.codes import is_code_20, is_legacy_10_code
    snap = meta.get("snapshot")
    if snap not in WRITE_SNAPSHOTS:
        raise HxFormatError(
            f"{what}: meta.snapshot {snap!r}: this writer supports FITQ 2.0 only ({WRITE_SNAPSHOTS}); "
            f"FITQ 1.0 is archived separately"
        )
    check_required_features(meta, what, version=FORMAT_VERSION_20)
    if "stats" in meta:
        raise HxFormatError(
            f"{what}: meta.stats is forbidden in a FITQ 2.0 manifest: write it to the {STATS_NAME} sidecar "
            f"(write_stats_sidecar) and list it in meta.source_files"
        )
    retired = sorted({e["kind"] for e in entries.values() if e["kind"] in RETIRED_10})
    if retired:
        raise HxFormatError(
            f"{what}: kinds {retired} are retired in FITQ 2.0 (use packed/plain8/int8row/packedrow/exact/signs)"
        )
    bad_d = sorted(n for n, e in entries.items() if e["kind"] == "packedrow" and e["shape"][1] % 32 != 0)
    if bad_d:
        raise HxFormatError(f"{what}: packedrow tensor(s) {bad_d[:5]} have row width d not divisible by 32")
    bad_v16 = sorted(
        n for n, e in entries.items()
        if e["kind"] == "packedrow" and int(e.get("V", 0)) == 16 and e["shape"][1] % 64 != 0
    )
    if bad_v16:
        raise HxFormatError(f"{what}: V=16 packedrow tensor(s) {bad_v16[:5]} require row width d divisible by 64")
    codes10 = sorted({e["code"] for e in entries.values() if is_legacy_10_code(e.get("code"))})
    if codes10:
        raise HxFormatError(
            f"{what}: FITQ 1.0 codes {codes10} cannot be written in FITQ 2.0 (use fq0p5..fq6; FITQ 1.0 is archived separately)"
        )
    bad_codes = sorted({
        e["code"] for e in entries.values()
        if e["kind"] in ("packed", "packedrow") and not is_code_20(e.get("code"))
    })
    if bad_codes:
        raise HxFormatError(f"{what}: unsupported FITQ 2.0 code(s) {bad_codes} (use fq0p5..fq6)")
    fp16_lin = sorted(
        n for n, e in entries.items()
        if e["kind"] in MATRIX_KINDS and e.get("s_row_dtype") != "fp32"
    )
    if fp16_lin:
        raise HxFormatError(
            f"{what}: FITQ 2.0 requires FP32 linear s_row on all packed/plain8 matrices ({fp16_lin[:3]})"
        )


def _logical_v2_record(entry: dict) -> dict:
    """Return a layout-invariant, float-free logical tensor record for container v2 ``weights_sha256``."""
    out: dict[str, Any] = {}
    for k, v in entry.items():
        if k in ("parts", "shard"):
            continue
        if k == "unit" and isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            if not math.isfinite(fv):
                raise HxFormatError(f"logical_weights_sha256: non-finite unit {v!r}")
            try:
                out[k] = struct.pack(">f", fv).hex()
            except OverflowError:
                raise HxFormatError(f"logical_weights_sha256: unit {v!r} overflows IEEE-754 binary32") from None
        else:
            out[k] = v
    return out


def logical_weights_sha256(tensor_sha256: dict, tensors: dict) -> str:
    """Layout-invariant, float-free weights digest for FITQ 2.0."""
    logical = {n: _logical_v2_record(e) for n, e in tensors.items()}
    return hashlib.sha256(
        canonical_json({"tensor_sha256": tensor_sha256, "tensors": logical}).encode("ascii")
    ).hexdigest()


def header_weights_sha256(hdr: dict, text: bytes) -> str:
    """Canonical layout-invariant weights_sha256 for FITQ 2.0 manifests."""
    ver = int(hdr.get("version", 0))
    if ver != FORMAT_VERSION_20:
        raise HxFormatError(f"unsupported container version {ver} (expected {FORMAT_VERSION_20})")
    return logical_weights_sha256(hdr["meta"]["tensor_sha256"], hdr["tensors"])


def header10_text(meta: dict, tensors: dict, *, version: int = FORMAT_VERSION_20) -> bytes:
    """Canonical ASCII JSON bytes of a FITQ 2.0 ``fitq_manifest.json`` with ``weights_sha256`` and ``signature``."""
    ver = int(version)
    if ver != FORMAT_VERSION_20:
        raise HxFormatError(f"unsupported container version {ver} (FITQ 2.0 requires version {FORMAT_VERSION_20})")
    m = dict(meta)
    for k in ("sizes", "stats", "weights_sha256", "signature"):
        if k in m:
            why = "not allowed in a FITQ 2.0 manifest" if k in ("sizes", "stats") else "the writer computes it"
            raise HxFormatError(f"v{ver} manifest: meta.{k} given to the writer ({why})")
    m["weights_sha256"] = logical_weights_sha256(m["tensor_sha256"], tensors)
    m["signature"] = "0" * 64
    top_obj: dict[str, Any] = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION_20,
        "tile_order": TILE_ORDER_V2,
        "meta": m,
        "tensors": tensors,
    }
    text = canonical_json(top_obj).encode("ascii")
    if text.count(SIG_PATTERN) != 1:
        raise HxFormatError(
            f"v{ver} manifest: the bytes {SIG_PATTERN.decode()} occur {text.count(SIG_PATTERN)} times in the "
            f"manifest text (a meta / record value holds them); the writer refuses"
        )
    i = text.index(SIG_PATTERN) + len(SIG_PATTERN)
    sig = hashlib.sha256(text).hexdigest().encode("ascii")
    return text[:i] + sig + text[i + 64:]


# ------------------------------------------------------------------------------------------- stored-byte header spans
_WS = b" \t\n\r"


def _skip_ws(t: bytes, i: int) -> int:
    while i < len(t) and t[i] in _WS:
        i += 1
    return i


def _value_end(t: bytes, i: int) -> int:
    """End (exclusive) of the JSON value starting at t[i] over stored bytes."""
    c = t[i:i + 1]
    if c == b'"':
        j = i + 1
        while True:
            ch = t[j:j + 1]
            if not ch:
                raise HxFormatError("manifest: unterminated string")
            if ch == b"\\":
                j += 2
            elif ch == b'"':
                return j + 1
            else:
                j += 1
    if c in (b"{", b"["):
        depth, j = 0, i
        while j < len(t):
            ch = t[j:j + 1]
            if ch == b'"':
                j = _value_end(t, j)
                continue
            if ch in (b"{", b"["):
                depth += 1
            elif ch in (b"}", b"]"):
                depth -= 1
                if depth == 0:
                    return j + 1
            j += 1
        raise HxFormatError("manifest: unterminated object / array")
    j = i
    while j < len(t) and t[j:j + 1] not in (b",", b"}", b"]") and t[j] not in _WS:
        j += 1
    return j


def _members(t: bytes, i: int) -> dict:
    """{key: (value start, value end)} of the JSON object starting at t[i]."""
    if t[i:i + 1] != b"{":
        raise HxFormatError("manifest: object expected")
    out, j = {}, _skip_ws(t, i + 1)
    if t[j:j + 1] == b"}":
        return out
    while True:
        kend = _value_end(t, j)
        key = json.loads(t[j:kend])
        j = _skip_ws(t, kend)
        if t[j:j + 1] != b":":
            raise HxFormatError("manifest: ':' expected")
        j = _skip_ws(t, j + 1)
        vend = _value_end(t, j)
        out[key] = (j, vend)
        j = _skip_ws(t, vend)
        if t[j:j + 1] == b",":
            j = _skip_ws(t, j + 1)
            continue
        if t[j:j + 1] == b"}":
            return out
        raise HxFormatError("manifest: ',' or '}' expected")


def stored_spans(text: bytes) -> tuple[dict, dict]:
    """(top-level member spans, meta member spans) of a manifest's stored JSON text."""
    top = _members(text, _skip_ws(text, 0))
    if "meta" not in top:
        raise HxFormatError("manifest: no meta")
    return top, _members(text, top["meta"][0])


def stored_signature10(text: bytes) -> tuple[str, str]:
    """(stored, computed) signature of a manifest's stored bytes."""
    _, mm = stored_spans(text)
    if "signature" not in mm:
        raise HxFormatError("meta has no 'signature'")
    a, b = mm["signature"]
    val = text[a:b]
    if not re.fullmatch(rb'"[0-9a-f]{64}"', val):
        raise HxFormatError("meta.signature: not a string of 64 lowercase hex digits")
    return val[1:-1].decode(), hashlib.sha256(text[:a + 1] + b"0" * 64 + text[b - 1:]).hexdigest()


def weights_sha256_of(path) -> str:
    """Layout-invariant weights_sha256 of a FITQ 2.0 model folder or manifest."""
    _, hdr, text = read_header_text(path)
    return header_weights_sha256(hdr, text)


def write_stats_sidecar(folder, stats, *, extra: dict | None = None) -> dict:
    """Write the FITQ 2.0 stats sidecar STATS_NAME (canonical JSON of {"stats": stats}) into `folder`."""
    from fitq.convert.runtime.atomic import atomic_write_bytes

    p = Path(folder) / STATS_NAME
    payload = {"stats": stats}
    if extra:
        payload.update(extra)
    atomic_write_bytes(p, canonical_json(payload).encode("ascii"))
    return _file_entry(p)


def stats_of(path) -> dict:
    """Read the converter's per-record stats from the verified STATS_NAME sidecar beside fitq_manifest.json."""
    p = resolve_weights_path(path)
    meta = header(p)[1]["meta"]
    ent = (meta.get("source_files") or {}).get(STATS_NAME)
    side = p.parent / STATS_NAME
    if ent is None or not side.is_file():
        raise HxFormatError(
            f"{p}: no {STATS_NAME} sidecar listed in meta.source_files and present beside {MANIFEST_NAME}"
        )
    if _file_entry(side) != ent:
        raise HxFormatError(f"{side}: differs from the manifest's record of {STATS_NAME} (bytes / sha256)")
    return json.loads(side.read_bytes())["stats"]


def _refuse_constant(c):
    raise HxFormatError(f"manifest holds the non-finite number {c}")


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_partial(meta: dict, tensors: dict, what: str) -> None:
    """Validate required ``meta.partial``: None (complete model) or {'layers': [...]} (optionally 'ends': true)."""
    if "partial" not in meta:
        raise HxFormatError(
            f"{what}: meta has no 'partial' (None for a complete model, {{'layers': [...]}} for a layer set)"
        )
    p = meta["partial"]
    if p is None:
        return
    if not (isinstance(p, dict) and set(p) in ({"layers"}, {"layers", "ends"}) and isinstance(p["layers"], list)
            and p["layers"] and all(_int(l) and l >= 0 for l in p["layers"])
            and p["layers"] == sorted(set(p["layers"])) and p.get("ends", True) is True):
        raise HxFormatError(
            f"{what}: meta partial {p!r} must be None or {{'layers': [sorted distinct layers >= 0]}} (+ 'ends': true)"
        )
    keep = set(p["layers"])
    ends = p.get("ends", False)
    bad = sorted(
        n for n, e in tensors.items()
        if e["layer"] not in keep and not (ends and (e["layer"] == -1 or e.get("role") in ("table", "table_const")))
    )
    if bad:
        raise HxFormatError(
            f"{what}: layer-set file for layers {p['layers']} holds {len(bad)} tensor(s) outside them, first {bad[:3]}"
        )


FitqFormatError = HxFormatError

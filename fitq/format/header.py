# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ container header, layout, bit-packing, validation, and sidecar metadata helpers."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

from fitq.format import blockfp
from fitq.format.hadamard import RHT, unrotate_weight
from fitq.format.records import (
    ExactTensor,
    MXFP8Tensor,
    NVFP4Tensor,
    PackedTensor,
    Plain6Tensor,
    Plain8Tensor,
    SignVector,
)
from fitq.format.tables import (
    PACKED_ROW_KINDS,
    TABLE_KINDS,
    TableRowsTensor,
    pack_u6,
    packed_row_kind,
    packed_row_qvalues,
    pieces,
    row_words,
    unpack_u6,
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


FORMAT_MAGIC = b"FITQ"


FORMAT_NAME = "FITQ"


FORMAT_VERSION = 1


FORMAT_VERSION_20 = 2


READ_VERSIONS = (FORMAT_VERSION,)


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


def container_version_for_snapshot(snapshot: str | None) -> int:
    """Return container binary/JSON version: 2 for FITQ 2.x snapshots, 1 for frozen FITQ 1.0 / legacy."""
    return FORMAT_VERSION_20 if (isinstance(snapshot, str) and snapshot.startswith("2.")) else FORMAT_VERSION


ALIGN = 64


PREFIX_BYTES = 16


TILE = 16


ROW_CHUNK = 8192             # rows per unrotation block of a large matrix (= the converter's head_chunk)


ROW_CHUNK_ABOVE = 1 << 26    # matrices with more elements than this are unrotated in row blocks


WRITER_META_KEYS = ("signature", "sizes", "tensor_sha256")            # legacy (0.1 / 0.2) form


WRITER_META_KEYS_10 = ("signature", "tensor_sha256", "weights_sha256")   # 1.0 form (SPEC §4.2.1)


READER_META_KEYS = ("file_bytes",)   # added by the reader to HxFile.meta, never stored


WRITE_SNAPSHOTS = ("0.2", "1.0", "2.0-dev", "2.0")     # meta.snapshot values a writer records (absent = 0.1)


KNOWN_REQUIRED_FEATURES = frozenset({"fp32_scales", "sharded"})


KNOWN_REQUIRED_FEATURES_V2 = frozenset()


OPTIONAL_MATRIX_KEYS = ("s_row_dtype",)


OPTIONAL_COMMON_KEYS = ("shard",)


PLAN_SIDECAR_FORMAT = "fitq-plan-sidecar/1"


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


STATS_NAME = "fitq_stats.json"       # 1.0: the converter's meta.stats as a sidecar beside model.fitq


SIG_PATTERN = b'"signature":"'       # 1.0 writer rule: occurs exactly once in the header text (meta's key)


# A converted model is a folder: the weights file WEIGHTS_NAME plus the model's own standard files
# beside it (tokenizer, chat template, generation / model config), copied byte-exact from the source checkpoint; the
# header lists every file the converter put there in meta.source_files = {name: {'bytes': n, 'sha256': hex}} and a
# reader verifies the listed files (the folder may hold other files; readers ignore unlisted ones). The
# converter copies every one of SOURCE_FILES present in the model directory and requires SOURCE_REQUIRED. LICENSE
# is copied like the others whenever the source has it (the converter logs a line when a model has none).
WEIGHTS_NAME = "model" + FILE_EXT


SOURCE_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                "tokenizer.model", "spiece.model", "tekken.json", "tiktoken.model",
                "chat_template.jinja", "chat_template.json", "added_tokens.json",
                "special_tokens_map.json", "vocab.json", "merges.txt",
                "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json", "LICENSE")


SOURCE_REQUIRED = ("config.json",)
SOURCE_TOKENIZER_ANY = ("tokenizer.json", "tokenizer.model", "spiece.model", "tekken.json", "tiktoken.model", "vocab.json")


def is_v2_manifest_path(path: Path | str) -> bool:
    """True when ``path`` names a FITQ 2.0 ``fitq_manifest.json`` file."""
    p = Path(path)
    return p.name == MANIFEST_NAME or p.suffix == ".json"


def resolve_weights_path(path) -> Path:
    """Resolve a FITQ 2.0 folder/manifest/shard or a FITQ 1.0 ``.fitq`` file/folder.

    - Directories:
      - ``fitq_manifest.json`` present (and no ``*.fitq``) -> returns ``p / "fitq_manifest.json"``;
      - both ``fitq_manifest.json`` and ``*.fitq`` present -> raises ``HxFormatError`` (ambiguous folder);
      - exactly 1 ``*.fitq`` file -> returns that file (supports ``model.fitq`` and branded names);
      - 2 or more ``*.fitq`` files -> raises ``HxFormatError`` (ambiguous FITQ folder);
      - 0 files -> returns ``Path(path) / WEIGHTS_NAME`` so callers raise their standard missing-file error.
    - ``*.safetensors`` files beside ``fitq_manifest.json`` -> returns the sibling ``fitq_manifest.json``.
    - Other file paths (``.fitq``, ``fitq_manifest.json``) -> returned unchanged.
    """
    p = Path(path)
    if not p.is_dir():
        if p.suffix == SAFETENSORS_EXT and (p.parent / MANIFEST_NAME).is_file():
            return p.parent / MANIFEST_NAME
        return p
    manifest = p / MANIFEST_NAME
    found = sorted(c for c in p.iterdir() if c.is_file() and c.name.endswith(FILE_EXT))
    if manifest.is_file() and found:
        names = [MANIFEST_NAME] + [c.name for c in found]
        raise HxFormatError(f"{p}: ambiguous FITQ folder: mixed v1 and v2 files ({names})")
    if manifest.is_file():
        return manifest
    if len(found) == 1:
        return found[0]
    if len(found) >= 2:
        names = [c.name for c in found]
        raise HxFormatError(f"{p}: ambiguous FITQ folder: multiple .fitq files ({names})")
    return p / WEIGHTS_NAME


def _file_entry(p: Path) -> dict:
    b = p.read_bytes()
    return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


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
        raise HxFormatError(f"{what}: meta.source_files must map plain non-weights file names to {{bytes (integer), "
                            f"sha256 (lowercase hex)}}")
    if folder is None:
        return
    for n, e in sf.items():
        p = folder / n
        if not p.is_file():
            raise HxFormatError(f"{what}: source file {n} is missing beside the weights file (a model is a folder)")
        if _file_entry(p) != e:
            raise HxFormatError(f"{what}: source file {n} differs from the header's record (bytes / sha256)")


DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2,
    "U32": 4, "I32": 4, "U64": 8, "I64": 8, "F16": 2,
    "BF16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1,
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


KIND_KEYS = {
    "packed": ("L", "V", "centre", "code", "effort", "kS", "rot_in", "rot_out", "sign_in", "unit"),
    "plain8": ("rot_in", "rot_out", "sign_in"),
    "plain6": ("rot_in", "rot_out", "sign_in"),
    "int8row": (),
    "int6row": (),
    "packed4row": ("L", "V", "centre", "code", "effort", "kS", "unit"),
    "packedrow": ("L", "V", "centre", "code", "effort", "kS", "unit"),
    "exact": ("dtype",),
    "signs": ("block", "n"),
    "nvfp4": ("tensor_scale",),
    "mxfp8": ("elem",),
}


KIND_KEYS_V2 = {
    "packed": ("code", "effort", "rot_in", "rot_out", "sign_in", "tile_order", "unit"),
    "plain8": ("rot_in", "rot_out", "sign_in"),
    "int8row": (),
    "packedrow": ("code", "effort", "unit"),
    "exact": ("dtype",),
    "signs": ("block", "n"),
}


COMMON_KEYS = ("kind", "layer", "parts", "role", "shape")


MATRIX_KINDS = ("packed", "plain8", "plain6")   # matrices in the rotated basis (rot_in, rot_out, sign_in, s_row)


BLOCK_KINDS = blockfp.KINDS   # matrices kept as released (nvfp4, mxfp8): original basis, no rotation, no row scale


KINDS_02 = ("plain6", "packedrow") + BLOCK_KINDS   # kinds legal only in a meta.snapshot 0.2 / 1.0 file


RETIRED_10 = ("plain6", "int6row", "packed4row", "nvfp4", "mxfp8")   # kinds retired in FITQ 1.0 (refused by 1.0 writer & reader)


_KEY_LAYER_RE = re.compile(r"^L(\d+)\.")


class Names:
    """A file's record names (SPEC §4.2.3, amendment 0.1.1): the decoder-layer prefix (`layers`, the text before
    '<l>.'), the routed experts' module inside a layer (`experts`), the embedding and the output-layer record names.
    NAMES_01 = the 0.1 names (Qwen3.5 / Qwen3.8 / GLM-5.3 Flash); a file of another model carries its names in
    meta.names (written only when they differ from NAMES_01, so such files are byte for byte 0.1's)."""

    KEYS = ("embedding", "experts", "head", "layers")

    def __init__(self, layers: str, experts: str, embedding: str, head: str):
        if not all(isinstance(x, str) and x for x in (layers, experts, embedding, head)):
            raise HxFormatError(f"names: layers / experts / embedding / head must be non-empty strings, got "
                                f"{(layers, experts, embedding, head)!r}")
        self.layers, self.experts, self.embedding, self.head = layers, experts, embedding, head
        p, x = re.escape(layers), re.escape(experts)
        self.layer_re = re.compile("^" + p + r"(\d+)\.")
        self.lin_re = re.compile("^" + p + r"(\d+)\.(.+)\.weight$")
        self.expert_re = re.compile("^" + p + r"(\d+)\." + x + r"\.(\d+)\.(gate_up|up|down)$")
        self.mtp_expert_re = re.compile(r"^mtp\.layers\.(\d+)\." + x + r"\.(\d+)\.(gate_up|up|down)$")
        self.short_expert_re = re.compile(x + r"\.(\d+)\.(gate_up|up|down)")

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.KEYS}

    def __eq__(self, other) -> bool:
        return isinstance(other, Names) and self.as_dict() == other.as_dict()

    def __repr__(self) -> str:
        return f"Names({self.as_dict()})"

    def layer_of(self, name: str) -> int:
        """l for a name '<layers><l>.…', else -1 (the record's `layer` field)"""
        m = self.layer_re.match(name)
        return int(m.group(1)) if m else -1

    def meta(self, *, legacy: bool = False) -> dict | None:
        """the file's meta.names: always explicit all four keys in FITQ 1.0 (SPEC §4.2.3);
        only omitted when legacy=True and equal to NAMES_01."""
        if legacy and self == NAMES_01:
            return None
        return self.as_dict()

    @classmethod
    def of(cls, d: dict) -> "Names":
        if not isinstance(d, dict) or sorted(d) != list(cls.KEYS):
            raise HxFormatError(f"meta.names must be an object with exactly the keys {list(cls.KEYS)}, got {d!r}")
        return cls(**d)

    @classmethod
    def of_meta(cls, meta) -> "Names":
        """the names of a file's meta (SPEC §4.2.3).
        In FITQ 1.0 / 2.0-dev (meta.snapshot in ('1.0', '2.0-dev')), meta.names is REQUIRED and always explicit.
        For legacy pre-1.0 headers (snapshot absent / '0.1' / '0.2'), absent meta.names falls back to NAMES_01."""
        if isinstance(meta, dict) and (
            meta.get("snapshot") == "1.0"
            or (isinstance(meta.get("snapshot"), str) and meta["snapshot"].startswith("2."))
        ):
            if meta.get("names") is None:
                raise HxFormatError(
                    f"meta.names: missing (FITQ {meta.get('snapshot')} requires explicit meta.names with no implicit default; SPEC §4.2.3)"
                )
            return cls.of(meta["names"])
        if not isinstance(meta, dict) or meta.get("names") is None:
            return NAMES_01
        return cls.of(meta["names"])


NAMES_01 = Names("model.language_model.layers.", "mlp.experts", "model.language_model.embed_tokens.weight",
                 "lm_head.weight")


class HxFormatError(ValueError):
    """Any violation of the file format (writer or reader): always a hard error."""


def canonical_json(obj) -> str:
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except ValueError as e:
        raise HxFormatError(f"header is not canonical JSON (NaN / inf are not allowed): {e}") from None


def _align(x: int) -> int:
    return -(-x // ALIGN) * ALIGN


def _padded_header_len(n: int) -> int:
    """H for a JSON text of n bytes: the smallest H >= n with 16 + H a multiple of 64."""
    return _align(PREFIX_BYTES + n) - PREFIX_BYTES


def _pow2(b) -> bool:
    return isinstance(b, int) and not isinstance(b, bool) and b > 0 and b & (b - 1) == 0


def _layer_of_key(key: str) -> int:
    m = _KEY_LAYER_RE.match(key)
    return int(m.group(1)) if m else -1


def _check_little_endian():
    if sys.byteorder != "little":
        raise HxFormatError("the HX writer / reader runs on little-endian hosts only")


_CHOICES: dict = {}


def code_choice(code: str, effort: str | None = None, snapshot: str | None = None):
    """fitq.format.codes.CodeChoice(code, effort) (cached). The reader uses effort None (the code TYPE: value function,
    centre, L, kS, V do not depend on the effort; SPEC Q5 (a); built at its spec's default row, no effort table) and the
    file's snapshot (meta.snapshot: 0.2 codes only from 0.2 files); the writer checks a record against the record's own
    setting (record_choice)."""
    from fitq.format.codes import SNAPSHOT, CodeChoice, code_info, code_name, load_spec
    snap = snapshot or SNAPSHOT
    code = code_name(code, snap)   # either spelling is read; the choice carries the registered (new) name
    try:
        code_info(code, snap)   # 0.2 codes outside 0.2, removed (test-only ones unless switched on), unknown: refused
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
    """fitq.format.codes.choice_of_record(cd) (cached): a recorded code dict's CodeChoice, from its `setting` (or effort_std)
    block, else its label's spec meaning; never from the label through today's effort table"""
    from fitq.format.codes import SNAPSHOT, choice_of_record, code_info, code_name, read_code_set
    raw_code = cd.get("code")
    snap = snapshot or (read_code_set(raw_code, SNAPSHOT, V=cd.get("V"), centre=cd.get("centre"))
                        if isinstance(raw_code, str) else SNAPSHOT)
    code, effort = code_name(raw_code, snap), cd.get("effort")
    try:
        code_info(code, snap)
    except ValueError as e:
        raise HxFormatError(str(e)) from None
    if not isinstance(effort, str):
        raise HxFormatError(f"code {code}: effort {effort!r} must be a string")
    key = ("record", code, effort, snap,
           json.dumps([cd.get("setting"), cd.get("effort_std")], sort_keys=True))
    if key not in _CHOICES:
        try:
            _CHOICES[key] = choice_of_record(dict(code=code, effort=effort, setting=cd.get("setting"),
                                                  effort_std=cd.get("effort_std"), V=cd.get("V"),
                                                  centre=cd.get("centre")), snap)
        except (ValueError, KeyError, TypeError) as e:
            raise HxFormatError(f"code {code} effort {effort!r}: {e}") from None
    return _CHOICES[key]


def stored_unit(cc) -> float:
    """The unit as stored in the file: fp32(unit) (the decoder's value)."""
    return float(np.float32(cc.unit))


def check_stored_unit(name: str, unit) -> None:
    """SPEC Q5 (a): the stored unit is finite and > 0; for pm codes exactly an fp32 value (any effort's unit is
    accepted; decoding uses the stored unit)."""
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
    """state_t = the L-bit window of the circular stream ending at bit (t + 1) kS (newest bits low) for symbols
    sym [..., nsteps] (int64, kS bits each, symbol t at stream bits [t kS, (t + 1) kS))."""
    n = sym.shape[-1]
    if n * kS < L:
        raise HxFormatError(f"stream of {n * kS} bits is shorter than the state length L {L}")
    st = sym.clone()
    for j in range(1, -(-L // kS)):
        st |= torch.roll(sym, j, dims=-1) << (j * kS)
    return st & ((1 << L) - 1)


def symbols_to_words(sym: torch.Tensor, kS: int) -> np.ndarray:
    """sym int64 [T, nsteps] (values < 2^kS) -> uint32 [T, words] (MSB-first stream bits). Word w holds stream bits
    [32 w, 32 w + 32); symbol t (bits [t kS, (t + 1) kS)) adds sym_t shifted by 32 (w + 1) - (t + 1) kS, the bits
    outside the word cut off (word-wise shifts). A ring of
    n kS bits that is not a word multiple (a packedrow tail, SPEC §5.9) takes ceil(n kS / 32) words, the pad bits
    after it zero."""
    T, n = sym.shape
    W = -(-n * kS // 32)
    sT = np.ascontiguousarray(sym.numpy().T)   # [nsteps, T]
    out = np.empty((W, T), np.int64)
    for w in range(W):
        acc = np.zeros(T, np.int64)
        for t in range(32 * w // kS, min(n, (32 * w + 31) // kS + 1)):
            sh = 32 * (w + 1) - (t + 1) * kS
            acc |= (sT[t] << sh) if sh >= 0 else (sT[t] >> -sh)
        out[w] = acc
    return np.ascontiguousarray((out & 0xFFFFFFFF).astype(np.uint32).T)


def words_to_symbols(words: torch.Tensor, kS: int, n: int | None = None) -> torch.Tensor:
    """words int64 [T, W] (uint32 values) -> symbols int64 [T, n] (n = W * 32 / kS: whole words; a padded ring's n:
    its pad bits must be zero, else HxFormatError)."""
    T, W = words.shape
    dev = words.device
    n = W * 32 // kS if n is None else n
    bits = ((words.unsqueeze(-1) >> torch.arange(31, -1, -1, dtype=torch.int64, device=dev)) & 1).reshape(T, W * 32)
    if W * 32 != n * kS:
        if -(-n * kS // 32) != W:
            raise HxFormatError(f"a ring of {n} steps x {kS} bits is not held in {W} words")
        bad = bits[:, n * kS:].any(1)
        if bool(bad.any()):
            raise HxFormatError(f"ring {int(bad.nonzero()[0, 0])}: non-zero pad bits after the ring's {n * kS} bits "
                                f"(SPEC §5.9)")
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


_CHUNK_TILES = 4096


def _states_int64(states: torch.Tensor, name: str) -> torch.Tensor:
    if states.dtype == torch.int32:
        return states.long() & 0xFFFFFFFF
    if states.dtype == torch.int64:
        return states
    raise HxFormatError(f"{name}: states must be int32 (uint32 windows) or int64, got {states.dtype}")


def check_and_pack_rings(name: str, st: torch.Tensor, L: int, kS: int, where) -> np.ndarray:
    """st int64 [B, n] = B tail-biting rings of n steps. Checks every state (an L-bit value, the L-bit window of the
    ring's stream ending at bit (t + 1) kS) and packs: uint32 [B, ceil(n kS / 32)] (a ring that is not a word
    multiple, a packedrow tail, ends in zero pad bits). where(i) names ring i in errors."""
    B, n = st.shape
    out = np.empty((B, -(-n * kS // 32)), np.uint32)
    mS = (1 << kS) - 1
    mH = (1 << max(L - kS, 0)) - 1
    for a in range(0, B, _CHUNK_TILES):
        s = st[a:a + _CHUNK_TILES]
        sym = s & mS
        # fast test: every state an L-bit value and state_t >> kS = the low L - kS bits of state_{t-1}
        # (circular); with n kS >= L that holds exactly when every state is its stream window. Any failure runs the
        # full checks below, which name the ring and step
        if L >= 63 or n * kS < L or bool(((s >> L) != 0).any()) \
                or bool(((s >> kS) != (torch.roll(s, 1, dims=1) & mH)).any()):
            rng = (s < 0) | (s >= (1 << L))
            if bool(rng.any()):
                i, t = rng.nonzero()[0].tolist()
                raise HxFormatError(f"{name}: {where(a + i)} step {t}: state {int(s[i, t])} is not an L = {L} bit "
                                    f"value")
            bad = states_from_symbols(sym, kS, L) != s
            if bool(bad.any()):
                i, t = bad.nonzero()[0].tolist()
                raise HxFormatError(f"{name}: {where(a + i)}: not tail-biting: state of step {t} is not the L = {L} "
                                    f"bit window of the stream ending at bit {(t + 1) * kS}")
        out[a:a + _CHUNK_TILES] = symbols_to_words(sym, kS)
    return out


def rings_to_states(words: torch.Tensor, L: int, kS: int, n: int | None = None) -> torch.Tensor:
    """words int64 [B, W] (uint32 values; each row one ring) -> states int64 [B, n] (n = 32 W / kS: whole words; a
    padded ring's n: words_to_symbols checks its pad bits)."""
    n = words.shape[1] * 32 // kS if n is None else n
    out = torch.empty(words.shape[0], n, dtype=torch.int64, device=words.device)
    for a in range(0, words.shape[0], _CHUNK_TILES):
        out[a:a + _CHUNK_TILES] = states_from_symbols(words_to_symbols(words[a:a + _CHUNK_TILES], kS, n), kS, L)
    return out


def check_and_pack_streams(name: str, states: torch.Tensor, L: int, kS: int, V: int, N: int, K: int) -> np.ndarray:
    """Packed matrix: checks that every tile's state sequence is tail-biting and every state is the L-bit window of
    the stream ending at bit (t + 1) kS (hard error naming the tensor and tile), then packs: uint32 [ntiles, words]."""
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
    """packed4row / packedrow: states [R, d / V] -> uint32 [R, row_words(d, V, kS)] (pieces of 256 values, then the
    tail ring; each its own tail-biting stream; hard error naming the row and piece)."""
    if tuple(states.shape) != (R, d // V):
        raise HxFormatError(f"{name}: states shape {tuple(states.shape)}, expected {(R, d // V)}")
    nf, r = pieces(d)
    ns = 256 // V
    st = _states_int64(states.cpu(), name)
    out = []
    if nf:
        full = st[:, :nf * ns].reshape(R * nf, ns)
        out.append(check_and_pack_rings(name, full, L, kS, lambda i: f"row {i // nf} piece {i % nf}")
                   .reshape(R, nf * ns * kS // 32))
    if r:
        out.append(check_and_pack_rings(name, st[:, nf * ns:].contiguous(), L, kS,
                                        lambda i: f"row {i} tail ring ({r} values)"))
    return np.concatenate(out, 1)


def rows_to_states(words: np.ndarray, L: int, kS: int, V: int, R: int, d: int) -> torch.Tensor:
    """packed4row / packedrow: u32 words [R * row_words(d, V, kS)] -> states int64 [R, d / V] (a packedrow tail's
    non-zero pad bits: HxFormatError)."""
    nf, r = pieces(d)
    ns, W = 256 // V, words_per_stream(V, kS)
    w = torch.from_numpy(np.asarray(words, np.uint32).astype(np.int64)).reshape(R, row_words(d, V, kS))
    out = []
    if nf:
        out.append(rings_to_states(w[:, :nf * W].reshape(R * nf, W), L, kS).reshape(R, nf * ns))
    if r:
        out.append(rings_to_states(w[:, nf * W:].contiguous(), L, kS, r // V))
    return torch.cat(out, 1)


# ------------------------------------------------------------------------------------------------ split-trellis streams
def split_ring_words(n_steps: int, kS_c: int, f_bits: int) -> tuple[int, int]:
    """(W_c, W_f) word counts for a split-trellis ring of n_steps steps (n_values = 4 * n_steps, multiple of 16)."""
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
    # Expand 4 nibbles (bits 0..15) into 4 byte lanes (bytes 0..3)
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
        return np.ascontiguousarray(g[:, :, 0] | (g[:, :, 1] << np.uint32(2))
                                    | (g[:, :, 2] << np.uint32(4)) | (g[:, :, 3] << np.uint32(6)))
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
            out[:, 3 * ng + 0] = h[:, 0] | (h[:, 1] << np.uint32(3))   # top 2 bits of each byte are 0 (pad)
            out[:, 3 * ng + 1] = h[:, 2] | (h[:, 3] << np.uint32(3))
        return np.ascontiguousarray(out)
    raise HxFormatError(f"{name}: unsupported f_bits {f_bits}")


def unpack_fine_words(wf: np.ndarray, n_steps: int, f_bits: int, name: str) -> np.ndarray:
    """Planar fine uint32 [B, W_f] -> f_pack int64 [B, n_steps] (f0 | f1<<4 | f2<<8 | f3<<12)."""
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
                raise HxFormatError(f"{name}: non-zero fine pad bits in f_bits=1 half-group tail (SPEC §5.9)")
            for s in range(4):
                fw[:, 8 * ng + s] = (u >> np.uint32(s)) & np.uint32(0x01010101)
    elif f_bits == 2:
        fw = np.stack([(wf >> np.uint32(2 * s)) & np.uint32(0x03030303) for s in range(4)], axis=2).reshape(B, n_steps)
    elif f_bits == 4:
        fw = np.stack([wf & np.uint32(0x0F0F0F0F), (wf >> np.uint32(4)) & np.uint32(0x0F0F0F0F)],
                      axis=2).reshape(B, n_steps)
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
                raise HxFormatError(f"{name}: non-zero fine pad bits in f_bits=3 half-group tail (SPEC §5.9)")
            m7 = np.uint32(0x07070707)
            fw[:, 8 * ng + 0] = u0 & m7
            fw[:, 8 * ng + 1] = (u0 >> np.uint32(3)) & m7
            fw[:, 8 * ng + 2] = u1 & m7
            fw[:, 8 * ng + 3] = (u1 >> np.uint32(3)) & m7
    else:
        raise HxFormatError(f"{name}: unsupported f_bits {f_bits}")
    fp = ((fw & np.uint32(0xF))
          | ((fw >> np.uint32(4)) & np.uint32(0xF0))
          | ((fw >> np.uint32(8)) & np.uint32(0xF00))
          | ((fw >> np.uint32(12)) & np.uint32(0xF000)))
    return fp.astype(np.int64)


def check_and_pack_split_rings(name: str, st: torch.Tensor, L: int, kS_c: int, f_bits: int, where) -> np.ndarray:
    """st int64 [B, n_steps]: low 32 bits = L-bit tail-biting coarse states, bits 32..47 = 4-lane fine nibbles ->
    uint32 [B, W_c + W_f] (coarse words followed by planar fine words)."""
    if st.dtype != torch.int64:
        raise HxFormatError(f"{name}: split-trellis states must be int64, got {st.dtype}")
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
                raise HxFormatError(f"{name}: non-zero fine pad bits in f_bits=1 half-group tail (SPEC §5.9)")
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
                raise HxFormatError(f"{name}: non-zero fine pad bits in f_bits=3 half-group tail (SPEC §5.9)")
            m7 = 0x07070707
            fw[:, 8 * ng + 0] = u0 & m7
            fw[:, 8 * ng + 1] = (u0 >> 3) & m7
            fw[:, 8 * ng + 2] = u1 & m7
            fw[:, 8 * ng + 3] = (u1 >> 3) & m7
    else:
        raise HxFormatError(f"{name}: unsupported f_bits {f_bits}")
    return (fw & 0xF) | ((fw >> 4) & 0xF0) | ((fw >> 8) & 0xF00) | ((fw >> 12) & 0xF000)


def split_rings_to_states(words: np.ndarray, L: int, kS_c: int, f_bits: int, n_steps: int, name: str, *, device=None) -> torch.Tensor:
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
    return check_and_pack_split_rings(name, st, cc.L, cc.pm.kS_c, cc.pm.f_bits,
                                      lambda i: f"tile (row, col) {divmod(i, K // TILE)}")


def split_streams_to_states(words: np.ndarray, cc, N: int, K: int, name: str, *, device=None) -> torch.Tensor:
    W = words_per_stream(cc.V, cc.kS)
    w = np.asarray(words, np.uint32).reshape(-1, W)
    return split_rings_to_states(w, cc.L, cc.pm.kS_c, cc.pm.f_bits, 256 // cc.V, name, device=device).reshape(
        N // TILE, K // TILE, 256 // cc.V)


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
        out.append(check_and_pack_split_rings(name, full, cc.L, cc.pm.kS_c, cc.pm.f_bits,
                                              lambda i: f"row {i // nf} piece {i % nf}").reshape(R, nf * (W_c + W_f)))
    if r:
        out.append(check_and_pack_split_rings(name, st[:, nf * ns:].contiguous(), cc.L, cc.pm.kS_c, cc.pm.f_bits,
                                              lambda i: f"row {i} tail ring ({r} values)"))
    return np.ascontiguousarray(np.concatenate(out, axis=1))


def split_rows_to_states(words: np.ndarray, cc, R: int, d: int, name: str) -> torch.Tensor:
    nf, r = pieces(d)
    ns, W = 256 // cc.V, words_per_stream(cc.V, cc.kS)
    w = np.asarray(words, np.uint32).reshape(R, row_words(d, cc.V, cc.kS))
    out = []
    if nf:
        out.append(split_rings_to_states(w[:, :nf * W].reshape(R * nf, W), cc.L, cc.pm.kS_c, cc.pm.f_bits, ns,
                                         name).reshape(R, nf * ns))
    if r:
        out.append(split_rings_to_states(w[:, nf * W:], cc.L, cc.pm.kS_c, cc.pm.f_bits, r // cc.V, name))
    return torch.cat(out, 1)


def transpose_tile_words_to_input_major(words: np.ndarray, N: int, K: int, W: int) -> np.ndarray:
    """Transpose packed 16x16 tile words from row-major ``[N/16, K/16, W]`` to FITQ 2.0 input-major ``[K/16, N/16, W]``."""
    return np.ascontiguousarray(np.asarray(words, dtype=np.uint32).reshape(N // TILE, K // TILE, W).transpose(1, 0, 2))


def transpose_tile_words_from_input_major(words: np.ndarray, N: int, K: int, W: int) -> np.ndarray:
    """Transpose packed 16x16 tile words from FITQ 2.0 input-major ``[K/16, N/16, W]`` back to row-major ``[N/16, K/16, W]``."""
    return np.ascontiguousarray(np.asarray(words, dtype=np.uint32).reshape(K // TILE, N // TILE, W).transpose(1, 0, 2))


def untile(vals: torch.Tensor) -> torch.Tensor:
    """[N/16, K/16, nsteps, V] (step t, slot v = tile position 16 * row + col with t V + v) -> [N, K]."""
    R, C = vals.shape[:2]
    return vals.reshape(R, C, TILE, TILE).permute(0, 2, 1, 3).reshape(R * TILE, C * TILE)


def dequant_packed(q: torch.Tensor, centre: float, unit: float, s_row: torch.Tensor) -> torch.Tensor:
    """W~ fp32 [N, K] from u8 values q [N, K] (int64) and fp16 s_row [N] (the format's fp32 chain, SPEC §6.7)."""
    s = s_row.float()[:, None]
    c32 = torch.tensor(centre, dtype=torch.float32)
    u32 = torch.tensor(unit, dtype=torch.float32)
    return ((q.float() - c32) * u32) * s


def dequant_u8(u8: torch.Tensor, scale: torch.Tensor, centre: int = 128) -> torch.Tensor:
    """fp32(scale) * fp32(u - centre) (plain 8-bit rows, int8-row (centre 128) and int6-row (centre 32) tables)."""
    return scale.float()[:, None] * (u8.long() - centre).float()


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
    snapshot: str = "2.0-dev",
    *,
    version: int | None = None,
) -> tuple[Any, int, int, int, float]:
    """Resolve ``(cc, L, kS, V, centre)`` for a ``packed`` or ``packedrow`` entry (supporting compact v2 headers)."""
    from fitq.format.codes import is_code_02, read_code_set
    if version is not None and int(version) >= FORMAT_VERSION_20 and is_code_02(e.get("code")):
        raise HxFormatError(
            f"FITQ 1.0 code {e.get('code')!r} is forbidden in container version {int(version)} (use fq0p5..fq6)"
        )
    c_snap = read_code_set(e["code"], snapshot, V=e.get("V"), centre=e.get("centre"))
    cc = code_choice(e["code"], snapshot=c_snap)
    L = int(e["L"]) if "L" in e else int(cc.L)
    kS = int(e["kS"]) if "kS" in e else int(cc.kS)
    V = int(e["V"]) if "V" in e else int(cc.V)
    centre = float(e["centre"]) if "centre" in e else float(cc.centre)
    return cc, L, kS, V, centre


def hydrate_entry(e: dict, *, version: int = 1, snapshot: str = "1.0") -> dict:
    """Return a copy of tensor entry ``e`` with v2-omitted canonical fields restored for writer/reuse comparison."""
    out = dict(e)
    out.pop("parts", None)
    out.pop("shard", None)
    if version >= FORMAT_VERSION_20:
        kind = out.get("kind")
        if kind in ("packed", "plain8") and "s_row_dtype" not in out:
            out["s_row_dtype"] = "fp32"
        if kind in ("packed", "packedrow") and "code" in out:
            _, L, kS, V, centre = entry_code_params(out, snapshot=snapshot)
            out.setdefault("L", L)
            out.setdefault("kS", kS)
            out.setdefault("V", V)
            out.setdefault("centre", centre)
    return out


def _strip_v2_entry(e: dict) -> dict:
    """Strip redundant code constants and mandatory ``s_row_dtype`` when emitting container version >= 2."""
    return {k: v for k, v in e.items() if k not in V2_STRIP_RECORD_KEYS}


def part_sizes(e: dict, *, version: int = 1, snapshot: str = "1.0") -> dict:
    """{part name: byte count} of a tensor entry (header JSON fields) by the format rules."""
    kind, shape = e["kind"], e["shape"]
    if kind in MATRIX_KINDS:
        N, K = shape
        s_item = 4 if (version >= FORMAT_VERSION_20 or e.get("s_row_dtype") == "fp32") else 2
        d = {"s_row": s_item * N}
        if kind == "packed":
            if "V" in e and "kS" in e and version < FORMAT_VERSION_20:
                V, kS = int(e["V"]), int(e["kS"])
            else:
                _, _, kS, V, _ = entry_code_params(e, snapshot=snapshot, version=version)
            d["streams"] = (N // TILE) * (K // TILE) * 4 * words_per_stream(V, kS)
        elif kind == "plain8":
            d["u8"] = N * K
        else:
            d["u6"] = N * K // 16 * 12
        if e["rot_out"] > 1:
            d["out_signs"] = _sign_bytes(N)
        return d
    if kind in TABLE_KINDS:
        R, dd = shape
        if kind in PACKED_ROW_KINDS:
            if "V" in e and "kS" in e and version < FORMAT_VERSION_20:
                V, kS = int(e["V"]), int(e["kS"])
            else:
                _, _, kS, V, _ = entry_code_params(e, snapshot=snapshot, version=version)
            data = ("streams", 4 * R * row_words(dd, V, kS))
        else:
            data = {"int8row": ("u8", R * dd), "int6row": ("u6", R * dd // 16 * 12)}[kind]
        return {"scale": 2 * R, data[0]: data[1]}
    if kind == "exact":
        if e["dtype"] not in DTYPE_ITEMSIZE:
            raise HxFormatError(f"unknown exact dtype {e['dtype']!r}; known: {sorted(DTYPE_ITEMSIZE)}")
        if math.prod(shape) == 0:
            raise HxFormatError(f"exact shape {shape}: a tensor with zero elements cannot be stored")
        return {"data": math.prod(shape) * DTYPE_ITEMSIZE[e["dtype"]]}
    if kind == "signs":
        return {"bits": _sign_bytes(e["n"])}
    if kind in BLOCK_KINDS:
        N, K = shape
        if kind == "nvfp4":
            return {"fp4": N * K // 2, "scale": N * K // 16}
        return {"fp8": N * K, "scale": N * K // 32}
    raise HxFormatError(f"unknown tensor kind {kind!r}; known: {sorted(KIND_KEYS)}")


def _payload_end(sizes_by_name: dict) -> int:
    end = 0
    for name in sorted(sizes_by_name):
        for p in sorted(sizes_by_name[name]):
            end = _align(end) + sizes_by_name[name][p]
    return end


def record_fields(rec) -> tuple[str, dict]:
    """(name, the size-relevant header fields) of a record, from the record alone."""
    if isinstance(rec, PackedTensor):
        f = dict(kind="packed", shape=list(rec.shape), V=int(rec.code["V"]), kS=int(rec.code["kS"]),
                 rot_out=int(rec.rot_out))
        if rec.s_row.dtype == torch.float32:
            f["s_row_dtype"] = "fp32"
        return rec.name, f
    if isinstance(rec, Plain8Tensor):
        f = dict(kind="plain8", shape=list(rec.shape), rot_out=int(rec.rot_out))
        if rec.s_row.dtype == torch.float32:
            f["s_row_dtype"] = "fp32"
        return rec.name, f
    if isinstance(rec, Plain6Tensor):
        return rec.name, dict(kind="plain6", shape=list(rec.shape), rot_out=int(rec.rot_out))
    if isinstance(rec, TableRowsTensor):
        f = dict(kind=rec.kind, shape=list(rec.shape))
        if rec.kind in PACKED_ROW_KINDS:
            f.update(V=int(rec.code["V"]), kS=int(rec.code["kS"]))
        return rec.name, f
    if isinstance(rec, ExactTensor):
        dnames = _dtype_names()
        if rec.tensor.dtype not in dnames:
            raise HxFormatError(f"{rec.name}: dtype {rec.tensor.dtype} has no safetensors name")
        return rec.name, dict(kind="exact", shape=list(rec.tensor.shape), dtype=dnames[rec.tensor.dtype])
    if isinstance(rec, SignVector):
        return rec.key, dict(kind="signs", shape=[rec.neg.numel()], n=rec.neg.numel())
    if isinstance(rec, (NVFP4Tensor, MXFP8Tensor)):
        return rec.name, dict(kind="nvfp4" if isinstance(rec, NVFP4Tensor) else "mxfp8", shape=list(rec.shape))
    raise HxFormatError(f"not a record of fitq.format.records: {type(rec).__name__}")


def calc_size(records: list, header_len: int) -> int:
    """File size from the format rules: 16 + H + the payload laid out from the records' part sizes."""
    if (PREFIX_BYTES + header_len) % ALIGN:
        raise HxFormatError(f"header length {header_len}: 16 + H is not a multiple of {ALIGN}")
    sizes = {}
    for r in records:
        name, f = record_fields(r)
        sizes[name] = part_sizes(f)
    return PREFIX_BYTES + header_len + _payload_end(sizes)


def expected_size(path_or_header) -> int:
    """File size of the entry file from the format rules.

    - FITQ 1.0 (``.fitq``): ``16 + H + payload_end`` computed from kinds/shapes only.
    - FITQ 2.0 (``fitq_manifest.json``): exact canonical ASCII JSON byte length of the manifest.
    """
    if isinstance(path_or_header, dict):
        hdr = path_or_header
        ver = int(hdr.get("version", FORMAT_VERSION))
        if ver >= FORMAT_VERSION_20:
            return len(canonical_json(hdr).encode("ascii"))
        H = _padded_header_len(len(canonical_json(hdr).encode()))
    else:
        H, hdr = header(path_or_header)
        ver = int(hdr.get("version", FORMAT_VERSION))
        if ver >= FORMAT_VERSION_20:
            return len(canonical_json(hdr).encode("ascii"))
    snap = str((hdr.get("meta") or {}).get("snapshot", "0.1"))
    return PREFIX_BYTES + H + _payload_end({n: part_sizes(e, version=ver, snapshot=snap) for n, e in hdr["tensors"].items()})


def expected_shard_sizes(path_or_header) -> list[int]:
    """Minimum valid 16 KiB-aligned per-shard safetensors byte sizes from the format rules.

    Computes ``ceil_16k(shard['data_offset'] + sum(part_sizes))`` per shard rather than enforcing
    our writer's 3-bucket tensor ordering, so spec-compliant external FITQ 2.0 shards with a
    different tensor order (and small alignment pad tensors) are accepted while truncated shards
    are refused.
    """
    hdr = path_or_header if isinstance(path_or_header, dict) else header(path_or_header)[1]
    shards = (hdr.get("meta") or {}).get("shards")
    if not isinstance(shards, list) or not shards:
        return []
    ver = int(hdr.get("version", FORMAT_VERSION))
    snap = str((hdr.get("meta") or {}).get("snapshot", "2.0-dev"))
    if ver < FORMAT_VERSION_20:
        return []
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
    """Deterministic storage group for sharded FITQ 2.x checkpoints (enables native/core/expert/vision/table dedup)."""
    role = str(entry.get("role") or "")
    if role == "vision":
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
    snap = meta.get("snapshot", "0.1")
    ver = int(version) if version is not None else container_version_for_snapshot(snap)
    if ver < FORMAT_VERSION_20:
        has_shards = "shards" in meta
        bad_t = sorted(n for n, e in tensors.items() if isinstance(e, dict) and "shard" in e)
        if has_shards or bad_t:
            raise HxFormatError(f"{what}: sharded storage requires container version >= 2 (got version {ver}, snapshot {snap!r})")
        return []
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


def plan_shards(
    entries: dict,
    sizes: dict,
    *,
    stem: str = "model",
    shard_bytes: int,
    split_groups: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    """Deterministically pack tensors into raw shard files of target ``<= shard_bytes`` without ever splitting a tensor.

    Returns ``(shards_meta, tensor_to_shard_idx)`` where ``shards_meta[i] = {"file": ..., "bytes": ..., "group": ...}``.
    """
    if not _int(shard_bytes) or shard_bytes <= 0:
        raise HxFormatError(f"shard_bytes must be a positive int, got {shard_bytes!r}")
    clean_stem = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(stem or "model"))
    if not clean_stem or clean_stem in (".", ".."):
        clean_stem = "model"

    if split_groups:
        buckets: dict[str, list[str]] = {g: [] for g in SHARD_GROUP_ORDER}
        for name in sorted(entries):
            g = classify_shard_group(name, entries[name])
            buckets.setdefault(g, []).append(name)
        active_groups = [g for g in SHARD_GROUP_ORDER if buckets.get(g)]
        for g in sorted(buckets):
            if g not in active_groups and buckets[g]:
                active_groups.append(g)
    else:
        buckets = {"shard": sorted(entries)}
        active_groups = ["shard"]

    use_group_tag = split_groups and len(active_groups) > 1
    shards_meta: list[dict] = []
    tensor_shard: dict[str, int] = {}

    for grp in active_groups:
        # Pack in layer order (then name) so each layer's tensors stay together inside the same shard.
        ordered = sorted(buckets[grp], key=lambda n: (int(entries[n].get("layer", -1)), n))
        group_bins: list[list[str]] = []
        cur_bin: list[str] = []
        cur_bytes = 0
        for name in ordered:
            t_bytes = _payload_end({name: sizes[name]})
            next_bytes = _align(cur_bytes) + t_bytes if cur_bin else t_bytes
            if cur_bin and next_bytes > shard_bytes:
                group_bins.append(cur_bin)
                cur_bin = [name]
                cur_bytes = t_bytes
            else:
                cur_bin.append(name)
                cur_bytes = next_bytes
        if cur_bin:
            group_bins.append(cur_bin)

        for local_i, tnames in enumerate(group_bins, start=1):
            s_idx = len(shards_meta)
            for n in tnames:
                tensor_shard[n] = s_idx
            exact_b = _payload_end({n: sizes[n] for n in tnames})
            fname = (
                f"{clean_stem}-{grp}-{local_i:05d}{SHARD_EXT}"
                if use_group_tag
                else f"{clean_stem}-{local_i:05d}{SHARD_EXT}"
            )
            entry_s: dict[str, Any] = {"file": fname, "bytes": exact_b}
            if split_groups:
                entry_s["group"] = grp
            shards_meta.append(entry_s)

    return shards_meta, tensor_shard


def read_header_text(path) -> tuple[int, dict, bytes]:
    """Read header/manifest for either FITQ 1.0 (``.fitq``) or FITQ 2.0 (``fitq_manifest.json``)."""
    p = resolve_weights_path(path)
    if is_v2_manifest_path(p):
        return read_manifest_text(p)
    with open(p, "rb") as f:
        return _read_prefix_header_text(f, os.fstat(f.fileno()).st_size, str(p))


def header(path) -> tuple[int, dict]:
    """(H, header dict) of a file or FITQ model folder: prefix/manifest checks only (no payload read)."""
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
        raise HxFormatError(f"{name}: {what}[{i}] = {float(s[i])}: scales must be finite, non-zero normal values "
                            f"({int(bad.sum())} bad of {n})")


def _check_matrix_rot(name: str, rec, N: int, K: int):
    if not (_pow2(rec.rot_in) and K % rec.rot_in == 0):
        raise HxFormatError(f"{name}: rot_in {rec.rot_in} is not a power of two dividing K = {K}")
    if not (_pow2(rec.rot_out) and N % rec.rot_out == 0):
        raise HxFormatError(f"{name}: rot_out {rec.rot_out} is not a power of two dividing N = {N}")
    if (rec.sign_in is None) != (rec.rot_in == 1):
        raise HxFormatError(f"{name}: sign_in {rec.sign_in!r} with rot_in {rec.rot_in} (signs iff rot_in > 1)")
    if (rec.out_neg is None) != (rec.rot_out == 1):
        raise HxFormatError(f"{name}: out_neg {'missing' if rec.out_neg is None else 'given'} with rot_out "
                            f"{rec.rot_out} (output signs iff rot_out > 1)")
    if rec.out_neg is not None and (rec.out_neg.dtype != torch.bool or tuple(rec.out_neg.shape) != (N,)):
        raise HxFormatError(f"{name}: out_neg must be bool [{N}], got {rec.out_neg.dtype} {tuple(rec.out_neg.shape)}")


def _check_shape16(name: str, shape) -> tuple[int, int]:
    if len(shape) != 2 or any(int(x) <= 0 or int(x) % TILE for x in shape):
        raise HxFormatError(f"{name}: shape {tuple(shape)}: a packed / plain 8-bit matrix needs N, K multiples of 16")
    return int(shape[0]), int(shape[1])


def _code_fields(name: str, cd: dict):
    """(CodeChoice, header code keys) of a record's code dict (CodeChoice.describe()); a constant differing from the
    record's setting (record_choice) is a hard error."""
    cc = record_choice(cd)
    for k in ("unit", "centre", "L", "kS", "V"):
        if cd.get(k) != getattr(cc, k):
            raise HxFormatError(f"{name}: code field {k} = {cd.get(k)!r} differs from {cc.name} effort "
                                f"{cc.effort} (keep {cc.keep})'s {getattr(cc, k)!r}")
    return cc, dict(code=cc.name, effort=cc.effort, unit=stored_unit(cc), centre=float(cc.centre), L=int(cc.L),
                    kS=int(cc.kS), V=int(cc.V))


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
            raise HxFormatError(f"{name}: sign_in {e['sign_in']!r} has n {s['n']} block {s['block']}, the "
                                f"tensor needs n = K = {e['shape'][1]}, block = rot_in = {e['rot_in']}")


def _close_checks(entries: dict, meta, what: str, names: Names) -> None:
    """Every check of a file's records and meta before its header is laid out (Writer / DirectWriter)."""
    if not isinstance(meta, dict):
        raise HxFormatError("meta must be a dict")
    clash = [k for k in dict.fromkeys(WRITER_META_KEYS + WRITER_META_KEYS_10 + READER_META_KEYS) if k in meta]
    if clash:
        raise HxFormatError(f"meta keys {clash} are written by the writer / reader, not the converter")
    if not entries:
        raise HxFormatError("no tensors added")
    if Names.of_meta(meta) != names:
        raise HxFormatError(f"meta.names {meta.get('names')!r} differs from the names the records were written with "
                            f"({names.meta()!r}; absent = the 0.1 names)")
    _check_refs(entries)
    _check_snapshot(entries, meta, what)
    check_partial(meta, entries, what)
    check_source_files(meta, what)


def check_required_features(meta: dict, what: str, *, version: int = FORMAT_VERSION) -> list[str]:
    """Validate meta.required_features and meta.optional_extensions (when present) and refuse unknown features."""
    if "optional_extensions" in meta and not isinstance(meta["optional_extensions"], dict):
        raise HxFormatError(f"{what}: meta.optional_extensions must be a JSON object when present")
    if "required_features" not in meta:
        return []
    rf = meta["required_features"]
    if not (isinstance(rf, list) and all(isinstance(x, str) and x for x in rf) and rf == sorted(set(rf))):
        raise HxFormatError(f"{what}: meta.required_features must be a sorted list of distinct non-empty strings, got {rf!r}")
    allowed = KNOWN_REQUIRED_FEATURES_V2 if int(version) >= FORMAT_VERSION_20 else KNOWN_REQUIRED_FEATURES
    unknown = [x for x in rf if x not in allowed]
    if unknown:
        raise HxFormatError(
            f"{what}: unsupported required_features {unknown} for container version {version} (supports {sorted(allowed)})"
        )
    return rf


def _check_snapshot(entries: dict, meta: dict, what: str) -> None:
    """Validate meta.snapshot ('0.1' absent, '0.2', '1.0', or '2.0-dev'), code sets, required_features, and table rules."""
    from fitq.format.codes import is_code_02, is_code_20, test_codes_on
    if "snapshot" in meta and meta["snapshot"] not in WRITE_SNAPSHOTS:
        raise HxFormatError(f"{what}: meta.snapshot {meta['snapshot']!r}: this writer writes {WRITE_SNAPSHOTS} "
                            f"(absent = 0.1)")
    snap = meta.get("snapshot", "0.1")
    ver = container_version_for_snapshot(snap)
    if ver >= FORMAT_VERSION_20:
        check_required_features(meta, what, version=ver)
    if snap in ("1.0", "2.0-dev", "2.0") and "stats" in meta:
        raise HxFormatError(f"{what}: meta.stats is not in a {snap} header: write it to the {STATS_NAME} sidecar "
                            f"(write_stats_sidecar) and list it in meta.source_files")
    if snap in ("1.0", "2.0-dev", "2.0"):
        retired = sorted({e["kind"] for e in entries.values() if e["kind"] in RETIRED_10})
        if retired:
            raise HxFormatError(f"{what}: kinds {retired} are retired in FITQ {snap} (use packed/plain8/int8row/packedrow/exact/signs)")
        bad_d = sorted(n for n, e in entries.items() if e["kind"] == "packedrow" and e["shape"][1] % 32 != 0)
        if bad_d:
            raise HxFormatError(f"{what}: packedrow tensor(s) {bad_d[:5]} have row width d not divisible by 32 (SPEC §5.6)")
        bad_v16 = sorted(
            n for n, e in entries.items()
            if e["kind"] == "packedrow" and int(e.get("V", 0)) == 16 and e["shape"][1] % 64 != 0
        )
        if bad_v16:
            raise HxFormatError(f"{what}: V=16 packedrow tensor(s) {bad_v16[:5]} require row width d divisible by 64")
    fp32_recs = sorted(n for n, e in entries.items() if e.get("s_row_dtype") == "fp32")
    codes20 = sorted({e["code"] for e in entries.values() if is_code_20(e.get("code"))})
    codes10 = sorted({e["code"] for e in entries.values() if is_code_02(e.get("code"))})
    if ver < FORMAT_VERSION_20:
        if codes20:
            raise HxFormatError(f"{what}: codes {codes20} are FITQ 2.0 codes: the file must record meta.snapshot '2.0-dev' or '2.0'")
        if fp32_recs:
            raise HxFormatError(f"{what}: fp32 linear row scales ({fp32_recs[:3]}) require meta.snapshot '2.0-dev' or '2.0'")
    else:
        if codes10:
            raise HxFormatError(f"{what}: FITQ 1.0 codes {codes10} cannot be written in a {snap!r} file (use fq0p5..fq6)")
        fp16_lin = sorted(
            n for n, e in entries.items()
            if e["kind"] in MATRIX_KINDS and e.get("s_row_dtype") != "fp32"
        )
        if fp16_lin:
            raise HxFormatError(
                f"{what}: container version 2 requires FP32 linear s_row on all packed/plain8 matrices ({fp16_lin[:3]})"
            )
    on = test_codes_on()
    late = sorted({e["code"] for e in entries.values() if is_code_02(e.get("code")) and e["code"] not in on})
    if late and snap == "0.1":
        raise HxFormatError(f"{what}: codes {late} are FITQ 0.2 codes: the file must record meta.snapshot 0.2 or 1.0")
    kinds = sorted({e["kind"] for e in entries.values() if e["kind"] in KINDS_02})
    if kinds and snap == "0.1":
        raise HxFormatError(f"{what}: kinds {kinds} are FITQ 0.2 kinds: the file must record meta.snapshot 0.2 or 1.0")


def _logical_v2_record(entry: dict) -> dict:
    """Return a layout-invariant, float-free logical tensor record for container v2 ``weights_sha256``.

    Strips physical layout keys (``parts``, ``shard``) and normalizes numeric ``unit`` to its exact
    8-character lowercase big-endian IEEE-754 binary32 hex string (``struct.pack('>f', float(unit)).hex()``,
    e.g. ``'3f40bff2'``) so any language reproduces the exact SHA-256 without float-formatting ambiguity.
    """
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
    """Layout-invariant, float-free weights digest for container version >= 2."""
    logical = {n: _logical_v2_record(e) for n, e in tensors.items()}
    return hashlib.sha256(
        canonical_json({"tensor_sha256": tensor_sha256, "tensors": logical}).encode("ascii")
    ).hexdigest()


def header_weights_sha256(hdr: dict, text: bytes) -> str:
    """Canonical weights_sha256 for any container version (v1: stored-byte SPEC §4.2.1; v2+: layout-invariant)."""
    if int(hdr.get("version", FORMAT_VERSION)) >= FORMAT_VERSION_20:
        return logical_weights_sha256(hdr["meta"]["tensor_sha256"], hdr["tensors"])
    return stored_weights_sha256(text)


def _layout(entries: dict, sizes: dict, hashes: dict, meta: dict):
    """The format's layout of a file: tensors in name order, parts in part-name order, each part 64-aligned after the
    previous one. sizes: name -> {part: bytes}. Returns (header text, H, total file bytes, {name: {part: offset in
    the data region}}, signature). The header form follows meta.snapshot: legacy (absent / 0.2), 1.0 (v1), or 2.0-dev (v2)."""
    snap = meta.get("snapshot", "0.1")
    ver = container_version_for_snapshot(snap)
    tensors, offs, end = {}, {}, 0
    for name in sorted(entries):
        e = _strip_v2_entry(entries[name]) if ver >= FORMAT_VERSION_20 else dict(entries[name])
        e["parts"], offs[name] = {}, {}
        for p in sorted(sizes[name]):
            nb = sizes[name][p]
            off = _align(end)
            e["parts"][p] = [off, nb]
            offs[name][p] = off
            end = off + nb
        tensors[name] = e
    m = dict(meta)
    m["tensor_sha256"] = {n: hashes[n] for n in sorted(hashes)}
    if snap in ("1.0", "2.0-dev", "2.0") or ver >= FORMAT_VERSION_20:
        text = header10_text(m, tensors, version=ver)
        sig = json.loads(text)["meta"]["signature"]
    else:
        m["sizes"] = {n: {"bytes": sum(sizes[n].values()), "role": entries[n]["role"]} for n in sorted(entries)}
        m["signature"] = sig = hashlib.sha256(canonical_json({"meta": m, "tensors": tensors}).encode()).hexdigest()
        text = canonical_json({"format": FORMAT_NAME, "version": FORMAT_VERSION, "meta": m,
                               "tensors": tensors}).encode("ascii")
    H = _padded_header_len(len(text))
    total = PREFIX_BYTES + H + end
    want = PREFIX_BYTES + H + _payload_end({n: part_sizes(e, version=ver, snapshot=snap) for n, e in tensors.items()})
    if total != want:
        raise HxFormatError(f"internal: laid-out size {total} != format-rule size {want}")
    return text, H, total, offs, sig


def _layout_sharded(
    entries: dict,
    sizes: dict,
    hashes: dict,
    meta: dict,
    *,
    shard_bytes: int,
    shard_stem: str = "model",
    split_groups: bool = True,
):
    """Canonical sharded layout for container version 2 (FITQ 2.x): entry file holds ``16 + H`` bytes; each shard holds
    its assigned tensors in sorted name order, 64-byte aligned, zero gaps, starting at byte 0.

    Returns ``(text, H, entry_bytes, offs, shard_map, shards_meta, sig)``.
    """
    snap = meta.get("snapshot", "0.1")
    ver = container_version_for_snapshot(snap)
    if ver < FORMAT_VERSION_20:
        raise HxFormatError(f"sharded output requires FITQ 2.x (container version 2; got snapshot {snap!r})")
    shards_meta, shard_map = plan_shards(
        entries, sizes, stem=shard_stem, shard_bytes=shard_bytes, split_groups=split_groups
    )
    n_shards = len(shards_meta)
    per_shard_names: list[list[str]] = [[] for _ in range(n_shards)]
    for name in sorted(entries):
        per_shard_names[shard_map[name]].append(name)

    tensors: dict[str, dict] = {}
    offs: dict[str, dict[str, int]] = {}
    for s_idx, tnames in enumerate(per_shard_names):
        end = 0
        for name in tnames:
            e = _strip_v2_entry(entries[name])
            e["shard"] = s_idx
            e["parts"], offs[name] = {}, {}
            for p in sorted(sizes[name]):
                nb = sizes[name][p]
                off = _align(end)
                e["parts"][p] = [off, nb]
                offs[name][p] = off
                end = off + nb
            tensors[name] = e
        if end != shards_meta[s_idx]["bytes"]:
            raise HxFormatError(
                f"internal: shard {s_idx} laid-out size {end} != planned size {shards_meta[s_idx]['bytes']}"
            )

    m = dict(meta)
    rf = sorted(set(m.get("required_features") or ()) | {"sharded"})
    m["required_features"] = rf
    m["shards"] = shards_meta
    m["tensor_sha256"] = {n: hashes[n] for n in sorted(hashes)}
    text = header10_text(m, tensors, version=ver)
    sig = json.loads(text)["meta"]["signature"]
    H = _padded_header_len(len(text))
    entry_bytes = PREFIX_BYTES + H
    return text, H, entry_bytes, offs, shard_map, shards_meta, sig


def header10_text(meta: dict, tensors: dict, *, version: int = FORMAT_VERSION) -> bytes:
    """The canonical JSON text of a 1.0/2.0-form header: `meta` (holding tensor_sha256, no sizes / stats /
    weights_sha256 / signature) gets weights_sha256 (v1: SPEC §4.2.1; v2: layout-invariant logical digest) and
    signature = sha256 of the text with the signature's 64 digits as ASCII '0'. Refuses a text in which the 13 bytes
    `"signature":"` occur other than once."""
    ver = int(version)
    m = dict(meta)
    for k in ("sizes", "stats", "weights_sha256", "signature"):
        if k in m:
            why = "not in a modern FITQ header" if k in ("sizes", "stats") else "the writer computes it"
            raise HxFormatError(f"v{ver} header: meta.{k} given to the writer ({why})")
    if ver >= FORMAT_VERSION_20:
        m["weights_sha256"] = logical_weights_sha256(m["tensor_sha256"], tensors)
    else:
        m["weights_sha256"] = hashlib.sha256(canonical_json({"tensor_sha256": m["tensor_sha256"],
                                                             "tensors": tensors}).encode()).hexdigest()
    m["signature"] = "0" * 64
    top_obj: dict[str, Any] = {"format": FORMAT_NAME, "version": ver, "meta": m, "tensors": tensors}
    if ver >= FORMAT_VERSION_20:
        top_obj["tile_order"] = TILE_ORDER_V2
    text = canonical_json(top_obj).encode("ascii")
    if text.count(SIG_PATTERN) != 1:
        raise HxFormatError(f"v{ver} header: the bytes {SIG_PATTERN.decode()} occur {text.count(SIG_PATTERN)} times in the "
                            f"header text (a meta / record value holds them); the writer refuses (SPEC §4.2.1)")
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
    """end (exclusive) of the JSON value starting at t[i] (a scanner over the STORED bytes: no re-encode)"""
    c = t[i:i + 1]
    if c == b'"':
        j = i + 1
        while True:
            ch = t[j:j + 1]
            if not ch:
                raise HxFormatError("header: unterminated string")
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
        raise HxFormatError("header: unterminated object / array")
    j = i
    while j < len(t) and t[j:j + 1] not in (b",", b"}", b"]") and t[j] not in _WS:
        j += 1
    return j


def _members(t: bytes, i: int) -> dict:
    """{key: (value start, value end)} of the JSON object starting at t[i], positions in the stored bytes"""
    if t[i:i + 1] != b"{":
        raise HxFormatError("header: object expected")
    out, j = {}, _skip_ws(t, i + 1)
    if t[j:j + 1] == b"}":
        return out
    while True:
        kend = _value_end(t, j)
        key = json.loads(t[j:kend])
        j = _skip_ws(t, kend)
        if t[j:j + 1] != b":":
            raise HxFormatError("header: ':' expected")
        j = _skip_ws(t, j + 1)
        vend = _value_end(t, j)
        out[key] = (j, vend)
        j = _skip_ws(t, vend)
        if t[j:j + 1] == b",":
            j = _skip_ws(t, j + 1)
            continue
        if t[j:j + 1] == b"}":
            return out
        raise HxFormatError("header: ',' or '}' expected")


def stored_spans(text: bytes) -> tuple[dict, dict]:
    """(top-level member spans, meta member spans) of a header's stored JSON text (no trailing padding)"""
    top = _members(text, _skip_ws(text, 0))
    if "meta" not in top:
        raise HxFormatError("header: no meta")
    return top, _members(text, top["meta"][0])


def stored_weights_sha256(text: bytes) -> str:
    """weights_sha256 of a header (either form; SPEC §4.2.1) from its STORED bytes: sha256 of
    `{"tensor_sha256":` + T + `,"tensors":` + R + `}`, T / R = the stored texts of meta.tensor_sha256 / tensors"""
    top, mm = stored_spans(text)
    if "tensor_sha256" not in mm or "tensors" not in top:
        raise HxFormatError("header: no meta.tensor_sha256 / tensors")
    (a, b), (c, d) = mm["tensor_sha256"], top["tensors"]
    return hashlib.sha256(b'{"tensor_sha256":' + text[a:b] + b',"tensors":' + text[c:d] + b"}").hexdigest()


def stored_signature10(text: bytes) -> tuple[str, str]:
    """(stored, computed) 1.0 signature of a header's stored text: sha256 of the text with the 64 digits of the
    meta.signature value (located by position: meta's member span) replaced by ASCII '0'"""
    _, mm = stored_spans(text)
    if "signature" not in mm:
        raise HxFormatError("meta has no 'signature'")
    a, b = mm["signature"]
    val = text[a:b]
    if not re.fullmatch(rb'"[0-9a-f]{64}"', val):
        raise HxFormatError("meta.signature: not a string of 64 lowercase hex digits")
    return val[1:-1].decode(), hashlib.sha256(text[:a + 1] + b"0" * 64 + text[b - 1:]).hexdigest()


def weights_sha256_of(path) -> str:
    """weights_sha256 of a FITQ file or model folder (v1: stored-byte SPEC §4.2.1; v2+: layout-invariant)."""
    _, hdr, text = read_header_text(path)
    return header_weights_sha256(hdr, text)


def write_stats_sidecar(folder, stats, *, extra: dict | None = None) -> dict:
    """Writes the 1.0 stats sidecar STATS_NAME (canonical JSON of {"stats": stats}) into `folder`; returns its
    meta.source_files entry. A folderless file (a bare .fitq, test files only) has no sidecar: its writer refuses
    meta.stats in a 1.0 header and the stats are not stored."""
    p = Path(folder) / STATS_NAME
    payload = {"stats": stats}
    if extra:
        payload.update(extra)
    p.write_bytes(canonical_json(payload).encode("ascii"))
    return _file_entry(p)


def stats_of(path) -> dict:
    """The converter's per-record stats of a FITQ file or model folder, either form: a legacy header's meta.stats, a 1.0
    file's STATS_NAME sidecar beside it (its bytes and sha256 checked against meta.source_files). Raises HxFormatError
    when a 1.0 file has no sidecar or it differs from the header's record (a bare .fitq has no stats)."""
    p = resolve_weights_path(path)
    meta = header(p)[1]["meta"]
    if "stats" in meta:
        return meta["stats"]
    ent = (meta.get("source_files") or {}).get(STATS_NAME)
    side = p.parent / STATS_NAME
    if ent is None or not side.is_file():
        raise HxFormatError(f"{p}: no stats in the header and no {STATS_NAME} sidecar listed in meta.source_files and "
                            f"present beside the file")
    if _file_entry(side) != ent:
        raise HxFormatError(f"{side}: differs from the header's record of {STATS_NAME} (bytes / sha256)")
    return json.loads(side.read_bytes())["stats"]



# ------------------------------------------------------------------------------------------------ reader
def _refuse_constant(c):
    raise HxFormatError(f"header holds the non-finite number {c}")


def _read_prefix_header(f, size: int, what: str) -> tuple[int, dict]:
    H, hdr, _ = _read_prefix_header_text(f, size, what)
    return H, hdr


def _read_prefix_header_text(f, size: int, what: str) -> tuple[int, dict, bytes]:
    """(H, header dict, the stored JSON text without its trailing padding)"""
    if size < PREFIX_BYTES:
        raise HxFormatError(f"{what}: {size} bytes, shorter than the 16-byte prefix")
    pre = f.read(PREFIX_BYTES)
    if pre[:4] != FORMAT_MAGIC:
        raise HxFormatError(f"{what}: magic {pre[:4]!r}, expected {FORMAT_MAGIC!r}")
    ver = int.from_bytes(pre[4:8], "little")
    if ver not in READ_VERSIONS:
        raise HxFormatError(f"{what}: container version {ver}, this reader reads {READ_VERSIONS}")
    H = int.from_bytes(pre[8:16], "little")
    if (PREFIX_BYTES + H) % ALIGN:
        raise HxFormatError(f"{what}: header length {H}: 16 + H is not a multiple of {ALIGN}")
    if PREFIX_BYTES + H > size:
        raise HxFormatError(f"{what}: header length {H} runs past the end of the file ({size} bytes)")
    raw = f.read(H)
    text = raw.rstrip(b" ")
    try:
        hdr = json.loads(text.decode("utf-8"), parse_constant=_refuse_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise HxFormatError(f"{what}: header is not UTF-8 JSON: {e}") from None
    if not isinstance(hdr, dict) or canonical_json(hdr).encode() != text:
        raise HxFormatError(f"{what}: header JSON is not in canonical form")
    if _padded_header_len(len(text)) != H:
        raise HxFormatError(f"{what}: header padding is not minimal (H {H} for {len(text)} JSON bytes)")
    if set(hdr) != {"format", "version", "meta", "tensors"}:
        raise HxFormatError(f"{what}: top-level keys {sorted(hdr)}, expected format, meta, tensors, version")
    if hdr["format"] != FORMAT_NAME or not _int(hdr["version"]) or hdr["version"] != ver:
        raise HxFormatError(f"{what}: format {hdr['format']!r} version {hdr['version']!r} (prefix version {ver})")
    if not isinstance(hdr["meta"], dict) or not isinstance(hdr["tensors"], dict) or not hdr["tensors"]:
        raise HxFormatError(f"{what}: meta / tensors must be objects, tensors non-empty")
    return H, hdr, text


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_partial(meta: dict, tensors: dict, what: str) -> None:
    """meta['partial'] is None (a complete model) or {'layers': [l, ...]} (a layer-set file: sorted distinct decoder
    layers; every tensor belongs to one of them: no head, embedding, MTP or other layer -1 tensor), optionally with
    'ends': true (an end-to-end rehearsal file, `convert --layers ... --with-ends`: also every layer -1 tensor and the
    n-gram table with its hash constants, roles table / table_const)."""
    if "partial" not in meta:
        raise HxFormatError(f"{what}: meta has no 'partial' (None for a complete model, {{'layers': [...]}} for a "
                            f"layer set)")
    p = meta["partial"]
    if p is None:
        return
    if not (isinstance(p, dict) and set(p) in ({"layers"}, {"layers", "ends"}) and isinstance(p["layers"], list)
            and p["layers"] and all(_int(l) and l >= 0 for l in p["layers"])
            and p["layers"] == sorted(set(p["layers"])) and p.get("ends", True) is True):
        raise HxFormatError(f"{what}: meta partial {p!r} must be None or {{'layers': [sorted distinct layers >= 0]}} "
                            f"(+ 'ends': true)")
    keep = set(p["layers"])
    ends = p.get("ends", False)
    bad = sorted(n for n, e in tensors.items() if e["layer"] not in keep
                 and not (ends and (e["layer"] == -1 or e.get("role") in ("table", "table_const"))))
    if bad:
        raise HxFormatError(f"{what}: layer-set file for layers {p['layers']} holds {len(bad)} tensor(s) outside "
                            f"them, first {bad[:3]}")


FitqFormatError = HxFormatError

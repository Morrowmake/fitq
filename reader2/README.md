# reader2: Independent Reference Reader for FITQ 2.0

A minimal, standalone reader for the FITQ 2.0 weight format written directly from [`FORMAT.md`](../FORMAT.md)
using only Python 3 and NumPy. It independently verifies FITQ 2.0 (container version `2`) standard sharded
`safetensors` + `fitq_manifest.json` checkpoints, `input_major` `[K/16, N/16]` tile order, 256 B / 16 KiB zero-copy
alignment, FP32 linear `s_row`, all 15 `fq0p5`–`fq6` codes, and layout-invariant float-free `weights_sha256`.

## Files

| File | Contents |
|---|---|
| `fitq_read.py` | FITQ 2.0 manifest/safetensors parser, alignment/integrity/source-file validation, per-kind decoding, and CLI |
| `fitq_codec.py` | Canonical JSON encoder, all 15 FITQ 2.0 trellis codes (`fq0p5`–`fq6`), fp16, signs, rotation, exact dtypes, and vector verifier |
| `fitq_golden.py` | `fitq-golden/1` expectations checker (`--check`) and spec-vector CLI (`--vectors-v2`) |

## Usage

From the repository root:

```bash
python3 reader2/fitq_read.py --vectors-v2 FORMAT.md
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json
python3 reader2/fitq_read.py vectors_v2/single --list
python3 reader2/fitq_read.py PATH --dump NAME [--npy OUTDIR]
python3 reader2/fitq_read.py PATH --sample N
python3 reader2/fitq_read.py PATH --emit OUT.json
```

`PATH` may be a FITQ 2.0 model folder holding `fitq_manifest.json` + `.safetensors` shards (alongside the files listed in
`meta.source_files`), or a direct path to `fitq_manifest.json` (or a sibling `.safetensors` shard). Opening a checkpoint
runs all manifest, shard alignment, hash, and value checks.
Exit codes: `0` pass, `1` `--check` failure or unknown `--dump` name, `2` format refusal (`REFUSED PATH: <field>: <reason>`).

## Python API

- `FitqFile(path).decode(name)` returns `(stored, rotated_f32, orig_f32)`.
- `FitqFile(path).chunks(name)` yields the same tuple per row chunk for large tensors.

| Kind | Stored | Rotated (fp32) | Original basis (fp32) |
|---|---|---|---|
| `packed` | `q [N, K]` u8 (un-tiled from `input_major` to row-major matrix order) | §2 | §1.3 (fp64, rounded once) |
| `plain8` | `u [N, K]` u8 (`0..255`, `q = u - 128`) | §1.3 | §1.3 (fp64, rounded once) |
| `int8row` | `u [R, d]` u8 (`0..255`, `q = u - 128`) | §1.3 | = rotated (no rotation) |
| `packedrow` | `q [R, d]` u8 (`d % 32 == 0`; `d % 64 == 0` for `V=16`, zero tail pad bits) | §2 + §3 | = rotated (no rotation) |
| `exact` | raw values in original `dtype` (`BF16`/`F8` as raw `u16`/`u8`) | converted to fp32 (RNE); with `block_float`: `[N, K]` with the scale applied | = rotated |
| `signs` | sign bits `[n]` u8 (`1` = −1, `0` = +1) | `±1.0` | = rotated |

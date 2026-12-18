# reader2: Independent Reference Reader for FITQ

A minimal, standalone reader for the FITQ weight file format written directly from [`FORMAT.md`](../FORMAT.md)
and [`docs/FORMAT_2_DEV.md`](../docs/FORMAT_2_DEV.md) using only Python 3 and NumPy. It independently verifies
container version `1` (frozen FITQ 1.0 `.fitq`) and container version `2` (FITQ `2.0-dev` standard sharded
`safetensors` + `fitq_manifest.json`, `input_major` `[K/16, N/16]` tile order, 256 B / 16 KiB zero-copy
alignment, FP32 linear `s_row`, all 15 `fq0p5`–`fq6` codes, and float-free `v2 weights_sha256`).

## Files

| File | Contents |
|---|---|
| `fitq_read.py` | Container parser, header/layout/integrity/source-file validation, per-kind decoding, and CLI |
| `fitq_codec.py` | Canonical JSON encoder (§3.2), all seven trellis code types (`t2`–`t6`, §6), fp16, signs, rotation (§7), exact dtypes, and §6.8 vector verifier |
| `fitq_golden.py` | `fitq-golden/1` expectations checker (`--check`) and spec-vector CLI (`--vectors`) |

## Usage

From the repository root:

```bash
python3 reader2/fitq_read.py --vectors
python3 reader2/fitq_golden.py --check vectors/EXPECTED.json
python3 reader2/fitq_read.py --vectors-v2
python3 reader2/fitq_read.py vectors/rows.fitq --list
python3 reader2/fitq_read.py PATH --dump NAME [--npy OUTDIR]
python3 reader2/fitq_read.py PATH --sample N
python3 reader2/fitq_read.py PATH --emit OUT.json
```

`PATH` may be either a standalone `.fitq` file or a converted model folder holding a single `*.fitq` file alongside the
files listed in `meta.source_files`. Opening a file runs all container, header, layout, hash, and value checks (§11.1).
Exit codes: `0` pass, `1` `--check` failure or unknown `--dump` name, `2` format refusal (`REFUSED PATH: <field>: <reason>`).

## Python API

- `FitqFile(path).decode(name)` returns `(stored, rotated_f32, orig_f32)`.
- `FitqFile(path).chunks(name)` yields the same tuple per row chunk for large tensors.

| Kind | Stored | Rotated (fp32) | Original basis (fp32) |
|---|---|---|---|
| `packed` | `q [N, K]` u8 (un-tiled to row-major matrix order) | §6.7 | §7.2 / §7.4 (fp64, rounded once) |
| `plain8` | `u [N, K]` u8 (`0..255`, `q = u - 128`) | §5.2 | §7.2 / §7.4 |
| `int8row` | `u [R, d]` u8 (`0..255`, `q = u - 128`) | §5.3 | = rotated (no rotation) |
| `packedrow` | `q [R, d]` u8 (`d % 32 == 0`, zero tail pad bits) | §5.6 + §6.7 | = rotated (no rotation) |
| `exact` | raw values in original `dtype` (`BF16`/`F8` as raw `u16`/`u8`) | converted to fp32 (RNE) | = rotated |
| `signs` | sign bits `[n]` u8 (`1` = −1, `0` = +1) | `±1.0` | = rotated |

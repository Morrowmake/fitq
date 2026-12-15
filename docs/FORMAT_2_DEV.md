<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright 2026 Morrowmake -->
# FITQ `2.0-dev` — Living Working Draft Specification

> **Status: WORKING DRAFT (UNFROZEN).** Files written with `--format 2.0-dev` use **container version `2`** (`meta.snapshot = "2.0-dev"`) and are experimental development snapshots. Frozen FITQ 1.0 (`FORMAT.md`, container version `1`) is unchanged. This draft will be refined iteratively against real checkpoints and engine kernels, and frozen as `FORMAT_2.0.md` (`meta.snapshot = "2.0"`) only at public `v2.0` release.

---

## 1. Container Version 2 & Future-Safe Signaling

Container version `2` bumps the 4-byte little-endian prefix version (`bytes[4:8] = 2`) and top-level JSON `"version": 2` so frozen FITQ 1.0 readers immediately refuse new files at byte 4 without attempting to parse v2 records or shards.

1. **Immutable code names:** Once frozen, each code name (`fq0p5` .. `fq6`) identifies one exact mathematical formula (`V`, `L`, `kS_c`, `f_bits`, `sc`, `delta`, `centre`, hash constants) forever. A future codebook improvement at any bit-width receives a new code name rather than redefining an old one.
2. **Header `meta.required_features` (hard-fail if unknown):** Bound to `version >= 2` regardless of `meta.snapshot`. A sorted list of distinct non-empty feature strings required to decode this file (currently `["sharded"]` when sharded; absent or `[]` when single-file). Every reader MUST refuse the file with a clear error if `meta.required_features` contains any feature it does not implement.
3. **Header `meta.optional_extensions` (safe to ignore):** Optional JSON object holding strictly non-semantic metadata (provenance, hints, stats pointers) that readers may safely ignore without altering decoded weights.
4. **Unconditional FP32 linear scales:** In container version `2`, every `packed` and `plain8` linear weight matrix stores `s_row` as IEEE-754 little-endian **FP32** (`4 * N` bytes, finite normal values `|s| >= 2^-126`). Lookup tables (`int8row`, `packedrow`) store `scale` as IEEE-754 little-endian **FP16** (`2 * R` bytes, finite non-zero) to avoid multi-hundred-MB overhead on large n-gram / PLE tables.
5. **Compact v2 tensor records:** Because `(L, kS, V, centre)` are immutable properties of `code` and FP32 linear `s_row` is mandatory on `version >= 2`, v2 tensor records omit `L`, `kS`, `V`, `centre`, and `s_row_dtype` from the header JSON (`~16%` smaller header JSON on 512-expert MoE models). `unit` remains explicitly stored as an exact FP32 JSON float, and decoders MUST decode with the stored `unit`.
6. **Layout-invariant `meta.weights_sha256`:** In container version `2`, `meta.weights_sha256` is the SHA-256 of canonical JSON `{"tensor_sha256": meta.tensor_sha256, "tensors": logical_tensors}` where `logical_tensors` strips physical layout keys (`"parts"`, `"shard"`) from every tensor entry. Re-sharding a checkpoint or converting between single-file and sharded preserves identical `weights_sha256` (preserving pinned drafters), while `meta.signature` continues to cover the complete physical header (every offset, shard index, and `meta.shards` descriptor).

---

## 2. Unified 15-Code `fq` Ladder (`0.50–6.00 bpw` + `plain8`)

All 15 trellis codes share the frozen FITQ 32-bit hash constant tables:
- `K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)`
- `K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)`

All codes emit unsigned 8-bit code values `q in [0, 240]` and dequantize with the exact FP32 chain (using each code's exact mathematical `centre` and the record's stored FP32 `unit`):
```text
w_tilde = ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)
```

| Code | Rate (bpw) | Family | `V` | `L` | `kS_c` | `f_bits` | `sc` | `delta` | `W` (u32/tile) | `q` range | `centre` | `unit` (exact fp32 hex) | Default `keep` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| `fq0p5` | 0.50 | `V16_LIN` | 16 | 32 | 8 | 0 | 1 | 0 | 4 | `0..3` | `1.5` | `0.75292885` (`0x3F40BFF2`) | 2048 |
| `fq0p75` | 0.75 | `V16_TERN` | 16 | 32 | 12 | 0 | 1 | 0 | 6 | `0..2` | `1.0` | `1.28297448` (`0x3FA43882`) | 512 |
| `fq1` | 1.00 | `U4_V8` | 8 | 32 | 8 | 0 | 1 | 0 | 8 | `0..15` | `7.5` | `0.20955482` (`0x3E56958A`) | 1024 |
| `fq1p25` | 1.25 | `Q2` | 8 | 32 | 10 | 0 | 1 | 0 | 10 | `0..30` | `15.0` | `0.14909799` (`0x3E18AD25`) | 1024 |
| `fq1p5` | 1.50 | `Q2` | 8 | 32 | 12 | 0 | 1 | 0 | 12 | `0..30` | `15.0` | `0.15032513` (`0x3E19EED5`) | 512 |
| `fq1p75` | 1.75 | `Q2` | 4 | 32 | 7 | 0 | 1 | 0 | 14 | `0..30` | `15.0` | `0.16106264` (`0x3E24ED9B`) | 2048 |
| `fq2` | 2.00 | `Q3` | 4 | 32 | 8 | 0 | 1 | 0 | 16 | `0..45` | `22.5` | `0.12524486` (`0x3E004030`) | 1024 |
| `fq2p5` | 2.50 | `Q3` | 4 | 32 | 10 | 0 | 1 | 0 | 20 | `0..45` | `22.5` | `0.13025466` (`0x3E05617A`) | 1024 |
| `fq3` | 3.00 | `Q2+1f` | 4 | 32 | 8 | 1 | 1 | 8 | 24 | `0..38` | `19.0` | `0.14904827` (`0x3E18A01C`) | 1024 |
| `fq3p5` | 3.50 | `Q2+2f` | 4 | 24 | 6 | 2 | 1 | 4 | 28 | `0..42` | `21.0` | `0.14546478` (`0x3E14F4B8`) | 1024 |
| `fq4` | 4.00 | `Q3+2f` | 4 | 32 | 8 | 2 | 1 | 4 | 32 | `0..57` | `28.5` | `0.12019884` (`0x3DF62ACF`) | 1024 |
| `fq4p5` | 4.50 | `Q3+2f` | 4 | 32 | 10 | 2 | 1 | 4 | 36 | `0..57` | `28.5` | `0.12347699` (`0x3DFCE181`) | 1024 |
| `fq5` | 5.00 | `Q3+3f` | 4 | 32 | 8 | 3 | 4 | 7 | 40 | `0..229` | `114.5` | `0.03301749` (`0x3D073D59`) | 1024 |
| `fq5p5` | 5.50 | `Q3+4f` | 4 | 24 | 6 | 4 | 3 | 4 | 44 | `0..195` | `97.5` | `0.03854005` (`0x3D1DDC2B`) | 1024 |
| `fq6` | 6.00 | `Q4+4f` | 4 | 32 | 8 | 4 | 3 | 4 | 48 | `0..240` | `120.0` | `0.03549775` (`0x3D116618`) | 1024 |

`fq3p5`, `fq4`, and `fq5` have bit-identical math and tile layouts to FITQ 1.0 `t3p5`, `t4`, and `t5`.

### 2.1 Normative Decoder Formulas (Wrapping `uint32` Arithmetic)

For tile step `t in 0 .. (256 / V) - 1`, phase `ph = t & 3`, coarse `L`-bit circular window state `s` (masked to `L` bits), and optional per-lane fine integer `f[v] in 0 .. (1 << f_bits) - 1`:

```text
A = uint32(s * K0[ph])           # wrapping 32-bit unsigned multiply
B = uint32(s * K1[ph])           # wrapping 32-bit unsigned multiply
```

For each quad `q in 0 .. (V / 4) - 1`, compute the 4-byte packed word `cw` and extract lanes `v = 4 * q + e` (`e = 0..3`) as `c[v] = (cw >> (8 * e)) & 0xFF`:

- **`V16_LIN` (`fq0p5`, `V=16`, `q=0..3`):** `cw = (A >> (2 * q)) & 0x03030303` (values `0..3`).
- **`V16_TERN` (`fq0p75`, `V=16`, `q=0..3`):** `S = uint32(A - ((A >> 1) & 0x55555555))`; `cw = (S >> (2 * q)) & 0x03030303` (values `0..2`, 2-bit `{0,1,2,3} -> {0,1,1,2}`).
- **`U4_V8` (`fq1`, `V=8`, `q=0..1`):** `cw = (A & 0x0F0F0F0F)` for `q = 0`, `((A >> 4) & 0x0F0F0F0F)` for `q = 1` (values `0..15`).
- **`Q2` (`V=8`: `fq1p25`, `fq1p5`; `V=4`: `fq1p75`, `fq3`, `fq3p5`):** `X = A` for `q = 0`, `B` for `q = 1`; `cw = uint32(X - 15 * ((X >> 4) & 0x0F0F0F0F))` (sum of low & high nibble of each byte, values `0..30`).
- **`Q3` (`V=4`: `fq2`, `fq2p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`):** `cw = uint32((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B & 0x0F0F0F0F))` (values `0..45`).
- **`Q4` (`V=4`: `fq6`):** `cw = uint32((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B - 15 * ((B >> 4) & 0x0F0F0F0F)))` (values `0..60`).
- **Vernier fine combination (`f_bits > 0`):** `q[v] = sc * c[v] + delta * f[v]`.

### 2.2 Signed-`i8` Lowering & Factored-`centre` Epilogue

- **Factored-`centre` epilogue (zero in-loop centre subtraction):** Engines accumulate integer dot products `acc_{r,b} = sum_{k in block b} q_{r,k} * a_k` and compute the activation block sum `sum_a[b] = sum_{k in block b} a_k` once during activation quantization. The exact output for row `r` is:
  ```text
  y[r] = s_row[r] * unit * (sum_b scale[b] * acc_{r,b} - centre * (sum_b scale[b] * sum_a[b]))
  ```
- **Signed `s8 × s8` tensor cores:** For `12` of the `15` codes (`fq0p5` .. `fq4p5`), `q <= 57 <= 127`, so unsigned `q` is already a valid signed `int8` with zero bit manipulation. Only `fq5` (`0..229`), `fq5p5` (`0..195`), `fq6` (`0..240`), and `plain8` (`0..255`) exceed `127`; signed `s8` tensor-core kernels apply `q_s8 = int8(q ^ 0x80)` (equivalently `q - 128`) and replace `centre` with `centre - 128.0` in the factored epilogue above.

---

## 3. Tile & Stream Layout

- **Tile geometry:** Unchanged `16 × 16` row-major tiles, flattened row-major into `nsteps = 256 / V` steps (`16` for `V=16`, `32` for `V=8`, `64` for `V=4`), step phase `ph = t & 3`. Total effective bits per step is `kS = kS_c + V * f_bits`.
- **Separate `[coarse][fine]` tile layout:** When `f_bits == 0` (`fq0p5`..`fq2p5`), each tile stores `W = nsteps * kS_c / 32` MSB-first coarse `uint32` words. When `f_bits > 0` (`fq3`..`fq6`), each tile stores `W_c` coarse words followed by `W_f` planar fine words (interleaving coarse/fine was measured slower and rejected).
- **`f_bits == 1` fine packing (`fq3`):** `8` steps packed into `1` `uint32` word (step `s in 0..7` at bit `s` of each of the 4 byte lanes: `f = (wf[t >> 3] >> (t & 7)) & 0x01010101`).
- **`packedrow` width rules:** Row width `d` MUST be a multiple of `32` (and a multiple of `64` for `V=16` codes `fq0p5`/`fq0p75`). Every tail ring of `r = d mod 256` values MUST satisfy `(r / V) * kS_c >= L` and `(r / V) % 4 == 0`, with all trailing pad bits zero.

---

## 4. Block-128 Dynamic INT8 Activations (`A8`)

FITQ `2.0-dev` records `meta.a8_block_size = 128` explicitly in the header (engines MUST read `meta.a8_block_size` rather than inferring from `meta.snapshot`; `null` or absent on v1 means whole-token `A8`). Tensors with `rot_in == 1` (unrotated) execute in `A16` (no dynamic `A8` quantization).

- Given rotated activation vector `x_rot = U_in(x)` of width `K` (computed in FP32), partition `x_rot` into contiguous blocks of width `b_a8 = min(meta.a8_block_size, largest_pow2_divisor(K))` (`128` for all standard dimensions `K % 128 == 0`, `K / 128` blocks per token).
- **Normative FP32 operation order (ties-to-even):** For each block `j`:
  ```text
  amax[j]  = max(max_i |x_rot[j, i]|, 1e-8)            # FP32
  s_inv[j] = fp32(127.0) / amax[j]                     # FP32
  a[j, i]  = clamp(round_nearest_even(x_rot[j, i] * s_inv[j]), -127, 127)
  scale[j] = amax[j] / fp32(127.0)                     # FP32
  ```
- **Zero extra weight bytes:** Activation scales are computed dynamically at runtime; stored weight records keep pure `±1` Hadamard signs (`rot_in`, `rot_out` explicitly recorded per tensor) with no per-channel input scales (`s_in`).
- **Exact multi-node TP invariance:** A column-sharded matrix with input width `K` is native-TP-compatible at rank count `TP` iff `TP` divides `K`, `rot_in` divides `K / TP`, AND `b_a8` divides `K / TP` (plus each half of a fused `gate_up` matrix satisfies row-sharding constraints independently).
- **Engine runtime latitude:** On non-TP-sharded (`rot_in > b_a8`) or `plain8` projections, serving engines may execute `A16` or whole-token `A8` if desired; `meta.a8_block_size = 128` defines the exact reference `A8` contract.

---

## 5. Encoder & Calibration Options (Non-Format-Breaking)

- **Cyclic multi-start (`--starts 1|2|4`):** Runs `starts` phase-aligned cyclic roll starts (`roll0 % 4 == 0`) per tile and stores the minimum-MSE valid tail-biting ring. FITQ `2.0-dev` defaults to `--starts 2` (`--starts 1` under `--quality fast`; `--starts 4` available as an explicit opt-in). Container layout, stream format, and decoder math are identical for any `--starts`.
- **Mixed-length long-context calibration (`--long-calib-rows 16 --long-seq-len 8192`):** FITQ `2.0-dev` feeds `16` unpacked `8,192`-token `long_context` rows (`batch_size=1`, capped at model `max_position_embeddings`, `0` cross-document stitching) into input Hessian (`H_in`) capture alongside the standard `2,048`-token calibration rows. Pass `--long-calib-rows 0` to disable.

---

## 6. Optional Sharded Storage (`"sharded"` Feature)

Single-file `model.fitq` remains the default for small checkpoints (`<= 8 GiB` under `fitq quantize --shard-gb auto`). For large models, multi-host storage, or Hugging Face / Xet storage deduplication across bit-width variants, container version `2` supports **one-indirection sharded storage** signaled by `"sharded"` in `meta.required_features` (`--shard-gb GIB`, default `4 GiB` auto on `> 8 GiB` v2 models):

- **Single `.fitq` entry point preserved:** The model folder still holds **exactly one `*.fitq` file** (e.g. `model.fitq`), containing only the 16-byte prefix + canonical padded JSON header (`16 + H` bytes, `0` inline payload bytes).
- **Shard payload files (`*.fitq.shard`):** Pure raw payload files stored beside `model.fitq` (no duplicate headers, plain filenames matching `[A-Za-z0-9_.-]+`, never ending in `.fitq`, excluded from `meta.source_files`). `meta.shards` is a non-empty list of non-empty shard descriptors (`bytes > 0`, at least one tensor assigned to every shard):
  ```json
  "shards": [
    {"file": "model-native-00001.fitq.shard", "bytes": 1812442112, "group": "native"},
    {"file": "model-core-00001.fitq.shard", "bytes": 3812442112, "group": "core"},
    {"file": "model-experts-00001.fitq.shard", "bytes": 4219011072, "group": "experts"},
    {"file": "model-tables-00001.fitq.shard", "bytes": 4194304000, "group": "tables"}
  ]
  ```
- **One integer per tensor (never split mid-tensor):** Every tensor record in `tensors` carries `"shard": i` (`0 <= i < len(meta.shards)`). All parts of a tensor live contiguously in `meta.shards[i].file` at `[offset, nbytes]` relative to byte `0` of that shard.
- **Canonical per-shard layout:** Within each shard `i`, assigned tensors are laid out in sorted code-point order of tensor name, and parts in sorted part-name order, 64-byte aligned, with zero-byte alignment gaps, ending at exact byte `meta.shards[i].bytes`. Every payload byte is verified by `meta.tensor_sha256` and bound into `meta.weights_sha256` (layout-invariant) and `meta.signature` (physical header).
- **Storage-group separation (dedup-friendly):** Writers separate `"native"` (unquantized `exact` tensors, embeddings, norms, router gates), `"core"` (quantized dense trunk & `lm_head`), `"experts"` (routed experts & their input sign vectors), `"mtp"`, `"vision"`, and `"tables"` (n-gram / PLE host lookup tables) into dedicated shard streams (`2–5 GiB` target), so variants that only change routed-expert bit-widths share byte-identical `native`/`core`/`tables`/`vision`/`mtp` shards on Hugging Face / Xet.

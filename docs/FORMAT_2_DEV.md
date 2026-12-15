<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright 2026 Morrowmake -->
# FITQ `2.0-dev` — Living Working Draft Specification

> **Status: WORKING DRAFT (UNFROZEN).** Files written with `--format 2.0-dev` carry `meta.snapshot = "2.0-dev"` and are experimental development snapshots. Frozen FITQ 1.0 (`FORMAT.md`) is unchanged. This draft will be refined iteratively against real checkpoints and engine kernels, and frozen as `FORMAT_2.0.md` (`meta.snapshot = "2.0"`) only at public `v2.0` release.

---

## 1. Future-Safe Signaling Contract

FITQ `2.0-dev` introduces three explicit, self-enforcing signaling layers so no reader or inference engine can ever silently misdecode a file:

1. **Immutable code names:** Once frozen, each code name (`fq0p5` .. `fq6`) identifies one exact mathematical formula forever. A future codebook improvement at any bit-width gets a new code name rather than redefining an old one.
2. **Header `meta.required_features` (hard-fail if unknown):** A sorted list of distinct non-empty feature strings actually required to decode this file (e.g. `["fp32_scales"]`). Every reader MUST refuse the file with a clear error if `meta.required_features` contains any feature it does not implement.
3. **Header `meta.optional_extensions` (safe to ignore):** Optional JSON object holding strictly non-semantic metadata (provenance, hints, stats pointers) that readers may safely ignore without altering decoded weights.

Per-record fields remain explicit: linear records (`packed`, `plain8`) storing FP32 row scales carry `"s_row_dtype": "fp32"` (4 bytes/row) and require `"fp32_scales"` in `meta.required_features`. Lookup tables (`int8row`, `packedrow`) retain FP16 row scales (2 bytes/row) to avoid multi-hundred-MB overhead on large n-gram tables.

---

## 2. Unified 14-Code `fq` Ladder (`0.50–6.00 bpw` + `plain8`)

All 14 trellis codes share the frozen FITQ hash constant tables:
- `K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)`
- `K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)`

All codes emit unsigned 8-bit code values `q in [0, 240]` and dequantize with the exact epilogue centre:
```text
w_tilde = ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)
```

| Code | Rate (bpw) | Family | `V` | `L` | `kS_c` | `f_bits` | `sc` | `delta` | `W` (u32/tile) | `q` range | `centre` | `unit` (fp32) | Default `keep` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `fq0p5` | 0.50 | `V16_LIN` | 16 | 32 | 8 | 0 | 1 | 0 | 4 | `0..3` | `1.5` | `0.75292885` (`0x3F40BFF2`) | 2048 |
| `fq0p75` | 0.75 | `V16_TERN` | 16 | 32 | 12 | 0 | 1 | 0 | 6 | `0..2` | `1.0` | `1.28297448` (`0x3FA43882`) | 512 |
| `fq1` | 1.00 | `U4_V8` | 8 | 32 | 8 | 0 | 1 | 0 | 8 | `0..15` | `7.5` | `0.20955482` (`0x3E56958A`) | 1024 |
| `fq1p25` | 1.25 | `Q2` | 8 | 32 | 10 | 0 | 1 | 0 | 10 | `0..30` | `15.0` | `0.14909799` (`0x3E18AD25`) | 1024 |
| `fq1p5` | 1.50 | `Q2` | 8 | 32 | 12 | 0 | 1 | 0 | 12 | `0..30` | `15.0` | `0.15032513` | 512 |
| `fq1p75` | 1.75 | `Q2` | 4 | 32 | 7 | 0 | 1 | 0 | 14 | `0..30` | `15.0` | `0.16106264` | 2048 |
| `fq2` | 2.00 | `Q3` | 4 | 32 | 8 | 0 | 1 | 0 | 16 | `0..45` | `22.5` | `0.12524486` | 1024 |
| `fq2p5` | 2.50 | `Q3` | 4 | 32 | 10 | 0 | 1 | 0 | 20 | `0..45` | `22.5` | `0.13025466` | 1024 |
| `fq3` | 3.00 | `Q2+1f` | 4 | 32 | 8 | 1 | 1 | 8 | 24 | `0..38` | `19.0` | `0.14904827` | 1024 |
| `fq3p5` | 3.50 | `Q2+2f` | 4 | 24 | 6 | 2 | 1 | 4 | 28 | `0..42` | `21.0` | `0.14546478` | 1024 |
| `fq4` | 4.00 | `Q3+2f` | 4 | 32 | 8 | 2 | 1 | 4 | 32 | `0..57` | `28.5` | `0.12019884` | 1024 |
| `fq4p5` | 4.50 | `Q3+2f` | 4 | 32 | 10 | 2 | 1 | 4 | 36 | `0..57` | `28.5` | `0.12894057` | 1024 |
| `fq5` | 5.00 | `Q3+3f` | 4 | 32 | 8 | 3 | 4 | 7 | 40 | `0..229` | `114.5` | `0.03301749` | 1024 |
| `fq6` | 6.00 | `Q4+4f` | 4 | 32 | 8 | 4 | 3 | 4 | 48 | `0..240` | `120.0` | `0.03549775` (`0x3D116618`) | 1024 |

`fq3p5`, `fq4`, and `fq5` have bit-identical math and tile layouts to FITQ 1.0 `t3p5`, `t4`, and `t5`.

---

## 3. Tile & Stream Layout

- **Tile geometry:** Unchanged `16 × 16` row-major tiles, flattened row-major into `nsteps = 256 / V` steps (`16` for `V=16`, `32` for `V=8`, `64` for `V=4`), step phase `ph = t & 3`.
- **Separate `[coarse][fine]` tile layout:** When `f_bits == 0` (`fq0p5`..`fq2p5`), each tile stores `W = nsteps * kS_c / 32` MSB-first coarse `uint32` words. When `f_bits > 0` (`fq3`..`fq6`), each tile stores `W_c` coarse words followed by `W_f` planar fine words (interleaving coarse/fine was measured slower and rejected).
- **`f_bits == 1` fine packing (`fq3`):** `8` steps packed into `1` `uint32` word (step `s in 0..7` at bit `s` of each of the 4 byte lanes: `f = (wf[t >> 3] >> (t & 7)) & 0x01010101`). Half-group tails (`rem == 4` in `packedrow`) require pad bits `0xF0F0F0F0` to be zero.
- **`packedrow` V=16 minimum width:** `V=16` codes require `d >= 64` and every tail ring must satisfy `(r / V) * kS_c >= L`.

---

## 4. Block-128 Dynamic INT8 Activations (`A8`)

FITQ `2.0-dev` replaces FITQ 1.0's whole-token dynamic activation quantization with **block-128 symmetric INT8 quantization** in the input-rotated basis:

- Given rotated activation vector `x_rot = U_in(x)` of width `K`, partition `x_rot` into contiguous blocks of width `b_a8 = min(128, largest_pow2_divisor(K))` (`128` for all standard dimensions `K % 128 == 0`, `K / 128` blocks per token).
- Each block `j` computes its own FP32 symmetric scale `scale[j] = max(|x_rot[j]|, 1e-8) / 127.0` and quantizes `a[j] = clamp(round(x_rot[j] / scale[j]), -127, 127)`.
- **Zero extra weight bytes:** Activation scales are computed dynamically at runtime; stored weight records keep pure `±1` Hadamard signs (`rot_in`, `rot_out` explicitly recorded per tensor) with no per-channel input scales (`s_in`).
- **Exact multi-node TP invariance:** Because every 128-channel block has its own scale and TP-sharded inputs use `rot_in <= 128`, quantized activations and scales are bit-identical across `TP=1, 2, 4, 8` (whenever `128` divides `K / TP`).

Frozen FITQ `1.0` checkpoints (`meta.snapshot = "1.0"`) retain whole-token `A8` (`FORMAT.md §9.2`) for backward compatibility.

---

## 5. Encoder Options (Non-Format-Breaking)

- **Cyclic multi-start (`--starts 1|2|4`):** Runs `starts` phase-aligned cyclic roll starts (`roll0 % 4 == 0`) per tile and stores the minimum-MSE valid tail-biting ring. FITQ `2.0-dev` defaults to `--starts 2` (`--starts 1` under `--quality fast`; `--starts 4` available as an explicit opt-in). Container layout, stream format, and decoder math are identical for any `--starts` (while payload bytes reflect the lower-MSE ring).

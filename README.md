<h1 align="center">FITQ — Fewest-Instruction Trellis Quantization</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a></sub>
  <br>
  <sub><b>Smaller. Faster. Sharper. Everywhere.</b></sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/FITQ%20Spec-v1%20(CC%20BY%204.0)-D97706?style=for-the-badge" alt="FITQ Specification v1 (CC BY 4.0)" height="28" /></a>
  <a href="docs/FORMAT_2_DEV.md"><img src="https://img.shields.io/badge/FITQ%202.0--dev-Working%20Draft-2563EB?style=for-the-badge" alt="FITQ 2.0-dev Working Draft" height="28" /></a>
</p>

<p align="center">
  <img src=".github/fitq-hero.webp" alt="FITQ — Fewest-Instruction Trellis Quantization" width="100%" />
</p>

**FITQ** is an open, engine-agnostic, hardware-portable weight format for large dense and Mixture-of-Experts (MoE) language models. One sharded `safetensors` FITQ checkpoint is designed to run natively across modern GPUs and unified-memory accelerators — built from first principles so any inference engine and any vendor's 8-bit integer matrix units can push both single-user decode and long-context prefill right up to silicon rooflines.

This repository contains the **FITQ** format specifications (frozen `1.0` in [`FORMAT.md`](FORMAT.md) and the pre-freeze `2.0-dev` working draft in [`docs/FORMAT_2_DEV.md`](docs/FORMAT_2_DEV.md)), normative C99 reference decoders and test-vector checkers (`check_spec.py` & `check_spec_20.py`), independent Python + NumPy reader (`reader2/`), binary conformance vectors, official AI agent skill ([`SKILL.md`](SKILL.md)), **and the open-source FITQ converter (`fitq` Python package + fused CUDA / ROCm HIP / Apple Metal trellis encoders)** for quantizing dense and MoE Hugging Face models into verified checkpoints.

> **FITQ `2.0-dev` Working Draft Status:** This branch targets the upcoming **FITQ 2.0** specification ([`docs/FORMAT_2_DEV.md`](docs/FORMAT_2_DEV.md), standard sharded Hugging Face `safetensors` + `fitq_manifest.json`, `meta.snapshot = "2.0-dev"` until freeze): unified **15-code** `fq0p5`..`fq6` ladder (`0.50–6.00 bpw` + `plain8`), unconditional FP32 linear row scales, block-128 dynamic `A8` activations, `input-major` tile order, `256 B` tensor / `16 KiB` shard zero-copy alignment, anti-fragile equal-domain + 3-step neighbouring-width MoE allocation, zero-sensitivity structural allocation on pure dense models, fused `V16`/`V8`/`V4` CUDA/HIP/Metal encoders (`--starts 1` default), and the redesigned `fitq convert` CLI + [`SKILL.md`](SKILL.md). Frozen FITQ 1.0 ([`FORMAT.md`](FORMAT.md), `.fitq` container version `1`) remains unchanged and fully supported via `--format 1.0`.

> **Early-format note:** FITQ is brand new. First-generation inference kernels (launching first in TensorFold) have been hardware-tested and tuned on **NVIDIA Ampere (`sm_80` / `sm_86`)** so far. Newer NVIDIA architectures (`sm_89`–`sm_120`) and **Apple Silicon (`Metal`)** inference backends are early/experimental, and **AMD, Intel, Vulkan, and fast CPU** inference backends do not exist yet. The **converter** runs on NVIDIA CUDA (`sm_80+`), AMD ROCm/HIP (`RDNA3`/`RDNA4` Wave32), and Apple Silicon (`MPS`). See [Current Implementation Status](#current-implementation-status) below.

---

## Why FITQ?

Scalar quantization formats (like GGUF K-quants, GPTQ, or AWQ) are fast to unpack, but leave significant model quality on the table below 4 bits per weight. Trellis quantization preserves far more accuracy per bit, yet existing trellis formats pay a heavy runtime tax: high per-weight decode instruction counts or shared-memory lookup tables that stall ALUs, exhaust registers, and bottleneck high-bandwidth GPUs or Apple Silicon.

FITQ removes that tradeoff by compounding four format-level advantages:

1. **Fast, branchless, lookup-table-free unpacking (`< 1` op/weight at 3-bit, `~0.5–2` ops across `0.5–6` bits):**
   Every FITQ trellis code decodes `4`, `8`, or `16` weights per step using only 32-bit integer arithmetic — zero lookup tables, zero shared-memory bank conflicts, and no vendor-specific unpack instructions (compare `5.26` ops/weight in EXL3). Decode instructions hide cleanly behind memory loads, keeping single-stream weight reads at or near the memory-bandwidth roofline even on HBM GPUs and modern high-bandwidth Apple Silicon.
2. **Direct `INT8` output (`2×` matrix-unit compute across every major GPU vendor, virtually lossless vs. `BF16`):**
   Instead of dequantizing weights back to `FP16`/`BF16`, FITQ unpacks straight into packed `INT8` ready for native 8-bit integer matrix multiplication — where NVIDIA Tensor Cores (`mma.sync`), Apple Silicon `Metal 4` matrix units, AMD RDNA 4 / CDNA (`WMMA` / `MFMA`, e.g. `Radeon AI PRO R9700`: `383` INT8 TOPS vs `191` FP16 TFLOPS), and Intel `Xe2` (`XMX`, e.g. `Arc Pro B70`: `367` INT8 TOPS vs `183.5` FP16 TFLOPS) all deliver **2× higher throughput** than `FP16`/`BF16`. Because FITQ applies Hadamard rotations to spread outlier channels evenly across every vector, `INT8` matrix math (`A8`, block-128 in FITQ 2.0) is virtually lossless compared to `BF16` — doubling matrix compute headroom on prefill, multi-user concurrency, and speculative verify batches without giving up quality.
3. **Fine-grained mixed precision (`0.50–6.00 bpw` + `plain8` / `int8row` / `exact`):**
   FITQ 2.0 expands the unified `u8` trellis ladder to **15 codes** (`fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`, `fq6`, plus `plain8`), with unconditional FP32 linear row scales and baked-in Hadamard rotations. Every linear layer and individual MoE expert receives the bit-width its sensitivity warrants — shrinking active weight reads for faster single-user decode while freeing VRAM for longer context windows and more concurrent streams.
4. **Standard sharded `safetensors`, self-verifying integrity & generic speculative drafters:**
   FITQ 2.0 writes **standard Hugging Face sharded `model-0000k-of-0000n.safetensors` + `model.safetensors.index.json` + compact `fitq_manifest.json`** (`256`-byte header/tensor alignment and `16 KiB` shard padding for zero-copy Apple Silicon / unified-memory `mmap`, `--shard-gb auto` default `4 GiB`), with per-tensor SHA-256 digests, a layout-invariant `weights_sha256`, and byte-exact verification over `config.json`, tokenizer files, and `LICENSE`. Companion drafters pair generically by `(model_type, config_sha256)` across every bitrate of the same base model.

<p align="center">
  <img src=".github/fitq-why-fast.webp" alt="Why FITQ Is Fast — 5.4x fewer decode ops, direct INT8" width="100%" />
</p>

---

## Format Performance Ceiling (vs. EXL3 & FP16 Trellis Formats)

FITQ's primary performance comparator is **EXL3 and other `FP16`-output trellis quantization formats**. Independent of early first-generation kernels, FITQ's `~5.4×` lower unpack instruction count and direct `INT8` output raise the format-level ceiling across **prefill, high-concurrency multi-user decode, speculative verify batches, and single-user decode** (calculated from published chip specs and `sm_80` SASS counts):

<p align="center">
  <img src=".github/fitq-ceiling.webp" alt="FITQ Format Performance Ceiling vs EXL3 and FP16 trellis formats across NVIDIA, AMD, Intel, and Apple Silicon" width="100%" />
</p>

| Hardware Class | Format Ceiling Advantage vs `EXL3` / `FP16` Trellis Formats | Underlying Silicon Math |
|---|---|---|
| **Desktop GPUs (NVIDIA, AMD, Intel)** | **`2.0×`** prefill, multi-user concurrency & speculative decode matrix-compute ceiling | Direct `INT8` matrix units vs `FP16` trellis dequant: `RTX 4090` (`660` vs `330`), `RTX 3090` (`284` vs `142`), AMD `Radeon AI PRO R9700` (`383` vs `191`), Intel `Arc Pro B70` (`367` vs `183.5` INT8 TOPS vs FP16 TFLOPS); `1u` decode stays bandwidth-bound where tighter bits/weight cuts VRAM reads |
| **High-Bandwidth HBM GPUs (`CMP 170HX` / `A100`)** | **`1.63×–2.18×`** higher 3-bit single-stream decode ceiling + **`2.0×`** prefill & multi-user decode matrix peak | `sm_80` SASS decode roofline (`1.55` vs `5.83` total ops/wt): FITQ saturates **`100%` of HBM** while `EXL3` stalls on ALU at **`46%`** (`CMP 170HX`, `180 W`) and **`62%`** (`A100 80 GB`), while high-concurrency & speculative verify batches also gain **`2.0×`** `INT8` Tensor Core headroom |
| **Apple Silicon (`M5 Max` / `M5 Ultra`, `Metal 4`)** | **`~2.0×`** prefill & multi-user decode `INT8` matrix peak + full **`1,228 GB/s`** 3-bit single-user decode headroom | `< 1` unpack op/weight stays well inside the `~4.85` lane-ops/weight ALU budget at `1,228 GB/s`, where `~5+` ops/weight `FP16` trellis formats hit an ALU wall |

*(These are theoretical format ceilings, not measured performance on every chip — see [Current Implementation Status](#current-implementation-status) below for which backends are hardware-tested today.)*

---

## Conversion Speed Highlights (FITQ `2.0-dev` Converter)

FITQ 2.0 ships fused CUDA trellis encoders (`V16`/`V8`/`V4`) with `0` register spills, auto-routed CPU-BLAS FP64 Cholesky prefetching for `1/64`-FP64 consumer and workstation GPUs, Triton lower-triangle SYRK, cross-layer multi-GPU pipelining, 1-Backward-Pass Fisher sensitivity, and `--fast-conversion` half-width beams (`--starts 1` default):

| Hardware | Conversion Speed Highlight | Status |
|---|---|---|
| **`1× NVIDIA RTX PRO 6000` (`96 GB`, `sm_120`, `1/64` FP64)** | Fused CUDA encoders hit **`114K` tiles/s** (`3.20 bpw` MoE mix, `1.99×` speedup) and **`98.5K` tiles/s** (`2.00 bpw` mix); `256`-expert MoE LDLQ **`33.5–36.6 ms/expert`** (`1.93–2.04×` faster); `100%` of `17,408×17,408` FP64 Cholesky latency hidden behind GPU LDLQ. | Kernel & layer timings `[measured]` |
| **`1× NVIDIA GeForce RTX 3090` (`24 GB`, `sm_86`, `1/64` FP64)** | All 15 fused encoders run at **`14.9K–62.2K` tiles/s** (`+4–17%` from `99 KiB` SMEM occupancy tuning, `0` register spills, `0` `compute-sanitizer` errors); Triton SYRK **`3.77–4.82×`** faster than cuBLAS on BF16 Gram matrices; overlapped CPU-BLAS FP64 Cholesky prefetcher hides **`97.2%`** of `17,408×17,408` Cholesky latency (`1.40×` faster wide dense triad: `47.9 s → 34.3 s`, `12.54 GiB` peak reserved VRAM inside `24 GB`); `32`-expert MoE chunk `gate_up` **`9.22 s`** / `down` 2-sided **`5.30 s`** (`<= 4.21 GiB` reserved VRAM). | `[measured]` |
| **`4× Datacenter sm_80` (`64 GB` HBM2e, `180 W`, `1/2` FP64)** | Full 40-layer `35B-A3B` MoE `3.20 bpw` (`starts=1`, 1-Bwd Fisher + 2-sided `H_out`): **`58.8 min`** E2E (`41.7 min` convert + `5.0 min` `H_out`, `verify` **`33 s`**, `84`-doc `eval` **`4.9 min`**). Passing `--fast-conversion` keeps 1-Bwd Fisher + 2-sided `H_out` while using half-width beams at `< 0.5%` quality cost. | 40L E2E `[measured]` |

---

## Proven Results (No Fine-Tuning)

Evaluated head-to-head against published baselines by forward KL divergence against exact `BF16` references, strictly external one-shot validation (`240` external documents), and live execution benchmarks:

<p align="center">
  <img src=".github/fitq-quality.webp" alt="FITQ Quality Head-to-Head vs EXL3 and TFQ3" width="100%" />
</p>

- **`Qwen3.8-Flash-Next` (`114.09 GB` vs `EXL3` at `114.19 GB` — equal disk size):**
  `-15.8%` lower overall forward KL across `7 / 7` domain types and `-16.2%` overall (`-19.0%` per-document average) across `6 / 6` external domains (`182 / 240` item wins, `-38.2%` fewer high-confidence token flips at `p ≥ 0.90`), while hitting `81.10%` on `MBPP+`, `80.41%` on `BFCL v3` (`+0.59 pp` over BF16), and `90.66%` on `GPQA Diamond 64K` `[measured]`.
- **`Inkling-2-Mini` (`15.90 GB` vs `TFQ3` at `16.76 GB` — `5.1%` smaller):**
  `-26.9%` lower overall forward KL across `6 / 6` open domains and `-14.7%` across `6 / 6` external domains (`217 / 240` wins, `98.40%` top-1 agreement), ranking #1 on both `MBPP+` (`75.75%`) and `BFCL v3` (`78.05`) `[measured]`.

Full benchmark receipts, model cards, and serving recipes (launching first on TensorFold) are published alongside releases — follow [@Morrowmake](https://x.com/Morrowmake) for updates and new model drops.

---

## Current Implementation Status

| Target / Component | Status | Notes |
|---|---|---|
| **FITQ Converter (`fitq probe \| plan \| collect \| convert \| self-calib \| heal \| verify \| eval \| eval-compare \| drafter`)** | **Active (`2.0-dev`) & tested** | Open-source Apache-2.0 Python package with fused NVIDIA CUDA (`sm_80+`: Ampere, Ada, Hopper, Blackwell), Apple Silicon Metal (`MPS`, `pip install -e ".[mps]"`), and AMD ROCm / HIP (`RDNA3` / `RDNA4` Wave32) trellis encoders; clean 4-knob `fitq convert` CLI (`--bpw`, `--fast-conversion`, `--personalize`, `--calib`) + official [`SKILL.md`](SKILL.md); standard sharded `safetensors` + `fitq_manifest.json` (`--shard-gb auto`), FP32 linear scales, block-128 `A8`, equal-domain + 3-step neighbouring-width 1-Bwd Fisher sensitivity (MoE) / structural fast allocation (pure dense), opt-in `+0 B` `fitq heal`, multi-GPU sharding, auto CPU-BLAS FP64 Cholesky prefetch, and automatic generic Hugging Face dense & MoE support. |
| **Normative C99 decoders (`check_spec.py` & `check_spec_20.py`) & Python reader (`reader2/`)** | **Tested** | Frozen `1.0`: `19 / 19` vectors + `3 / 3` golden files pass (`check_spec.py --plant-fault` RED). Draft `2.0-dev`: `19 / 19` vectors (all 15 `fq` codes + 4 short rings), signed-`i8` factored-`centre`, block-128 `A8` ties, and sharded container v2 pass (`check_spec_20.py --plant-fault` RED). (`reader2/` covers frozen `1.0`; v2 reader support follows format freeze.) |
| **NVIDIA CUDA Serving — Ampere (`sm_80` / `sm_86`)** | **Hardware-tested & tuned (FITQ 1.0)** | First-generation FITQ 1.0 kernels live in TensorFold; verified by contract tests, sanitizers, and live serving benchmarks. FITQ 2.0 serving kernels follow format freeze. |
| **NVIDIA CUDA Serving — Ada / Hopper / Blackwell (`sm_89` / `sm_90` / `sm_120`)** | **Converter hardware-tested · Serving early** | FITQ 2.0 **converter** is hardware-tested and tuned on Blackwell (`sm_120`, RTX PRO 6000) and Ampere (`sm_80`/`sm_86`). Serving kernels are not yet tuned for Ada, Hopper, or Blackwell. |
| **Apple Silicon (`Metal`)** | **Converter released · Serving experimental** | Bit-exact Metal trellis **converter** (`pip install -e ".[mps]"`) covers all 15 FITQ 2.0 codes (`5/5` shaders) and FITQ 1.0. Serving Metal shaders are experimental. |
| **AMD (`ROCm` / RDNA 3–4), Intel (`Xe2`), Vulkan, fast CPU** | **ROCm Wave32 converter shipped · Serving not yet implemented** | AMD ROCm / HIP Wave32 (`RDNA3`/`RDNA4`) **converter** backend supports FITQ 1.0 and FITQ 2.0 (`<= 48 KiB` SMEM; CDNA Wave64 refused explicitly). Contributions and third-party engine ports are very welcome. |

---

## Format at a Glance (FITQ `2.0-dev` vs. Frozen `1.0`)

- **Standard sharded `safetensors` container (`version = 2`, [`docs/FORMAT_2_DEV.md`](docs/FORMAT_2_DEV.md)):** Standard Hugging Face `model-0000k-of-0000n.safetensors` + `model.safetensors.index.json` + canonical `fitq_manifest.json` (plus a tiny `quantization_config` pointer in `config.json`), `input-major` (`[K/16, N/16]`) tile order, `256`-byte tensor alignment & `16 KiB` shard padding for zero-copy `mmap`, `meta.a8_block_size = 128`, `meta.required_features` (hard-fail if unknown), and layout-invariant `meta.weights_sha256`. Frozen FITQ 1.0 (`version = 1`, `.fitq` binary container, [`FORMAT.md`](FORMAT.md)) remains unchanged and supported via `--format 1.0`.
- **Six orthogonal storage kinds:**
  - `packed` — Hadamard-rotated trellis-coded linear matrices (`fq0p5`–`fq6` on v2 with unconditional **FP32** `s_row`; `t2`–`t6` on v1 with FP16 `s_row`)
  - `packedrow` — row-wise trellis-coded lookup tables (`d % 32 == 0`; `d % 64 == 0` for `V=16`; FP16 per-row `scale`)
  - `plain8` — Hadamard-rotated 8-bit linear matrices (**FP32** `s_row` on v2; FP16 on v1)
  - `int8row` — 8-bit per-row lookup tables (embeddings, n-gram/PLE host tables, 2D vision projections; FP16 `scale`)
  - `exact` — unmodified tensors in original dtype (norms, routers, small gates)
  - `signs` — packed ±1 sign vectors for input and output Hadamard rotations
- **Unified 15-code `fq` ladder (`0.50–6.00 bpw`):** `fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`, `fq6` — all decoding unsigned `u8` weights (`0..240`) with pure 32-bit integer arithmetic and zero lookup tables (plus `plain8` at `8.00 bpw`).
- **Sharding (`--shard-gb auto`):** Standard `4 GiB` `model-0000k-of-0000n.safetensors` shards grouped cleanly for Hugging Face / Xet deduplication (`--shard-gb 0` emits a single `model.safetensors`), preserving identical `weights_sha256` across single-file and sharded layouts.

---

## Repository Contents

| Path | Description |
|---|---|
| [`fitq/`](fitq/) | Open-source FITQ Python package (`fitq probe`, `fitq plan`, `fitq convert`, `fitq self-calib`, `fitq verify`, `fitq eval`, `fitq eval-compare`, `fitq drafter`), fused CUDA / ROCm HIP / Apple Metal trellis encoders, two-sided `H_in`/`H_out` LDLQ, sensitivity & Smart MoE allocation, and model plugins |
| [`SKILL.md`](SKILL.md) | Official AI coding-agent skill for planning, converting, monitoring, verifying, and evaluating FITQ 2.0 checkpoints across CUDA, ROCm, and Apple Silicon |
| [`docs/FORMAT_2_DEV.md`](docs/FORMAT_2_DEV.md) | Living working draft specification for **FITQ 2.0** (container v2, 15-code `fq0p5..fq6` ladder, FP32 linear scales, block-128 `A8`, drafter pairing, sharded storage) |
| [`docs/CONVERTING.md`](docs/CONVERTING.md) | End-to-end converter guide: personalized quantization (`--personalize`), `--fast-conversion`, `--calib`, `--role-widths`, held-out `fitq eval`, hardware sizing, and adding new model architectures |
| [`FORMAT.md`](FORMAT.md) | Frozen **FITQ 1.0** binary specification, seven `t2`–`t6` code types, normative C99 reference decoder, and 19 test vectors |
| [`check_spec_20.py`](check_spec_20.py) | Standalone C99 reference decoder & container v2 conformance checker (`19` vectors + signed-`i8` + block-128 `A8` + sharded `weights_sha256` + `--plant-fault` RED control) |
| [`check_spec.py`](check_spec.py) | Extracts and compiles the frozen FITQ 1.0 C99 decoder from `FORMAT.md` (`19` vectors + `--plant-fault` RED control) |
| [`reader2/`](reader2/) | Independent Python 3 + NumPy reader for frozen FITQ 1.0 written directly from `FORMAT.md` |
| [`vectors/`](vectors/) | Binary FITQ 1.0 conformance files (`rows.fitq`, `ends.fitq`, `drafter.fitq`) and `EXPECTED.json` |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Repository map, 2-file model plugin guide (`@register_family`, `@register_router`), source-format registry, and test checklist |
| [`tests/`](tests/) | Spec, format, allocator, CLI, sharding, and CUDA/HIP/Metal bit-exactness test suite |
| [`LICENSE`](LICENSE) / [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) | Apache-2.0 licence for code/scripts; CC BY 4.0 licence for specs and test vectors (`Copyright 2026 Morrowmake`) |

---

## Quantizing Your Own Models (`fitq` Converter)

Requirements for GPU conversion: Python 3.10+ with either:
- **NVIDIA CUDA (Linux):** CUDA toolkit (`nvcc`) and an Ampere or newer GPU (`sm_80+`: RTX 30/40/50 series, RTX PRO 6000, CMP 170HX, A100, H100, B200).
- **AMD ROCm / HIP (Linux):** ROCm toolkit (`hipcc`) with a PyTorch ROCm build on a Wave32 GPU (`RDNA3` / `RDNA4`; CDNA Wave64 GPUs are not supported and are refused explicitly).
- **Apple Silicon (macOS):** Metal (`MPS`) via `pip install -e ".[mps]"`.

Encoder kernels JIT-compile automatically on first run into `~/.cache/fitq/torch_ext`.

### Install

```bash
git clone https://github.com/Morrowmake/fitq.git
cd fitq
pip install -e ".[cuda]"   # NVIDIA CUDA or AMD ROCm/HIP (with ROCm PyTorch)
# or on Apple Silicon:
# pip install -e ".[mps]"
```

*(For CPU-only probing, planning, verification, and container reading without PyTorch/CUDA: `pip install -e .`)*

> **Optional (hybrid linear-attention / DeltaNet / Mamba models):** Conversion works out of the box via PyTorch's reference fallback,
> but installing fast Triton/CUDA kernels significantly speeds up linear-attention/SSM layers during `H_out`, sensitivity probing, and activation capture:
> `pip install flash-linear-attention causal-conv1d`
>
> **ROCm:** install `flash-linear-attention` without dependencies so pip cannot replace the ROCm PyTorch wheel:
> `pip install --no-deps flash-linear-attention fla-core einops` (verified on RX 7800 XT / `gfx1101`, ROCm 7.2, Triton 3.8, `fla` 0.6.1 on GatedDeltaNet blocks: ~1.9× faster bf16 forward+backward at half the memory; `causal-conv1d` is CUDA-only).

### Using FITQ with AI Coding Agents (`SKILL.md`)

This repository ships an official agent skill at [`SKILL.md`](SKILL.md) (standard YAML frontmatter + workflow). Point your coding agent at `SKILL.md` (or install it into your agent's skills folder) to get automatic `< 2 s` hardware discovery via `fitq probe --json`, zero-weight-load sizing menus via `fitq plan <MODEL> --json`, plain-English bitrate, personalization, vision/table, and TP guidance, live GPU/RAM/disk monitoring, and full `fitq verify` + `fitq eval` ship gates.

### 1. Probe hardware & preview a bitrate menu (no GPU load)

```bash
# Detect GPUs, FP64 tier (1/2 datacenter vs 1/64 consumer/workstation), RAM, /dev/shm, disk & compilers (< 2 s)
fitq probe

# Print a full FITQ 2.0 bitrate menu (2.0..5.0 bpw: GPU weights, host tables, disk size & hardware-calibrated ETAs)
fitq plan Qwen/Qwen3-8B

# Or target an exact bitrate, GPU size, or serving VRAM + context window
fitq plan Qwen/Qwen3-30B-A3B --bpw 3.5
fitq plan Qwen/Qwen3-30B-A3B --size 14G
fitq plan Qwen/Qwen3-30B-A3B --vram 24G --cards 1 --context 64k --kv-dtype q8
```

### 2. Convert a model end-to-end (`fitq convert`)

**Personalized quantization in two lines:**

```bash
fitq collect -o sessions.jsonl
fitq convert MODEL OUT --bpw 3.2 --personalize sessions.jsonl
```

`fitq convert MODEL OUT` keeps the 4 everyday knobs front-and-center in `--help` (`--bpw`/`--size`, `--fast-conversion`, `--personalize FILE`, `--calib FILE`, plus `--gpus`, `--shard-gb`, `--eval`, `-y`; run `fitq convert --help-all` for opt-in `--heal`, `--max-expert-codes 1|2|3`, and advanced flags; `fitq quantize` is a full alias):

```bash
# Default quality-first conversion (1-Bwd Fisher sensitivity, 2-sided H_out, auto 4 GiB sharding > 8 GiB, all visible GPUs)
fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --bpw 3.5

# Target a GPU weight size with faster half-width beams (< 0.5% quality cost) + automatic verify & eval
fitq convert /path/to/My-MoE ./My-MoE-FITQ-14G --size 14G --fast-conversion --eval

# Bring your own general calibration data + personalize to your sessions + opt-in +0 B healing
fitq convert /path/to/My-MoE ./My-MoE-FITQ-2.5bpw --bpw 2.5 --calib ./my_calib.jsonl --personalize sessions.jsonl --heal --eval -y

# Advanced: uniform routed experts per MoE layer (--max-expert-codes 1|2|3)
fitq convert /path/to/My-MoE ./My-MoE-FITQ-3.2bpw --bpw 3.2 --max-expert-codes 1 --eval -y

# Manual per-role width shortcut (auto-skips sensitivity, no --bpw needed, keeps full LDLQ rounding)
fitq convert /path/to/My-MoE ./My-MoE-FITQ-6core-4exp --role-widths core=6,experts=4
```

Everyday & key advanced options:
- **Targets (`--bpw` / `--size` / `--role-widths`):** `--bpw B` (`0.5..8.0` on `2.0-dev`, `2.0..8.0` on `1.0`), `--size 14G` (target GPU weight size; host tables shown separately), or `--role-widths core=6,experts=4` (MoE) / `core=6,mlp=4` (Dense) to pin every role directly (`core` expands to `attn`, `linear_attn`, `shared`, `mlp`; omits `--bpw` and skips sensitivity automatically). Advanced `--vram SIZE --context TOK [--cards N] [--parallel tp|pp]` planning (including asymmetric comma-separated `--vram 32G,24G`) is also supported.
- **Quality-first default & MoE expert cap (`--max-expert-codes 1|2|3`, `--starts 1` default):** 1-Bwd Fisher sensitivity + 2-sided `H_out` + up to 3 routed-expert widths per MoE layer by default (`--max-expert-codes 3`). Pass `--max-expert-codes 1` in `--help-all` for uniform routed experts per MoE layer while keeping full cross-layer sensitivity allocation.
- **Personalized quantization (`--personalize FILE`):** boosts precision toward experts exercised by your own sessions/logs/text (`fitq collect -o sessions.jsonl`) on top of general calibration, bounded by a safe 2-step floor (`--max-expert-codes 2` by default; override with `--max-expert-codes 1|2|3`). Combines freely with `--calib FILE`, `--fast-conversion`, and `--heal`.
- **Faster conversion (`--fast-conversion`):** keeps 1-Bwd Fisher sensitivity and 2-sided `H_out` while using half-width search beams (`< 0.5%` quality cost).
- **Bring-your-own general calibration (`--calib FILE`, repeatable):** replaces the built-in offline **v4 7-domain corpus** (`6,947` permissive-license records across `agentic`, `code`, `chat`, `multilingual`, `stem`, `long_context`, `structured`) with `--pack-mode single-doc` (zero cross-document seam contamination) and automatic MoE expert coverage sizing. Accepts `.jsonl`/`.jsonl.gz`, `.txt`/`.txt.gz`, directories, `domain=file.jsonl`, pre-packed dirs, or `hf:<dataset>[:<subset>[:<split>]]`.
- **Optional `+0 B` healing (`--heal` / `fitq heal`):** opt-in FP32 row-scale KL healing (recommended when base KL `>= 0.06`, i.e. Dense `<= 3.5 bpw` or MoE `<= 2.75 bpw`).
- **Multi-GPU & sharding (`--gpus auto`, `--shard-gb auto`):** `--gpus auto` shards sensitivity, Smart MoE routing, `H_out`, and conversion across all visible GPUs (auto-detecting CUDA / ROCm / Apple MPS); `--shard-gb auto` writes dedup-friendly `4 GiB` storage-group shards on `> 8 GiB` FITQ 2.0 models (pass `--shard-gb 0` for a single `model.fitq` file).
- **Special blocks & TP safety (`--help-all`):** `--vision int8|exact|omit` (`int8` default), `--mtp keep|omit` (`keep` default; override with `--mtp-code fq5|asshipped`), `--table int8row|fq2..fq6|exact` (`int8row` default; `--table fq6` or `fq4` saves `25–30 GB` of host RAM/disk on large PLE/n-gram models), `--embedding int8row|fq2..fq6|exact`, `--head plain8|fq6|exact`, `--prefer-speed` / `--max-codes N`, and universal multi-node TP compatibility by default (`--single-node` opt-in strictly for 1-GPU non-TP deployments).
- **Cryptographic crash-resume & memory bounds:** every stage checkpoints atomically into `<out>.work` keyed by a SHA-256 plan signature; if interrupted (Ctrl-C, reboot, or stop), re-running the exact same command resumes cleanly from the last completed stage or layer and deletes `<out>.work` once `fitq verify` passes. `--offload-experts auto` streams `mmap` expert chunks for giant MoE layers automatically, and `--low-disk` / `--max-ram` bound storage and host RAM.
- **Supported architectures:** standard Hugging Face dense and MoE CausalLM models (`llama`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_5`, `qwen4_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `phi3`, `olmoe`, `deepseek_v3`, `inkling2_loop`, `glm5_next`, etc.) work out of the box, alongside dedicated plugins for **`Tencent Hy4-Flash`** (`hy_v4_flash`), **`Amazon-FMR/Ergo`** (`ergo`: BF16 / MXFP8 / MXFP4), and **`DeepSeek-V4.1-Flash`** (`deepseek_v41`: FP8 `[32,32]` + FP4 experts, shared KV/indexer, Engram host-RAM n-gram tables, 4-stream hyper-connections). Pass `--trust-remote-code` for checkpoints with custom Hub modeling code, or see [`CONTRIBUTING.md`](CONTRIBUTING.md) to add a 2-file plugin.

### 3. Optional: generate on-policy self-calibration data (`fitq self-calib`)

> **Important — UNQUANTIZED original model only:** Always point `fitq self-calib` at the **UNQUANTIZED original model (`BF16` / `FP16`)** served with its **model-card sampling settings** — **never** a quantized checkpoint.

```bash
fitq self-calib \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B \
  --temperature 0.7 --top-p 0.8 --top-k 20 \
  --out ./my_self_calib.jsonl.gz

fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --calib ./my_self_calib.jsonl.gz --bpw 3.5 --eval
```

Key flags: `--preset fast|standard|large` (`300` / `600` default / `1200` prompts from the bundled leak-disjoint `2,091`-prompt 7-domain seed bank, or explicit `--count N`), `--external-anchor 0.35`, `--thinking-mix`, `--max-think-chars 4800`, `--turns 1|2`, `--resume`, and `--prompts`.

### 4. Verify integrity, measure held-out quality & convert a drafter

```bash
# Verify header signature, per-tensor SHA-256 digests, finite FP32/FP16 scales, shard layout & native TP safety
fitq verify ./Qwen3-8B-FITQ-3.5bpw

# Measure Forward & Reverse KL, Equal-Domain Macro KL, Doc Median KL, Top-1/Top-5, HC flips, perplexity & BF16 noise floor
# (defaults offline to the strictly disjoint v4 7-domain dual-pass eval: 72 @ 4K + 12 @ 16K = 84 docs;
#  use --preset full for 420 docs [20/sub-domain], --gpus auto for bit-exact multi-GPU sharding, --sim-tp N for TP simulation)
fitq eval Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --gpus auto --out ./eval_report.json

# Paired statistical comparison (paired bootstrap 95% CIs + exact Wilcoxon signed-rank test on per-row KL)
fitq eval-compare ./eval_a.json ./eval_b.json --out ./compare.json

# Convert a standalone speculative drafter (defaults to unrotated plain8 on 2.0-dev; pairs generically across all bitrates)
fitq drafter /path/to/DFlash2 ./Qwen3-8B-FITQ-3.5bpw ./DFlash2-FITQ
```

For complete walkthroughs, personalized quantization, calibration details, and adding new model architectures, see [`docs/CONVERTING.md`](docs/CONVERTING.md).

---

## Format Spec & Conformance Checks (CPU Only)

Requirements: Python 3.10+, a C99 compiler (`cc`), and `numpy` (plus `torch` for `check_spec_20.py`).

### 1. Verify FITQ `2.0-dev` C99 decoder, 19 vectors, block-128 `A8` & container v2

```bash
python3 check_spec_20.py
python3 check_spec_20.py --plant-fault   # MUST exit non-zero on planted 1-bit fault
```

### 2. Verify frozen FITQ `1.0` C99 decoder (`FORMAT.md`), 19 vectors & `reader2`

```bash
python3 check_spec.py FORMAT.md
python3 check_spec.py --plant-fault FORMAT.md

python3 reader2/fitq_golden.py --vectors FORMAT.md
python3 reader2/fitq_golden.py --check vectors/EXPECTED.json
python3 reader2/fitq_read.py vectors/rows.fitq --list
```

---

## Implementing FITQ in Your Engine

Everything an inference engine needs to load, verify, and decode FITQ files is self-contained in [`FORMAT.md`](FORMAT.md) (frozen `1.0`) and [`docs/FORMAT_2_DEV.md`](docs/FORMAT_2_DEV.md) (working draft `2.0-dev`):

1. Parse the 16-byte prefix and canonical JSON header (`version = 1` or `2`), verify `meta.signature`, `meta.source_files`, `meta.required_features` (hard-fail on unknown features), and per-tensor SHA-256 digests (across single-file or `*.fitq.shard` payloads).
2. Implement the integer trellis decoders (`V16`/`V8`/`Q2`/`Q3`/`Q4` on FITQ 2.0 via `check_spec_20.py`; `t2`–`t3` & `t3p5`–`t6` on FITQ 1.0 via `check_spec.py`) using the factored-`centre` epilogue and signed-`i8` lowering (`q ^ 0x80` only when `centre >= 64`).
3. Support Hadamard unrotation, block-128 dynamic `A8` (`meta.a8_block_size`), `plain8`, `int8row`, `packedrow`, and generic `(model_type, config_sha256)` drafter pairing.

FITQ is completely engine-agnostic — nothing in the container format, header schema, or trellis decoders depends on any specific runtime. Additional engine integrations (`llama.cpp`, `vLLM`, `SGLang`, `MLX`, and others) are very welcome.

---

## Licences

- **Specifications (`FORMAT.md`, `docs/FORMAT_2_DEV.md`) and test vectors (`vectors/`):** Creative Commons Attribution 4.0 International ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0)), `Copyright 2026 Morrowmake`.
- **Converter package (`fitq/` code and CUDA/HIP/Metal encoders), reference C99 decoders (`check_spec.py`, `check_spec_20.py`), `SKILL.md`, and `reader2/`:** Apache License 2.0 ([`LICENSE`](LICENSE)), `Copyright 2026 Morrowmake`.
- **Bundled default corpora & prompt seed bank (`fitq/text/*.jsonl.gz`):** Third-party open datasets under their respective upstream permissive licenses (`Apache-2.0`, `CC-BY-4.0`, `ODC-BY-1.0`, and `MIT`/`BSD`/`ISC`). See [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md) for full provenance, attribution notices, and license terms.

### Attribution & Citing

If you redistribute, adapt, or port FITQ codebooks, quantization methods, or encoder/decoder implementations, please retain the attribution in [`NOTICE`](NOTICE) (per Apache-2.0 §4(d)) and [`CITATION.cff`](CITATION.cff):

> `Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.`

---

## Special Thanks

Developing and validating **FITQ** required a huge amount of GPU time across real hardware. A sincere thank you to [@iotapi322](https://x.com/iotapi322), [@CarlSandburg19](https://x.com/CarlSandburg19), [@blockshieldcom](https://x.com/blockshieldcom), [@ashxhart](https://x.com/ashxhart) and [@MiguelCamba](https://x.com/MiguelCamba) for generously letting us use their machines throughout development — this format genuinely would not have been possible without them.

Thank you as well to our open-source contributors — including [@jeberly](https://github.com/jeberly) (bot.dev Labs, `#12` Apple Silicon Metal MPS encoder & `#18` CUDA encoders), [@0xSandberg](https://github.com/0xSandberg) (`#20` memory-mapped expert loading & `#31` sensitivity sweep `_AttnMemo` VRAM release), [@GGZ14](https://github.com/GGZ14) (`#22` AMD ROCm/HIP backend, `#23` `--role-widths`, `#24` `--table`, `#25` `--sim-tp`, `#27` PLE/stream RAM budgeting & RO `mmap`), [@needmorevram](https://github.com/needmorevram) (`#13`/`#14` 16 GiB GPU fixes & `#15` Tencent Hy4-Flash model family), [@tpurtell](https://github.com/tpurtell) (`#32` Blackwell `sm_120`/`sm_121` accelerated fused SyAv `t2`/`t3` encoders), [@MiaAI-Lab](https://github.com/MiaAI-Lab) (`#33` batched FP64 Cholesky inverse across lockstep jobs), [@radbrad86](https://github.com/radbrad86) (`#21` `transformers>=5.27` & Qwen4 `reasoning_effort` fixes, `#28` conv1d seam masking & thinking/context controls), [@caseylamm](https://github.com/caseylamm) (`#5` asymmetric per-card `--vram` & PP stage planning), [@mattbelli](https://github.com/mattbelli), and [@shanedertrain](https://github.com/shanedertrain) — for their kernel, memory, hardware, and compatibility contributions (full details in [`NOTICE`](NOTICE) and [`CHANGELOG.md`](CHANGELOG.md)).

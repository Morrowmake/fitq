# FITQ 2.0 Converter — End-to-End User Guide

This guide explains how the **FITQ 2.0** converter works from start to finish in plain English, and walks through every common conversion scenario — from personalized quantization in two lines to a multi-GPU, sensitivity-guided conversion of a large Mixture-of-Experts (MoE) model or a brand-new architecture.

### Personalized Quantization in Two Lines

```bash
fitq collect -o sessions.jsonl
fitq convert MODEL OUT --bpw 3.2 --personalize sessions.jsonl
```

The everyday `fitq convert` CLI centers on four knobs: `--bpw` *(or `--size`)*, `--fast-conversion`, `--personalize FILE`, and `--calib FILE` (plus `--vision`, opt-in `--heal`, and advanced `--max-expert-codes 1|2|3|0` [default `3`] and `--starts 1|2|4` [default `1`] in `--help-all`).

---

## 1. How FITQ Conversion Works (No Background Needed)

### What goes in, what comes out
- **Input:** A standard Hugging Face model (either a local folder with `config.json` + `.safetensors` weights, or a Hugging Face Hub repo ID like `Qwen/Qwen3-8B`), plus calibration text.
- **Output:** A self-contained FITQ 2.0 model folder containing:
  - `model-0000k-of-0000n.safetensors` + `model.safetensors.index.json` — standard Hugging Face sharded `safetensors` (`4 GB` auto via `--shard-gb auto`, or a single `model.safetensors` with `--shard-gb 0`, `256`-byte tensor alignment & `16 KiB` shard padding for zero-copy `mmap`)
  - `fitq_manifest.json` + `fitq_manifest.json.sha256` — canonical FITQ 2.0 metadata manifest with per-tensor SHA-256 digests and layout-invariant `weights_sha256`
  - `fitq_stats.json` — per-tensor compression summary and provenance metadata
  - Byte-exact copies of `config.json` (with a compact `quantization_config` pointer), tokenizer files, chat template, and `LICENSE` (integrity-checked against the manifest on load)

### Why FITQ preserves quality at low bit-widths
Instead of rounding each weight independently on a coarse grid, the converter combines four techniques automatically:
1. **Hadamard rotations:** Before quantizing a weight matrix, FITQ rotates its rows and columns with randomized Hadamard transforms. This spreads outlier channels evenly across the matrix so extreme weights don't destroy precision for the rest of the row.
2. **Unified 15-code trellis ladder (`fq0p5`–`fq6`):** Weights are packed in `16×16` tiles (`input_major` order) using 15 lookup-table-free trellis codes (`0.50` to `6.00` bits per weight, plus `plain8` at `8.00 bpw` and unconditional FP32 linear row scales) that decode directly to `INT8` for fast inference.
3. **Calibration-guided error feedback (block LDLQ with `H_in` and `H_out`):** Real text is run through the unquantized model to measure which directions in every weight matrix matter most:
   - **`H_in` (input activations):** measures which *input* channels to a layer are most active during real text. Using only `H_in` is called **one-sided** rounding (used on routed MoE `gate_up` projections).
   - **`H_out` (output sensitivity, computed via a backward pass):** measures which *output* channels of a layer have the biggest impact on the model's final next-token predictions. Using both `H_in` and `H_out` is called **two-sided** rounding — enabled by default across dense projections and routed MoE `down_proj` (shared `[D, D]` `H_out`), and kept on **both** standard and `--fast-conversion` runs by fusing `H_out` accumulation directly into the 1-Backward-Pass Fisher pass on standard MoE models.
   - **LDLQ (block error feedback):** like GPTQ, after quantizing each 16-column block of weights, FITQ adjusts the remaining unquantized columns to cancel out the rounding error along those high-importance directions.
4. **Mixed precision:** Sensitive layers (first/last layers, attention projections, shared experts, `lm_head`, embeddings) automatically receive more bits (`fq5`, `fq6`, `plain8`, `int8row`, or `exact`), while bulk MLP or less-sensitive routed experts use tighter codes (`fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, or sub-2-bit `fq0p5`–`fq1p75` at aggressive bitrates).

### Why you don't need huge VRAM to convert a huge model
The converter streams **one decoder layer on GPU at a time**. Calibration activations are saved on host disk between layers, so a `70B` dense model or a `200B+` MoE model can be quantized on a single `24–48 GB` GPU (or faster across multiple GPUs with `--gpus auto`, the default). On `1/64`-FP64 consumer and workstation GPUs (e.g., RTX 3090 / 4090 / 5090 / RTX PRO 6000), large dense FP64 Cholesky factorizations automatically prefetch on pinned CPU-BLAS overlapped behind GPU LDLQ.

### All 9 CLI Commands at a Glance

| Command | GPU needed? | Purpose |
|---|---:|---|
| `fitq probe` | No | Detect GPUs, FP64 tier (`1/2` vs `1/64`), VRAM, host RAM, `/dev/shm`, free disk, compilers, and fast-kernel packages in `< 2 s` (`--json` for scripts/agents). |
| `fitq plan` | No | Inspect a model's headers and preview a full FITQ 2.0 bitrate menu (`2.0..5.0 bpw`), GPU weights vs. host tables, and hardware-calibrated ETAs (add `--time-probe` for a `~1–2 min` live GPU probe). |
| `fitq collect` | No | Collect, redact, deduplicate, and project-balance local coding-agent sessions (Claude, Codex, Antigravity, Pi, OhMyPi, OpenCode, or files/dirs) for `--personalize`. |
| `fitq convert` | Yes (CUDA / ROCm Wave32 / Apple MPS) | Primary end-to-end pipeline (`fitq quantize` alias): ingest text → plan / sensitivity / MoE routing → `H_out` → LDLQ convert → shard & verify (+ optional `--heal` and `--eval`). |
| `fitq heal` | Yes | Optional `+0 B` post-quantization FP32 `s_row` KL healing (standalone or via `fitq convert --heal`; supports `--personalize` with general guard and reversible `--revert`). |
| `fitq verify` | No | Independently verify `fitq_manifest.json` signature, `meta.source_files`, shard alignment, every tensor SHA-256, finite FP32/FP16 scales, and native tensor-parallel compatibility. |
| `fitq eval` | Recommended | Compare your quantized FITQ 2.0 checkpoint against the original BF16 model on held-out text (forward/reverse KL, equal-domain macro KL, doc median KL, top-1/top-5, HC flips, perplexity). |
| `fitq eval-compare` | No | Run paired statistical comparisons (paired bootstrap CIs + exact Wilcoxon signed-rank test) between two `fitq eval` JSON reports. |
| `fitq drafter` | Optional | Convert a standalone speculative drafter (e.g. DFlash2, unrotated `plain8` default) that pairs generically with any FITQ 2.0 bit-width of the same base model. |
| `fitq repair-exact` | No | Replace exact FP8/FP4 tensors that an earlier release stored as BF16 by their shipped bytes and scales, in a new folder, without converting again (`--dry-run` shows the sizes). |

> **Using an AI coding agent?** Point it at [`SKILL.md`](../SKILL.md) in the repository root for guided hardware probing, grounded bitrate planning, collaborative personal session curation, live resource monitoring, and post-conversion verification gates.

---

## 2. Installation & Hardware Requirements

### Install

```bash
git clone https://github.com/Morrowmake/fitq.git
cd fitq

# Full GPU converter (Linux + NVIDIA sm_80+ CUDA, or AMD ROCm/HIP Wave32 with ROCm PyTorch)
pip install -e ".[cuda]"

# Apple Silicon macOS (bit-exact Metal MPS trellis encoder)
pip install -e ".[mps]"

# Or CPU-only (fitq probe, fitq plan, fitq collect, fitq verify, reader2 conformance — no PyTorch/GPU required;
# check_spec_20.py additionally cross-checks the C99 decoder against FITQ's PyTorch reference)
pip install -e .
```

> **First-run encoder compile:** On the first GPU conversion, FITQ automatically JIT-compiles its CUDA/HIP trellis encoder kernels via `nvcc`/`hipcc` + `ninja` (or Metal shaders on macOS) and caches them in `~/.cache/fitq/torch_ext` (typically ~3–5 minutes in parallel on multi-core hosts, or ~8–10 minutes sequentially with `--jobs 1`; instant on subsequent runs).

> **Hybrid linear attention** uses built-in Triton kernels for supported gated delta rule and causal convolution operations.
> Linux CUDA wheels of PyTorch normally include Triton. Without it, FITQ uses PyTorch reference operations, which can require more memory.

### Hardware Sizing Matrix

| Model Class | Minimum GPU VRAM | Host RAM | Fast Scratch Disk (`<out>.work`) | Multi-GPU Scaling |
|---|---:|---:|---:|---|
| **Dense `0.6B–14B`** | `12–16 GB` | `32 GB` | `10–30 GB` | Optional (`--gpus 0,1`) |
| **Dense `32B–70B`** | `24 GB` | `64 GB` | `50–120 GB` | Yes (`--gpus auto`) |
| **MoE `30B–120B`** | `24–48 GB` | `64–128 GB` | `100–250 GB` | Yes (lead + expert workers via `--gpus auto`) |
| **Large MoE `200B–600B+`** | `48–80 GB` | `128–256 GB` | `250–600 GB` | Yes (`--gpus 0,1,2,3,...`) |

- **Supported conversion GPUs:**
  - **NVIDIA CUDA:** Ampere (`sm_80`/`sm_86`: RTX 3090, A100, CMP 170HX), Ada (`sm_89`: RTX 4090), Hopper (`sm_90`: H100/H200), and Blackwell (`sm_120`/`sm_121`: RTX 5090, RTX PRO 6000, B200, GB10).
  - **AMD ROCm / HIP:** Wave32 GPUs (`RDNA3` / `RDNA4`) with ROCm PyTorch + `hipcc` (CDNA Wave64 GPUs are not supported and are refused explicitly).
  - **Apple Silicon (`MPS`):** Bit-exact Metal trellis encoder via `pip install -e ".[mps]"`. MPS has no float64, so with `--device mps` (or `auto` on a Mac) only the encoder runs on the GPU; the rest of the conversion runs on the CPU. Conversion maths on a CPU uses fp32 (bf16 on CUDA / ROCm), which needs about twice the temporary disk space.
- **Disk tip:** `<out>.work` holds temporary hidden states and per-layer checkpoints during conversion. Put `--work` on a fast local SSD; `fitq convert` deletes `<out>.work` automatically once final verification passes (pass `--keep-work` if you want to inspect or reuse it, or `--low-disk-noresume` on tight storage to delete each `work/layers/*.pt` file immediately after copying it into the output safetensors shards — disabling crash-resume during final assembly).
- **Giant MoE layers (`> 64 GB/layer`):** Routed MoE expert weights are automatically memory-mapped in host RAM on POSIX and streamed in bounded chunks (`<= 4 GB` per chunk) to GPU whenever a single layer's experts exceed available GPU VRAM headroom, with zero overhead when a layer fits on GPU.

---

## 3. End-to-End Walkthroughs (Every Common Scenario)

Always start with **`fitq plan`** before spending GPU time. It runs on CPU in seconds, reads only `config.json` and safetensors headers, and confirms architecture support, final size, and GPU vs. host-table footprint.

---

### Scenario 1 — Quick First Conversion (Small/Medium Dense Model)
**When to use:** You want a faster turnaround while keeping full quality (`--fast-conversion` keeps 2-sided `H_out` and uses half-width search beams at `< 0.5%` quality cost).

```bash
# 0. Optional: probe local GPUs, FP64 tier, RAM, /dev/shm & disk (< 2 s)
fitq probe

# 1. Preview the FITQ 2.0 bitrate menu (CPU only — reads config/headers only)
fitq plan Qwen/Qwen3-8B
fitq plan Qwen/Qwen3-8B --bpw 4.0

# 2. Convert (omitting --calib uses the bundled offline v5 7-domain calibration corpus;
#    add --eval to auto-run fitq verify + held-out fitq eval -> <out>/eval_report.json)
fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-4.0bpw --bpw 4.0 --fast-conversion --eval

# 3. Standalone verify & eval can also be re-run any time
fitq verify ./Qwen3-8B-FITQ-4.0bpw
fitq eval Qwen/Qwen3-8B ./Qwen3-8B-FITQ-4.0bpw --rows 32 --seq-len 2048 --out ./eval_fast.json
```

---

### Scenario 2 — Personalized Quantization & Custom General Calibration (Dense or MoE)
**When to use:**
- **Default (`--starts 1`, `--max-expert-codes 3`)** — 1-Bwd Fisher sensitivity (MoE) + 2-sided `H_out` + up to 3 routed-expert widths per MoE layer.
- **`--personalize FILE`** — Boosts precision toward experts and activations exercised by your own curated sessions/workflows on top of general calibration, bounded by a safe Reserve Floor (`--max-expert-codes 3` default; override with `--max-expert-codes 1|2|3`). For best results, collaborate with your coding agent via [`SKILL.md`](../SKILL.md) to curate a clean `personal_calib.jsonl` + disjoint `personal_eval.jsonl` (`fitq collect -o sessions.jsonl --eval-out personal_eval.jsonl` is built in as a helper/automated fallback). Combines freely with `--calib FILE`, `--fast-conversion`, and `--heal`.
- **`--calib FILE`** — Replaces the built-in balanced 7-domain general calibration corpus with your own data (repeatable, supports weighted categories).
- **`--fast-conversion`** — On **MoE**, keeps full two-sided rounding and `1x` routed-expert beams while running a lighter `128×2` fused Fisher + `H_out` pass (eliminating a separate `H_out` pass). On **Dense**, keeps 2-sided `H_out` (`128` rows) and uses half-width search beams.
- **`--max-expert-codes 1|2|3|0`** *(advanced, `--help-all`)* — Set `1` for uniform routed experts inside each MoE layer while keeping full cross-layer sensitivity allocation.
- **Manual role shortcut (`--role-widths core=6,experts=4` or `core=6,mlp=4`):** Pins every role directly (`core` = `attn`, `linear_attn`, `shared`, `mlp`; explicit roles override `core`), requires no `--bpw`/`--size`, auto-skips sensitivity (`0 min`), and keeps full LDLQ rounding.

```bash
# 1. Collect & redact local coding sessions, then personalize on top of general calibration
fitq collect -o sessions.jsonl --eval-out personal_eval.jsonl
fitq convert /models/My-MoE ./My-MoE-FITQ-3.2bpw --bpw 3.2 --personalize sessions.jsonl --eval -y

# 2. Or supply custom weighted general calibration domains across all visible GPUs (--gpus auto is default)
fitq convert /models/Llama-3.3-70B-Instruct ./Llama-3.3-70B-FITQ-4.0bpw \
  --calib code=./calib/code.jsonl \
  --calib chat=./calib/chat.jsonl \
  --calib math=./calib/math.jsonl \
  --domain-weights code=0.4,chat=0.35,math=0.25 \
  --bpw 4.0 \
  --eval -y

# Or zero-sensitivity manual role-pinned MoE conversion (no --bpw needed)
fitq convert /models/My-MoE ./My-MoE-FITQ-6core-4exp --role-widths core=6,experts=4 --eval
```

---

### Scenario 3 — Fitting a Target GPU Weight Size
**When to use:** You want the highest-quality checkpoint that fits a specific weight budget (for example `14 GB` on a `24 GB` GPU, leaving plenty of room for KV cache and runtime scratch).

```bash
# 1. Inspect the full bitrate menu (weights on GPU vs host RAM tables)
fitq plan Qwen/Qwen3-30B-A3B

# 2. Target an exact GPU weight budget and inspect the breakdown
fitq plan Qwen/Qwen3-30B-A3B --size 14G

# 3. Convert directly to that size target (add --fast-conversion or --personalize FILE as needed)
fitq convert Qwen/Qwen3-30B-A3B ./Qwen3-30B-A3B-FITQ-14G \
  --calib ./calib.jsonl \
  --size 14G
```

- **Multi-card & multi-node serving (default out of the box):** Cut/row-parallel input Hadamard blocks (`o_proj`, `out_proj`, `down_proj`, expert `down`) cap at `128` by default while replicated inputs stay wide (`2048`/`4096`), so every checkpoint supports multi-node tensor parallelism (`TP=1, 2, 3, 4, 8` and `384`-wide slices) with zero flags. Pass `--single-node` if you only deploy on `1` GPU with no TP split.

---

### Scenario 4 — Flagship Quality on a Mixture-of-Experts (MoE) or Hybrid Model
**When to use:** Default `fitq convert` runs 1-Backward-Pass Fisher sensitivity + 2-sided `H_out` automatically — placing every bit where it reduces output distortion most across layers, sublayers, and individual routed experts (up to 3 expert codes/layer by default via `--max-expert-codes 3`).

```bash
# 1. Plan for a 114 GB weight budget (multi-node TP compatible out of the box)
fitq plan /models/My-Large-MoE --size 114G

# 2. Convert across all visible GPUs (auto-shards into 4 GB HF/Xet shards on > 8 GB models)
fitq convert /models/My-Large-MoE ./My-Large-MoE-FITQ-114GB \
  --calib code=./calib/code.jsonl \
  --calib chat=./calib/chat.jsonl \
  --calib tools=./calib/tools.jsonl \
  --size 114G \
  --eval -y
```

- **Uniform experts per layer (`--max-expert-codes 1`):** Pass `--max-expert-codes 1` for uniform routed experts per MoE layer (or `--max-expert-codes 2` for a tighter 2-code cap).

---

### Scenario 5 — Aggressive Low-Bit Compression (`0.50–2.50 bpw`) & `+0 B` Healing (`fitq heal`)
**When to use:** Squeezing a 35B–600B+ MoE onto a single `24 GB` card or exploring sub-2-bit compression (`fq0p5`–`fq1p75`).

FITQ 2.0 unlocks the full `fq0p5`–`fq6` ladder natively (issuing an advisory warning below `1.5 bpw`):

```bash
# Convert + opt-in +0 B FP32 row-scale healing in one command
fitq convert /models/My-35B-MoE ./My-35B-MoE-FITQ-2.0bpw \
  --bpw 2.0 \
  --heal \
  --eval -y

# Or run standalone healing on an existing FITQ 2.0 checkpoint (supports --personalize and --revert)
fitq heal /models/My-35B-MoE ./My-35B-MoE-FITQ-2.0bpw --in-place
fitq heal /models/My-35B-MoE ./My-35B-MoE-FITQ-2.0bpw --personalize sessions.jsonl
fitq heal /models/My-35B-MoE ./My-35B-MoE-FITQ-2.0bpw --revert ./My-35B-MoE-FITQ-2.0bpw/pre_personal_heal_rollback.safetensors
```

**Best practices below `2.5 bpw`:**
- Add **`--heal`** (or run `fitq heal` afterward) when base KL `>= 0.06` (typically Dense `<= 3.5 bpw` or MoE `<= 2.75 bpw`) for zero-byte (`+0 B`) FP32 row-scale KL healing.
- Always use multi-domain calibration text (the bundled v5 7-domain corpus or custom multi-domain `--calib`).
- Always run `fitq eval` (or `--eval`) on held-out text to verify high-confidence flips stay low.

---

### Scenario 6 — Vision-Language Models (VLMs)
**When to use:** Your checkpoint contains a vision encoder (`visual.*` / `vision_tower.*` / `multi_modal_projector.*`).

FITQ detects vision towers automatically and gives you flexible modes via `--vision`:
- `--vision fq6` *(default)* — Compresses 2D vision projections with 6-bit trellis quantization (compact, virtually lossless) and keeps 1D norms/biases/convolutions exact. (`fq4`, `fq5`, and `int8` are also supported.)
- `--vision exact` — Keeps the entire vision tower unmodified in original BF16/FP16.
- `--vision omit` — Drops all vision-tower tensors for a smaller text-only checkpoint.

```bash
# Keep vision tower in compact default fq6 (or pass --vision int8 / exact / omit)
fitq convert /models/My-VLM ./My-VLM-FITQ \
  --calib ./calib.jsonl \
  --size 14G \
  --vision fq6
```

---

### Scenario 7 — Converting a Speculative Drafter (`fitq drafter`)
**When to use:** You have a standalone speculative draft model (such as DFlash2) to pair with your quantized target model.

FITQ 2.0 drafters pair **generically** by `(model_type, config_sha256)`, so one drafter checkpoint works across every bit-width (`2.89 bpw`, `3.90 bpw`, `4.70 bpw`, etc.) of the same base model:

```bash
# Default: unrotated plain8 (best acceptance rate & speed; pairs generically across all bitrates)
fitq drafter /models/My-Model-DFlash2 ./My-Model-FITQ-3.5bpw ./My-Model-DFlash2-FITQ-8.00bpw

# Optional packed 6-bit drafter
fitq drafter /models/My-Model-DFlash2 ./My-Model-FITQ-3.5bpw ./My-Model-DFlash2-FITQ-6.00bpw --linear fq6

# Verify the drafter folder too
fitq verify ./My-Model-DFlash2-FITQ-8.00bpw
```

- `--linear` supports `plain8` *(default, unrotated — best acceptance rate)*, `fq6`, `fq5`, or `fq4`.
- Pass `--pin-target-weights` only if you want to lock the drafter to one specific target checkpoint's layout-invariant `weights_sha256`.

---

### Scenario 8 — Brand-New or Unfamiliar Models (The 4 Support Tiers)

What happens if a model launched yesterday and FITQ has never seen it before? **Run `fitq plan <MODEL>` first.** FITQ follows a strict, fail-loud 4-tier ladder:

| Tier | What kind of model? | What you do |
|---|---|---|
| **Tier 1: Built-in profiles & plugins (31 models)** | Models with dedicated profiles in `fitq/format/models/*.json` and plugins in `fitq/convert/families/*.py` (`deepseek_v41`, `deepseek_v4_pro`, `ergo`, `ernie55_flash`, `glm5`, `glm5_next`, `glm_loop`, `hy_v4_flash`, `hy_v4_vl`, `inkling2_loop`, `inkling2_small`, `kimi_k3`, `kolibri1`, `ling3`, `mimo_v2`, `minimax_m3`, `mistral_large4`, `muse_glimmer`, `muse_spark`, `nanbeige43_33b`, `nemochonk`, `olmoe`, `phi3`, `qwen3_5`, `qwen3_5_moe`, `qwen3_8_27b`, `qwen4_exp`, `step5`, etc.) | **Nothing extra.** Auto-matched from `config.json`'s `model_type`. (`nemochonk` ships `params.json` instead: run `python -m fitq.convert.families.nemochonk <SRC> <DIR>` first, then add a Hugging Face tokenizer and chat template to `<DIR>`.) |
| **Tier 2: Standard HF dense & MoE** | Any standard `transformers` CausalLM (`llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `gemma3_text`, `deepseek_v2`/`v3`, `cohere`, `internlm`, etc.) | **Nothing extra.** Auto-detected via `fitq/convert/settings.py`. If the Hub repo ships custom Python modeling files, add `--trust-remote-code`. |
| **Tier 3: Renamed tensors / custom prefixes** | A new model that uses standard `transformers` decoder layers, attention masks, and a known MoE router, but puts weights under an unusual prefix or tensor name | **Write a small JSON file** (copy the closest file in `fitq/format/models/*.json` and adjust `prefix`, `roles`, or `checkpoint_renames`) and pass `--model-settings ./my_model.json`. No Python edits required. |
| **Tier 4: Novel architecture primitives** | A brand-new architecture with a new MoE routing formula, a new linear-attention/SSM recurrence, cross-layer KV sharing, or looped layer visits not yet in `fitq` | **Drop-in 2-file plugin.** FITQ refuses loudly with an explicit error (for example, `router class FooTopKRouter is not known to the model settings`) rather than silently producing broken weights. Add `fitq/format/models/<family>.json` + `fitq/convert/families/<family>.py` decorated with `@register_family` / `@register_router` (see [`CONTRIBUTING.md`](../CONTRIBUTING.md)). |

> **Important design rule — zero silent fallbacks:** FITQ never guesses an unknown router tie-break or silently drops unrecognized tensors. If `fitq plan` and `fitq convert` accept a model, every tensor in the checkpoint is accounted for and every router is numerically verified against `transformers`' own forward pass before quantization starts.

---

## 4. What Happens Inside `fitq convert` (Stages & Resuming)

When you run `fitq convert`, it executes up to 8 resumable stages inside `<out>.work`:

1. **`ingest`** — Tokenizes your `--calib` sources using the model's own tokenizer (and chat template for `messages` JSONL), builds single-document right-padded rows (`--calib-rows` × `--seq-len`, plus optional `--long-calib-rows`), and saves `calib/tokens.pt`, `kl_mask.pt`, `valid_mask.pt`, and `manifest.json`.
2. **`plan`** — Reads headers and builds the mixed-width map (`widthmap.json`).
3. **`sensitivity` (+ fused `H_out` on standard MoE / `--personalize`)** *(1-Bwd Fisher on standard MoE, finite+Fisher hybrid on looped MoE, structural fast allocation on pure dense; skipped with pinned `--role-widths`, precomputed `--sensitivity DIR`, or fixed `--bits`/`--width-map`)* — Measures per-layer, per-sublayer, and per-expert sensitivity (plus `sensitivity_personal` + blended `H_out` when `--personalize` is supplied) while accumulating `H_out` in the same backward pass on standard MoE models, then solves the mixed-width map.
4. **`hout`** *(standalone pass on dense and looped models; automatically satisfied by fused `sensitivity` on standard MoE)* — Runs chunked backward passes on the unquantized model to compute output-sensitivity matrices (`H_out`). Automatically scales across `--gpus` if multiple cards are provided.
5. **`convert`** — Streams each decoder layer onto GPU one at a time, collects input-activation matrices (`H_in`) and MoE coverage activations, runs fused trellis search + error-feedback LDLQ rounding, quantizes `lm_head` and `embed_tokens`, copies exact tensors (norms, routers, biases), and assembles `<out>/model-0000k-of-0000n.safetensors` (or `model.safetensors`) + `model.safetensors.index.json` + `fitq_manifest.json`.
6. **`verify`** — Runs full `fitq verify` on `<out>`. Only after **every** hash, scale, shard alignment, and format check passes does `fitq convert` finalize `fitq_manifest.json.sha256` and delete `<out>.work`.
7. **`heal`** *(optional, when `--heal` is passed)* — Runs `+0 B` FP32 `s_row` KL healing and writes `<out>/heal_report.json`.
8. **`eval`** *(optional, when `--eval` is passed)* — Runs held-out `fitq eval` and writes `<out>/eval_report.json`.

### Previewing before running (`--dry-run`)
Pass `--dry-run` to `fitq convert` to validate inputs and print the stage-by-stage execution plan as JSON without running the conversion.

For a Hub model, use `fitq plan MODEL` to compare sizes or `fitq convert MODEL OUT --bpw 4 --dry-run` to preview the conversion stages. Both reuse a cached checkpoint when available. Otherwise they fetch the configuration, optional shard index and safetensors headers without downloading weight payloads.

The JSON may reference a header-only cache directory. Those files are sufficient for sizing but cannot verify weight contents or run the stages. Rerun the original command without `--dry-run` to convert. A real conversion or `fitq plan --time-probe` can download the full checkpoint.

### Resuming an interrupted run
Every layer and stage saves atomically into `<out>.work`. If you stop a run manually (Ctrl-C) or a machine reboots:
- **Re-run the exact same `fitq convert` command.** Completed stages and layers are verified by cryptographic signature and skipped automatically.
- **Safety guard:** If you change a quantization option, bit budget, or calibration text while pointing at an existing `<out>.work`, FITQ refuses loudly instead of mixing incompatible partial layers. Use a fresh `--work` / `--out` path if you intentionally change settings.

### Sensitivity on several machines (manual)
The rows of the sensitivity stage can be divided among machines without a shared disk. Start each shard with its own `--out` folder, copy the folders to one machine and merge them there:

```bash
# machine A (and the same with 1/2 on machine B)
python -m fitq.budget.fisher_sens --model MODEL --text WORK/calib --out s0 --shard 0/2 --shards-here 1
# afterwards, on one of them
python -m fitq.budget.fisher_sens --merge s0 s1 --out WORK/sensitivity
```

- `--shards-here K` is the number of shards that run on one machine and share its memory. Without it, memory is divided by all shards. Pass the same `K` everywhere; with `K > 1`, give the shards of one machine folders under a common parent that other machines don't use.
- The merge refuses shards with another model, other rows, or other batch and chunk sizes, because batch sizes change the numbers. The start line of each shard prints its sizes. If machines differ, set `FITQ_FISHER_BWD_BS`, `FITQ_FISHER_FWD_BS` and `--max-host-ram` (looped models also `FITQ_QBG_STREAM_BATCH`) to the same values everywhere.
- Looped models use `fitq.budget.looped_hybrid_sens` with the same options. If the merging machine keeps the model at another path than shard 0 did, add `--model MODEL` to `--merge`.
- Tested with tiny models on CPU only, not yet with a full-size model.

### Multi-host conversion over shared storage (`FITQ_MULTI_HOST=1`)
To run a lead (`--expert-workers`) and remote `--worker` processes across multiple hosts sharing a single `--work` directory over NFSv4 (avoid FUSE/SSHFS for heavy capture), set `FITQ_MULTI_HOST=1` on every host:
- Routes cross-host accumulators and buffers onto shared `--work` instead of host-local `/dev/shm`, switches locks to atomic cross-host `.excl` locks, serializes `etap_base.bin` stripes, and calls `os.fsync()` on `MAP_SHARED` files before lock release.
- **Clock sync requirement:** Keep all participating hosts and the NFS server synchronized via NTP/`chrony`/`systemd-timesyncd`. Lock and spill staleness additionally anchor to shared-filesystem probe mtimes, while remote worker heartbeat/claim TTLs (`FITQ_REMOTE_WORKER_TTL_MIN`, default `15` min) rely on synchronized wall clocks.
- Local CPU thread caps use `LOCAL_WORLD_SIZE` (or `FITQ_LOCAL_RANKS`) rather than global multi-host `WORLD_SIZE`.

### Tuning Fisher chunk size and activation spill (`--chunk-rows`, `--act-spill`)
`fitq.budget.fisher_sens` accepts `--chunk-rows N|auto` (env `FITQ_FISHER_CHUNK_ROWS`) and `--act-spill auto|on|off` (env `FITQ_FISHER_ACT_SPILL`). Each chunk reads the model weights twice (forward and backward), so pick the pair based on your storage and memory balance:
- **Slow model storage + fast local scratch** (e.g., network/remote checkpoint with local NVMe scratch): pass `--act-spill on` and a larger `--chunk-rows` (such as `64` or `128`) so fewer chunks re-read the checkpoint, keeping peak spill size (`chunk_rows * per_row_spill`) well below free scratch space while leaving host RAM for active layer weights, stand-in cache, and `G_cur`.
- **Fast local model storage + slow or tight scratch** (e.g., local NVMe model with HDD scratch or limited free disk): pass `--act-spill off` and choose `--chunk-rows` to keep per-chunk activations inside available host RAM (on multi-machine shards, pass identical `--chunk-rows` and `--act-spill` on every host).

### Removing dead routed-expert neurons (`--clean-dead`)

Some MoE checkpoints carry routed-expert neurons that add nothing to their expert's output. `--clean-dead` removes them before rounding. It is off by default, and without it a conversion writes what it wrote before the option existed.

- **`--clean-dead zero`** removes the neurons that are exactly inert by their source weights: an all-zero `down` column, or an all-zero `up` or `gate` row where the family's gate function makes that row's term zero. The expert's output is unchanged for every input.
- **`--clean-dead empirical`** also removes neurons by what they did on the calibration text. A neuron's *share* in a token's expert output `y` is `|h_j| * ||down_j|| / ||y||`; kept per neuron is the largest share over the calibration tokens routed to its expert, in the sensitivity stage and in the conversion's own pass, whichever is larger. A neuron can go only if **both** hold: the norm of its `down` column is below `--clean-dead-weight-limit` times the 90th percentile of its expert's `down`-column norms, and it is among the neurons with the smallest shares whose shares sum to at most `--clean-dead-epsilon`. Epsilon bounds the change of the expert's output on the calibration tokens only. Nothing is known about a removed neuron on other text; the weight limit is there because of that.

An expert keeps a whole number of 128-neuron blocks, at least one, and the kept neurons stay in their order. A neuron is dropped only when that frees a whole block; the free slots of the last kept block take marked neurons back, largest share first. A checkpoint in which some expert is narrower needs a reader that knows the feature `ragged_expert_intermediate` ([`FORMAT.md`](../FORMAT.md) section 1.4); older readers refuse it by name. Requires one-sided routed experts, which is the default (the low-level converter's `--moe-experts twosided` is refused), and an expert width that is a multiple of 128 (other layers are left as they are).

```bash
fitq plan    ./model --bpw 3.0 --clean-dead zero          # shows stored and original weight counts
fitq convert ./model ./out --bpw 3.0 --clean-dead zero
fitq convert ./model ./out --bpw 3.0 --clean-dead empirical   # the sensitivity stage records the shares
```

**What the target means when neurons are removed.** `--bpw B` is bits per *remaining* weight, so the output is smaller than without cleaning by the removed weights. `--size S` keeps its meaning, the target for the GPU weight bytes (host-side tables are not in it), so the freed bytes go to the remaining weights. When the plan narrows an expert, and always with `empirical`, `fitq plan` prints both averages (over stored and over original weights) and the stored and original weight counts. With `empirical`, the widths are not known when the plan is made: before the sensitivity stage they are the widths of `zero` (an upper bound), afterwards an estimate from that stage's shares, while the conversion decides by the larger share of two measurements. The written bytes can therefore end above or below a `--bpw` or `--size` target; the package is never larger than with `zero`.

| Option | Default | Why this default | A bad value |
|---|---|---|---|
| `--clean-dead {none,zero,empirical}` | `none` | The output is unchanged unless asked for | Refused by the parser |
| `--clean-dead-epsilon EPS` *(empirical)* | `0` | Drops only neurons that never contributed (`share == 0`) on calibration tokens; on held-out checks, `0` kept 99.68% of the block savings with ~3x less perturbation than `1e-3`, while positive values remain opt-in | Not a finite number `>= 0`: refused |
| `--clean-dead-weight-limit T` *(empirical)* | `0.1` | On the one model measured, `1/3` lost 14 % of one expert output on held-out text and `1/5` passed partly by chance; `1/10` did not | Not a finite number `> 0`: refused. There is no "off": by the shares alone, neurons that never fired in calibration go, and held-out text then lost whole expert outputs |
| `--clean-dead-min-tokens N` *(empirical)* | `1` | An expert that no calibration token reached has no shares to judge it by; a larger floor was not needed on the model measured | Not an integer `>= 1`: refused |
| `--record-shares` *(`fitq convert` and the sensitivity stage's own command; not `fitq plan`)* | off; on by itself with `empirical` | Recording costs one extra product per expert chunk | A run without a sensitivity stage: refused |
| `--clean-dead-shares PATH` *(low-level converter only)* | set by `fitq convert` | The share file of the sensitivity stage; its SHA-256 is part of the resume identity, so a resume with another file is refused | Missing, unreadable or not a share file: refused before the model is loaded or anything is written |

The empirical options given without `--clean-dead empirical` are refused. The block size (128) and the width step (one block) are fixed by the format and are not options.

**Limits of `empirical`.** The defaults were measured on one model family. Another model can have a different safe weight limit; check a held-out evaluation before relying on it. `empirical` needs the conversion's capture in one process (`--capture-shards 1`, one GPU): expert statistics merged from capture slices do not carry the shares, and the run is refused. `fitq eval` and `fitq heal` support ragged checkpoints directly (zero-padding at load and exporting stored `s_row` lengths).

---

## 5. Calibration Text — Formats & Best Practices

### Built-in Offline Defaults (Zero Flags Needed)
If you omit `--calib`:
- **`fitq convert`** uses the **bundled offline v5 7-domain calibration corpus** (`fitq/text/default_calib.jsonl.gz`, `3,211` permissive-license records across `7` equal-weight domains: `agentic`, `chat`, `code`, `multilingual`, `raw_anchor`, `stem`, and `structured`, with `sub_lang`-stratified unpacked single-document rows and automatic MoE coverage sizing).
- **`fitq eval`** uses the **bundled strictly disjoint v5 7-domain held-out eval set** (`fitq/text/default_eval.jsonl.gz`, `288` records across `7` domains: `266` @ `4K` + `22` @ `16K` long-context, audited for zero overlap with `default_calib.jsonl.gz` and 7 public benchmarks: HumanEval, MBPP, LiveCodeBench, SWE-bench Verified, Multi-SWE-bench, BFCL, and GSM8K-test).

### Accepted `--calib` Inputs (Repeatable)

| Format | Example | Notes |
|---|---|---|
| **Bundled default (omitted)** | *(omit `--calib`)* | Offline v5 7-domain calibration (`fitq convert`) or strictly disjoint v5 7-domain eval (`fitq eval`). |
| **JSONL (plain text / code)** | `--calib ./docs.jsonl` or `./docs.jsonl.gz` | Auto-detects `"text"`, `"content"`, `"code"`, or `"prompt"` + `"completion"` from each JSON line (`.gz` supported transparently). |
| **JSONL (chat / tools / reasoning / ShareGPT)** | `--calib ./chats.jsonl` | Auto-detects `"messages"` (taking precedence over preview `"text"` fields), `"conversations"` (ShareGPT `from`/`value`), `"instruction"` (+ `"input"`) + `"output"`, `"question"` + `"answer"`, `"problem"` + `"solution"`, or `"prompt"` + `"response"`/`"code"`. Preserves `tool_calls` (normalizing OpenAI stringified JSON arguments to dicts), `name`, `tool_call_id`, and reasoning fields (`reasoning_content`, `thinking`, `reasoning`, `<think>`, `<|begin_of_thought|>`), aligning `enable_thinking` with the tokenizer's `chat_template`. |
| **Plain `.txt` / `.txt.gz` or directory** | `--calib ./my_corpus/` | Recursively reads `.jsonl`, `.jsonl.gz`, `.txt`, and `.txt.gz` files. Continuous `.txt` files are kept intact (never shattered on `\n\n` or shuffled) so long-document context stays coherent. |
| **Weighted categories** | `--calib code=./code.jsonl --calib chat=./chat.jsonl --domain-weights code=0.6,chat=0.4` | Controls exact row mix across domains (combines freely with `--personalize` and `--fast-conversion`). |
| **Hugging Face dataset** | `--calib hf:Salesforce/wikitext:wikitext-2-raw-v1` or `hf:org/ds:subset:split` | Streams from HF Hub using the same column auto-detection above (`split` defaults to `train`; use `hf:org/ds::split` when there is no subset, and `:test` or `:validation` for held-out eval). |
| **Pre-packed directory** | `--calib ./packed_calib/` | Reuses an existing `tokens.pt` + `manifest.json` directly without re-tokenizing. |

### Single-Document Calibration Packing
FITQ always places **one document per calibration row** (right-padded and masked via `valid_mask.pt` across sensitivity, `H_out`, and Hessian capture, with `0` cross-document seam contamination — especially important for recurrent/DeltaNet/SSM layers and multi-turn chat corpora).

### Public Multi-Domain Example (Custom Hugging Face Datasets)
If you want to customize beyond the bundled offline defaults, you can also stream standard public Hugging Face datasets directly — using `train` splits for calibration and separate `test` splits for held-out evaluation:

```bash
# 1. Convert using public train splits across prose, chat, math, and code
fitq convert Qwen/Qwen3-30B-A3B ./Qwen3-30B-A3B-FITQ-14G \
  --calib prose=hf:Salesforce/wikitext:wikitext-2-raw-v1:train \
  --calib chat=hf:HuggingFaceH4/ultrachat_200k::train_sft \
  --calib math=hf:openai/gsm8k:main:train \
  --calib code=hf:google-research-datasets/mbpp:sanitized:train \
  --size 14G

# 2. Evaluate on the matching held-out test splits (prints Overall + By Domain)
fitq eval Qwen/Qwen3-30B-A3B ./Qwen3-30B-A3B-FITQ-14G \
  --eval-set prose=hf:Salesforce/wikitext:wikitext-2-raw-v1:test \
  --eval-set chat=hf:HuggingFaceH4/ultrachat_200k::test_sft \
  --eval-set math=hf:openai/gsm8k:main:test \
  --eval-set code=hf:google-research-datasets/mbpp:sanitized:test \
  --rows 64 --seq-len 2048 \
  --out ./eval_public_multidomain.json
```

### How Much Calibration Text Do You Need?
- **Auto sizing (omit `--calib-rows`, default):** `512` rows × `2,048` tokens on MoE models (kept under `--fast-conversion` to preserve expert coverage) and `256` rows × `2,048` tokens on Dense models (`128` rows on Dense under `--fast-conversion`; pass `--calib-rows N` to override).
- **Automatic MoE coverage pool:** On MoE models, `fitq convert` automatically calculates extra coverage rows from the model's `(num_experts, top_k, hidden_size)` (override with `--coverage-rows N`) so even rarely-routed experts in `128–512`-expert models see enough tokens for clean Hessian statistics. If you pass a custom `--calib` file that supplies your base rows but runs short on extra MoE coverage rows, FITQ keeps **100% of base rows** (`H_out`, sensitivity, dense `H_in`) from your `--calib`, consumes all remaining `--calib` rows first, and automatically tops up only the missing extra coverage rows from bundled `default_calib.jsonl.gz` (deduplicated against `--calib`, with a loud notice and `coverage_padded_rows` recorded in `manifest.json`).
- **Golden rule:** Never evaluate a model on the same text you calibrated it on. Keep a separate held-out file (or use the bundled disjoint default) for `fitq eval`.

---

## 6. Measuring Quality with `fitq eval`

`fitq verify` proves your checkpoint is mathematically intact and uncorrupted. **`fitq eval`** measures how close its actual next-token predictions stay to the original model, defaulting to **`--score-tokens auto`** (scoring assistant tokens only on chat rows and all tokens on raw prose/code; pass `--score-tokens all` for full-sequence scoring).

```bash
# Zero-flag default: evaluates on the bundled strictly disjoint v5 7-domain held-out set (Overall + By Domain;
# --gpus auto shards bit-exactly across all visible GPUs)
fitq eval Qwen/Qwen3-0.6B ./Qwen3-0.6B-FITQ-4.0bpw --out ./eval_report.json

# Custom multi-domain evaluation (auto-balances rows evenly across named domains and prints a By Domain table)
fitq eval /models/My-MoE ./My-MoE-FITQ-3.9bpw \
  --eval-set code=./heldout/code.jsonl \
  --eval-set math=./heldout/math.jsonl \
  --eval-set chat=./heldout/chat.jsonl \
  --eval-set tools=./heldout/tools.jsonl \
  --rows 64 --seq-len 2048 \
  --out ./eval_by_domain.json
```

### Example Output (Real Measured Run on `Qwen/Qwen3-0.6B` at `4.0 bpw`)

```text
FITQ Held-Out Evaluation Report
========================================================================
  Original model:     .../Qwen3-0.6B
  Quantized model:    .../qwen3_0p6b_fitq/fitq_manifest.json
  Evaluation text:    hf:Salesforce/wikitext:wikitext-2-raw-v1:test (8 rows x 512 tok = 4,088 predictions)
  Tensors applied:    198 across 28 layer pass(es) (20.2s)
------------------------------------------------------------------------
  Forward KL (pooled): 0.042141 nats/tok  (p95=0.1384, p99=0.3654, max=2.0963)
  Top-1 agreement:    89.68%  (top-5: 99.61%)
  HC flips (p>=0.90): 0.0000%  (0 / 606)
  Perplexity:         38.866 vs. 38.031 orig  (+0.834 / +2.19%)
========================================================================
```

*(When 2 or more domains are provided, `fitq eval` prints a **By Domain** breakdown table; when `--seq-len > 2048`, it also prints a **By Position Bucket** table (`0-2K`, `2K-8K`, `8K-16K`, `16K-32K`, `32K-64K`, `64K+`) so you can spot late-context drift immediately.)*

### How Much Evaluation Text to Use

| Goal | Recommended Volume | Notes |
|---|---|---|
| **Default zero-flag bundled eval** | **`72` rows @ `4,096` + `12` rows @ `16,384` (`84` rows total)** | Runs automatically when `--eval-set` is omitted: balanced standard domains at `4K` plus `long_context` (`long_agentic_swe`, `long_code_trees`, `long_papers_qa`) at `16K` (so standard domains stay identical with or without `--no-long`). Pass `--no-long` to skip the `16K` pass (or let CUDA OOM fall back cleanly to `4K`), and `--gpus auto` to shard across multiple GPUs bit-exactly. |
| **Tight A/B comparison / publishing receipts (`--full`)** | **`266` rows @ `4,096` + `22` rows @ `16,384` (`288` rows total)** | Evaluates all `288` bundled v5 held-out documents (`sub_lang`-stratified) for tight per-domain and per-sub-domain confidence intervals. |
| **Custom `--eval-set` single-pass** | **`16–64+` rows × `4,096` tok** (explicit `--rows` / `--seq-len`) | Named domains (`code=`, `math=`, etc.) are balanced evenly by default (override with `--domain-weights`). `fitq eval` flags any domain with `< 8,192` tokens. |

### Unpacked Single-Doc Scoring and Token Masking
- **Unpacked single-document rows (no cross-document stitching):** `fitq eval` never stitches unrelated documents into one sequence. Each row holds a single document or conversation, right-padded and attention-masked cleanly so recurrent/DeltaNet/SSM and attention states never bleed across unrelated prompts.
- **Assistant-only token masking (`--score-tokens {auto,assistant,all}`, default `auto`):** On chat, tool-use, and reasoning rows (`messages` / `conversations` / Q&A), `auto` masks user/system prompts and scores **assistant reply tokens only** (including thinking traces, with `enable_thinking` aligned to whether the record contains reasoning); on plain prose/code rows, it scores all valid tokens. Pass `--score-tokens all` to score every token.
- **Block-128 8-bit rotated activations by default (`--activation a8`):** `fitq eval` defaults to FITQ 2.0's reference **`a8`** route — applying each tensor's stored input Hadamard rotation and block-128 symmetric `INT8` activation quantization across dense layers, MoE experts, and `lm_head`. Pass `--activation a16` to evaluate weights alone with 16-bit activations and isolate activation vs. weight error.
- **Use genuinely long documents for `--seq-len > 2048`:** Supply full source repositories, books, or long transcripts when testing at `8K–64K`.
- **GPU-accelerated decode & bit-exact `batch_size=1`:** `fitq eval` unpacks trellis weights and MoE expert batches directly on GPU, prefetches the next layer in the background, caches repeated physical layers on looped architectures within a host-RAM budget, keeps hidden states on GPU when VRAM allows, and runs at `batch_size=1` for bit-exact cross-GPU reproducibility while printing position-bucketed KL (`0-2K`, `2K-8K`, `8K-16K`, etc.).
- **Practical ceiling (`2K–64K` vs. `128K–1M`):** Because `fitq eval` runs stateless PyTorch layers without a KV cache so it works without an inference engine, standard attention models typically reach `32K–64K` on a single GPU (models with explicit `S × S` masks or eager attention cap lower). For **true `128K–1M` long-context evaluation** (needle-in-a-haystack, long-document recall) and **live serving checks** (quantized KV caches, engine kernel correctness, multi-turn generation, or coding benchmarks), run evaluations through your serving engine.

### How to Read the Metrics (Plain English)
- **Forward KL divergence (mean, nats/token):** The gold-standard measure of probability-distribution drift from the original model (`0.0000` = identical). Lower is better:
  - **Strong high-bit quant (`4.5–5.0+ bpw`):** typically `~0.004–0.015` on standard attention models, or `~0.025–0.045` on deep recurrent / DeltaNet + hyper-connection architectures.
  - **Balanced mid-bit quant (`3.5–4.0 bpw`):** strong daily-driver quality with high top-1 match and low flip rates.
  - **Small models (`0.6B–3B`) or aggressive `< 3.0 bpw` budgets:** naturally carry higher KL because each weight holds more capacity (pair with `--heal` when base KL `>= 0.06`).
- **Row KL spread (`median` / `worst_row`):** Shows whether error is uniform across documents or concentrated in one outlier row or domain.
- **Top-1 / Top-5 agreement:** How often the quantized model's #1 next-token choice matches the original model's #1 choice (and how often the original's #1 stays in the quantized top-5).
- **High-confidence flips (`p ≥ 0.90`):** The most practical "sanity check" metric. When the original model is `≥ 90%` confident about the next token (syntax, variable names, facts, JSON punctuation), how often does the quantized model disagree? Strong quants stay very low (often `< 0.05%–0.15%`, and `0.00%–0.03%` on code/math/structured domains).
- **Perplexity (`orig` vs. `quant`):** Lower is better; check relative delta (`+0.2%` to `+2%` is typical for strong quants; a sudden `+10%+` jump signals a broken calibration or overly aggressive bit budget).
- **In-sample overlap warning:** FITQ automatically records compact hashes of whitespace-normalized calibration documents in `manifest.json` and `fitq_stats.json`. If any evaluated document overlaps the calibration corpus — or if the exact same packed calibration file SHA-256 is passed to `fitq eval` — FITQ sets `in_sample_warning: true`, reports the overlap count and domains, and prints a loud warning.

### Local copies in multi-host evaluation

Stage each original checkpoint in a fresh directory. An old `model.safetensors.index.json`
can still select old shards after you copy in a new `model.safetensors`. With `--shard`,
each worker checks the active filenames, sizes and safetensors header hashes against the
lead's plan before scoring. Local paths may differ, but all hosts must use the same shard
layout. Verify downloads separately because this check does not hash tensor data.

---

## 7. Quick Reference & Troubleshooting

### Most-Used `fitq convert` Flags (`fitq quantize` Alias)

Run `fitq convert --help` for everyday flags, or `fitq convert --help-all` for all advanced flags:

| Flag | Default | Meaning |
|---|---|---|
| `MODEL` / `OUT` *(positional; or `--model`/`--out`)* | *(required)* | Local HF model dir or Hub repo ID, and output FITQ 2.0 model folder |
| `--bpw` / `--size` *(or `--bits`)* | *(required unless all roles pinned via `--role-widths`)* | Average trunk bpw (`0.5..8.0`) or GPU weight size (`14G`, `14GB`) |
| `--fast-conversion` | off | Faster conversion: lighter `128×2` fused Fisher + `H_out` with 2-sided rounding & full `1x` beams on MoE; `128`-row `H_out` + half-width beams on Dense |
| `--personalize FILE` | *(none)* | Boost precision toward experts and activations exercised by your logs/sessions (`fitq collect -o sessions.jsonl`) on top of general calibration, bounded by a safe Reserve Floor (`--max-expert-codes 3` default; combines freely with `--calib`, `--fast-conversion`, `--heal`) |
| `--calib FILE` | Bundled v5 7-domain corpus (offline) | General calibration source replacing the built-in corpus (repeatable; `.jsonl`/`.jsonl.gz`, `.txt`/`.txt.gz`, dir, `cat=path`, `hf:...`) |
| `--heal` | off | Opt-in `+0 B` FP32 row-scale KL healing after verify (recommended when base KL `>= 0.06`, i.e. Dense `<= 3.5 bpw` / MoE `<= 2.75 bpw`) |
| `--max-expert-codes` | `3` | Advanced MoE cap on distinct routed-expert codes per layer: `1` (uniform experts/layer), `2`, `3` *(default)*, or `0` (unconstrained) |
| `--starts` | `1` | Advanced cyclic tail-biting multi-start count: `1` *(default)* \| `2` \| `4` |
| `--gpus` | `auto` | All visible GPUs (`auto`, auto-detects CUDA / ROCm / Apple MPS) or comma-separated IDs (e.g. `0,1`) |
| `--shard-gb` | `auto` | Output sharding: `auto` (`4 GB` `safetensors` shards when `> 8 GB`), `0` (single `model.safetensors`), or explicit `GB > 0` |
| `--eval` | off | Auto-run `fitq verify` + held-out `fitq eval` → `<out>/eval_report.json` |
| `-y` / `--yes` | off | Skip interactive confirmation prompt on `> 1 hr` runs (auto-skipped on non-TTY) |
| `--role-widths` | *(none)* | Restrict or pin widths per role (e.g. `--role-widths core=6,experts=4` or `core=6,mlp=4`; auto-skips sensitivity when all roles pinned) |
| `--single-node` | off | Opt-in uncapped wide input Hadamard blocks **strictly for 1-GPU non-TP serving** (default caps cut inputs at `128` for universal multi-node TP) |
| `--vision` / `--drafter` (`--mtp`) / `--drafter-experts` (`--mtp-experts`) | `fq6` / `fq6` / *(follow `--drafter`)* | VLM vision (`fq6` \| `fq4` \| `fq5` \| `int8` \| `exact` \| `omit`), built-in MTP drafter (`fq6` \| `fq4` \| `fq5` \| `int8` \| `exact` \| `omit`), and optional independent bitrate for MTP routed experts (`fq0p5..fq6[:EFFORT]` \| `int8`). A model whose settings have no drafting pass keeps its drafter `exact` by default and takes only `exact` or `omit`; other values stop at the start |
| `--table` / `--embedding` / `--head` | *(required on table models)* / `int8row` / `auto` | Host lookup tables (`exact` \| `int8` \| `fq2..fq6`, explicitly required when model has PLE/Engram tables), token embeddings (`int8row` \| `fq2..fq6` \| `exact`), and `lm_head` (`plain8` \| `fq6` \| `exact`) |
| `--work` / `--keep-work` / `--low-disk-noresume` / `--max-ram` | `<out>.work` / off / off / auto | Scratch path, work retention, reduced disk use with limited crash recovery during final assembly, and optional host RAM cap (`64G`) |
| `--dry-run` | off | Validate inputs and print stage plan JSON without running |

### Most-Used `fitq eval` Flags

| Flag | Default | Meaning |
|---|---|---|
| `ORIG` / `QUANT` *(positional; or `--orig`/`--quant`)* | *(required)* | Original BF16 HF model and quantized FITQ 2.0 model folder |
| `--eval-set` | Bundled v5 7-domain eval set | Held-out eval data (repeatable; unpacked single-doc rows) |
| `--suite NAME=SRC` | *(optional)* | Evaluate multiple named suites in a single pass over model layers (repeatable, e.g. `--suite default_eval=default --suite pers=./pers_eval.jsonl`; pair with `--out-dir DIR`) |
| `--out-dir DIR` | *(optional)* | Write per-suite JSON reports (`DIR/<name>.json`) when using `--suite` |
| `--full` | off | Evaluate all `288` bundled v5 rows (`266 @ 4K + 22 @ 16K`; mutually exclusive with `--rows`) |
| `--rows` / `--seq-len` | dual-pass bundled / `72@4096` custom | Explicit `--rows` or `--seq-len` runs a single pass with the specified row count / max token length |
| `--no-long` | off | Skip the `16K` `long_context` pass |
| `--gpus` | `auto` | Shard rows bit-exactly across visible GPUs (`auto`) or comma-separated IDs (e.g. `0,1,2,3`) |
| `--score-tokens` | `auto` | `auto` (assistant tokens on chats, all tokens on raw text) \| `assistant` \| `all` |
| `--activation` | `a8` | `a8` (FITQ 2.0 block-128 rotated INT8 activations, default) \| `a16` (weights only, 16-bit activations) |
| `--sim-tp` | `1` | Simulate serving-faithful `TP=N` per-rank `a8` activation quantization across row-parallel projections (`1` = standard single-rank) |
| `--domain-weights` | equal | Domain sampling weights (e.g. `chat=1,code=1,math=1,...`) |
| `--dump-flips` | *(optional)* | Write per-flip JSONL diagnostics (`doc_id`, `domain`, `sub_domain`, `pos`, margins, KL, top-1 IDs) for every high-confidence flip |
| `--out` | *(optional)* | Save full machine-readable `fitq-eval/1` JSON report to a file |
| `--json` | off | Print the JSON report to stdout instead of the formatted table |

### Most-Used `fitq heal` Flags

| Flag | Default | Meaning |
|---|---|---|
| `ORIG` / `QUANT` | *(required)* | Original unquantized HF model and input FITQ 2.0 model folder |
| `-o` / `--out` or `--in-place` | `<quant>-healed` | Output folder for healed checkpoint, or patch input checkpoint in place after full verification |
| `--personalize PATH` | *(none)* | Personal sessions (`.jsonl`/`.jsonl.gz` or packed dir); auto-enables general guard (`--guard-calib`) and reversible rollback sidecar |
| `--calib FILE` | Bundled v5 7-domain pack | Calibration text for general healing |
| `--val-data FILE` | *(auto-split)* | Optional explicit held-out validation `.jsonl`/`.jsonl.gz` (under `--help-all`) |
| `--revert SIDECAR` | *(none)* | Restore a healed checkpoint back to its original FP32 scales bit-for-bit |
| `--gpus` | `auto` | Single or multi-GPU healing (auto VRAM offload on 24 GB GPUs) |
| `--report FILE` | *(optional)* | Write JSON healing summary report |

### Common Issues & Fixes

| Symptom | Cause | Fix |
|---|---|---|
| `router class ... is not known` | Brand-new MoE router not yet in `ROUTER_FUNCTIONS` | See [Scenario 8 (Tier 4)](#scenario-8--brand-new-or-unfamiliar-models-the-4-support-tiers) and [`CONTRIBUTING.md`](../CONTRIBUTING.md); register a pinned router function via `@register_router` in a family plugin under `fitq/convert/families/`. |
| `ninja is required to load C++ extensions` | `ninja` binary not on `PATH` | Reinstall with `pip install -e ".[cuda]"` (FITQ auto-discovers `ninja.BIN_DIR` when installed). |
| Resume refused (`signature mismatch`) | Changed flags, bit budget, or `--calib` with an existing `<out>.work` | Re-run with the exact original arguments to resume, or point `--out` / `--work` to a new directory. |
| Out of host RAM during `hout` (output-sensitivity pass) | Too many calibration rows buffered on CPU | Set `--max-ram 64G`, reduce `--calib-rows` (e.g. `64`) or `--seq-len` (e.g. `1024`). |
| High KL or high-confidence flips on `fitq eval` | Too few bits for model size, or mismatched calibration text | Increase `--bpw` by `0.3–0.5`, add `--heal` (for low bitrates), and supply domain-matched `--calib`. |

---

## 8. Plain-English Glossary

| Term | Plain-English Meaning |
|---|---|
| **`H_in` (input Hessian)** | Measures which *input* channels to a linear layer are most active on your calibration text (`E[x x^T]`). Always computed during conversion. |
| **`H_out` (output sensitivity / `hout`)** | Measures which *output* channels of a layer matter most to the model's final next-token predictions, computed via a backward pass. Enabled by default across both standard and `--fast-conversion` runs (fused into 1-Bwd Fisher on standard MoE; standalone pass on dense/looped models). |
| **One-sided vs. Two-sided rounding** | **One-sided** compensates quantization error using input activations (`H_in`) only (used on routed MoE `gate_up`). **Two-sided** weights errors on *both* inputs (`H_in`) and outputs (`H_out`), improving accuracy on dense, attention, shared-expert, and routed MoE `down_proj` layers. |
| **LDLQ** | Block error-feedback rounding (the same family as GPTQ): after quantizing each 16-column block of weights, remaining columns are adjusted to cancel out the rounding error along high-importance directions. |
| **Hadamard rotation** | An exact orthogonal sign-flip + Walsh–Hadamard transform applied before quantization to spread outlier weights evenly across rows and columns. |
| **Trellis codes (`fq0p5`–`fq6`)** | FITQ 2.0's 15 packed matrix formats (`0.50`–`6.00` bpw) that decode unsigned `INT8` weights with pure 32-bit integer arithmetic and zero lookup tables. |
| **`plain8` / `int8row` / `packedrow` / `exact`** | Non-trellis and table storage kinds: `plain8` (rotated 8-bit matrices like `lm_head`), `int8row` (8-bit per-row tables like token embeddings and vision projections), `packedrow` (trellis-coded lookup tables), and `exact` (unmodified norms, routers, and tiny gates). |
| **Coverage pool** | Extra calibration rows streamed automatically on MoE models so rarely-routed experts see enough tokens to get reliable statistics. |
| **Universal multi-node TP (default) / `--single-node`** | By default, row-parallel inputs (`o_proj`, `out_proj`, `down_proj`, expert `down`) cap Hadamard blocks at `128` so checkpoints split cleanly across multi-node tensor parallelism out of the box; pass `--single-node` to opt into uncapped wide blocks on cut inputs. |
| **MTP (Multi-Token Prediction)** | A built-in speculative drafting block shipped inside some base checkpoints (`--drafter fq6` quantizes and includes it by default, or `exact` where FITQ can't calibrate it; `--drafter omit` optionally drops it when using a standalone drafter). |
| **PLE / Engram tables** | Large n-gram embedding lookup tables used by certain architectures (such as Qwen3.8-Flash-Next and DeepSeek-V4.1) that live in host RAM rather than GPU VRAM. |
| **High-confidence token flips** | In `fitq eval`, how often the quantized model picks a different top token when the original BF16 model was `≥ 90%` confident. |

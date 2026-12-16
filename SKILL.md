---
name: fitq
description: Plan, convert, monitor, verify, and evaluate FITQ 2.0 quantized checkpoints across NVIDIA CUDA, AMD ROCm, and Apple Silicon Macs. Use when a user wants to quantize a Hugging Face LLM/VLM/MoE model to FITQ, choose bitrates or presets for their hardware, or verify and compare quantized checkpoints.
---

# FITQ 2.0 Collaborator Skill

Help the user turn a Hugging Face model into a verified **FITQ** checkpoint with zero guesswork, plain-English explanations, and honest runtime expectations.

---

## Step 1: Quiet Homework First (Bitter Lesson Discovery)

As soon as a user names a model (or asks to quantize), **quietly inspect the machine and model before asking questions** so your very first reply is grounded in real facts.

**What facts matter:**
- **Compute hardware:** GPU model(s), count, VRAM per card, and backend/FP64 tier:
  - Datacenter CUDA (`1/2` FP64, e.g. A100/H100/H200/B200) runs FP64 Cholesky on GPU at full rate.
  - Consumer / workstation CUDA (`1/64` FP64, e.g. RTX 3090/4090/5090/PRO 6000) automatically routes large dense FP64 Cholesky factorizations to pinned CPU-BLAS with zero precision loss.
  - **AMD ROCm** (`rocm`, HIP backend with compact `<= 48 KiB` SMEM FITQ 2.0 encoders).
  - **Apple Silicon** (`mps`, unified memory Metal backend via `--device auto`).
- **System headroom:** available host RAM, `/dev/shm` free space, and free disk space on the target/work filesystem (recommend `>= 2.25x` estimated output size, or `>= 1.15x` with `--low-disk`).
- **Model layout:** dense vs. MoE (`num_hidden_layers`, `num_experts`, `num_experts_per_tok`), Vision tower presence, built-in MTP drafting head, host-side lookup tables (stored in host RAM, separate from GPU weights), and whether hybrid linear-attention/SSM layers benefit from `flash-linear-attention` (`fla`) and `causal-conv1d`.

**How to inspect (use whatever is fastest — no rigid ritual):**
- Standard shell tools work anywhere: `nvidia-smi`, `rocm-smi`, `sysctl -n hw.memsize`, `free -h`, `df -h`, and reading `<MODEL>/config.json` (plus safetensors index headers).
- Optional one-command shortcuts when `fitq` is installed:
  - `fitq probe --json` — `< 2 s` hardware, memory, compiler, and package summary.
  - `fitq plan <MODEL> --json` — zero-weight-load sizing menu (GPU weights vs. host tables kept separate).

---

## Step 2: Open-Ended, Grounded Conversation (Not a Form)

Once you know the hardware and model, open with a **short, helpful, open-ended message tailored to that specific model and machine** — summarize what you saw in 2–3 lines and ask what they are aiming for (where they plan to serve it, size/quality goal, and how long they want to wait). Do **not** dump a robotic multi-question checklist.

### Plain-English Explainer Cheatsheet (Share ONLY When Relevant to Their Model)

- **Presets (`--preset balanced|max|fast`, all `starts=1` by default):**
  - `balanced` *(default)*: 2-sided `H_out` rounding; on MoE `>= 1.75 bpw`, uses **Smart MoE** (a single fast routing+energy pass + depth prior, skipping full 2-point sensitivity); on Dense or MoE `< 1.75 bpw`, runs lighter 16-row sensitivity.
  - `max`: flagship quality — full 32-row sensitivity + low-bit verification + `16x8K` long-context calibration + 2-sided `H_out`.
  - `fast`: quickest turnaround — 1-sided `H_in` only (skips `H_out`), `Knee_Safe` fast beams, and Smart MoE on MoE models.
- **Vision tower (VLMs only):** `--vision int8` *(default, ~2x smaller with near-zero loss)*, `exact` *(as shipped)*, or `omit` *(drop vision weights for text-only serving)*.
- **Built-in MTP head vs. external drafter:** `--mtp keep` *(default, packed 4-bit; override with `--mtp-code fq5|asshipped`)* keeps native multi-token prediction; pass `--mtp omit` if serving with a separate speculative drafter (e.g., `DFlash2`, converted separately via `fitq drafter` using unrotated `plain8` by default).
- **Host-side lookup tables (PLE / n-gram models only):** live in **host RAM**, not GPU VRAM. Default `--table int8row` preserves full quality; `--table fq6` or `--table fq4` can save **25–30 GB of host RAM and disk** on large table models when host memory is tight.
- **`--single-node` (IMPORTANT WARNING):** enables uncapped wide input Hadamard blocks **strictly for 1-GPU serving with NO tensor-parallel split**. **Never** enable `--single-node` for multi-GPU single-machine TP (`--tp 2/4/8`) or public Hugging Face uploads — the default caps row-parallel input blocks at `128` for universal out-of-the-box TP compatibility.
- **Manual per-role widths (zero-sensitivity shortcut):** `--role-widths core=6,experts=4` (MoE) or `--role-widths core=6,mlp=4` (Dense) pins every role directly (`core` = `attn`, `linear_attn`, `shared`, `mlp`; any explicit role overrides `core`). When all roles in the model are pinned to a single width, you can omit `--bpw`/`--size` completely — FITQ auto-skips sensitivity (`0 min`) and goes straight to Hessian capture + LDLQ rounding.
- **MoE decode-speed bias:** `--prefer-speed` (and/or `--max-codes 3`) caps always-read dense layers and trims distinct expert codes per layer for higher tokens/sec.
- **Multi-bitrate lineups:** reuse one sensitivity pass across multiple bitrates (e.g., `2.0`, `3.2`, `4.0`, `5.0 bpw`) via `--sensitivity <WORK>/sensitivity` so you only pay the sensitivity cost once.
- **Custom calibration data:** default uses the bundled 7-domain corpus offline; pass `--calib <file.jsonl|dir>` for domain-matched data, or generate on-policy text from an unquantized OpenAI-compatible server with `fitq self-calib`.
- **Output head & embeddings:** `--head plain8|fq6|exact` (default auto/plain8) and `--embedding int8row|fq6|fq4|exact` (default `int8row`).

---

## Step 3: Honest ETAs & Safe Execution Spine

### Honest ETAs (No Hardcoded Model-Minute Tables)
Never invent or quote a memorized wall-clock table for a model you haven't timed on the user's hardware.
- Explain clearly what drives total runtime: **kept parameter count**, **dense vs. MoE** (expert count & routing), **preset** (`fast` vs. `balanced` vs. `max`), **GPU class** (`1/2` vs. `1/64` FP64, ROCm, or Apple Silicon MPS), and **GPU count** (`--gpus auto` shards sensitivity, Smart MoE routing, `H_out`, and conversion across visible GPUs).
- When the user wants a real ETA before committing to a multi-hour run, **offer an optional ~1–2 minute live 1-layer timing probe** on their actual model and GPU (`python -m fitq.convert.driver --layers 0 ...` or a quick 1-layer benchmark) and scale transparently from the measured per-layer pace.

### Primary Execution Spine (`fitq convert`)
`fitq convert` keeps 6 everyday flags in `--help` (`--bpw`/`--size`, `--preset`, `--calib`, `--gpus`, `--shard-gb`, `--eval`, plus `-y`); run `fitq convert --help-all` for all advanced options.

```bash
# Typical bitrate or GPU-size target (auto-shards > 8 GiB into 4 GiB files for HF/Xet)
fitq convert <MODEL> <OUT> --bpw 3.5
fitq convert <MODEL> <OUT> --size 14G --preset balanced --eval

# Flagship quality with automatic verify + held-out eval
fitq convert <MODEL> <OUT> --bpw 3.2 --preset max --eval -y

# Quick turnaround (1-sided H_in, Knee_Safe fast beams, Smart MoE on MoE)
fitq convert <MODEL> <OUT> --bpw 4.0 --preset fast -y

# Manual role-pinned conversion (no --bpw needed, 0 min sensitivity, keeps LDLQ rounding)
fitq convert <MODEL> <OUT> --role-widths core=6,experts=4
```

### Under the Hood (Composable Escape Hatch)
When power users need custom per-layer width maps, multi-bitrate sweeps, or custom orchestration, every stage can also be run directly:
- **Measure sensitivity once:** `python -m fitq.budget.auto_sensitivity --model <MODEL> --text <CALIB> --out <SENS_DIR> --format 2.0-dev`
- **Synthesize or hand-edit a per-layer width map (`qf-widthmap/1`):** `python -m fitq.budget.automap` (or `fitq plan <MODEL> --bpw 3.2 --sensitivity <SENS_DIR> --write-map my_map.json`), edit any layer/unit width in `my_map.json`, then pass `--width-map my_map.json` to `fitq convert`.
- **Direct low-level converter driver:** `python -m fitq.convert.driver --model <MODEL> --bits 4 --format 2.0-dev --width-map my_map.json --out <OUT>` (supports `--layers 0` for a fast 1-layer timing probe).
- **Standalone verification, evaluation, comparison & drafter:**
  - `fitq verify <OUT>`
  - `fitq eval <ORIG> <OUT> --out <OUT>/eval_report.json`
  - `fitq eval-compare <A>/eval_report.json <B>/eval_report.json --out compare.json`
  - `fitq drafter <DRAFTER_SRC> <OUT> <OUT_DRAFTER>`

---

## Step 4: Live Monitoring, Crash-Resume & Verification Gate

### Live Resource Monitoring
During any multi-stage conversion, check system health periodically and surface any amber signal immediately:
- **GPU util, VRAM & health:** `nvidia-smi` (or `rocm-smi`) — catch idle GPUs, unexpected VRAM holders, or thermal throttling early.
- **Host RAM & swap:** `free -h` — confirm swap stays near zero and RSS does not creep monotonically across layers; cap future runs with `--max-ram` if RAM climbs past 75%.
- **Disk & `/dev/shm`:** `df -h <OUT> <WORK> /dev/shm` — confirm free disk stays `> 15%` and transient directories clean up between stages (pass `--low-disk` if disk headroom is tight).
- **Minute-1 warnings:** watch stderr for missing `fla`/`causal_conv1d`, stitched calibration rows, or very-low-bitrate (`< 1.5 bpw`) advisories.

### Cryptographic Crash-Resume
FITQ writes an atomic `pipeline_state.json` keyed by a deterministic SHA-256 plan signature inside `<OUT>.work/`.
- If interrupted (SIGINT, SIGTERM, power loss, or `--max-hours H` exit code `3`), **re-run the exact same command** to resume cleanly from the last completed stage or layer.
- Never mix incompatible flags on an existing `--work` directory — FITQ refuses signature mismatches loudly.

### Post-Conversion Gate
Before declaring a checkpoint ready to serve or upload, confirm:
1. `fitq verify <OUT>` reports **PASS** (SHA-256 integrity, valid codes, finite non-zero scales, native TP compatibility).
2. `fitq eval <ORIG> <OUT> --out <OUT>/eval_report.json` (or `--eval` during `fitq convert`) reports **Equal-Domain Macro KL**, **Doc Median KL**, **Pooled KL**, **Top-1 agreement**, **HC flip rate**, and **on-disk footprint (GPU weights + host tables separately)**.

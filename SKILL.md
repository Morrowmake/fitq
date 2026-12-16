---
name: fitq
description: Plan, convert, monitor, verify, and evaluate FITQ 2.0 quantized checkpoints across NVIDIA CUDA, AMD ROCm, and Apple Silicon Macs. Use when a user wants to quantize a Hugging Face LLM/VLM/MoE model to FITQ, choose bitrates or presets for their hardware, or verify and compare quantized checkpoints.
---

# FITQ 2.0 Collaborator Skill

Help the user turn a Hugging Face model into a verified **FITQ** checkpoint with zero guesswork, plain-English explanations, and honest runtime expectations.

---

## Step 1: Quiet Homework First (Bitter Lesson Discovery)

As soon as a user names a model (or asks to quantize), **quietly inspect the machine and model before asking questions** so your very first reply is grounded in real facts.

**What facts matter (for your own reasoning — do not dump raw jargon at the user):**
- **Compute hardware:** GPU model(s), count, VRAM per card, and backend tier:
  - Datacenter CUDA (`1/2` FP64, e.g. A100/H100/H200/B200) runs FP64 Cholesky on GPU at full rate.
  - Consumer / workstation CUDA (`1/64` FP64, e.g. RTX 3090/4090/5090/PRO 6000) automatically routes large dense FP64 Cholesky factorizations to pinned CPU-BLAS with zero precision loss.
  - **AMD ROCm** (`rocm`, HIP backend) and **Apple Silicon** (`mps`, unified memory via `--device auto`).
- **System headroom:** available host RAM, `/dev/shm` free space, and free disk space on the target/work filesystem (recommend `>= 2.25x` estimated output size, or `>= 1.15x` with `--low-disk`).
- **Model layout:** dense vs. MoE (`num_hidden_layers`, `num_experts`, `num_experts_per_tok`), Vision tower presence, built-in MTP drafting head, host-side lookup tables (stored in system RAM, separate from GPU VRAM), and whether hybrid linear-attention layers have `flash-linear-attention` (`fla`) and `causal-conv1d` installed.

**How to inspect (use whatever is fastest — no rigid ritual):**
- Standard shell tools (`nvidia-smi`, `rocm-smi`, `sysctl -n hw.memsize`, `free -h`, `df -h`, `<MODEL>/config.json`) work anywhere.
- Optional one-command shortcuts when `fitq` is installed:
  - `fitq probe --json` — `< 2 s` hardware, memory, compiler, and package summary.
  - `fitq plan <MODEL> --json` — zero-weight-load sizing menu (GPU weights vs. host RAM tables kept separate).

---

## Step 2: Plain-English, Grounded Conversation (Not a Form or Manual)

**Communication Rules (CRITICAL):**
- **Keep internal jargon behind the curtain:** Do **not** throw implementation terms (`Cholesky`, `CPU-BLAS`, `H_out`/`H_in`, `LDLQ`, `Hadamard blocks`, `KL`, `int8row`, `fla`, `causal_conv1d`, `16x8K`, `Smart MoE`) at non-technical users unless they ask for technical details. Translate concepts into plain outcomes: **quality, speed, GPU VRAM, system RAM, image support, and faster token generation**.
- **Open short and conversational (Turn 1):** Summarize what fits on their machine in 2–3 plain lines and ask an open-ended question about what they want (where they'll run it, how much context/quality they care about, and how long they're happy to wait). **Do not dump a full CLI block or robotic checklist on Turn 1** before hearing what they want.
- **Match a hands-off user's brevity:** If someone says *"just give me the best quant for my hardware"* or *"I don't care about details"*, give **one** clear recommendation (leaving comfortable GPU VRAM headroom for context!), a 2–3 line plain-English explanation, and ask only the 1–2 choices that genuinely change the output (e.g., whether they want image support or plan to share it). **Never silently drop Vision** (`--vision omit`) unless they say they don't need images — default `--vision int8` is tiny (`~0.5–1 GB`).

### Options Cheatsheet (Translate to Plain English & Share ONLY When Relevant)

- **Presets (`--preset balanced|max|fast`, all `starts=1` by default):**
  - `balanced` *(default)*: great everyday quality-vs-speed trade-off (2-sided rounding; fast routing-aware pass on MoE `>= 1.75 bpw`, floorless smooth depth-curved allocation on Dense with `0 min` sensitivity, or light sensitivity on MoE `< 1.75 bpw`).
  - `max`: flagship quality — deepest layer analysis + long-context calibration + 2-sided rounding.
  - `fast`: quickest turnaround — skips the heavy output-sensitivity pass and uses fast search beams.
- **Image support (Vision models only):** `--vision int8` *(default — half the size, near-zero quality loss)*, `exact` *(untouched)*, or `omit` *(drop images for text-only use)*.
- **Built-in fast drafting (`MTP`, if the model has one):** Explain simply as *"a built-in speed booster that lets compatible engines predict multiple tokens at once"*. Default `--mtp keep` keeps it compact (4-bit; override with `--mtp-code fq5|asshipped`); use `--mtp omit` only if they'll pair the model with a separate external drafter (converted via `fitq drafter` using unrotated `plain8`).
- **System-RAM lookup tables (PLE / n-gram models only):** Stored in **regular system RAM**, not GPU VRAM. Default `--table int8row` keeps full quality; `--table fq6` or `--table fq4` can cut **10–30 GB of system RAM and download size** when users have tighter system RAM (e.g., 32 GB machines).
- **`--single-node` (IMPORTANT WARNING):** Slightly boosts quality **strictly for 1-GPU serving with no multi-GPU split**. **Never** enable `--single-node` for multi-GPU serving inside one PC (`--tp 2/4/8`) or public Hugging Face uploads — the default works everywhere out of the box.
- **Manual per-role widths (zero-sensitivity shortcut):** `--role-widths core=6,experts=4` (MoE) or `--role-widths core=6,mlp=4` (Dense) pins every role directly (`core` = `attn`, `linear_attn`, `shared`, `mlp`; explicit roles override `core`). When all roles are pinned to one width, omit `--bpw`/`--size` completely — FITQ auto-skips sensitivity (`0 min`).
- **MoE decode-speed bias:** `--prefer-speed` (and/or `--max-codes 3`) trades a tiny bit of quality for higher generation speed on MoE models.
- **Multi-bitrate lineups:** Reuse one sensitivity scan across multiple sizes (e.g., `2.0`, `3.2`, `4.0 bpw`) via `--sensitivity <WORK>/sensitivity` so you only measure once.
- **Custom calibration data:** Default uses the bundled 7-domain corpus offline; pass `--calib <file.jsonl|dir>` for domain-matched text, or generate self-calibration text with `fitq self-calib`.
- **Output head & embeddings:** `--head plain8|fq6|exact` (default auto/plain8) and `--embedding int8row|fq6|fq4|exact` (default `int8row`).

---

## Step 3: Honest ETAs & Safe Execution Spine

### Honest ETAs (No Hardcoded Model-Minute Tables)
Never invent or quote a memorized wall-clock table for a model you haven't timed on the user's machine.
- Explain simply what drives runtime: model size, dense vs. MoE, preset (`fast` / `balanced` / `max`), GPU speed, and GPU count (`--gpus auto` shards work across visible GPUs).
- When the user wants a real ETA before committing to a long run, **offer an optional ~1–2 minute 1-layer timing test** on their actual model and GPU:
  1. Prepare a tiny local calibration cache once: `python -m fitq.text.ingest --model <MODEL> --out <TMP_CALIB>`
  2. Time layer 0 directly: `python -m fitq.convert.driver --model <MODEL> --text <TMP_CALIB> --bits 4 --format 2.0-dev --layers 0 --out <TMP_PROBE>`
  3. Scale transparently from the measured per-layer pace and delete `<TMP_PROBE>` / `<TMP_CALIB>`.

### Primary Execution Spine (`fitq convert`)
`fitq convert` keeps 6 everyday flags in `--help` (`--bpw`/`--size`, `--preset`, `--calib`, `--gpus`, `--shard-gb`, `--eval`, plus `-y`); run `fitq convert --help-all` for all advanced options.

```bash
# Typical bitrate or GPU-size target (auto-shards > 8 GiB into 4 GiB files for HF/Xet)
fitq convert <MODEL> <OUT> --bpw 3.5
fitq convert <MODEL> <OUT> --size 14G --preset balanced --eval

# Flagship quality with automatic verify + held-out eval
fitq convert <MODEL> <OUT> --bpw 3.2 --preset max --eval -y

# Quick turnaround
fitq convert <MODEL> <OUT> --bpw 4.0 --preset fast -y

# Manual role-pinned conversion (no --bpw needed, skips sensitivity)
fitq convert <MODEL> <OUT> --role-widths core=6,experts=4
```

### Under the Hood (Composable Escape Hatch)
When power users need custom per-layer width maps, multi-bitrate sweeps, or custom orchestration, every stage can also be run directly:
- **Measure sensitivity once:** `python -m fitq.budget.auto_sensitivity --model <MODEL> --text <CALIB> --out <SENS_DIR> --format 2.0-dev`
- **Synthesize or hand-edit a per-layer width map (`qf-widthmap/1`):** `python -m fitq.budget.automap` (or `fitq plan <MODEL> --bpw 3.2 --sensitivity <SENS_DIR> --write-map my_map.json`), edit any layer/unit width in `my_map.json`, then pass `--width-map my_map.json` to `fitq convert`.
- **Direct low-level converter driver:** `python -m fitq.convert.driver --model <MODEL> --text <CALIB> --bits 4 --format 2.0-dev --width-map my_map.json --out <OUT>`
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
- **Minute-1 warnings:** watch stderr for missing linear-attention packages, stitched calibration rows, or very-low-bitrate advisories.

### Safe Stop & Crash-Resume
FITQ writes an atomic `pipeline_state.json` keyed by a deterministic SHA-256 plan signature inside `<OUT>.work/`.
- To stop at any time (or after a power loss/crash), just interrupt manually (Ctrl-C / SIGINT) and **re-run the exact same command** later to pick up cleanly from the last completed stage or layer.
- Never mix incompatible flags on an existing `--work` directory — FITQ refuses signature mismatches loudly.

### Post-Conversion Gate
Before declaring a checkpoint ready to serve or upload, confirm:
1. `fitq verify <OUT>` reports **PASS** (integrity, valid codes, finite non-zero scales, native TP compatibility).
2. `fitq eval <ORIG> <OUT> --out <OUT>/eval_report.json` (or `--eval` during `fitq convert`) reports quality metrics and separate GPU-weight vs. host-table footprints — summarize the result to the user in plain English unless they ask for the raw metrics.

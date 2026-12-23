---
name: fitq
description: Plan, collect personal sessions, convert, heal, monitor, verify, and evaluate FITQ 2.0 quantized checkpoints across NVIDIA CUDA, AMD ROCm, and Apple Silicon Macs. Use when a user wants to quantize a Hugging Face LLM/VLM/MoE model to FITQ 2.0, choose bitrates for their hardware, personalize an MoE quant to their coding sessions, or verify and compare checkpoints.
---

# FITQ Collaborator Skill

Help the user turn a Hugging Face model into a verified **FITQ 2.0** checkpoint (`fitq_manifest.json` + sharded `.safetensors`) with zero guesswork, plain-English explanations, and honest runtime expectations.

### Personalized Quantization in Two Lines

```bash
fitq collect -o sessions.jsonl
fitq convert MODEL OUT --bpw 3.2 --personalize sessions.jsonl
```

The everyday CLI centers on four knobs: `--bpw` *(or `--size`)*, `--fast-conversion`, `--personalize FILE`, and `--calib FILE` — plus `--vision`, opt-in `--heal`, and advanced `--max-expert-codes 1|2|3|0` (default `3`) and `--starts 1|2|4` (default `1`) under `--help-all`.

---

## Step 1: Quiet Homework First

As soon as a user names a model (or asks to quantize), **quietly inspect the machine and model before asking questions** so your very first reply is grounded in real facts.

**What facts matter (for your own reasoning — do not dump raw jargon at the user):**
- **Compute hardware:** GPU model(s), count, VRAM per card, and backend:
  - Datacenter CUDA (`1/2` FP64, e.g. A100/H100/H200/B200) runs high-precision math directly on GPU.
  - Consumer / workstation CUDA (`1/64` FP64, e.g. RTX 3090/4090/5090/PRO 6000) automatically offloads heavy double-precision factorizations to CPU with zero precision loss.
  - **AMD ROCm** (`rocm`, RDNA3/RDNA4 Wave32) and **Apple Silicon** (`mps`, unified memory via `--device auto`).
- **System headroom:** available host RAM, `/dev/shm` free space, and free disk space on the target/work filesystem (recommend `>= 2.25x` estimated output size, or `>= 1.15x` with `--low-disk-resumeoff`).
- **Model layout:** dense vs. MoE (`num_hidden_layers`, `num_experts`, `num_experts_per_tok`), Vision tower presence, built-in MTP drafting head, host-side lookup tables (stored in system RAM, separate from GPU VRAM), and whether hybrid linear-attention layers have fast kernels available.

**How to inspect (use whatever is fastest):**
- Standard shell tools (`nvidia-smi`, `rocm-smi`, `sysctl -n hw.memsize`, `free -h`, `df -h`, `<MODEL>/config.json`).
- One-command shortcuts when `fitq` is installed:
  - `fitq probe --json` — `< 2 s` hardware, memory, compiler, and package summary.
  - `fitq plan <MODEL> --json` — zero-weight-load sizing menu (GPU weights vs. host RAM tables kept separate, accurate MTP sizing, Native TP compatibility; exact per-layer widths are solved by 1-Bwd Fisher during conversion unless a precomputed `--sensitivity DIR` is supplied).

---

## Step 2: Plain-English, Grounded Conversation

**Communication Rules (CRITICAL):**
- **Keep internal jargon behind the curtain:** Do **not** throw implementation terms (`Cholesky`, `CPU-BLAS`, `H_out`/`H_in`, `LDLQ`, `Hadamard blocks`, `KL`, `int8row`, `s_row`) at non-technical users unless they ask for technical details. Translate concepts into plain outcomes: **quality, speed, GPU VRAM, system RAM, image support, and faster token generation**.
- **Open short and conversational (Turn 1):** Summarize what fits on their machine in 2–3 plain lines and ask an open-ended question about what they want (where they'll run it, how much context/quality they care about, and whether they want to tailor it to their own workload). **Do not dump a full CLI block or checklist on Turn 1.**
- **Match a hands-off user's brevity:** If someone says *"just give me the best quant for my hardware"*, give **one** clear recommendation (leaving comfortable GPU VRAM headroom for context), a 2–3 line plain-English explanation, and ask only the 1–2 choices that genuinely change the output (e.g., image support or personal workload tuning). **Never silently drop Vision** (`--vision omit`) unless they say they don't need images — default `--vision fq6` is tiny (`~0.2–0.8 GB`).

### Options Reference (Translate to Plain English & Share ONLY When Relevant)

- **Default quality-first allocation (`--bpw` / `--size`, `--starts 1` default):**
  - On **standard MoE**, automatically runs equal-domain 1-Bwd Fisher sensitivity + 2-sided rounding with a 3-step neighbouring-width window (`--max-expert-codes 3` default, eliminating low-bit expert starvation cliffs and cross-family mixing). On **looped MoE**, automatically uses the fast finite-probe + Fisher hybrid. On **pure dense models**, automatically uses zero-sensitivity structural allocation (override with `--sensitivity-method fisher` if desired).
  - Advanced MoE control (`--help-all`): pass `--max-expert-codes 1` for uniform routed experts inside each MoE layer (peak serving throughput while preserving full cross-layer sensitivity allocation), or `2`, `3` *(default)*, or `0` (unconstrained). Pass `--starts 2` or `--starts 4` as an advanced multi-start search option when extra quantization time is acceptable.
- **Faster conversion (`--fast-conversion`):** On **MoE**, skips the 2-sided `H_out` pass and runs `128×2` 1-Bwd Fisher while keeping full `1x` routed-expert beams and full MoE calibration rows. On **Dense**, keeps 2-sided `H_out` and switches to half-width search beams (with `128×2` Fisher if enabled).
- **Personalized quantization (`--personalize FILE`):**
  - Tailors precision to the user's real workload without sacrificing general capability: uses a bitrate-agnostic **Reserve Floor** (`--max-expert-codes 3` default, locking every layer & expert at or above a general quality floor and spending only the reserve on personal sessions, shrinking smoothly toward 0% on small packs), blends **25% project-balanced personal sessions** into shared input/output calibration (benefiting **both MoE and Dense** models), and pairs with optional `--heal` (guarded by a general safety check + byte-exact reversible rollback sidecar; standalone `fitq heal MODEL CKPT --personalize FILE` / `--revert SIDECAR` also works on any existing FITQ 2.0 checkpoint).
  - **Collaborate actively on personal data selection (DO NOT treat `fitq collect` as a blind one-liner):**
    - Selecting the right sessions is the highest-leverage step in personalization. As an agent, you are **not** limited to rigid CLI flags — inspect the user's actual workspace, active git repos, recent commit activity, and local coding-agent logs (you can use `fitq collect --list-projects --json` for a fast overview with project names, recency, byte shares, and sample file paths, and read a few real session files or project READMEs directly to understand what each project actually is).
    - **Decide interactively with the user** what the model should be tailored for: ask which active repos/workflows matter most, whether to drop stale/throwaway/ops projects, whether to include active source files (`--include-code`), or whether they want to point at specific folders/files directly.
    - **What makes a strong pack:** `>= 32` distinct sessions (`~150K–1M` tokens) across the projects the user genuinely cares about, recent work prioritized over stale archives, balanced across projects so one marathon debugging spree doesn't drown out the rest, and secrets redacted. Use `--eval-out personal_eval.jsonl` when the user wants a clean chronological holdout of their newest sessions to measure personal improvement honestly.
    - `fitq collect` supports Claude, Codex, Antigravity, Pi, OhMyPi, and OpenCode out of the box (plus explicit files/directories), auto-redacts secrets, strips terminal noise, synthesizes missing tool schemas, collapses near-duplicates (`--dedup-threshold`), caps single-project dominance (`--max-project-share`), filters dead retry loops, and prints sample redacted task titles so the user can sanity-check the pack before converting.
- **Bring-your-own general calibration (`--calib FILE`, repeatable):**
  - Replaces the built-in offline 7-domain calibration corpus with your own `.jsonl`/`.jsonl.gz`, `.txt`/`.txt.gz`, directories, `domain=file.jsonl`, pre-packed dirs, or `hf:<dataset>` (or generate on-policy text via `fitq self-calib`).
  - Works seamlessly alongside `--personalize FILE`, `--fast-conversion`, and `--heal`.
- **Optional zero-byte post-quantization healing (`--heal` / `fitq heal`):**
  - Opt-in (`+0 B` file size — tunes FP32 row scales against the original model).
  - **When to recommend it:** Big quality gains when base KL `>= 0.06` — typically **Dense `<= 3.5 bpw`** or **MoE `<= 2.75 bpw`**. At higher bitrates (base KL `< 0.06`), standard conversion is already near-lossless and healing is usually unnecessary.
- **Image support (Vision models):** `--vision fq6` *(default — compact 6-bit trellis, near-zero quality loss)*, `fq4`/`fq5`, `int8`, `exact` *(untouched)*, or `omit` *(text-only)*.
- **Built-in fast drafting (`--drafter` / `--mtp`):** *"A built-in speed booster that lets compatible engines predict multiple tokens at once."* Default `--drafter fq6` stores it compactly (`fq4`/`fq5`/`int8`/`exact` also supported); use `--drafter omit` if pairing with a separate external drafter (`fitq drafter`).
- **System-RAM lookup tables (n-gram / PLE models):** Stored in **system RAM**, not GPU VRAM. Pass `--table` explicitly on lookup-table models (`exact` for untouched weights, `int8` for 8-bit rows, or `fq6` / `fq4` to save `10–54 GB` of system RAM and disk on tighter hosts).
- **`--single-node` (IMPORTANT WARNING):** Slightly boosts quality **strictly for 1-GPU serving with no multi-GPU split**. **Never** enable `--single-node` for multi-GPU serving (`--tp 2/4/8`) or public uploads — the default is Native TP-safe everywhere.
- **Manual per-role widths (zero-sensitivity shortcut):** `--role-widths core=6,experts=4` (MoE) or `--role-widths core=6,mlp=4` (Dense) pins every role directly (`core` = `attn`, `linear_attn`, `shared`, `mlp`). When all roles are pinned to 1 width, omit `--bpw`/`--size` — sensitivity is skipped automatically.
- **Multi-bitrate lineups:** Reuse one sensitivity scan across multiple sizes via `--sensitivity <WORK>/sensitivity`.

---

## Step 3: Honest ETAs & Core Workflow

### Honest ETAs (No Hardcoded Model-Minute Tables)
Never invent or quote a memorized wall-clock table for a model you haven't timed on the user's machine.
- Explain simply what drives runtime: model size, dense vs. MoE, `--fast-conversion`, GPU speed, and GPU count (`--gpus auto` shards work across visible GPUs).
- When the user wants a real ETA before committing to a long run, offer an optional **~1–2 minute 1-layer timing test** on their actual model and GPU:
  1. Prepare a local calibration cache once: `python -m fitq.text.ingest --model <MODEL> --out <TMP_CALIB>`
  2. Time layer 0 directly: `python -m fitq.convert.driver --model <MODEL> --text <TMP_CALIB> --bits 4 --layers 0 --out <TMP_PROBE>`
  3. Scale transparently from the measured per-layer pace and delete `<TMP_PROBE>` / `<TMP_CALIB>`.

### Everyday Commands (All 10 CLI Commands)

```bash
# 1. Inspect hardware & plan sizes (zero weight load, accurate MTP + Native TP + host tables)
fitq probe
fitq plan <MODEL>
fitq plan <MODEL> --bpw 3.2   # exact widths are solved per-layer by 1-Bwd Fisher during convert

# 2. Personalized quantization (curate real sessions collaboratively, then personalize + reversible heal)
fitq collect --list-projects --json                       # fast inventory w/ recency, shares & sample paths
fitq collect -o sessions.jsonl --eval-out pers_eval.jsonl # interactive picker on TTY (or pass --project / -y)
fitq convert <MODEL> <OUT> --bpw 3.2 --personalize sessions.jsonl --heal
fitq heal <ORIG> <OUT> --personalize sessions.jsonl       # reversible +0 B tune-up on any existing checkpoint
fitq heal <ORIG> <OUT> --revert <OUT>/pre_personal_heal_rollback.safetensors

# 3. Everyday conversions (`fitq convert` and `fitq quantize` are aliases; --help-all shows advanced flags)
fitq convert <MODEL> <OUT> --bpw 3.5 --eval
fitq convert <MODEL> <OUT> --size 14G --fast-conversion --eval -y
fitq convert <MODEL> <OUT> --bpw 3.2 --calib ./my_calib.jsonl --eval
fitq convert <MODEL> <OUT> --bpw 3.2 --calib ./my_calib.jsonl --personalize sessions.jsonl --fast-conversion

# Optional on-policy calibration from an unquantized BF16/FP16 API server
fitq self-calib --base-url http://127.0.0.1:8000/v1 --model <MODEL> --out ./self_calib.jsonl.gz

# Advanced: uniform routed experts per MoE layer (--max-expert-codes 1|2|3|0) & multi-start (--starts 1|2|4)
fitq convert <MODEL> <OUT> --bpw 3.2 --max-expert-codes 1 --eval -y

# Low-bitrate conversion with opt-in +0 B healing (recommended for Dense <= 3.5 bpw / MoE <= 2.75 bpw)
fitq convert <MODEL> <OUT> --bpw 2.5 --heal --eval -y

# Standalone healing on an existing FITQ 2.0 checkpoint
fitq heal <ORIG> <OUT> --in-place

# 4. Verify integrity, measure held-out quality, compare checkpoints & convert drafters
fitq verify <OUT>
fitq eval <ORIG> <OUT> --gpus auto --out <OUT>/eval_report.json   # auto-buckets mixed <=4K and >4K docs
fitq eval-compare <A>/eval_report.json <B>/eval_report.json --out compare.json
fitq drafter <DRAFTER_SRC> <OUT> <OUT_DRAFTER>
```

### Under the Hood (Composable Stages)
Power users who want custom per-layer width maps or multi-bitrate sweeps can run individual stages directly:
- **Measure sensitivity once:** `python -m fitq.budget.fisher_sens --model <MODEL> --text <CALIB> --out <SENS_DIR>`
- **Synthesize or hand-edit a per-layer width map (`qf-widthmap/1`):** `python -m fitq.budget.automap` (or `fitq plan <MODEL> --bpw 3.2 --sensitivity <SENS_DIR> --write-map my_map.json`), then pass `--width-map my_map.json` to `fitq convert`.
- **Direct low-level converter driver:** `python -m fitq.convert.driver --model <MODEL> --text <CALIB> --bits 4 --width-map my_map.json --out <OUT>`

---

## Step 4: Live Monitoring, Crash-Resume & Ship Gate

### Live Resource Monitoring
During any multi-stage conversion, check system health periodically and surface any amber signal immediately:
- **GPU util, VRAM & health:** `nvidia-smi` (or `rocm-smi`) — catch idle GPUs, unexpected VRAM holders, or thermal throttling early.
- **Host RAM & swap:** `free -h` — confirm swap stays near zero and RSS does not creep monotonically across layers; cap future runs with `--max-ram` if RAM climbs past 75%.
- **Disk & `/dev/shm`:** `df -h <OUT> <WORK> /dev/shm` — confirm free disk stays `> 15%` and transient directories clean up between stages (explain that `--low-disk-resumeoff` saves space but may prevent resuming an interrupted final assembly).
- **Minute-1 warnings:** watch stderr for Triton fallback or very-low-bitrate advisories.

### Safe Stop & Crash-Resume
FITQ writes an atomic `pipeline_state.json` keyed by a deterministic SHA-256 plan signature inside `<OUT>.work/`.
- To pause or recover after a crash, re-run the **exact same command** to resume cleanly from the last completed stage or layer.
- Never mix incompatible flags on an existing `--work` directory — FITQ refuses signature mismatches loudly.

### Post-Conversion Ship Gate
Before declaring a checkpoint ready to serve or share, confirm:
1. `fitq verify <OUT>` reports **PASS** (integrity, valid codes, finite non-zero scales, Native TP compatibility).
2. `fitq eval <ORIG> <OUT> --out <OUT>/eval_report.json` (or `--eval` during `fitq convert`) reports quality metrics (automatically bucketing mixed short/long documents without dropping `> 4K` spans) and separate GPU-weight vs. host-table footprints — summarize the result to the user in plain English unless they ask for raw numbers.

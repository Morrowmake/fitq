---
name: fitq
description: Plan, convert, monitor, verify, and evaluate FITQ 2.0 quantized checkpoints across NVIDIA CUDA (datacenter & consumer/workstation), AMD ROCm, and Apple Silicon Macs. Use when a user wants to quantize a Hugging Face LLM/VLM/MoE model to FITQ, choose bitrates or presets for their hardware, or verify and compare quantized checkpoints.
---

# FITQ 2.0 Conversion & Evaluation Skill

Use this workflow whenever a user asks to quantize, size, verify, or evaluate a model with **FITQ**.

## Core Command Map

| Command | Purpose |
|---|---|
| `fitq probe [--json]` | `< 2 s` hardware detector (GPUs, VRAM, FP64 tier, RAM, `/dev/shm`, disk, `fla`/`causal_conv1d`) |
| `fitq plan MODEL [--json]` | CPU-only FITQ 2.0 bitrate menu (`2.0–5.0 bpw` -> GPU weights, host tables, disk, calibrated ETA) |
| `fitq convert MODEL OUT` | Primary end-to-end quantization (`fitq quantize` works as a backward-compatible alias) |
| `fitq verify DIR` | Cryptographic SHA-256, header, code, finite-scale, and native TP verification |
| `fitq eval ORIG QUANT` | Held-out quality evaluation (Equal-Domain Macro KL, Doc Median KL, Pooled KL, EXT-11 diagnostics) |
| `fitq eval-compare A B` | Paired statistical comparison with 95% bootstrap CIs between two `fitq eval` reports |
| `fitq self-calib` | Generate on-policy calibration text from an unquantized OpenAI-compatible endpoint |
| `fitq drafter SRC TARGET OUT` | Convert a speculative drafter to FITQ 2.0 (unrotated `plain8` default, paired to target) |

---

## Step 1: Probe Hardware & Model (`< 5 s`, Zero Weight Downloads)

Always run these two read-only commands **before** proposing flags or quoting an ETA:

```bash
fitq probe --json
fitq plan <MODEL> --json
```

If `fitq probe` is not yet on `PATH`, fall back to `nvidia-smi --query-gpu=index,name,memory.total,memory.free,compute_cap --format=csv,noheader`, `rocm-smi` (AMD), or `sysctl -n hw.memsize` (macOS), plus `free -h` and `df -h`.

Record these facts from the probe:
1. **Backend & FP64 tier:**
   - **Datacenter CUDA (`1/2` FP64):** `sm_80` / `sm_90` / `sm_100` (e.g. A100, H100, H200, B200) — full-rate FP64 Cholesky on GPU.
   - **Consumer / Workstation CUDA (`1/64` FP64):** `sm_86` / `sm_89` / `sm_120` (e.g. RTX 3090, 4090, 5090, RTX PRO 6000) — FITQ automatically routes large dense FP64 Cholesky factorizations to pinned CPU-BLAS with zero precision loss.
   - **AMD ROCm (`rocm`):** HIP backend with compact `<= 48 KiB` SMEM FITQ 2.0 encoders.
   - **Apple Silicon (`mps`):** Unified memory Metal backend (`--device auto` detects MPS automatically).
2. **Memory headroom:** GPU VRAM per card, total/available host RAM, `/dev/shm` free, and free space on the output/work filesystem (recommend `>= 2.25x` estimated output size, or `>= 1.15x` with `--low-disk`).
3. **Model layout from `fitq plan`:** Dense vs. MoE (`n_layers`, `n_experts`), whether **host-RAM lookup tables** are present (separate from GPU weights!), vision tower presence, and whether linear-attention/SSM layers need `flash-linear-attention` / `causal-conv1d`.

---

## Step 2: 5-Question Plain-English User Interview

Ask the user only the questions not already answered by their prompt:

1. **Model:** Which local checkpoint directory or Hugging Face repo ID should we convert?
2. **Target serving machine & VRAM:** Where will the quantized model run (e.g., 24 GB single GPU, 64 GB / 96 GB workstation, 2x GPU TP, or 128 GB Mac Studio), and how much GPU weight headroom should remain for KV cache?
3. **Priority:** Do you want **maximum quality**, **smallest size**, or **fastest decode speed** (on MoE, `--prefer-speed` / `--max-codes 3`)? For VLMs or host-table models: keep vision (`int8` default vs. `omit`) and host tables (`int8row` default vs. `fq6`/`fq4` to save RAM/disk)?
4. **Time budget:** Do you want a quick turnaround (`< 1 hr` -> `--preset fast`), balanced single-session run (`--preset balanced`, default), or overnight flagship quality (`--preset max`)?
5. **Packaging & verification:** Keep default auto-sharding (`--shard-gb auto`, 4 GiB shards above 8 GiB — ideal for Hugging Face Hub/Xet) or force a single file (`--shard-gb 0`)? Run automatic held-out evaluation (`--eval`) after `verify`?

---

## Step 3: Hardware x Model x Time Budget Decision Matrix

Use the probed hardware tier and the user's answers to pick exact flags and set an **honest ETA** before launching.

| Hardware Tier | Typical Model Class | Recommended Preset & Flags | Notes & Calibrated ETA Guidance |
|---|---|---|---|
| **Consumer GPU (24–32 GB, `1/64` FP64)** | 7B–14B Dense or 30B–35B MoE | `--preset balanced` (default); add `--low-disk` if SSD `< 2.5x` output; `--max-ram` if host RAM `<= 64 GB` | Dense 8B: ~15–25 min (`balanced`), ~35–50 min (`max`). 35B MoE: ~2–3 hr (`balanced`), ~4–6 hr (`max`). |
| **Workstation GPU (48–96 GB, `1/64` FP64)** | 27B–32B Dense or 35B–120B MoE | `--preset balanced` for same-day; `--preset max` overnight; `--table fq6` if host-table RAM is tight | Dense 27B: ~40–60 min (`balanced`), ~1.5–2 hr (`max`). 35B MoE: ~1.5–2.5 hr (`balanced`), ~3.5–5 hr (`max`). |
| **Multi-GPU Datacenter (`2–8x`, `1/2` FP64)** | 27B–400B Dense / MoE | `--preset max --gpus auto --eval` (default `--gpus auto` uses all visible GPUs) | 4x `1/2`-FP64 GPUs scale sensitivity, `H_out`, and MoE/dense conversion cleanly: 35B MoE `max` ~35–55 min; 27B dense `max` ~15–25 min. |
| **Apple Silicon Mac Studio (64–512 GB MPS)** | 3B–35B Dense / MoE | Zero-flag `fitq convert MODEL OUT --bpw 4.0` (auto-detects MPS); prefer `--preset balanced` or `fast` for `> 14B` | Unified memory handles large checkpoints cleanly; expect ~3–4x datacenter GPU time. Set `--max-ram` to leave >= 16 GB for macOS. |
| **AMD ROCm (`Wave32`, 24–192 GB)** | 7B–120B Dense / MoE | `fitq convert MODEL OUT --bpw B --preset balanced` (`--gpus auto` respects `HIP_VISIBLE_DEVICES`) | FITQ 2.0 compact kernels run natively on HIP; ~1.3x datacenter CUDA pace. |

### Exact Flag Cheat Sheet

- **Target by bitrate:** `fitq convert MODEL OUT --bpw 3.5`
- **Target by GPU weight size (host tables accounted separately):** `fitq convert MODEL OUT --size 14G`
- **Flagship overnight + auto-verify + held-out eval:** `fitq convert MODEL OUT --bpw 3.2 --preset max --eval -y`
- **Quick smoke test (`< 1 hr`):** `fitq convert MODEL OUT --bpw 4.0 --preset fast -y`
- **Custom calibration corpus:** `fitq convert MODEL OUT --bpw 3.2 --calib ./my_calib.jsonl.gz`
- **MoE decode-speed bias:** `fitq convert MODEL OUT --bpw 3.2 --prefer-speed --max-codes 3` (run `fitq convert --help-all` for all advanced flags)
- **Tight disk or shared host RAM:** add `--low-disk` and/or `--max-ram 64G`
- **Force single file instead of 4 GiB shards:** add `--shard-gb 0`
- **Legacy FITQ 1.0 container:** add `--format 1.0`

---

## Step 4: Live Monitoring, Resume & Post-Conversion Gate

### Live Resource Monitoring (Every 5–10 Minutes)
During any multi-stage conversion, monitor resources continuously and surface any amber signal immediately:
- **GPU utilization, VRAM & health:** `nvidia-smi` (or `rocm-smi`) — watch for idle GPUs (`< 80%` outside I/O boundaries), thermal throttling, or unexpected VRAM holders.
- **Host RAM & swap:** `free -h` — ensure swap stays near zero and RSS does not creep monotonically across layers. If RAM approaches 75% of capacity, cap future runs with `--max-ram`.
- **Disk & `/dev/shm`:** `df -h <OUT> <WORK> /dev/shm` — confirm free disk stays `> 15%` and work/spill directories clean up between stages.
- **Data quality warnings:** Watch stderr at minute 1 for missing fast-kernel tips (`flash-linear-attention`, `causal-conv1d`), stitched calibration rows, or low-bitrate warnings (`< 1.5 bpw`).

### Cryptographic Crash-Resume
FITQ writes an atomic `pipeline_state.json` keyed by a deterministic SHA-256 `plan_signature` inside `<OUT>.work/`.
- If interrupted (SIGINT, SIGTERM, power loss, or `--max-hours H` exit code `3`), **re-run the exact same command** to resume cleanly from the last completed stage or layer.
- Never mix options across an existing `--work` directory — FITQ refuses signature mismatches loudly rather than silently mixing incompatible stages.

### Post-Conversion Verification & Evaluation Gate
If `--eval` was not passed to `fitq convert`, run the verification gate explicitly:

```bash
# 1. Cryptographic integrity, SHA-256, code & TP checks
fitq verify <OUT>

# 2. Held-out forward/reverse KL, Equal-Domain Macro KL, Doc Median KL, & EXT-11 diagnostics
fitq eval <ORIG_MODEL> <OUT> --out <OUT>/eval_report.json

# 3. Optional: compare two checkpoints on the exact same held-out documents
fitq eval-compare <BASE_DIR>/eval_report.json <OUT>/eval_report.json --out compare.json

# 4. Optional: convert a paired speculative drafter (FITQ 2.0 unrotated plain8 default)
fitq drafter <DRAFTER_SRC> <OUT> <OUT_DRAFTER>
```

Always report **Equal-Domain Macro KL**, **Doc Median KL**, **Pooled KL**, **Top-1 agreement**, **HC flip rate**, **disk size (GPU weights + host tables separately)**, and **`fitq verify` PASS** before declaring a checkpoint ready to serve or publish.

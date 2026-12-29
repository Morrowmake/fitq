# FITQ 2.0 Agent SOP — GCP GPU VMs (G2 L4 & G4 RTX PRO 6000)

Agent-first runbook for **FITQ 2.0** quantization on ephemeral GCP **G2 (`L4 24 GB`, `sm_89`)** and **G4 (`RTX PRO 6000 96 GB`, `sm_120`)** VMs. Companion: [FITQ2_COLAB_SOP.md](FITQ2_COLAB_SOP.md) | [CONVERTING.md](CONVERTING.md).

## Agent Contract & Zero-Interruption Loop
- **Progressive-disclosure intake (ask once, never a 12-item tax form; translate to CLI flags internally):**
  1. **Model link (first):** User pastes HF link/ID. Run Step 1 quietly (`< 10 s`, if `fitq` is available locally): if gated/private (`401`/`GatedRepoError`), ask for `HF_TOKEN` (never paste in chat; for fine-grained tokens check *"Read access to contents of all public gated repos"* + Write if uploading to private HF Hub); if source weights aren't **BF16** (e.g. FP8/FP4 or GGUF/AWQ/GPTQ), warn plainly that BF16 avoids double-compression loss (and GGUF/AWQ/GPTQ cannot convert).
  2. **Show ONE compact recommended preset card + ask only 3–4 essentials:**
     - Preset card includes: target file size & plain-English memory/context (e.g. `32K ≈ ~50 pages`, `64K ≈ ~100 pages`; on macOS, reserve ~10–12 GB for macOS unified-memory headroom), **recommended GPU by lowest *total* job cost** (comparing G2 Spot L4 vs. G4 Spot RTX PRO 6000 vs. On-Demand with rough ETA + total `$` range, warning Spot is ~40–59% cheaper but can be reclaimed), **silent-unless-error/done** reporting, and **auto-delete afterward (`$0` idle billing)**.
     - **3–4 essential asks:** (a) Target device/RAM (if not stated), (b) `GCP_PROJECT` ID (top bar of GCP Console; if user lacks local `gcloud`, recommend **GCP Cloud Shell `>_` button in browser** — `gcloud` is preinstalled with zero local setup), (c) **Attended vs. overnight + where to save:** *short/attended* → **direct download to PC (`gcloud compute scp`)** + delete VM; *overnight/unattended* → **private HF Hub / GCS / Google Drive** + **in-VM upload (incl. failure log) & self-delete** (never pair `scp` with auto-delete overnight — a sleeping laptop breaks `scp`!), (d) **Green light** (and any `[AMBER!]` choice).
     - **Optional *"Customize defaults?"* footer (1 line, don't force answers):** All-Rounder *(default)* vs. Personalized (`--personalize <FILE>`, [SKILL.md](../SKILL.md)); best accuracy *(default)* vs. faster (`--fast-conversion`); extra accuracy polish (`--heal`, `+0 B`, adds ~15–30 min, default on for tighter sizes); 1–2 min speed test first (`--time-probe`); accuracy/KLD test (`fitq eval`, *default*) vs. verify-only; Spot auto-retry across zones *(default: yes)* vs. On-Demand; keep/stop VM instead of delete.
- **Quiet when healthy / auto-recover:** After one green light, execute Steps 2–6 autonomously. Report **only** on error or final verified/`HOLD_` receipt (plus milestones if requested). Silently auto-recover lossless faults (Spot retry/failover, `tmux` linger/resume, `$WORK/layers` cleanup, `FITQ_SEG_GRAD_WINDOW=1`); interrupt human **only** on unrecoverable fault, GPU escalation, or final receipt.
- **Hard invariants:** Read `fitq plan --json` under `plan["summary"]`; **never** `--single-node` on shared builds; **never** `--work` on FUSE Drive; **never** publish without `fitq verify` PASS (+ Step 5 `fitq eval` PASS unless opted out); set `--max-run-duration` (e.g. `12h`, state worst-case cap `$`) on unattended VMs; if checkpoint upload fails, **`sudo poweroff` (stop VM — `$0/hr` GPU, preserves disk)** instead of deleting or idling; **always** verify `0` orphans after deletion.

## Step 1 — Preflight, Sizing & Quality Gate (`CPU`, `< 10 s`)
1. **Binary `GiB` sizing** (`Q8` KV = `1.0625 B/scalar`; `M_runtime` = `0.75–0.85` `<= 9B`/`<= 15B` MoE, `1.00–1.25` `12B–35B`/`20B–57B`, `1.25–1.60` `35B–100B`, `1.80` `> 100B`):
   - `M_kv = (N_full*2*H_kv*d_head*1.0625*CTX + N_swa*2*H_kv*d_head*1.0625*(W+512)) / 2**30 + M_state`
   - Built-in MTP (`--drafter fq6`) counts **inside** `--size`; external `fitq drafter` (`plain8`) is subtracted separately.
2. **Plan with EXACT convert flags** (`--vision`, `--drafter`, `--embedding`, `--table`, `--max-expert-codes`; `--embedding int8` counts **inside** `--size`; `--head fq6` is `convert`-only):
   ```bash
   fitq plan "$HF_REPO" --size "${SIZE_GIB}GiB" --gpus auto --json > /tmp/plan.json
   python3 - <<'PY'
   import json
   s = json.load(open("/tmp/plan.json"))["summary"]; cr = s["conversion_resources"]
   print(f"bpw={s['predicted_bpw']} (final={s.get('final_bpw')}) | disk={s['disk_gb']}GB | gpu={s.get('gpu_weights_gb')}GB")
   print(f"vram={cr['estimated_gpu_vram_gib']}GiB | ram={cr['estimated_host_ram_gib']}GiB | scratch={cr['estimated_scratch_disk_gb']}GB")
   print("tier:", "G2 (L4)" if cr["estimated_gpu_vram_gib"] <= 21.5 else "G4 (96GB)" if cr["estimated_gpu_vram_gib"] <= 88.0 else "Multi-GPU")
   PY
   ```
3. **Support tier:** `0` unclassified tensors → continue; novel tensors/router/loop → **`[BLOCK]`** until 2-file plugin (`FP64 < 1e-11`, planted-fault RED, contract/hygiene `pytest`, `check_spec_20.py`; see [CONTRIBUTING.md](../CONTRIBUTING.md)).
4. **Quality gate (`predicted_bpw`):**

| Gate | Dense `<= 4.7B` / Looped | Dense `>= 7B` *(incl. `70B+`)* | Sparse MoE `>= 15B` | Small MoE `< 15B` | Action |
|---|---|---|---|---|---|
| **`[GREEN]`** | `>= 4.50` | `>= 3.75` *(70B+: `>= 3.25`)* | `>= 2.75` | `>= 3.50` | Proceed (cap `--bpw 4.5–6.0` if roomy). |
| **`[YELLOW]`** | `3.50–4.49` | `3.00–3.74` *(70B+: `2.50–3.24`)* | `2.00–2.74` | `2.75–3.49` | Proceed with **mandatory `--heal`** (`+0 B`). |
| **`[AMBER!]`** | `2.75–3.49` | `2.25–2.99` *(70B+: `2.00–2.49`)* | `1.65–1.99` | `2.25–2.74` | **`[ASK USER]`** — offer next tier, `64K`/`32K` Q8 KV, `K=q8_0,V=q4_0`, or global-only Q4 on SWA (never all-layer `q4_0`). |
| **`[RED!]`** | `< 2.75` | `< 2.25` *(70B+: `< 2.00`)* | `< 1.65` | `< 2.25` | **`[BLOCK]`** unless user explicitly overrides. |

## Step 2 — Choose GPU Tier & Provision VM (Cheapest US-First + Fail-Fast Quota)

| Series | GPU (`arch`) | vCPU / RAM (pick by `estimated_host_ram_gib`) | VRAM Limit | Typical Models & Relative ETA | US Spot / On-Demand | Disk Type |
|---|---|---|---|---|---|---|
| **G2** | `1× L4 24 GB` (`sm_89`) | `-8` (`32G`), `-12` (`48G`), `-16` (`64G`), `-32` (`128G`) | `<= 21.5 GiB` | Dense `<= ~33B`, MoE `<= ~140B` (`1×` speed, ~1–12 hr) | `~$0.47–$1.04` / `~$0.85–$1.73/hr` | `pd-balanced` |
| **G4** | `1× RTX PRO 6000 96 GB` (`sm_120`) | `g4-standard-48` (`180 GiB`; `96–384` for `2–8×`) | `<= 88 GiB` *(2× `calib_bs`)* | Dense `70B+`, giant MoE (`~2–3×` faster; often ties G2 total `$`) | `~$1.85` / `~$4.50/hr` *(~59% Spot off)* | `hyperdisk-balanced` |

Boot disk: `DISK_GB = ceil(1.15 * (Orig_GB + Scratch_GB + Sum_Outputs_GB + 45))` (without local `fitq`, budget `>= 2.5× Orig_GB + 100` GB, e.g. `450–600 GB` for 70B). **Spot auto-resume caveat:** Spot preemption with `DELETE` only preserves progress if GCS or Drive `rclone` syncs `~/work`; without a cloud remote (e.g. HF-only overnight), warn user or use `PROV_MODEL=STANDARD` (On-Demand, which also supports `--max-run-duration` + `DELETE`). *(macOS: `CLOUDSDK_PYTHON=<venv>/bin/python`; Cloud Shell has `gcloud` preinstalled.)*
```bash
# Prioritize cheapest US Tier-1 regions first, then remaining live zones for MACHINE_TYPE:
LIVE=$(gcloud compute machine-types list --project="$GCP_PROJECT" --filter="name=$MACHINE_TYPE" --format="value(zone)")
mapfile -t ZONES < <(printf '%s\n' "$LIVE" | awk '/^us-(east4|central1|east1|west1|west4)-/{print "0 "$0; next} NF{print "1 "$0}' | sort | cut -d' ' -f2)
[ "${#ZONES[@]}" -gt 0 ] || { echo "No zones found for $MACHINE_TYPE"; exit 1; }
[[ "$MACHINE_TYPE" == g4-* ]] && DISK_TYPE="hyperdisk-balanced" || DISK_TYPE="${DISK_TYPE:-pd-balanced}"
PROV_MODEL="${PROV_MODEL:-SPOT}"; SPOT_RETRIES="${SPOT_RETRIES:-6}"; MAX_DUR="${MAX_DUR:-12h}"; CREATED_ZONE=""
cat <<EOF > /tmp/preempt_flush.sh
#!/bin/bash
for d in /home/*/work; do
  [ -d "\$d" ] || continue
  [ -n "${GCS_WORK:-}" ] && gcloud storage rsync -r "\$d" "${GCS_WORK:-}" || true
  u=\$(dirname "\$d")
  command -v rclone >/dev/null 2>&1 && [ -f "\$u/.config/rclone/rclone.conf" ] && rclone copy "\$d" gdrive:FITQ2/preempt_work --config "\$u/.config/rclone/rclone.conf" --transfers 8 --fast-list || true
done
EOF
for ((ROUND=1; ROUND<=SPOT_RETRIES && !${#CREATED_ZONE}; ROUND++)); do
  for ZONE in "${ZONES[@]}"; do
    ERR=$(gcloud compute instances create "$VM_NAME" --project="$GCP_PROJECT" --zone="$ZONE" \
      --machine-type="$MACHINE_TYPE" --provisioning-model="$PROV_MODEL" --instance-termination-action=DELETE --max-run-duration="$MAX_DUR" \
      --maintenance-policy=TERMINATE --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 --image-project=deeplearning-platform-release \
      --boot-disk-size="${DISK_GB}GB" --boot-disk-type="$DISK_TYPE" --labels="purpose=fitq2-quant,owner=factory,pricing=${PROV_MODEL,,}" \
      --scopes=cloud-platform --metadata=install-nvidia-driver=True --metadata-from-file=shutdown-script=/tmp/preempt_flush.sh 2>&1) && { CREATED_ZONE="$ZONE"; break; }
    echo "$ERR" | grep -q "QUOTA_EXCEEDED" && { echo "BLOCK: $ERR"; exit 1; }
  done
  [ -z "$CREATED_ZONE" ] && [ "$ROUND" -lt "$SPOT_RETRIES" ] && sleep 60
done
test -n "$CREATED_ZONE" || { echo "Failed to claim $MACHINE_TYPE ($PROV_MODEL)"; exit 1; }
```

## Step 3 — Remote Bootstrap, Secure Token & Flat Runner Script
- **Wait for SSH + NVIDIA driver:** After VM create, wait until `gcloud compute ssh ... --command="true"` succeeds; on the VM wait for `nvidia-smi` before running CUDA commands.
- **Secure `HF_TOKEN` handoff (never `--metadata`, never echo):** Pipe over SSH stdin: `read -rsp "HF_TOKEN: " T && echo && printf '%s' "$T" | gcloud compute ssh "$VM_NAME" --project="$GCP_PROJECT" --zone="$CREATED_ZONE" --command="umask 077 && cat > ~/.hf_token" && unset T`.
- **Avoid nested SSH quoting bugs:** For overnight runs, write a flat `/tmp/run_fitq.sh` locally (or in Cloud Shell), `gcloud compute scp` it to the VM, run `mkdir -p ~/out ~/work` **before** `tmux`, and enforce `df -BG /` >= `estimated_scratch_disk_gb + disk_gb` plus **preflight HF write-access check** (`hf repo create "$HF_DEST_REPO" --type model --private --exist-ok`) **before** starting `fitq convert`. Tell the user **not** to close Cloud Shell until `tmux` confirms started. *(First-time GCP projects: enable `compute.googleapis.com` and check G2/G4 GPU quota.)*
```bash
set -euo pipefail
sudo loginctl enable-linger "$USER"
sudo systemctl stop unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer || true
for _ in $(seq 1 36); do nvidia-smi >/dev/null 2>&1 && break; sleep 5; done
nvidia-smi && free -h && df -h / /dev/shm
git clone https://github.com/Morrowmake/fitq.git ~/fitq && cd ~/fitq
find ~/fitq -name '._*' -delete   # strip macOS tar AppleDouble files if any overlay unpacked
python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip
pip install -U "transformers>=5.27.0,<6" "datasets>=5.2.0" "huggingface_hub>=0.34" && pip install -e ".[cuda]"
fitq probe --json
# If resuming after Spot reclaim: gcloud storage rsync -r "$GCS_WORK" ~/work/"$OUT_NAME"  (or rclone copy)
```

## Step 4 — Execute in `tmux` & Silent Watchdog
- Pass `--vision fq6`, `--drafter fq6`, `--table exact|int8|fq4` explicitly when present; omit `--calib` for All-Rounder; add `--heal` only when chosen/required (`[YELLOW]`/small/looped); add `FITQ_SEG_GRAD_WINDOW=1` + temporary `hout_plan.py` patch ([FITQ2_COLAB_SOP.md](FITQ2_COLAB_SOP.md#step-3--colab-traps--temporary-patches)) only on hybrid-GDN L4 OOMs.
```bash
mkdir -p ~/out ~/work
tmux new -d -s fitq "source ~/fitq/.venv/bin/activate && if [ -f ~/.hf_token ]; then export HF_TOKEN=\$(cat ~/.hf_token); fi && \
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
  fitq convert '$HF_REPO' ~/out/'$OUT_NAME' --size '${SIZE_GIB}GiB' --work ~/work/'$OUT_NAME' ${EXTRA_FLAGS:-} --gpus auto -y \
  2>&1 | tee ~/out/'$OUT_NAME'.log"
```
- **Multi-bucket reuse:** `--keep-work` on Bucket #1 → `rm -rf ~/work/$OUT_NAME/layers` → `--calib "$WORK/calib" --hout "$WORK/hout" --sensitivity "$WORK/sensitivity"` on Bucket #2+.
- **Auto-watchdog** (healthy = session alive, GPU `>= 85%`, VRAM `< 90%`, swap `< 1 GiB`, disk `< 85%`; stall = `< 5%` for `> 5 min`; pre-bed peek: `sleep 3 && tail -n 30 ~/out/"$OUT_NAME".log`):
  ```bash
  tmux has-session -t fitq && nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader && free -m | awk '/Swap:/{print "swap_mb="$3}' && df -h / | awk 'NR==2{print "disk="$5}'
  ```

## Step 5 — Ship Gates & Isolated External Drafter
```bash
fitq verify ~/out/"$OUT_NAME"
fitq eval "$HF_REPO" ~/out/"$OUT_NAME" --gpus auto --out ~/out/"$OUT_NAME"/eval_report.json
```

| `eval_report.json` Key | `[PASS]` (`[GREEN]`) | `[PASS]` (`[YELLOW]`) | Exceed Action |
|---|---|---|---|
| `in_sample_warning` (top-level) | `false` | `false` | `true` → **`[BLOCK]`** (calibration leak) |
| `metrics.kl_mean` (nats/tok) | `<= 0.05` (`<= 0.07` looped/GDN) | `<= 0.12` (`<= 0.16` small/looped) | `> 0.18` → `--heal` or bump tier |
| `metrics.hc_flip_rate` (**0–1 fraction**) | `<= 0.0015` (`0.15%`) | `<= 0.0035` (`0.35%`) | `> 0.0050` (`0.50%`) → **HOLD** (`HOLD_` prefix) |
| `metrics.rel_delta_ppl_pct` (**already `%`**) | `<= 2.5` (`+2.5%`) | `<= 5.0` (`+5.0%`) | `> 8.0` (`+8.0%`) → **HOLD** (`HOLD_` prefix) |

- **External drafter:** Hand off/save the verified main checkpoint **first**, then run `fitq drafter "$DRAFTER_HF_REPO" ~/out/"$OUT_NAME" ~/out/"$OUT_NAME"-drafter-plain8 && fitq verify ~/out/"$OUT_NAME"-drafter-plain8` in an isolated `try/except/finally` + HF cache cleanup block.

## Step 6 — Handover & Post-Job VM Lifecycle Audit
```bash
# Attended default — direct download to PC (re-run `fitq verify` locally if installed, else verify SHA-256 on VM):
gcloud compute scp --recurse "$VM_NAME:~/out/$OUT_NAME" "./$OUT_NAME" --project="$GCP_PROJECT" --zone="$CREATED_ZONE"
# Unattended/overnight (inside VM `tmux` before self-delete; on failure upload log first, then `rm -f ~/.hf_token`; if checkpoint upload fails, run `sudo poweroff` to stop GPU billing while preserving disk!):
#   HF Hub (free download, Read+Write token; pass `"$OUT_NAME"` or `"HOLD_${OUT_NAME}"` as 3rd arg so HOLD_ isn't dropped):
#     hf upload "$HF_DEST_REPO" ~/out/"$OUT_NAME" "$OUT_NAME" --repo-type model --private
#   GCS (free in-region, ~$0.08-0.12/GB egress to PC): gcloud storage cp -r ~/out/"$OUT_NAME" "gs://<BUCKET>/$OUT_NAME"
#   Drive (free download): rclone copy ~/out/"$OUT_NAME" "$DRIVE_PREFIX/$OUT_NAME" --transfers 8 --fast-list
# Default: delete VM immediately (in-VM self-delete needs Compute Engine SA delete perm; `--max-run-duration` is backstop):
gcloud compute instances delete "$VM_NAME" --project="$GCP_PROJECT" --zone="$CREATED_ZONE" --quiet
gcloud compute instances list --project="$GCP_PROJECT" --filter="labels.purpose=fitq2-quant"
gcloud compute disks list --project="$GCP_PROJECT" --filter="-users:*"
```

## Step 7 — Error-Signature Triage

| Exact Symptom / Error | Root Cause | Action |
|---|---|---|
| `ZONE_RESOURCE_POOL_EXHAUSTED` / `QUOTA_EXCEEDED` | Spot stockout or GPU quota | Fail fast on `QUOTA_EXCEEDED` (request GPU quota); on stockout auto-retry `SPOT_RETRIES` rounds, then follow Intake policy. |
| Spot preemption (VM deleted) | 30s Spot reclaim | Claim next cheapest Spot zone, pull synced `~/work` from GCS/Drive, resume via `pipeline_state.json`. |
| `tmux` vanishes / idle GPU | `unattended-upgrades` restarted slice | `loginctl enable-linger` + stop `unattended-upgrades` / `apt-daily*.timer`, relaunch. |
| `estimated_gpu_vram_gib > 21.5` | Layer FP64 Hessian > 24 GB L4 | Switch from G2 to **G4** (`g4-standard-48`, `<= 88 GiB` VRAM) or multi-GPU G4. |
| `UnicodeDecodeError: byte 0xa3` | macOS `tar` emitted `._*.py` | Repack with `COPYFILE_DISABLE=1 tar --no-xattrs`; `find ~/fitq -name '._*' -delete`. |
| `CUDA out of memory` in `hout` bwd | Hybrid-GDN PyTorch fallback | Apply `FITQ_SEG_GRAD_WINDOW=1` patch (`hout_plan.py`) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. |
| `ENOSPC` / Disk `> 90%` | Under-sized disk or `$WORK/layers` | Remove `$WORK/layers` after Bucket #1 or resize disk online. |
| `401` / `403` / `GatedRepoError` | Missing/read-only HF token | Pipe Read+Write `HF_TOKEN` into `0600 ~/.hf_token` and verify with `hf repo create --exist-ok`. |
| `in_sample_warning: true` or `HOLD` | Leak or aggressive bucket | Quarantine under `HOLD_<OUT_NAME>`; add `--heal`, bump tier, or reduce KV (`131K -> 64K/32K`). |

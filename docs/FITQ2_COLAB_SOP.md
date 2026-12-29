# FITQ 2.0 Agent SOP — Google Colab GPU (A100 / L4)

Agent-first runbook for **FITQ 2.0** on Google Colab GPUs (**A100 `40/80 GB`** or **L4 `24 GB`**) with Drive persistence. Shares sizing, `[GREEN]`/`[YELLOW]`/`[AMBER!]`/`[RED!]` quality floors, and `eval_report.json` gates with [FITQ2_GCP_SOP.md](FITQ2_GCP_SOP.md) (see also [CONVERTING.md](CONVERTING.md)).

## Agent Contract & Zero-Interruption Loop
- **Progressive-disclosure intake (ask once, never a 12-item tax form; keep Turn 1 jargon-free and translate to CLI flags internally):**
  1. **Model link (first):** User pastes HF link/ID. Run `fitq plan --json` locally if `fitq` is available (else estimate and verify in Step 2): if gated/private (`401`/`GatedRepoError`), ask for `HF_TOKEN` (never paste in chat — see Step 1); if source weights aren't full-precision **BF16** (e.g. FP8/FP4 or GGUF/AWQ/GPTQ), warn plainly that BF16 avoids double-compression loss (and GGUF/AWQ/GPTQ cannot convert).
  2. **Show ONE compact recommended preset card + ask only 3–4 essentials (avoid raw flag/error names in Turn 1):**
     - Preset card includes: target file size & plain-English memory/context (e.g. `32K ≈ ~50 pages`, `64K ≈ ~100 pages`), **rough ETA** (L4 ~1–6 hr for 4B–14B, A100 ~2–3× faster), **Google Drive free space needed** (`>= 1.5×` output size), **auto-disconnect Colab when done** (saves compute units — note Terminal runs need the short Step 4 notebook watcher cell), and **silent-unless-error/done** reporting.
     - **3–4 essential asks:** (a) Target laptop/RAM (if not stated), (b) **Browser-only vs. CLI:** ask whether the user is using **Colab in the browser *(default)*** or has `colab` CLI attached (*never* assume the agent's own local `command -v colab` means the user's browser tab is connected! In browser-only mode, explain where **`>_ Terminal`** is — bottom-left of Colab — and hand over 1 numbered copy-paste pack), (c) **Runtime & Drive (`[HUMAN BROWSER STEP]`):** suggest requesting **A100** (`40/80 GB`) or **L4 (`24 GB`)** (note Colab may assign **L4** if A100 is full — Step 2 auto-gates VRAM), add `HF_TOKEN` in left-sidebar **Secrets** with **Notebook access toggled ON**, and mount Drive in Step 1, (d) **Green light** (and any `[AMBER!]` choice).
     - **Optional *"Customize defaults?"* footer (1 line):** General all-rounder *(default)* vs. tailored to your own chats/code ([SKILL.md](../SKILL.md)); best accuracy *(default)* vs. faster run; extra accuracy polish (`+0 B`, adds ~15–30 min, default on for tighter fits); 1–2 min speed test first; full accuracy test vs. quick integrity check; keep GPU idle instead of auto-disconnect.
- **Quiet when healthy / auto-failure check:** After Drive is mounted and intake is approved, run Steps 2–4 autonomously (or hand the copy-paste pack to a browser-only user). Report **only** on error or final verified/`HOLD_` receipt (plus milestones if requested). `run_job.py` auto-classifies errors (`error_signature`) and sets `needs_human: true` on failure/`HOLD_`.
- **Hard invariants:** Clone into `/content/fitq_repo` (**never** `/content/fitq` with `cwd=/content`); keep `--work`/caches/logs under `/content/` (**never** FUSE Drive); **never** use bare `subprocess.run(..., check=True)` in a notebook cell; assert `estimated_gpu_vram_gib` fits allocated GPU (`<= 21.5 GiB` L4, `<= total_gib - 2.5` A100) AND Drive free space `>= 1.5×` output size before converting; quarantine regressed runs under `HOLD_<OUT_NAME>`.

## Step 1 — `[HUMAN BROWSER STEP]` Mount Drive & Bridge `HF_TOKEN` Safely
In Colab's left sidebar, open **Secrets (key icon)**, add `HF_TOKEN` (if gated), and **toggle Notebook access ON**. Then run once in a regular notebook cell (bridges `HF_TOKEN` into `/content/.hf_env` with `chmod 600` for Colab Terminal, since Secrets aren't auto-exported to Terminal):
```python
import os, shlex
from google.colab import drive
drive.mount("/content/drive")
try:
    from google.colab import userdata
    tok = userdata.get("HF_TOKEN")
    if tok:
        fd = os.open("/content/.hf_env", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f: f.write(f"export HF_TOKEN={shlex.quote(tok)}\n")
        print("OK: HF_TOKEN bridged to /content/.hf_env (0600)")
    else:
        print("Note: HF_TOKEN secret empty (fine for public models)")
except Exception as exc:
    print(f"Note: HF_TOKEN secret not bridged ({exc}); for gated models toggle Notebook access ON")
```

## Step 2 — Bootstrap, VRAM & Drive-Space Gate (`>_ Terminal`, bottom-left of Colab)
*(Always run via `/content/setup.sh` so `set -euo pipefail` never closes the interactive `>_ Terminal` tab on error. Carry over exact `EXTRA_FLAGS` — e.g. `--vision fq6` on VLMs — into Step 4's `convert_args`.)*
```bash
cat <<'EOF' > /content/setup.sh
#!/usr/bin/env bash
set -euo pipefail
export HF_REPO="<HF_REPO>" SIZE_GIB="<X.X>" EXTRA_FLAGS=""   # fill exact values (e.g. EXTRA_FLAGS="--vision fq6")
[ -f /content/.hf_env ] && source /content/.hf_env
cd /content
[ -d /content/fitq_repo ] || git clone https://github.com/Morrowmake/fitq.git /content/fitq_repo
# Optional overlay: tar -xzf /content/drive/MyDrive/FITQ2/overlays/fitq_overlay.tar.gz -C /content/fitq_repo
find /content/fitq_repo -name '._*' -delete
pip install -U "transformers>=5.27.0,<6" "datasets>=5.2.0"   # before editable install for Transformers 5.x families
pip install -e "/content/fitq_repo[cuda]"

python3 - <<'PY'
import importlib, sys
for k in [k for k in sys.modules if k == "fitq" or k.startswith("fitq.")]: del sys.modules[k]
importlib.invalidate_caches()
import fitq, fitq.convert  # noqa: F401
assert fitq.__file__ and fitq.__file__.startswith("/content/fitq_repo/fitq/"), f"Shadowed: {fitq.__file__}"
print("OK fitq.__file__ =", fitq.__file__)
PY

nvidia-smi && free -h && df -h /content /dev/shm /content/drive/MyDrive && fitq probe --json
# Pass EXACT convert flags (--embedding int8 counts INSIDE --size; --head fq6 is convert-only):
fitq plan "$HF_REPO" --size "${SIZE_GIB}GiB" $EXTRA_FLAGS --gpus auto --json > /content/plan_check.json
python3 - <<'PY'
import json, shutil, torch
s = json.load(open("/content/plan_check.json"))["summary"]; cr = s["conversion_resources"]
gpu_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
vram_cap = 21.5 if gpu_gib < 26 else gpu_gib - 2.5
drive_free_gb = shutil.disk_usage("/content/drive/MyDrive").free / 1e9
need_drive_gb = round(float(s["disk_gb"]) * 1.5, 1)
print(f"gpu={torch.cuda.get_device_name(0)} ({gpu_gib:.1f}GiB, cap={vram_cap:.1f}GiB) | bpw={s['predicted_bpw']} (final={s.get('final_bpw')})")
print(f"est_vram={cr['estimated_gpu_vram_gib']}GiB | ram={cr['estimated_host_ram_gib']}GiB | out={s['disk_gb']}GB | drive_free={drive_free_gb:.1f}GB (need>={need_drive_gb}GB)")
assert cr["estimated_gpu_vram_gib"] <= vram_cap, f"BLOCK: exceeds allocated GPU VRAM gate ({vram_cap:.1f} GiB)"
assert drive_free_gb >= need_drive_gb, f"BLOCK: Drive free ({drive_free_gb:.1f} GB) < 1.5x output ({need_drive_gb} GB)"
print("GATE PASS — check predicted_bpw against FITQ2_GCP_SOP.md Step 1.4 ([YELLOW] -> add --heal; [AMBER!]/[RED!] -> stop & confirm)")
PY
EOF
bash /content/setup.sh
```

## Step 3 — Colab Traps & Temporary Patches
- **macOS `tar` AppleDouble (`UnicodeDecodeError: byte 0xa3`):** `registry.py:discover_family_code_paths` skips `_`-prefixed files, not `._*`. Package on macOS with `COPYFILE_DISABLE=1 tar --no-xattrs -czf fitq_overlay.tar.gz <paths...>` and assert 0 `._*` / `pax_headers` before upload.
- **Hybrid-GDN `hout` backward OOM (temporary local patch):** When `linear_num_key_heads != linear_num_value_heads`, `gdn_fast.py` falls back to PyTorch and can exceed `22 GiB` on L4. Add right after `m = max(1, int(n_layers_seg))` in `fitq/convert/hout_plan.py:_seg_grad_window` (keeps `hout.py` `code_sha256` intact):
  ```python
  m = max(1, int(n_layers_seg))
  env_win = os.environ.get("FITQ_SEG_GRAD_WINDOW", "").strip()
  if env_win:
      return max(1, min(m, int(env_win)))
  ```
  Run with `FITQ_SEG_GRAD_WINDOW=1` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Tier 4 plugins:** Pass local CPU checks before uploading (`0` unknown tensors, FP64 `< 1e-11`, planted-fault RED, contract/hygiene `pytest`, `check_spec_20.py`; see [CONTRIBUTING.md](../CONTRIBUTING.md)).

## Step 4 — Detached Live-Logging Runner (`/content/run_job.py`)
Write `/content/run_job.py` in `>_ Terminal` (`cat <<'EOF' > /content/run_job.py ... EOF`; never on FUSE Drive). Mirrors logs/status live and syncs checkpoints on completion; mid-run `--work` stays on `/content/work` (multi-bucket reuse: [FITQ2_GCP_SOP.md](FITQ2_GCP_SOP.md#step-4--execute-in-tmux--silent-watchdog)).
```python
import json, os, shutil, subprocess, time
from pathlib import Path

DRIVE_ROOT = Path("/content/drive/MyDrive/FITQ2")
WORK_ROOT, OUT_ROOT, LOG_DIR = Path("/content/work"), Path("/content/out"), Path("/content/logs")
STATUS_PATH, MAIN_LOG = Path("/content/rollout_status.json"), Path("/content/rollout.log")
for d in (WORK_ROOT, OUT_ROOT, LOG_DIR): d.mkdir(parents=True, exist_ok=True)

UNASSIGN_ON_DONE = True   # Default True to save Colab compute units (Terminal runs also need the Watcher cell below)
JOBS = [{
    "hf_repo": "<HF_REPO>", "out_name": "<OUT_NAME>",
    "convert_args": ["--size", "<X.X>GiB", "--gpus", "auto", "-y"],  # match exact Step 2 flags (e.g. --vision fq6, --heal)
    "run_eval": True, "drafter_repo": None,
    "max_kl_mean": 0.18, "max_hc_flip_rate": 0.005, "max_rel_delta_ppl_pct": 8.0,  # hc=0-1 fraction; dppl=%
}]
ENV = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
ERR_SIGS = ("CUDA out of memory", "UnicodeDecodeError", "No module named 'fitq.convert'", "ENOSPC", "No space left on device", "GatedRepoError", "401 Client Error")

def run_logged(cmd: list[str], log_path: Path) -> int:
    print(f"$ {' '.join(cmd)}", flush=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=ENV)
        assert p.stdout is not None
        for line in p.stdout: lf.write(line); lf.flush(); print(line, end="", flush=True)
        return p.wait()

def mirror(state: dict) -> None:
    tmp = STATUS_PATH.with_suffix(".tmp"); tmp.write_text(json.dumps(state, indent=2), encoding="utf-8"); os.replace(tmp, STATUS_PATH)
    try:
        dst = DRIVE_ROOT / "logs"; dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(STATUS_PATH, dst / "rollout_status.json")
        if MAIN_LOG.is_file(): shutil.copy2(MAIN_LOG, dst / "rollout.log")
    except OSError as exc: print(f"[warn] Drive mirror skipped: {exc}", flush=True)

def sync_dir(src: Path, dst: Path) -> bool:
    try:
        for f in src.rglob("*"):
            if f.is_file(): t = dst / f.relative_to(src); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t)
        return True
    except OSError as exc:
        print(f"[error] Drive sync failed (check Drive free space): {exc}", flush=True); return False

def detect_err(log_path: Path) -> str | None:
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:] if log_path.is_file() else ""
    return next((s for s in ERR_SIGS if s in tail), None)

def eval_ok(path: Path, max_hc: float, max_dppl: float, max_kl: float | None = None) -> tuple[bool, str]:
    try:
        r = json.loads(path.read_text(encoding="utf-8"))
        if r.get("in_sample_warning"): return False, "in_sample_warning=true"
        m = r["metrics"]; kl, hc, dppl = float(m["kl_mean"]), float(m["hc_flip_rate"]), float(m["rel_delta_ppl_pct"])
    except Exception as exc:
        return False, f"eval_parse_error: {exc}"
    s = f"kl_mean={kl:.4f}, hc_flip_rate={hc:.4f}, rel_delta_ppl_pct={dppl:.2f}%"
    if max_kl is not None and kl > max_kl: return False, f"kl_mean>{max_kl} ({s})"
    if hc > max_hc: return False, f"hc_flip_rate>{max_hc} ({s})"
    if dppl > max_dppl: return False, f"rel_delta_ppl_pct>{max_dppl}% ({s})"
    return True, s

def main() -> None:
    state: dict = {"started_at": time.time(), "needs_human": False, "jobs": {}}
    try:
        for job in JOBS:
            name = job["out_name"]
            if (DRIVE_ROOT / "checkpoints" / name / "fitq_manifest.json").is_file():
                state["jobs"][name] = {"status": "skipped_already_on_drive"}; mirror(state); continue
            out_dir, work_dir, log_path = OUT_ROOT / name, WORK_ROOT / name, LOG_DIR / f"{name}.log"
            eval_json = out_dir / "eval_report.json"
            state["jobs"][name] = {"status": "converting"}; mirror(state)
            rc = run_logged(["fitq", "convert", job["hf_repo"], str(out_dir), "--work", str(work_dir), *job["convert_args"]], log_path)
            if rc != 0:
                state["needs_human"] = True; state["jobs"][name] = {"status": "convert_failed", "rc": rc, "error_signature": detect_err(log_path)}; mirror(state); continue
            if run_logged(["fitq", "verify", str(out_dir)], log_path) != 0:
                state["needs_human"] = True; state["jobs"][name] = {"status": "verify_failed", "error_signature": detect_err(log_path)}; mirror(state); continue
            if job.get("run_eval", True):
                rc = run_logged(["fitq", "eval", job["hf_repo"], str(out_dir), "--gpus", "auto", "--out", str(eval_json)], log_path)
                passed, detail = (False, f"eval_rc={rc}") if rc != 0 else eval_ok(eval_json, job["max_hc_flip_rate"], job["max_rel_delta_ppl_pct"], job.get("max_kl_mean"))
            else:
                passed, detail = True, "verify_only"
            drive_name = name if passed else f"HOLD_{name}"
            synced = sync_dir(out_dir, DRIVE_ROOT / "checkpoints" / drive_name)
            if not passed or not synced: state["needs_human"] = True
            state["jobs"][name] = {"status": ("done" if passed else "hold") if synced else "drive_sync_failed", "detail": detail, "drive_dir": drive_name}; mirror(state)
            if passed and synced and job.get("drafter_repo"):
                dft = OUT_ROOT / f"{name}-drafter-plain8"
                try:
                    ok = run_logged(["fitq", "drafter", job["drafter_repo"], str(out_dir), str(dft)], log_path) == 0 and run_logged(["fitq", "verify", str(dft)], log_path) == 0
                    if ok: sync_dir(dft, DRIVE_ROOT / "checkpoints" / dft.name)
                    state["jobs"][name]["drafter"] = "done" if ok else "failed_isolated"
                except Exception as exc: state["jobs"][name]["drafter"] = f"error_isolated: {exc}"
                finally: shutil.rmtree(Path.home() / ".cache" / "huggingface" / "hub", ignore_errors=True); mirror(state)
            shutil.rmtree(work_dir, ignore_errors=True)
    except Exception as exc:
        state["needs_human"] = True; state["fatal_error"] = str(exc)
    finally:
        state["finished_at"] = time.time(); mirror(state)
    if UNASSIGN_ON_DONE and not state["needs_human"]:
        try: from google.colab import runtime; runtime.unassign()
        except Exception as exc: print(f"[warn] runtime.unassign skipped in Terminal (run Watcher cell): {exc}", flush=True)

if __name__ == "__main__": main()
```
Launch detached from **`>_ Terminal`** & monitor anytime (`tail -n 30 /content/rollout.log` or `MyDrive/FITQ2/logs/rollout.log`):
```bash
[ -f /content/.hf_env ] && source /content/.hf_env
nohup env PYTHONUNBUFFERED=1 python3 -u /content/run_job.py > /content/rollout.log 2>&1 < /dev/null &
echo $! > /content/rollout.pid && sleep 2
ps aux | grep -E "run_job|fitq" | grep -v grep; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; tail -n 20 /content/rollout.log
```
**Auto-disconnect Watcher (run in a regular Notebook cell when `UNASSIGN_ON_DONE=True` — keep the browser tab awake for it to fire; checks PID alive and only disconnects on clean finish, keeping runtime alive on `needs_human=True`):**
```python
import json, os, time
from pathlib import Path
from google.colab import runtime

p, pid_f = Path("/content/rollout_status.json"), Path("/content/rollout.pid")
while True:
    if p.is_file():
        st = json.loads(p.read_text())
        if st.get("finished_at"):
            if st.get("needs_human"): print("Keeping runtime alive (needs_human=True):", st)
            else: runtime.unassign()
            break
    if pid_f.is_file():
        try: os.kill(int(pid_f.read_text().strip()), 0)
        except OSError: print("Runner PID exited unexpectedly — keeping runtime alive."); break
    time.sleep(60)
```

## Step 5 — Colab-Specific Error Triage *(shared errors: [FITQ2_GCP_SOP.md](FITQ2_GCP_SOP.md#step-7--error-signature-triage))*

| Exact Symptom / Error | Root Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'fitq.convert'` | Cloned into `/content/fitq` (`cwd=/content`) | Clone into `/content/fitq_repo`, flush `sys.modules["fitq*"]`, `importlib.invalidate_caches()`, assert `fitq.__file__`. |
| `pip` conflict on `transformers` / `datasets` | Colab resolver clash | Pre-install `"transformers>=5.27.0,<6" "datasets>=5.2.0"` before `pip install -e "/content/fitq_repo[cuda]"`. |
| `KeyError: 'estimated_peak_vram_gb'` or `bpw` drop | Top-level `plan` read or `--embedding int8` | Read `plan["summary"]["conversion_resources"]["estimated_gpu_vram_gib"]`; pass exact convert flags to `fitq plan`. |
| Cell hung / zero output | `subprocess.run(..., check=True)` hides output | Use detached `nohup` `Popen(..., stdout=PIPE, stderr=STDOUT, bufsize=1)` runner (Step 4). |
| `colab drivemount` hangs / `[?]` session | `google-colab-cli` TTY/browser limit | Mount Drive in browser notebook (Step 1); run detached script in Colab Terminal. |
| `drive_sync_failed` / `ENOSPC` on Drive | Google Drive quota full | Free space on Drive (`df -h /content/drive/MyDrive`), then copy `/content/out/<OUT_NAME>` manually before disconnecting. |
| External `fitq drafter` error / disk full | Unisolated exception or HF cache | Sync main checkpoint first; isolate `fitq drafter` in `try/except/finally` + cache cleanup. |

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Real end-to-end mid-layer SIGINT crash-resume fault test (CPU + GPU) for FITQ 2.0-dev conversion.

Proves:
  1. Clean baseline multi-layer ``2.0-dev`` conversion completes and passes ``fitq verify``.
  2. Real OS ``SIGINT`` injected mid-layer 1 (after layer 0 commits) exits non-zero, preserves the
     partial work directory intact (``state.json`` with ``next >= 1``, ``layers/L000.pt``), publishes
     no corrupt ``model.fitq``, and leaks zero ``/dev/shm/fitq-streams-*`` directories.
  3. Planted-fault RED controls: mutating ``--bpw`` or ``--seed`` on the partial work directory is
     refused loudly with non-zero exit code on signature mismatch.
  4. Re-running the exact same command resumes from layer 1 to completion, passes ``fitq verify``,
     and produces **bit-exact identical ``weights_sha256``** (and identical ``model.fitq`` bytes) to
     the clean uninterrupted baseline!
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from fitq.format.container import read as fitq_read
from fitq.verify import verify_target


def _make_tiny_multilayer_qwen3(
    root: Path,
    *,
    n_layers: int = 3,
    hidden: int = 64,
    inter: int = 128,
    vocab: int = 256,
    seed: int = 17,
) -> Path:
    """Create a real 3-layer sharded Qwen3 BF16 HF checkpoint suitable for fast CPU & GPU 2.0-dev conversion."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    mdir = root / "tiny_qwen3_3l"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
    )
    cfg.save_pretrained(mdir)

    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            if v.ndim == 1 and ("norm" in k.lower()):
                sd[k] = torch.ones(v.shape, dtype=torch.bfloat16).contiguous()
            elif "bias" in k.lower():
                sd[k] = torch.zeros(v.shape, dtype=torch.bfloat16).contiguous()
            else:
                sd[k] = (torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
        else:
            sd[k] = torch.zeros(v.shape, dtype=v.dtype).contiguous()

    # Save across multiple shards to exercise sharded lazy Checkpoint I/O end-to-end as well
    shards: list[dict[str, torch.Tensor]] = [{} for _ in range(n_layers)]
    for idx, k in enumerate(sorted(sd)):
        shards[idx % n_layers][k] = sd[k]
    wmap: dict[str, str] = {}
    for si, part in enumerate(shards):
        fname = f"model-{si + 1:05d}-of-{n_layers:05d}.safetensors"
        save_file(part, str(mdir / fname))
        for k in part:
            wmap[k] = fname
    (mdir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(t.numel() * t.element_size() for t in sd.values())},
                    "weight_map": wmap}),
        encoding="utf-8",
    )
    (mdir / "tokenizer.json").write_text(json.dumps({"version": "1.0", "vocab_size": vocab}), encoding="utf-8")
    (mdir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>"}), encoding="utf-8")
    return mdir


def _make_prebuilt_calib(root: Path, *, rows: int = 4, seq_len: int = 32, vocab: int = 256, seed: int = 123) -> Path:
    cdir = root / "calib"
    cdir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, vocab - 4, (rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, cdir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (cdir / "manifest.json").write_text(
        json.dumps({
            "format": "fitq-calib-ingest/1",
            "text_id": f"crash_resume_{sha[:12]}",
            "rows": rows,
            "base_rows": rows,
            "seq_len": seq_len,
            "files": {"tokens.pt": {"rows": rows, "seq_len": seq_len, "ids_sha256": sha}},
        }, indent=2),
        encoding="utf-8",
    )
    return cdir


def _write_sigint_injector(hook_dir: Path) -> None:
    """Install a test-only ``sitecustomize.py`` that fires a real OS SIGINT to the process group mid-layer 1."""
    hook_dir.mkdir(parents=True, exist_ok=True)
    (hook_dir / "sitecustomize.py").write_text(
        """from __future__ import annotations
import json
import os
import signal
import sys
from pathlib import Path

_target = os.environ.get("FITQ_TEST_SIGINT_ON_LAYER", "").strip()
_marker = os.environ.get("FITQ_TEST_SIGINT_MARKER", "").strip()
_work = os.environ.get("FITQ_TEST_SIGINT_WORK", "").strip()
_orig = " ".join(getattr(sys, "orig_argv", ()))

if _target and "fitq.convert.driver" in _orig:
    _layer_idx = int(_target)
    _fired = [False]
    from fitq.convert.families.base import FamilyAdapter
    from fitq.convert.families.decoder import DecoderArch

    def _wrap_run_layer(orig_fn):
        def _patched_run_layer(self, layer, l, x, ids=None, **kw):
            if int(l) == _layer_idx and not _fired[0]:
                _fired[0] = True
                if _work:
                    wp = Path(_work)
                    l0 = wp / "layers" / "L000.pt"
                    sp = wp / "state.json"
                    if not l0.is_file():
                        raise RuntimeError(f"expected L000.pt before layer {_layer_idx} SIGINT")
                    st = json.loads(sp.read_text(encoding="utf-8"))
                    if int(st.get("next", 0)) < _layer_idx:
                        raise RuntimeError(f"expected state.next >= {_layer_idx}, got {st.get('next')}")
                if _marker:
                    Path(_marker).write_text(f"sigint_on_layer={_layer_idx}\\n", encoding="utf-8")
                os.killpg(os.getpgrp(), signal.SIGINT)
                raise KeyboardInterrupt("injected mid-layer SIGINT")
            return orig_fn(self, layer, l, x, ids, **kw)
        return _patched_run_layer

    FamilyAdapter.run_layer = _wrap_run_layer(FamilyAdapter.run_layer)
    DecoderArch.run_layer = _wrap_run_layer(DecoderArch.run_layer)
""",
        encoding="utf-8",
    )


def _quantize_cmd(
    model_dir: Path,
    calib_dir: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    device: str,
    bpw: str = "4.0",
    seed: int = 0,
) -> list[str]:
    return [
        sys.executable, "-m", "fitq", "quantize",
        "--model", str(model_dir),
        "--text", str(calib_dir),
        "--bpw", str(bpw),
        "--fast-conversion",
        "--seed", str(seed),
        "--device", device,
        "--threads", "2",
        "--calib-bs", "2",
        "--out", str(out_dir),
        "--work", str(work_dir),
        "--yes",
    ]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_resume_rechecks_completed_outputs_before_work_cleanup(tmp_path: Path):
    """A completed pipeline is resumable even when a published shard later disappears."""
    model = _make_tiny_multilayer_qwen3(tmp_path)
    calib = _make_prebuilt_calib(tmp_path)
    out, other, work = (tmp_path / name for name in ("out", "other", "work"))
    cmd = _quantize_cmd(model, calib, out, work, device="cpu", bpw="8.0")
    cmd += ["--also-out", f"{other}=plain8"]
    initial = subprocess.run([*cmd, "--keep-work"], capture_output=True, text=True)
    assert initial.returncode == 0, initial.stdout + initial.stderr
    state_path = work / "pipeline_state.json"
    digests = [verify_target(folder)["weights_sha256"] for folder in (out, other)]

    for folder, stage in ((other, "verify_also_0"), (out, "verify")):
        assert json.loads(state_path.read_text())["stages"][stage]["state"] == "done"
        shard = folder / "model.safetensors"
        moved = shard.rename(tmp_path / "missing.safetensors")
        failed = subprocess.run(cmd, capture_output=True, text=True)
        assert failed.returncode != 0, failed.stdout + failed.stderr
        stages = json.loads(state_path.read_text())["stages"]
        assert stages[stage]["state"] == "failed"
        assert stages["convert"]["state"] == "done"
        moved.rename(shard)

    retry = subprocess.run(cmd, capture_output=True, text=True)
    assert retry.returncode == 0, retry.stdout + retry.stderr
    assert "stage=convert state=done (skipping)" in retry.stdout
    assert not work.exists()
    assert [verify_target(folder)["weights_sha256"] for folder in (out, other)] == digests


@pytest.mark.parametrize(
    ("device", "bpw", "mutated_bpw"),
    [
        ("cpu", "8.0", "4.0"),
        pytest.param(
            "cuda", "4.0", "3.5",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required"),
        ),
    ],
)
def test_mid_layer_sigint_crash_resume_bit_exact_and_signature_refusal(
    tmp_path: Path, device: str, bpw: str, mutated_bpw: str,
):
    """Real end-to-end 2.0-dev conversion: clean baseline vs mid-layer SIGINT + RED signature controls + exact resume."""
    model_dir = _make_tiny_multilayer_qwen3(tmp_path, n_layers=3)
    calib_dir = _make_prebuilt_calib(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    out_clean = tmp_path / f"out_clean_{device}"
    work_clean = tmp_path / f"work_clean_{device}"
    out_resumed = tmp_path / f"out_resumed_{device}"
    work_resumed = tmp_path / f"work_resumed_{device}"

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = str(repo_root) + (f":{base_env['PYTHONPATH']}" if base_env.get("PYTHONPATH") else "")
    base_env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # 1. Clean uninterrupted baseline conversion -> out_clean/model.fitq
    r_clean = subprocess.run(
        _quantize_cmd(model_dir, calib_dir, out_clean, work_clean, device=device, bpw=bpw, seed=0),
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert r_clean.returncode == 0, f"clean baseline failed:\nSTDOUT:\n{r_clean.stdout}\nSTDERR:\n{r_clean.stderr}"
    assert (out_clean / "fitq_manifest.json").is_file()
    assert (out_clean / "model.safetensors").is_file()
    v_clean = verify_target(out_clean)
    assert v_clean["ok"] is True

    # 2. Second conversion with real OS SIGINT injected mid-layer 1 (after layer 0 is committed)
    hook_dir = tmp_path / f"sigint_hook_{device}"
    _write_sigint_injector(hook_dir)
    marker = tmp_path / f"sigint_fired_{device}.txt"
    crash_env = dict(base_env)
    crash_env["PYTHONPATH"] = f"{hook_dir}:{base_env['PYTHONPATH']}"
    crash_env["FITQ_TEST_SIGINT_ON_LAYER"] = "1"
    crash_env["FITQ_TEST_SIGINT_MARKER"] = str(marker)
    crash_env["FITQ_TEST_SIGINT_WORK"] = str(work_resumed)

    shm_before = set(Path("/dev/shm").glob("fitq-streams-*")) if Path("/dev/shm").is_dir() else set()
    r_crash = subprocess.run(
        _quantize_cmd(model_dir, calib_dir, out_resumed, work_resumed, device=device, bpw=bpw, seed=0),
        env=crash_env,
        start_new_session=True,
        capture_output=True,
        text=True,
    )
    assert r_crash.returncode != 0, f"expected non-zero exit on SIGINT:\nSTDOUT:\n{r_crash.stdout}\nSTDERR:\n{r_crash.stderr}"
    assert marker.is_file(), f"SIGINT injector did not fire on layer 1:\nSTDOUT:\n{r_crash.stdout}\nSTDERR:\n{r_crash.stderr}"

    # Verify partial work dir stays intact, NO corrupt model.fitq is published, and NO /dev/shm streams leaked
    assert (work_resumed / "pipeline_state.json").is_file()
    assert (work_resumed / "state.json").is_file()
    st_partial = json.loads((work_resumed / "state.json").read_text(encoding="utf-8"))
    assert int(st_partial["next"]) == 1, f"expected state.next == 1 after layer 0 commit, got {st_partial}"
    assert (work_resumed / "layers" / "L000.pt").is_file()
    assert not (out_resumed / "fitq_manifest.json").exists(), "interrupted run must never publish a partial/corrupt checkpoint"
    assert not list(out_resumed.glob("*.safetensors")) if out_resumed.exists() else True
    if Path("/dev/shm").is_dir():
        shm_after = set(Path("/dev/shm").glob("fitq-streams-*"))
        assert shm_after.issubset(shm_before), f"SIGINT leaked /dev/shm stream dirs: {shm_after - shm_before}"

    # 3. Planted-fault RED controls: mutating --bpw or --seed on resume MUST refuse loudly on signature mismatch!
    r_bad_bpw = subprocess.run(
        _quantize_cmd(model_dir, calib_dir, out_resumed, work_resumed, device=device, bpw=mutated_bpw, seed=0),
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert r_bad_bpw.returncode != 0, "mutated --bpw on resume MUST fail non-zero!"
    assert "signature mismatch" in (r_bad_bpw.stderr + r_bad_bpw.stdout).lower()
    assert not (out_resumed / "fitq_manifest.json").exists()

    r_bad_seed = subprocess.run(
        _quantize_cmd(model_dir, calib_dir, out_resumed, work_resumed, device=device, bpw=bpw, seed=99),
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert r_bad_seed.returncode != 0, "mutated --seed on resume MUST fail non-zero!"
    assert "signature mismatch" in (r_bad_seed.stderr + r_bad_seed.stdout).lower()
    assert not (out_resumed / "fitq_manifest.json").exists()

    # 4. Re-run the EXACT same command to completion -> must resume from layer 1 & match baseline bit-for-bit!
    r_resume = subprocess.run(
        _quantize_cmd(model_dir, calib_dir, out_resumed, work_resumed, device=device, bpw=bpw, seed=0),
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert r_resume.returncode == 0, f"resumed run failed:\nSTDOUT:\n{r_resume.stdout}\nSTDERR:\n{r_resume.stderr}"
    assert "resuming at layer 1" in r_resume.stdout, f"expected driver resume log:\n{r_resume.stdout}"
    assert (out_resumed / "fitq_manifest.json").is_file()
    assert (out_resumed / "model.safetensors").is_file()

    v_resumed = verify_target(out_resumed)
    assert v_resumed["ok"] is True
    assert v_clean["weights_sha256"] == v_resumed["weights_sha256"], (
        f"verify_target weights_sha256 mismatch: clean={v_clean['weights_sha256']} vs resumed={v_resumed['weights_sha256']}"
    )

    with fitq_read(out_clean) as fc, fitq_read(out_resumed) as fr:
        wsha_clean = fc.header["meta"]["weights_sha256"]
        wsha_resumed = fr.header["meta"]["weights_sha256"]
        assert wsha_clean == wsha_resumed == v_clean["weights_sha256"]
        assert fc.version == fr.version
        assert set(fc.tensors.keys()) == set(fr.tensors.keys())
        assert fc.header["meta"]["tensor_sha256"] == fr.header["meta"]["tensor_sha256"]
    assert _file_sha256(out_clean / "fitq_manifest.json") == _file_sha256(out_resumed / "fitq_manifest.json")
    assert _file_sha256(out_clean / "model.safetensors") == _file_sha256(out_resumed / "model.safetensors")

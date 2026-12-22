# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-GPU ``fitq eval`` sharding unit, wiring, RED-control, and real 2-GPU FITQ 2.0-dev parity tests."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch


def _shard_cost(row_lens: list[int], a: int, b: int, bs: int) -> float:
    total = 0.0
    for r0 in range(a, b, bs):
        r1 = min(b, r0 + bs)
        max_l = max(1, max(int(row_lens[r]) for r in range(r0, r1)))
        total += float(r1 - r0) * float(max_l) * (1.0 + float(max_l) / 8192.0)
    return total


def test_balanced_long_doc_sharding_painter_dp():
    """Painter's partition DP spreads 16K long-context docs evenly across GPUs while keeping batch alignment."""
    from fitq.eval_shards import compute_batch_aligned_ranges

    # 2x 16K long batches followed by 4x 512 short batches across 2 GPUs (bs=2)
    lens_2g = [16384, 16384, 16384, 16384] + [512] * 8
    rngs_2g = compute_batch_aligned_ranges(len(lens_2g), 2, 2, row_lens=lens_2g)
    assert rngs_2g == [(0, 2), (2, 12)]
    dp_max = max(_shard_cost(lens_2g, a, b, 2) for a, b in rngs_2g)
    naive_max = max(_shard_cost(lens_2g, 0, 6, 2), _shard_cost(lens_2g, 6, 12, 2))
    assert dp_max < naive_max * 0.60

    # 3x 16K long docs followed by 3x 512 short docs across 3 GPUs (bs=1) -> 1 long doc per GPU
    lens_3g = [16384, 16384, 16384, 512, 512, 512]
    rngs_3g = compute_batch_aligned_ranges(len(lens_3g), 3, 1, row_lens=lens_3g)
    assert rngs_3g == [(0, 1), (1, 2), (2, 6)]
    costs_3g = [_shard_cost(lens_3g, a, b, 1) for a, b in rngs_3g]
    assert max(costs_3g) / min(costs_3g) < 1.05

    # Interleaved long + short docs across 4 GPUs (bs=2): exact disjoint batch-aligned coverage
    lens_4g = [16384, 16384, 256, 256, 16384, 16384, 256, 256, 16384, 16384, 256, 256, 16384, 16384, 256, 256]
    rngs_4g = compute_batch_aligned_ranges(len(lens_4g), 4, 2, row_lens=lens_4g)
    covered: list[int] = []
    for a, b in rngs_4g:
        assert a % 2 == 0 and b % 2 == 0 and a < b
        covered.extend(range(a, b))
    assert covered == list(range(len(lens_4g)))
    costs_4g = [_shard_cost(lens_4g, a, b, 2) for a, b in rngs_4g]
    assert max(costs_4g) == pytest.approx(min(costs_4g), rel=1e-6)


def test_quantize_eval_multigpu_wiring_and_cvd_safety(tmp_path: Path, monkeypatch):
    """``fitq quantize --eval`` passes ``--gpus auto`` with pinned CUDA_VISIBLE_DEVICES so non-zero-offset
    GPU masks (e.g. CUDA_VISIBLE_DEVICES=2,3,4,5 + --gpus 0,1) never crash or spill onto wrong GPUs."""
    from fitq import eval_shards as fq_shards
    from fitq import quantize as fq_quantize
    from tests.test_fitq2_workflow import _make_stub_hf_model

    # Default worker env uses explicit cuda:0 so torch.device equality matches tensor.device
    assert fq_shards._default_worker_device_and_env("3") == (
        "cuda:0",
        {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "3"},
    )

    mdir = _make_stub_hf_model(tmp_path, vocab=512, hidden=128, inter=256, n_layers=2)
    cdir = tmp_path / "calib"
    cdir.mkdir()
    (cdir / "sample.txt").write_text("hello world " * 400, encoding="utf-8")
    out = tmp_path / "out_q"

    # Case 1: CUDA_VISIBLE_DEVICES=2,3,4,5 with --gpus 0,1 -> selects physical GPUs ["2", "3"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,4,5")
    a_sub = fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "4.0", "--calib", str(cdir),
        "--gpus", "0,1", "--eval", "--dry-run",
    ])
    plan_sub = fq_quantize.build_plan(a_sub)
    assert plan_sub["gpus"] == ["2", "3"]
    ev_sub = next(s for s in plan_sub["stages"] if s["name"] == "eval")
    assert ev_sub["gpus"] == ["2", "3"]
    assert "--gpus" in ev_sub["argv"] and ev_sub["argv"][ev_sub["argv"].index("--gpus") + 1] == "auto"

    # Simulate the exact child environment quantize.main() constructs for stage "eval":
    # CUDA_VISIBLE_DEVICES="2,3" + "--gpus auto" -> parses to ["2", "3"] (NOT out-of-range / NOT GPUs 4,5!)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(plan_sub["gpus"]))
    assert fq_shards.parse_eval_gpus("auto") == ["2", "3"]

    # Case 2: CUDA_VISIBLE_DEVICES=2,3 with --gpus auto -> selects ["2", "3"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    a_auto = fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "4.0", "--calib", str(cdir),
        "--gpus", "auto", "--eval", "--dry-run",
    ])
    plan_auto = fq_quantize.build_plan(a_auto)
    assert plan_auto["gpus"] == ["2", "3"]
    ev_auto = next(s for s in plan_auto["stages"] if s["name"] == "eval")
    assert ev_auto["gpus"] == ["2", "3"]
    assert ev_auto["argv"][ev_auto["argv"].index("--gpus") + 1] == "auto"

    # Case 3: Single GPU (--gpus 0) -> no multi-GPU --gpus flag on eval stage
    a_one = fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "4.0", "--calib", str(cdir),
        "--gpus", "0", "--eval", "--dry-run",
    ])
    plan_one = fq_quantize.build_plan(a_one)
    assert plan_one["gpus"] == ["2"]
    ev_one = next(s for s in plan_one["stages"] if s["name"] == "eval")
    assert "gpus" not in ev_one
    assert "--gpus" not in ev_one["argv"]


def test_eval_shards_sim_tp_a8_block_red_and_sigterm_cleanup(tmp_path: Path):
    """Planted-fault RED controls for sim_tp & a8_block_size shard mismatches and SIGTERM temp-dir cleanup."""
    from fitq.eval_shards import (
        EVAL_SHARD_FORMAT,
        compute_plan_signature,
        merge_shard_payloads,
        save_shard_payload,
    )
    from fitq.eval_text import EvalError

    p1_meta = {
        "trimmed_ids_sha256": "a" * 64, "total_rows": 4, "seq_len": 4, "eff_bs": 2, "global_noise_idx": [],
    }
    sig_tp1 = compute_plan_signature(
        orig_model=tmp_path / "o", quant_model=tmp_path / "q.fitq", activation="a8", sim_tp=1,
        dtype="bf16", score_tokens_mode="auto", dual_pass=False, pass1_meta=p1_meta, pass2_meta=None,
    )
    sig_tp2 = compute_plan_signature(
        orig_model=tmp_path / "o", quant_model=tmp_path / "q.fitq", activation="a8", sim_tp=2,
        dtype="bf16", score_tokens_mode="auto", dual_pass=False, pass1_meta=p1_meta, pass2_meta=None,
    )
    assert sig_tp1 != sig_tp2

    def _mk(s_idx: int, r0: int, r1: int, *, sim_tp: int = 1, a8_block: int | None = 128):
        rows_l = list(range(r0, r1))
        n_tok = len(rows_l) * 3
        arrs = {
            "p1_row_idx": np.repeat(np.asarray(rows_l, dtype=np.int32), 3),
            "p1_pos_idx": np.tile(np.asarray([0, 1, 2], dtype=np.int32), len(rows_l)),
            "p1_kl": np.full(n_tok, 0.02, dtype=np.float64),
            "p1_rev_kl": np.full(n_tok, 0.02, dtype=np.float64),
            "p1_top1": np.ones(n_tok, dtype=np.bool_),
            "p1_top5": np.ones(n_tok, dtype=np.bool_),
            "p1_hc_mask": np.ones(n_tok, dtype=np.bool_),
            "p1_hc_flip": np.zeros(n_tok, dtype=np.bool_),
            "p1_nll_o": np.full(n_tok, 1.2, dtype=np.float64),
            "p1_nll_q": np.full(n_tok, 1.22, dtype=np.float64),
            "p1_top1_prob": np.full(n_tok, 0.95, dtype=np.float32),
        }
        meta = {
            "format": EVAL_SHARD_FORMAT, "shard_idx": s_idx, "num_shards": 2,
            "plan_signature": "s" * 64, "orig_model": "/m/o", "quant_model": "/m/q.fitq",
            "activation": "a8", "sim_tp": sim_tp, "dtype": "bf16", "score_tokens_mode": "auto",
            "layers_evaluated": 2, "tensors_applied": 14, "a8_matrices": 10,
            **({"a8_block_size": a8_block} if a8_block is not None else {}),
            "skipped_tables": [], "in_sample_warning": False, "warnings": [],
            "passes": {
                "pass1": {
                    "pass_name": None, "status": "ok", "total_rows": 4, "seq_len": 4, "eff_bs": 2,
                    "trimmed_ids_sha256": "a" * 64, "row_range": [r0, r1], "orig_row_indices": rows_l,
                    "row_token_sha256": f"r_{s_idx}", "row_lengths": [4] * len(rows_l),
                    "row_categories": None, "row_sub_domains": None, "row_sub_langs": None,
                    "scored_tokens": n_tok, "noise_orig_indices": [], "noise_scored_tokens": 0,
                }
            },
        }
        return meta, arrs

    s0, s1 = tmp_path / "s0.npz", tmp_path / "s1.npz"
    save_shard_payload(s0, *_mk(0, 0, 2, sim_tp=1, a8_block=128))
    save_shard_payload(s1, *_mk(1, 2, 4, sim_tp=1, a8_block=128))
    r1_ok, _, _, _, _ = merge_shard_payloads([s0, s1])
    assert r1_ok["a8_block_size"] == 128

    # Planted RED: sim_tp mismatch between shards
    s1_bad_tp = tmp_path / "s1_bad_tp.npz"
    save_shard_payload(s1_bad_tp, *_mk(1, 2, 4, sim_tp=2, a8_block=128))
    with pytest.raises(EvalError, match="sim_tp"):
        merge_shard_payloads([s0, s1_bad_tp])

    # Planted RED: a8_block_size mismatch (2.0-dev block-128 mixed with 1.0 whole-token)
    s1_bad_blk = tmp_path / "s1_bad_blk.npz"
    save_shard_payload(s1_bad_blk, *_mk(1, 2, 4, sim_tp=1, a8_block=None))
    with pytest.raises(EvalError, match="a8_block_size"):
        merge_shard_payloads([s0, s1_bad_blk])

    # Planted RED: SIGTERM during run_sharded_eval terminates child workers & leaves ZERO temp dirs
    sig_tmp = tmp_path / "sigterm_scratch"
    sig_tmp.mkdir()
    driver = tmp_path / "sigterm_driver.py"
    driver.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "import torch\n"
        "import fitq.eval_shards as es\n"
        "def _fake_spawn(mod, argv, extra_env=None):\n"
        "    return subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)\n"
        "es.spawn_stage = _fake_spawn\n"
        "es.run_sharded_eval(\n"
        "    gpu_ids=['0', '1'], orig_dir=Path('/tmp/o'), quant_path=Path('/tmp/q.fitq'),\n"
        "    ids_1=torch.ones((4, 8), dtype=torch.int64), score_mask_1=torch.ones((4, 7), dtype=torch.bool),\n"
        "    text_info_1={'rows': 4, 'seq_len': 8, 'sha256': 'a'*64, 'ids_sha256': 'b'*64,\n"
        "                 'trimmed_ids_sha256': 'b'*64, 'score_tokens_mode': 'auto', 'unpacked_single_doc': True,\n"
        "                 'row_lengths': [8, 8, 8, 8]},\n"
        "    ids_2=None, score_mask_2=None, text_info_2=None, dual_pass=False, batch_size=2,\n"
        "    logit_chunk=64, activation='a8', dtype='fp32', model_settings=None, trust_remote_code=False,\n"
        "    extract_row_lens_fn=lambda x, ti: [8]*4,\n"
        "    quiet=True, shard_tmp_dir=Path(sys.argv[1]),\n"
        "    worker_device_env_fn=lambda gid: ('cpu', {'CUDA_VISIBLE_DEVICES': ''}),\n"
        ")\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    repo_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = repo_root + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen([sys.executable, str(driver), str(sig_tmp)], env=env)
    deadline = time.time() + 10.0
    while not list(sig_tmp.glob("fitq_eval_shards_*")) and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    assert list(sig_tmp.glob("fitq_eval_shards_*")), "Expected driver to create shard temp dir before SIGTERM"
    proc.send_signal(signal.SIGTERM)
    rc = proc.wait(timeout=15)
    assert rc != 0
    assert list(sig_tmp.glob("fitq_eval_shards_*")) == []


def _build_tiny_offline_tokenizer(model_dir: Path, corpus_text: str, vocab_size: int) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    specials = ["<unk>", "<s>", "</s>", "<pad>"]
    chars = [c for c, _ in Counter(corpus_text).most_common(vocab_size - len(specials))]
    vocab = {t: i for i, t in enumerate(specials + chars)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<pad>"
    )
    fast.save_pretrained(str(model_dir))


def _write_synthetic_fitq2_ckpt(
    out_dir: Path,
    orig_dir: Path,
    sd: dict[str, torch.Tensor],
    *,
    dev: torch.device,
) -> Path:
    """Write a real FITQ 2.0-dev checkpoint (rotated fq4 linears + FP32 s_row + A8 block-128)."""
    from fitq.format.codes import CodeChoice
    from fitq.format.container import (
        ExactTensor,
        Names,
        PackedTensor,
        Plain8Tensor,
        SignVector,
        Writer,
        copy_source_files,
        source_files_meta,
    )
    from fitq.format.hadamard import RHT

    cc = CodeChoice("fq4", effort="fast", snapshot="2.0-dev", starts=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = source_files_meta(orig_dir)
    copy_source_files(orig_dir, out_dir, sf)
    spool = out_dir / "_spool"
    qwen3_names = Names(
        layers="model.layers.",
        experts="mlp.experts",
        embedding="model.embed_tokens.weight",
        head="lm_head.weight",
    )
    writer = Writer(out_dir, spool, names=qwen3_names)

    for idx, (name, w) in enumerate(sorted(sd.items())):
        is_layer_lin = name.startswith("model.layers.") and name.endswith(".weight") and w.dim() == 2
        if is_layer_lin:
            N, K = int(w.shape[0]), int(w.shape[1])
            layer_idx = int(name.split(".")[2])
            skey = f"L{layer_idx}.in.{name}"
            u_in = RHT(K, seed=1000 + idx, max_block=16)
            writer.add(SignVector(key=skey, neg=(u_in.signs < 0).cpu(), block=u_in.b))
            w_rot = u_in.fwd(w.to(dtype=torch.float64)).to(device=dev, dtype=torch.float32)
            s_row = (w_rot.abs().amax(dim=1).clamp(min=1e-4) / 3.0).to(torch.float32)
            x_tile = (w_rot / s_row[:, None]).reshape(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(-1, 64, 4)
            st = cc.pm.encode(x_tile, tailbite=True).reshape(N // 16, K // 16, 64).cpu()
            writer.add(
                PackedTensor(
                    name=name,
                    layer=layer_idx,
                    shape=(N, K),
                    code=cc.describe(),
                    states=st,
                    s_row=s_row.cpu(),
                    sign_in=skey,
                    rot_in=u_in.b,
                    out_neg=None,
                    rot_out=1,
                )
            )
        elif name == "lm_head.weight":
            t = w.float()
            s_row = (t.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float32)
            q = torch.round(t / s_row.unsqueeze(-1)).clamp(-128, 127)
            u8 = (q.to(torch.int32) + 128).to(torch.uint8)
            writer.add(
                Plain8Tensor(
                    name=name,
                    layer=-1,
                    shape=tuple(w.shape),
                    u8=u8,
                    s_row=s_row,
                    sign_in=None,
                    rot_in=1,
                    out_neg=None,
                    rot_out=1,
                )
            )
        else:
            writer.add(ExactTensor(name=name, tensor=w.to(torch.bfloat16)))

    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "source_files": sf,
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "source": {"model_type": "qwen3"},
    }
    writer.close(meta)
    return out_dir / "fitq_manifest.json"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Real 2-GPU CUDA parity test requires >= 2 visible CUDA GPUs",
)
def test_eval_multigpu_cuda_fitq2_exact_parity_and_planted_fault(tmp_path: Path):
    """Real 2-GPU CUDA parity verification on a synthetic multi-domain FITQ 2.0-dev checkpoint:
    1-GPU (--device cuda:0) vs 2-GPU (--gpus 0,1 and --gpus auto) must match bit-for-bit across all
    metrics, domains, sub-domains, per-row scores, and teacher noise floor; planted shard failure
    must exit non-zero without writing a corrupt report or leaking shard scratch dirs."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from fitq.eval_compare import compare_eval_reports
    from fitq.format.container import FORMAT_VERSION_20
    from fitq.verify import verify_target

    # Build multi-domain JSONL with mixed document lengths (long + short docs across 4 domains)
    records = [
        {"category": "long_context", "sub_domain": "long_papers", "text": f"Long paper {i}: " + ("analysis proof theorem result " * 28)}
        for i in range(4)
    ] + [
        {"category": "code", "sub_domain": "code_gen", "text": f"def solve_{i}(x): return x * {i + 3} # " + ("python loop " * 10)}
        for i in range(4)
    ] + [
        {"category": "stem", "sub_domain": "stem_math", "text": f"Theorem {i}: " + ("sum(k=1..n) = n*(n+1)/2; " * 8)}
        for i in range(4)
    ] + [
        {"category": "chat", "sub_domain": "chat_help", "text": f"Question {i}: explain step by step " + ("clear answer " * 9)}
        for i in range(4)
    ]
    eval_jsonl = tmp_path / "multi_domain_eval.jsonl"
    eval_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Build tiny real Qwen3 checkpoint (K=128 so A8 block-128 exercises real 2.0-dev block quantization)
    orig_dir = tmp_path / "orig_qwen3_20"
    orig_dir.mkdir()
    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    cfg.save_pretrained(orig_dir)
    _build_tiny_offline_tokenizer(orig_dir, "".join(r["text"] for r in records), vocab_size=256)
    sd = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(orig_dir / "model.safetensors"))

    quant_dir = tmp_path / "fitq2_qwen3"
    manifest_path = _write_synthetic_fitq2_ckpt(quant_dir, orig_dir, sd, dev=torch.device("cuda:0"))
    assert manifest_path.is_file()
    vrep = verify_target(quant_dir, check_payloads=True)
    assert vrep["ok"], f"FITQ 2.0-dev verify failed: {vrep['errors']}"
    assert vrep["version"] == FORMAT_VERSION_20
    assert vrep["snapshot"] == "2.0-dev"

    # Determine 2 physical GPU IDs respecting any parent CUDA_VISIBLE_DEVICES
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        vis = [t.strip() for t in cvd.split(",") if t.strip()]
        assert len(vis) >= 2
        two_gpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": f"{vis[0]},{vis[1]}", "HF_HUB_OFFLINE": "1"}
    else:
        two_gpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1", "HF_HUB_OFFLINE": "1"}

    rep_1g_path = tmp_path / "out_1gpu" / "eval_report.json"
    rep_2g_path = tmp_path / "out_2gpu" / "eval_report.json"
    rep_auto_path = tmp_path / "out_auto" / "eval_report.json"

    base_args = [
        sys.executable, "-m", "fitq.eval",
        str(orig_dir), str(quant_dir),
        "--text", str(eval_jsonl),
        "--rows", "16",
        "--seq-len", "512",
        "--activation", "a8",
        "--dtype", "bf16",
        "--json",
    ]

    r_1g = subprocess.run([*base_args, "--device", "cuda:0", "--out", str(rep_1g_path)], env=two_gpu_env, capture_output=True, text=True)
    assert r_1g.returncode == 0, f"1-GPU eval failed:\n{r_1g.stderr}"
    r_2g = subprocess.run([*base_args, "--gpus", "0,1", "--out", str(rep_2g_path)], env=two_gpu_env, capture_output=True, text=True)
    assert r_2g.returncode == 0, f"2-GPU --gpus 0,1 eval failed:\n{r_2g.stderr}"
    r_auto = subprocess.run([*base_args, "--gpus", "auto", "--out", str(rep_auto_path)], env=two_gpu_env, capture_output=True, text=True)
    assert r_auto.returncode == 0, f"2-GPU --gpus auto eval failed:\n{r_auto.stderr}"

    rep_1g = json.loads(rep_1g_path.read_text(encoding="utf-8"))
    rep_2g = json.loads(rep_2g_path.read_text(encoding="utf-8"))
    rep_auto = json.loads(rep_auto_path.read_text(encoding="utf-8"))

    # Confirm FITQ 2.0-dev A8 block-128 and 2 GPUs were actually used
    assert rep_1g["a8_block_size"] == 128
    assert rep_2g["a8_block_size"] == 128
    assert len(rep_2g["gpus"]) == 2
    assert rep_auto["gpus"] == rep_2g["gpus"]
    assert rep_1g["tensors_applied"] > 0 and rep_1g["a8_matrices"] > 0
    assert rep_1g["metrics"]["doc_count"] == 16

    for cand_label, cand in (("2gpu", rep_2g), ("auto", rep_auto)):
        assert cand["text"]["rows"] == rep_1g["text"]["rows"] == 16
        assert cand["tokens_evaluated"] == rep_1g["tokens_evaluated"]
        assert cand["scored_tokens"] == rep_1g["scored_tokens"]
        assert cand["tensors_applied"] == rep_1g["tensors_applied"]
        assert cand["a8_matrices"] == rep_1g["a8_matrices"]
        assert cand["text"]["trimmed_ids_sha256"] == rep_1g["text"]["trimmed_ids_sha256"]

        # Exact 0-bit parity on headline & per-domain / per-sub-domain / per-row metrics
        for k in (
            "doc_count", "kl_mean", "kl_macro_mean", "domain_macro_kl_mean", "row_kl_median",
            "rev_kl_mean", "top1_match", "top5_match", "hc_flips", "hc_total", "hc_flip_rate",
            "ppl_orig", "ppl_quant",
        ):
            assert cand["metrics"][k] == rep_1g["metrics"][k], f"Mismatch on metrics[{k!r}] ({cand_label})"
        assert cand["metrics"] == rep_1g["metrics"]
        assert cand["by_domain"] == rep_1g["by_domain"]
        assert cand["domain_macro"] == rep_1g["domain_macro"]
        assert cand["by_sub_domain"] == rep_1g["by_sub_domain"]
        assert cand["per_row"] == rep_1g["per_row"]
        assert cand.get("teacher_noise_floor") == rep_1g.get("teacher_noise_floor")

        cmp = compare_eval_reports(rep_1g, cand, base_label="1gpu", cand_label=cand_label, n_boot=100, seed=0)
        assert cmp["pooled"]["delta"] == 0.0
        assert cmp["macro"]["delta"] == 0.0
        assert cmp["docs"]["improved"] == 0 and cmp["docs"]["regressed"] == 0

    # Zero shard scratch dir leaks after clean completion
    assert list(rep_2g_path.parent.glob("fitq_eval_shards_*")) == []
    assert list(rep_auto_path.parent.glob("fitq_eval_shards_*")) == []

    # Planted shard-failure RED control: corrupt FITQ manifest fails non-zero, writes NO report, leaks NO shard dir
    corrupt_quant = tmp_path / "corrupt_fitq"
    corrupt_quant.mkdir()
    (corrupt_quant / "fitq_manifest.json").write_bytes(b"NOT_A_VALID_FITQ_MANIFEST")
    bad_out_dir = tmp_path / "out_fail"
    bad_out_path = bad_out_dir / "eval_report.json"
    r_fail = subprocess.run(
        [
            sys.executable, "-m", "fitq.eval",
            str(orig_dir), str(corrupt_quant),
            "--text", str(eval_jsonl),
            "--rows", "16", "--seq-len", "512",
            "--gpus", "0,1", "--out", str(bad_out_path), "--json",
        ],
        env=two_gpu_env,
        capture_output=True,
        text=True,
    )
    assert r_fail.returncode != 0
    assert not bad_out_path.exists()
    assert list(bad_out_dir.glob("fitq_eval_shards_*")) == []

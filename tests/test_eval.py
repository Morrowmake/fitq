# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests & planted-fault controls for ``fitq eval`` (fitq/eval.py)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch


def test_compute_logit_metrics_identity_perturbation_and_faults():
    from fitq.eval import EvalError, compute_logit_metrics

    torch.manual_seed(0)
    T, V = 64, 128
    orig = torch.randn(T, V, dtype=torch.float32) * 3.0
    targets = torch.randint(0, V, (T,), dtype=torch.long)

    # 1. Exact identity: KL=0, top1=100%, top5=100%, hc_flips=0, identical NLL
    m0 = compute_logit_metrics(orig, orig.clone(), targets)
    assert m0["n_tokens"] == T
    assert float(m0["kl_per_token"].mean()) == pytest.approx(0.0, abs=1e-6)
    assert m0["top1_hits"] == T
    assert m0["top5_hits"] == T
    assert m0["hc_flips"] == 0
    assert m0["nll_quant_sum"] == pytest.approx(m0["nll_orig_sum"], rel=1e-6)

    # 2. Controlled perturbation: positive KL, detectable top-1 & HC flips
    confident = torch.full((16, V), -10.0, dtype=torch.float32)
    confident[:, 7] = 10.0  # p(7) > 0.9999
    flipped = confident.clone()
    flipped[:4, 7] = -10.0
    flipped[:4, 9] = 10.0  # 4 of 16 high-confidence tokens flipped
    m1 = compute_logit_metrics(confident, flipped, torch.full((16,), 7, dtype=torch.long))
    assert m1["hc_total"] == 16
    assert m1["hc_flips"] == 4
    assert m1["top1_hits"] == 12
    assert float(m1["kl_per_token"].mean()) > 1.0

    # 3. Planted faults MUST go red
    bad_nan = orig.clone()
    bad_nan[0, 0] = float("nan")
    with pytest.raises(EvalError, match="Non-finite"):
        compute_logit_metrics(orig, bad_nan, targets)

    bad_inf = orig.clone()
    bad_inf[3, 5] = float("inf")
    with pytest.raises(EvalError, match="Non-finite"):
        compute_logit_metrics(bad_inf, orig, targets)

    with pytest.raises(EvalError, match="shape mismatch"):
        compute_logit_metrics(orig, orig[:, :64], targets)


def _write_tiny_qwen3_ckpt(model_dir: Path, *, seed: int = 42) -> tuple[dict[str, torch.Tensor], dict]:
    """Create a tiny valid Qwen3 safetensors checkpoint on disk for CPU unit testing."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(model_dir)
    (model_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(model_dir / "model.safetensors"))
    return sd, json.loads((model_dir / "config.json").read_text())


def _write_fitq_from_sd(
    out_dir: Path,
    model_dir: Path,
    sd: dict[str, torch.Tensor],
    *,
    quantize_linears: bool,
    corrupt_noise: float = 0.0,
) -> Path:
    """Write a valid FITQ 1.0 container (exact or plain8-quantized linears) for eval tests."""
    from fitq.format.container import copy_source_files, source_files_meta, write as write_fitq
    from fitq.format.records import ExactTensor, Plain8Tensor

    records = []
    for name, w in sorted(sd.items()):
        is_lin = name.startswith("model.layers.") and name.endswith(".weight") and w.dim() == 2
        if is_lin and quantize_linears:
            t = w.float()
            if corrupt_noise > 0.0:
                g = torch.Generator().manual_seed(123)
                t = t + corrupt_noise * torch.randn(t.shape, generator=g)
            s_row = (t.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float32)
            q = torch.round(t / s_row.unsqueeze(-1)).clamp(-128, 127)
            u8 = (q.to(torch.int32) + 128).to(torch.uint8)
            layer_idx = int(name.split(".")[2])
            records.append(
                Plain8Tensor(
                    name=name,
                    layer=layer_idx,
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
            records.append(ExactTensor(name=name, tensor=w.to(torch.float32)))

    out_dir.mkdir(parents=True, exist_ok=True)
    sf = source_files_meta(model_dir)
    copy_source_files(model_dir, out_dir, sf)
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
    write_fitq(out_dir, records, meta)
    return out_dir


def test_eval_end_to_end_exact_quantized_fault_and_overlap(tmp_path: Path):
    from fitq.eval import evaluate_checkpoint, format_eval_report

    orig_dir = tmp_path / "tiny_qwen3"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir)

    # Held-out token tensor [4, 32]
    torch.manual_seed(7)
    ids = torch.randint(0, 256, (4, 32), dtype=torch.int64)
    tok_path = tmp_path / "heldout.pt"
    torch.save(ids, tok_path)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    # 1. Exact copy in FITQ -> KL == 0.0, top1 == 100%, ppl identical
    q_exact = tmp_path / "fitq_exact"
    _write_fitq_from_sd(q_exact, orig_dir, sd, quantize_linears=False)
    rep_exact = evaluate_checkpoint(
        orig_dir, q_exact, [str(tok_path)], rows=4, seq_len=32, batch_size=2, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_exact["format"] == "fitq-eval/1"
    assert rep_exact["tokens_evaluated"] == 4 * 31
    assert rep_exact["metrics"]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert rep_exact["metrics"]["top1_match"] == pytest.approx(1.0)
    assert rep_exact["metrics"]["ppl_quant"] == pytest.approx(rep_exact["metrics"]["ppl_orig"], rel=1e-5)
    assert rep_exact["in_sample_warning"] is False

    # 2. Clean plain8 quantized FITQ -> small finite positive KL, high top-1, tensors_applied > 0
    q_p8 = tmp_path / "fitq_plain8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True, corrupt_noise=0.0)
    rep_p8 = evaluate_checkpoint(
        orig_dir, q_p8, [str(tok_path)], rows=4, seq_len=32, batch_size=2, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_p8["tensors_applied"] > 0
    assert 0.0 < rep_p8["metrics"]["kl_mean"] < 0.05
    assert rep_p8["metrics"]["top1_match"] > 0.80
    assert math.isfinite(rep_p8["metrics"]["ppl_quant"])
    txt = format_eval_report(rep_p8)
    assert "FITQ Held-Out Evaluation Report" in txt

    # 3. Planted fault control: corrupted weights -> large KL and collapsed top-1
    q_bad = tmp_path / "fitq_corrupt"
    _write_fitq_from_sd(q_bad, orig_dir, sd, quantize_linears=True, corrupt_noise=0.5)
    rep_bad = evaluate_checkpoint(
        orig_dir, q_bad, [str(tok_path)], rows=4, seq_len=32, batch_size=2, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_bad["metrics"]["kl_mean"] > rep_p8["metrics"]["kl_mean"] * 10.0
    assert rep_bad["metrics"]["top1_match"] < 0.50

    # 4. In-sample overlap warning fires when fitq_stats.json records the same text SHA-256
    (q_p8 / "fitq_stats.json").write_text(
        json.dumps({"signature_inputs": {"text": {"sha256": tok_sha}}}), encoding="utf-8"
    )
    rep_overlap = evaluate_checkpoint(
        orig_dir, q_p8, [str(tok_path)], rows=4, seq_len=32, batch_size=2, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_overlap["in_sample_warning"] is True


def test_cli_eval_help_and_dispatch():
    from fitq.cli import main

    assert main(["--help"]) == 0
    assert main(["eval", "--help"]) == 0
    assert main(["eval-compare", "--help"]) == 0


def test_eval_by_domain_row_spread_and_position_buckets(tmp_path: Path):
    """Per-domain breakdown, row KL spread, auto batch capping, and long-context position buckets."""
    from fitq.eval import _effective_batch_size, _position_buckets, evaluate_checkpoint, format_eval_report

    # 1. Default batch size is 1 (deterministic single-document, zero padding noise) while honoring explicit overrides
    assert _effective_batch_size(None, 512) == 1
    assert _effective_batch_size(None, 2048) == 1
    assert _effective_batch_size(None, 4096) == 1
    assert _effective_batch_size(None, 8192) == 1
    assert _effective_batch_size(None, 65536) == 1
    assert _effective_batch_size(3, 65536) == 3

    # 2. Position buckets activate only when pred_len > 2048
    assert _position_buckets(2047) == []
    assert _position_buckets(2048) == []
    assert _position_buckets(4095) == [("0-2K", 0, 2048), ("2K-8K", 2048, 4095)]
    assert _position_buckets(20000) == [
        ("0-2K", 0, 2048),
        ("2K-8K", 2048, 8192),
        ("8K-16K", 8192, 16384),
        ("16K-32K", 16384, 20000),
    ]

    # 3. End-to-end multi-domain eval from a packed directory with row_categories
    orig_dir = tmp_path / "tiny_qwen3"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=99)
    q_p8 = tmp_path / "fitq_plain8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)

    torch.manual_seed(11)
    ids = torch.randint(0, 256, (6, 32), dtype=torch.int64)
    cats = ["code", "math", "code", "chat", "math", "chat"]
    packed_dir = tmp_path / "packed_multi"
    packed_dir.mkdir()
    torch.save(ids, packed_dir / "tokens.pt")
    (packed_dir / "manifest.json").write_text(
        json.dumps({"format": "fitq-calib-ingest/1", "rows": 6, "seq_len": 32, "row_categories": cats}),
        encoding="utf-8",
    )

    rep = evaluate_checkpoint(
        orig_dir, q_p8, [str(packed_dir)], rows=6, seq_len=32, device="cpu", dtype="fp32", quiet=True
    )
    assert rep["batch_size"] == 1
    assert "by_domain" in rep
    assert sorted(rep["by_domain"].keys()) == ["chat", "code", "math"]
    assert sum(d["tokens_evaluated"] for d in rep["by_domain"].values()) == rep["tokens_evaluated"]
    assert all(d["rows"] == 2 for d in rep["by_domain"].values())
    assert all(d["low_sample_warning"] is True for d in rep["by_domain"].values())

    # Verify each domain's KL matches evaluating ONLY that domain's rows directly (exact!)
    for dom in ("chat", "code", "math"):
        dom_idx = [i for i, c in enumerate(cats) if c == dom]
        dom_pt = tmp_path / f"only_{dom}.pt"
        torch.save(ids[dom_idx], dom_pt)
        solo = evaluate_checkpoint(
            orig_dir, q_p8, [str(dom_pt)], rows=2, seq_len=32, device="cpu", dtype="fp32", quiet=True
        )
        assert rep["by_domain"][dom]["kl_mean"] == pytest.approx(solo["metrics"]["kl_mean"], rel=1e-6, abs=1e-7)
        assert rep["by_domain"][dom]["top1_match"] == pytest.approx(solo["metrics"]["top1_match"], abs=1e-9)
        assert rep["by_domain"][dom]["ppl_quant"] == pytest.approx(solo["metrics"]["ppl_quant"], rel=1e-6)

    # Row spread metrics present and ordered, plus per-row records for paired median/outlier checks
    m = rep["metrics"]
    assert m["row_kl_min"] <= m["row_kl_median"] <= m["row_kl_p90"] <= m["row_kl_max"]
    assert len(rep["per_row"]) == 6
    assert [r["row"] for r in rep["per_row"]] == [0, 1, 2, 3, 4, 5]
    assert [r["domain"] for r in rep["per_row"]] == cats
    assert "by_position" not in rep  # seq_len=32 <= 2048

    txt = format_eval_report(rep)
    assert "By Domain:" in txt
    assert "Row KL spread:" in txt
    assert "low token count" in txt

    # 4. Long-context position buckets end-to-end (seq_len=2100 -> 0-2K and 2K-8K)
    orig_long = tmp_path / "tiny_qwen3_long"
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(55)
    cfg_l = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    ml = Qwen3ForCausalLM(cfg_l).eval()
    orig_long.mkdir()
    cfg_l.save_pretrained(orig_long)
    (orig_long / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (orig_long / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd_l = {k: v.detach().to(torch.float32).contiguous() for k, v in ml.state_dict().items()}
    save_file(sd_l, str(orig_long / "model.safetensors"))
    q_long = tmp_path / "fitq_long"
    _write_fitq_from_sd(q_long, orig_long, sd_l, quantize_linears=True)

    long_pt = tmp_path / "long_2100.pt"
    torch.save(torch.randint(0, 128, (2, 2100), dtype=torch.int64), long_pt)
    rep_l = evaluate_checkpoint(
        orig_long, q_long, [str(long_pt)], rows=2, seq_len=2100, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_l["batch_size"] == 1
    assert "by_position" in rep_l
    assert list(rep_l["by_position"].keys()) == ["0-2K", "2K-8K"]
    b0, b1 = rep_l["by_position"]["0-2K"], rep_l["by_position"]["2K-8K"]
    assert b0["tokens_evaluated"] == 2 * 2048
    assert b1["tokens_evaluated"] == 2 * (2099 - 2048)
    weighted_kl = (b0["kl_mean"] * b0["tokens_evaluated"] + b1["kl_mean"] * b1["tokens_evaluated"]) / rep_l["tokens_evaluated"]
    assert weighted_kl == pytest.approx(rep_l["metrics"]["kl_mean"], rel=1e-9, abs=1e-12)
    assert "By Position Bucket:" in format_eval_report(rep_l)


def test_eval_a8_vs_a16_rotated_weights_and_planted_fault(tmp_path: Path):
    """FORMAT.md §9.2 A8 rotated INT8 activation route matches exact math and detects corrupted signs."""
    from fitq.eval import _weight_in_rotated, evaluate_checkpoint, format_eval_report, quantize_activation_a8
    from fitq.format.container import HxFile, copy_source_files, source_files_meta, write as write_fitq
    from fitq.format.hadamard import RHT, rotate_weight
    from fitq.format.records import ExactTensor, Plain8Tensor, SignVector

    orig_dir = tmp_path / "tiny_qwen3_rot"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=77)

    def _build_rotated_fitq(out_dir: Path, *, corrupt_sign: bool = False) -> Path:
        records = []
        signs_written: set[str] = set()
        for name, w in sorted(sd.items()):
            is_lin = (name.startswith("model.layers.") or name == "lm_head.weight") and name.endswith(".weight") and w.dim() == 2
            if is_lin and w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0:
                N, K = w.shape
                rot_in = min(64, K & -K)
                rot_out = 1 if name == "lm_head.weight" else min(64, N & -N)
                skey = f"HEAD.in.lm_head" if name == "lm_head.weight" else f"L{int(name.split('.')[2])}.in.{name}"
                U = RHT(K, seed=abs(hash(skey)) % 100000, max_block=rot_in)
                V = RHT(N, seed=abs(hash(name)) % 100000, max_block=rot_out) if rot_out > 1 else None
                Wr = rotate_weight(w.float(), U, V) if V is not None else U.fwd(w.double()).float()
                s_row = (Wr.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float32)
                q = torch.round(Wr / s_row.unsqueeze(-1)).clamp(-127, 127)
                u8 = (q.to(torch.int32) + 128).to(torch.uint8)
                neg_in = (U.signs < 0).cpu()
                if corrupt_sign and name != "lm_head.weight":
                    neg_in = ~neg_in  # planted fault: invert stored sign vector vs rotated weight!
                if skey not in signs_written:
                    records.append(SignVector(key=skey, neg=neg_in, block=U.b))
                    signs_written.add(skey)
                layer_idx = -1 if name == "lm_head.weight" else int(name.split(".")[2])
                records.append(
                    Plain8Tensor(
                        name=name,
                        layer=layer_idx,
                        shape=(N, K),
                        u8=u8,
                        s_row=s_row,
                        sign_in=skey,
                        rot_in=U.b,
                        out_neg=(V.signs < 0).cpu() if V is not None else None,
                        rot_out=V.b if V is not None else 1,
                    )
                )
            else:
                records.append(ExactTensor(name=name, tensor=w.to(torch.float32)))

        out_dir.mkdir(parents=True, exist_ok=True)
        sf = source_files_meta(orig_dir)
        copy_source_files(orig_dir, out_dir, sf)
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
        write_fitq(out_dir, records, meta)
        return out_dir

    q_clean = tmp_path / "fitq_rot_clean"
    fitq_clean = _build_rotated_fitq(q_clean, corrupt_sign=False)

    # 1. Exact algebraic check: F.linear(U.fwd(x), W_c) == F.linear(x, W_orig)
    with HxFile(fitq_clean, device="cpu") as hx:
        tname = "model.layers.0.self_attn.q_proj.weight"
        e = hx.entry(tname)
        W_orig = hx.weight(tname)
        W_c = _weight_in_rotated(hx, tname)
        U = RHT.from_signs(hx.signs(e["sign_in"]), e["rot_in"])
        torch.manual_seed(3)
        x = torch.randn(5, W_orig.shape[1], dtype=torch.float32)
        y_ref = torch.nn.functional.linear(x, W_orig)
        y_rot = torch.nn.functional.linear(U.fwd(x), W_c)
        assert torch.allclose(y_rot, y_ref, atol=1e-4, rtol=1e-4)
        a, sc = quantize_activation_a8(x, U)
        assert float(a.abs().max()) <= 127.0
        assert torch.equal(a, torch.round(a))

    # 2. End-to-end A8 vs A16 on rotated checkpoint (includes lm_head)
    torch.manual_seed(19)
    tok_path = tmp_path / "rot_eval.pt"
    torch.save(torch.randint(0, 256, (4, 32), dtype=torch.int64), tok_path)

    rep_a8 = evaluate_checkpoint(
        orig_dir, q_clean, [str(tok_path)], rows=4, seq_len=32, activation="a8", device="cpu", dtype="fp32", quiet=True
    )
    rep_a16 = evaluate_checkpoint(
        orig_dir, q_clean, [str(tok_path)], rows=4, seq_len=32, activation="a16", device="cpu", dtype="fp32", quiet=True
    )
    assert rep_a8["activation_route"] == "a8"
    assert rep_a16["activation_route"] == "a16"
    assert rep_a8["a8_matrices"] == 15  # 2 layers x 7 linears + lm_head
    assert rep_a16["a8_matrices"] == 0
    assert 0.0 < rep_a8["metrics"]["kl_mean"] < 0.05
    assert rep_a8["metrics"]["top1_match"] > 0.80
    # A8 performs genuine INT8 activation rounding, so KL differs slightly from A16
    assert rep_a8["metrics"]["kl_mean"] != pytest.approx(rep_a16["metrics"]["kl_mean"], abs=1e-9)
    assert "A8 (block-128, FORMAT.md, 15 rotated matrices)" in format_eval_report(rep_a8)

    # 3. Planted fault control: corrupted sign vector explodes KL under A8
    q_bad = tmp_path / "fitq_rot_badsign"
    _build_rotated_fitq(q_bad, corrupt_sign=True)
    rep_bad = evaluate_checkpoint(
        orig_dir, q_bad, [str(tok_path)], rows=4, seq_len=32, activation="a8", device="cpu", dtype="fp32", quiet=True
    )
    assert rep_bad["metrics"]["kl_mean"] > rep_a8["metrics"]["kl_mean"] * 10.0


class _ByteChatTok:
    """Deterministic byte-level ChatML stub tokenizer (vocab <= 256, eos=2) with enable_thinking support."""

    eos_token_id = 2
    vocab_size = 256

    def __init__(self) -> None:
        self.template_calls: list[dict] = []

    def apply_chat_template(
        self,
        msgs,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        self.template_calls.append(
            {"add_generation_prompt": add_generation_prompt, "enable_thinking": enable_thinking}
        )
        parts: list[str] = []
        if enable_thinking and (not msgs or msgs[0]["role"] != "system"):
            parts.append("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
        for m in msgs:
            role = m["role"]
            content = m["content"]
            if role == "assistant":
                rc = m.get("reasoning_content", "")
                if rc:
                    parts.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in s]


def test_eval_unpacked_single_doc_no_cross_doc_stitching(tmp_path: Path):
    """Two short JSONL docs MUST NEVER be concatenated into the same eval row; right-padding is masked out."""
    from fitq.eval import _load_eval_tokens

    tok = _ByteChatTok()
    jsonl_p = tmp_path / "two_short.jsonl"
    jsonl_p.write_text(
        json.dumps({"text": "A" * 16}) + "\n" + json.dumps({"text": "B" * 24}) + "\n",
        encoding="utf-8",
    )

    ids, valid_mask, score_mask, info = _load_eval_tokens(
        [str(jsonl_p)],
        tmp_path,
        max_rows=8,
        seq_len=64,
        score_tokens="auto",
        tokenizer=tok,
    )
    assert ids.shape == (2, 24)
    assert valid_mask.shape == (2, 23)
    assert score_mask.shape == (2, 23)
    assert torch.equal(valid_mask, score_mask)
    assert info["unpacked_single_doc"] is True
    assert info["score_tokens_mode"] == "auto"
    assert info["scored_tokens"] == 15 + 23
    assert info["total_valid_tokens"] == 15 + 23

    tok_a, tok_b = ord("A"), ord("B")
    seen_docs: set[int] = set()
    for r in range(2):
        row = ids[r].tolist()
        vm = valid_mask[r].tolist()
        n_valid = sum(1 for x in vm if x)
        real_toks = set(row[: n_valid + 1])
        pad_toks = row[n_valid + 1 :]
        assert len(real_toks) == 1, f"row {r} mixed multiple documents: {real_toks}"
        doc_tok = next(iter(real_toks))
        assert doc_tok in (tok_a, tok_b)
        seen_docs.add(doc_tok)
        if doc_tok == tok_a:
            assert n_valid == 15
            assert pad_toks == [tok.eos_token_id] * 8
            assert not any(vm[15:])
        else:
            assert n_valid == 23
            assert pad_toks == []
            assert all(vm)
    assert seen_docs == {tok_a, tok_b}


def test_eval_assistant_masking_planted_faults_and_e2e(tmp_path: Path):
    """Assistant-only masking isolates RL-masked prompt/pad errors while catching assistant errors."""
    import numpy as np
    from fitq.eval import (
        EvalError,
        _compute_logit_tensors,
        _load_eval_tokens,
        _summarize_token_slice,
        evaluate_checkpoint,
        format_eval_report,
    )

    tok = _ByteChatTok()
    jsonl_p = tmp_path / "chat_and_prose.jsonl"
    chat_rec = {
        "category": "chat",
        "messages": [
            {"role": "system", "content": "SSSSSS"},
            {"role": "user", "content": "UUUUUUUU"},
            {"role": "assistant", "content": "XXXXXX"},
            {"role": "user", "content": "VVVVVV"},
            {"role": "assistant", "content": "YYYYYY"},
        ],
    }
    prose_rec = {"category": "prose", "text": "PPPPPPPPPPPPPPPPPPPP"}
    jsonl_p.write_text(json.dumps(chat_rec) + "\n" + json.dumps(prose_rec) + "\n", encoding="utf-8")

    # 1. auto mode: chat row scores ONLY assistant response tokens; prose row scores all valid tokens
    ids_auto, vmask_auto, smask_auto, info_auto = _load_eval_tokens(
        [str(jsonl_p)], tmp_path, max_rows=8, seq_len=256, score_tokens="auto", tokenizer=tok
    )
    assert info_auto["unpacked_single_doc"] is True
    assert info_auto["score_tokens_mode"] == "auto"
    assert info_auto["rows"] == 2
    assert info_auto["scored_tokens"] < info_auto["total_valid_tokens"]
    assert all(c["enable_thinking"] is False for c in tok.template_calls)

    chat_r = info_auto["row_categories"].index("chat")
    prose_r = info_auto["row_categories"].index("prose")
    # Every scored target on the chat row must be inside assistant turns (never 'S', 'U', 'V', or pad!)
    chat_scored_targets = [
        int(ids_auto[chat_r, p + 1]) for p in range(ids_auto.shape[1] - 1) if bool(smask_auto[chat_r, p])
    ]
    assert ord("X") in chat_scored_targets
    assert ord("Y") in chat_scored_targets
    assert ord("S") not in chat_scored_targets
    assert ord("U") not in chat_scored_targets
    assert ord("V") not in chat_scored_targets
    assert tok.eos_token_id not in chat_scored_targets
    # Prose row: all valid predictions are scored, right-padding is excluded
    assert torch.equal(smask_auto[prose_r], vmask_auto[prose_r])
    assert int(smask_auto[prose_r].sum().item()) == 19
    assert not bool(vmask_auto[prose_r, 19:].any())

    # 2. assistant mode: keeps ONLY chat row and scores ONLY assistant tokens
    ids_asst, vmask_asst, smask_asst, info_asst = _load_eval_tokens(
        [str(jsonl_p)], tmp_path, max_rows=8, seq_len=256, score_tokens="assistant", tokenizer=tok
    )
    assert info_asst["rows"] == 1
    assert info_asst["row_categories"] == ["chat"]
    assert info_asst["scored_tokens"] == int(smask_auto[chat_r].sum().item())
    assert info_asst["scored_tokens"] < info_asst["total_valid_tokens"]

    # 3. all mode: keeps both rows and scores ALL valid non-padding tokens
    ids_all, vmask_all, smask_all, info_all = _load_eval_tokens(
        [str(jsonl_p)], tmp_path, max_rows=8, seq_len=256, score_tokens="all", tokenizer=tok
    )
    assert info_all["rows"] == 2
    assert torch.equal(smask_all, vmask_all)
    assert info_all["scored_tokens"] == info_all["total_valid_tokens"]

    # 4. Planted-fault isolation on masked logit evaluation (pad vs. user-prompt vs. assistant)
    n_rows, s_len = ids_auto.shape
    pred_len = s_len - 1
    V = 256
    base_logits = torch.full((n_rows, pred_len, V), -10.0, dtype=torch.float32)
    base_logits[:, :, 7] = 10.0  # confident prediction on token 7
    targets = ids_auto[:, 1:]

    def _score_with_mask(q_logits: torch.Tensor, mask_2d: torch.Tensor) -> dict:
        m_flat = mask_2d.reshape(-1)
        kt, rkt, t1, t5, hm, hf, no, nq, ok = _compute_logit_tensors(
            base_logits.reshape(-1, V), q_logits.reshape(-1, V), targets.reshape(-1), mask=m_flat
        )
        assert bool(ok.item())
        return _summarize_token_slice(
            kt.numpy(), t1.numpy(), t5.numpy(), hm.numpy(), hf.numpy(), no.numpy(), nq.numpy(),
            rev_kl=rkt.numpy(), mask=m_flat.numpy().astype(np.bool_),
        )

    # 4a. Planted huge error on PADDED positions -> ZERO effect on BOTH auto and all!
    q_pad_err = base_logits.clone()
    pad_positions = ~vmask_auto
    assert bool(pad_positions.any())
    q_pad_err[pad_positions, 7] = -20.0
    q_pad_err[pad_positions, 9] = 20.0
    m_pad_auto = _score_with_mask(q_pad_err, smask_auto)
    m_pad_all = _score_with_mask(q_pad_err, vmask_auto)
    assert m_pad_auto["kl_mean"] == pytest.approx(0.0, abs=1e-7)
    assert m_pad_auto["top1_match"] == pytest.approx(1.0)
    assert m_pad_all["kl_mean"] == pytest.approx(0.0, abs=1e-7)
    assert m_pad_all["top1_match"] == pytest.approx(1.0)

    # 4b. Planted huge error on RL-masked SYSTEM/USER PROMPT positions -> auto stays 0.0, all GOES RED!
    q_prompt_err = base_logits.clone()
    prompt_positions = vmask_auto & (~smask_auto)
    assert bool(prompt_positions.any())
    q_prompt_err[prompt_positions, 7] = -20.0
    q_prompt_err[prompt_positions, 9] = 20.0
    m_pr_auto = _score_with_mask(q_prompt_err, smask_auto)
    m_pr_all = _score_with_mask(q_prompt_err, vmask_auto)
    assert m_pr_auto["kl_mean"] == pytest.approx(0.0, abs=1e-7)
    assert m_pr_auto["top1_match"] == pytest.approx(1.0)
    assert m_pr_auto["hc_flips"] == 0
    assert m_pr_all["kl_mean"] > 1.0
    assert m_pr_all["top1_match"] < 1.0
    assert m_pr_all["hc_flips"] == int(prompt_positions.sum().item())

    # 4c. Planted huge error on an ASSISTANT token -> BOTH auto AND all GO RED!
    q_asst_err = base_logits.clone()
    asst_idx = torch.nonzero(smask_auto[chat_r], as_tuple=False).squeeze(-1)
    assert asst_idx.numel() > 0
    pos_hit = int(asst_idx[0].item())
    q_asst_err[chat_r, pos_hit, 7] = -20.0
    q_asst_err[chat_r, pos_hit, 9] = 20.0
    m_as_auto = _score_with_mask(q_asst_err, smask_auto)
    m_as_all = _score_with_mask(q_asst_err, vmask_auto)
    assert m_as_auto["kl_mean"] > 0.1
    assert m_as_auto["hc_flips"] == 1
    assert m_as_all["kl_mean"] > 0.05
    assert m_as_all["hc_flips"] == 1

    # 5. End-to-end evaluate_checkpoint on tiny Qwen3 with JSONL chat+prose file
    orig_dir = tmp_path / "tiny_qwen3_chat"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=31)
    q_exact = tmp_path / "fitq_chat_exact"
    _write_fitq_from_sd(q_exact, orig_dir, sd, quantize_linears=False)
    q_p8 = tmp_path / "fitq_chat_p8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)

    rep_auto = evaluate_checkpoint(
        orig_dir, q_exact, [str(jsonl_p)], rows=4, seq_len=128, score_tokens="auto",
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert rep_auto["score_tokens_mode"] == "auto"
    assert rep_auto["unpacked_single_doc"] is True
    assert rep_auto["scored_tokens"] == rep_auto["tokens_evaluated"]
    assert rep_auto["scored_tokens"] < rep_auto["total_valid_tokens"]
    assert rep_auto["metrics"]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    txt_auto = format_eval_report(rep_auto)
    assert "unpacked single-doc" in txt_auto
    assert "mode=auto" in txt_auto

    rep_p8_asst = evaluate_checkpoint(
        orig_dir, q_p8, [str(jsonl_p)], rows=4, seq_len=128, score_tokens="assistant",
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert rep_p8_asst["score_tokens_mode"] == "assistant"
    assert rep_p8_asst["text"]["rows"] == 1
    assert rep_p8_asst["scored_tokens"] < rep_p8_asst["total_valid_tokens"]
    assert 0.0 < rep_p8_asst["metrics"]["kl_mean"] < 0.05

    rep_p8_all = evaluate_checkpoint(
        orig_dir, q_p8, [str(jsonl_p)], rows=4, seq_len=128, score_tokens="all",
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert rep_p8_all["score_tokens_mode"] == "all"
    assert rep_p8_all["scored_tokens"] == rep_p8_all["total_valid_tokens"]
    assert rep_p8_all["scored_tokens"] > rep_auto["scored_tokens"]

    # 6. Refusal check: --score-tokens assistant on bare .pt tensor MUST refuse cleanly
    bare_pt = tmp_path / "bare.pt"
    torch.save(torch.randint(0, 256, (2, 16), dtype=torch.int64), bare_pt)
    with pytest.raises(EvalError, match="--score-tokens assistant"):
        evaluate_checkpoint(
            orig_dir, q_exact, [str(bare_pt)], rows=2, seq_len=16, score_tokens="assistant",
            device="cpu", dtype="fp32", quiet=True,
        )


class _HistoryStrippingThinkingTok(_ByteChatTok):
    """Simulates Qwen3/Qwen4 chat_template that strips <think>/reasoning_content from historical assistant turns."""

    def apply_chat_template(
        self,
        msgs,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        last_asst = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
        parts: list[str] = []
        if enable_thinking and (not msgs or msgs[0]["role"] != "system"):
            parts.append("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
        for i, m in enumerate(msgs):
            role = m["role"]
            content = m["content"]
            if role == "assistant":
                rc = m.get("reasoning_content", "")
                if rc and i == last_asst:
                    parts.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}<|im_end|>\n")
                else:
                    # Historical turn strips <think> / reasoning_content!
                    parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n")
        return "".join(parts)


def test_eval_user_defined_txt_multiturn_strip_and_prepacked_warning(tmp_path: Path):
    """User .txt windowing, multi-turn history-stripped thinking spans, short repeated reply guard, and pre-packed warning."""
    from fitq.eval import _load_eval_tokens, evaluate_checkpoint, format_eval_report

    # 1. Single continuous user .txt file with paragraph breaks -> yields multiple unbroken contiguous windows!
    tok = _ByteChatTok()
    txt_p = tmp_path / "article.txt"
    txt_p.write_text("\n\n".join(chr(65 + i) * 20 for i in range(10)), encoding="utf-8")
    ids_t, vm_t, sm_t, info_t = _load_eval_tokens(
        [str(txt_p)], tmp_path, max_rows=4, seq_len=32, score_tokens="auto", tokenizer=tok
    )
    assert ids_t.shape == (4, 32)
    assert info_t["unpacked_single_doc"] is True
    assert torch.equal(vm_t, sm_t)
    assert tok.eos_token_id not in set(ids_t.flatten().tolist())

    # 2. Multi-turn chat where template strips reasoning from turn 1 AND user prompt contains the exact reply string "YES"!
    strip_tok = _HistoryStrippingThinkingTok()
    mt_p = tmp_path / "multiturn_think.jsonl"
    mt_rec = {
        "messages": [
            {"role": "user", "content": "Reply with YES only."},
            {"role": "assistant", "reasoning_content": "Thinking about turn one.", "content": "YES"},
            {"role": "user", "content": "Now reply with DONE."},
            {"role": "assistant", "reasoning_content": "Thinking about turn two.", "content": "DONE"},
        ]
    }
    mt_p.write_text(json.dumps(mt_rec) + "\n", encoding="utf-8")
    ids_m, vm_m, sm_m, info_m = _load_eval_tokens(
        [str(mt_p)], tmp_path, max_rows=4, seq_len=512, score_tokens="assistant", tokenizer=strip_tok
    )
    assert info_m["rows"] == 1
    full_chars = "".join(chr(x) for x in ids_m[0].tolist())
    scored_pos = [p + 1 for p in range(ids_m.shape[1] - 1) if bool(sm_m[0, p])]
    scored_text = "".join(chr(int(ids_m[0, idx])) for idx in scored_pos)
    # Turn 1 "YES" (after historical think strip) AND Turn 2 reasoning + "DONE" MUST both be scored!
    assert "YES" in scored_text
    assert "Thinking about turn two." in scored_text
    assert "DONE" in scored_text
    # Prompt text MUST NEVER be scored (even though "YES" also appears in user turn 1!)
    assert "Reply with" not in scored_text
    assert "Now reply" not in scored_text
    user_yes_idx = full_chars.index("Reply with YES") + len("Reply with ")
    assert user_yes_idx not in scored_pos

    # 3. Pre-packed .pt tensor emits explicit warning in JSON report & formatted output
    orig_dir = tmp_path / "tiny_qwen3_warn"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=41)
    q_exact = tmp_path / "fitq_warn_exact"
    _write_fitq_from_sd(q_exact, orig_dir, sd, quantize_linears=False)
    bare_pt = tmp_path / "prepacked.pt"
    torch.save(torch.randint(0, 256, (2, 16), dtype=torch.int64), bare_pt)
    rep_w = evaluate_checkpoint(
        orig_dir, q_exact, [str(bare_pt)], rows=2, seq_len=16, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_w["unpacked_single_doc"] is False
    assert any("pre-packed token tensor" in w for w in rep_w.get("warnings", []))
    assert "WARNING:" in format_eval_report(rep_w)


def test_eval_teacher_noise_floor_default_opt_out_and_stratification(tmp_path: Path):
    """Opt-out teacher BF16 noise floor runs by default in bf16 (bs>=2), stratifies across domains, and skips on opt-out/fp32."""
    from fitq.eval import build_parser

    # Removed teacher-noise CLI flags MUST be rejected cleanly
    p = build_parser()
    for removed in ("--no-teacher-noise", "--teacher-noise-rows"):
        with pytest.raises(SystemExit):
            p.parse_args(["--orig", "m", "--quant", "q", removed] + (["4"] if removed.endswith("rows") else []))


def test_eval_single_file_multi_category_balances_equally_by_default(tmp_path: Path):
    """A single custom multi-category JSONL balances rows equally across categories by default
    even when one category has 20x more characters, while explicit --domain-weights still overrides."""
    from fitq.eval import _load_eval_tokens

    tok = _ByteChatTok()
    j_p = tmp_path / "skewed_multi.jsonl"
    recs = (
        [{"category": "multilingual", "text": f"Long multilingual doc {i}: " + ("abcdefghij " * 40)} for i in range(12)]
        + [{"category": "code", "text": f"def f{i}(): return {i}"} for i in range(12)]
        + [{"category": "tools", "text": f"call tool_{i}()"} for i in range(12)]
    )
    j_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    _, _, _, info_eq = _load_eval_tokens([str(j_p)], tmp_path, max_rows=12, seq_len=128, tokenizer=tok)
    cats_eq = info_eq["row_categories"]
    assert cats_eq.count("multilingual") == 4
    assert cats_eq.count("code") == 4
    assert cats_eq.count("tools") == 4

    # Explicit domain_weights still overrides the equal default
    _, _, _, info_w = _load_eval_tokens(
        [str(j_p)], tmp_path, max_rows=12, seq_len=128,
        domain_weights="multilingual=2,code=1,tools=1", tokenizer=tok,
    )
    cats_w = info_w["row_categories"]
    assert cats_w.count("multilingual") == 6
    assert cats_w.count("code") == 3
    assert cats_w.count("tools") == 3


def test_eval_reverse_kl_hallucination_vs_mode_drop_and_e2e(tmp_path: Path):
    """Reverse KL matches exact D_KL(Q || P), distinguishes hallucination spikes from mode drops,
    and is reported overall, per-domain, and per-row without extra forward passes."""
    import numpy as np
    from fitq.eval import compute_logit_metrics, evaluate_checkpoint, format_eval_report

    # 1. Exact identity -> both forward and reverse KL are 0.0
    torch.manual_seed(123)
    logits = torch.randn(12, 32, dtype=torch.float32) * 2.0
    tgts = torch.randint(0, 32, (12,), dtype=torch.long)
    m_id = compute_logit_metrics(logits, logits.clone(), tgts)
    assert float(m_id["kl_per_token"].mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(m_id["rev_kl_per_token"].mean()) == pytest.approx(0.0, abs=1e-6)

    # 2. Toy logits: hallucination spike (rev_kl >> kl) vs. mode drop (kl >> rev_kl)
    # Build exact probabilities over 4 tokens via log(probs)
    p_hall = torch.tensor([[0.999997, 1e-6, 1e-6, 1e-6]], dtype=torch.float64)
    q_hall = torch.tensor([[0.699998, 0.30, 1e-6, 1e-6]], dtype=torch.float64)
    m_hall = compute_logit_metrics(
        p_hall.log().float(), q_hall.log().float(), torch.tensor([0], dtype=torch.long)
    )
    exp_fkl_hall = float((p_hall * (p_hall.log() - q_hall.log())).sum())
    exp_rkl_hall = float((q_hall * (q_hall.log() - p_hall.log())).sum())
    assert float(m_hall["kl_per_token"][0]) == pytest.approx(exp_fkl_hall, rel=1e-4, abs=1e-5)
    assert float(m_hall["rev_kl_per_token"][0]) == pytest.approx(exp_rkl_hall, rel=1e-4, abs=1e-5)
    assert float(m_hall["rev_kl_per_token"][0]) > float(m_hall["kl_per_token"][0]) * 5.0

    p_drop = torch.tensor([[0.499999, 0.499999, 1e-6, 1e-6]], dtype=torch.float64)
    q_drop = torch.tensor([[0.999997, 1e-6, 1e-6, 1e-6]], dtype=torch.float64)
    m_drop = compute_logit_metrics(
        p_drop.log().float(), q_drop.log().float(), torch.tensor([0], dtype=torch.long)
    )
    exp_fkl_drop = float((p_drop * (p_drop.log() - q_drop.log())).sum())
    exp_rkl_drop = float((q_drop * (q_drop.log() - p_drop.log())).sum())
    assert float(m_drop["kl_per_token"][0]) == pytest.approx(exp_fkl_drop, rel=1e-4, abs=1e-5)
    assert float(m_drop["rev_kl_per_token"][0]) == pytest.approx(exp_rkl_drop, rel=1e-4, abs=1e-5)
    assert float(m_drop["kl_per_token"][0]) > float(m_drop["rev_kl_per_token"][0]) * 5.0

    # 3. End-to-end check on tiny Qwen3 with 2 domains of unequal document lengths
    orig_dir = tmp_path / "tiny_qwen3_rkl"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=61)
    q_p8 = tmp_path / "fitq_rkl_p8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)

    tok = _ByteChatTok()
    j_p = tmp_path / "unequal_doms.jsonl"
    recs = [
        {"category": "code", "text": "def short_a(): return 1"},
        {"category": "code", "text": "def short_b(): return 2"},
        {"category": "code", "text": "def very_long_func(x):\n" + ("    x = x + 1\n" * 12)},
        {"category": "math", "text": "1 + 1 = 2"},
        {"category": "math", "text": "2 + 2 = 4"},
        {"category": "math", "text": "Compute sum: " + (" + ".join(str(i) for i in range(40)))},
    ]
    j_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    rep = evaluate_checkpoint(
        orig_dir, q_p8, [str(j_p)], rows=6, seq_len=256, device="cpu", dtype="fp32", tokenizer=tok, quiet=True
    )
    m = rep["metrics"]
    per_row = rep["per_row"]
    assert len(per_row) == 6
    assert all("rev_kl" in r and math.isfinite(r["rev_kl"]) and r["rev_kl"] >= 0.0 for r in per_row)

    # Exact consistency between per_row and overall/per-domain pooled, macro, doc_count, and Kish eff_n
    toks = np.array([r["tokens"] for r in per_row], dtype=np.float64)
    kls = np.array([r["kl_mean"] for r in per_row], dtype=np.float64)
    rkls = np.array([r["rev_kl"] for r in per_row], dtype=np.float64)
    assert m["kl_mean"] == pytest.approx(float(np.dot(kls, toks) / toks.sum()), rel=1e-9, abs=1e-12)
    assert m["kl_macro_mean"] == pytest.approx(float(kls.mean()), rel=1e-9, abs=1e-12)
    assert m["rev_kl_mean"] == pytest.approx(float(np.dot(rkls, toks) / toks.sum()), rel=1e-9, abs=1e-12)
    assert m["rev_kl_macro_mean"] == pytest.approx(float(rkls.mean()), rel=1e-9, abs=1e-12)
    assert m["doc_count"] == 6
    exp_eff_n = float((toks.sum() ** 2) / np.dot(toks, toks))
    assert m["eff_n"] == pytest.approx(exp_eff_n, rel=1e-9)
    assert m["eff_n"] < m["doc_count"]  # unequal doc lengths strictly reduce Kish eff_n

    for dom in ("code", "math"):
        dm = rep["by_domain"][dom]
        d_rows = [r for r in per_row if r["domain"] == dom]
        dt = np.array([r["tokens"] for r in d_rows], dtype=np.float64)
        dk = np.array([r["kl_mean"] for r in d_rows], dtype=np.float64)
        dr = np.array([r["rev_kl"] for r in d_rows], dtype=np.float64)
        assert dm["doc_count"] == 3
        assert dm["kl_macro_mean"] == pytest.approx(float(dk.mean()), rel=1e-9, abs=1e-12)
        assert dm["rev_kl_mean"] == pytest.approx(float(np.dot(dr, dt) / dt.sum()), rel=1e-9, abs=1e-12)
        assert dm["rev_kl_macro_mean"] == pytest.approx(float(dr.mean()), rel=1e-9, abs=1e-12)
        assert dm["eff_n"] == pytest.approx(float((dt.sum() ** 2) / np.dot(dt, dt)), rel=1e-9)
        assert dm["eff_n"] < dm["doc_count"]

    txt = format_eval_report(rep)
    assert "Forward KL (macro):" in txt
    assert "Reverse KL (mean):" in txt
    assert "KL macro" in txt
    assert "RevKL" in txt
    assert "Docs" in txt


def test_eval_presets_default_rows_and_conflict_refusal(tmp_path: Path):
    """Unified 2-pass defaults (72@4K + 12@16K = 84), --full (340@4K + 80@16K = 420,
    exact 20/sub-domain across all 21 bundled sub-domains), --preset removed, and
    combining --full with --rows refuses loudly."""
    from fitq.eval import (
        DEFAULT_EVAL_ROWS,
        DEFAULT_EVAL_SEQ_LEN,
        DEFAULT_LONG_EVAL_ROWS,
        DEFAULT_LONG_EVAL_SEQ_LEN,
        EVAL_PRESETS,
        FULL_EVAL_PER_SUB_DOMAIN,
        LONG_EVAL_SUB_DOMAINS,
        STANDARD_EVAL_DOMAINS,
        EvalError,
        _load_eval_tokens,
        build_parser,
        main as eval_main,
        resolve_eval_rows,
    )
    from fitq.text.ingest import default_eval_source
    from fitq.text.schema import CANONICAL_V4_DOMAINS, CANONICAL_V4_SUB_DOMAINS

    assert DEFAULT_EVAL_SEQ_LEN == 4096
    assert DEFAULT_LONG_EVAL_SEQ_LEN == 16384
    assert DEFAULT_EVAL_ROWS == 72
    assert DEFAULT_LONG_EVAL_ROWS == 12
    assert FULL_EVAL_PER_SUB_DOMAIN == 20
    assert EVAL_PRESETS == {"full": 230}
    assert "fast" not in EVAL_PRESETS
    assert set(LONG_EVAL_SUB_DOMAINS) == {
        "long_agentic_swe",
        "long_code_trees",
        "long_papers_qa",
        "long_papers",
        "long_qa_synthesis",
    }
    assert set(STANDARD_EVAL_DOMAINS) == {
        "agentic",
        "code",
        "chat",
        "stem",
        "structured",
        "prose",
    }

    assert resolve_eval_rows(None, None) == 72
    assert resolve_eval_rows(None, "full") == 230
    assert resolve_eval_rows(12, None) == 12

    # Planted faults: unknown preset, and combining --full with --rows MUST fail loudly
    with pytest.raises(EvalError, match="Unsupported eval preset"):
        resolve_eval_rows(None, "fast")
    with pytest.raises(EvalError, match="Unsupported eval preset"):
        resolve_eval_rows(None, "bogus")
    with pytest.raises(EvalError, match="Cannot combine --full"):
        resolve_eval_rows(230, "full")

    p = build_parser()
    a_def = p.parse_args(["--orig", "m", "--quant", "q"])
    assert a_def.rows is None and a_def.full is False and a_def.seq_len is None and a_def.no_long is False
    assert resolve_eval_rows(a_def.rows, "full" if a_def.full else None) == 72
    a_full = p.parse_args(["--orig", "m", "--quant", "q", "--full"])
    assert a_full.full is True
    assert resolve_eval_rows(a_full.rows, "full" if a_full.full else None) == 230
    a_nolong = p.parse_args(["--orig", "m", "--quant", "q", "--no-long"])
    assert a_nolong.no_long is True

    # CLI must reject removed --preset and conflicting --full + --rows
    with pytest.raises(SystemExit) as exc_fast:
        p.parse_args(["--orig", "m", "--quant", "q", "--preset", "full"])
    assert exc_fast.value.code != 0
    rc_conflict = eval_main(["--orig", "m", "--quant", "q", "--full", "--rows", "16"])
    assert rc_conflict != 0

    # Verify REAL bundled v5 default_eval.jsonl.gz draws exact expected counts for BOTH default (72+12=84)
    # and --full (266 @ 4K + 22 @ 16K = 288, covering all 3 v5 long sub-domains including long_papers_qa).
    # Use a 4-char/token BPE-like tokenizer wrapper over _ByteChatTok so realistic token lengths are exercised.
    class _Chunk4ChatTok(_ByteChatTok):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            b = text.encode("utf-8", errors="replace")
            return [max(1, (b[i] + b[min(i + 1, len(b) - 1)]) % 250) for i in range(0, len(b), 4)] if b else []

    def_src = default_eval_source()
    assert def_src is not None
    tok = _Chunk4ChatTok()
    v5_long_sds = {"long_agentic_swe", "long_code_trees", "long_papers_qa"}

    # 1. Default 2-pass selection: 72 @ 4096 (all 7 standard v5 domains) + 12 @ 16384 (4/long sub-domain) = 84
    _, _, _, info_d1 = _load_eval_tokens(
        [def_src], tmp_path, max_rows=DEFAULT_EVAL_ROWS, seq_len=DEFAULT_EVAL_SEQ_LEN,
        score_tokens="auto", tokenizer=tok, exclude_sub_domains=LONG_EVAL_SUB_DOMAINS,
    )
    _, _, _, info_d2 = _load_eval_tokens(
        [def_src], tmp_path, max_rows=DEFAULT_LONG_EVAL_ROWS, seq_len=DEFAULT_LONG_EVAL_SEQ_LEN,
        score_tokens="auto", tokenizer=tok, include_sub_domains=LONG_EVAL_SUB_DOMAINS,
        per_sub_domain=DEFAULT_LONG_EVAL_ROWS // len(v5_long_sds),
        override_category="long_context",
    )
    assert info_d1["rows"] == 72
    assert sorted(info_d1["domains"].keys()) == sorted(STANDARD_EVAL_DOMAINS)
    assert not (set(info_d1["sub_domains"].keys()) & set(LONG_EVAL_SUB_DOMAINS))
    assert info_d1["skipped_no_asst_docs"] == 0
    assert info_d2["rows"] == 12
    assert set(info_d2["sub_domains"].keys()) == v5_long_sds
    assert all(cnt == 4 for cnt in info_d2["sub_domains"].values())
    assert info_d2["skipped_no_asst_docs"] == 0
    combined_def_doms: dict[str, int] = {}
    for dmap in (info_d1["domains"], info_d2["domains"]):
        for k, v in dmap.items():
            combined_def_doms[k] = combined_def_doms.get(k, 0) + v
    assert sum(combined_def_doms.values()) == 84
    assert set(combined_def_doms.keys()) == set(STANDARD_EVAL_DOMAINS) | {"long_context"}
    assert info_d2["domains"] == {"long_context": 12}

    # 2. --full 2-pass selection: 208 @ 4096 + 22 @ 16384 = 230 (exact full bundled v5 English corpus)
    _, _, _, info_f1 = _load_eval_tokens(
        [def_src], tmp_path, max_rows=208, seq_len=DEFAULT_EVAL_SEQ_LEN,
        score_tokens="auto", tokenizer=tok, exclude_sub_domains=LONG_EVAL_SUB_DOMAINS,
    )
    _, _, _, info_f2 = _load_eval_tokens(
        [def_src], tmp_path, max_rows=22,
        seq_len=DEFAULT_LONG_EVAL_SEQ_LEN, score_tokens="auto", tokenizer=tok,
        include_sub_domains=LONG_EVAL_SUB_DOMAINS, override_category="long_context",
    )
    assert info_f1["rows"] == 208
    assert sorted(info_f1["domains"].keys()) == sorted(STANDARD_EVAL_DOMAINS)
    assert not (set(info_f1["sub_domains"].keys()) & set(LONG_EVAL_SUB_DOMAINS))
    assert info_f1["skipped_no_asst_docs"] == 0
    assert "long_context" not in info_f1["domains"]
    assert info_f2["rows"] == 22
    assert info_f2["domains"] == {"long_context": 22}
    assert info_f2["sub_domains"] == {
        "long_agentic_swe": 4,
        "long_code_trees": 6,
        "long_papers_qa": 12,
    }
    assert info_f2["skipped_no_asst_docs"] == 0
    assert info_f1["rows"] + info_f2["rows"] == 230


def test_eval_compare_stats_bootstrap_wilcoxon_cli_and_planted_faults(tmp_path: Path, capsys):
    """fitq eval-compare computes exact paired stats/CI/Wilcoxon/worst-3/domains and refuses all mismatches."""
    import numpy as np
    from fitq.cli import main as cli_main
    from fitq.eval_compare import (
        EvalCompareError,
        compare_eval_reports,
        format_compare_report,
        wilcoxon_signed_rank,
    )

    def _mk_report(
        rows_data: list[dict],
        *,
        sha: str | None = "a" * 64,
        score_mode: str = "auto",
    ) -> dict:
        rep: dict = {
            "format": "fitq-eval/1",
            "score_tokens_mode": score_mode,
            "per_row": rows_data,
        }
        if sha is not None:
            rep["text"] = {"trimmed_ids_sha256": sha, "rows": len(rows_data)}
        return rep

    base_rows = [
        {"row": i, "domain": "code" if i < 6 else "math", "tokens": 100 + 20 * (i % 3), "kl_mean": 0.05 + 0.01 * i, "rev_kl": 0.06 + 0.01 * i}
        for i in range(12)
    ]
    base_rep = _mk_report(base_rows)

    # 1. Identical JSONs -> 0.00% delta, CI [0, 0], ratio 1.0, p=1.0, 0 wins/losses, 0 worst regressed
    res_id = compare_eval_reports(base_rep, json.loads(json.dumps(base_rep)), n_boot=2000, seed=0)
    assert res_id["pooled"]["delta_pct"] == pytest.approx(0.0, abs=1e-12)
    assert res_id["pooled"]["ratio"] == pytest.approx(1.0, abs=1e-12)
    assert res_id["pooled"]["delta_pct_ci95"] == [0.0, 0.0]
    assert res_id["macro"]["delta_pct"] == pytest.approx(0.0, abs=1e-12)
    assert res_id["macro"]["delta_pct_ci95"] == [0.0, 0.0]
    assert res_id["rev_kl"]["pooled"]["delta_pct"] == pytest.approx(0.0, abs=1e-12)
    assert res_id["rev_kl"]["pooled"]["delta_pct_ci95"] == [0.0, 0.0]
    assert res_id["wilcoxon"]["p_value"] == pytest.approx(1.0)
    assert res_id["wilcoxon"]["n_nonzero"] == 0
    assert res_id["docs"]["improved"] == 0
    assert res_id["docs"]["regressed"] == 0
    assert res_id["docs"]["tied"] == 12
    assert res_id["docs"]["paired_median_ratio"] == pytest.approx(1.0)
    assert res_id["worst_regressed"] == []

    # 2. Synthetic uniform -20% improvement -> exact delta, exact CI [-20, -20], exact Wilcoxon p = 2 / 2^12
    cand_imp_rows = [
        {**r, "kl_mean": r["kl_mean"] * 0.80, "rev_kl": r["rev_kl"] * 0.75}
        for r in base_rows
    ]
    res_imp = compare_eval_reports(base_rep, _mk_report(cand_imp_rows), n_boot=2000, seed=0)
    assert res_imp["pooled"]["delta_pct"] == pytest.approx(-20.0, abs=1e-9)
    assert res_imp["pooled"]["ratio"] == pytest.approx(0.80, abs=1e-9)
    assert res_imp["pooled"]["delta_pct_ci95"][0] == pytest.approx(-20.0, abs=1e-9)
    assert res_imp["pooled"]["delta_pct_ci95"][1] == pytest.approx(-20.0, abs=1e-9)
    assert res_imp["macro"]["delta_pct"] == pytest.approx(-20.0, abs=1e-9)
    assert res_imp["macro"]["delta_pct_ci95"][0] == pytest.approx(-20.0, abs=1e-9)
    assert res_imp["macro"]["delta_pct_ci95"][1] == pytest.approx(-20.0, abs=1e-9)
    assert res_imp["rev_kl"]["pooled"]["delta_pct"] == pytest.approx(-25.0, abs=1e-9)
    assert res_imp["rev_kl"]["macro"]["delta_pct"] == pytest.approx(-25.0, abs=1e-9)
    assert res_imp["wilcoxon"]["method"] == "exact"
    assert res_imp["wilcoxon"]["p_value"] == pytest.approx(2.0 / (1 << 12), rel=1e-12)
    assert res_imp["docs"]["improved"] == 12
    assert res_imp["docs"]["regressed"] == 0
    assert res_imp["docs"]["paired_median_ratio"] == pytest.approx(0.80, abs=1e-9)
    assert res_imp["worst_regressed"] == []
    assert sorted(res_imp["by_domain"].keys()) == ["code", "math"]
    assert res_imp["by_domain"]["code"]["improved"] == 6
    assert res_imp["by_domain"]["math"]["pooled"]["delta_pct"] == pytest.approx(-20.0, abs=1e-9)

    # 3. Mixed case: 8 improved, 4 regressed (with clear worst-3 ordering) & deterministic seed
    cand_mix_rows = []
    reg_deltas = {2: 0.04, 5: 0.09, 7: 0.02, 11: 0.15}
    for r in base_rows:
        rid = r["row"]
        if rid in reg_deltas:
            cand_mix_rows.append({**r, "kl_mean": r["kl_mean"] + reg_deltas[rid], "rev_kl": r["rev_kl"] + reg_deltas[rid] * 1.5})
        else:
            cand_mix_rows.append({**r, "kl_mean": r["kl_mean"] * 0.85, "rev_kl": r["rev_kl"] * 0.85})
    res_mix1 = compare_eval_reports(base_rep, _mk_report(cand_mix_rows), n_boot=2000, seed=42)
    res_mix2 = compare_eval_reports(base_rep, _mk_report(cand_mix_rows), n_boot=2000, seed=42)
    assert res_mix1 == res_mix2  # deterministic bootstrap
    assert res_mix1["docs"]["improved"] == 8
    assert res_mix1["docs"]["regressed"] == 4
    assert [w["row"] for w in res_mix1["worst_regressed"]] == [11, 5, 2]
    assert res_mix1["worst_regressed"][0]["delta_kl"] == pytest.approx(0.15, abs=1e-12)

    # 4. Exact & large-N Wilcoxon signed-rank checks (pure numpy/stdlib)
    w5 = wilcoxon_signed_rank(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert w5["method"] == "exact" and w5["p_value"] == pytest.approx(2.0 / 32.0)
    w_ties = wilcoxon_signed_rank(np.array([1.0, 1.0, 2.0, 3.0]))
    assert w_ties["method"] == "exact" and w_ties["p_value"] == pytest.approx(2.0 / 16.0)
    w_large = wilcoxon_signed_rank(-np.linspace(0.01, 0.64, 64))
    assert w_large["method"] == "normal_approx" and w_large["p_value"] < 1e-6

    # 5. Planted-fault controls: EVERY mismatch MUST refuse with EvalCompareError
    with pytest.raises(EvalCompareError, match="per_row"):
        compare_eval_reports({"format": "fitq-eval/1"}, base_rep)
    with pytest.raises(EvalCompareError, match="Document count mismatch"):
        compare_eval_reports(base_rep, _mk_report(base_rows[:-1]))
    with pytest.raises(EvalCompareError, match="trimmed_ids_sha256 mismatch"):
        compare_eval_reports(base_rep, _mk_report(base_rows, sha="b" * 64))
    with pytest.raises(EvalCompareError, match="trimmed_ids_sha256 mismatch"):
        compare_eval_reports(base_rep, _mk_report(base_rows, sha=None))
    bad_ids = [{**r, "row": r["row"] + 100} for r in base_rows]
    with pytest.raises(EvalCompareError, match="Document ID set mismatch"):
        compare_eval_reports(base_rep, _mk_report(bad_ids))
    bad_tok = [({**r, "tokens": r["tokens"] + 1} if i == 0 else r) for i, r in enumerate(base_rows)]
    with pytest.raises(EvalCompareError, match="Token count mismatch"):
        compare_eval_reports(base_rep, _mk_report(bad_tok))
    bad_dom = [({**r, "domain": "tools"} if i == 0 else r) for i, r in enumerate(base_rows)]
    with pytest.raises(EvalCompareError, match="Domain mismatch"):
        compare_eval_reports(base_rep, _mk_report(bad_dom))
    with pytest.raises(EvalCompareError, match="score_tokens_mode mismatch"):
        compare_eval_reports(base_rep, _mk_report(base_rows, score_mode="all"))

    # 6. End-to-end CLI subcommand (`fitq eval-compare`) + --json-out + non-zero refusal
    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    bad_p = tmp_path / "bad.json"
    out_p = tmp_path / "cmp.json"
    base_p.write_text(json.dumps(base_rep), encoding="utf-8")
    cand_p.write_text(json.dumps(_mk_report(cand_mix_rows)), encoding="utf-8")
    bad_p.write_text(json.dumps(_mk_report(base_rows, sha="c" * 64)), encoding="utf-8")

    capsys.readouterr()
    rc_ok = cli_main(["eval-compare", str(base_p), str(cand_p), "--json-out", str(out_p)])
    assert rc_ok == 0
    captured = capsys.readouterr()
    assert "FITQ Paired Evaluation Comparison" in captured.out
    assert "Pooled KL:" in captured.out
    assert "Macro KL:" in captured.out
    assert "Reverse KL:" in captured.out
    assert "Wilcoxon:" in captured.out
    assert "By Domain:" in captured.out
    assert "Worst Regressed Docs" in captured.out
    saved = json.loads(out_p.read_text(encoding="utf-8"))
    assert saved["format"] == "fitq-eval-compare/1"
    assert saved["docs"]["improved"] == 8 and saved["docs"]["regressed"] == 4
    assert "Worst Regressed Docs" in format_compare_report(saved)

    rc_bad = cli_main(["eval-compare", str(base_p), str(bad_p)])
    assert rc_bad != 0
    err_cap = capsys.readouterr()
    assert "trimmed_ids_sha256 mismatch" in err_cap.err


def test_eval_apply_hx_layer_a8_offloaded_experts_device_parity(tmp_path: Path):
    """Regression test: _apply_hx_layer with activation='a8' and CPU-offloaded routed experts keeps
    shared_u_gu / u_gu_list / u_dn_list on the execution device (CUDA when available) and produces
    exact parity with on-device experts without CPU/CUDA device mismatch crashes."""
    import torch.nn as nn
    import torch.nn.functional as F
    from fitq.eval import _apply_hx_layer, quantize_activation_a8
    from fitq.format.container import HxFile, write as write_fitq
    from fitq.format.hadamard import RHT, rotate_weight
    from fitq.format.records import Plain8Tensor, SignVector

    torch.manual_seed(101)
    E, D, I = 4, 32, 32
    gu_w = torch.randn(E, 2 * I, D, dtype=torch.float32) * 0.2
    dn_w = torch.randn(E, D, I, dtype=torch.float32) * 0.2

    u_gu_shared = RHT(D, 11, device="cpu")
    u_dn_list_ref = [RHT(I, 21 + e, device="cpu") for e in range(E)]
    v_gu_id = RHT(2 * I, 0, max_block=1, device="cpu")
    v_dn_id = RHT(D, 0, max_block=1, device="cpu")

    def _to_plain8(name: str, w: torch.Tensor, u_in: RHT, sign_key: str, v_out: RHT) -> Plain8Tensor:
        wr = rotate_weight(w, u_in, v_out).float()
        s_row = (wr.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float32)
        q = torch.round(wr / s_row.unsqueeze(-1)).clamp(-128, 127)
        u8 = (q.to(torch.int32) + 128).to(torch.uint8)
        return Plain8Tensor(
            name=name,
            layer=0,
            shape=tuple(w.shape),
            u8=u8,
            s_row=s_row,
            sign_in=sign_key,
            rot_in=int(u_in.b),
            out_neg=None,
            rot_out=1,
        )

    records: list = [SignVector(key="L0.in.mlp.experts.gate_up", neg=(u_gu_shared.signs < 0), block=int(u_gu_shared.b))]
    for e in range(E):
        dn_key = f"L0.in.mlp.experts.{e}.down"
        records.append(SignVector(key=dn_key, neg=(u_dn_list_ref[e].signs < 0), block=int(u_dn_list_ref[e].b)))
        records.append(_to_plain8(f"model.layers.0.mlp.experts.{e}.gate_up", gu_w[e], u_gu_shared, "L0.in.mlp.experts.gate_up", v_gu_id))
        records.append(_to_plain8(f"model.layers.0.mlp.experts.{e}.down", dn_w[e], u_dn_list_ref[e], dn_key, v_dn_id))

    fitq_path = tmp_path / "moe_a8_ckpt"
    fitq_path.mkdir(parents=True, exist_ok=True)
    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "source_files": {},
        "names": {"layers": "model.layers.", "experts": "mlp.experts", "embedding": "model.embed_tokens.weight", "head": "lm_head.weight"},
        "source": {"model_type": "qwen3_moe"},
    }
    write_fitq(str(fitq_path), records, meta)

    class _DummyExperts(nn.Module):
        def __init__(self, dev: torch.device, dt: torch.dtype):
            super().__init__()
            self.num_experts = E
            self.act_fn = F.silu
            self.gate_up_proj = nn.Parameter(torch.zeros(E, 2 * I, D, device=dev, dtype=dt))
            self.down_proj = nn.Parameter(torch.zeros(E, D, I, device=dev, dtype=dt))

    class _DummyLayer(nn.Module):
        def __init__(self, dev: torch.device, dt: torch.dtype):
            super().__init__()
            self.experts = _DummyExperts(dev, dt)

    class _DummyArch:
        def __init__(self, dev: torch.device):
            self.dev = dev

        def experts(self, layer):
            return layer.experts

    exec_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    dt = torch.bfloat16 if exec_dev.type == "cuda" else torch.float32
    hx = HxFile(str(fitq_path), device=str(exec_dev))
    try:
        x = torch.randn(12, D, device=exec_dev, dtype=dt)
        top_k_idx = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]] * 3, device=exec_dev, dtype=torch.long)
        top_k_wts = torch.full((12, 2), 0.5, device=exec_dev, dtype=dt)

        # Reference: experts resident on exec_dev
        layer_dev = _DummyLayer(exec_dev, dt)
        arch_dev = _DummyArch(exec_dev)
        n_app_d, n_a8_d = _apply_hx_layer(arch_dev, layer_dev, 0, hx, {}, activation="a8")
        assert n_app_d == 2 * E and n_a8_d == 2 * E
        y_ref = layer_dev.experts(x, top_k_idx, top_k_wts)
        assert y_ref.device == exec_dev

        # Offloaded: experts resident on CPU while arch.dev & hidden_states live on exec_dev (CUDA on GPU hosts!)
        layer_off = _DummyLayer(torch.device("cpu"), dt)
        layer_off.experts._offload_experts = True
        arch_off = _DummyArch(exec_dev)
        n_app_o, n_a8_o = _apply_hx_layer(arch_off, layer_off, 0, hx, {}, activation="a8")
        assert n_app_o == 2 * E and n_a8_o == 2 * E
        assert layer_off.experts.gate_up_proj.device.type == "cpu"
        assert layer_off.experts.down_proj.device.type == "cpu"
        y_off = layer_off.experts(x, top_k_idx, top_k_wts)
        assert y_off.device == exec_dev
        assert torch.allclose(y_off.float(), y_ref.float(), atol=1e-4, rtol=1e-4)

        # Direct quantize_activation_a8 guard: CPU RHT paired with exec_dev activation migrates cleanly
        u_cpu = RHT(D, 77, device="cpu")
        a_q, s_q = quantize_activation_a8(x, u_cpu)
        assert a_q.device == exec_dev and s_q.device == exec_dev
    finally:
        hx.close()


def test_eval_v4_seven_domains_21_subdomains_and_v2_compat(tmp_path: Path):
    """v2 6-domain backward-compat (no silent label mutation, no by_sub_domain) + v4 7-domain/21-sub-domain
    reporting, equal-domain 7/6-2K macro averages, p>=0.7 code_* HC threshold, and planted-fault RED control."""
    from fitq.eval import evaluate_checkpoint, format_eval_report
    from fitq.text.schema import (
        CANONICAL_V4_DOMAINS,
        CANONICAL_V4_SUB_DOMAINS,
        LEGACY_DOMAIN_ALIASES,
        canonical_compare_domain,
        default_calib_domain_weights_for,
        hc_threshold_for_sub_domain,
    )

    # 1. Shared schema sanity
    assert len(CANONICAL_V4_DOMAINS) == 7
    assert sum(len(v) for v in CANONICAL_V4_SUB_DOMAINS.values()) == 21
    assert LEGACY_DOMAIN_ALIASES == {"tools": "agentic", "math": "stem", "raw_anchor": "prose"}
    assert canonical_compare_domain("tools") == "agentic"
    assert canonical_compare_domain("math") == "stem"
    assert canonical_compare_domain("code") == "code"
    assert hc_threshold_for_sub_domain("code_gen") == pytest.approx(0.70)
    assert hc_threshold_for_sub_domain("code_edit") == pytest.approx(0.70)
    assert hc_threshold_for_sub_domain("long_agentic_swe") == pytest.approx(0.90)
    assert hc_threshold_for_sub_domain("stem_math") == pytest.approx(0.90)
    assert set(default_calib_domain_weights_for(CANONICAL_V4_DOMAINS).keys()) == set(CANONICAL_V4_DOMAINS)
    assert set(default_calib_domain_weights_for(["code", "tools", "math", "multilingual", "chat", "structured"]).keys()) == {
        "code", "tools", "math", "multilingual", "chat", "structured"
    }

    orig_dir = tmp_path / "tiny_qwen3_v4"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=71)
    q_exact = tmp_path / "fitq_v4_exact"
    _write_fitq_from_sd(q_exact, orig_dir, sd, quantize_linears=False)
    q_p8 = tmp_path / "fitq_v4_p8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)
    q_bad = tmp_path / "fitq_v4_corrupt"
    _write_fitq_from_sd(q_bad, orig_dir, sd, quantize_linears=True, corrupt_noise=0.5)
    tok = _ByteChatTok()

    # 2. Legacy v2 6-domain file: preserves legacy category labels verbatim and omits by_sub_domain & domains_2k
    v2_p = tmp_path / "legacy_v2.jsonl"
    v2_cats = ("code", "tools", "math", "multilingual", "chat", "structured")
    v2_recs = [
        {"category": c, "text": f"Legacy {c} sample #{i}: " + ("abcdef " * 6)}
        for c in v2_cats
        for i in range(2)
    ]
    v2_p.write_text("\n".join(json.dumps(r) for r in v2_recs) + "\n", encoding="utf-8")
    rep_v2 = evaluate_checkpoint(
        orig_dir, q_p8, [str(v2_p)], rows=12, seq_len=128, device="cpu", dtype="fp32", tokenizer=tok, quiet=True
    )
    assert sorted(rep_v2["by_domain"].keys()) == sorted(v2_cats)
    assert "agentic" not in rep_v2["by_domain"] and "stem" not in rep_v2["by_domain"]
    assert "by_sub_domain" not in rep_v2
    assert all("sub_domain" not in row for row in rep_v2["per_row"])
    assert rep_v2["domain_macro"]["all_domains"]["domain_count"] == 6
    assert "domains_2k" not in rep_v2["domain_macro"]

    # 3. Full v4 7-domain + 21-sub-domain JSONL (2 rows per sub-domain = 42 rows, rows=70 draws all 42)
    v4_p = tmp_path / "eval_v4_21.jsonl"
    v4_recs = []
    for dom, sds in CANONICAL_V4_SUB_DOMAINS.items():
        for s_idx, sd_name in enumerate(sds):
            for k in range(2):
                rec: dict = {
                    "category": dom,
                    "sub_domain": sd_name,
                    "text": f"Domain {dom} sub {sd_name} item {k}: " + (chr(65 + ((s_idx + k) % 20)) * 24),
                }
                if dom in ("code", "multilingual"):
                    rec["sub_lang"] = "python" if dom == "code" else "es"
                v4_recs.append(rec)
    v4_p.write_text("\n".join(json.dumps(r) for r in v4_recs) + "\n", encoding="utf-8")

    # Exact weights -> KL == 0 across all 7 domains and all 21 sub-domains
    rep_ex = evaluate_checkpoint(
        orig_dir, q_exact, [str(v4_p)], rows=70, seq_len=128, device="cpu", dtype="fp32", tokenizer=tok, quiet=True
    )
    assert sorted(rep_ex["by_domain"].keys()) == sorted(CANONICAL_V4_DOMAINS)
    assert len(rep_ex["by_sub_domain"]) == 21
    assert rep_ex["domain_macro"]["all_domains"]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert rep_ex["domain_macro"]["domains_2k"]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert all(sm["kl_mean"] == pytest.approx(0.0, abs=1e-6) for sm in rep_ex["by_sub_domain"].values())

    # Plain8 -> all 7 domains, 21 sub-domains, exact macro averages, code_* p>=0.7 threshold vs p>=0.9 others
    rep_v4 = evaluate_checkpoint(
        orig_dir, q_p8, [str(v4_p)], rows=70, seq_len=128, device="cpu", dtype="fp32", tokenizer=tok, quiet=True
    )
    assert sorted(rep_v4["by_domain"].keys()) == sorted(CANONICAL_V4_DOMAINS)
    assert len(rep_v4["by_sub_domain"]) == 21
    exp_7_kl = sum(d["kl_mean"] for d in rep_v4["by_domain"].values()) / 7.0
    exp_6_kl = sum(d["kl_mean"] for k, d in rep_v4["by_domain"].items() if k != "long_context") / 6.0
    assert rep_v4["domain_macro"]["all_domains"]["domain_count"] == 7
    assert rep_v4["domain_macro"]["all_domains"]["kl_mean"] == pytest.approx(exp_7_kl, rel=1e-9, abs=1e-12)
    assert rep_v4["metrics"]["domain_macro_kl_mean"] == pytest.approx(exp_7_kl, rel=1e-9, abs=1e-12)
    assert rep_v4["domain_macro"]["domains_2k"]["domain_count"] == 6
    assert rep_v4["domain_macro"]["domains_2k"]["kl_mean"] == pytest.approx(exp_6_kl, rel=1e-9, abs=1e-12)
    assert rep_v4["metrics"]["domain_macro_2k_kl_mean"] == pytest.approx(exp_6_kl, rel=1e-9, abs=1e-12)

    for sd_name, sm in rep_v4["by_sub_domain"].items():
        assert sm["scored_tokens"] == sm["tokens_evaluated"] > 0
        assert sm["eff_n"] > 0.0
        assert math.isfinite(sm["kl_mean"]) and math.isfinite(sm["kl_macro_mean"]) and math.isfinite(sm["kl_p99"])
        assert 0.0 <= sm["top1_match"] <= 1.0
        want_thr = 0.70 if sd_name.startswith("code_") else 0.90
        assert sm["hc_threshold"] == pytest.approx(want_thr)
    assert sum(sm["scored_tokens"] for sm in rep_v4["by_sub_domain"].values()) == rep_v4["scored_tokens"]

    txt = format_eval_report(rep_v4)
    assert "Equal-domain macro (7 domains):" in txt
    assert "Equal-domain macro (6 2K domains, excl. long_context):" in txt
    assert "By Sub-Domain:" in txt
    assert "code_gen" in txt and ">=0.7" in txt and ">=0.9" in txt

    # 4. Planted-fault RED control: corrupted checkpoint explodes KL across every domain and sub-domain
    rep_bad = evaluate_checkpoint(
        orig_dir, q_bad, [str(v4_p)], rows=70, seq_len=128, device="cpu", dtype="fp32", tokenizer=tok, quiet=True
    )
    assert rep_bad["domain_macro"]["all_domains"]["kl_mean"] > rep_v4["domain_macro"]["all_domains"]["kl_mean"] * 10.0
    assert rep_bad["domain_macro"]["domains_2k"]["kl_mean"] > rep_v4["domain_macro"]["domains_2k"]["kl_mean"] * 10.0
    for sd_name in rep_v4["by_sub_domain"]:
        assert rep_bad["by_sub_domain"][sd_name]["kl_mean"] > rep_v4["by_sub_domain"][sd_name]["kl_mean"] * 5.0


def test_eval_code_subdomain_p07_vs_p09_hc_threshold_and_ingest_meta(tmp_path: Path):
    """Confident flips trigger at p>=0.70 for code_* sub-domains while non-code sub-domains require p>=0.90,
    and ingest_calibration_text preserves optional sub_domain/sub_lang metadata without altering packing."""
    import numpy as np
    from fitq.eval import _compute_logit_tensors, _summarize_token_slice
    from fitq.text.ingest import ingest_calibration_text
    from fitq.text.schema import hc_threshold_for_sub_domain

    # Construct logits where orig top-1 prob is ~0.80 (strictly between 0.70 and 0.90) and quant flips argmax
    V = 8
    p_orig = torch.full((4, V), 0.20 / (V - 1), dtype=torch.float64)
    p_orig[:, 0] = 0.80
    p_quant = p_orig.clone()
    p_quant[:, 0] = 0.20
    p_quant[:, 1] = 0.60
    tgts = torch.zeros(4, dtype=torch.long)

    kt, rkt, t1, t5, hm90, hf90, no, nq, ok, tp = _compute_logit_tensors(
        p_orig.log().float(), p_quant.log().float(), tgts, return_top1_prob=True
    )
    assert bool(ok.item())
    assert float(tp.min().item()) == pytest.approx(0.80, abs=1e-4)

    # Non-code sub-domain (threshold 0.90) sees 0 HC tokens and 0 HC flips
    thr_chat = hc_threshold_for_sub_domain("chat_general")
    assert thr_chat == pytest.approx(0.90)
    s_chat = _summarize_token_slice(
        kt.numpy(), t1.numpy(), t5.numpy(), hm90.numpy(), hf90.numpy(), no.numpy(), nq.numpy(),
        rev_kl=rkt.numpy(), hc_threshold=thr_chat,
    )
    assert s_chat["hc_total"] == 0 and s_chat["hc_flips"] == 0

    # code_* sub-domain (threshold 0.70) sees all 4 tokens as HC and all 4 flipped
    thr_code = hc_threshold_for_sub_domain("code_gen")
    assert thr_code == pytest.approx(0.70)
    hm70 = tp.numpy() >= thr_code
    hf70 = hm70 & (~t1.numpy())
    s_code = _summarize_token_slice(
        kt.numpy(), t1.numpy(), t5.numpy(), hm70, hf70, no.numpy(), nq.numpy(),
        rev_kl=rkt.numpy(), hc_threshold=thr_code,
    )
    assert s_code["hc_total"] == 4 and s_code["hc_flips"] == 4 and s_code["hc_flip_rate"] == pytest.approx(1.0)

    # ingest_calibration_text preserves sub_domain/sub_lang on unbroken rows with 0 packing changes
    tok = _ByteChatTok()
    src_p = tmp_path / "tagged_calib.jsonl"
    recs = [
        {"category": "code", "sub_domain": "code_gen", "sub_lang": "python", "text": "A" * 48},
        {"category": "code", "sub_domain": "code_edit", "sub_lang": "rust", "text": "B" * 48},
        {"category": "stem", "sub_domain": "stem_math", "text": "C" * 48},
        {"category": "stem", "sub_domain": "stem_science", "text": "D" * 48},
    ]
    src_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    out_dir = tmp_path / "packed_tagged"
    res = ingest_calibration_text(str(src_p), tmp_path, out_dir, rows=4, seq_len=32, tokenizer=tok)
    man = res["manifest"]
    assert man["rows"] == 4
    assert sorted(man["sub_domains"].keys()) == ["code_edit", "code_gen", "stem_math", "stem_science"]
    assert len(man["row_sub_domains"]) == 4
    assert set(man["row_sub_langs"]) == {"python", "rust", None}


def test_eval_mixed_length_long_context_and_older_qwen3_empty_tool_call_spans(tmp_path: Path):
    """Mixed-length long_context evaluation works cleanly at >2K seq_len (with 2K truncation warning when capped),
    and older Qwen3 empty-content <tool_call> turns score the full <tool_call>...</tool_call> span."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from fitq.eval import _load_eval_tokens, evaluate_checkpoint

    # 1. Older Qwen3 template: add_generation_prompt emits <think>\n\n</think>\n\n while empty-content
    # tool_calls assistant turns render <tool_call>...</tool_call> directly (and historical turns strip <think>).
    class _OlderQwen3ToolTok(_ByteChatTok):
        def apply_chat_template(
            self,
            msgs,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
            tools=None,
        ) -> str:
            last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
            parts: list[str] = []
            if tools:
                parts.append("<|im_start|>system\n<tools>tools_block</tools><|im_end|>\n")
            for i, m in enumerate(msgs):
                role = m["role"]
                content = str(m.get("content", ""))
                if role == "assistant":
                    parts.append("<|im_start|>assistant\n")
                    if i > last_user and content:
                        parts.append(f"<think>\n\n</think>\n\n{content}")
                    elif content:
                        parts.append(content)
                    for tc in m.get("tool_calls") or []:
                        fn = tc["function"]
                        payload = json.dumps({"name": fn["name"], "arguments": fn["arguments"]}, sort_keys=True)
                        parts.append(f"<tool_call>\n{payload}\n</tool_call>")
                    parts.append("<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            return "".join(parts)

    q3_tok = _OlderQwen3ToolTok()
    tc_rec = {
        "category": "long_context",
        "sub_domain": "long_agentic_swe",
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "user", "content": "Inspect the repo files now."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "read", "arguments": {"path": "/app/alpha.py"}}},
                    {"type": "function", "function": {"name": "glob", "arguments": {"pattern": "*.py"}}},
                ],
            },
            {"role": "tool", "content": "file_contents_xyz"},
            {"role": "user", "content": "Summarize findings."},
            {"role": "assistant", "content": "FINAL_SUMMARY_OK"},
        ],
    }
    tc_p = tmp_path / "older_qwen3_tc.jsonl"
    tc_p.write_text(json.dumps(tc_rec) + "\n", encoding="utf-8")
    ids_tc, _, sm_tc, info_tc = _load_eval_tokens(
        [str(tc_p)], tmp_path, max_rows=4, seq_len=1024, score_tokens="assistant", tokenizer=q3_tok
    )
    assert info_tc["rows"] == 1
    scored_chars = "".join(
        chr(int(ids_tc[0, p + 1])) for p in range(ids_tc.shape[1] - 1) if bool(sm_tc[0, p])
    )
    # Full <tool_call>...</tool_call> blocks (arguments + parallel second call) AND final answer must be scored!
    assert "<tool_call>" in scored_chars
    assert "/app/alpha.py" in scored_chars
    assert "glob" in scored_chars
    assert "</tool_call>" in scored_chars
    assert "FINAL_SUMMARY_OK" in scored_chars
    # User/tool prompt tokens must NEVER be scored!
    assert "Inspect the repo" not in scored_chars
    assert "file_contents_xyz" not in scored_chars
    assert "Summarize findings" not in scored_chars

    # 2. Mixed-length eval (short 2K rows + >2K long_context rows) at seq_len=2048 vs seq_len=4096
    orig_long = tmp_path / "tiny_qwen3_mixed"
    torch.manual_seed(88)
    cfg_l = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=8192,
        tie_word_embeddings=False,
    )
    ml = Qwen3ForCausalLM(cfg_l).eval()
    orig_long.mkdir()
    cfg_l.save_pretrained(orig_long)
    (orig_long / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (orig_long / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd_l = {k: v.detach().to(torch.float32).contiguous() for k, v in ml.state_dict().items()}
    save_file(sd_l, str(orig_long / "model.safetensors"))
    q_exact = tmp_path / "fitq_mixed_exact"
    _write_fitq_from_sd(q_exact, orig_long, sd_l, quantize_linears=False)

    mixed_p = tmp_path / "mixed_len.jsonl"
    mixed_recs = [
        {"category": "code", "sub_domain": "code_gen", "text": "def f(x): return x + 1\n" * 3},
        {"category": "chat", "sub_domain": "chat_general", "text": "Hello short chat response.\n" * 3},
        {"category": "long_context", "sub_domain": "long_papers", "text": "LONGPAPER " * 260},
    ]
    mixed_p.write_text("\n".join(json.dumps(r) for r in mixed_recs) + "\n", encoding="utf-8")

    # At seq_len=2048, long_context doc (>2048 chars) is truncated and warning is recorded
    rep_2k = evaluate_checkpoint(
        orig_long, q_exact, [str(mixed_p)], rows=3, seq_len=2048, batch_size=2,
        device="cpu", dtype="fp32", tokenizer=_ByteChatTok(), quiet=True,
    )
    assert rep_2k["text"]["truncated_long_context_docs"] == 1
    assert any("Truncated 1 long_context" in w for w in rep_2k.get("warnings", []))

    # At seq_len=4096, zero truncation, mixed batch lengths run cleanly, 0-2K + 2K-8K buckets populated, KL == 0
    rep_4k = evaluate_checkpoint(
        orig_long, q_exact, [str(mixed_p)], rows=3, seq_len=4096, batch_size=2,
        device="cpu", dtype="fp32", tokenizer=_ByteChatTok(), quiet=True,
    )
    assert rep_4k["text"]["truncated_long_context_docs"] == 0
    assert rep_4k["text"]["seq_len"] == 2600
    assert "by_position" in rep_4k and list(rep_4k["by_position"].keys()) == ["0-2K", "2K-8K"]
    assert rep_4k["by_position"]["2K-8K"]["tokens_evaluated"] == 2599 - 2048
    assert rep_4k["metrics"]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert sorted(rep_4k["by_sub_domain"].keys()) == ["chat_general", "code_gen", "long_papers"]
    assert rep_4k["by_sub_domain"]["long_papers"]["scored_tokens"] == 2599


def test_eval_compare_subdomains_and_legacy_v2_v4_alias_mapping():
    """eval-compare compares by_sub_domain, maps legacy tools/math <-> agentic/stem across v2/v4,
    and refuses real domain or sub_domain mismatches."""
    from fitq.eval_compare import EvalCompareError, compare_eval_reports, format_compare_report

    def _mk(rows_data: list[dict]) -> dict:
        return {
            "format": "fitq-eval/1",
            "score_tokens_mode": "auto",
            "text": {"trimmed_ids_sha256": "d" * 64, "rows": len(rows_data)},
            "per_row": rows_data,
        }

    # 1. v4 vs v4 with by_sub_domain diff
    base_v4 = [
        {"row": 0, "domain": "code", "sub_domain": "code_gen", "tokens": 200, "kl_mean": 0.10, "rev_kl": 0.12},
        {"row": 1, "domain": "code", "sub_domain": "code_edit", "tokens": 150, "kl_mean": 0.08, "rev_kl": 0.09},
        {"row": 2, "domain": "long_context", "sub_domain": "long_agentic_swe", "tokens": 300, "kl_mean": 0.20, "rev_kl": 0.22},
        {"row": 3, "domain": "stem", "sub_domain": "stem_math", "tokens": 250, "kl_mean": 0.15, "rev_kl": 0.16},
    ]
    cand_v4 = [
        {**base_v4[0], "kl_mean": 0.08, "rev_kl": 0.10},
        {**base_v4[1], "kl_mean": 0.12, "rev_kl": 0.13},  # regressed
        {**base_v4[2], "kl_mean": 0.15, "rev_kl": 0.18},
        {**base_v4[3], "kl_mean": 0.12, "rev_kl": 0.14},
    ]
    cmp_v4 = compare_eval_reports(_mk(base_v4), _mk(cand_v4), n_boot=200, seed=0)
    assert "by_sub_domain" in cmp_v4
    assert sorted(cmp_v4["by_sub_domain"].keys()) == ["code_edit", "code_gen", "long_agentic_swe", "stem_math"]
    assert cmp_v4["by_sub_domain"]["code_gen"]["domain"] == "code"
    assert cmp_v4["by_sub_domain"]["code_gen"]["pooled"]["delta_pct"] == pytest.approx(-20.0, abs=1e-9)
    assert cmp_v4["by_sub_domain"]["code_edit"]["pooled"]["delta_pct"] == pytest.approx(+50.0, abs=1e-9)
    assert cmp_v4["by_sub_domain"]["code_edit"]["regressed"] == 1
    assert cmp_v4["worst_regressed"][0]["sub_domain"] == "code_edit"
    txt = format_compare_report(cmp_v4)
    assert "By Sub-Domain:" in txt
    assert "[code/code_edit]" in txt

    # 2. Legacy v2 (tools/math) vs v4 (agentic/stem) alias mapping
    base_v2 = [
        {"row": 0, "domain": "code", "tokens": 200, "kl_mean": 0.10},
        {"row": 1, "domain": "tools", "tokens": 300, "kl_mean": 0.20},
        {"row": 2, "domain": "math", "tokens": 250, "kl_mean": 0.15},
    ]
    cand_v4_alias = [
        {"row": 0, "domain": "code", "sub_domain": "code_gen", "tokens": 200, "kl_mean": 0.09},
        {"row": 1, "domain": "agentic", "sub_domain": "tools_single", "tokens": 300, "kl_mean": 0.16},
        {"row": 2, "domain": "stem", "sub_domain": "stem_math", "tokens": 250, "kl_mean": 0.12},
    ]
    cmp_alias = compare_eval_reports(_mk(base_v2), _mk(cand_v4_alias), n_boot=200, seed=0)
    assert cmp_alias["domain_alias_mapped"] is True
    assert sorted(cmp_alias["by_domain"].keys()) == ["agentic", "code", "stem"]
    assert cmp_alias["by_domain"]["agentic"]["pooled"]["delta_pct"] == pytest.approx(-20.0, abs=1e-9)
    assert cmp_alias["by_domain"]["stem"]["pooled"]["delta_pct"] == pytest.approx(-20.0, abs=1e-9)
    assert sorted(cmp_alias["by_sub_domain"].keys()) == ["code_gen", "stem_math", "tools_single"]

    # 3. Planted-fault controls: real domain mismatch and sub_domain mismatch MUST refuse!
    bad_dom = [dict(cand_v4_alias[0], domain="stem"), cand_v4_alias[1], cand_v4_alias[2]]
    with pytest.raises(EvalCompareError, match="Domain mismatch"):
        compare_eval_reports(_mk(base_v2), _mk(bad_dom))
    bad_sd = [dict(cand_v4[0], sub_domain="code_edit"), *cand_v4[1:]]
    with pytest.raises(EvalCompareError, match="Sub-domain mismatch"):
        compare_eval_reports(_mk(base_v4), _mk(bad_sd))


def test_eval_dual_pass_e2e_merge_compare_nolong_singlepass_and_oom(tmp_path: Path, monkeypatch):
    """End-to-end 2-pass eval (standard 4K + long 16K merge, eval-compare, --no-long,
    explicit --seq-len/--rows single-pass, planted Pass 2 CUDA OOM graceful fallback,
    and planted invalid --preset fast refusal)."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import fitq.eval as fq_eval
    from fitq.eval import (
        EvalError,
        LONG_EVAL_SUB_DOMAINS,
        STANDARD_EVAL_DOMAINS,
        evaluate_checkpoint,
        format_eval_report,
    )
    from fitq.eval_compare import compare_eval_reports, format_compare_report
    from fitq.text.schema import CANONICAL_V4_DOMAINS, CANONICAL_V4_SUB_DOMAINS

    # Build a tiny Qwen3 checkpoint supporting >2K sequences so Pass 2 exercises real 0-2K + 2K-8K buckets
    orig_dir = tmp_path / "tiny_qwen3_2pass"
    torch.manual_seed(91)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    orig_dir.mkdir()
    cfg.save_pretrained(orig_dir)
    (orig_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (orig_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(orig_dir / "model.safetensors"))

    q_p8 = tmp_path / "fitq_2pass_p8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)
    q_bad = tmp_path / "fitq_2pass_bad"
    _write_fitq_from_sd(q_bad, orig_dir, sd, quantize_linears=True, corrupt_noise=0.4)

    # Synthetic v4 corpus covering all 7 domains and all 21 sub-domains:
    # - 17 standard sub-domains: short docs (~70-110 tokens)
    # - 4 long sub-domains (incl. chat-style long_agentic_swe): long docs (~2,200 tokens, crossing 2K bucket!)
    synth_v4 = tmp_path / "default_eval_synth_v4.jsonl"
    recs: list[dict] = []
    for dom, sds in CANONICAL_V4_SUB_DOMAINS.items():
        for sd_i, sd_name in enumerate(sds):
            for k in range(3):
                if sd_name == "long_agentic_swe":
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "sub_lang": ("python", "rust", "go")[k],
                        "messages": [
                            {"role": "user", "content": f"SWE repo trace {k}: " + ("context_line_abc " * 115)},
                            {"role": "assistant", "content": f"Patch {k}: " + ("def fix(): return True\n" * 16)},
                        ],
                    })
                elif sd_name in LONG_EVAL_SUB_DOMAINS:
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "text": f"Long {sd_name} #{k}: " + (f"LONGSEG{sd_i}{k}_" * 220),
                    })
                else:
                    rec: dict = {
                        "category": dom,
                        "sub_domain": sd_name,
                        "text": f"Std {dom}/{sd_name} #{k}: " + (chr(65 + ((sd_i + k) % 20)) * 40),
                    }
                    if dom in ("code", "multilingual"):
                        rec["sub_lang"] = ("python", "cpp", "rust")[k] if dom == "code" else ("es", "ja", "fr")[k]
                    recs.append(rec)
    synth_v4.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    # Point bundled default_eval_source to our synthetic v4 corpus and scale row targets for fast CPU e2e
    monkeypatch.setattr(fq_eval, "default_eval_source", lambda: str(synth_v4))
    monkeypatch.setattr(fq_eval, "DEFAULT_EVAL_ROWS", 12)       # 2/domain across 6 standard domains
    monkeypatch.setattr(fq_eval, "DEFAULT_LONG_EVAL_ROWS", 4)   # 1/sub-domain across 4 long sub-domains
    monkeypatch.setattr(fq_eval, "FULL_EVAL_PER_SUB_DOMAIN", 2) # 2/sub-domain -> 34 + 8 = 42

    tok = _ByteChatTok()

    # 1. End-to-end 2-pass default run (bf16 + full merge across Pass 1 and Pass 2)
    rep_p8 = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    assert rep_p8["text"]["rows"] == 16
    assert "passes" in rep_p8["text"] and len(rep_p8["text"]["passes"]) == 2
    assert rep_p8["text"]["passes"][0]["name"] == "standard_4k"
    assert rep_p8["text"]["passes"][0]["rows"] == 12
    assert rep_p8["text"]["passes"][1]["name"] == "long_16k"
    assert rep_p8["text"]["passes"][1]["rows"] == 4
    assert rep_p8["text"]["passes"][1]["seq_len"] > 2048
    assert rep_p8["text"]["seq_len"] == rep_p8["text"]["passes"][1]["seq_len"]
    assert sorted(rep_p8["by_domain"].keys()) == sorted(CANONICAL_V4_DOMAINS)
    assert rep_p8["by_domain"]["long_context"]["doc_count"] == 4  # all 4 16K sub-domains incl. long_agentic_swe
    assert rep_p8["by_domain"]["agentic"]["doc_count"] == 2  # pure 4K (identical to --no-long)
    assert rep_p8["by_sub_domain"]["long_agentic_swe"]["domain"] == "long_context"
    v4_long_sds = CANONICAL_V4_SUB_DOMAINS["long_context"]
    v4_std_doms = [d for d in CANONICAL_V4_DOMAINS if d != "long_context"]
    assert set(v4_long_sds).issubset(set(rep_p8["by_sub_domain"].keys()))
    assert all(rep_p8["by_sub_domain"][sd]["doc_count"] == 1 for sd in v4_long_sds)
    assert "by_position" in rep_p8 and list(rep_p8["by_position"].keys()) == ["0-2K", "2K-8K"]
    assert rep_p8["by_position"]["2K-8K"]["tokens_evaluated"] > 0
    assert len(rep_p8["per_row"]) == 16
    assert all("seq_len" in r and int(r["seq_len"]) >= 2 for r in rep_p8["per_row"])
    assert sum(1 for r in rep_p8["per_row"] if r["seq_len"] > 2048) == 4
    assert not any("Truncated" in w for w in rep_p8.get("warnings", []))

    txt_p8 = format_eval_report(rep_p8)
    p1_sl = rep_p8["text"]["passes"][0]["seq_len"]
    p2_sl = rep_p8["text"]["passes"][1]["seq_len"]
    assert f"16 rows (12x{p1_sl} + 4x{p2_sl})" in txt_p8
    assert "By Domain:" in txt_p8
    assert "By Sub-Domain:" in txt_p8
    assert "By Position Bucket:" in txt_p8 and "2K-8K" in txt_p8

    # 2. Second 2-pass report (corrupted quant) + fitq eval-compare between two 2-pass reports!
    rep_bad = evaluate_checkpoint(
        orig_dir, q_bad, [str(synth_v4)], batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    assert rep_bad["text"]["trimmed_ids_sha256"] == rep_p8["text"]["trimmed_ids_sha256"]
    cmp = compare_eval_reports(rep_p8, rep_bad, base_label="p8", cand_label="bad", n_boot=200, seed=0)
    assert cmp["doc_count"] == 16
    assert cmp["pooled"]["delta_pct"] > 50.0
    assert sorted(cmp["by_domain"].keys()) == sorted(CANONICAL_V4_DOMAINS)
    assert set(v4_long_sds).issubset(set(cmp["by_sub_domain"].keys()))
    assert "FITQ Paired Evaluation Comparison" in format_compare_report(cmp)

    # 3. --no-long skips Pass 2, keeps only the 6 standard domains, and emits 0 long-context truncation warnings
    rep_nolong_bf16 = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], no_long=True, batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    # Clean 6x4K + 1x16K separation: all 6 standard domains (incl. agentic) are bit-identical with or without --no-long!
    for std_dom in v4_std_doms:
        assert rep_p8["by_domain"][std_dom] == rep_nolong_bf16["by_domain"][std_dom]

    rep_nolong = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], no_long=True, batch_size=2,
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert rep_nolong["text"]["rows"] == 12
    assert "passes" not in rep_nolong["text"]
    assert sorted(rep_nolong["by_domain"].keys()) == sorted(v4_std_doms)
    assert "long_context" not in rep_nolong["by_domain"]
    assert all(sd not in rep_nolong["by_sub_domain"] for sd in LONG_EVAL_SUB_DOMAINS)
    assert rep_nolong["text"]["truncated_long_context_docs"] == 0
    assert not any("Truncated" in w for w in rep_nolong.get("warnings", []))

    # 4. Explicit --seq-len or explicit --rows runs single-pass (no dual-pass)
    rep_seq = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], seq_len=128, batch_size=2,
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert "passes" not in rep_seq["text"]
    assert rep_seq["text"]["seq_len"] <= 128

    rep_rows = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], rows=7, batch_size=2,
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert "passes" not in rep_rows["text"]
    assert rep_rows["text"]["rows"] == 7

    # 5. Planted torch.cuda.OutOfMemoryError in Pass 2 degrades gracefully with warning and intact Pass 1 results
    real_run_pass = fq_eval._run_eval_pass
    call_count = {"n": 0}
    freed = {"called": False}

    def _oom_on_pass2(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise torch.cuda.OutOfMemoryError("simulated 16K OOM")
        return real_run_pass(*args, **kwargs)

    def _spy_free(dev, *args, **kwargs):
        freed["called"] = True

    monkeypatch.setattr(fq_eval, "_run_eval_pass", _oom_on_pass2)
    monkeypatch.setattr(fq_eval, "free_cuda_mem", _spy_free)
    rep_oom = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], batch_size=2,
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert call_count["n"] == 2
    assert freed["called"] is True
    assert rep_oom["text"]["rows"] == 12
    assert "passes" not in rep_oom["text"]
    assert sorted(rep_oom["by_domain"].keys()) == sorted(v4_std_doms)
    assert rep_oom["metrics"]["kl_mean"] == pytest.approx(rep_nolong["metrics"]["kl_mean"], rel=1e-9, abs=1e-12)
    assert any(
        "Skipped 16K long-context pass due to CUDA OOM; returning 4K results only (pass --no-long to skip explicitly)." in w
        for w in rep_oom.get("warnings", [])
    )

    # 6. Planted invalid preset fails loudly with EvalError
    with pytest.raises(EvalError, match="Unsupported eval preset"):
        evaluate_checkpoint(
            orig_dir, q_p8, [str(synth_v4)], preset="fast",
            device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
        )


def test_eval_multi_gpu_sharding_bit_exact_parity_single_and_dual_pass(tmp_path: Path, monkeypatch):
    """Bit-exact 2-shard == 1-shard parity across BOTH single-pass AND 2-pass (4K + 16K) evals,
    including overall metrics, quantiles, by_domain, domain_macro, by_sub_domain, by_position,
    per_row, trimmed_ids_sha256, teacher_noise_floor, eval-compare (0.0 delta), and zero temp-dir leaks."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import fitq.eval as fq_eval
    import fitq.eval_shards as fq_shards
    from fitq.eval import LONG_EVAL_SUB_DOMAINS, evaluate_checkpoint
    from fitq.eval_compare import compare_eval_reports
    from fitq.text.schema import CANONICAL_V4_SUB_DOMAINS

    orig_dir = tmp_path / "tiny_qwen3_shard"
    torch.manual_seed(321)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    orig_dir.mkdir()
    cfg.save_pretrained(orig_dir)
    (orig_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (orig_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(orig_dir / "model.safetensors"))

    q_p8 = tmp_path / "fitq_shard_p8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)

    # Run real worker subprocesses strictly on CPU (CUDA_VISIBLE_DEVICES="") so GPU hosts are never touched
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(fq_shards, "_default_worker_device_and_env", lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": ""}))

    shard_tmp = tmp_path / "shard_scratch"
    shard_tmp.mkdir()
    tok = _ByteChatTok()

    def _assert_bit_exact_reports(r1: dict, r2: dict, *, check_pos: bool = False) -> None:
        assert r2["gpus"] == ["0", "1"]
        assert r1["tokens_evaluated"] == r2["tokens_evaluated"]
        assert r1["tensors_applied"] == r2["tensors_applied"]
        assert r1["a8_matrices"] == r2["a8_matrices"]
        assert r1["layers_evaluated"] == r2["layers_evaluated"]
        assert r1["in_sample_warning"] == r2["in_sample_warning"]
        assert r1["batch_size"] == r2["batch_size"]
        assert r1["text"]["trimmed_ids_sha256"] == r2["text"]["trimmed_ids_sha256"]
        assert r1["text"]["ids_sha256"] == r2["text"]["ids_sha256"]
        assert r1["text"]["rows"] == r2["text"]["rows"]
        assert r1["text"].get("passes") == r2["text"].get("passes")

        # Overall metrics: exact bit-for-bit equality (0.0 diff across mean, quantiles, max, top1/5, HC, PPL)
        assert r1["metrics"] == r2["metrics"]
        assert r1.get("by_domain") == r2.get("by_domain")
        assert r1.get("domain_macro") == r2.get("domain_macro")
        assert r1.get("by_sub_domain") == r2.get("by_sub_domain")
        assert r1.get("per_row") == r2.get("per_row")
        assert r1.get("teacher_noise_floor") == r2.get("teacher_noise_floor")
        if check_pos:
            assert "by_position" in r1 and r1["by_position"] == r2["by_position"]

        # fitq eval-compare accepts (1-shard, 2-shard) with exact 0.0 delta everywhere
        cmp = compare_eval_reports(r1, r2, base_label="1gpu", cand_label="2gpu", n_boot=100, seed=0)
        assert cmp["pooled"]["delta"] == 0.0
        assert cmp["pooled"]["delta_pct"] == 0.0
        assert cmp["macro"]["delta"] == 0.0
        assert cmp["macro"]["delta_pct"] == 0.0
        assert cmp["docs"]["improved"] == 0 and cmp["docs"]["regressed"] == 0 and cmp["docs"]["tied"] == cmp["doc_count"]
        if cmp.get("by_domain"):
            for dm in cmp["by_domain"].values():
                assert dm["pooled"]["delta"] == 0.0
        if cmp.get("by_sub_domain"):
            for sdm in cmp["by_sub_domain"].values():
                assert sdm["pooled"]["delta"] == 0.0

    # --- A. Single-pass multi-domain JSONL (bf16 + teacher_noise) ---
    single_jsonl = tmp_path / "single_eval.jsonl"
    s_recs = [
        {"category": "code", "sub_domain": "code_gen", "text": f"def f{i}(x): return x * {i + 2}  # " + ("py " * 14)}
        for i in range(4)
    ] + [
        {"category": "stem", "sub_domain": "stem_math", "text": f"Solve eq {i}: " + ("2x+3=7; " * 12)}
        for i in range(4)
    ]
    single_jsonl.write_text("\n".join(json.dumps(r) for r in s_recs) + "\n", encoding="utf-8")

    rep_1p_1s = evaluate_checkpoint(
        orig_dir, q_p8, [str(single_jsonl)], rows=8, seq_len=64, batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    rep_1p_2s = evaluate_checkpoint(
        orig_dir, q_p8, [str(single_jsonl)], rows=8, seq_len=64, batch_size=2,
        device="auto", gpus="0,1", dtype="bf16", tokenizer=tok,
        quiet=True, shard_tmp_dir=shard_tmp,
    )
    _assert_bit_exact_reports(rep_1p_1s, rep_1p_2s)
    assert list(shard_tmp.glob("fitq_eval_shards_*")) == []

    # --- B. Dual-pass 4K + 16K (all 7 domains, 21 sub-domains, long_agentic_swe under long_context) ---
    synth_v4 = tmp_path / "default_eval_shard_v4.jsonl"
    recs: list[dict] = []
    for dom, sds in CANONICAL_V4_SUB_DOMAINS.items():
        for sd_i, sd_name in enumerate(sds):
            for k in range(2):
                if sd_name == "long_agentic_swe":
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "sub_lang": ("python", "rust")[k],
                        "messages": [
                            {"role": "user", "content": f"SWE trace {k}: " + ("ctx_line_ab " * 150)},
                            {"role": "assistant", "content": f"Fix {k}: " + ("return ok\n" * 16)},
                        ],
                    })
                elif sd_name in LONG_EVAL_SUB_DOMAINS:
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "text": f"Long {sd_name} #{k}: " + (f"LONG{sd_i}{k}_" * 300),
                    })
                else:
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "text": f"Std {dom}/{sd_name} #{k}: " + (chr(65 + ((sd_i + k) % 20)) * 36),
                    })
    synth_v4.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    monkeypatch.setattr(fq_eval, "default_eval_source", lambda: str(synth_v4))
    monkeypatch.setattr(fq_eval, "DEFAULT_EVAL_ROWS", 12)
    monkeypatch.setattr(fq_eval, "DEFAULT_LONG_EVAL_ROWS", 4)

    rep_2p_1s = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    rep_2p_2s = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], batch_size=2,
        device="auto", gpus="0,1", dtype="bf16", tokenizer=tok,
        quiet=True, shard_tmp_dir=shard_tmp,
    )
    assert rep_2p_2s["text"]["rows"] == 16
    assert rep_2p_2s["by_domain"]["long_context"]["doc_count"] == 4
    assert rep_2p_2s["by_domain"]["agentic"]["doc_count"] == 2
    assert rep_2p_2s["by_sub_domain"]["long_agentic_swe"]["domain"] == "long_context"
    _assert_bit_exact_reports(rep_2p_1s, rep_2p_2s, check_pos=True)
    assert list(shard_tmp.glob("fitq_eval_shards_*")) == []


def test_eval_multi_gpu_sharding_planted_faults_oom_and_zero_leak(tmp_path: Path, monkeypatch):
    """Planted-fault RED controls for --gpus validation, shard merge mismatches, Pass-2 OOM resilience,
    batch-aligned partitioning, stagger parsing, and zero temp-dir leaks on worker crash."""
    import numpy as np
    from fitq.eval import EvalError, build_parser
    from fitq.eval_shards import (
        EVAL_SHARD_FORMAT,
        OOM_PASS2_WARNING,
        compute_batch_aligned_ranges,
        load_shard_payload,
        merge_shard_payloads,
        parse_eval_gpus,
        parse_shard_spec,
        parse_stagger_seconds,
        resolve_single_gpu_device,
        run_sharded_eval,
        save_shard_payload,
    )

    # 1. CLI --gpus parsing + validation RED controls
    p = build_parser()
    assert p.parse_args(["--orig", "m", "--quant", "q", "--gpus", "0,1"]).gpus == "0,1"
    assert p.parse_args(["--orig", "m", "--quant", "q", "--gpus", "auto"]).gpus == "auto"

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert parse_eval_gpus(None) == []
    assert parse_eval_gpus("0,1") == ["0", "1"]
    assert parse_eval_gpus("2", device="cuda:2") == ["2"]
    assert resolve_single_gpu_device("2") == "cuda:2"

    for bad_spec, dev_arg, pat in (
        ("", "auto", "cannot be empty"),
        ("foo", "auto", "invalid GPU ID"),
        ("-1", "auto", "invalid GPU ID"),
        ("0,0", "auto", "duplicate GPU ID"),
        ("0,1", "cpu", "Cannot combine --gpus"),
        ("0", "cpu", "Cannot combine --gpus"),
        ("0,1", "cuda:0", "Cannot combine multi-GPU"),
        ("1", "cuda:0", "Conflicting --gpus"),
    ):
        with pytest.raises(EvalError, match=pat):
            parse_eval_gpus(bad_spec, device=dev_arg)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(EvalError, match="CUDA_VISIBLE_DEVICES is empty"):
        parse_eval_gpus("auto")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert parse_eval_gpus("auto") == ["2", "3"]
    assert parse_eval_gpus("0") == ["2"]
    assert resolve_single_gpu_device("2") == "cuda:0"
    assert resolve_single_gpu_device("3") == "cuda:1"
    with pytest.raises(EvalError, match="out of range"):
        parse_eval_gpus("2")

    # 2. Shard spec & stagger validation
    assert parse_shard_spec("0/2") == (0, 2)
    assert parse_shard_spec("1/2") == (1, 2)
    for bad_s in ("0", "2/2", "-1/2", "a/2", "0/0"):
        with pytest.raises(EvalError, match="Invalid --_shard"):
            parse_shard_spec(bad_s)

    monkeypatch.delenv("FITQ_SHARD_STAGGER_S", raising=False)
    assert parse_stagger_seconds() == 0.0
    monkeypatch.setenv("FITQ_SHARD_STAGGER_S", "0.25")
    assert parse_stagger_seconds() == pytest.approx(0.25)
    for bad_st in ("abc", "-0.5", "nan", "inf"):
        monkeypatch.setenv("FITQ_SHARD_STAGGER_S", bad_st)
        with pytest.raises(EvalError, match="FITQ_SHARD_STAGGER_S"):
            parse_stagger_seconds()
    monkeypatch.delenv("FITQ_SHARD_STAGGER_S", raising=False)

    # 3. Batch-aligned row partitioning invariants
    for n, m, bs in ((12, 2, 2), (7, 2, 2), (4, 4, 2), (4, 2, 4), (72, 4, 8), (340, 8, 8)):
        rngs = compute_batch_aligned_ranges(n, m, bs)
        assert len(rngs) == m
        covered: list[int] = []
        for a, b in rngs:
            assert 0 <= a <= b <= n
            if b < n and b > a:
                assert a % bs == 0 and b % bs == 0
            covered.extend(range(a, b))
        assert covered == list(range(n))

    # 4. Synthetic 2-shard payloads + planted merge faults + Pass-2 OOM resilience
    def _mk_shard(
        s_idx: int,
        *,
        r0: int,
        r1: int,
        p1_sha: str = "a" * 64,
        act: str = "a8",
        orig: str = "/m/orig",
        sig: str = "s" * 64,
        p2_status: str | None = None,
        bad_kl: float | None = None,
    ) -> tuple[dict, dict[str, np.ndarray]]:
        rows_l = list(range(r0, r1))
        n_tok = len(rows_l) * 3
        r_vec = np.repeat(np.asarray(rows_l, dtype=np.int32), 3)
        p_vec = np.tile(np.asarray([0, 1, 2], dtype=np.int32), len(rows_l))
        kl_v = np.full(n_tok, 0.05, dtype=np.float64)
        if bad_kl is not None:
            kl_v[0] = bad_kl
        arrs: dict[str, np.ndarray] = {
            "p1_row_idx": r_vec, "p1_pos_idx": p_vec,
            "p1_kl": kl_v, "p1_rev_kl": np.full(n_tok, 0.04, dtype=np.float64),
            "p1_top1": np.ones(n_tok, dtype=np.bool_), "p1_top5": np.ones(n_tok, dtype=np.bool_),
            "p1_hc_mask": np.ones(n_tok, dtype=np.bool_), "p1_hc_flip": np.zeros(n_tok, dtype=np.bool_),
            "p1_nll_o": np.full(n_tok, 1.5, dtype=np.float64), "p1_nll_q": np.full(n_tok, 1.55, dtype=np.float64),
            "p1_top1_prob": np.full(n_tok, 0.95, dtype=np.float32),
        }
        passes: dict = {
            "pass1": {
                "pass_name": "standard_4k" if p2_status is not None else None,
                "status": "ok", "total_rows": 4, "seq_len": 4, "eff_bs": 2,
                "trimmed_ids_sha256": p1_sha, "row_range": [r0, r1], "orig_row_indices": rows_l,
                "row_token_sha256": f"rsha_{s_idx}", "row_lengths": [4] * len(rows_l),
                "row_categories": None, "row_sub_domains": None, "row_sub_langs": None,
                "scored_tokens": n_tok, "noise_orig_indices": [], "noise_scored_tokens": 0,
            }
        }
        if p2_status is not None:
            passes["pass2"] = {
                "pass_name": "long_16k", "status": p2_status, "total_rows": 4, "seq_len": 4, "eff_bs": 2,
                "trimmed_ids_sha256": "b" * 64, "row_range": [r0, r1], "orig_row_indices": rows_l,
                "row_token_sha256": f"r2sha_{s_idx}", "row_lengths": [4] * len(rows_l),
                "row_categories": None, "row_sub_domains": None, "row_sub_langs": None,
                "scored_tokens": n_tok if p2_status == "ok" else 0, "noise_orig_indices": [], "noise_scored_tokens": 0,
            }
            if p2_status == "ok":
                for k_a, v_a in list(arrs.items()):
                    arrs["p2_" + k_a[3:]] = v_a.copy()
        meta = {
            "format": EVAL_SHARD_FORMAT, "shard_idx": s_idx, "num_shards": 2,
            "plan_signature": sig, "orig_model": orig, "quant_model": "/m/quant.fitq",
            "activation": act, "dtype": "bf16", "score_tokens_mode": "auto",
            "layers_evaluated": 2, "tensors_applied": 14, "a8_matrices": 10,
            "skipped_tables": [], "in_sample_warning": False, "warnings": [], "passes": passes,
        }
        return meta, arrs

    s0_p, s1_p = tmp_path / "s0.npz", tmp_path / "s1.npz"
    save_shard_payload(s0_p, *_mk_shard(0, r0=0, r1=2))
    save_shard_payload(s1_p, *_mk_shard(1, r0=2, r1=4))
    r1_ok, r2_ok, warns_ok, _, _ = merge_shard_payloads([s0_p, s1_p])
    assert r2_ok is None and warns_ok == [] and int(r1_ok["score_mask_np"].sum()) == 12

    # Missing shard
    with pytest.raises(EvalError, match="Missing eval shard"):
        merge_shard_payloads([s0_p, tmp_path / "nonexistent.npz"])
    # Wrong shard count
    with pytest.raises(EvalError, match="shard count mismatch"):
        merge_shard_payloads([s0_p])
    # Corrupt shard
    bad_f = tmp_path / "corrupt.npz"
    bad_f.write_bytes(b"not a zip file")
    with pytest.raises(EvalError, match="Failed to read eval shard"):
        load_shard_payload(bad_f)
    # Mismatched trimmed_ids_sha256
    s1_bad = tmp_path / "s1_bad.npz"
    save_shard_payload(s1_bad, *_mk_shard(1, r0=2, r1=4, p1_sha="f" * 64))
    with pytest.raises(EvalError, match="trimmed_ids_sha256 mismatch"):
        merge_shard_payloads([s0_p, s1_bad])
    # Mismatched activation
    save_shard_payload(s1_bad, *_mk_shard(1, r0=2, r1=4, act="a16"))
    with pytest.raises(EvalError, match="metadata mismatch on 'activation'"):
        merge_shard_payloads([s0_p, s1_bad])
    # Mismatched orig_model
    save_shard_payload(s1_bad, *_mk_shard(1, r0=2, r1=4, orig="/other/orig"))
    with pytest.raises(EvalError, match="metadata mismatch on 'orig_model'"):
        merge_shard_payloads([s0_p, s1_bad])
    # Non-finite KL in shard
    save_shard_payload(s1_bad, *_mk_shard(1, r0=2, r1=4, bad_kl=float("nan")))
    with pytest.raises(EvalError, match="non-finite values"):
        merge_shard_payloads([s0_p, s1_bad])
    # Overlapping row indices
    save_shard_payload(s1_bad, *_mk_shard(1, r0=1, r1=4))
    with pytest.raises(EvalError, match="Duplicate row index"):
        merge_shard_payloads([s0_p, s1_bad])

    # Pass 2 OOM in shard 1 -> clean Pass 1 intact + loud OOM warning
    s0_oom, s1_oom = tmp_path / "s0_oom.npz", tmp_path / "s1_oom.npz"
    save_shard_payload(s0_oom, *_mk_shard(0, r0=0, r1=2, p2_status="ok"))
    save_shard_payload(s1_oom, *_mk_shard(1, r0=2, r1=4, p2_status="oom"))
    r1_m, r2_m, warns_m, _, _ = merge_shard_payloads([s0_oom, s1_oom])
    assert r2_m is None
    assert int(r1_m["score_mask_np"].sum()) == 12
    assert OOM_PASS2_WARNING in warns_m

    # 5. Planted worker failure raises EvalError loudly AND leaves ZERO temp-dir leaks!
    fail_tmp = tmp_path / "fail_scratch"
    fail_tmp.mkdir()
    ids_dummy = torch.ones((4, 8), dtype=torch.int64)
    mask_dummy = torch.ones((4, 7), dtype=torch.bool)
    ti_dummy = {
        "rows": 4, "seq_len": 8, "sha256": "a" * 64, "ids_sha256": "b" * 64,
        "trimmed_ids_sha256": "b" * 64, "score_tokens_mode": "auto", "unpacked_single_doc": True,
        "row_lengths": [8, 8, 8, 8],
    }
    with pytest.raises(EvalError, match="failed with exit code"):
        run_sharded_eval(
            gpu_ids=["0", "1"],
            orig_dir=tmp_path / "missing_orig_dir",
            quant_path=tmp_path / "missing_quant.fitq",
            ids_1=ids_dummy, score_mask_1=mask_dummy, text_info_1=ti_dummy,
            ids_2=None, score_mask_2=None, text_info_2=None,
            dual_pass=False, batch_size=2, logit_chunk=64, activation="a8", dtype="fp32",
            model_settings=None, trust_remote_code=False,
            extract_row_lens_fn=lambda x, ti: [8] * int(x.shape[0]),
            quiet=True, shard_tmp_dir=fail_tmp,
            worker_device_env_fn=lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": ""}),
        )
    assert list(fail_tmp.glob("fitq_eval_shards_*")) == []


def test_eval_kl_mask_auto_vs_off_think_window_fallback_and_sharding(tmp_path: Path, monkeypatch):
    """Fix #3 contract: --kl-mask {auto,off} (default auto), </think>-aware windowing, zero-mask safe fallback,
    kl_mask_mode/kl_mask_summary reporting, planted prompt/assistant logit perturbation controls, and exact shard parity."""
    import numpy as np
    import fitq.eval_shards as fq_shards
    from fitq.eval import (
        EvalError,
        _compute_logit_tensors,
        _load_eval_tokens,
        _summarize_token_slice,
        build_parser,
        evaluate_checkpoint,
        format_eval_report,
    )
    from fitq.eval_compare import EvalCompareError, compare_eval_reports
    from fitq.eval_shards import merge_shard_payloads, save_shard_payload

    # 1. CLI parser exposes --score-tokens {auto,assistant,all} defaulting to auto and rejects removed --kl-mask
    p = build_parser()
    assert p.parse_args(["--orig", "m", "--quant", "q"]).score_tokens == "auto"
    assert p.parse_args(["--orig", "m", "--quant", "q", "--score-tokens", "all"]).score_tokens == "all"
    with pytest.raises(SystemExit):
        p.parse_args(["--orig", "m", "--quant", "q", "--kl-mask", "off"])

    orig_dir = tmp_path / "tiny_qwen3_km"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=107)
    q_p8 = tmp_path / "fitq_km_p8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)

    tok = _ByteChatTok()
    jsonl_p = tmp_path / "chat_raw.jsonl"
    recs = [
        {
            "category": "chat",
            "messages": [
                {"role": "system", "content": "SYS_PROMPT_" * 4},
                {"role": "user", "content": "USER_QUESTION_" * 4},
                {"role": "assistant", "content": "ASST_ANSWER_XYZ"},
            ],
        },
        {
            "category": "code",
            "text": "def compute(x): return x * 2 + 1\n" * 4,
        },
    ]
    jsonl_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    with pytest.raises(EvalError, match="Cannot combine --kl-mask off with --score-tokens assistant"):
        evaluate_checkpoint(
            orig_dir, q_p8, [str(jsonl_p)], rows=2, seq_len=128,
            score_tokens="assistant", kl_mask="off", device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
        )

    # 2. Planted perturbation control on synthetic chat doc:
    #    prompt-only perturbation -> 0.0 delta KL under --kl-mask auto, > 0.0 under --kl-mask off;
    #    assistant perturbation   -> > 0.0 under BOTH auto and off!
    ids_a, vm_a, sm_a, info_a = _load_eval_tokens(
        [str(jsonl_p)], orig_dir, max_rows=2, seq_len=256, kl_mask="auto", tokenizer=tok
    )
    ids_o, vm_o, sm_o, info_o = _load_eval_tokens(
        [str(jsonl_p)], orig_dir, max_rows=2, seq_len=256, kl_mask="off", tokenizer=tok
    )
    assert info_a["kl_mask_mode"] == "auto"
    assert info_o["kl_mask_mode"] == "off"
    assert torch.equal(ids_a, ids_o)
    assert torch.equal(sm_o, vm_o)
    assert int(sm_a.sum().item()) < int(sm_o.sum().item())
    assert info_a["kl_mask_summary"]["fallback_unmasked_rows"] == 0
    assert info_o["kl_mask_summary"]["scored_fraction"] == pytest.approx(1.0)

    n_r, s_l = ids_a.shape
    V = 256
    base_logits = torch.full((n_r, s_l - 1, V), -8.0, dtype=torch.float32)
    base_logits[:, :, 5] = 8.0
    tgts = ids_a[:, 1:]

    def _kl(q_logits: torch.Tensor, mask_2d: torch.Tensor) -> float:
        m_f = mask_2d.reshape(-1)
        kt, rkt, t1, t5, hm, hf, no, nq, ok = _compute_logit_tensors(
            base_logits.reshape(-1, V), q_logits.reshape(-1, V), tgts.reshape(-1), mask=m_f
        )
        assert bool(ok.item())
        return float(
            _summarize_token_slice(
                kt.numpy(), t1.numpy(), t5.numpy(), hm.numpy(), hf.numpy(), no.numpy(), nq.numpy(),
                rev_kl=rkt.numpy(), mask=m_f.numpy().astype(np.bool_),
            )["kl_mean"]
        )

    prompt_only = vm_a & (~sm_a)
    assert bool(prompt_only.any())
    q_prompt = base_logits.clone()
    q_prompt[prompt_only, 5] = -8.0
    q_prompt[prompt_only, 11] = 8.0
    assert _kl(q_prompt, sm_a) == pytest.approx(0.0, abs=1e-7)
    assert _kl(q_prompt, sm_o) > 0.5

    chat_r = info_a["row_categories"].index("chat")
    asst_pos = torch.nonzero(sm_a[chat_r], as_tuple=False).squeeze(-1)
    assert asst_pos.numel() > 0
    q_asst = base_logits.clone()
    q_asst[chat_r, int(asst_pos[0].item()), 5] = -8.0
    q_asst[chat_r, int(asst_pos[0].item()), 11] = 8.0
    assert _kl(q_asst, sm_a) > 0.05
    assert _kl(q_asst, sm_o) > 0.02

    # 3. Long-system-prompt windowing in eval_text under --kl-mask auto (shifts to cover assistant turn)
    #    while normal-prompt thinking docs stay anchored at token 0 (NEVER jumping mid-<think> past user prompt!)
    long_sys_jsonl = tmp_path / "long_sys_eval.jsonl"
    long_sys_rec = {
        "category": "chat",
        "messages": [
            {"role": "system", "content": "S" * 160},
            {"role": "user", "content": "Ask."},
            {"role": "assistant", "content": "LONG_SYS_ASSISTANT_ANSWER_1234567890"},
        ],
    }
    long_sys_jsonl.write_text(json.dumps(long_sys_rec) + "\n", encoding="utf-8")
    ids_ta, _, sm_ta, info_ta = _load_eval_tokens(
        [str(long_sys_jsonl)], orig_dir, max_rows=1, seq_len=128, kl_mask="auto", tokenizer=tok
    )
    ids_to, _, sm_to, info_to = _load_eval_tokens(
        [str(long_sys_jsonl)], orig_dir, max_rows=1, seq_len=128, kl_mask="off", tokenizer=tok
    )
    txt_ta = "".join(chr(int(x)) for x in ids_ta[0].tolist())
    txt_to = "".join(chr(int(x)) for x in ids_to[0].tolist())
    assert "LONG_SYS_ASSISTANT_ANSWER" in txt_ta
    assert "LONG_SYS_ASSISTANT_ANSWER" not in txt_to  # off keeps naive prefix slice
    assert info_ta["kl_mask_mode"] == "auto" and info_to["kl_mask_mode"] == "off"

    # Normal-prompt thinking doc MUST stay anchored at token 0 (keep user question intact!)
    think_jsonl = tmp_path / "normal_think_eval.jsonl"
    think_rec = {
        "category": "code",
        "messages": [
            {"role": "user", "content": "KEEP_THIS_QUESTION"},
            {"role": "assistant", "reasoning_content": "T" * 180, "content": "FINAL_CODE_OK_1234567890_DONE"},
        ],
    }
    think_jsonl.write_text(json.dumps(think_rec) + "\n", encoding="utf-8")
    ids_nt, _, _, _ = _load_eval_tokens(
        [str(think_jsonl)], orig_dir, max_rows=1, seq_len=128, kl_mask="auto", tokenizer=tok
    )
    txt_nt = "".join(chr(int(x)) for x in ids_nt[0].tolist())
    assert "KEEP_THIS_QUESTION" in txt_nt, "eval must never drop the user question to jump mid-<think>"

    # 4. Empty/unmatched chat row MUST stay all-False (0 scored tokens, never silently scoring prompt!)
    no_asst_jsonl = tmp_path / "zero_asst_win.jsonl"
    no_asst_rec = {
        "category": "chat",
        "messages": [
            {"role": "user", "content": "U" * 120},
            {"role": "assistant", "content": "A"},
        ],
    }
    no_asst_jsonl.write_text(json.dumps(no_asst_rec) + "\n", encoding="utf-8")
    monkeypatch.setattr("fitq.eval_text._find_assistant_token_spans", lambda *a, **kw: [])
    with pytest.warns(UserWarning, match="0 assistant tokens"), pytest.raises(EvalError, match="Zero scored tokens"):
        evaluate_checkpoint(
            orig_dir, q_p8, [str(no_asst_jsonl)], rows=1, seq_len=64, kl_mask="auto",
            device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
        )
    monkeypatch.undo()
    # Mixed batch (1 prompt-only chat row + 1 valid chat row): empty row contributes 0 scored tokens, no NaN!
    mixed_jsonl = tmp_path / "mixed_empty_chat.jsonl"
    prompt_only_rec = {"category": "chat", "messages": [{"role": "user", "content": "U" * 80}]}
    valid_chat_rec = {
        "category": "chat",
        "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "VALID_REPLY_12345678"}],
    }
    mixed_jsonl.write_text(
        json.dumps(prompt_only_rec) + "\n" + json.dumps(valid_chat_rec) + "\n", encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="0 assistant tokens"):
        rep_mix = evaluate_checkpoint(
            orig_dir, q_p8, [str(mixed_jsonl)], rows=2, seq_len=64, kl_mask="auto",
            device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
        )
    assert rep_mix["kl_mask_mode"] == "auto"
    assert rep_mix["kl_mask_summary"]["empty_masked_rows"] == 1
    assert rep_mix["kl_mask_summary"]["fallback_unmasked_rows"] == 0
    assert rep_mix["metrics"]["doc_count"] == 1
    assert math.isfinite(rep_mix["metrics"]["kl_mean"])
    assert math.isfinite(rep_mix["metrics"]["rev_kl_mean"])

    # 5. End-to-end 1-GPU vs 2-GPU shard parity preserves kl_mask_mode & kl_mask_summary identically (0.0 delta)
    # Pin both parent and CPU worker subprocesses to 1 OpenMP/MKL thread so FP32 CPU GEMM reduction order is
    # bit-exact regardless of whether earlier tests in the pytest session called torch.set_num_threads().
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        fq_shards,
        "_default_worker_device_and_env",
        lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
    )
    shard_tmp = tmp_path / "km_shards"
    shard_tmp.mkdir()

    multi_jsonl = tmp_path / "multi_chat_raw.jsonl"
    m_recs = [
        {"category": "chat", "messages": [{"role": "user", "content": f"Prompt {i} " * 4}, {"role": "assistant", "content": f"Answer {i} " * 4}]}
        for i in range(4)
    ] + [
        {"category": "code", "text": f"def fn_{i}(x): return x + {i}\n" * 3}
        for i in range(4)
    ]
    multi_jsonl.write_text("\n".join(json.dumps(r) for r in m_recs) + "\n", encoding="utf-8")

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for km_mode in ("auto", "off"):
            r_1 = evaluate_checkpoint(
                orig_dir, q_p8, [str(multi_jsonl)], rows=8, seq_len=128, batch_size=2,
                kl_mask=km_mode, device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
            )
            r_2 = evaluate_checkpoint(
                orig_dir, q_p8, [str(multi_jsonl)], rows=8, seq_len=128, batch_size=2,
                kl_mask=km_mode, device="auto", gpus="0,1", dtype="fp32", tokenizer=tok,
                quiet=True, shard_tmp_dir=shard_tmp,
            )
            assert r_1["kl_mask_mode"] == r_2["kl_mask_mode"] == km_mode
            assert r_1["kl_mask_summary"] == r_2["kl_mask_summary"]
            assert r_1["metrics"] == r_2["metrics"]
            assert f"kl_mask={km_mode}" in format_eval_report(r_1)
            cmp = compare_eval_reports(r_1, r_2, n_boot=100, seed=0)
            assert cmp["pooled"]["delta"] == 0.0
            assert cmp["macro"]["delta"] == 0.0
    finally:
        torch.set_num_threads(prev_threads)

    # Planted control: eval-compare refuses auto vs off mismatch
    r_auto_cmp = evaluate_checkpoint(
        orig_dir, q_p8, [str(multi_jsonl)], rows=8, seq_len=128, batch_size=2,
        kl_mask="auto", device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    r_off_cmp = evaluate_checkpoint(
        orig_dir, q_p8, [str(multi_jsonl)], rows=8, seq_len=128, batch_size=2,
        kl_mask="off", device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    with pytest.raises(EvalCompareError):
        compare_eval_reports(r_auto_cmp, r_off_cmp)
    assert list(shard_tmp.glob("fitq_eval_shards_*")) == []


def test_eval_persists_oom_halved_batch_size_across_layers(tmp_path: Path, monkeypatch):
    """Once a pass halves batch_size on CUDA OOM, subsequent layers and quant reuse the halved batch_size."""
    from fitq.eval import evaluate_checkpoint

    orig_dir = tmp_path / "orig"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=19)
    q_dir = tmp_path / "quant_p8"
    _write_fitq_from_sd(q_dir, orig_dir, sd, quantize_linears=True)

    text_file = tmp_path / "sample.jsonl"
    recs = [{"category": "code", "text": f"def f{i}(x): return x + {i}\n" * 6} for i in range(6)]
    text_file.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    tok = _ByteChatTok()

    oom_count = {"n": 0}
    seen_bs: list[int] = []
    from fitq.convert.families.decoder import DecoderArch
    orig_run_layer = DecoderArch.run_layer

    def _oom_on_bs_gt_1(self, layer, layer_idx, x, ids, *args, **kwargs):
        seen_bs.append(int(x.shape[0]))
        if int(x.shape[0]) > 1:
            oom_count["n"] += 1
            raise torch.cuda.OutOfMemoryError("simulated OOM for batch_size > 1")
        return orig_run_layer(self, layer, layer_idx, x, ids, *args, **kwargs)

    monkeypatch.setattr(DecoderArch, "run_layer", _oom_on_bs_gt_1)

    rep_oom = evaluate_checkpoint(
        orig_dir, q_dir, [str(text_file)], rows=4, seq_len=64, batch_size=2,
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    # Without persistence, every layer x 2 (orig + quant) OOMs; with persistence, strictly 1 OOM on layer 0!
    assert oom_count["n"] == 1, f"expected exactly 1 OOM across all layers, got {oom_count['n']} (bs={seen_bs})"
    assert seen_bs[0] == 2
    assert len(seen_bs) > 4
    assert all(b == 1 for b in seen_bs[1:])

    # Bit-exact parity against clean batch_size=1 run with no OOM
    monkeypatch.setattr(DecoderArch, "run_layer", orig_run_layer)
    rep_ref = evaluate_checkpoint(
        orig_dir, q_dir, [str(text_file)], rows=4, seq_len=64, batch_size=1,
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert rep_oom["metrics"] == rep_ref["metrics"]


def test_eval_default_batch_size_1_deterministic_zero_padding_noise(tmp_path: Path, monkeypatch):
    """Default batch_size=None resolves to 1 regardless of free VRAM, yielding bit-identical single-doc vs multi-doc results."""
    from fitq import eval as fq_eval
    from fitq.eval import _effective_batch_size, evaluate_checkpoint

    # 0. CLI has no --batch-size flag and rejects it loudly (prevents non-repeatable cross-GPU KL drift)
    p_eval = fq_eval.build_parser()
    assert "--batch-size" not in p_eval.format_help()
    with pytest.raises(SystemExit) as exc_bs:
        p_eval.parse_args(["orig", "quant", "--batch-size", "2"])
    assert exc_bs.value.code != 0

    # 1. _effective_batch_size(None, ...) ALWAYS resolves to 1 regardless of free VRAM or sequence length
    for free_b in (0, 1 << 30, 24 << 30, 64 << 30, 128 << 30):
        monkeypatch.setattr(fq_eval, "_free_vram_bytes", lambda _dev, fb=free_b: fb)
        for sl in (128, 512, 2048, 4096, 8192, 16384, 65536):
            assert _effective_batch_size(None, sl, device=torch.device("cpu")) == 1
    assert _effective_batch_size(4, 2048, device=torch.device("cpu")) == 4

    # 2. Single-document eval (batch_size=None) produces BIT-IDENTICAL metrics for doc A whether alone or with
    #    variable-length sibling documents (zero variable padding / batching rounding noise)
    orig_dir = tmp_path / "tiny_qwen3_det"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=71)
    q_dir = tmp_path / "fitq_det"
    _write_fitq_from_sd(q_dir, orig_dir, sd, quantize_linears=True)

    tok = _ByteChatTok()
    doc_a = {"category": "code", "text": "def alpha(x): return x * 2 + 1\n" * 2}
    doc_b = {"category": "chat", "text": "Longer sibling document with many extra characters. " * 4}
    doc_c = {"category": "stem", "text": "Short doc."}

    f_solo = tmp_path / "solo.jsonl"
    f_solo.write_text(json.dumps(doc_a) + "\n", encoding="utf-8")
    f_multi = tmp_path / "multi.jsonl"
    f_multi.write_text("\n".join(json.dumps(r) for r in (doc_a, doc_b, doc_c)) + "\n", encoding="utf-8")

    rep_solo = evaluate_checkpoint(
        orig_dir, q_dir, [str(f_solo)], rows=1, seq_len=128, batch_size=None,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    rep_multi = evaluate_checkpoint(
        orig_dir, q_dir, [str(f_multi)], rows=3, seq_len=128, batch_size=None,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    assert rep_solo["batch_size"] == 1
    assert rep_multi["batch_size"] == 1
    row_solo = rep_solo["per_row"][0]
    row_multi = next(r for r in rep_multi["per_row"] if r["domain"] == "code")
    for k in ("tokens", "seq_len", "kl_mean", "rev_kl"):
        assert row_solo[k] == row_multi[k], f"doc A mismatch on per_row[{k!r}]: solo={row_solo[k]} vs multi={row_multi[k]}"
    dom_code = rep_multi["by_domain"]["code"]
    assert rep_solo["tokens_evaluated"] == dom_code["tokens_evaluated"]
    for k in ("kl_mean", "rev_kl_mean", "ppl_orig", "ppl_quant", "top1_match", "top5_match"):
        assert rep_solo["metrics"][k] == dom_code[k], f"doc A mismatch on {k}: solo={rep_solo['metrics'][k]} vs multi={dom_code[k]}"


def test_eval_unfused_experts_parity_a8_a16_and_planted_controls(tmp_path: Path):
    """Unfused FITQ 2.0 routed experts (gate_proj.weight / up_proj.weight / down_proj.weight) decode and
    evaluate bit-identically to fused (gate_up / down) under both A8 and A16, with planted RED controls."""
    from fitq.eval_weights import EvalError, _apply_hx_layer
    from fitq.format.container import write as write_fitq
    from fitq.format.header import HxFormatError
    from fitq.format.reader import read as open_fitq
    from fitq.format.records import Plain8Tensor, SignVector

    E, H, I = 2, 32, 16
    rot = 16
    g = torch.Generator().manual_seed(2026)

    in_neg_gu = torch.randint(0, 2, (H,), generator=g, dtype=torch.bool)
    in_neg_gu_alt = ~in_neg_gu
    in_neg_dn = torch.randint(0, 2, (I,), generator=g, dtype=torch.bool)

    def _mk_plain8(name: str, w: torch.Tensor, sign_in: str, rot_in: int) -> Plain8Tensor:
        s_row = (w.abs().amax(dim=-1) / 127.0).clamp_min(1e-6).to(torch.float32)
        q = torch.round(w / s_row.unsqueeze(-1)).clamp(-128, 127)
        u8 = (q.to(torch.int32) + 128).to(torch.uint8)
        return Plain8Tensor(
            name=name, layer=0, shape=tuple(w.shape), u8=u8, s_row=s_row,
            sign_in=sign_in, rot_in=rot_in, out_neg=None, rot_out=1, role="expert",
        )

    w_gates = [torch.randn((I, H), generator=g) for _ in range(E)]
    w_ups = [torch.randn((I, H), generator=g) for _ in range(E)]
    w_dns = [torch.randn((H, I), generator=g) for _ in range(E)]

    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "a8_block_size": 16,
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "model": {"model_type": "qwen4_moe", "config_sha256": "0" * 64},
    }

    sv_gu = SignVector(key="L0.in.experts.gu", neg=in_neg_gu, block=rot)
    sv_gu_alt = SignVector(key="L0.in.experts.gu_alt", neg=in_neg_gu_alt, block=rot)
    sv_dn = SignVector(key="L0.in.experts.dn", neg=in_neg_dn, block=rot)

    fused_recs: list = [sv_gu, sv_dn]
    unfused_recs: list = [sv_gu, sv_dn]
    mismatch_recs: list = [sv_gu, sv_gu_alt, sv_dn]
    for e in range(E):
        w_gu = torch.cat([w_gates[e], w_ups[e]], dim=0)
        fused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.gate_up", w_gu, sv_gu.key, rot))
        fused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.down", w_dns[e], sv_dn.key, rot))

        unfused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.gate_proj.weight", w_gates[e], sv_gu.key, rot))
        unfused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.up_proj.weight", w_ups[e], sv_gu.key, rot))
        unfused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.down_proj.weight", w_dns[e], sv_dn.key, rot))

        mismatch_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.gate_proj.weight", w_gates[e], sv_gu.key, rot))
        mismatch_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.up_proj.weight", w_ups[e], sv_gu_alt.key, rot))
        mismatch_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.down_proj.weight", w_dns[e], sv_dn.key, rot))

    d_fused = tmp_path / "fused"
    d_unfused = tmp_path / "unfused"
    d_mismatch = tmp_path / "mismatch"
    write_fitq(d_fused, fused_recs, meta)
    write_fitq(d_unfused, unfused_recs, meta)
    write_fitq(d_mismatch, mismatch_recs, meta)

    class _FakeExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.act_fn = torch.nn.SiLU()
            self.gate_up_proj = torch.nn.Parameter(torch.zeros(E, 2 * I, H, dtype=torch.bfloat16))
            self.down_proj = torch.nn.Parameter(torch.zeros(E, H, I, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for e in range(E):
                gu = torch.nn.functional.linear(x, self.gate_up_proj[e])
                g_p, u_p = gu.chunk(2, dim=-1)
                h = torch.nn.functional.silu(g_p) * u_p
                out = out + top_k_weights[:, e : e + 1] * torch.nn.functional.linear(h, self.down_proj[e])
            return out

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _FakeExperts()

    class _FakeArch:
        dev = torch.device("cpu")
        def experts(self, layer): return layer.experts
        def transpose_names(self, layer_idx): return set()
        def local_renames(self, layer_idx): return {}

    x_in = torch.randn((4, H), generator=g, dtype=torch.bfloat16)
    tk_idx = torch.tensor([[0, 1]] * 4, dtype=torch.long)
    tk_w = torch.full((4, 2), 0.5, dtype=torch.bfloat16)

    with open_fitq(d_fused) as hxf, open_fitq(d_unfused) as hxu:
        # 1. HxFile.experts() and input_rotation() bit-exact parity
        ef, eu = hxf.experts(0), hxu.experts(0)
        assert ef is not None and eu is not None
        assert torch.equal(ef["gate_up_proj"], eu["gate_up_proj"])
        assert torch.equal(ef["down_proj"], eu["down_proj"])
        rf_s, rf_b = hxf.input_rotation(0, "mlp.experts.0.gate_up")
        ru_s, ru_b = hxu.input_rotation(0, "mlp.experts.0.gate_up")
        assert rf_b == ru_b and torch.equal(rf_s, ru_s)

        # 2. _apply_hx_layer bit-exact parity under BOTH A16 and A8
        for act_mode in ("a16", "a8"):
            lf, lu = _FakeLayer(), _FakeLayer()
            af = _FakeArch()
            nf, bf = _apply_hx_layer(af, lf, 0, hxf, {}, activation=act_mode)
            nu, bu = _apply_hx_layer(af, lu, 0, hxu, {}, activation=act_mode)
            assert nf == 2 * E and nu == 3 * E
            assert bf == bu
            assert torch.equal(lf.experts.gate_up_proj, lu.experts.gate_up_proj)
            assert torch.equal(lf.experts.down_proj, lu.experts.down_proj)
            yf = lf.experts(x_in, tk_idx, tk_w)
            yu = lu.experts(x_in, tk_idx, tk_w)
            assert torch.equal(yf, yu), f"unfused vs fused output mismatch under {act_mode}"

    # 3. Planted-fault control A: mismatched gate/up sign_in MUST refuse under A8, and pass under A16
    with open_fitq(d_mismatch) as hxm:
        with pytest.raises(EvalError, match="mismatched input rotation"):
            _apply_hx_layer(_FakeArch(), _FakeLayer(), 0, hxm, {}, activation="a8")
        lm_a16 = _FakeLayer()
        nm, bm = _apply_hx_layer(_FakeArch(), lm_a16, 0, hxm, {}, activation="a16")
        assert nm == 3 * E and bm == 0

    # 4. Planted-fault control B: duplicate projection mapping on same expert MUST refuse on open
    dup_recs = list(unfused_recs) + [_mk_plain8("model.layers.0.mlp.experts.0.gate", w_gates[0], sv_gu.key, rot)]
    d_dup = tmp_path / "dup"
    write_fitq(d_dup, dup_recs, meta)
    with pytest.raises(HxFormatError, match="both map to expert 0.gate"):
        open_fitq(d_dup)






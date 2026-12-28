# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Nanbeige4.3-3B looped transformer plugin tests: profile, forward/backward parity,
two-loop H_in / H_out accumulation, planted-fault controls, conversion, verify, and eval."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq.budget.fisher_stage import is_looped_architecture
from fitq.budget.inspect_model import inspect_model
from fitq.convert import hout, settings
from fitq.convert.capture import HessianHooks, merge_results
from fitq.convert.families import load_arch
from fitq.convert.families.nanbeige_loop import (
    NanbeigeDecoderLayer,
    NanbeigeLoopArch,
    NanbeigeRMSNorm,
    NanbeigeRotaryEmbedding,
)
from fitq.convert.roles import UnknownRole
from fitq.convert.runner import arch_schedule_info
from fitq.convert.sources import ids_sha256

LAYERS = 3
NUM_LOOPS = 2
HIDDEN = 64
INTER = 128
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 16
VOCAB = 128
ROWS = 2
LENGTH = 24


class _ReferenceNanbeigeModel(nn.Module):
    """Exact reference matching upstream NanbeigeModel + NanbeigeForCausalLM loop semantics."""

    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([NanbeigeDecoderLayer(cfg, l) for l in range(cfg.num_hidden_layers)])
        self.norm = NanbeigeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary = NanbeigeRotaryEmbedding(
            dim=cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            base=cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
        )

    def forward_hidden(self, input_ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        bsz, slen, _ = h.shape
        pos = torch.arange(slen, device=h.device).unsqueeze(0).expand(bsz, -1)
        pe = self.rotary(pos, h.dtype)
        for _ in range(self.cfg.num_loops):
            for layer in self.layers:
                h = layer(h, pe)
            if not self.cfg.skip_loop_final_norm:
                h = self.norm(h)
        if self.cfg.skip_loop_final_norm:
            h = self.norm(h)
        return h

    def forward(self, input_ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids=input_ids, inputs_embeds=inputs_embeds))


def _make_model(
    path: Path,
    *,
    num_loops: int = NUM_LOOPS,
    skip_loop_final_norm: bool = False,
    dtype: torch.dtype = torch.float32,
) -> SimpleNamespace:
    cfg_dict = {
        "architectures": ["NanbeigeForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "kv_channels": HEAD_DIM,
        "loop_loss_weights": [],
        "max_position_embeddings": 524288,
        "model_type": "nanbeige",
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "num_key_value_heads": KV_HEADS,
        "num_loops": num_loops,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-5,
        "rope_scaling": None,
        "rope_theta": 120000000,
        "skip_loop_final_norm": skip_loop_final_norm,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16" if dtype == torch.bfloat16 else "float32",
        "vocab_size": VOCAB,
    }
    cfg = SimpleNamespace(**cfg_dict)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        ref = _ReferenceNanbeigeModel(cfg).eval().requires_grad_(False)
        for p in ref.parameters():
            if p.dim() > 1:
                p.normal_(0.0, 0.08)
            else:
                p.uniform_(0.7, 1.3)

    tensors = {}
    for name, w in ref.state_dict().items():
        if name.startswith("rotary."):
            continue
        ckpt_name = name if name == "lm_head.weight" else f"model.{name}"
        tensors[ckpt_name] = w.to(dtype).clone()

    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    (path / "tokenizer.json").write_text(json.dumps({"version": "1.0", "vocab_size": VOCAB}), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
    return SimpleNamespace(path=path, ref=ref, cfg=cfg_dict)


def _calib_dir(path: Path, ids: torch.Tensor) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(ids, path / "tokens.pt")
    meta = dict(rows=ids.shape[0], seq_len=ids.shape[1], ids_sha256=ids_sha256(ids))
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "fitq-calib-ingest/1",
                "text_id": "nanbeige_loop_test",
                "base_rows": ids.shape[0],
                "files": {"tokens.pt": meta},
                **meta,
            }
        ),
        encoding="utf-8",
    )
    return dict(text_id="nanbeige_loop_test", **meta)


def _run_trunk(arch: NanbeigeLoopArch, ids: torch.Tensor, start: torch.Tensor | None = None) -> torch.Tensor:
    x = arch.embed(ids) if start is None else start
    for a, (l, _) in enumerate(arch.schedule):
        x = arch.run_layer(arch.build_layer(l), l, x, app=a)
    return x


def test_profile_classification_kv_and_carry_spec():
    real_cfg = {
        "model_type": "nanbeige",
        "num_hidden_layers": 22,
        "num_loops": 2,
        "hidden_size": 3072,
        "intermediate_size": 10752,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 166144,
        "tie_word_embeddings": False,
        "skip_loop_final_norm": False,
    }
    st = settings.for_config(real_cfg)
    assert st.name == "nanbeige43_3b"
    assert st.arch["code_path"] == "nanbeige_loop"

    for name, expected in (
        ("model.layers.0.self_attn.q_proj.weight", ("attn", "packed")),
        ("model.layers.21.self_attn.o_proj.weight", ("attn", "packed")),
        ("model.layers.5.mlp.gate_proj.weight", ("mlp", "packed")),
        ("model.layers.5.mlp.down_proj.weight", ("mlp", "packed")),
        ("model.layers.5.input_layernorm.weight", ("norms", "exact")),
        ("model.layers.5.post_attention_layernorm.weight", ("norms", "exact")),
        ("model.norm.weight", ("norms", "exact")),
        ("model.embed_tokens.weight", ("embedding", "int8row")),
        ("lm_head.weight", ("head", "plain8")),
    ):
        assert st.classify(name) == expected

    # Planted-fault RED control: unrecognized tensor name MUST fail loudly
    with pytest.raises(UnknownRole):
        st.classify("model.layers.0.self_attn.mystery_proj.weight")

    spec = settings.compute_carry_spec(real_cfg, st, 22)
    assert spec.loop_passes == {l: 2 for l in range(22)}
    assert spec.n_apps == 44
    assert spec.carry_mult == 1
    assert st.kv_bytes_per_token(real_cfg) == st.memory["kv_bytes_per_token_check"]["bytes"] == 180224


@pytest.mark.parametrize("skip_loop_final_norm", [False, True])
def test_forward_and_backward_parity_fp64(tmp_path: Path, skip_loop_final_norm: bool):
    model = _make_model(tmp_path / "model", num_loops=2, skip_loop_final_norm=skip_loop_final_norm, dtype=torch.float64)
    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(7))
    arch = load_arch(model.path, device="cpu", dtype=torch.float64)
    assert isinstance(arch, NanbeigeLoopArch)
    info = arch_schedule_info(arch)
    assert info.is_looped and len(info.sched) == LAYERS * 2

    ref = model.ref.double()
    inputs = ref.embed_tokens(ids).requires_grad_()
    expected = ref.forward_hidden(inputs_embeds=inputs)

    start = arch.embed(ids).requires_grad_()
    got = arch.final(_run_trunk(arch, ids, start))
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11)

    probe = torch.randn(got.shape, generator=torch.Generator().manual_seed(19), dtype=torch.float64)
    grad_got = torch.autograd.grad(got, start, probe)[0]
    grad_want = torch.autograd.grad(expected, inputs, probe)[0]
    torch.testing.assert_close(grad_got, grad_want, rtol=1e-11, atol=1e-11)

    # Planted-fault RED control: flipping skip_loop_final_norm MUST cause clear divergence
    arch.skip_loop_final_norm = not skip_loop_final_norm
    corrupted = arch.final(_run_trunk(arch, ids))
    assert (corrupted - expected).abs().max() > 1e-2


def test_input_hessians_and_hout_sum_both_loops(tmp_path: Path):
    model = _make_model(tmp_path / "model", num_loops=2, skip_loop_final_norm=False, dtype=torch.float32)
    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(11))
    arch = load_arch(model.path, device="cpu", dtype=torch.float32)
    ref = model.ref

    # Reference H_in summed across both loops
    ref_in = {}
    handles = []
    for l, layer in enumerate(ref.layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear):
                def _hook(_m, inp, _out, key=(l, name)):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
                    H, n = ref_in.get(key, (0, 0))
                    ref_in[key] = (H + x.T @ x, n + len(x))
                handles.append(mod.register_forward_hook(_hook))
    ref.forward_hidden(ids)
    for h in handles:
        h.remove()

    # Adapter H_in merged across both loop applications
    parts = {}
    x = arch.embed(ids)
    for a, (l, _) in enumerate(arch.schedule):
        layer = arch.build_layer(l)
        hooks = HessianHooks(layer)
        hooks.reset_call()
        x = arch.run_layer(layer, l, x, app=a)
        hooks.remove()
        parts.setdefault(l, []).append(hooks.result())
    merged = {l: merge_results(p) for l, p in parts.items()}

    tokens = ids.numel()
    for (l, name), (H, n) in ref_in.items():
        assert n == 2 * tokens
        lead = merged[l]["leader"][name]
        assert merged[l]["n"][lead] == n
        torch.testing.assert_close(merged[l]["H"][lead].double(), H / n, rtol=2e-4, atol=2e-5)

    # Reference H_out summed across both loops
    ref_out = {}
    for r in range(ROWS):
        handles = []
        for l, layer in enumerate(ref.layers):
            for name, mod in layer.named_modules():
                if isinstance(mod, nn.Linear):
                    def _ohook(_m, _inp, out, key=(l, name)):
                        if out.requires_grad:
                            def _back(g):
                                g2 = g.reshape(-1, g.shape[-1]).double()
                                ref_out[key] = ref_out.get(key, 0) + g2.T @ g2
                            out.register_hook(_back)
                    handles.append(mod.register_forward_hook(_ohook))
        emb = ref.embed_tokens(ids[r : r + 1]).requires_grad_()
        logits = ref(inputs_embeds=emb)[0]
        grad, _ = hout.sampled_grad(logits, 0 * hout.SEED_MUL + r)
        logits.backward(grad)
        for h in handles:
            h.remove()

    hout_dir = tmp_path / "hout"
    hout.build(arch, ids, hout_dir, text=_calib_dir(tmp_path / "calib", ids), experts="off")
    for l in range(LAYERS):
        doc = torch.load(hout_dir / f"layer{l:03d}.pt", weights_only=False)
        dims = doc.get(hout.HOUT_DENSE_TRIU_KEY) or {}
        for name, got in doc["dense"].items():
            got = hout.unpack_sym_triu_fast(got, int(dims[name])) if name in dims else got
            want = ref_out[l, name]
            torch.testing.assert_close(got.double(), want, rtol=1e-3, atol=float(want.abs().max()) * 1e-4)


def test_end_to_end_inspect_convert_verify_and_eval(tmp_path: Path):
    from fitq import verify as fq_verify
    from fitq.eval import evaluate_checkpoint

    model = _make_model(tmp_path / "model", num_loops=2, skip_loop_final_norm=False, dtype=torch.bfloat16)
    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(23))
    calib = tmp_path / "calib"
    _calib_dir(calib, ids)

    info = inspect_model(model.path, fmt="2.0-dev")
    assert info["loop_passes"] == {l: 2 for l in range(LAYERS)}
    assert info["n_apps"] == LAYERS * 2
    assert is_looped_architecture(info, model_dir=model.path)

    # Dry-run through fitq quantize CLI
    dry = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(model.path),
            "--out", str(tmp_path / "dry_out"),
            "--bpw", "4.5",
            "--calib", str(calib),
            "--dry-run",
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert dry.returncode == 0, dry.stderr[-3000:]
    plan = json.loads(dry.stdout[dry.stdout.index("{") :])
    assert plan["looped"] is True

    # Real end-to-end conversion on CPU -> verify -> eval
    out_dir = tmp_path / "fitq_out"
    cmd = [
        sys.executable, "-c",
        "from fitq.convert.runtime import ux; ux.reap_stale_fitq_shm = lambda **kw: []; "
        "from fitq.convert import driver; driver.main()",
        "--model", str(model.path),
        "--text", str(calib),
        "--calib-n", str(ROWS),
        "--calib-bs", "1",
        "--format", "2.0-dev",
        "--bits", "4",
        "--code", "fq4",
        "--rounding", "onesided",
        "--head", "plain8",
        "--role-code", "attn=plain8",
        "--role-code", "mlp=plain8",
        "--device", "cpu",
        "--write-procs", "1",
        "--threads", "1",
        "--out", str(out_dir),
        "--work", str(tmp_path / "work"),
    ]
    proc = subprocess.run(
        cmd,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", FITQ_SHM_STREAMS="0"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-4000:]
    for l in range(LAYERS):
        assert f"layer {l}: statistics of applications [{l}, {l + LAYERS}] merged" in proc.stdout

    rep = fq_verify.verify_target(out_dir)
    assert rep["ok"] is True

    ev = evaluate_checkpoint(
        model.path, out_dir, [str(calib)],
        rows=ROWS, seq_len=LENGTH, device="cpu",
        activation="a16", batch_size=1, quiet=True, ref_cache=None,
    )
    assert ev["layers_evaluated"] == LAYERS * 2
    assert ev["metrics"]["kl_mean"] < 0.05

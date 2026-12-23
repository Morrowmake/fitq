# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the consolidated Mistral Large 4 plugin."""
import hashlib
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from fitq.budget import fisher_sens
from fitq.budget.inspect_model import inspect_model
from fitq.convert import hout
from fitq.convert.ckpt import Checkpoint
from fitq.convert.families import load_arch
from fitq.convert.roles import UnknownRole
from fitq.convert.settings import for_config
from fitq.format.blockfp import BlockFPError


def test_profile():
    st = for_config({"model_type": "mistral_large4", "text_config": {}})
    assert st.arch["code_path"] == "mistral_large4"
    assert st.classify("layers.2.experts.17.w3.weight") == ("experts", "packed")
    assert st.classify("vision_encoder.transformer.layers.5.attention.wk.weight") == ("vision", "exact")
    assert st.classify("mtp_dspark.backbone.layers.2.feed_forward.w1.weight") == ("mtp", "exact")
    for name in ("layers.0.attention.wk.weight", "layers.0.experts.22.w4.weight",
                 "mtp_dspark.unknown.weight", "vision_encoder.unknown.weight"):
        with pytest.raises(UnknownRole):
            st.classify(name)


def test_qscale_weight(tmp_path):
    w = torch.arange(64).view(8, 8).to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.25, 0.5], [1., 2.]])
    save_file({"proj.weight": w, "proj.qscale_weight": scales}, tmp_path / "consolidated.safetensors")
    ck = Checkpoint(tmp_path)
    assert list(ck.map) == ["proj.weight"]
    expected = w.float() * scales.repeat_interleave(4, 0).repeat_interleave(4, 1)
    torch.testing.assert_close(ck.get("proj.weight"), expected)
    save_file({"other.qscale_weight": scales}, tmp_path / "orphan.safetensors")
    with pytest.raises(BlockFPError, match="orphan"):
        Checkpoint(tmp_path)


def _consolidate(model):
    """Export a tiny Transformers model using the native split expert names."""
    out = {}
    renames = {
        "embed_tokens": "tok_embeddings", "rotary_emb": "lerope", "self_attn": "attention",
        "q_proj": "wq", "kv_a_proj_with_mqa": "wkv_a_with_mqa", "kv_b_proj": "wkv_b", "o_proj": "wo",
        "kv_a_layernorm": "kv_a_norm", "input_layernorm": "attention_norm", "post_attention_layernorm": "ffn_norm",
        "gate_proj": "w1", "down_proj": "w2", "up_proj": "w3",
    }
    for k, v in model.state_dict().items():
        if ".mlp.experts." in k:
            for expert, weights in enumerate(v):
                prefix = f"{k.split('.mlp.')[0]}.experts.{expert}."
                if k.endswith("gate_up_proj"):
                    out[prefix + "w1.weight"], out[prefix + "w3.weight"] = weights.chunk(2, 0)
                else:
                    assert k.endswith("down_proj")
                    out[prefix + "w2.weight"] = weights
            continue
        k = k.replace("softmax_scaling.scale", "ssmax_scaling.s").replace("softmax_scaling.bias", "ssmax_scaling.b")
        k = k.replace(".mlp.gate.", ".gate.").replace(".mlp.shared_experts.", ".shared_experts.")
        k = k.replace(".mlp.", ".feed_forward.")
        out[".".join(renames.get(part, part) for part in k.split("."))] = v
    return {k: v.clone() for k, v in out.items()}


@pytest.fixture
def tiny(tmp_path):
    hf = pytest.importorskip("transformers.models.mistral_large4.modeling_mistral_large4")
    tc = hf.MistralLarge4TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, moe_intermediate_size=32, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, n_routed_experts=4, num_experts_per_tok=2,
        qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32, kv_lora_rank=32,
        index_topk=4, index_head_dim=32, index_n_heads=2, no_rope_layers=[0, 1, 0],
        kv_source_layers=[0, 1, 0], indexer_types=["full", "full", "shared"], use_cache=False,
    )
    tc._attn_implementation = tc._experts_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(711)
        ref = hf.MistralLarge4TextModel(tc).eval().requires_grad_(False)
        for name, param in ref.named_parameters():
            if "softmax_scaling" in name:
                param.uniform_(0.5, 1.2)
            elif "rotary_emb.alpha" in name:
                param.normal_(std=0.3)
            elif param.ndim > 1:
                param.normal_(std=0.07)
        tensors = _consolidate(ref)
        tensors["output.weight"] = torch.randn(tc.vocab_size, tc.hidden_size)
        ids = torch.randint(0, tc.vocab_size, (2, 12))
    path = tmp_path / "tiny"
    path.mkdir()
    cfg = {"model_type": "mistral_large4", "text_config": tc.to_dict()}
    (path / "config.json").write_text(json.dumps(cfg))
    save_file(tensors, path / "consolidated.safetensors")
    return path, ids, ref


def test_streaming_parity(tiny):
    path, ids, ref = tiny
    arch = load_arch(path, device="cpu", dtype=torch.float32)
    assert inspect_model(path)["n_experts"] == 4
    for name in arch.ck.map:
        arch.st.classify(name)
    x = arch.embed(ids).requires_grad_()
    r = ref.embed_tokens(ids).detach().requires_grad_()
    expected = ref(inputs_embeds=r).last_hidden_state
    state = x
    for i in range(3):
        layer = arch.build_layer(i)
        before = state
        state = arch.run_layer(layer, i, before)
    actual = arch.final(state)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    grad = torch.randn_like(expected)
    gx, = torch.autograd.grad(actual, x, grad)
    gr, = torch.autograd.grad(expected, r, grad)
    torch.testing.assert_close(gx[..., :arch.D], gr, atol=2e-4, rtol=2e-4)
    assert gr.abs().max() > 0
    w = arch.head_weight()
    torch.testing.assert_close(arch.logits(actual, w), torch.tanh((actual @ w.T) / 30) * 30)
    # Break the carried NoPE latent without changing hidden states or top-k.
    bad = before.detach().clone()
    arch._carry.get(bad, "kv").neg_()
    assert (arch.final(arch.run_layer(layer, 2, bad)) - actual).abs().max() > 1e-3


def test_fisher_and_hout(tiny, tmp_path):
    path, ids, _ = tiny
    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(ids, calib / "tokens.pt")
    meta = dict(text_id="tiny", rows=2, seq_len=12, ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    (calib / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", **meta, "base_rows": 2, "files": {"tokens.pt": meta},
    }))
    result = fisher_sens.run_fisher_sensitivity(
        path, calib, tmp_path / "sens", device="cpu", max_rows=2, max_tokens=12, n_probes=2,
    )
    units = result["document"]["units"]
    assert units and all(math.isfinite(float(v)) for curve in units.values() for v in curve.values())
    arch = load_arch(path, device="cpu", dtype=torch.float32)
    hout.build(arch, ids, tmp_path / "hout", seed=0, text=meta, experts="off", log=lambda *_: None)
    assert (tmp_path / "hout" / "manifest.json").is_file()


def test_fp8_expert_stacking(tiny):
    """Exercise the deferred packed read path as well as Checkpoint.get."""
    path, ids, ref = tiny
    tensors = _consolidate(ref)
    tensors["output.weight"] = ref.embed_tokens.weight.clone()
    for key, w in list(tensors.items()):
        if ".experts." in key:
            tensors[key] = (w * 256).to(torch.float8_e4m3fn)
            tensors[key.removesuffix("weight") + "qscale_weight"] = torch.full(
                (w.shape[0] // 16, w.shape[1] // 16), 1 / 256
            )
    save_file(tensors, path / "consolidated.safetensors")
    arch = load_arch(path, device="cpu", dtype=torch.bfloat16)
    layer = arch.build_layer(1)
    for i in range(arch.tc.n_routed_experts):
        w1, w2, w3 = (tensors[f"layers.1.experts.{i}.w{p}.weight"].float() / 256 for p in (1, 2, 3))
        assert torch.equal(layer.experts.gate_up_proj[i].float(), torch.cat((w1, w3)))
        assert torch.equal(layer.experts.down_proj[i].float(), w2)
    state = arch.embed(ids)
    for i in range(3):
        state = arch.run_layer(arch.build_layer(i), i, state)
    assert state.dtype == torch.bfloat16 and torch.isfinite(state).all()

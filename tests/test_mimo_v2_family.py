# SPDX-License-Identifier: Apache-2.0
"""CPU conformance for MiMo V2.6 MOPD."""
import hashlib
import json
import math

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq.convert.families import load_arch
from fitq.convert.roles import UnknownRole


def _checkpoint(path):
    cfg = dict(
        model_type="mimo_v2", hidden_size=128, intermediate_size=256, moe_intermediate_size=128,
        vocab_size=128, num_hidden_layers=2, tie_word_embeddings=False, layernorm_epsilon=1e-6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, v_head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=4, swa_head_dim=32, swa_v_head_dim=16,
        hybrid_layer_pattern=[0, 1], partial_rotary_factor=.5, rope_theta=10000000, swa_rope_theta=10000,
        attention_projection_layout="fused_qkv", attention_value_scale=.707, attention_bias=False,
        add_swa_attention_sink_bias=True, add_full_attention_sink_bias=False, sliding_window=4,
        moe_layer_freq=[0, 1], n_routed_experts=4, n_shared_experts=None, n_group=1, norm_topk_prob=True,
        topk_method="noaux_tc", scoring_func="sigmoid", routed_scaling_factor=None, num_experts_per_tok=2,
        hidden_act="silu", quantization_config={"weight_block_size": [32, 32]},
    )
    (path / "config.json").write_text(json.dumps(cfg))
    rng = torch.Generator().manual_seed(234)

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * .05

    raw = {"model.embed_tokens.weight": rand(128, 128), "lm_head.weight": rand(128, 128),
           "model.norm.weight": 1 + rand(128)}
    refs = []
    for i, kv in enumerate((2, 4)):
        p = f"model.layers.{i}."
        w = {"input_layernorm.weight": 1 + rand(128), "post_attention_layernorm.weight": 1 + rand(128),
             "self_attn.o_proj.weight": rand(128, 64)}
        parts = (64, kv * 16, kv * 8)
        rows = sum(parts)
        data = rand(2, rows, 128).to(torch.float8_e4m3fn)
        scales = 1 + rand(2, math.ceil(rows / 32), 4)
        key = p + "self_attn.qkv_proj.weight"
        raw[key] = data.flatten(0, 1)
        raw[key + "_scale_inv"] = scales.flatten(0, 1)
        if i:
            w["self_attn.attention_sink_bias"] = rand(4)
            w["mlp.gate.weight"] = rand(4, 128)
            w["mlp.gate.e_score_correction_bias"] = rand(4)
        for name in ([f"mlp.experts.{e}" for e in range(4)] if i else ["mlp"]):
            m = 128 if i else 256
            w[name + ".gate_proj.weight"] = rand(m, 128)
            w[name + ".up_proj.weight"] = rand(m, 128)
            w[name + ".down_proj.weight"] = rand(128, m)
        raw.update({p + k: v for k, v in w.items()})
        expanded = scales.repeat_interleave(32, 1).repeat_interleave(32, 2)
        values = data.float() * expanded[:, :rows]
        w["self_attn.qkv_proj.weight"] = torch.cat([a.flatten(0, 1) for a in values.split(parts, 1)])
        refs.append(w)
    save_file(raw, path / "model.safetensors")
    index = {"metadata": {"tp_size": 2}, "weight_map": {k: "model.safetensors" for k in raw}}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return refs


def _reference(x, w, sliding):
    b, s, _ = x.shape
    kv = 4 if sliding else 2
    pos = torch.arange(s)
    theta = 10000 if sliding else 10000000
    angles = pos[:, None] / theta ** (torch.arange(8) / 8)

    def rope(t):
        t = t.view(b, s, -1, 32).transpose(1, 2)
        a, z, tail = t.split((8, 8, 16), -1)
        r = torch.complex(a, z) * torch.polar(torch.ones_like(angles), angles)
        return torch.cat((r.real, r.imag, tail), -1)

    h = F.rms_norm(x, (128,), w["input_layernorm.weight"], eps=1e-6)
    q, k, v = F.linear(h, w["self_attn.qkv_proj.weight"]).split((128, kv * 32, kv * 16), -1)
    scores = rope(q) @ rope(k).repeat_interleave(4 // kv, 1).transpose(-1, -2) / math.sqrt(32)
    mask = pos[:, None] >= pos
    if sliding:
        mask &= pos[:, None] - pos < 4
    scores = scores.masked_fill(~mask, -torch.inf)
    if sliding:
        sink = w["self_attn.attention_sink_bias"][None, :, None, None]
        scores = torch.cat((scores, sink.expand(b, 4, s, 1)), -1)
    v = v.view(b, s, kv, 16).transpose(1, 2).repeat_interleave(4 // kv, 1)
    out = scores.softmax(-1)[..., :s] @ (v * .707)
    x = x + F.linear(out.transpose(1, 2).reshape(b, s, 64), w["self_attn.o_proj.weight"])
    h = F.rms_norm(x, (128,), w["post_attention_layernorm.weight"], eps=1e-6)

    def mlp(name):
        gate = F.linear(h, w[name + ".gate_proj.weight"])
        up = F.linear(h, w[name + ".up_proj.weight"])
        return F.linear(F.silu(gate) * up, w[name + ".down_proj.weight"])

    if not sliding:
        return x + mlp("mlp")
    scores = F.linear(h, w["mlp.gate.weight"]).sigmoid()
    idx = (scores + w["mlp.gate.e_score_correction_bias"]).topk(2).indices
    weights = scores * F.one_hot(idx, 4).sum(-2)
    weights = weights / weights.sum(-1, keepdim=True)
    return x + sum(mlp(f"mlp.experts.{e}") * weights[..., e:e+1] for e in range(4))


def test_mimo_tp_qkv_forward_and_backward(tmp_path):
    refs = _checkpoint(tmp_path)
    arch = load_arch(tmp_path, device="cpu", dtype=torch.float32)
    for k in arch.ck.names():
        assert arch.st.classify(k)
    with pytest.raises(UnknownRole):
        arch.st.classify("model.layers.0.self_attn.unknown.weight")
    x = torch.randn(2, 11, 128, generator=torch.Generator().manual_seed(1), requires_grad=True)
    actual = expected = x
    for i, w in enumerate(refs):
        layer = arch.build_layer(i)
        torch.testing.assert_close(layer.self_attn.qkv_proj.weight, w["self_attn.qkv_proj.weight"], rtol=0, atol=0)
        actual = arch.run_layer(layer, i, actual)
        expected = _reference(expected, w, i == 1)
        torch.testing.assert_close(actual, expected)
    ga = torch.autograd.grad(actual.square().sum(), x)[0]
    ge = torch.autograd.grad(expected.square().sum(), x)[0]
    torch.testing.assert_close(ga, ge, atol=1e-5, rtol=1e-5)


def test_mimo_fisher_hout(tmp_path):
    from fitq.budget import fisher_sens
    from fitq.convert import hout

    d = tmp_path / "model"
    d.mkdir()
    _checkpoint(d)
    ids = torch.randint(0, 110, (2, 12), generator=torch.Generator().manual_seed(5), dtype=torch.int64)
    cdir = tmp_path / "calib_mimo"
    cdir.mkdir()
    torch.save(ids, cdir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"mimo_{sha[:12]}",
        "rows": 2,
        "base_rows": 2,
        "seq_len": 12,
        "files": {"tokens.pt": {"rows": 2, "seq_len": 12, "ids_sha256": sha}},
    }), encoding="utf-8")

    sens_dir = tmp_path / "sens_mimo"
    res = fisher_sens.run_fisher_sensitivity(
        d, cdir, sens_dir,
        device="cpu",
        max_rows=2, max_tokens=12, n_probes=2,
    )
    assert (sens_dir / "sensitivity.json").is_file()
    units_map = res["document"]["units"]
    assert units_map and all(math.isfinite(float(v)) for c in units_map.values() for v in c.values())

    arch = load_arch(d, device="cpu", dtype=torch.float32)
    text_meta = {"text_id": f"mimo_{sha[:12]}", "rows": 2, "seq_len": 12, "ids_sha256": sha}
    hout_dir = tmp_path / "hout_mimo"
    hout.build(arch, ids, hout_dir, seed=0, text=text_meta, experts="off", log=lambda *_: None)
    assert (hout_dir / "manifest.json").is_file()


def test_mimo_tp_scale_grid_requires_matching_metadata(tmp_path):
    from fitq.convert.ckpt import Checkpoint
    from fitq.format.blockfp import BlockFPError

    _checkpoint(tmp_path)
    (tmp_path / "model.safetensors.index.json").unlink()
    with pytest.raises(BlockFPError, match="weight_block_size"):
        Checkpoint(tmp_path)

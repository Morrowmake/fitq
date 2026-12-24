# SPDX-License-Identifier: Apache-2.0
"""CPU checks for Hy4's full/shared IndexCache, iHC, and direct MoE."""
from __future__ import annotations

import hashlib
import json
import math

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq.convert.families import load_arch


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "hy4"
    path.mkdir()
    tc = dict(
        model_type="hy_v4", hidden_size=128, vocab_size=128, num_hidden_layers=4,
        layer_types=["deepseek_sparse_attention"] * 4, indexer_types=["full", "shared", "shared", "full"],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"], first_k_dense_replace=1,
        num_attention_heads=2, num_key_value_heads=2, q_lora_rank=32, kv_lora_rank=32,
        qk_nope_head_dim=24, qk_rope_head_dim=8, v_head_dim=32, rms_norm_eps=1e-5,
        index_n_heads=4, index_head_dim=32, index_topk=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "mrope_interleaved": True},
        hc_mult=4, hc_eps=1e-6, hc_magnitude=2.0, intermediate_size=256, moe_intermediate_size=128,
        n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, norm_topk_prob=True,
        n_group=1, topk_group=1, routed_scaling_factor=2.827, swiglu_limit=10.0,
    )
    cfg = dict(model_type="hy_v4_vl", architectures=["HYV4VLForConditionalGeneration"],
               text_config=tc, dtype="bfloat16", dfly_num_hidden_layers=1)
    (path / "config.json").write_text(json.dumps(cfg))
    gen = torch.Generator().manual_seed(66)

    def rand(*shape):
        return torch.randn(*shape, generator=gen) * 0.03

    weights = {
        "model.embed_tokens.weight": rand(128, 128),
        "lm_head.weight": rand(128, 128),
        "model.norm.weight": 1 + rand(128),
        "model.hc_head.hc_head_fn": rand(4, 512),
        "model.hc_head.hc_head_base": rand(4),
        "model.hc_head.hc_head_scale": 0.2 + rand(1),
        "vit.embeddings.patch_embedding.weight": rand(16, 3, 4, 4),
        "model.dfly_layers.final_norm.weight": rand(128),
    }
    for l, kind in enumerate(tc["indexer_types"]):
        p = f"model.layers.{l}."
        for sub in ("attn", "mlp"):
            hp = p + f"hc_{sub}_layer.hc_pre."
            weights[hp + "hc_base"] = rand(8)
            weights[hp + "hc_scale"] = 0.2 + rand(2)
            weights[hp + "hc_fn"] = rand(8, 512)
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[p + norm + ".weight"] = 1 + rand(128)
        a = p + "self_attn."
        for key, shape in dict(q_a_proj=(32, 128), q_b_proj=(64, 32), kv_a_proj_with_mqa=(40, 128),
                               kv_b_proj=(112, 32), o_proj=(128, 64), linear_gate=(64, 128)).items():
            weights[a + key + ".weight"] = rand(*shape)
        weights[a + "learnable_sink_param"] = rand(2)
        for norm in ("q_a_layernorm", "kv_a_layernorm"):
            weights[a + norm + ".weight"] = 1 + rand(32)
        if kind == "full":
            ip = a + "indexer."
            weights[ip + "wq_b.weight"] = rand(128, 32)
            weights[ip + "wk.weight"] = rand(32, 128)
            weights[ip + "k_norm.weight"] = 1 + rand(32)
            weights[ip + "k_norm.bias"] = rand(32)
            weights[ip + "weights_proj.weight"] = rand(4, 128)
        mp = p + "mlp."
        if l:
            weights[mp + "gate.weight"] = rand(4, 128)
            weights[mp + "gate.e_score_correction_bias"] = rand(4)
            weights[mp + "experts.gate_up_proj"] = rand(4, 256, 128)
            # Exercise the real routed clamp on a few lanes. A low artificial
            # limit would put many inputs near a discontinuity in the gradient.
            weights[mp + "experts.gate_up_proj"][:, (0, 129), :] *= 40
            weights[mp + "experts.down_proj"] = rand(4, 128, 128)
            weights[mp + "experts.down_proj"][:, :, :2] /= 40
            mp += "shared_experts."
        width = 128 if l else 256
        weights[mp + "gate_proj.weight"] = rand(width, 128)
        weights[mp + "up_proj.weight"] = rand(width, 128)
        weights[mp + "down_proj.weight"] = rand(128, width)
    save_file(weights, path / "model.safetensors")
    return path, weights


def test_profile_and_plan(checkpoint):
    from fitq.budget import automap
    from fitq.convert.roles import UnknownRole

    path, weights = checkpoint
    info = automap.inspect_model(path)
    st = info["settings"]
    assert st.name == "hy_v4_vl" and not st.caps.has_ple
    assert info["has_vision"] and info["has_mtp"]
    assert all(st.classify(name) for name in weights)
    assert st.kv_bytes_per_token(info["config"]["text_config"]) == 2 * (4 * 40 + 2 * 32)
    assert st.classify("model.layers.0.self_attn.indexer.wq_b.weight") == ("indexer", "packed")
    for bad in ("self_attn.indexer.wq_b.weight", "self_attn.post_proj_norm.weight",
                "mlp.routed_expert_up_proj.weight", "mlp.unknown.weight"):
        with pytest.raises(UnknownRole):
            st.classify("model.layers.1." + bad)
    assert automap.generate(path, bpw=4.0, alloc="fast")["summary"]["disk_gb"] > 0


def test_refuse_shared_first_layer(checkpoint):
    path, _ = checkpoint
    config = path / "config.json"
    cfg = json.loads(config.read_text())
    cfg["text_config"]["indexer_types"][0] = "shared"
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="layer 0 must be full"):
        load_arch(path, device="cpu")


def _reference_layer(h, w, l, selected):
    """Independent unchunked attention with explicit sink and all-experts evaluation."""
    b, s = h.shape[:2]

    def mix(x, kind):
        p = f"hc_{kind}_layer.hc_pre.hc_"
        flat = x.flatten(2)
        mix = F.linear(F.rms_norm(flat, (512,), eps=1e-5), w[p + "fn"])
        pre, post = torch.sigmoid(mix * w[p + "scale"].repeat_interleave(4) + w[p + "base"]).chunk(2, -1)
        return ((pre + 1e-6).unsqueeze(-1) * x).sum(2), (2 * post + 1e-6).unsqueeze(-1)

    def rot(x):
        a, b = x[..., -8::2], x[..., -7::2]
        phase = torch.arange(s)[:, None, None] / (1e7 ** (torch.arange(4) / 4))
        r = torch.stack([a * phase.cos() - b * phase.sin(), b * phase.cos() + a * phase.sin()], -1)
        return torch.cat([x[..., :-8], r.flatten(-2)], -1)

    def att(x, key):
        return F.linear(x, w["self_attn." + key + ".weight"])

    x, post = mix(h, "attn")
    x = F.rms_norm(x, (128,), w["input_layernorm.weight"], 1e-5)
    qr = F.rms_norm(att(x, "q_a_proj"), (32,), w["self_attn.q_a_layernorm.weight"], 1e-6)
    q = rot(att(qr, "q_b_proj").view(b, s, 2, 32))
    kv, pe = att(x, "kv_a_proj_with_mqa").split([32, 8], dim=-1)
    kv = F.rms_norm(kv, (32,), w["self_attn.kv_a_layernorm.weight"], 1e-6)
    k, v = att(kv, "kv_b_proj").view(b, s, 2, 56).split([24, 32], dim=-1)
    k = rot(torch.cat([k, pe.unsqueeze(2).expand(-1, -1, 2, -1)], -1))
    causal = torch.ones(s, s, dtype=torch.bool).tril()
    if l in (0, 3):
        iq = rot(att(qr, "indexer.wq_b").view(b, s, 4, 32))
        ik = F.layer_norm(att(x, "indexer.wk"), (32,), w["self_attn.indexer.k_norm.weight"],
                          w["self_attn.indexer.k_norm.bias"], 1e-5)
        dots = torch.einsum("bshd,btd->bsht", iq, rot(ik.unsqueeze(2)).squeeze(2)).relu()
        score = (att(x, "indexer.weights_proj").unsqueeze(-1) * dots).sum(2)
        selected = score.masked_fill(~causal, -torch.inf).argsort(descending=True, stable=True)[..., :4]
    mask = torch.zeros(b, s, s, dtype=torch.bool).scatter_(-1, selected, True) & causal
    logits = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-2, -1) / math.sqrt(32)
    sink = w["self_attn.learnable_sink_param"][None, :, None, None].expand(b, -1, s, 1)
    prob = torch.cat([logits.masked_fill(~mask[:, None], -torch.inf), sink], -1).softmax(-1)[..., :-1]
    y = (prob @ v.transpose(1, 2)).transpose(1, 2).flatten(2)
    h = h + post * att(y * att(x, "linear_gate").sigmoid(), "o_proj").unsqueeze(2)
    x, post = mix(h, "mlp")
    x = F.rms_norm(x, (128,), w["post_attention_layernorm.weight"], 1e-5)
    p = "mlp.shared_experts." if l else "mlp."
    y = F.linear(F.silu(F.linear(x, w[p + "gate_proj.weight"])) * F.linear(x, w[p + "up_proj.weight"]),
                 w[p + "down_proj.weight"])
    if l:
        scores = F.linear(x, w["mlp.gate.weight"]).sigmoid()
        ids = (scores + w["mlp.gate.e_score_correction_bias"]).topk(2).indices
        probs = scores * F.one_hot(ids, 4).sum(-2)
        probs = 2.827 * probs / probs.sum(-1, keepdim=True)
        for e in range(4):
            g, u = F.linear(x, w["mlp.experts.gate_up_proj"][e]).chunk(2, -1)
            act = F.silu(g.clamp_max(10)) * u.clamp(-10, 10)
            y = y + probs[..., e, None] * F.linear(act, w["mlp.experts.down_proj"][e])
    return h + post * y.unsqueeze(2), selected


@pytest.mark.parametrize("seq", [3, 11, 259])
def test_forward_backward_and_index_replay(checkpoint, seq):
    from fitq.convert.families.hy_v4_vl import _unpack_indices

    path, weights = checkpoint
    arch = load_arch(path, device="cpu", dtype=torch.float32)
    ids = torch.randint(128, (2, seq), generator=torch.Generator().manual_seed(7))
    x = x0 = arch.embed(ids).requires_grad_()
    ref = ref0 = weights["model.embed_tokens.weight"][ids].unsqueeze(2).repeat(1, 1, 4, 1).requires_grad_()
    selected = None
    for l in range(4):
        layer = arch.build_layer(l)
        prefix = f"model.layers.{l}."
        local = {n[len(prefix):]: t for n, t in weights.items() if n.startswith(prefix)}
        prev_ref = ref
        ref, selected = _reference_layer(ref, local, l, selected)
        prev = x
        x = arch.run_layer(layer, l, x)
        torch.testing.assert_close(x[..., :512], ref.flatten(2), rtol=1e-4, atol=1e-5)
        probe = torch.randn(ref.shape, generator=torch.Generator().manual_seed(100 + l))
        dx, = torch.autograd.grad(x[..., :512], prev, probe.flatten(2), retain_graph=True)
        dr, = torch.autograd.grad(ref, prev_ref, probe, retain_graph=True)
        torch.testing.assert_close(dx[..., :512], dr.flatten(2), rtol=2e-4, atol=2e-5)
        if seq > 4:
            assert torch.equal(_unpack_indices(x[..., 512:]), selected)
            if l == 1:
                corrupt = prev.detach().clone()
                corrupt[..., 512:] = 0
                wrong = arch.run_layer(layer, l, corrupt)
                assert (x[..., :512] - wrong[..., :512]).abs().max() > 1e-3
    p = "model.hc_head.hc_head_"
    pre = F.linear(F.rms_norm(ref.flatten(2), (512,), eps=1e-5), weights[p + "fn"])
    pre = (pre * weights[p + "scale"] + weights[p + "base"]).sigmoid() + 1e-6
    ref = F.rms_norm((pre.unsqueeze(-1) * ref).sum(2), (128,), weights["model.norm.weight"], 1e-5)
    actual = arch.logits(arch.final(x), arch.head_weight())
    expected = F.linear(ref, weights["lm_head.weight"])
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    grad = torch.randn(actual.shape, generator=torch.Generator().manual_seed(81))
    grad = F.normalize(grad, dim=-1)
    dx, = torch.autograd.grad(actual, x0, grad)
    dr, = torch.autograd.grad(expected, ref0, grad)
    torch.testing.assert_close(dx[..., :512], dr.flatten(2), rtol=2e-4, atol=2e-5)
    assert (dx[..., :512] - dr.flatten(2)).norm() < 1e-5 * dr.norm()
    assert dx[..., 512:].count_nonzero() == 0


def test_bf16_carry_and_fp32_params(checkpoint):
    from fitq.convert.families.hy_v4_vl import _pack_indices, _unpack_indices

    indices = torch.tensor([0, 257, 2049, 65535, 65536, 1048575])
    assert torch.equal(indices, _unpack_indices(_pack_indices(indices, torch.bfloat16)))
    arch = load_arch(checkpoint[0], device="cpu", dtype=torch.bfloat16)
    x = arch.embed(torch.arange(12).view(1, -1))
    for l in range(2):
        layer = arch.build_layer(l)
        assert layer.hc_attn_layer.hc_pre.hc_fn.dtype == torch.float32
        assert layer.self_attn.learnable_sink_param.dtype == torch.float32
        x = arch.run_layer(layer, l, x)
    assert torch.isfinite(arch.final(x)).all()


def test_fisher_and_hout(checkpoint, tmp_path):
    from fitq.budget import fisher_sens
    from fitq.convert import hout

    path, _ = checkpoint
    ids = torch.randint(128, (2, 12), generator=torch.Generator().manual_seed(5))
    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(ids, calib / "tokens.pt")
    meta = dict(rows=2, seq_len=12, ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    (calib / "manifest.json").write_text(json.dumps(dict(
        format="fitq-calib-ingest/1", text_id="hy4", rows=2, base_rows=2, seq_len=12, files={"tokens.pt": meta},
    )))
    result = fisher_sens.run_fisher_sensitivity(path, calib, tmp_path / "sens", device="cpu",
                                              max_rows=2, max_tokens=12, n_probes=2)
    units = result["document"]["units"]
    assert units and all(math.isfinite(float(v)) for unit in units.values() for v in unit.values())
    arch = load_arch(path, device="cpu", dtype=torch.float32)
    hout.build(arch, ids, tmp_path / "hout", seed=0, text=dict(meta, text_id="hy4"), experts="loop", log=lambda *_: None)
    assert (tmp_path / "hout" / "manifest.json").is_file()

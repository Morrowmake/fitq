# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of ERNIE, independent dense reference and calibration hooks."""
import hashlib
import json
import math
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from fitq.budget import automap, fisher_sens
from fitq.convert import hout, settings
from fitq.convert.families import load_arch
from fitq.convert.families.ernie55_flash import ErnieArch, ErnieBlock
from fitq.convert.roles import UnknownRole

CFG = dict(model_type="ernie5_5_moe", experimental_attention_variant="dsv4_hybrid", hidden_act="situ")


def test_profile():
    st = settings.for_config(CFG)
    assert st.name == "ernie55_flash"
    assert st.classify("model.mtp.2.block_sparse_moe.experts.0.w1.weight") == ("mtp", "exact")
    assert st.classify("model.layers.1.block_sparse_moe.gate.weight_1") == ("router", "exact")
    for name in ("model.layers.0.self_attn.extra.weight", "model.mtp.0.missing.weight"):
        with pytest.raises(UnknownRole):
            st.classify(name)


@pytest.fixture
def toy(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    cfg = dict(
        **CFG, num_hidden_layers=2, first_k_dense_replace=1, hidden_size=256, intermediate_size=128,
        vocab_size=256, moe_intermediate_size=128, moe_latent_size=128, n_routed_experts=4,
        num_experts_per_tok=2, n_shared_experts=1, scoring_func="sigmoid", norm_topk_prob=True,
        moe_split_feature_routing=True, enable_hyper_connections=True, use_vha_attention=True,
        moe_layer_freq=1, activation_situ_beta=4., activation_situ_linear_beta=25.,
        num_attention_heads=4, head_dim=32, o_groups=2, o_lora_rank=64,
        q_lora_rank=128, qk_rope_head_dim=8, compress_rope_theta=160000, sliding_window=5,
        index_head_dim=16, index_n_heads=2, index_topk=2, compress_ratios=[128, -2],
        hc_mult=4, hc_sinkhorn_iters=4, hc_eps=1e-6, rms_norm_eps=1e-6, rope_theta=8000000,
        hybrid_mla_q_lora_rank=128, hybrid_mla_kv_lora_rank=128, hybrid_mla_num_attention_heads=4,
        hybrid_mla_qk_rope_head_dim=8, hybrid_mla_qk_nope_head_dim=24, hybrid_mla_v_head_dim=32,
        rope_scaling=dict(original_max_position_embeddings=65536, factor=16., beta_fast=32, beta_slow=1),
    )
    (model / "config.json").write_text(json.dumps(cfg))
    g = torch.Generator().manual_seed(11)

    def rand(*shape):
        return torch.randn(*shape, generator=g) * 0.04

    weights = {
        "model.embed_tokens.weight": rand(256, 256), "lm_head.weight": rand(256, 256),
        "model.norm.weight": torch.ones(256), "model.mhc_contract.hc_head_fn": rand(1024, 4),
        "model.mhc_contract.hc_head_base": rand(4), "model.mhc_contract.hc_head_scale": torch.ones(1),
        "model.lm_head.multimax_ranges": rand(4), "model.lm_head.multimax_ts": rand(4),
    }
    for i in range(2):
        prefix = f"model.layers.{i}."
        with torch.device("meta"):
            block = ErnieBlock(SimpleNamespace(**cfg), i)
        for name, t in block.state_dict().items():
            if name.startswith("block_sparse_moe.experts."):
                continue
            unit = name.endswith(("norm.weight", "routed_scaling_factor_param")) or "alpha_" in name
            weights[prefix + name] = torch.ones(t.shape) if unit else rand(*t.shape)
    for e in range(4):
        for w in ("w1", "w2", "w3"):
            weights[f"model.layers.1.block_sparse_moe.experts.{e}.{w}.weight"] = rand(128, 128)
    save_file(weights, str(model / "model.safetensors"))
    profile = settings.for_config(cfg).path
    arch = load_arch(model, device="cpu", dtype=torch.float32)
    assert isinstance(arch, ErnieArch)
    yield arch, profile
    arch.ck.close()


def test_calibration(toy, tmp_path):
    arch, profile = toy
    info = automap.inspect_model(arch.path, model_settings=profile)
    assert arch.st.kv_bytes_per_token(arch.cfg) == 304
    assert info["carry_mult"] == 4 and info["n_experts"] == 4
    assert automap.generate(arch.path, bpw=4.0, model_settings=profile, max_expert_codes_per_layer=3)["width_map"]
    for n in arch.ck.names():
        arch.st.classify(n)
    ids = torch.arange(2 * 131).reshape(2, 131) % arch.tc.vocab_size
    meta = dict(rows=2, seq_len=131, ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(ids, calib / "tokens.pt")
    (calib / "manifest.json").write_text(json.dumps(dict(
        format="fitq-calib-ingest/1", text_id="toy", rows=2, base_rows=2,
        seq_len=131, files={"tokens.pt": meta},
    )))
    result = fisher_sens.run_fisher_sensitivity(
        arch.path, calib, tmp_path / "fisher", device="cpu", model_settings=str(profile),
        max_rows=2, max_tokens=131, n_probes=2,
    )
    units = result["document"]["units"]
    assert units and all(math.isfinite(float(v)) for curve in units.values() for v in curve.values())
    assert any(float(v) > 0 for curve in units.values() for v in curve.values())
    hout.build(arch, ids, tmp_path / "hout", text=dict(meta, text_id="toy"), experts="loop")
    assert (tmp_path / "hout/manifest.json").is_file()


def _dense_reference(arch, i, carry):
    """Read checkpoint tensors directly. Use a dense mask, explicit pooling windows and all experts."""
    tc = arch.tc
    b, s, _ = carry.shape
    p = arch.layer_prefix(i)
    weights = {n[len(p):]: arch.ck.get(n) for n in arch.ck.names(p)}

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"])

    def norm(x, name):
        return F.rms_norm(x, (x.shape[-1],), weights[name + ".weight"], tc.rms_norm_eps)

    def mix(h, name, ln):
        p = name + "_hyper_connection."
        flat = h.flatten(2)
        a = flat @ weights[p + "mapping_proj.weight"]
        a = a / (flat.norm(dim=-1, keepdim=True) / math.sqrt(arch.W) + tc.rms_norm_eps)
        scales = [weights[p + "alpha_" + k].expand(n) for k, n in zip(("pre", "post", "res"), (4, 4, 16))]
        pre, post, m = (a * torch.cat(scales) + weights[p + "bias"]).split([4, 4, 16], -1)
        m = m.reshape(b, s, 4, 4).softmax(-1) + tc.hc_eps
        for j in range(2 * tc.hc_sinkhorn_iters - 1):
            m = m / (m.sum(-2 + j % 2, keepdim=True) + tc.hc_eps)
        x = torch.einsum("bsi,bsid->bsd", pre.sigmoid() + tc.hc_eps, h)
        return norm(x, ln), 2 * post.sigmoid()[..., None], torch.einsum("bsij,bsid->bsjd", m, h)

    def rotate(x, sign=1, index=False):
        theta = tc.rope_theta if i else tc.compress_rope_theta
        freq = theta ** (-torch.arange(4).float() / 4)
        if not i:
            # For width 8 the YaRN transition runs from floor(1.93) to ceil(3.09).
            freq *= torch.tensor([1., 1., .6875, .375])
        phase = torch.outer(torch.arange(x.size(1)).float(), freq)[:, None] * sign
        if index:
            a, b = x[..., :8].chunk(2, -1)
        else:
            a, b = x[..., -8::2], x[..., -7::2]
        z = torch.complex(a, b) * torch.polar(torch.ones_like(phase), phase)
        if index:
            return torch.cat([z.real, z.imag, x[..., 8:]], -1)
        return torch.cat([x[..., :-8], torch.view_as_real(z).flatten(-2)], -1)

    x, post, residual = mix(carry.unflatten(-1, (4, -1)), "self_attention", "input_layernorm")
    a = "self_attn."
    core = a + "core_attention."
    pos = torch.arange(s)
    age = pos[:, None] - pos
    mask = ((age >= 0) & (age < 5)).expand(b, s, s)
    if not i:
        latent = norm(linear(x, a + "linear_q_down_proj"), a + "q_layernorm")
        q = linear(latent, a + "linear_q_up_proj").view(b, s, 4, 32)
        q = rotate(F.rms_norm(q, (32,), eps=1e-6))
        k = rotate(norm(linear(x, a + "linear_kv_proj"), a + "kv_layernorm").unsqueeze(2))
        cp = core + "compressor."
        if s >= 128:
            w = (linear(x[:, :128], cp + "linear_wgate") + weights[cp + "ape"]).softmax(1)
            pooled = (w * linear(x[:, :128], cp + "linear_wkv")).sum(1, True)
            k = torch.cat([k, norm(pooled, cp + "norm").unsqueeze(2)], 1)
            mask = torch.cat([mask, (pos >= 127).expand(b, s).unsqueeze(-1)], -1)
        k = v = k.expand(-1, -1, 4, -1)
        sink = weights[core + "attn_sink"]
    else:
        latent = norm(linear(x, a + "q_a_proj"), a + "q_a_layernorm")
        q = rotate(linear(latent, a + "q_b_proj").view(b, s, 4, 32))
        kv, pe = linear(x, a + "kv_a_proj_with_mqa").split((128, 8), -1)
        k, v = linear(norm(kv, a + "kv_a_layernorm"), a + "kv_b_proj").view(b, s, 4, 56).split((24, 32), -1)
        k = torch.cat([k, rotate(pe.unsqueeze(2)).expand(-1, -1, 4, -1)], -1)
        ip = core + "indexer."
        iq = rotate(linear(latent, ip + "wq_b").view(b, s, 2, 16), index=True)
        ik = F.layer_norm(linear(x, ip + "wk"), (16,), weights[ip + "k_norm.weight"],
                          weights[ip + "k_norm.bias"], 1e-6)
        dots = torch.einsum("bthd,bkd->bthk", iq, rotate(ik.unsqueeze(2), index=True).squeeze(2))
        score = (dots.relu() * linear(x, ip + "weights_proj").unsqueeze(-1)).sum(2)
        order = score.masked_fill(age < 5, -torch.inf).argsort(dim=-1, descending=True, stable=True)
        mask = mask | ((age >= 5) & (order.argsort(-1) < 2))
        sink = weights[core + "softmax_offset"]
    scores = torch.einsum("bthd,bkhd->bthk", q, k) / math.sqrt(32)
    scores = scores.masked_fill(~mask.unsqueeze(2), -torch.inf)
    probs = torch.cat([scores, sink[:, None].expand(b, s, 4, 1)], -1).softmax(-1)[..., :-1]
    out = torch.einsum("bthk,bkhd->bthd", probs, v)
    out = (torch.eye(4) + weights[a + "vha_postmix_V"] @ weights[a + "vha_postmix_U"].T) @ out
    if not i:
        parts = rotate(out, -1).flatten(2).chunk(2, -1)
        out = torch.cat([F.linear(z, w) for z, w in zip(parts, weights[a + "linear_o_group_proj"].chunk(2))], -1)
    y = linear(out.flatten(2) * linear(latent, a + "gate_proj").sigmoid(), a + "o_proj")
    x, post, residual = mix(residual + post * y.unsqueeze(2), "mlp", "post_attention_layernorm")

    def expert(z, name, names=("w1", "w3", "w2")):
        g, u = (linear(z, name + "." + k) for k in names[:2])
        return linear(100 * torch.tanh(g / 4) * g.sigmoid() * torch.tanh(u / 25), name + "." + names[2])

    if i:
        p = "block_sparse_moe."
        scores = linear(x, p + "gate").sigmoid() + F.linear(x, weights[p + "gate.weight_1"]).sigmoid()
        indices = (scores + weights[p + "e_score_correction_bias"]).topk(2).indices
        selected = torch.zeros_like(scores).scatter(2, indices, scores.gather(2, indices))
        probs = F.normalize(selected, p=1, dim=2) * weights[p + "gate.routed_scaling_factor_param"]
        z = linear(x, p + "fc1_latent_proj")
        routed = sum(expert(z, p + f"experts.{e}") * probs[..., e, None] for e in range(4))
        y = linear(norm(routed, p + "latent_norm"), p + "fc2_latent_proj") + expert(x, p + "shared_experts")
    else:
        y = expert(x, "mlp", ("gate_proj", "up_proj", "down_proj"))
    return (residual + post * y.unsqueeze(2)).flatten(2)


def test_invalid_config(toy):
    arch, _ = toy
    cfg = dict(arch.cfg, hidden_act="silu")
    (arch.path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="SiTU"):
        load_arch(arch.path, device="cpu")


def test_parity_and_faults(toy):
    arch, _ = toy
    ids = torch.arange(131)[None]
    a = x = arch.embed(ids).requires_grad_()
    b = ref = arch.ck.get("model.embed_tokens.weight")[ids].repeat(1, 1, 4).requires_grad_()
    for i in range(2):
        layer = arch.build_layer(i)
        actual = arch.run_layer(layer, i, x)
        ref = _dense_reference(arch, i, ref)
        torch.testing.assert_close(actual, ref, atol=5e-6, rtol=1e-4)
        short = arch.run_layer(layer, i, x[:, :127])
        torch.testing.assert_close(short, ref[:, :127], atol=5e-6, rtol=1e-4)
        raw = arch.read_layer(i)
        raw["self_attn.o_proj.weight"] = raw["self_attn.o_proj.weight"][:-1]
        with pytest.raises(ValueError, match="o_proj.weight shape"):
            arch.build_layer(i, raw)
        fault = arch.build_layer(i)
        fault.self_attn.o_proj.weight.zero_()
        assert (actual - arch.run_layer(fault, i, x)).abs().max() > .01
        x = actual

    actual = arch.logits(arch.final(x), arch.head_weight())
    get = arch.ck.get
    z = F.rms_norm(ref, (arch.W,), eps=1e-6) @ get("model.mhc_contract.hc_head_fn")
    mix = (z * get("model.mhc_contract.hc_head_scale") + get("model.mhc_contract.hc_head_base")).sigmoid()
    y = torch.einsum("bsm,bsmd->bsd", mix + 1e-6, ref.unflatten(-1, (4, -1)))
    logits = F.linear(F.rms_norm(y, (256,), get("model.norm.weight"), 1e-6), get("lm_head.weight"))
    ranges, coeff = get("model.lm_head.multimax_ranges"), get("model.lm_head.multimax_ts")
    expected = logits + sum(t * ((logits - r) * (-1) ** (j + 1)).relu() ** (1 + j // 2)
                            for j, (r, t) in enumerate(zip(ranges, coeff)))
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=1e-4)
    probe = torch.randn(actual.shape, generator=torch.Generator().manual_seed(6))
    dx = torch.autograd.grad(actual, a, probe)[0]
    assert dx.abs().max() > 0
    torch.testing.assert_close(dx, torch.autograd.grad(expected, b, probe)[0], atol=5e-4, rtol=5e-4)

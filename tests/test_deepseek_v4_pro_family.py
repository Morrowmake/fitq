# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of the Pro layout, independent dense reference and calibration hooks."""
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
from fitq.convert.families.deepseek_v4_pro import DeepSeekV4ProArch, DeepSeekV4ProBlock
from fitq.convert.roles import UnknownRole
from tests.test_deepseek_v41_family import _pack_fp8_e8m0_2d, _pack_mxfp4_i8

PRO = dict(model_type="deepseek_v4", hidden_size=7168, num_hidden_layers=61, n_routed_experts=384)


def test_profile(tmp_path):
    st = settings.for_config(PRO)
    assert st.name == "deepseek_v4_pro"
    assert st.classify("layers.0.ffn.gate.tid2eid") == ("router", "exact")
    assert st.classify("layers.2.attn.indexer.compressor.ape") == ("exact_misc", "exact")
    assert st.classify("mtp.2.confidence_head.proj.weight") == ("mtp", "exact")
    assert st.classify("hc_head_fn") == ("mixer_final", "exact")
    with pytest.raises(UnknownRole):
        st.classify("layers.0.attn.indexer.mystery.weight")
    with pytest.raises(UnknownRole):
        st.classify("mtp.0.ffn.mystery.weight")
    for cfg in ({"model_type": "deepseek_v4"}, dict(PRO, hidden_size=4096), dict(PRO, num_hidden_layers=43)):
        with pytest.raises(settings.ConfigMismatch):
            settings.for_config(cfg)
        with pytest.raises(settings.ConfigMismatch):
            st.bind(cfg)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}))
    save_file({"norm.weight": torch.ones(16)}, str(tmp_path / "model.safetensors"))
    # A known but unsupported variant must never silently use generic planning.
    for profile in (None, st.path):
        with pytest.raises(settings.ConfigMismatch):
            automap.inspect_model(tmp_path, model_settings=profile)


@pytest.fixture
def toy(tmp_path):
    # Scale just the profile's identity fields for this deliberately tiny checkpoint.
    model = tmp_path / "model"
    model.mkdir()
    cfg = dict(
        model_type="deepseek_v4", num_hidden_layers=2, num_hash_layers=1, hidden_size=128,
        vocab_size=160, moe_intermediate_size=128, n_routed_experts=4, num_experts_per_tok=2,
        n_shared_experts=1, scoring_func="sqrtsoftplus", norm_topk_prob=True, topk_method="noaux_tc",
        routed_scaling_factor=2.5, swiglu_limit=0.5, hidden_act="silu", tie_word_embeddings=False,
        num_attention_heads=4, num_key_value_heads=1, head_dim=32, o_groups=2, o_lora_rank=32,
        q_lora_rank=32, qk_rope_head_dim=8, compress_rope_theta=160000, sliding_window=5,
        index_head_dim=16, index_n_heads=2, index_topk=2, compress_ratios=[128, 4, 0],
        hc_mult=4, hc_sinkhorn_iters=4, hc_eps=1e-6, rms_norm_eps=1e-6,
        quantization_config=dict(quant_method="fp8", weight_block_size=[128, 128], scale_fmt="ue8m0"),
    )
    (model / "config.json").write_text(json.dumps(cfg))
    profile = tmp_path / "toy.json"
    doc = json.loads(settings.for_config(PRO).path.read_text())
    doc["match"]["config_equals"] = {k: cfg[k] for k in doc["match"]["config_equals"]}
    profile.write_text(json.dumps(doc))
    g = torch.Generator().manual_seed(22)

    def rand(*shape):
        return torch.randn(*shape, generator=g) * 0.06

    weights = {
        "embed.weight": rand(160, 128), "head.weight": rand(160, 128), "norm.weight": torch.ones(128),
        "hc_head_fn": rand(4, 512), "hc_head_base": rand(4), "hc_head_scale": torch.ones(1),
    }
    for i in range(2):
        prefix = f"layers.{i}."
        with torch.device("meta"):
            block = DeepSeekV4ProBlock(SimpleNamespace(**cfg), i)
        for name, t in block.state_dict().items():
            key = prefix + name
            if name.startswith("ffn.experts."):
                continue
            if name.endswith("tid2eid"):
                weights[key] = torch.rand(160, 4, generator=g).argsort(-1)[:, :2].contiguous()
            elif name.endswith(("norm.weight", "_scale")):
                weights[key] = torch.ones(t.shape)
            elif name == "attn.wq_b.weight":
                weights[key], weights[key[:-6] + "scale"] = _pack_fp8_e8m0_2d(rand(*t.shape), 128, 128)
            else:
                weights[key] = rand(*t.shape)
        for e in range(4):
            for w in ("w1", "w2", "w3"):
                key = f"{prefix}ffn.experts.{e}.{w}"
                weights[key + ".weight"], weights[key + ".scale"] = _pack_mxfp4_i8(rand(128, 128))
    save_file(weights, str(model / "model.safetensors"))
    arch = load_arch(model, device="cpu", dtype=torch.float32, settings=profile)
    assert isinstance(arch, DeepSeekV4ProArch)
    yield arch, profile
    arch.ck.close()


def test_calibration(toy, tmp_path):
    arch, profile = toy
    info = automap.inspect_model(arch.path, model_settings=profile)
    assert info["carry_mult"] == 4 and info["n_experts"] == 4
    assert automap.generate(arch.path, bpw=4.0, model_settings=profile, max_expert_codes_per_layer=3)["width_map"]
    assert arch.ck.blockfp("layers.0.ffn.experts.0.w1.weight").kind == "mxfp4"
    assert arch.ck.blockfp("layers.1.attn.wq_b.weight").kind == "fp8_e8m0_2d"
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


def _dense_reference(arch, i, carry, ids):
    """Read checkpoint tensors directly. Use a dense mask, explicit pooling windows and all experts."""
    tc = arch.tc
    b, s, _ = carry.shape
    p = arch.layer_prefix(i)
    weights = {n[len(p):]: arch.ck.get(n) for n in arch.ck.names(p)}

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"])

    def norm(x, name):
        return F.rms_norm(x, (x.shape[-1],), weights[name + ".weight"], tc.rms_norm_eps)

    def reduce(h, part):
        prefix = "hc_" + part
        a, c, d = weights[prefix + "_scale"]
        mix = F.linear(F.rms_norm(h.flatten(2), (arch.W,), eps=tc.rms_norm_eps), weights[prefix + "_fn"])
        pre, post, mat = (mix * torch.cat((a.expand(4), c.expand(4), d.expand(16)))
                          + weights[prefix + "_base"]).split((4, 4, 16), dim=-1)
        mat = mat.view(b, s, 4, 4).softmax(-1) + tc.hc_eps
        for j in range(tc.hc_sinkhorn_iters):
            if j:
                mat = mat / (mat.sum(-1, keepdim=True) + tc.hc_eps)
            mat = mat / (mat.sum(-2, keepdim=True) + tc.hc_eps)
        reduced = torch.einsum("bsm,bsmd->bsd", pre.sigmoid() + tc.hc_eps, h)
        return norm(reduced, part + "_norm"), 2 * post.sigmoid().unsqueeze(-1), mat.transpose(-1, -2) @ h

    def rotate(x, step=1):
        rd = tc.qk_rope_head_dim
        angle = torch.outer(torch.arange(x.size(1)) * step,
                            tc.compress_rope_theta ** (-torch.arange(0, rd, 2).float() / rd))
        if x.ndim == 4:
            angle = angle.unsqueeze(1)
        a, b = x[..., -rd::2], x[..., -rd + 1::2]
        pairs = torch.stack((a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()), -1)
        return torch.cat((x[..., :-rd], pairs.flatten(-2)), dim=-1)

    h = carry.view(b, s, 4, tc.hidden_size)
    x, post, residual = reduce(h, "attn")
    r = tc.compress_ratios[i]

    def pool(name):
        v = linear(x, name + ".wkv")
        g = linear(x, name + ".wgate") + weights[name + ".ape"][torch.arange(s) % r]
        blocks = []
        for j in range(s // r):
            rows = slice(j * r, (j + 1) * r)
            val, gate = v[:, rows], g[:, rows]
            if r == 4:
                prev = slice(max(0, j - 1) * r, j * r)
                val = torch.cat((v[:, prev].chunk(2, -1)[0], val.chunk(2, -1)[1]), 1)
                gate = torch.cat((g[:, prev].chunk(2, -1)[0], gate.chunk(2, -1)[1]), 1)
            blocks.append((val * gate.softmax(1)).sum(1))
        return rotate(norm(torch.stack(blocks, 1), name + ".norm"), r)

    qr = norm(linear(x, "attn.wq_a"), "attn.q_norm")
    q = linear(qr, "attn.wq_b").view(b, s, 4, tc.head_dim)
    q = rotate(F.rms_norm(q, (tc.head_dim,), eps=tc.rms_norm_eps))
    kv = rotate(norm(linear(x, "attn.wkv"), "attn.kv_norm"))
    kv = torch.cat((kv, pool("attn.compressor")), 1)
    time = torch.arange(s)
    age = time[:, None] - time
    local = ((age >= 0) & (age < tc.sliding_window)).expand(b, -1, -1)
    visible = ((torch.arange(s // r) + 1) * r <= time[:, None] + 1).expand(b, -1, -1)
    if r == 4:
        keys = pool("attn.indexer.compressor")
        iq = rotate(linear(qr, "attn.indexer.wq_b").view(b, s, 2, tc.index_head_dim))
        iw = linear(x, "attn.indexer.weights_proj")
        score = (torch.einsum("bshd,btd->bsht", iq, keys).relu() * iw.unsqueeze(-1)).sum(2)
        order = score.masked_fill(~visible, -torch.inf).argsort(dim=-1, descending=True, stable=True)
        visible = visible & (order.argsort(-1) < tc.index_topk)
    logits = torch.einsum("bshd,btd->bsht", q, kv) / math.sqrt(tc.head_dim)
    mask = torch.cat((local, visible), -1)
    sink = weights["attn.attn_sink"].view(1, 1, -1, 1).expand(b, s, -1, 1)
    prob = torch.cat((logits.masked_fill(~mask.unsqueeze(2), -torch.inf), sink), -1).softmax(-1)
    out = rotate(torch.einsum("bsht,btd->bshd", prob[..., :-1], kv), -1)
    parts = [F.linear(t, w) for t, w in zip(out.flatten(2).chunk(2, -1), weights["attn.wo_a.weight"].chunk(2))]
    h = residual + post * linear(torch.cat(parts, -1), "attn.wo_b").unsqueeze(2)

    x, post, residual = reduce(h, "ffn")
    scores = F.softplus(linear(x, "ffn.gate")).sqrt()
    if i == 0:
        chosen = weights["ffn.gate.tid2eid"][ids]
    else:
        chosen = (scores + weights["ffn.gate.bias"]).topk(2).indices
    selected = scores.gather(2, chosen)
    coeff = torch.zeros_like(scores).scatter(2, chosen, F.normalize(selected, p=1, dim=2) * tc.routed_scaling_factor)

    def expert(name):
        limit = tc.swiglu_limit
        gate = F.silu(linear(x, name + ".w1").clamp(max=limit))
        return linear(gate * linear(x, name + ".w3").clamp(-limit, limit), name + ".w2")

    y = expert("ffn.shared_experts")
    for e in range(tc.n_routed_experts):
        y = y + coeff[..., e, None] * expert(f"ffn.experts.{e}")
    return (residual + post * y.unsqueeze(2)).flatten(2)


def test_streaming_parity_and_faults(toy):
    arch, _ = toy
    ids = torch.arange(131)[None, :]
    initial = arch.embed(ids).requires_grad_()
    ref_in = arch.ck.get("embed.weight")[ids].repeat(1, 1, 4).requires_grad_()
    actual, ref = initial, ref_in
    for i in range(2):
        layer = arch.build_layer(i)
        if i == 0:
            with pytest.raises(ValueError, match="Token-ID"):
                arch.run_layer(layer, i, actual)
            assert layer.ffn.gate.tid2eid.dtype == torch.long
            changed = arch.run_layer(layer, i, actual, ids.roll(1, 1))
        prepared, state = arch.run_layer(layer, i, actual, ids, prepare_hout=True)
        actual = arch.run_layer(layer, i, actual, ids)
        torch.testing.assert_close(arch.replay_hout_row(layer, state, prepared), actual)
        torch.testing.assert_close(arch.finish_hout_row(layer, state, layer.ffn.experts(*prepared)), actual)
        ref = _dense_reference(arch, i, ref, ids)
        torch.testing.assert_close(actual, ref, atol=3e-6, rtol=1e-4)
        if i == 0:
            assert (changed - actual).abs().max() > 1e-3
    result = arch.logits(arch.final(actual), arch.head_weight())
    normalized = F.rms_norm(ref, (arch.W,), eps=arch.tc.rms_norm_eps)
    mix = F.linear(normalized, arch.ck.get("hc_head_fn"))
    coeff = torch.sigmoid(mix * arch.ck.get("hc_head_scale") + arch.ck.get("hc_head_base")) + arch.tc.hc_eps
    hidden = torch.einsum("bsm,bsmd->bsd", coeff, ref.unflatten(-1, (4, arch.D)))
    expected = F.linear(F.rms_norm(hidden, (arch.D,), arch.ck.get("norm.weight"), arch.tc.rms_norm_eps),
                        arch.ck.get("head.weight"))
    torch.testing.assert_close(result, expected, atol=2e-5, rtol=1e-4)
    probe = torch.randn(result.shape, generator=torch.Generator().manual_seed(4))
    dx = torch.autograd.grad(result, initial, probe)[0]
    dref = torch.autograd.grad(expected, ref_in, probe)[0]
    assert dx.abs().max() > 0
    torch.testing.assert_close(dx, dref, atol=2e-4, rtol=3e-4)


def test_compression_boundaries(toy):
    arch, _ = toy
    ids = torch.arange(131)[None, :]
    full = arch.embed(ids)
    short = {s: full[:, :s] for s in (3, 4, 127, 128)}
    for i in range(2):
        layer = arch.build_layer(i)
        full = _dense_reference(arch, i, full, ids)
        for s, x in short.items():
            short[s] = arch.run_layer(layer, i, x, ids[:, :s])
            torch.testing.assert_close(short[s], full[:, :s], atol=4e-6, rtol=1e-4)


def test_invalid_tensor(toy):
    arch, _ = toy
    for i in range(2):
        raw = arch.read_layer(i)
        raw["attn.compressor.ape"] = raw["attn.compressor.ape"][:-1]
        with pytest.raises(ValueError, match="compressor.ape shape"):
            arch.build_layer(i, raw)

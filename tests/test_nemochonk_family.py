# SPDX-License-Identifier: Apache-2.0
"""CPU checks for NemoChonk: params.json conversion, tensor coverage, forward and backward parity with explicit
per-token reference loops, MXFP4 expert decoding, the draft block, and the sensitivity / H_out / convert stages."""

import hashlib
import json
import math
import re
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fitq.budget.inspect_model import inspect_model
from fitq.convert.families import load_arch
from fitq.convert.families.nemochonk import config_from_params, main
from fitq.convert.roles import UnknownRole
from fitq.convert.settings import for_config, for_model
from fitq.text.schema import detect_conv_seam_width, load_hf_tokenizer

D, STREAMS, HEADS, KEY, VALUE, RANK, LATENT, INNER, EXPERTS, TOPK = 128, 3, 2, 32, 32, 3, 64, 96, 4, 2
LUT = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])


def _params(pattern="M-M*EME", topk=5):
    dsa = dict(topk=topk, n_heads=2, head_dim=32, rope_head_dim=0, ssmax_scaling=False, norm_eps=1e-6,
               sharing=",".join("full" if c == "*" else "off" for c in pattern))
    return dict(
        dim=D, n_layers=len(pattern), head_dim=32, hidden_dim=256, n_heads=2, n_kv_heads=1, norm_eps=1e-5,
        vocab_size=128, tied_embeddings=False, max_position_embeddings=4096, nope="nope", dsa=dsa,
        moe=dict(num_experts=EXPERTS, num_experts_per_tok=TOPK, num_expert_groups=1, routed_scale=3.16,
                 expert_hidden_dim=INNER, num_shared_experts=1, expert_latent_dim=LATENT, expert_latent_rms_norm=True,
                 shortcut_moe_pos1=True, renorm_strategy="NORMALIZED_SIGMOID", use_load_balancing_bias=True,
                 router_bias_space="logit"),
        mtp=dict(n_layers=1, depth=3, norm_strategy="megatron", dspark=None, is_moe=True, dsa=dict(dsa, sharing=None)),
        hybrid_layer_pattern=pattern, ffn_type="squared_relu", squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        gdp=dict(n_qk_heads=HEADS, n_v_heads=HEADS, qk_head_dim=KEY, v_head_dim=VALUE, conv_kernel_size=4,
                 output_gate="mamba2", decay=dict(activation="softplus", lower_bound=-20.0), num_householder=RANK),
        residual=dict(wide_residual=dict(num_residuals=STREAMS, wide_embedding=False,
                                         retention=dict(init=0.999, max_forget=0.1))),
    )


def _checkpoint(path, params, seed=5, *, bf16_core=False):
    """Write the checkpoint. Return its values with the experts decoded."""
    rng = torch.Generator().manual_seed(seed)
    add_qscales = bool(params.get("quantization"))

    def rand(*shape, scale=.08):
        t = torch.randn(*shape, generator=rng) * scale
        return t.to(torch.bfloat16) if bf16_core else t

    out, plain = {}, {}

    def qscale(wkey):
        if not add_qscales:
            return
        w = out[wkey]
        out[wkey[:-len(".weight")] + ".qscale_weight"] = torch.ones((w.shape[0], w.shape[1] // 32), dtype=torch.float32)

    def norm(name, n):
        out[name] = (1 + torch.randn(n, generator=rng) * .08).to(torch.bfloat16 if bf16_core else torch.float32)

    def attention(p):
        for k, n in (("wq", 64), ("wk", 32), ("wv", 32)):
            out[f"{p}attention.{k}.weight"] = rand(n, D)
            qscale(f"{p}attention.{k}.weight")
        out[p + "attention.wo.weight"] = rand(D, 64)
        qscale(p + "attention.wo.weight")
        i = p + "attention.indexer."
        out[i + "wq_b.weight"], out[i + "wk.weight"], out[i + "weights_proj.weight"] = rand(64, D), rand(32, D), rand(2, D)
        qscale(i + "wq_b.weight")
        for k, n in (("q_input_norm", D), ("k_norm", 32)):
            norm(f"{i}{k}.weight", n)
            out[f"{i}{k}.bias"] = rand(n)

    def moe(p):
        norm(p + "ffn_norm.weight", D)
        norm(p + "routed_expert_norm.weight", LATENT)
        out[p + "gate.weight"], out[p + "router_biases"] = rand(EXPERTS, D, scale=.3), torch.randn(EXPERTS, generator=rng) * .3
        out[p + "routed_expert_down_proj.weight"], out[p + "routed_expert_up_proj.weight"] = rand(LATENT, D), rand(D, LATENT)
        out[p + "shared_experts.w1.weight"], out[p + "shared_experts.w2.weight"] = rand(INNER, D), rand(D, INNER)
        qscale(p + "shared_experts.w1.weight")
        qscale(p + "shared_experts.w2.weight")
        for e in range(EXPERTS):
            for k, rows, cols in (("w1", INNER, LATENT), ("w2", LATENT, INNER)):
                name = f"{p}experts.{e}.{k}.weight"
                packed = torch.randint(256, (rows, cols // 2), dtype=torch.uint8, generator=rng)
                scale = torch.randint(121, 124, (rows, cols // 32), dtype=torch.uint8, generator=rng)
                out[name], out[name + "_scale"] = packed, scale
                codes = torch.stack([packed % 16, packed // 16], -1).flatten(1)
                plain[name] = LUT[codes.long()] * torch.exp2(scale.float() - 127).repeat_interleave(32, 1)

    def connection(p):
        out[p + ".reader.read_logit"] = rand(STREAMS, scale=1)
        out[p + ".writer.write_logit"] = rand(STREAMS, scale=1)
        out[p + ".writer.discount.retention_logit"] = rand(STREAMS, scale=1)

    out["tok_embeddings.weight"], out["output.weight"] = rand(128, D, scale=.5), rand(128, D)
    norm("norm.weight", D)
    out["wide_residual_readout.read_logit"] = rand(STREAMS, scale=1)
    pattern = params["hybrid_layer_pattern"]
    for l, kind in enumerate(pattern):
        p = f"layers.{l}."
        if kind in "M*":
            norm(p + "attention_norm.weight", D)
            connection(p + "attention_connection")
        if kind == "M":
            a, value = p + "attention.", HEADS * VALUE
            for k, n in (("q", HEADS * KEY), ("k", RANK * HEADS * KEY), ("v", RANK * value)):
                out[f"{a}w{k}.weight"], out[f"{a}{k}_conv1d.weight"] = rand(n, D), rand(n, 4, scale=.5)
            out[a + "wo_gate.weight"], out[a + "wo.weight"] = rand(value, D), rand(D, value)
            out[a + "w_decay.weight"], out[a + "w_beta.weight"] = rand(HEADS, D), rand(HEADS * RANK, D)
            out[a + "decay.A_log"], out[a + "decay.dt_bias"] = rand(HEADS, scale=1), rand(HEADS, scale=1)
            norm(a + "o_norm.weight", value)
        elif kind == "*":
            attention(p)
        elif kind == "-":
            norm(p + "ffn_norm.weight", D)
            connection(p + "ffn_connection")
            out[p + "ffn.ffn.w1.weight"], out[p + "ffn.ffn.w2.weight"] = rand(256, D), rand(D, 256)
            qscale(p + "ffn.ffn.w1.weight")
            qscale(p + "ffn.ffn.w2.weight")
        if pattern[l + 1:l + 2] == "E":
            moe(p)
            connection(p + "ffn_connection")
            out[p + "shortcut_moe_reader.read_logit"] = rand(STREAMS, scale=1)
            norm(p + "shortcut_moe_pre_norm.weight", D)
    attention("mtp_layers.0.")
    moe("mtp_layers.0.")
    norm("mtp_layers.0.attention_norm.weight", D)
    if params["mtp"].get("shortcut_moe"):
        norm("mtp_layers.0.shortcut_moe_pre_norm.weight", D)
    out["mtp_linear.weight"] = rand(D, 2 * D)
    qscale("mtp_linear.weight")
    for k in ("mtp_norm", "mtp_norm_e", "mtp_norm_h"):
        norm(k + ".weight", D)
    out["vision_encoder.ln_pre.weight"] = torch.ones(16)
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config_from_params(params)))
    save_file(out, path / "consolidated-00001-of-00001.safetensors")
    return {**{k: v for k, v in out.items() if v.dtype != torch.uint8}, **plain}


# -- reference: one row [T, D], scalar time steps -------------------------------------------------------------------------
def _norm(x, w):
    return x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt() * w


def _relu2(x):
    return (16 * (x / 16).tanh()).relu() ** 2


def _read(s, w, name):
    return sum(w[name][i].sigmoid() * s[i] for i in range(STREAMS))


def _write(s, w, name, y):
    keep = [1 - .1 * (-w[name + ".discount.retention_logit"][i]).sigmoid() for i in range(STREAMS)]
    return [s[i] * keep[i] + 2 * w[name + ".write_logit"][i].sigmoid() * y for i in range(STREAMS)]


def _gdp(x, w, lower_bound=-20.0):
    def filtered(k):
        u = F.pad(x @ w[f"attention.w{k}.weight"].T, (0, 0, 3, 0))
        return F.silu(sum(u[j:j + len(x)] * w[f"attention.{k}_conv1d.weight"][:, j] for j in range(4)))

    q = filtered("q").view(-1, HEADS, KEY)
    k, v = filtered("k").view(-1, HEADS, RANK, KEY), filtered("v").view(-1, HEADS, RANK, VALUE)
    decay = -w["attention.decay.A_log"].exp() * F.softplus(
        x @ w["attention.w_decay.weight"].T + w["attention.decay.dt_bias"])
    if lower_bound is not None:
        decay = decay.clamp(min=lower_bound)
    beta = (x @ w["attention.w_beta.weight"].T).sigmoid().view(-1, HEADS, RANK)
    rows = []
    for h in range(HEADS):
        state, head = torch.zeros(VALUE, KEY), []
        for t in range(len(x)):
            state = state * decay[t, h].exp()
            for r in range(RANK):
                kt = k[t, h, r] / (k[t, h, r].square().sum() + 1e-6).sqrt()
                state = state + beta[t, h, r] * torch.outer(v[t, h, r] - state @ kt, kt)
            head.append(state @ (q[t, h] / (q[t, h].square().sum() + 1e-6).sqrt()) / math.sqrt(KEY))
        head = torch.stack(head) * F.silu((x @ w["attention.wo_gate.weight"].T).view(-1, HEADS, VALUE)[:, h])
        rows.append(head / (head.square().mean(-1, keepdim=True) + 1e-5).sqrt())
    return (torch.cat(rows, -1) * w["attention.o_norm.weight"]) @ w["attention.wo.weight"].T


def _mqa(x, w, topk):
    def ln(y, name):
        return F.layer_norm(y, y.shape[-1:], w[name + ".weight"], w[name + ".bias"], 1e-6)

    i = "attention.indexer."
    iq = (ln(x, i + "q_input_norm") @ w[i + "wq_b.weight"].T).view(-1, 2, 32)
    ik, iw = ln(x @ w[i + "wk.weight"].T, i + "k_norm"), x @ w[i + "weights_proj.weight"].T
    q = (x @ w["attention.wq.weight"].T).view(-1, 2, 32)
    k, v = x @ w["attention.wk.weight"].T, x @ w["attention.wv.weight"].T
    rows = []
    for t in range(len(x)):
        score = sum(iw[t, h] * (ik[:t + 1] @ iq[t, h]).relu() for h in range(2))
        keep = score.argsort(descending=True, stable=True)[:topk]
        rows.append(torch.cat([(k[keep] @ q[t, h] / math.sqrt(32)).softmax(0) @ v[keep] for h in range(2)]))
    return torch.stack(rows) @ w["attention.wo.weight"].T


def _moe(x, w, bias_space="logit"):
    logits = x @ w["gate.weight"].T
    z = x @ w["routed_expert_down_proj.weight"].T
    rows = []
    for t in range(len(x)):
        if bias_space == "score":
            scores = logits[t].sigmoid()
            ids = (scores + w["router_biases"]).argsort(descending=True)[:TOPK]
            p = scores[ids]
        else:
            ids = (logits[t] + w["router_biases"]).argsort(descending=True)[:TOPK]
            p = logits[t, ids].sigmoid()
        rows.append(sum(3.16 * p[i] / p.sum() * (_relu2(z[t] @ w[f"experts.{e}.w1.weight"].T)
                                                 @ w[f"experts.{e}.w2.weight"].T) for i, e in enumerate(ids.tolist())))
    return _norm(torch.stack(rows), w["routed_expert_norm.weight"]) @ w["routed_expert_up_proj.weight"].T


def _shared(x, w, p="shared_experts"):
    return _relu2(x @ w[p + ".w1.weight"].T) @ w[p + ".w2.weight"].T


def _sublayer(s, w, pattern, l, topk, *, lower_bound=-20.0, bias_space="logit"):
    kind, before = pattern[l], s
    if kind == "E":
        return s
    if kind in "M*":
        x = _norm(_read(s, w, "attention_connection.reader.read_logit"), w["attention_norm.weight"])
        s = _write(s, w, "attention_connection.writer", _gdp(x, w, lower_bound=lower_bound) if kind == "M" else _mqa(x, w, topk))
    if kind == "-":
        y = _shared(_norm(_read(s, w, "ffn_connection.reader.read_logit"), w["ffn_norm.weight"]), w, "ffn.ffn")
    elif pattern[l + 1:l + 2] == "E":
        y = _moe(_norm(_read(before, w, "shortcut_moe_reader.read_logit"), w["shortcut_moe_pre_norm.weight"]), w, bias_space=bias_space)
        y = y + _shared(_norm(_read(s, w, "ffn_connection.reader.read_logit"), w["ffn_norm.weight"]), w)
    else:
        return s
    return _write(s, w, "ffn_connection.writer", y)


def _local(weights, prefix):
    return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("nemochonk") / "model"
    params = _params()
    return path, params, _checkpoint(path, params)


def test_params_conversion(tmp_path):
    cfg = config_from_params(_params())
    assert cfg["sublayer_types"] == ["linear_attention", "feed_forward", "linear_attention", "indexed_attention",
                                     "merged_experts", "linear_attention", "merged_experts"]
    st = for_config(cfg)
    assert st.name == "nemochonk" and st.layer_types == tuple(cfg["sublayer_types"])
    assert detect_conv_seam_width(cfg) == 4
    src = tmp_path / "src"
    src.mkdir()
    (src / "params.json").write_text(json.dumps(_params()))
    (src / "consolidated.safetensors").write_bytes(b"x")
    subprocess.run([sys.executable, "-m", "fitq.convert.families.nemochonk", src, tmp_path / "out"], check=True)
    assert json.loads((tmp_path / "out" / "config.json").read_text()) == cfg
    assert (tmp_path / "out" / "consolidated.safetensors").read_bytes() == b"x"
    # Nano-95B options are accepted (score-space router bias, MTP shortcut MoE, unbounded GDP decay, OCP MXFP8 core metadata)
    nano_p = _nano_params()
    nano_cfg = config_from_params(nano_p)
    assert nano_cfg["router_bias_space"] == "score"
    assert nano_cfg["mtp_shortcut_moe"] is True
    assert nano_cfg["gdp_decay_lower_bound"] is None
    for edit in (
        lambda p: p["moe"].update(router_bias_space="unknown"),
        lambda p: p.update(quantization={"core": "mxfp8"}),
        lambda p: p.update(quantization={**_nano_params()["quantization"], "quantize_kv_a": True}),
        lambda p: p.update(quantization={**_nano_params()["quantization"], "block_size_in": 64}),
        lambda p: p["dsa"].update(sharing=",".join(["off"] * 7)),
        lambda p: p.update(hybrid_layer_pattern="M-EM*EM"),
    ):
        bad = _params()
        edit(bad)
        with pytest.raises(ValueError, match="not a supported"):
            config_from_params(bad)


def test_tokenizer_loads_next_to_the_config(tmp_path):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    cfg = config_from_params(_params())
    Tokenizer(WordLevel({"a": 0, "b": 1}, unk_token="a")).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert load_hf_tokenizer(tmp_path, local_only=True).convert_tokens_to_ids(["b", "a"]) == [1, 0]


def test_model_view_never_writes_into_the_source(tmp_path):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "params.json").write_text(json.dumps(_params()))
    (src / "config.json").write_bytes(b"the source's own config")
    (src / "consolidated.safetensors").write_bytes(b"x")
    (tmp_path / "alias").symlink_to(src)

    def state():
        return {str(p.relative_to(src)): p.read_bytes() for p in src.rglob("*") if p.is_file()}, sorted(src.rglob("*"))

    before = state()
    assert main([str(src), str(tmp_path / "out")]) == 0
    assert state() == before
    config = tmp_path / "out" / "config.json"
    assert not config.is_symlink() and json.loads(config.read_text())["model_type"] == "nemochonk"
    for out in (src, src / "view", src / "sub" / "view", tmp_path / "alias", tmp_path / "alias" / "view"):
        with pytest.raises(SystemExit):
            main([str(src), str(out)])
        assert state() == before
    with pytest.raises(FileExistsError):
        main([str(src), str(tmp_path / "out")])


def test_roles(tiny):
    path, _, weights = tiny
    st = for_model(path)
    for name in load_file(path / "consolidated-00001-of-00001.safetensors"):
        st.classify(name)
    assert st.classify("layers.0.attention.wq.weight") == ("linear_attn", "packed")
    assert st.classify("layers.3.attention.wq.weight") == ("attn", "packed")
    assert st.classify("mtp_layers.0.experts.3.w2.weight") == ("mtp_experts", "packed")
    with pytest.raises(UnknownRole):
        st.classify("layers.0.attention.unknown.weight")
    info = inspect_model(path)
    assert info["n_experts"] == EXPERTS and info["hc_mult"] == STREAMS


def test_experts_decode_exactly(tiny):
    path, _, weights = tiny
    arch = load_arch(path, device="cpu", dtype=torch.bfloat16)
    ex = arch.experts(arch.build_layer(3))
    assert arch.experts(arch.build_layer(1)) is None and not list(arch.build_layer(4).parameters())
    draft = arch.experts(arch.mtp_layer(arch.build_mtp()))
    for e in range(EXPERTS):
        for m, p in ((ex, "layers.3."), (draft, "mtp_layers.0.")):
            assert torch.equal(m.gate_up_proj[e].float(), weights[f"{p}experts.{e}.w1.weight"])
            assert torch.equal(m.down_proj[e].float(), weights[f"{p}experts.{e}.w2.weight"])


@pytest.mark.parametrize("name", ["layers.3.experts.2.w1.weight_scale", "mtp_layers.0.experts.1.w2.weight_scale"])
def test_nan_scale_is_refused_by_name(tiny, tmp_path, name):
    tensors = load_file(tiny[0] / "consolidated-00001-of-00001.safetensors")
    tensors[name][5, 1] = 255
    path = tmp_path / "bad"
    path.mkdir()
    (path / "config.json").write_text((tiny[0] / "config.json").read_text())
    save_file(tensors, path / "consolidated-00001-of-00001.safetensors")
    arch = load_arch(path, device="cpu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=re.escape(name) + ".*0xFF"):
        arch.build_mtp() if name.startswith("mtp") else arch.build_layer(3)


def test_forward_backward(tiny):
    path, params, weights = tiny
    arch = load_arch(path, device="cpu", dtype=torch.float32)
    ids = torch.randint(0, 128, (2, 11), generator=torch.Generator().manual_seed(1))
    x = arch.embed(ids).requires_grad_()
    ref = [[x[b, :, i * D:(i + 1) * D] for i in range(STREAMS)] for b in range(2)]
    y, inputs = x, []
    for l in range(arch.n_layers):
        inputs.append(y.detach())
        y = arch.run_layer(arch.build_layer(l), l, y)
        ref = [_sublayer(s, _local(weights, f"layers.{l}."), params["hybrid_layer_pattern"], l, 5) for s in ref]
        torch.testing.assert_close(y, torch.stack([torch.cat(s, -1) for s in ref]), rtol=2e-4, atol=2e-5)
    h = arch.final(y)
    expected = torch.stack([_norm(_read(s, weights, "wide_residual_readout.read_logit"), weights["norm.weight"]) for s in ref])
    torch.testing.assert_close(h, expected, rtol=2e-4, atol=2e-5)
    seed = torch.randn(h.shape, generator=torch.Generator().manual_seed(3))
    got, = torch.autograd.grad(h, x, seed, retain_graph=True)
    want, = torch.autograd.grad(expected, x, seed)
    # Relative to the gradient's scale: single elements cancel to nearly zero.
    assert (got - want).abs().max() < 5e-5 * want.abs().max() and (got - want).norm() < 5e-5 * want.norm()

    # Draft block: row t pairs the normed output at t with token t + 1.
    w = _local(weights, "mtp_layers.0.")
    draft = arch.run_mtp(arch.build_mtp(), h.detach(), ids)
    for b in range(2):
        e = _norm(weights["tok_embeddings.weight"][ids[b, 1:]], weights["mtp_norm_e.weight"])
        z = torch.cat([e, _norm(h[b, :-1].detach(), weights["mtp_norm_h.weight"])], -1) @ weights["mtp_linear.weight"].T
        z = z + _mqa(_norm(z, w["attention_norm.weight"]), w, 5)
        n = _norm(z, w["ffn_norm.weight"])
        z = _norm(z + _moe(n, w) + _shared(n, w), weights["mtp_norm.weight"])
        torch.testing.assert_close(draft[b], z, rtol=5e-4, atol=5e-5)

    # Planted faults: the MoE must read the streams from before the mixer, and the selection must be sparse.
    layer = arch.build_layer(3)
    clean = arch.run_layer(layer, 3, inputs[3])
    layer.shortcut_moe_reader.read_logit.data.neg_()
    assert (arch.run_layer(layer, 3, inputs[3]) - clean).abs().max() > 1e-3
    layer = arch.build_layer(3)
    layer.attention.indexer.topk = 99
    assert (arch.run_layer(layer, 3, inputs[3]) - clean).abs().max() > 1e-4


def _calib(path, ids):
    path.mkdir()
    torch.save(ids, path / "tokens.pt")
    meta = dict(text_id="tiny", rows=len(ids), seq_len=ids.shape[1],
                ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    (path / "manifest.json").write_text(json.dumps(
        {"format": "fitq-calib-ingest/1", **meta, "base_rows": len(ids), "files": {"tokens.pt": meta}}))
    return meta


def test_sensitivity_and_hout(tiny, tmp_path):
    from fitq.budget import fisher_sens
    from fitq.convert import hout

    path = tiny[0]
    ids = torch.randint(0, 128, (2, 24), generator=torch.Generator().manual_seed(2))
    meta = _calib(tmp_path / "calib", ids)
    doc = fisher_sens.run_fisher_sensitivity(
        path, tmp_path / "calib", tmp_path / "sens", device="cpu", max_rows=2, max_tokens=24, n_probes=2)["document"]
    assert {"L3.experts.gate_up", "L3.experts.down", "L5.experts.down"} <= set(doc["units"])
    assert all(math.isfinite(float(v)) for curve in doc["units"].values() for v in curve.values())
    arch = load_arch(path, device="cpu", dtype=torch.float32)
    hout.build(arch, ids, tmp_path / "hout", seed=0, text=meta, experts="off", log=lambda *_: None)
    files = {p.name for p in (tmp_path / "hout").glob("*.pt")}
    assert files == {f"layer{l:03d}.pt" for l in range(7)} | {"mtp.pt"}
    dense = torch.load(tmp_path / "hout" / "layer003.pt", weights_only=False)["dense"]
    assert {"attention.wo", "shared_experts.w1", "routed_expert_down_proj", "routed_expert_up_proj"} <= set(dense)
    assert not torch.load(tmp_path / "hout" / "layer004.pt", weights_only=False)["dense"]


@pytest.mark.parametrize("block", ["mtp_layers.0.", "mtp.layers.0."])
def test_draft_block_experts_are_found_by_name(tiny, tmp_path, block):
    """The draft block's experts are experts for the reader and for verify, with this family's names and the usual ones."""
    from fitq.format.container import read
    from fitq.format.header import Names
    from fitq.verify import _check_expert_completeness, verify_target
    from tests.test_canonical_bpw import _build_folder_with_records, _make_packed_record

    names = Names.of(for_model(tiny[0]).record_names())
    records = [_make_packed_record(f"{p}experts.{e}.{k}", "fq6", shape, layer=l, role=role)
               for p, l, role in (("layers.3.", 3, "experts"), (block, -1, "mtp")) for e in range(2)
               for k, shape in (("gate_up", (256, 64)), ("down", (64, 256)))]
    out = _build_folder_with_records(tmp_path / "package", tmp_path, records, use_direct=True, names=names)
    assert verify_target(out)["ok"]
    with read(out) as r:
        assert r.experts("mtp")["down_proj"].shape == r.experts(3)["down_proj"].shape == (2, 64, 256)
        tensors = {k: v for k, v in r.tensors.items() if k != f"{block}experts.1.down"}
    assert [e.split(":")[0] for e in _check_expert_completeness(tensors, names)] == ["layer mtp.0"]


def test_router_forward_matches_registered_router_on_ties():
    """NemoChonkRouter.forward and @register_router must break exact score ties identically via topk_lowest."""
    from types import SimpleNamespace
    from fitq.convert.families.nemochonk import NemoChonkRouter, _route

    tc = SimpleNamespace(num_experts=6, hidden_size=4, num_experts_per_tok=2, routed_scaling_factor=3.16)
    router = NemoChonkRouter(tc)
    with torch.no_grad():
        router.weight.zero_()
        router.router_biases.copy_(torch.tensor([0.5, 0.5, 0.5, 0.5, 0.1, 0.1]))
    x = torch.ones(2, 3, 4)
    l_fwd, w_fwd, idx_fwd = router(x)
    l_reg, w_reg, idx_reg = _route(router, x)
    assert torch.equal(idx_fwd, idx_reg)
    assert torch.equal(idx_fwd, torch.tensor([[0, 1]] * 6))
    torch.testing.assert_close(l_fwd, l_reg, rtol=0, atol=0)
    torch.testing.assert_close(w_fwd, w_reg, rtol=1e-6, atol=1e-6)


def test_heal_runs_on_merged_layers(tmp_path, monkeypatch):
    """The gate finds its clamp, and the layers whose experts belong to the mixer before them have no tensors of their own."""
    import tests.test_multi_output_convert as moc
    from fitq.heal.engine import HealConfig, heal_checkpoint
    from fitq.heal.teacher import assemble_teacher_cache, compute_teacher_ref_activations_shard, save_teacher_cache

    monkeypatch.setattr(moc.PMCode, "_encode", moc._cpu_fitq2_encode)
    model = tmp_path / "model"
    _checkpoint(model, _params("M-M*EME"))
    (model / "tokenizer.json").write_text("{}")
    calib = moc._make_calib_dir(tmp_path / "calib", rows=12, seq_len=24)
    argv = moc._base_driver_argv(model, calib, tmp_path / "pkg", tmp_path / "work")
    moc._run_driver([a for a in argv if a != "--allow-split-groups"])

    ids, mask = torch.load(calib / "tokens.pt"), torch.ones((12, 23), dtype=torch.bool)
    ref, ple, extra = compute_teacher_ref_activations_shard(model, ids, mask, device=torch.device("cpu"), eval_bs=4, rank_label="test")
    save_teacher_cache(assemble_teacher_cache(
        model, ids[:8], mask[:8], ["default"] * 8, ids[8:], mask[8:], ["default"] * 4, ref, ple, meta_extra=extra), tmp_path / "teacher.pt")
    from fitq.heal import engine as heal_engine
    seen_masks: list[list[bool]] = []
    orig_init = heal_engine.Fitq2SRowHealer.__init__

    def _spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        seen_masks.append(list(self.ckpt_mask))

    monkeypatch.setattr(heal_engine.Fitq2SRowHealer, "__init__", _spy_init)
    result = heal_checkpoint(
        model, tmp_path / "pkg", out_dir=tmp_path / "healed", teacher_cache_path=tmp_path / "teacher.pt", work_dir=tmp_path / "heal", device="cpu",
        cfg=HealConfig(steps=8, batch_rows=8, lr_max=3e-4, lr_min=3e-5, warmup_steps=1, eval_every=1, seq_len=24, micro_bs=2, eval_bs=4,
                       logit_chunk=64, ckpt_every=0, train_rows=8, val_rows=4, weight_mode="resident"))
    assert result.best_step > 0 and result.best_val_kl < result.b0_val_kl
    assert seen_masks and all(not m for m in seen_masks[-1])


def _nano_params(pattern="M-M*EME", topk=5):
    p = _params(pattern=pattern, topk=topk)
    p["moe"]["router_bias_space"] = "score"
    p["mtp"]["shortcut_moe"] = True
    p["gdp"]["decay"]["lower_bound"] = None
    p["quantization"] = {
        "qscheme_act": "BLOCK",
        "qformat_weight": "fp8_e4m3",
        "qdynamic_act": True,
        "qscheme_weight": "BLOCK",
        "use_ue8m0_for_qscales": True,
        "block_size_out": 1,
        "block_size_in": 32,
        "quantize_kv_a": False,
    }
    return p


def test_score_router_matches_registered_router_and_differs_from_logit_bias():
    """NemoChonkScoreRouter and @register_router break ties via topk_lowest and bias in sigmoid score space."""
    from types import SimpleNamespace
    from fitq.convert.families.nemochonk import NemoChonkRouter, NemoChonkScoreRouter, _route_score

    tc = SimpleNamespace(num_experts=4, hidden_size=4, num_experts_per_tok=1, routed_scaling_factor=3.16)
    srouter = NemoChonkScoreRouter(tc)
    lrouter = NemoChonkRouter(tc)

    # 1. Exact ties break to lowest index identically between forward() and @register_router.
    with torch.no_grad():
        srouter.weight.zero_()
        srouter.router_biases.copy_(torch.tensor([0.25, 0.25, 0.25, 0.1]))
    x = torch.ones(2, 3, 4)
    l_fwd, w_fwd, idx_fwd = srouter(x)
    l_reg, w_reg, idx_reg = _route_score(srouter, x)
    assert torch.equal(idx_fwd, idx_reg)
    assert torch.equal(idx_fwd, torch.zeros((6, 1), dtype=torch.long))
    torch.testing.assert_close(l_fwd, l_reg, rtol=0, atol=0)
    torch.testing.assert_close(w_fwd, w_reg, rtol=1e-6, atol=1e-6)

    # 2. Score-space bias (sigmoid(logit) + bias) picks a different expert than logit-space bias (logit + bias).
    # Expert 0: logit=4.0 (sigmoid~0.982), bias=0.0  -> logit+b=4.0,  score+b=0.982
    # Expert 1: logit=0.0 (sigmoid=0.500), bias=0.6  -> logit+b=0.6,  score+b=1.100 (wins in score space!)
    with torch.no_grad():
        w = torch.zeros(4, 4)
        w[0, 0] = 4.0
        w[2, 0] = -4.0
        w[3, 0] = -4.0
        b = torch.tensor([0.0, 0.6, 0.0, 0.0])
        srouter.weight.copy_(w)
        srouter.router_biases.copy_(b)
        lrouter.weight.copy_(w)
        lrouter.router_biases.copy_(b)
    x1 = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    ls_f, ws_f, is_f = srouter(x1)
    ls_r, ws_r, is_r = _route_score(srouter, x1)
    _, _, il_f = lrouter(x1)
    assert is_f.item() == 1 and is_r.item() == 1 and il_f.item() == 0
    torch.testing.assert_close(ls_f, ls_r, rtol=0, atol=0)
    torch.testing.assert_close(ws_f, ws_r, rtol=1e-6, atol=1e-6)


def test_nano_95b_roles_optional_bf16_qscale_weight_and_orphan_rejection(tmp_path):
    """Optional *.qscale_weight companions alongside BF16 weights are classified, skipped as companions, and orphans fail closed."""
    from fitq.convert.ckpt import Checkpoint
    from fitq.format.blockfp import BlockFPError

    params = _nano_params()
    path = tmp_path / "nano_bf16"
    _checkpoint(path, params, seed=11, bf16_core=True)

    raw_keys = list(load_file(path / "consolidated-00001-of-00001.safetensors").keys())
    qscale_keys = [k for k in raw_keys if k.endswith(".qscale_weight")]
    assert len(qscale_keys) >= 10
    assert "mtp_layers.0.shortcut_moe_pre_norm.weight" in raw_keys

    st = for_model(path)
    for name in raw_keys:
        st.classify(name)
    assert st.classify("mtp_layers.0.shortcut_moe_pre_norm.weight") == ("mtp", "exact")
    assert st.classify("mtp_linear.qscale_weight") == ("mtp", "exact")
    assert st.classify("layers.3.attention.wq.qscale_weight") == ("exact_misc", "exact")

    with Checkpoint(path) as ck:
        for k in qscale_keys:
            assert k in ck.companions and k not in ck.map and k not in ck.blocks
        assert "layers.3.attention.wq.weight" in ck.map and "layers.3.attention.wq.weight" not in ck.blocks

    info = inspect_model(path)
    assert info["has_mtp"] is True and info["has_mtp_experts"] is True
    assert info["mtp_core_bytes_by_mode"]["fq6"] > 0.0
    assert info["mtp_experts_bytes_by_mode"]["fq3"] > 0.0

    # Planted fault: an orphan *.qscale_weight with no sibling *.weight must still be refused.
    orphan_dir = tmp_path / "nano_orphan"
    orphan_dir.mkdir()
    (orphan_dir / "config.json").write_text((path / "config.json").read_text())
    tensors = load_file(path / "consolidated-00001-of-00001.safetensors")
    tensors["layers.3.attention.missing_proj.qscale_weight"] = torch.ones((64, 4), dtype=torch.float32)
    save_file(tensors, orphan_dir / "consolidated-00001-of-00001.safetensors")
    with pytest.raises(BlockFPError, match="orphan block-scaled companion"):
        Checkpoint(orphan_dir)

    # Planted faults: malformed qscale_weight dtype (I64) or 1D norm companion must be refused, and invalid router_bias_space must fail closed.
    bad_dt_dir = tmp_path / "nano_bad_qscale_dtype"
    bad_dt_dir.mkdir()
    (bad_dt_dir / "config.json").write_text((path / "config.json").read_text())
    bad_dt = load_file(path / "consolidated-00001-of-00001.safetensors")
    bad_dt["layers.3.attention.wq.qscale_weight"] = torch.ones((64, 4), dtype=torch.int64)
    save_file(bad_dt, bad_dt_dir / "consolidated-00001-of-00001.safetensors")
    with pytest.raises(BlockFPError, match="orphan block-scaled companion"):
        Checkpoint(bad_dt_dir)

    bad_1d_dir = tmp_path / "nano_1d_qscale"
    bad_1d_dir.mkdir()
    (bad_1d_dir / "config.json").write_text((path / "config.json").read_text())
    bad_1d = load_file(path / "consolidated-00001-of-00001.safetensors")
    bad_1d["layers.3.attention_norm.qscale_weight"] = torch.ones((4,), dtype=torch.float32)
    save_file(bad_1d, bad_1d_dir / "consolidated-00001-of-00001.safetensors")
    with pytest.raises(BlockFPError, match="orphan block-scaled companion"):
        Checkpoint(bad_1d_dir)

    bad_rb_dir = tmp_path / "nano_bad_router_bias"
    bad_rb_dir.mkdir()
    bad_cfg = json.loads((path / "config.json").read_text())
    bad_cfg["router_bias_space"] = "unknown"
    (bad_rb_dir / "config.json").write_text(json.dumps(bad_cfg))
    save_file(load_file(path / "consolidated-00001-of-00001.safetensors"), bad_rb_dir / "consolidated-00001-of-00001.safetensors")
    arch_bad = load_arch(bad_rb_dir, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="router_bias_space"):
        arch_bad.build_layer(3)


def test_nano_95b_forward_backward_parity_and_planted_faults(tmp_path):
    """Nano-95B score-space router bias, unbounded GDP decay, and MTP shortcut_moe match reference forward/backward."""
    params = _nano_params()
    path = tmp_path / "nano_f32"
    weights = _checkpoint(path, params, seed=13, bf16_core=False)
    # Push layer 0 A_log high so decay drops below -20, proving gdp_decay_lower_bound=None is genuinely unclamped.
    raw = load_file(path / "consolidated-00001-of-00001.safetensors")
    raw["layers.0.attention.decay.A_log"] = torch.full((HEADS,), 3.5)
    raw["layers.0.attention.decay.dt_bias"] = torch.full((HEADS,), 2.0)
    save_file(raw, path / "consolidated-00001-of-00001.safetensors")
    weights["layers.0.attention.decay.A_log"] = raw["layers.0.attention.decay.A_log"]
    weights["layers.0.attention.decay.dt_bias"] = raw["layers.0.attention.decay.dt_bias"]

    arch = load_arch(path, device="cpu", dtype=torch.float32)
    ids = torch.randint(0, 128, (2, 11), generator=torch.Generator().manual_seed(7))
    x = arch.embed(ids).requires_grad_()
    ref = [[x[b, :, i * D:(i + 1) * D] for i in range(STREAMS)] for b in range(2)]
    y = x
    for l in range(arch.n_layers):
        layer = arch.build_layer(l)
        if hasattr(layer, "gate"):
            assert type(layer.gate).__name__ == "NemoChonkScoreRouter"
        y = arch.run_layer(layer, l, y)
        ref = [_sublayer(s, _local(weights, f"layers.{l}."), params["hybrid_layer_pattern"], l, 5,
                         lower_bound=None, bias_space="score") for s in ref]
        torch.testing.assert_close(y, torch.stack([torch.cat(s, -1) for s in ref]), rtol=2e-4, atol=2e-5)
    h = arch.final(y)
    expected = torch.stack([_norm(_read(s, weights, "wide_residual_readout.read_logit"), weights["norm.weight"]) for s in ref])
    torch.testing.assert_close(h, expected, rtol=2e-4, atol=2e-5)
    seed = torch.randn(h.shape, generator=torch.Generator().manual_seed(9))
    got, = torch.autograd.grad(h, x, seed, retain_graph=True)
    want, = torch.autograd.grad(expected, x, seed)
    assert (got - want).abs().max() < 5e-5 * want.abs().max() and (got - want).norm() < 5e-5 * want.norm()

    # Verify layer 0 unclamped GDP actually sees decay < -20 and diverges from a clamped reference.
    l0 = _local(weights, "layers.0.")
    x0 = _norm(_read([x[0, :, i * D:(i + 1) * D].detach() for i in range(STREAMS)], l0, "attention_connection.reader.read_logit"),
               l0["attention_norm.weight"])
    raw_decay = -l0["attention.decay.A_log"].exp() * F.softplus(
        x0 @ l0["attention.w_decay.weight"].T + l0["attention.decay.dt_bias"])
    assert raw_decay.min().item() < -20.0
    assert (_gdp(x0, l0, lower_bound=None) - _gdp(x0, l0, lower_bound=-1.0)).abs().max() > 1e-4

    # Draft block with shortcut_moe=True: routed MoE reads pre-attention `before` via shortcut_moe_pre_norm.
    w = _local(weights, "mtp_layers.0.")
    mtp_mod = arch.build_mtp()
    assert hasattr(mtp_mod.layers[0], "shortcut_moe_pre_norm")
    assert type(mtp_mod.layers[0].gate).__name__ == "NemoChonkScoreRouter"
    draft = arch.run_mtp(mtp_mod, h.detach(), ids)
    for b in range(2):
        e = _norm(weights["tok_embeddings.weight"][ids[b, 1:]], weights["mtp_norm_e.weight"])
        before = torch.cat([e, _norm(h[b, :-1].detach(), weights["mtp_norm_h.weight"])], -1) @ weights["mtp_linear.weight"].T
        z = before + _mqa(_norm(before, w["attention_norm.weight"]), w, 5)
        routed_in = _norm(before, w["shortcut_moe_pre_norm.weight"])
        n = _norm(z, w["ffn_norm.weight"])
        out_b = _norm(z + _moe(routed_in, w, bias_space="score") + _shared(n, w), weights["mtp_norm.weight"])
        torch.testing.assert_close(draft[b], out_b, rtol=5e-4, atol=5e-5)

    # Planted fault: negating MTP shortcut_moe_pre_norm changes the draft output.
    mtp_mod.layers[0].shortcut_moe_pre_norm.weight.data.neg_()
    assert (arch.run_mtp(mtp_mod, h.detach(), ids) - draft).abs().max() > 1e-3


def test_nano_95b_drafter_experts_e2e_convert(tmp_path, monkeypatch):
    """Nano-95B checkpoint with *.qscale_weight and MTP shortcut_moe converts cleanly with --mtp and --mtp-experts."""
    import tests.test_multi_output_convert as moc
    from fitq.verify import verify_target

    monkeypatch.setattr(moc.PMCode, "_encode", moc._cpu_fitq2_encode)
    model = tmp_path / "nano_model"
    _checkpoint(model, _nano_params("M-M*EME"), seed=17, bf16_core=True)
    (model / "tokenizer.json").write_text("{}")
    calib = moc._make_calib_dir(tmp_path / "calib", rows=8, seq_len=24)
    out = tmp_path / "pkg"
    argv = moc._base_driver_argv(model, calib, out, tmp_path / "work", extra=["--mtp", "fq6", "--mtp-experts", "fq3"])
    moc._run_driver([a for a in argv if a != "--allow-split-groups"])

    assert verify_target(out)["ok"]
    man = json.loads((out / "fitq_manifest.json").read_text())
    tensors = man["tensors"]
    assert "mtp_layers.0.shortcut_moe_pre_norm.weight" in tensors
    assert tensors["mtp_layers.0.shortcut_moe_pre_norm.weight"]["kind"] == "exact"
    assert not any(k.endswith(".qscale_weight") for k in tensors)
    assert tensors["mtp_linear.weight"]["code"] == "fq6"
    assert tensors["mtp_layers.0.experts.0.gate_up"]["code"] == "fq3"
    assert tensors["mtp_layers.0.experts.0.down"]["code"] == "fq3"
    assert man["meta"]["recipe"]["mtp_experts"] == "fq3"


def test_nemochonk_main_writes_chat_template_and_preserves_existing(tmp_path):
    """nemochonk.main() emits canonical chat_template.jinja when absent and preserves an existing source template."""
    from fitq.convert.families.nemochonk import NEMOCHONK_CHAT_TEMPLATE

    # 1. Source without chat_template.jinja -> out gets canonical chat_template.jinja (non-symlink), source untouched
    src = tmp_path / "src_no_tmpl"
    src.mkdir()
    (src / "params.json").write_text(json.dumps(_params()), encoding="utf-8")
    (src / "consolidated.safetensors").write_bytes(b"x")
    out = tmp_path / "out_no_tmpl"
    assert main([str(src), str(out)]) == 0
    assert not (src / "chat_template.jinja").exists()
    out_tmpl = out / "chat_template.jinja"
    assert out_tmpl.is_file() and not out_tmpl.is_symlink()
    assert out_tmpl.read_text(encoding="utf-8") == NEMOCHONK_CHAT_TEMPLATE
    assert (out / "config.json").is_file() and not (out / "config.json").is_symlink()

    # 2. Source WITH existing chat_template.jinja -> symlinked cleanly, never clobbered
    src2 = tmp_path / "src_with_tmpl"
    src2.mkdir()
    (src2 / "params.json").write_text(json.dumps(_params()), encoding="utf-8")
    (src2 / "consolidated.safetensors").write_bytes(b"x")
    custom_tmpl = "{{ 'custom-template' }}"
    (src2 / "chat_template.jinja").write_text(custom_tmpl, encoding="utf-8")
    out2 = tmp_path / "out_with_tmpl"
    assert main([str(src2), str(out2)]) == 0
    out2_tmpl = out2 / "chat_template.jinja"
    assert out2_tmpl.is_symlink()
    assert out2_tmpl.read_text(encoding="utf-8") == custom_tmpl
    assert (src2 / "chat_template.jinja").read_text(encoding="utf-8") == custom_tmpl


def test_nemochonk_emitted_chat_template_jinja_and_chat_integration(tmp_path):
    """Emitted NemoChonk chat_template.jinja renders generation, non-reasoning, reasoning, and tool calls cleanly."""
    jinja2 = pytest.importorskip("jinja2")
    from fitq.convert.families.nemochonk import NEMOCHONK_CHAT_TEMPLATE
    from fitq.text import chat as fq_chat
    from fitq.text import ingest as fq_ingest

    src = tmp_path / "src_j"
    src.mkdir()
    (src / "params.json").write_text(json.dumps(_params()), encoding="utf-8")
    out = tmp_path / "out_j"
    assert main([str(src), str(out)]) == 0
    tmpl_src = (out / "chat_template.jinja").read_text(encoding="utf-8")
    assert tmpl_src == NEMOCHONK_CHAT_TEMPLATE

    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)

    def _raise_exc(msg: str):
        raise jinja2.TemplateError(msg)

    env.globals["raise_exception"] = _raise_exc
    compiled = env.from_string(tmpl_src)

    def _render(messages, **kw):
        return compiled.render(messages=messages, **kw)

    user_only = [{"role": "user", "content": "Hello"}]
    # 1. add_generation_prompt=True: default -> high; explicit low/high/max; system before MODEL_SETTINGS
    r_def = _render(user_only, add_generation_prompt=True)
    assert r_def == '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hello[/INST]'
    for eff in ("low", "high", "max"):
        assert _render(user_only, add_generation_prompt=True, reasoning_effort=eff) == (
            f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{eff}"}}[/MODEL_SETTINGS][INST]Hello[/INST]'
        )
    sys_msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}]
    assert _render(sys_msgs, add_generation_prompt=True) == (
        '<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]'
        '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]'
    )

    # 2. enable_thinking=False and reasoning_effort="none" -> effort "none" + trailing [THINK][/THINK]
    want_off_gen = '<s>[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]Hello[/INST][THINK][/THINK]'
    assert _render(user_only, add_generation_prompt=True, enable_thinking=False) == want_off_gen
    assert _render(user_only, add_generation_prompt=True, reasoning_effort="none") == want_off_gen

    # 3. Completed non-reasoning transcript (both enable_thinking=False and omitted)
    plain_chat = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
    want_plain = '<s>[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]2+2?[/INST][THINK][/THINK]4</s>'
    assert _render(plain_chat, enable_thinking=False) == want_plain
    assert _render(plain_chat) == want_plain

    # 4. Completed reasoning transcript (reasoning_content -> high + [THINK]...[/THINK])
    reason_chat = [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "reasoning_content": "Add two and two.", "content": "4"},
    ]
    want_reason = (
        '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        '[INST]2+2?[/INST][THINK]Add two and two.[/THINK]4</s>'
    )
    assert _render(reason_chat) == want_reason
    assert _render(reason_chat, enable_thinking=True) == want_reason

    # 5. Multi-turn tools + tool_calls + tool response + consecutive user messages
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Lookup weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }]
    tool_chat = [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Part 1"},
        {"role": "user", "content": "Part 2"},
        {
            "role": "assistant",
            "reasoning_content": "Call weather tool.",
            "content": "",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
        },
        {"role": "tool", "content": '{"temp_c": 20}'},
        {"role": "assistant", "content": "It is 20C in Paris."},
    ]
    rendered_tools = _render(tool_chat, tools=tools)
    assert "[SYSTEM_PROMPT]Use tools.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][" in rendered_tools
    assert '][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]' in rendered_tools
    assert "[INST]Part 1\n\nPart 2[/INST]" in rendered_tools
    assert '[THINK]Call weather tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>' in rendered_tools
    assert '[TOOL_RESULTS]{"temp_c": 20}[/TOOL_RESULTS][THINK][/THINK]It is 20C in Paris.</s>' in rendered_tools

    # 6. Unsupported reasoning_effort fails cleanly
    with pytest.raises(jinja2.TemplateError, match="unsupported reasoning_effort"):
        _render(user_only, add_generation_prompt=True, reasoning_effort="bogus")

    # 7. Integration with fitq.text.chat._apply_chat_template_impl and fitq.text.ingest._render_record_text
    class _NemoJinjaTok:
        chat_template = tmpl_src

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
            return compiled.render(messages=messages, add_generation_prompt=add_generation_prompt, **kwargs)

    tok = _NemoJinjaTok()
    assert fq_chat._effort_only_missing_off_kwarg(tok) is None
    got_off, fb_off = fq_chat._apply_chat_template_impl(tok, plain_chat, enable_thinking=False)
    assert not fb_off and got_off == want_plain
    got_on, fb_on = fq_chat._apply_chat_template_impl(tok, reason_chat, enable_thinking=True)
    assert not fb_on and got_on == want_reason
    assert fq_ingest._render_record_text({"messages": plain_chat}, tok) == want_plain
    assert fq_ingest._render_record_text({"messages": reason_chat}, tok) == want_reason
    assert fq_ingest._render_record_text({"messages": tool_chat, "tools": tools}, tok) == rendered_tools

    # 8. Model settings profile declares matching thinking_switch and effort_switch
    st = for_config(config_from_params(_params()))
    assert st.chat["file"] == "chat_template.jinja"
    assert st.chat["thinking_switch"] == "enable_thinking"
    assert st.chat["effort_switch"] == {
        "name": "reasoning_effort",
        "values": ["none", "low", "high", "max"],
        "default": "high",
    }


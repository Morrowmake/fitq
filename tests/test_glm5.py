# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 CPU checks against the Transformers GLM-MoE-DSA model."""
import json
import math

import pytest
import torch

from fitq.convert import hout, settings
from fitq.convert.families import load_arch
from fitq.convert.families.glm5 import Glm5Arch, _pack_indices, _unpack_indices
from fitq.convert.roles import UnknownRole
from fitq.convert.sources import ids_sha256


def test_profile():
    st = settings.for_config({"model_type": "glm_moe_dsa"})
    assert st.arch["code_path"] == "glm5"
    assert "glm5_next" not in st.model_types and "mistral_large4" not in st.model_types
    for name, expected in (
        ("2.self_attn.indexer.wk.weight", ("indexer", "packed")),
        ("3.mlp.gate.e_score_correction_bias", ("router", "exact")),
        ("77.mlp.experts.255.down_proj.weight", ("experts", "packed")),
        ("78.mlp.experts.0.gate_proj.weight", ("mtp_experts", "packed")),
        ("78.eh_proj.weight", ("mtp", "packed")),
        ("78.shared_head.norm.weight", ("mtp", "exact")),
    ):
        assert st.classify("model.layers." + name) == expected
    for name in ("3.self_attn.q_proj.weight", "78.unknown.weight"):
        with pytest.raises(UnknownRole):
            st.classify("model.layers." + name)


def test_long_positions_survive_bf16_replay():
    indices = torch.tensor([[[-1, 0, 255, 256, 257, 2048, 65535, 65536, 1048575]]], dtype=torch.int32)
    packed = _pack_indices(indices, torch.bfloat16)
    assert torch.equal(_unpack_indices(packed.float()), indices)


@pytest.fixture
def single_thread():
    # Keep CPU reductions deterministic even after converter tests change intra-op threads.
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


@pytest.fixture
def tiny(tmp_path, single_thread):
    hf = pytest.importorskip("transformers.models.glm_moe_dsa.modeling_glm_moe_dsa")
    from safetensors.torch import save_file

    # Generate one more full-indexer layer to use as the separate drafter.
    cfg = hf.GlmMoeDsaConfig(
        vocab_size=128, hidden_size=128, intermediate_size=256, moe_intermediate_size=128,
        num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=4,
        indexer_types=["full", "shared", "shared", "full", "full"],
        first_k_dense_replace=1, n_routed_experts=4, num_experts_per_tok=2,
        q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=16,
        v_head_dim=32, index_topk=4, index_head_dim=32, index_n_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": 8000000.0},
        use_cache=False, num_nextn_predict_layers=1,
    )
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(106)
        ref = hf.GlmMoeDsaForCausalLM(cfg).eval().requires_grad_(False)
        for layer in ref.model.layers[1:]:
            layer.mlp.gate.e_score_correction_bias.uniform_(-0.04, 0.04)
        extra = {"eh_proj": torch.randn(cfg.hidden_size, 2 * cfg.hidden_size) * 0.05}
        for key in ("enorm", "hnorm", "shared_head.norm"):
            extra[key] = 1 + torch.randn(cfg.hidden_size) * 0.05

    # The checkpoint stores individual gate/up/down tensors while HF fuses the experts.
    tensors = {f"model.layers.4.{k}.weight": v for k, v in extra.items()}
    for name, weight in ref.state_dict().items():
        if ".mlp.experts." not in name:
            tensors[name] = weight
            continue
        prefix, proj = name.rsplit(".", 1)
        for e, w in enumerate(weight):
            if proj == "gate_up_proj":
                gate, up = w.chunk(2)
                tensors[f"{prefix}.{e}.gate_proj.weight"] = gate.clone()
                tensors[f"{prefix}.{e}.up_proj.weight"] = up.clone()
            else:
                assert proj == "down_proj"
                tensors[f"{prefix}.{e}.down_proj.weight"] = w.clone()
    save_file(tensors, tmp_path / "model.safetensors")
    draft = ref.model.layers.pop(-1)
    cfg.num_hidden_layers = 4
    for key in ("indexer_types", "mlp_layer_types", "layer_types"):
        setattr(cfg, key, getattr(cfg, key)[:4])
    cfg.save_pretrained(tmp_path)

    # Move only the drafting prefix and role expressions for this four-layer fixture.
    profile = tmp_path / "settings.json"
    doc = json.loads((settings.DIR / "glm5.json").read_text())
    for role in doc["roles"]:
        role["match"] = role["match"].replace(r"layers\.78\.", r"layers\.4\.")
    drafting = doc["architecture"]["drafting"]
    for key in ("prefix", "marker"):
        drafting[key] = drafting[key].replace("layers.78.", "layers.4.")
    profile.write_text(json.dumps(doc))
    st = settings.for_model(tmp_path, profile)
    arch = load_arch(tmp_path, device="cpu", dtype=torch.float32, settings=st)
    assert isinstance(arch, Glm5Arch) and arch.has_mtp
    ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(91))
    return arch, ref, draft, extra, ids


@pytest.mark.parametrize("length", [3, 12])
def test_stream_forward_backward_and_mtp(tiny, length):
    arch, ref, draft, extra, ids = tiny
    ids = ids[:, :length]
    inputs = ref.model.embed_tokens(ids).requires_grad_()
    expected = ref.model(inputs_embeds=inputs).last_hidden_state
    x = start = arch.embed(ids).requires_grad_()
    for l in range(arch.n_layers):
        layer = arch.build_layer(l)
        y = arch.run_layer(layer, l, x)
        if l == 1 and length > arch.tc.index_topk:
            # A lost selection on a shared layer must change the result.
            damaged = x.detach().clone()
            damaged[..., arch.D:] = _pack_indices(torch.zeros_like(
                _unpack_indices(damaged[..., arch.D:])), x.dtype)
            assert not torch.allclose(y[..., :arch.D], arch.run_layer(layer, l, damaged)[..., :arch.D])
        x = y
    got = arch.final(x)
    torch.testing.assert_close(got, expected)
    probe = torch.randn(got.shape, generator=torch.Generator().manual_seed(34))
    grad = torch.autograd.grad(got, start, probe)[0]
    torch.testing.assert_close(grad[..., :arch.D], torch.autograd.grad(expected, inputs, probe)[0])
    assert not grad[..., arch.D:].count_nonzero()

    def norm(x, name):
        return torch.nn.functional.rms_norm(x, (arch.D,), extra[name], arch.tc.rms_norm_eps)

    emb = ref.model.embed_tokens(ids[:, 1:])
    draft_x = torch.nn.functional.linear(
        torch.cat([norm(emb, "enorm"), norm(expected[:, :-1], "hnorm")], dim=-1), extra["eh_proj"]
    )
    draft_y, _ = draft(draft_x, **arch.layer_kwargs(*draft_x.shape[:2])["indexed_attention"])
    got_mtp = arch.run_mtp(arch.build_mtp(), got, ids)
    torch.testing.assert_close(got_mtp, norm(draft_y, "shared_head.norm"))


def test_invalid_weight(tiny):
    arch = tiny[0]
    raw = arch.read_layer(0)
    raw["self_attn.q_a_proj.weight"] = raw["self_attn.q_a_proj.weight"][:-1]
    with pytest.raises(ValueError, match="q_a_proj"):
        arch.build_layer(0, raw)


def test_fisher_and_hout(tiny, tmp_path):
    from fitq.budget import fisher_sens

    arch, _, _, _, ids = tiny
    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(ids, calib / "tokens.pt")
    rows, length = ids.shape
    meta = dict(rows=rows, seq_len=length, ids_sha256=ids_sha256(ids))
    (calib / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": "glm5", "base_rows": rows,
        "files": {"tokens.pt": meta}, **meta,
    }))
    sens = fisher_sens.run_fisher_sensitivity(
        tmp_path, calib, tmp_path / "sens", device="cpu", model_settings=str(arch.st.path),
        max_rows=rows, max_tokens=length, n_probes=2,
    )
    curves = sens["document"]["units"]
    assert curves and all(math.isfinite(float(v)) for curve in curves.values() for v in curve.values())
    out = tmp_path / "hout"
    hout.build(arch, ids, out, text=dict(text_id="glm5", **meta), experts="loop")
    assert (out / "manifest.json").is_file() and (out / "mtp.pt").is_file()

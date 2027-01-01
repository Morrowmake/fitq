# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for generalized plain per-expert SharedExpertStore streaming in FamilyAdapter."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import pytest
from safetensors.torch import load_file, save_file
import torch

from fitq.convert.families import load_arch
from fitq.convert.shared_experts import SharedExpertPrepopulator, SharedExpertStore, is_ro_mmap_tensor


def _make_synthetic_glm_moe_dir(
    out_dir: Path,
    *,
    seed: int = 31,
    perturb_expert: tuple[int, int] | None = None,
) -> Path:
    """Create a tiny valid GLM-MoE-DSA (gate_proj/up_proj/down_proj per_expert_checkpoint) checkpoint."""
    hf_glm = pytest.importorskip("transformers.models.glm_moe_dsa.modeling_glm_moe_dsa")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = hf_glm.GlmMoeDsaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        indexer_types=["full", "full"],
        first_k_dense_replace=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=32,
        index_topk=4,
        index_head_dim=32,
        index_n_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": 8000000.0},
        use_cache=False,
    )
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = hf_glm.GlmMoeDsaForCausalLM(cfg).eval().requires_grad_(False).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {}
    for name, w in model.state_dict().items():
        if ".mlp.experts." not in name:
            tensors[name] = w.detach().clone()
            continue
        prefix, proj = name.rsplit(".", 1)
        for e, we in enumerate(w):
            if proj == "gate_up_proj":
                g, u = we.chunk(2, dim=0)
                tensors[f"{prefix}.{e}.gate_proj.weight"] = g.detach().clone()
                tensors[f"{prefix}.{e}.up_proj.weight"] = u.detach().clone()
            else:
                tensors[f"{prefix}.{e}.down_proj.weight"] = we.detach().clone()

    if perturb_expert is not None:
        li, ei = perturb_expert
        key = f"model.layers.{li}.mlp.experts.{ei}.down_proj.weight"
        tensors[key] = tensors[key].clone()
        tensors[key][0, 0] = tensors[key][0, 0] + 0.5

    save_file(tensors, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return out_dir


def _spy_expert_reads(arch, counter: list[int], marker: str = ".experts.") -> None:
    orig_get = arch.ck.get

    def _wrapped(name: str):
        if marker in name:
            counter[0] += 1
        return orig_get(name)

    arch.ck.get = _wrapped


@pytest.mark.parametrize("family_kind", ["dsv41_bf16_w1w2w3", "glm5_gate_up_down"])
def test_generalized_per_expert_shared_stream_0bit_parity_and_peer_reuse(tmp_path: Path, family_kind: str):
    """Both w1/w3/w2 (DeepSeek-V4.1 BF16) and gate_proj/up_proj/down_proj (GLM-5) stream directly into SharedExpertStore."""
    if family_kind == "dsv41_bf16_w1w2w3":
        from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

        mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_bf16", quantized_src=False, seed=19)
        moe_layer = 0
        expected_reads = 12  # 4 experts x (w1, w3, w2)
    else:
        mdir = _make_synthetic_glm_moe_dir(tmp_path / "glm5_ref", seed=31)
        moe_layer = 1
        expected_reads = 12  # 4 experts x (gate_proj, up_proj, down_proj)

    # Baseline without SharedExpertStore
    arch_ref = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    layer_ref = arch_ref.build_layer(moe_layer)
    ex_ref = arch_ref.experts(layer_ref)

    # First worker streams directly into SharedExpertStore during read_layer (no private stacking buffer)
    shx_dir = tmp_path / f"shx_{family_kind}"
    store_lead = SharedExpertStore(shx_dir, sig=f"sig_{family_kind}", is_lead=True)
    arch_lead = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_lead.configure_shared_experts(store_lead)
    reads_lead = [0]
    _spy_expert_reads(arch_lead, reads_lead)

    raw_lead = arch_lead.read_layer(moe_layer)
    assert "_shared_experts" in raw_lead
    assert store_lead.created_count == 1
    assert store_lead.has_layer(moe_layer)
    assert reads_lead[0] == expected_reads

    layer_lead = arch_lead.build_layer(moe_layer, raw_lead)
    ex_lead = arch_lead.experts(layer_lead)
    assert is_ro_mmap_tensor(ex_lead.gate_up_proj)
    assert is_ro_mmap_tensor(ex_lead.down_proj)
    assert torch.equal(ex_lead.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex_lead.down_proj, ex_ref.down_proj)

    # Peer worker maps the shared blob with ZERO expert disk reads
    store_peer = SharedExpertStore(shx_dir, sig=f"sig_{family_kind}", is_lead=False)
    arch_peer = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_peer.configure_shared_experts(store_peer)
    reads_peer = [0]
    _spy_expert_reads(arch_peer, reads_peer)

    raw_peer = arch_peer.read_layer(moe_layer)
    assert "_shared_experts" in raw_peer
    assert reads_peer[0] == 0
    assert store_peer.created_count == 0
    assert store_peer.opened_count == 1

    layer_peer = arch_peer.build_layer(moe_layer, raw_peer)
    ex_peer = arch_peer.experts(layer_peer)
    assert is_ro_mmap_tensor(ex_peer.gate_up_proj)
    assert is_ro_mmap_tensor(ex_peer.down_proj)
    assert torch.equal(ex_peer.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex_peer.down_proj, ex_ref.down_proj)

    # End-to-end forward parity must be bit-exact
    g = torch.Generator().manual_seed(77)
    vocab = int(getattr(arch_ref.tc, "vocab_size", 128))
    ids = torch.randint(0, vocab, (2, 12), generator=g)
    x = arch_ref.embed(ids)
    with torch.no_grad():
        y_ref = arch_ref.run_layer(layer_ref, moe_layer, x, ids)
        y_lead = arch_lead.run_layer(layer_lead, moe_layer, x, ids)
        y_peer = arch_peer.run_layer(layer_peer, moe_layer, x, ids)
    assert torch.equal(y_lead, y_ref)
    assert torch.equal(y_peer, y_ref)


def test_cold_stampede_single_creator_and_planted_fault_control(tmp_path: Path):
    """Concurrent cold workers serialize via SharedExpertStore flock (1 creator total); planted fault fails loudly."""
    mdir = _make_synthetic_glm_moe_dir(tmp_path / "glm5_race", seed=41)
    shx_dir = tmp_path / "shx_race"

    # Leftover orphan .tmp file from an interrupted run must not break clean atomic creation
    shx_dir.mkdir(parents=True, exist_ok=True)
    (shx_dir / "L001.bin.99999.tmp").write_bytes(b"corrupt-partial")

    barrier = threading.Barrier(2)
    stores = [
        SharedExpertStore(shx_dir, sig="race_sig", is_lead=True),
        SharedExpertStore(shx_dir, sig="race_sig", is_lead=False),
    ]
    archs = [
        load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
        for _ in range(2)
    ]
    read_counts = [[0], [0]]
    for arch, store, cnt in zip(archs, stores, read_counts):
        arch.configure_shared_experts(store)
        _spy_expert_reads(arch, cnt)

    def _run(idx: int):
        barrier.wait()
        raw = archs[idx].read_layer(1)
        return archs[idx].build_layer(1, raw)

    with ThreadPoolExecutor(max_workers=2) as pool:
        layers = list(pool.map(_run, (0, 1)))

    # Exactly ONE worker created the blob and read the 12 expert tensors; the peer did ZERO expert reads
    assert sum(s.created_count for s in stores) == 1
    assert sorted(c[0] for c in read_counts) == [0, 12]
    ex0, ex1 = archs[0].experts(layers[0]), archs[1].experts(layers[1])
    assert is_ro_mmap_tensor(ex0.gate_up_proj) and is_ro_mmap_tensor(ex1.gate_up_proj)
    assert torch.equal(ex0.gate_up_proj, ex1.gate_up_proj)
    assert torch.equal(ex0.down_proj, ex1.down_proj)

    # Planted-fault control: perturbing one expert weight in a second checkpoint must break parity
    mdir_bad = _make_synthetic_glm_moe_dir(tmp_path / "glm5_bad", seed=41, perturb_expert=(1, 2))
    arch_bad = load_arch(mdir_bad, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    store_bad = SharedExpertStore(tmp_path / "shx_bad", sig="bad_sig", is_lead=True)
    arch_bad.configure_shared_experts(store_bad)
    ex_bad = arch_bad.experts(arch_bad.build_layer(1))
    assert not torch.equal(ex_bad.down_proj, ex0.down_proj), "Planted fault in expert 2 down_proj must diverge"
    assert torch.equal(ex_bad.gate_up_proj, ex0.gate_up_proj)


def test_prepopulator_and_negative_guards(tmp_path: Path):
    """SharedExpertPrepopulator works out of the box; offload_experts='never' and blockfp checkpoints are untouched."""
    mdir = _make_synthetic_glm_moe_dir(tmp_path / "glm5_pf", seed=53)
    shx_dir = tmp_path / "shx_pf"
    store = SharedExpertStore(shx_dir, sig="pf_sig", is_lead=True)

    # 1. Background prepopulator populates L001.bin via inherited FamilyAdapter.prepopulate_shared_experts()
    arch_pf = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_pf.configure_shared_experts(store)
    pf = SharedExpertPrepopulator(arch_pf, store, est_layer_bytes=1 << 20)
    assert pf.enabled is True
    assert pf.submit(1) is True
    pf.wait(1)
    pf.close()
    assert store.has_layer(1)

    # Subsequent read_layer does zero expert disk reads
    reads = [0]
    _spy_expert_reads(arch_pf, reads)
    raw = arch_pf.read_layer(1)
    assert "_shared_experts" in raw
    assert reads[0] == 0

    # 2. Negative guard: offload_experts="never" must NOT create or map shared blobs
    store_never = SharedExpertStore(tmp_path / "shx_never", sig="never_sig", is_lead=True)
    arch_never = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="never")
    arch_never.configure_shared_experts(store_never)
    raw_never = arch_never.read_layer(1)
    assert "_shared_experts" not in raw_never
    assert store_never.created_count == 0
    assert not store_never.has_layer(1)

    # 3. Negative guard: block-scaled (MXFP4) per-expert checkpoints must bypass plain streaming
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    mdir_mx = _make_synthetic_dsv41_dir(tmp_path / "dsv41_mx", quantized_src=True, seed=61)
    store_mx = SharedExpertStore(tmp_path / "shx_mx", sig="mx_sig", is_lead=True)
    arch_mx = load_arch(mdir_mx, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_mx.configure_shared_experts(store_mx)
    raw_mx = arch_mx.read_layer(0)
    assert "_mxfp4_experts_lazy" in raw_mx
    assert "_shared_experts" not in raw_mx
    assert not store_mx.has_layer(0)

    # 4. Negative guard: dense layers (no experts) return False cleanly from prepopulate_shared_experts()
    assert arch_pf.prepopulate_shared_experts(0, store) is False
    assert not store.has_layer(0)

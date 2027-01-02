# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for generalized plain per-expert SharedExpertStore streaming in FamilyAdapter."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import threading

import pytest
from safetensors.torch import save_file
import torch

from fitq.convert.families import load_arch
from fitq.convert.shared_experts import SharedExpertPrepopulator, SharedExpertStore, is_ro_mmap_tensor


def _make_synthetic_glm_moe_dir(
    out_dir: Path,
    *,
    seed: int = 31,
    dtype: torch.dtype = torch.bfloat16,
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
        model = hf_glm.GlmMoeDsaForCausalLM(cfg).eval().requires_grad_(False).to(dtype)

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

    # Leftover dead-PID orphan .tmp file matching _TMP_PID_RE is pruned cleanly before atomic creation
    shx_dir.mkdir(parents=True, exist_ok=True)
    stale_tmp = shx_dir / "L001.bin.99999999.0.tmp"
    stale_tmp.write_bytes(b"corrupt-partial")

    barrier = threading.Barrier(2)
    stores = [
        SharedExpertStore(shx_dir, sig="race_sig", is_lead=True),
        SharedExpertStore(shx_dir, sig="race_sig", is_lead=False),
    ]
    pruned = stores[0].prune_stale_tmps()
    assert pruned == 1 and not stale_tmp.exists()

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
    """SharedExpertPrepopulator covers GLM-5 and plain BF16 DeepSeek-V4.1; offload='never' and MXFP4 stay untouched."""
    mdir = _make_synthetic_glm_moe_dir(tmp_path / "glm5_pf", seed=53)
    shx_dir = tmp_path / "shx_pf"
    store = SharedExpertStore(shx_dir, sig="pf_sig", is_lead=True)

    # 1. Background prepopulator populates L001.bin via inherited FamilyAdapter.prepopulate_shared_experts()
    arch_pf = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_pf.configure_shared_experts(store)
    pf = SharedExpertPrepopulator(
        arch_pf,
        store,
        est_layer_bytes=1 << 20,
        shm_free_override=64 << 30,
        avail_ram_override=64 << 30,
    )
    assert pf.enabled is True
    assert pf.submit(1) is True
    pf.wait(1)
    pf.close()
    assert store.has_layer(1)

    reads = [0]
    _spy_expert_reads(arch_pf, reads)
    raw = arch_pf.read_layer(1)
    assert "_shared_experts" in raw
    assert reads[0] == 0

    # 2. DeepSeekV41Arch.prepopulate_shared_experts delegates to super() for plain BF16 checkpoints
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    mdir_ds_bf = _make_synthetic_dsv41_dir(tmp_path / "dsv41_bf_pf", quantized_src=False, seed=59)
    store_ds = SharedExpertStore(tmp_path / "shx_ds_bf", sig="ds_bf_sig", is_lead=True)
    arch_ds = load_arch(mdir_ds_bf, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_ds.configure_shared_experts(store_ds)
    assert arch_ds.prepopulate_shared_experts(0, store_ds) is True
    assert store_ds.has_layer(0)

    # 3. Negative guard: offload_experts="never" refuses in both read_layer and prepopulate_shared_experts
    store_never = SharedExpertStore(tmp_path / "shx_never", sig="never_sig", is_lead=True)
    arch_never = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="never")
    arch_never.configure_shared_experts(store_never)
    assert arch_never.prepopulate_shared_experts(1, store_never) is False
    raw_never = arch_never.read_layer(1)
    assert "_shared_experts" not in raw_never
    assert store_never.created_count == 0
    assert not store_never.has_layer(1)

    # 4. Negative guard: block-scaled (MXFP4) per-expert checkpoints bypass plain streaming
    mdir_mx = _make_synthetic_dsv41_dir(tmp_path / "dsv41_mx", quantized_src=True, seed=61)
    store_mx = SharedExpertStore(tmp_path / "shx_mx", sig="mx_sig", is_lead=True)
    arch_mx = load_arch(mdir_mx, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_mx.configure_shared_experts(store_mx)
    raw_mx = arch_mx.read_layer(0)
    assert "_mxfp4_experts_lazy" in raw_mx
    assert "_shared_experts" not in raw_mx
    assert not store_mx.has_layer(0)

    # 5. Negative guard: dense layers (no experts) return False cleanly from prepopulate_shared_experts()
    assert arch_pf.prepopulate_shared_experts(0, store) is False
    assert not store.has_layer(0)


def test_auto_offload_skips_when_gpu_resident_and_streams_when_tight(tmp_path: Path):
    """Under offload_experts='auto', GPU-resident models skip shared blob creation; tight VRAM streams cleanly."""
    mdir = _make_synthetic_glm_moe_dir(tmp_path / "glm5_auto", seed=67)

    # 1. Plenty of free VRAM -> GPU-resident: must NOT write shared blobs
    store_hi = SharedExpertStore(tmp_path / "shx_auto_hi", sig="auto_hi", is_lead=True)
    arch_hi = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="auto")
    arch_hi._offload_free_vram_override = 64 << 30
    arch_hi.configure_shared_experts(store_hi)
    raw_hi = arch_hi.read_layer(1)
    assert "_shared_experts" not in raw_hi
    assert store_hi.created_count == 0
    assert not store_hi.has_layer(1)

    # 2. _ever_offloaded_experts is False -> short-circuits immediately even if free VRAM shrinks
    store_ever = SharedExpertStore(tmp_path / "shx_auto_ever", sig="auto_ever", is_lead=True)
    arch_ever = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="auto")
    arch_ever._ever_offloaded_experts = False
    arch_ever._offload_free_vram_override = 1 << 20
    arch_ever.configure_shared_experts(store_ever)
    assert arch_ever.prepopulate_shared_experts(1, store_ever) is False
    assert "_shared_experts" not in arch_ever.read_layer(1)
    assert store_ever.created_count == 0

    # 3. Tight VRAM under offload_experts='auto' -> streams into SharedExpertStore
    store_lo = SharedExpertStore(tmp_path / "shx_auto_lo", sig="auto_lo", is_lead=True)
    arch_lo = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="auto")
    arch_lo._offload_free_vram_override = 1 << 20  # below headroom -> offload triggers
    arch_lo.configure_shared_experts(store_lo)
    raw_lo = arch_lo.read_layer(1)
    assert "_shared_experts" in raw_lo
    assert store_lo.created_count == 1
    assert store_lo.has_layer(1)


def test_transform_guards_bypass_substring_renames_transposes_and_concat(tmp_path: Path):
    """Substring checkpoint_renames, per-expert checkpoint_transposes, and checkpoint_concat all fail closed."""
    mdir = _make_synthetic_glm_moe_dir(tmp_path / "glm5_tx", seed=71)

    # 1. Substring checkpoint_renames matching prefix ("mlp.") or projection (".down_proj.")
    for rename_map in ({"mlp.": "block_sparse_moe."}, {".down_proj.": ".w2."}):
        arch = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
        arch.st = copy.deepcopy(arch.st)
        arch.st.arch["checkpoint_renames"] = dict(rename_map)
        store = SharedExpertStore(tmp_path / f"shx_ren_{abs(hash(tuple(rename_map.items())))}", sig="ren", is_lead=True)
        assert arch._prepopulate_plain_per_expert_shared(1, store) is None
        assert store.created_count == 0

    # 2. Per-expert checkpoint_transposes targeting a relative per-expert key
    arch_tx = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_tx.st = copy.deepcopy(arch_tx.st)
    object.__setattr__(
        arch_tx.st.caps,
        "checkpoint_transposes",
        (("mlp.experts.0.gate_proj.weight", "always"),),
    )
    store_tx = SharedExpertStore(tmp_path / "shx_tx", sig="tx", is_lead=True)
    assert arch_tx._prepopulate_plain_per_expert_shared(1, store_tx) is None
    assert store_tx.created_count == 0

    # 3. checkpoint_concat touching a per-expert key
    arch_cc = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_cc.st = copy.deepcopy(arch_cc.st)
    arch_cc.st.arch["checkpoint_concat"] = {"mlp.experts.0.combined": ["mlp.experts.0.gate_proj.weight"]}
    store_cc = SharedExpertStore(tmp_path / "shx_cc", sig="cc", is_lead=True)
    assert arch_cc._prepopulate_plain_per_expert_shared(1, store_cc) is None
    assert store_cc.created_count == 0


def test_keep_fp32_preserves_fp32_precision_without_bf16_truncation(tmp_path: Path):
    """When keep_fp32 matches experts on a BF16 arch, SharedExpertStore stores full FP32 (no silent BF16 truncation)."""
    mdir = _make_synthetic_glm_moe_dir(tmp_path / "glm5_fp32", seed=83, dtype=torch.float32)

    arch_ref = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_ref.keep_fp32 = ("experts",)
    ex_ref = arch_ref.experts(arch_ref.build_layer(1))
    assert ex_ref.gate_up_proj.dtype == torch.float32
    assert ex_ref.down_proj.dtype == torch.float32
    # Sanity control: confirm FP32 weights actually differ from BF16-truncated weights
    assert not torch.equal(ex_ref.gate_up_proj, ex_ref.gate_up_proj.to(torch.bfloat16).to(torch.float32))

    store = SharedExpertStore(tmp_path / "shx_fp32", sig="fp32_sig", is_lead=True)
    arch_sh = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_sh.keep_fp32 = ("experts",)
    arch_sh.configure_shared_experts(store)
    raw = arch_sh.read_layer(1)
    assert "_shared_experts" in raw
    assert raw["_shared_experts"]["mlp.experts.gate_up_proj"].dtype == torch.float32
    assert raw["_shared_experts"]["mlp.experts.down_proj"].dtype == torch.float32

    ex_sh = arch_sh.experts(arch_sh.build_layer(1, raw))
    assert is_ro_mmap_tensor(ex_sh.gate_up_proj)
    assert is_ro_mmap_tensor(ex_sh.down_proj)
    assert torch.equal(ex_sh.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex_sh.down_proj, ex_ref.down_proj)


def test_try_open_shared_experts_handles_lru_eviction_toctou_and_evict_shards(tmp_path: Path, monkeypatch):
    """If a peer evicts L###.bin between has_layer() and open_readonly(), fallback streams cleanly; drop_read_cache evicts."""
    mdir = _make_synthetic_glm_moe_dir(tmp_path / "glm5_toctou", seed=89)
    arch_ref = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    ex_ref = arch_ref.experts(arch_ref.build_layer(1))

    store = SharedExpertStore(tmp_path / "shx_toctou", sig="toctou_sig", is_lead=True)
    arch = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch.configure_shared_experts(store)
    arch.ck.drop_read_cache = True

    evict_calls = [0]
    orig_evict = arch.ck.evict_shards

    def _spy_evict():
        evict_calls[0] += 1
        return orig_evict()

    monkeypatch.setattr(arch.ck, "evict_shards", _spy_evict)

    # Simulate LRU eviction race: has_layer reports True, open_readonly raises FileNotFoundError once
    orig_has_layer = store.has_layer
    orig_open_ro = store.open_readonly
    raced = [False]

    def _racy_has_layer(layer):
        if not raced[0]:
            return True
        return orig_has_layer(layer)

    def _racy_open_ro(layer, *args, **kwargs):
        if not raced[0]:
            raced[0] = True
            raise FileNotFoundError("simulated peer LRU eviction")
        return orig_open_ro(layer, *args, **kwargs)

    monkeypatch.setattr(store, "has_layer", _racy_has_layer)
    monkeypatch.setattr(store, "open_readonly", _racy_open_ro)

    raw = arch.read_layer(1)
    assert raced[0] is True
    assert "_shared_experts" in raw
    assert store.created_count == 1
    assert evict_calls[0] == 1

    ex = arch.experts(arch.build_layer(1, raw))
    assert is_ro_mmap_tensor(ex.gate_up_proj)
    assert torch.equal(ex.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex.down_proj, ex_ref.down_proj)

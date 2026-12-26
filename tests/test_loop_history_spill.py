# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and synthetic CPU 0-bit parity tests for compact-history DiskHistorySpill and per-microbatch history_pack."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import types

import numpy as np
import pytest
from safetensors.numpy import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import fisher_sens as fs
from fitq.budget.sens_chunk import (
    DiskHistorySpill,
    act_spill_dir_name,
    choose_spill_chunk_rows,
    remove_stale_act_spills,
)
from fitq.convert import settings as fq_settings
from fitq.convert.families import (
    CODE_PATHS,
    FamilyAdapter,
    ROUTER_FUNCTIONS,
    _FAMILY_CLASSES,
    dispatch_grouped_experts,
    register_family,
    register_router,
    topk_lowest,
)
from fitq.convert.sources import HoutSource


def test_disk_history_spill_whole_entry_deferred_evict_unlink_and_planted_fault(tmp_path: Path, monkeypatch):
    """Whole-entry DiskHistorySpill supports ragged reads, 1-entry deferred fadvise, multi-consumer retention, backward unlink, and catches truncation."""
    saved_w = 24

    class _MockArch:
        def history_refs(self, a: int):
            # App 0 reads 0; apps 1..3 read a AND multi-consumer cycle-start entry 1.
            return {"carry": [0] if a == 0 else sorted({a, 1})}

    arch = _MockArch()
    # Entry size: 4 * 12 * 24 * 2 = 2304 B >= 1024 B threshold.
    spill = DiskHistorySpill(tmp_path / "hspill", arch, 4, saved_w, evict_threshold_bytes=1024)
    evict_events: list[tuple[int, list[str]]] = []
    orig_evict = spill._evict_pending
    cur_finish = [-1]

    def _spy_evict():
        evict_events.append((cur_finish[0], [p.name for p in spill._pending_evict_paths]))
        orig_evict()

    monkeypatch.setattr(spill, "_evict_pending", _spy_evict)
    g = torch.Generator().manual_seed(42)
    entries = {e: torch.randn((4, 12, saved_w), generator=g, dtype=torch.bfloat16) for e in range(4)}

    for e in range(4):
        cur_finish[0] = e
        spill.begin_entry(e, 4, 12, torch.bfloat16)
        spill.write_rows(e, 0, 2, entries[e][:2])
        spill.write_rows(e, 2, 4, entries[e][2:])
        spill.finish_entry(e)

    # Single-consumer entry 0 is deferred to entry 1's finish; multi-consumer entry 1 (ref_count=3) is never evicted.
    assert evict_events == [
        (0, []),
        (1, ["hist_0000.bin"]),
        (2, []),
        (3, ["hist_0002.bin"]),
    ]
    assert [p.name for p in spill._pending_evict_paths] == ["hist_0003.bin"]

    # Exact ragged read (s_end < Sc) and full read.
    assert torch.equal(spill.read_rows(0, 1, 3, 7, torch.bfloat16), entries[0][1:3, :7])
    assert torch.equal(spill.read_rows(1, 0, 4, 12, torch.bfloat16), entries[1])

    # Backward unlink walk (3 -> 2 -> 1 -> 0): entry 1 stays alive until app 1 finishes.
    spill.release_unused_after_bwd(3)
    assert not (spill.dir / "hist_0003.bin").exists() and (spill.dir / "hist_0001.bin").is_file()
    spill.release_unused_after_bwd(2)
    assert not (spill.dir / "hist_0002.bin").exists() and (spill.dir / "hist_0001.bin").is_file()
    spill.release_unused_after_bwd(1)
    assert not (spill.dir / "hist_0001.bin").exists() and (spill.dir / "hist_0000.bin").is_file()
    spill.release_unused_after_bwd(0)
    assert list(spill.dir.glob("*.bin")) == []

    # Planted fault: truncated spill file raises EOFError loudly.
    spill.begin_entry(2, 4, 12, torch.bfloat16)
    spill.write_rows(2, 0, 4, entries[2])
    spill.finish_entry(2)
    p2 = spill.dir / "hist_0002.bin"
    p2.write_bytes(p2.read_bytes()[:12])
    with pytest.raises(EOFError, match="truncated history spill"):
        spill.read_rows(2, 0, 4, 12, torch.bfloat16)
    spill.cleanup()
    assert not spill.dir.exists()


def test_remove_stale_act_spills_respects_host_and_pidns(tmp_path: Path):
    """Stale cleanup deletes only same-host + same-pidns dead-PID spills directly inside target dir."""
    parent_dead = tmp_path / act_spill_dir_name(pid=99999999)
    parent_dead.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    same_dead = work / act_spill_dir_name(pid=99999999)
    same_live = work / act_spill_dir_name(pid=os.getpid())
    other_host = work / act_spill_dir_name(pid=99999999, host_tag="other-node.invalid")
    other_ns = work / act_spill_dir_name(pid=99999999, pidns_tag="9999999999")
    legacy_bare = work / ".act_spill_99999999"
    for d in (same_dead, same_live, other_host, other_ns, legacy_bare):
        d.mkdir()
        (d / "hist_0000.bin").write_bytes(b"data")

    remove_stale_act_spills(work)
    assert not same_dead.exists(), "same-host + same-pidns dead-PID spill must be deleted"
    assert same_live.is_dir(), "live-PID spill must be preserved"
    assert other_host.is_dir(), "spill from another host must NEVER be deleted"
    assert other_ns.is_dir(), "spill from another PID namespace/container must NEVER be deleted"
    assert legacy_bare.is_dir(), "unscoped legacy .act_spill_<pid> must not be deleted"
    assert parent_dead.is_dir(), "parent directory outside target scratch dir must NEVER be touched"


def test_4d_linear_padding_mask_isolates_padded_tokens():
    """4D linear outputs [B, S, H, D] must apply valid_mask so padded tokens cannot contaminate Fisher scores."""
    B, S, H, D, V = 2, 6, 4, 8, 16
    g = torch.Generator().manual_seed(7)
    lin4d = nn.Linear(D, D, bias=False)
    head = nn.Linear(D, V, bias=False)
    with torch.no_grad():
        lin4d.weight.copy_(torch.randn((D, D), generator=g) * 0.2)
        head.weight.copy_(torch.randn((V, D), generator=g) * 0.2)
    dW = torch.randn((D, D), generator=g) * 0.05
    vm = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    x_clean = torch.randn((B, S, H, D), generator=g) * vm.float()[:, :, None, None]
    x_dirty = x_clean.clone()
    x_dirty[~vm] = 500.0  # huge garbage on padded positions only

    with torch.no_grad():
        y_ref_val = lin4d(x_clean).detach()

    def _run(x_4d: torch.Tensor, mask: torch.Tensor | None):
        def _fwd(_ids: torch.Tensor) -> torch.Tensor:
            y = lin4d(x_4d)  # 4D output [B, S, H, D]
            # Keep forward values identical while leaking gradient onto padded positions via cross-token sum.
            y_ste = y - y.detach() + y_ref_val
            mixed = y_ste + 0.1 * y_ste.sum(dim=1, keepdim=True)
            return head(mixed.mean(dim=2))

        ids = torch.zeros((B, S), dtype=torch.long)
        return fs.score_module_fisher_1bwd(
            _fwd, {"u4d": [(lin4d, dW)]}, ids, n_probes=2, seed=11, valid_mask=mask,
        )

    out_clean = _run(x_clean, vm)
    out_dirty = _run(x_dirty, vm)
    assert np.array_equal(out_dirty["units"]["u4d"]["a_signed"], out_clean["units"]["u4d"]["a_signed"])
    assert np.array_equal(out_dirty["units"]["u4d"]["sq_incoh"], out_clean["units"]["u4d"]["sq_incoh"])
    # Control: without valid_mask applied to the 4D output, garbage on padded positions must diverge loudly.
    out_unmasked_clean = _run(x_clean, None)
    out_unmasked_dirty = _run(x_dirty, None)
    assert not np.allclose(out_unmasked_dirty["units"]["u4d"]["a_signed"], out_unmasked_clean["units"]["u4d"]["a_signed"])


def test_compact_history_spill_preserves_non_huge_defaults(tmp_path: Path, monkeypatch):
    """Non-huge compact-history runs keep spill off by default unless forced; huge compact-history unlocks spill."""
    monkeypatch.delenv("FITQ_FISHER_ACT_SPILL", raising=False)
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    gib = 1 << 30
    dev = torch.device("cuda", 0)
    kw = dict(
        B=64, S=2048, A=30, n_probes=2, carry_w=8192, saved_w=4096, compact_history=True,
        elem_b=2, dev=dev, sh_num=1, ram_chunk_rows=4, bwd_bs=2, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib, avail_host_ram_bytes=96 * gib,
        unified_override=False,
    )
    assert choose_spill_chunk_rows(**kw, huge_layer_vram=False) == (False, 4)
    use_h, cr_h = choose_spill_chunk_rows(**kw, huge_layer_vram=True)
    assert use_h is True and cr_h > 4


def test_compact_history_e2e_0bit_parity_stale_cleanup_and_4d_mask(tmp_path: Path, monkeypatch):
    """CPU 0-bit exact parity for whole-entry DiskHistorySpill, per-microbatch history_pack, 4D padding mask, and unconditional stale-spill cleanup."""
    D, E, I, V, L = 32, 4, 32, 64, 4
    K_LAT, SEL = 8, 4
    cp_name, rtr_name = "_synth_loop_hist_a", "_synth_loop_rtr_a"

    @register_router(rtr_name)
    def _route(self, hidden_states: torch.Tensor):
        x = hidden_states.reshape(-1, self.weight.shape[1])
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.softmax(dim=-1)
        idx = topk_lowest(scores, self.top_k)[1]
        val = scores.gather(1, idx)
        return logits, (val / (val.sum(dim=-1, keepdim=True) + 1e-20)).to(x.dtype), idx

    class _Router(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = 2
            self.weight = nn.Parameter(torch.empty(E, D))
        forward = _route

    class _Experts(nn.Module):
        _custom_forward = True
        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.gate_up_proj = nn.Parameter(torch.empty(E, 2 * I, D))
            self.down_proj = nn.Parameter(torch.empty(E, D, I))
            self.act_fn = F.silu
        def _apply_gate(self, h: torch.Tensor) -> torch.Tensor:
            g, u = h.chunk(2, dim=-1)
            return F.silu(g) * u
        def forward(self, x: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
            return dispatch_grouped_experts(self, x, idx, wts, accum_dtype=torch.float32)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.in_proj = nn.Linear(D, D, bias=False)
            self.attn.kv_expand = nn.Linear(K_LAT, D, bias=False)
            self.attn.out_proj = nn.Linear(D, D, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = _Router()
            self.mlp.experts = _Experts()
        def forward(self, h: torch.Tensor, lat_prev: torch.Tensor | None, cycle: int) -> tuple[torch.Tensor, torch.Tensor]:
            q = F.silu(self.attn.in_proj(h))
            own_lat = h[..., :K_LAT] * 0.5
            if cycle > 0 and lat_prev is not None:
                kv_mix = self.attn.kv_expand(torch.stack((lat_prev, own_lat), dim=2)).mean(dim=2)
            else:
                kv_mix = self.attn.kv_expand(own_lat)
            h1 = h + self.attn.out_proj(q + kv_mix)
            _, w, idx = self.mlp.gate(h1)
            return h1 + self.mlp.experts(h1.reshape(-1, D), idx, w).view_as(h1), own_lat

    @register_family(cp_name)
    class _Arch(FamilyAdapter):
        CODE_PATH = cp_name
        def _load_config(self):
            raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
            return raw, raw["model_type"], types.SimpleNamespace(**raw)
        def _import_transformers_module(self):
            return None
        def _resolve_classes(self) -> None:
            self.Layer, self.Norm, self.Rot = _Layer, nn.RMSNorm, None
        def _configure_text_config(self) -> None:
            pass
        def _init_carry(self) -> None:
            self._select = SEL
            self._schedule = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0)]
            self.W = D + K_LAT + SEL + D + 2 * K_LAT
        def _load_ends(self) -> None:
            self.embed_w = self.ck.get(self.st.embedding_name).to(self.dev, self.dtype)
            n = nn.RMSNorm(D, eps=1e-6).to(self.dev, self.dtype)
            n.weight.data.copy_(self.ck.get(self.st.final_norm_name).to(self.dev, self.dtype))
            self.norm = n.eval().requires_grad_(False)
        @property
        def schedule(self) -> list[tuple[int, int]]:
            return self._schedule
        @property
        def history_width(self) -> int:
            return D + K_LAT + SEL
        def _fields(self, a: int) -> list[tuple[int, int, int, int]]:
            ew = D + K_LAT + self._select
            out = [(0, D, a, 0)]
            if a in (2, 4):
                out.append((ew, D, a - 1, 0))
            if a >= 2:
                out.append((ew + D, K_LAT, 2, D))
            if a >= 3:
                out.append((ew + D + K_LAT, K_LAT, 3, D))
            return out
        def history_refs(self, a: int) -> dict[str, list[int]]:
            return {"carry": sorted({e for _, _, e, _ in self._fields(a)})}
        def history_out(self, x: torch.Tensor) -> torch.Tensor:
            return x[..., : D + K_LAT + self._select]
        def history_pack(self, a: int, hist: dict) -> torch.Tensor:
            first = next(iter(hist.values()))
            x = torch.zeros(*first.shape[:-1], self.W, dtype=self.dtype, device=self.dev)
            for start, width, entry, off in self._fields(a):
                x[..., start : start + width] = hist[entry][..., off : off + width].to(self.dev)
            return x
        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            return F.pad(F.embedding(ids.to(self.dev), self.embed_w), (0, self.W - D))
        def final(self, x: torch.Tensor) -> torch.Tensor:
            return self.norm(x[..., :D])
        def new_layer(self, l: int) -> nn.Module:
            return _Layer()
        def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor, ids=None, app=None) -> torch.Tensor:
            a = 0 if app is None else int(app)
            _, cycle = self._schedule[a]
            ew = D + K_LAT + self._select
            lat_prev = x[..., ew + D + (0 if l == 1 else K_LAT) : ew + D + (K_LAT if l == 1 else 2 * K_LAT)] if cycle > 0 else None
            y, lat_own = layer(x[..., :D], lat_prev, cycle)
            if l == 2 and a in (2, 4):
                y = 0.5 * (y + x[..., ew : ew + D])
            out = torch.zeros_like(x)
            out[..., :D], out[..., D : D + K_LAT] = y, lat_own
            return out

    json_path, mdir = tmp_path / "loop_a.json", tmp_path / "model_a"
    mdir.mkdir()
    try:
        json_path.write_text(json.dumps({
            "format": "fitq-model/1", "name": cp_name, "verified": False,
            "match": {"model_type": [cp_name]}, "prefix": "model.",
            "roles": [
                {"role": "attn", "match": r"{layer}attn\.(in_proj|kv_expand|out_proj)\.weight$", "kind": "packed"},
                {"role": "experts", "match": r"{layer}mlp\.experts\.(gate_up_proj|down_proj)$", "kind": "packed"},
                {"role": "router", "match": r"{layer}mlp\.gate\.weight$", "kind": "exact"},
                {"role": "norms", "match": r"{prefix}norm\.weight$", "kind": "exact"},
                {"role": "embedding", "match": r"{prefix}embed_tokens\.weight$", "kind": "int8row"},
                {"role": "head", "match": r"^lm_head\.weight$", "kind": "plain8"},
            ],
            "linear_roles": {"attn.in_proj": "attn", "attn.kv_expand": "attn", "attn.out_proj": "attn"},
            "rounding": {"onesided": [], "shared_expert_inputs": []}, "engine_groups": [],
            "budget": {"groups": {}, "group_patterns": []},
            "architecture": {
                "code_path": cp_name, "transformers_module": None, "classes": {}, "text_config": None,
                "layer_types": {"full_attention": "create_causal_mask"}, "default_layer_type": "full_attention",
                "moe": True, "looped": True,
                "experts": {"module": "mlp.experts", "router": "mlp.gate", "layout": "fused_gate_up", "gated": True},
                "routers": {"_Router": rtr_name},
                "embedding": "embed_tokens.weight", "final_norm": "norm.weight", "head": "lm_head.weight",
                "drafting": None, "no_grad_linears": [], "inmemory": False,
            },
            "tp_sharding": {"col_sharded": [".out_proj"], "row_sharded": [".in_proj", ".kv_expand"], "replicated": []},
            "config_keys": {"layers": ["num_hidden_layers"], "hidden_size": ["hidden_size"],
                            "num_experts": ["num_experts"], "experts_per_token": ["num_experts_per_tok"],
                            "expert_width": ["moe_intermediate_size"]},
            "chat_template": {"file": None, "turn_start": None, "turn_end": None,
                              "roles": {"system": "system", "user": "user", "assistant": "assistant", "tool": "tool"}, "stop": []},
            "sampling": {"thinking": None, "plain": {"temperature": 0.7, "top_p": 0.9}, "template_kwargs": {},
                         "source": "synthetic", "think_max_new": 64, "think_max_len": 128},
            "memory": {"kv_bytes_per_token": "num_hidden_layers * 2 * num_key_value_heads * head_dim * 2",
                       "kv_bytes_per_token_check": None, "kv_replicated": False, "state_gib_per_seq": 0.0,
                       "runtime_base_gib": 1.0, "host_side": {"contains": [], "prefixes": []},
                       "embedding_on_card": "int8row", "cards": 1, "card_gib": 24, "card_after_load_gib": 23.0,
                       "reserve_gib": 1.0, "load_overhead_gib": 1.0, "scoring_cap_gib": 20.0, "source": "synthetic"},
        }), encoding="utf-8")
        (mdir / "config.json").write_text(json.dumps({
            "model_type": cp_name, "num_hidden_layers": L, "hidden_size": D,
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8,
            "num_experts": E, "num_experts_per_tok": 2, "moe_intermediate_size": I,
            "vocab_size": V, "tie_word_embeddings": False,
            "loop_layer_index_start": 1, "loop_layer_index_end": 3, "loop_num_passes": 2,
        }), encoding="utf-8")
        rng = np.random.default_rng(7)
        tensors = {
            "model.embed_tokens.weight": (rng.standard_normal((V, D)) * 0.08).astype(np.float32),
            "model.norm.weight": np.ones((D,), dtype=np.float32),
            "lm_head.weight": (rng.standard_normal((V, D)) * 0.08).astype(np.float32),
        }
        for l in range(L):
            p = f"model.layers.{l}."
            tensors[p + "attn.in_proj.weight"] = (rng.standard_normal((D, D)) * 0.08).astype(np.float32)
            tensors[p + "attn.kv_expand.weight"] = (rng.standard_normal((D, K_LAT)) * 0.08).astype(np.float32)
            tensors[p + "attn.out_proj.weight"] = (rng.standard_normal((D, D)) * 0.08).astype(np.float32)
            tensors[p + "mlp.gate.weight"] = (rng.standard_normal((E, D)) * 0.08).astype(np.float32)
            tensors[p + "mlp.experts.gate_up_proj"] = (rng.standard_normal((E, 2 * I, D)) * 0.08).astype(np.float32)
            tensors[p + "mlp.experts.down_proj"] = (rng.standard_normal((E, D, I)) * 0.08).astype(np.float32)
        save_file(tensors, str(mdir / "model.safetensors"))

        calib_dir = tmp_path / "calib"
        calib_dir.mkdir()
        ids = torch.randint(0, V, (4, 12), generator=torch.Generator().manual_seed(19), dtype=torch.int64)
        vm = torch.ones((4, 12), dtype=torch.bool)
        vm[0, 8:], vm[2, 10:] = False, False
        torch.save(ids, calib_dir / "tokens.pt")
        torch.save(vm, calib_dir / "valid_mask.pt")
        sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        (calib_dir / "manifest.json").write_text(json.dumps({
            "format": "fitq-calib-ingest/1", "text_id": f"lp_{sha[:10]}", "rows": 4, "base_rows": 4, "seq_len": 12,
            "files": {"tokens.pt": {"rows": 4, "seq_len": 12, "ids_sha256": sha}},
        }), encoding="utf-8")

        monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
        monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)

        # Stale dead-PID spill leftover (same host + same pidns) is cleaned even when the new run runs with spill OFF!
        ref_out, ref_hout = tmp_path / "ref_out", tmp_path / "ref_hout"
        stale_dead = ref_out / act_spill_dir_name(pid=99999999)
        stale_dead.mkdir(parents=True)
        (stale_dead / "hist_0000.bin").write_bytes(b"stale")
        stale_live = ref_out / act_spill_dir_name(pid=os.getpid())
        stale_live.mkdir(parents=True)
        stale_other_host = ref_out / act_spill_dir_name(pid=99999999, host_tag="remote-host.invalid")
        stale_other_host.mkdir(parents=True)

        monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "0")
        res_ram = fs.run_fisher_sensitivity(
            mdir, calib_dir, ref_out, device="cpu", model_settings=str(json_path),
            max_rows=4, max_tokens=12, n_probes=2, seed=11, emit_hout=ref_hout, hout_sums="ieee",
        )
        assert not stale_dead.exists(), "same-host+pidns dead-PID spill dir must be cleaned even when current run does not spill"
        assert stale_live.is_dir(), "live-PID spill dir must not be removed"
        assert stale_other_host.is_dir(), "remote-host spill dir must not be removed"

        # Spilled run at equal chunk_rows=2 -> 0-bit exact parity across units, expert_fisher, routed_energy, and H_out!
        monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "1")
        monkeypatch.setattr(fs, "_should_spill_fisher_acts", lambda **kw: (True, 2))
        sp_out, sp_hout = tmp_path / "sp_out", tmp_path / "sp_hout"
        res_sp = fs.run_fisher_sensitivity(
            mdir, calib_dir, sp_out, device="cpu", model_settings=str(json_path),
            max_rows=4, max_tokens=12, n_probes=2, seed=11, emit_hout=sp_hout, hout_sums="ieee",
        )
        assert res_sp["document"]["units"] == res_ram["document"]["units"]
        assert res_sp["document"]["expert_fisher"] == res_ram["document"]["expert_fisher"]
        assert res_sp["document"]["routed_energy"] == res_ram["document"]["routed_energy"]
        s_ram, s_sp = HoutSource(ref_hout, legacy=False), HoutSource(sp_hout, legacy=False)
        for l in range(L):
            for k, v in s_ram.layer(l)["dense"].items():
                assert torch.equal(v, s_sp.layer(l)["dense"][k])

        # Planted-fault RED control: corrupting a spilled history entry causes non-trivial divergence!
        orig_read = DiskHistorySpill.read_rows

        def _corrupt(self, entry_idx, r0, r1, s_end, dtype):
            t = orig_read(self, entry_idx, r0, r1, s_end, dtype)
            if int(entry_idx) == 2:
                t = t.clone()
                t[..., D : D + K_LAT] = 0
            return t

        monkeypatch.setattr(DiskHistorySpill, "read_rows", _corrupt)
        res_bad = fs.run_fisher_sensitivity(
            mdir, calib_dir, tmp_path / "bad_out", device="cpu", model_settings=str(json_path),
            max_rows=4, max_tokens=12, n_probes=2, seed=11,
        )
        assert res_bad["document"]["units"] != res_ram["document"]["units"]
    finally:
        CODE_PATHS.pop(cp_name, None)
        _FAMILY_CLASSES.pop(cp_name, None)
        ROUTER_FUNCTIONS.pop(rtr_name, None)
        fq_settings._FILES.pop(json_path.resolve(), None)
        fq_settings._MODELS.pop(mdir.resolve(), None)

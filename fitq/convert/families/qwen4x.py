# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Qwen3.8-Flash-Next / Qwen4 MoE (``code_path = 'qwen4x'``) streaming adapter:
4-stream gated residual carry, vectorised QSA indexer, host-side PLE n-gram lookup, and FlashMTP."""
from __future__ import annotations

import contextlib
import copy
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.ckpt import Checkpoint
from fitq.convert.families._common import (
    HostTableCache,
    ThreadLocalSlot,
    fill_module,
    grouped_experts_forward,
    pin_router,
)
from fitq.convert.families.qwen35 import Qwen35Arch
from fitq.convert.families.registry import register_family

GATHER_THREADS = 6
PLE_CACHE_BYTES = int(os.environ.get("PLE_CACHE_BYTES", str(8 << 30)))
TABLE_PREFIX = "ple.ple_embedding."


def M():
    from transformers.models.qwen4_exp import modeling_qwen4_exp
    return modeling_qwen4_exp


# ----------------------------------------------------------------------------------------------------------------------
# Host-side PLE n-gram table
# ----------------------------------------------------------------------------------------------------------------------
class NGram:
    """Host-side PLE n-gram embedding lookup with sorted sequential memmap reads and ``HostTableCache``."""

    def __init__(self, ck: Checkpoint, tc, layer_idx: int, layer_prefix: str):
        Mm = M()
        self.layer_idx = layer_idx
        ple_index = tc.ple_layer_ids.index(layer_idx + 1)
        self.n, self.hpn = tc.ngram_size, tc.heads_per_ngram
        self.heads = (self.n - 1) * self.hpn
        sizes, offs, tot = [], [], 0
        for h in range(self.heads):
            s = Mm._find_nth_prime_after(tc.ngram_vocab_size_base - 1, ple_index * self.heads + h + 1)
            sizes.append(s)
            offs.append(tot)
            tot += s
        self.sizes = torch.tensor(sizes, dtype=torch.long)
        self.offs = torch.tensor(offs, dtype=torch.long)
        base = f"{layer_prefix}{TABLE_PREFIX}"
        mult = Mm._build_layer_multipliers(tc.vocab_size, self.n, ple_index, tc.seed).long()
        for nm, mine in (("layer_multipliers", mult), ("ngram_heads_vocab_sizes", self.sizes),
                         ("ngram_heads_offsets", self.offs)):
            if not ck.has(base + nm):
                raise KeyError(f"n-gram table: checkpoint tensor {base + nm} missing")
            if not torch.equal(ck.get(base + nm).long(), mine):
                raise ValueError(f"n-gram table: {base + nm} differs from the config's rule")
        self.mult = mult
        eos = tc.eos_token_id
        self.eos = eos[0] if isinstance(eos, list) else eos
        shards = sorted(
            (k for k in ck.map if k.startswith(base + "ngram_embedding.shard_")),
            key=lambda k: int(k.split("shard_")[1].split(".")[0]),
        )
        if [int(k.split("shard_")[1].split(".")[0]) for k in shards] != list(range(len(shards))) or not shards:
            raise KeyError(f"n-gram table: shards of {base}ngram_embedding are not 0..n-1")
        self.names = shards
        self.tables = [ck.memmap(k) for k in shards]
        self.rows = self.tables[0].shape[0]
        if any(t.shape[0] != self.rows for t in self.tables):
            raise ValueError("n-gram table: shards of unequal row counts")
        if self.rows * len(self.tables) < tot:
            raise ValueError(f"n-gram table: {self.rows * len(self.tables)} rows < {tot} hashed rows")
        self.dim = self.tables[0].shape[1]
        self._cache: HostTableCache | None = None

    def _shift(self, ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return ids
        B, S = ids.shape
        pos = torch.arange(S, dtype=torch.long)
        eos_pos = torch.where(ids == self.eos, pos, -1)
        prev_incl = torch.cummax(eos_pos, dim=1).values
        prev = torch.cat([eos_pos.new_full((B, 1), -1), prev_incl[:, :-1]], dim=1)
        in_seg = pos.unsqueeze(0) - (prev + 1)
        src = pos - shift
        shifted = ids.gather(1, src.clamp_min(0).unsqueeze(0).expand(B, -1))
        return torch.where((in_seg >= shift) & (src.unsqueeze(0) >= 0), shifted, ids.new_full((), self.eos))

    def ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = input_ids.long().cpu()
        hist = torch.cat([x.new_full((x.shape[0], self.n - 1), self.eos), x], -1)
        sh = [self._shift(hist, s) for s in range(self.n)]
        blocks = []
        for g in range(2, self.n + 1):
            a, b = (g - 2) * self.hpn, (g - 1) * self.hpn
            mixed = sh[0] * self.mult[0]
            for p in range(1, g):
                mixed = torch.bitwise_xor(mixed, sh[p] * self.mult[p])
            blocks.append(torch.remainder(mixed.unsqueeze(-1), self.sizes[a:b].view(1, 1, -1))
                          + self.offs[a:b].view(1, 1, -1))
        return torch.cat(blocks, -1)[:, -x.shape[1] :]

    def _gather(self, r: np.ndarray) -> np.ndarray:
        if r.size == 0:
            return np.empty((0, self.dim), dtype=self.tables[0].dtype)
        out = np.empty((r.size, self.dim), dtype=self.tables[0].dtype)
        sh, lo = np.divmod(r, self.rows)
        order = np.argsort(r, kind="stable")
        sh_o, lo_o = sh[order], lo[order]
        bounds = np.searchsorted(sh_o, np.arange(len(self.tables) + 1))

        def one(s):
            a, b = bounds[s], bounds[s + 1]
            if a < b:
                out[order[a:b]] = self.tables[s][lo_o[a:b]]

        with ThreadPoolExecutor(GATHER_THREADS) as ex:
            list(ex.map(one, range(len(self.tables))))
        return out

    def _fetch_tensor(self, r: np.ndarray) -> torch.Tensor:
        arr = self._gather(r)
        t = torch.from_numpy(arr)
        return t.view(torch.bfloat16) if arr.dtype == np.uint16 else t

    def preload(self, *ids_list: torch.Tensor, max_bytes: int | None = PLE_CACHE_BYTES) -> int:
        parts = [self.ids(x).reshape(-1).numpy() for x in ids_list if x is not None and x.numel()]
        if not parts:
            self._cache = None
            return 0
        row_bytes = self.dim * np.dtype(self.tables[0].dtype).itemsize
        if max_bytes is not None and (max_bytes // row_bytes) <= 0:
            self._cache = None
            return 0
        all_r = parts[0] if len(parts) == 1 else np.concatenate(parts)
        self._cache = HostTableCache.build(all_r, self._fetch_tensor, max_bytes=max_bytes, row_bytes=row_bytes)
        return int(self._cache.keys.size)

    def clear_cache(self) -> None:
        self._cache = None

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        r = self.ids(input_ids).reshape(-1).numpy()
        B, S = input_ids.shape
        if self._cache is not None and r.size:
            def _miss(m_idx: np.ndarray) -> torch.Tensor:
                u, inv = np.unique(m_idx, return_inverse=True)
                return self._fetch_tensor(u).index_select(0, torch.from_numpy(inv))

            t = self._cache.lookup(r, fetch_miss=_miss)
        else:
            u_r, inv = np.unique(r, return_inverse=True)
            t = self._fetch_tensor(u_r).index_select(0, torch.from_numpy(inv))
        return t.view(B, S, self.heads * self.dim)


class PrecomputedNGram(nn.Module):
    """Thread-local PLE n-gram embedding stand-in for ``ple.ple_embedding``."""

    def __init__(self):
        super().__init__()
        self._slot = ThreadLocalSlot()

    @property
    def cur(self):
        return self._slot.get()

    @cur.setter
    def cur(self, v):
        self._slot._tls.val = v

    def forward(self, input_ids, past_key_values=None):
        cur = self.cur
        if cur is None or tuple(cur.shape[:2]) != tuple(input_ids.shape):
            raise RuntimeError("n-gram embeddings for this batch were not set (run_layer needs the rows' token ids)")
        return cur


# ----------------------------------------------------------------------------------------------------------------------
# Vectorised QSA attention
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def indexer_mask(ix, qk, cos, sin, qchunk: int = 1024):
    rot = M().apply_rotary_pos_emb
    B, S, _ = qk.shape
    cr = ix.compress_ratio
    k = getattr(ix, "block_topk", None) or (ix.token_budget // cr)
    if S <= ix.token_budget + cr - 1:
        return None
    d, H = ix.index_head_dim, ix.index_n_heads
    q, tk = torch.split(qk, [H * d, ix.index_kv_heads * d], dim=-1)
    q = rot(ix.q_layernorm(q.reshape(B, S, -1, d)), cos=cos, sin=sin, unsqueeze_dim=2).float()
    keys = tk.reshape(B, S, -1, d).squeeze(2)
    nbt = S // cr
    pooled = ix.k_layernorm(keys[:, : nbt * cr].reshape(B, nbt, cr, d).float().mean(2).to(keys.dtype))
    starts = torch.arange(nbt, device=keys.device) * cr
    bk = rot(pooled.unsqueeze(2), cos=cos[:, starts], sin=sin[:, starts], unsqueeze_dim=2).squeeze(2).float()
    mask = torch.zeros(B, 1, S, S, dtype=torch.bool, device=keys.device)
    blk, tokpos = torch.arange(nbt, device=keys.device), torch.arange(S, device=keys.device)
    for q0 in range(0, S, qchunk):
        q1 = min(S, q0 + qchunk)
        qi = torch.arange(q0, q1, device=keys.device)
        nb = (qi + 1) // cr
        sc = (torch.relu(torch.einsum("bqhd,bnd->bqnh", q[:, q0:q1], bk)).sum(-1) / math.sqrt(d)).masked_fill(
            ~(blk[None, :] < nb[:, None])[None], float("-inf")
        )
        top = sc.topk(min(k, nbt), dim=-1).indices
        sel = torch.zeros(B, q1 - q0, nbt + 1, dtype=torch.bool, device=keys.device)
        sel.scatter_(-1, torch.where(top < nb[None, :, None], top, nbt), True)
        mask[:, 0, q0:q1, : nbt * cr] = sel[..., :nbt].repeat_interleave(cr, dim=-1)
        mask[:, 0, q0:q1] |= ((tokpos[None, :] >= (nb * cr)[:, None]) & (tokpos[None, :] <= qi[:, None]))[None]
    return mask


def attention_forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
    rot = M().apply_rotary_pos_emb
    B, S, _ = hidden_states.shape
    cos, sin = position_embeddings
    qk = self.indexer.index_qk_proj(hidden_states)
    sel = indexer_mask(self.indexer, qk, cos, sin)
    hs = (B, S, -1, self.head_dim)
    q, gate = torch.chunk(self.q_proj(hidden_states).view(B, S, -1, self.head_dim * 2), 2, dim=-1)
    q = self.q_norm(q.reshape(hs)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hs)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hs).transpose(1, 2)
    q, k = rot(q, k, cos, sin)
    sdpa_ctx = (
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        if getattr(torch.version, "hip", None)
        else contextlib.nullcontext()
    )
    with sdpa_ctx:
        if sel is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling, enable_gqa=True)
        else:
            o = torch.empty_like(q)
            qc = max(256, (1 << 28) // (q.shape[1] * S * 4))
            for q0 in range(0, S, qc):
                q1 = min(S, q0 + qc)
                o[:, :, q0:q1] = F.scaled_dot_product_attention(
                    q[:, :, q0:q1], k[:, :, :q1], v[:, :, :q1],
                    attn_mask=sel[:, :, q0:q1, :q1], scale=self.scaling, enable_gqa=True,
                )
    return self.o_proj(o.transpose(1, 2).reshape(B, S, -1) * torch.sigmoid(gate.reshape(B, S, -1))), None


def _load_qwen4_config(path):
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(path)
        return cfg, cfg.model_type
    except (KeyError, ValueError):
        raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
        orig_type = raw.get("model_type")
        if orig_type != "qwen4_moe":
            raise
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
        patched = copy.deepcopy(raw)
        patched["model_type"] = "qwen4_exp"
        for sub, old, new in (("text_config", "qwen4_moe_text", "qwen4_exp_text"),
                              ("vision_config", "qwen4_moe_vision", "qwen4_exp_vision")):
            if isinstance(patched.get(sub), dict) and patched[sub].get("model_type") == old:
                patched[sub]["model_type"] = new
        return Qwen4ExpConfig(**patched), orig_type


@register_family("qwen4x")
class Qwen4ExpArch(Qwen35Arch):
    """Qwen3.8-Flash-Next / Qwen4 MoE text model (+ FlashMTP), one decoder layer at a time."""

    CODE_PATH = "qwen4x"

    def _load_config(self):
        cfg, mt = _load_qwen4_config(self.path)
        tc_key = self.st.arch.get("text_config")
        return cfg, mt, (getattr(cfg, tc_key) if tc_key else cfg)

    def _configure_text_config(self) -> None:
        super()._configure_text_config()
        if not getattr(self.tc, "norm_topk_prob", False):
            raise ValueError("qwen4_exp router without norm_topk_prob: not the pinned router of this converter")

    def _resolve_head_name(self) -> str:
        if self.tied or not self.ck.has(self.st.head_name):
            raise ValueError(f"qwen4_exp: the converter expects an untied {self.st.head_name}")
        return self.st.head_name

    def _init_carry(self) -> None:
        self.hc = int(self.tc.hc_count)
        self.W = self.hc * self.D
        self.ple_layers = [i - 1 for i in self.tc.ple_layer_ids]
        self._ngram: dict = {}
        self._pos: dict = {}

    def _load_ends(self) -> None:
        self.embed_w = self.ck.get(self.st.embedding_name).to(self.dev, self.dtype)
        with torch.device("meta"):
            mixer = self.M.Qwen4ExpTextGatedResidual(self.tc, use_combine=False)
        self.norm = self._fill(mixer, self.st.final_norm_name)

    def _fill(self, mod: nn.Module, prefix: str, *, expert_prefix: str = "") -> nn.Module:
        raw = {k[len(prefix) :]: self.ck.get(k) for k in self.ck.names(prefix)}
        mod, offload_names, chunk_size = fill_module(
            self, mod, raw, prefix, expert_prefix=expert_prefix, plan_offload=bool(expert_prefix),
        )
        if offload_names and hasattr(mod, "layers") and len(mod.layers) > 0:
            self._mark_offloaded_experts(self.experts(mod.layers[0]), chunk_size)
        return mod

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W, ple_layers=self.ple_layers)
        return d

    def ngram(self, l: int) -> NGram:
        if l not in self._ngram:
            self._ngram[l] = NGram(self.ck, self.tc, l, self.layer_prefix(l))
        return self._ngram[l]

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes: int | None = PLE_CACHE_BYTES):
        hit = [l for l in dict.fromkeys(layers) if l in self.ple_layers]
        if not hit:
            yield
            return
        saved = []
        per_layer_max = (
            max(1, int(max_bytes) // len(hit))
            if (max_bytes is not None and int(max_bytes) > 0)
            else max_bytes
        )
        try:
            for l in hit:
                ng = self.ngram(l)
                saved.append((ng, ng._cache))
                ng.preload(*ids_list, max_bytes=per_layer_max)
            yield
        finally:
            for ng, prev in saved:
                ng._cache = prev

    def layer_names(self, l: int) -> list[str]:
        p = self.layer_prefix(l)
        return [k for k in self.ck.names(p) if not k[len(p) :].startswith(TABLE_PREFIX)]

    def new_layer(self, l: int) -> nn.Module:
        layer = self.Layer(self.tc, l)
        if layer.ple is not None:
            layer.ple.ple_embedding = PrecomputedNGram()
        return layer

    def patch_layer(self, layer, l: int) -> None:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn.forward = attention_forward.__get__(attn)

    def _pos_emb(self, B: int, S: int):
        key = (B, S)
        if key not in self._pos:
            p = torch.arange(S, device=self.dev).view(1, 1, -1).expand(3, B, -1)
            self._pos = {key: self.rotary(torch.empty(1, dtype=self.dtype, device=self.dev), p)}
        return self._pos[key]

    def run_layer(self, layer, l: int, x: torch.Tensor,
                  ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
        B, S, _ = x.shape
        ple = layer.ple is not None
        if ple:
            if ids is None or tuple(ids.shape) != (B, S):
                raise ValueError(f"layer {l} (PLE): run_layer needs the rows' token ids [B, S]")
            cur = self.ngram(l).embed(ids.cpu()).to(self.dev, self.dtype)
            layer.ple.ple_embedding.cur = cur.requires_grad_(True) if torch.is_grad_enabled() else cur
        try:
            y = layer(
                x, position_embeddings=self._pos_emb(B, S), attention_mask=None, conv_mask=None,
                past_key_values=None,
                ple_input_ids=torch.zeros(B, S, dtype=torch.long, device=self.dev) if ple else None,
            )
        finally:
            if ple:
                layer.ple.ple_embedding.cur = None
        return y[0] if isinstance(y, (tuple, list)) else y

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.dev), self.embed_w).repeat(1, 1, self.hc)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.to(self.dev))

    def mtp_input(self, h_last: torch.Tensor) -> torch.Tensor:
        return h_last.to(self.dev)

    def build_mtp(self) -> nn.Module:
        pre = self.check_mtp()
        if getattr(self.tc, "mtp_use_dedicated_embeddings", False):
            raise ValueError("MTP with dedicated embeddings is not supported (Flash-Next: shared)")
        tc_m = copy.deepcopy(self.tc)
        tc_m.layer_types = list(self.tc.layer_types) + ["indexed_attention"]
        tc_m.num_hidden_layers = self.n_layers + 1
        with torch.device("meta"):
            m = nn.Module()
            m.fc_embedding = nn.Linear(self.D, self.D, bias=False)
            m.fc_hidden = nn.Linear(self.D, self.D, bias=False)
            m.pre_fc_norm_embedding = self.Norm(self.D, eps=self.tc.rms_norm_eps)
            m.pre_fc_norm_hidden = self.Norm(self.W, eps=self.tc.rms_norm_eps)
            m.hyper_connection_mixer = self.M.Qwen4ExpTextGatedResidual(self.tc, use_combine=False)
            m.layers = nn.ModuleList([self.Layer(tc_m, self.n_layers)])
        if m.layers[0].ple is not None:
            raise ValueError("MTP layer got a PLE block")
        m = self._fill(m, pre, expert_prefix="layers.0.")
        ex = self.experts(m.layers[0])
        if ex is not None:
            ex.forward = grouped_experts_forward.__get__(ex)
            if self.st.arch.get("routers"):
                pin_router(self.router(m.layers[0]), self.st.arch["routers"])
        self.patch_layer(m.layers[0], self.n_layers)
        return m

    def run_mtp(self, m, h_last: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        emb = F.embedding(ids[:, 1:].to(self.dev), self.embed_w)
        if torch.is_grad_enabled():
            emb = emb.detach().requires_grad_(True)
        e = m.fc_embedding(m.pre_fc_norm_embedding(emb))
        h = m.pre_fc_norm_hidden(h_last[:, :-1].to(self.dev))
        B, S1, _ = h.shape
        x = (e.unsqueeze(-2) + m.fc_hidden(h.view(B, S1, self.hc, self.D))).reshape(B, S1, self.W)
        y = m.layers[0](x, position_embeddings=self._pos_emb(B, S1), attention_mask=None, conv_mask=None,
                        past_key_values=None, ple_input_ids=None)
        return m.hyper_connection_mixer(y[0] if isinstance(y, (tuple, list)) else y)

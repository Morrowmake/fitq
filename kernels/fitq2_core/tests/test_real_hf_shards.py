#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify fitq2_core general fallback on published MIT-licensed Hugging Face FITQ 2.0 checkpoints.

Uses HTTP Range requests to fetch ONLY the exact target tensors (a few MB total, never whole shards)
into a temporary directory that is unconditionally deleted on exit. Nothing from HF is copied into
our source tree.

Public MIT-licensed FITQ 2.0 checkpoints fetched via HTTP Range (zero permanent disk):
  1. veau/DeepSeek-V4.1-Flash-1214-FITQ2-3.29bpw (layers.1 MoE: 5 distinct codes fq2, fq2p5, fq3, fq3p5, fq4
     in ONE layer -> runs moe_forward_general with 5 real experts, 1 per distinct code!)
  2. wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw:
     - model.layers.6.mlp.experts.10.gate_up [2560, 4096] fq0p75 (V=16 sub-1-bit!)
     - model.layers.10.mlp.experts.0.down    [4096, 1280] fq1    (V=8 1-bit!)
     - model.visual.blocks.0.mlp.linear_fc2.weight [1152, 4304] fq6, rot_in=16, rot_out=1 (non-128 K=4304!)
     - model.layers.15.attention.kv_a_proj_with_mqa.weight [576, 4096] rot_out=64 (non-128 N=576!)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sm80_gpu_proof import CODE_META, dense_ref_fp64, load_so, unit_from_u32

NAME_TO_CID = {v[0]: k for k, v in CODE_META.items()}
DTYPE_MAP = {
    "U32": np.uint32,
    "I32": np.int32,
    "F32": np.float32,
    "BF16": np.uint16,
    "F16": np.float16,
    "U8": np.uint8,
    "I8": np.int8,
}


def http_get(url: str, rng: tuple[int, int] | None = None) -> bytes:
    hdrs = {"User-Agent": "fitq2-core-shard-test"}
    if rng is not None:
        hdrs["Range"] = f"bytes={rng[0]}-{rng[1]}"
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


class RemoteSafetensorsShard:
    """Zero-disk HTTP-Range reader for a single safetensors file (reads header + only requested tensors)."""

    def __init__(self, repo: str, shard: str):
        self.url = f"https://huggingface.co/{repo}/resolve/main/{shard}"
        hdr_len = struct.unpack("<Q", http_get(self.url, (0, 7)))[0]
        raw_hdr = http_get(self.url, (8, 8 + hdr_len - 1))
        self.meta = json.loads(raw_hdr.decode("utf-8"))
        self.data_base = 8 + hdr_len

    def has(self, key: str) -> bool:
        return key in self.meta

    def read_tensor(self, key: str) -> np.ndarray:
        info = self.meta[key]
        dt = info["dtype"]
        off0, off1 = info["data_offsets"]
        raw = http_get(self.url, (self.data_base + off0, self.data_base + off1 - 1))
        arr = np.frombuffer(raw, dtype=DTYPE_MAP[dt]).reshape(info["shape"]).copy()
        if dt == "BF16":
            u32 = arr.astype(np.uint32) << np.uint32(16)
            return u32.view(np.float32)
        if dt == "F16":
            return arr.astype(np.float32)
        return arr


def fetch_fitq2_linear(repo: str, wmap: dict, manifest: dict, base_key: str, shard_cache: dict):
    """Fetch (raw_w_u32, s_row_f32, sign_in_u32, out_signs_u32, bias_f32, meta_dict) via HTTP Range."""
    rec = manifest[base_key]
    code_name = rec.get("code") or ("plain8" if rec.get("kind") == "plain8" else None)
    assert code_name in NAME_TO_CID, f"{base_key}: unsupported code {code_name} in {rec}"
    cid = NAME_TO_CID[code_name]
    N, K = int(rec["shape"][0]), int(rec["shape"][1])
    rot_in = int(rec.get("rot_in", 128))
    rot_out = int(rec.get("rot_out", 128))
    unit = float(rec.get("unit", unit_from_u32(CODE_META[cid][9])))

    def get_shard(k):
        sh = wmap[k]
        if (repo, sh) not in shard_cache:
            shard_cache[(repo, sh)] = RemoteSafetensorsShard(repo, sh)
        return shard_cache[(repo, sh)]

    parts = rec.get("parts") or {}
    # Locate packed payload & scale keys via manifest parts dict
    if code_name == "plain8":
        u8_key = parts.get("u8") or (base_key + ".q")
        u8_arr = get_shard(u8_key).read_tensor(u8_key).astype(np.uint8).reshape(N, K)
        # Repack [N, K] u8 -> canonical [K/16, N/16, 64] uint32 tiles
        raw_w = u8_arr.reshape(N // 16, 16, K // 16, 16).transpose(2, 0, 1, 3).copy().view(np.uint32)
    else:
        data_key = parts.get("streams") or next(
            (base_key + suf for suf in (".streams", ".data", ".packed", ".tiles") if (base_key + suf) in wmap), None
        )
        assert data_key, f"{base_key}: missing streams key in {parts}"
        raw_w = get_shard(data_key).read_tensor(data_key)
        if raw_w.dtype == np.uint8:
            raw_w = raw_w.view(np.uint32)
        elif raw_w.dtype == np.int32:
            raw_w = raw_w.view(np.uint32)

    scale_key = parts.get("s_row") or next(
        (base_key + suf for suf in (".s_row", ".scale", ".scales") if (base_key + suf) in wmap), None
    )
    assert scale_key, f"{base_key}: missing s_row key in {parts}"
    s_row = get_shard(scale_key).read_tensor(scale_key).astype(np.float32).reshape(N)

    # Optional sign_in (references a kind='signs' entry in manifest whose parts['bits'] is in wmap)
    sign_in = None
    si_name = rec.get("sign_in") or rec.get("in_signs")
    if isinstance(si_name, str):
        si_rec = manifest.get(si_name)
        si_key = (si_rec.get("parts") or {}).get("bits") if isinstance(si_rec, dict) else None
        if si_key and si_key in wmap:
            sign_in = get_shard(si_key).read_tensor(si_key).view(np.uint32).reshape(-1)
        elif si_name in wmap:
            sign_in = get_shard(si_name).read_tensor(si_name).view(np.uint32).reshape(-1)

    out_signs = None
    os_key = parts.get("out_signs")
    if isinstance(os_key, str) and os_key in wmap:
        out_signs = get_shard(os_key).read_tensor(os_key).view(np.uint32).reshape(-1)

    bias = None
    bias_key = base_key.replace(".weight", ".bias") if base_key.endswith(".weight") else (base_key + ".bias")
    if bias_key in wmap and bias_key != base_key:
        bias = get_shard(bias_key).read_tensor(bias_key).astype(np.float32).reshape(N)

    return raw_w.reshape(-1), s_row, sign_in, out_signs, bias, dict(
        key=base_key, code=code_name, cid=cid, N=N, K=K, rot_in=rot_in, rot_out=rot_out, unit=unit
    )


def verify_real_dense(ext_v2, repo, wmap, manifest, base_key, shard_cache, rng):
    raw_w, s_row, sign_in, out_signs, bias, info = fetch_fitq2_linear(repo, wmap, manifest, base_key, shard_cache)
    dev = torch.device("cuda")
    M = 2
    N, K, ri, ro, cid, unit = info["N"], info["K"], info["rot_in"], info["rot_out"], info["cid"], info["unit"]
    x_np = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)

    y_ref = dense_ref_fp64(
        x_np, raw_w, s_row,
        sign_in.view(np.int32) if sign_in is not None else None,
        out_signs.view(np.int32) if out_signs is not None else None,
        bias if bias is not None else np.empty((0,), np.float32),
        np.empty((0,), np.uint8),
        unit, N, K, ri, ro, cid,
    )

    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=dev)
    y_got = torch.empty((M, N), dtype=torch.float32, device=dev)
    ext_v2.dense_linear_general(
        torch.from_numpy(x_np).to(dev),
        torch.from_numpy(raw_w.view(np.int32)).to(dev),
        torch.from_numpy(s_row).to(dev),
        torch.from_numpy(sign_in.view(np.int32)).to(dev) if sign_in is not None else empty_i32,
        torch.from_numpy(out_signs.view(np.int32)).to(dev) if out_signs is not None else empty_i32,
        torch.from_numpy(bias).to(dev) if bias is not None else empty_f32,
        empty_u8,
        unit, N, K, ri, ro, cid, y_got,
    )
    got_np = y_got.cpu().numpy().astype(np.float64)
    rms = math.sqrt(float(np.mean(y_ref ** 2))) + 1e-12
    max_abs = float(np.max(np.abs(got_np - y_ref)))
    rel = max_abs / rms
    tol = 5e-5 if (info["code"] == "plain8" and K >= 4096) else 1e-5
    assert rel < tol, f"FAIL {repo}:{base_key} rel={rel:.3e} >= tol={tol:.1e}"
    print(f"[PASS] REAL HF {repo} :: {base_key} [{N}x{K}] code={info['code']} rot=({ri},{ro}) max_abs={max_abs:.3e} rel={rel:.3e}")


def verify_veau_5code_moe(ext_v2, shard_cache, rng):
    """Verify 5-code MoE layer from veau/DeepSeek-V4.1-Flash-1214-FITQ2-3.29bpw (layers.1)."""
    repo = "veau/DeepSeek-V4.1-Flash-1214-FITQ2-3.29bpw"
    wmap = json.loads(http_get(f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json").decode())["weight_map"]
    manifest = json.loads(http_get(f"https://huggingface.co/{repo}/resolve/main/fitq_manifest.json").decode())["tensors"]

    # Pick real experts from layers.1 whose (gate_up + down) union covers all 5 distinct codes in layers.1!
    by_code = {}
    for k, v in manifest.items():
        if k.startswith("layers.1.ffn.experts.") and (k.endswith(".gate_up") or k.endswith(".down")) and isinstance(v, dict):
            c = v.get("code")
            if c and c not in by_code:
                exp_idx = int(k.split(".")[4])
                by_code[c] = exp_idx
    assert len(by_code) >= 5, f"expected >=5 codes in layers.1, got {by_code}"
    # Deduplicate expert indices while preserving all 5 distinct codes across gate_up+down
    seen_e = set()
    chosen = []
    for cname, eidx in sorted(by_code.items()):
        if eidx not in seen_e:
            seen_e.add(eidx)
            chosen.append((cname, eidx))
    print(f"\n=== Real 5-Code MoE Layer: {repo} layers.1 -> experts={chosen} (codes across gu+dn: {sorted(by_code)}) ===", flush=True)

    dev = torch.device("cuda")
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=dev)

    w1_l, sr1_l, os1_l, b1_l, mk1_l, u1_l, c1_l = [], [], [], [], [], [], []
    w2_l, sr2_l, os2_l, is2_l, b2_l, u2_l, c2_l = [], [], [], [], [], [], []
    ref_exps = []
    H = I = ri1 = ro1 = ri2 = ro2 = None
    si1_np = None

    for cname, eidx in chosen:
        k_gu = f"layers.1.ffn.experts.{eidx}.gate_up"
        k_dn = f"layers.1.ffn.experts.{eidx}.down"
        rw1, sr1, si1, os1, b1, i1 = fetch_fitq2_linear(repo, wmap, manifest, k_gu, shard_cache)
        rw2, sr2, si2, os2, b2, i2 = fetch_fitq2_linear(repo, wmap, manifest, k_dn, shard_cache)
        H, I = i1["K"], i1["N"] // 2
        ri1, ro1, ri2, ro2 = i1["rot_in"], i1["rot_out"], i2["rot_in"], i2["rot_out"]
        if si1_np is None:
            si1_np = si1
        w1_l.append(torch.from_numpy(rw1.view(np.int32)).to(dev))
        sr1_l.append(torch.from_numpy(sr1).to(dev))
        os1_l.append(torch.from_numpy(os1.view(np.int32)).to(dev) if os1 is not None else empty_i32)
        b1_l.append(torch.from_numpy(b1).to(dev) if b1 is not None else empty_f32)
        mk1_l.append(empty_u8)
        u1_l.append(i1["unit"]); c1_l.append(i1["cid"])

        w2_l.append(torch.from_numpy(rw2.view(np.int32)).to(dev))
        sr2_l.append(torch.from_numpy(sr2).to(dev))
        os2_l.append(torch.from_numpy(os2.view(np.int32)).to(dev) if os2 is not None else empty_i32)
        is2_l.append(torch.from_numpy(si2.view(np.int32)).to(dev) if si2 is not None else empty_i32)
        b2_l.append(torch.from_numpy(b2).to(dev) if b2 is not None else empty_f32)
        u2_l.append(i2["unit"]); c2_l.append(i2["cid"])
        ref_exps.append(((rw1, sr1, si1, os1, b1, i1), (rw2, sr2, si2, os2, b2, i2)))

    # Route 2 tokens across all selected distinct-code experts!
    E_sel = len(chosen)
    T, topk = 2, E_sel
    x_np = rng.uniform(-0.8, 0.8, size=(T, H)).astype(np.float32)
    ids_np = np.array([list(range(E_sel)), list(reversed(range(E_sel)))], dtype=np.int32)
    wts_np = np.full((T, topk), 1.0 / topk, dtype=np.float32)

    y_got = torch.empty((T, H), dtype=torch.float32, device=dev)
    ext_v2.moe_forward_general(
        torch.from_numpy(x_np).to(dev),
        torch.from_numpy(ids_np).to(dev),
        torch.from_numpy(wts_np).to(dev),
        torch.from_numpy(si1_np.view(np.int32)).to(dev) if si1_np is not None else empty_i32,
        w1_l, sr1_l, os1_l, b1_l, mk1_l, u1_l, c1_l,
        [], [], [], [], [], [],
        w2_l, sr2_l, os2_l, is2_l, b2_l, u2_l, c2_l,
        H, I, 0, ri1, ro1, ri2, ro2, True, False, 1, 0.0, y_got,
    )

    # Independent FP64 SwiGLU MoE reference
    y_ref = np.zeros((T, H), dtype=np.float64)
    for t in range(T):
        xt = x_np[t:t+1]
        for k in range(topk):
            e = int(ids_np[t, k])
            (rw1, sr1, si1, os1, b1, i1), (rw2, sr2, si2, os2, b2, i2) = ref_exps[e]
            y1 = dense_ref_fp64(xt, rw1, sr1,
                                si1.view(np.int32) if si1 is not None else None,
                                os1.view(np.int32) if os1 is not None else None,
                                b1 if b1 is not None else np.empty((0,), np.float32),
                                np.empty((0,), np.uint8),
                                i1["unit"], 2 * I, H, ri1, ro1, i1["cid"])
            g, u = y1[:, :I], y1[:, I:]
            h = (g / (1.0 + np.exp(-g))) * u
            y2 = dense_ref_fp64(h.astype(np.float32), rw2, sr2,
                                si2.view(np.int32) if si2 is not None else None,
                                os2.view(np.int32) if os2 is not None else None,
                                b2 if b2 is not None else np.empty((0,), np.float32),
                                np.empty((0,), np.uint8),
                                i2["unit"], H, I, ri2, ro2, i2["cid"])
            y_ref[t] += float(wts_np[t, k]) * y2[0]

    got_np = y_got.cpu().numpy().astype(np.float64)
    rms = math.sqrt(float(np.mean(y_ref ** 2))) + 1e-12
    max_abs = float(np.max(np.abs(got_np - y_ref)))
    rel = max_abs / rms
    assert rel < 1e-4, f"FAIL veau 5-code MoE rel={rel:.3e}"
    print(f"[PASS] REAL HF 5-code MoE ({[c for c, _ in chosen]}, H={H}, I={I}): max_abs={max_abs:.3e} rel={rel:.3e}")


def fetch_repo_provenance(repo: str) -> dict:
    info = json.loads(http_get(f"https://huggingface.co/api/models/{repo}").decode())
    lic = info.get("cardData", {}).get("license") or [t for t in info.get("tags", []) if t.startswith("license:")]
    return {"repo": repo, "license": lic, "sha": info.get("sha")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-so", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    ext_v2 = load_so(args.v2_so, "fitq2_sm80_v2")
    rng = np.random.default_rng(777)
    shard_cache = {}

    repo_ling = "wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw"
    repo_veau = "veau/DeepSeek-V4.1-Flash-1214-FITQ2-3.29bpw"
    prov_ling = fetch_repo_provenance(repo_ling)
    prov_veau = fetch_repo_provenance(repo_veau)
    print(f"PROVENANCE Ling: {prov_ling}", flush=True)
    print(f"PROVENANCE Veau: {prov_veau}", flush=True)

    # 1. Real MIT Ling-3.3-flash-FITQ2-2bpw exotic tensors (fq0p75, fq1, rot_out=64 non-128, rot_in=16/rot_out=1 non-128)
    wmap_ling = json.loads(http_get(f"https://huggingface.co/{repo_ling}/resolve/main/model.safetensors.index.json").decode())["weight_map"]
    man_ling = json.loads(http_get(f"https://huggingface.co/{repo_ling}/resolve/main/fitq_manifest.json").decode())["tensors"]
    for key in [
        "model.layers.6.mlp.experts.10.gate_up",                   # fq0p75 (V=16!)
        "model.layers.10.mlp.experts.0.down",                      # fq1    (V=8!)
        "model.visual.blocks.0.mlp.linear_fc2.weight",             # fq6, non-128 K=4304, rot_in=16, rot_out=1!
        "model.layers.15.attention.kv_a_proj_with_mqa.weight",     # non-128 N=576, rot_out=64!
    ]:
        verify_real_dense(ext_v2, repo_ling, wmap_ling, man_ling, key, shard_cache, rng)

    # 2. Real MIT veau/DeepSeek-V4.1-Flash-1214-FITQ2-3.29bpw 5-code MoE layer
    verify_veau_5code_moe(ext_v2, shard_cache, rng)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"provenance": [prov_ling, prov_veau], "status": "PASS"}, indent=2))
    print("\nALL_REAL_HF_SHARD_PROOFS_PASSED (0 bytes left on disk)")


if __name__ == "__main__":
    main()

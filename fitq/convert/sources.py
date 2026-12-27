# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Inputs of a conversion that come from outside the checkpoint: the calibration text directory,
the MoE coverage pool, and the output statistics (H_out). Every input is identified in the file
signature by content hashes; a mismatch is a hard error (no silent substitute).

- text: ``--text DIR`` = packed calibration directory (``tokens.pt`` int64 ``[rows, S]`` + ``manifest.json``),
  verified strictly in-package (model config / tokenizer / chat-template sha256, ids sha256, guards,
  reserved sets refused).
- coverage pool (MoE): ``--coverage DIR | auto | none`` = coverage pool directory (``role=coverage_pool``,
  ``main_text_id`` must equal the text's id), ``auto`` (extra rows beyond ``calib_n``), or ``none``.
- output statistics: ``--hout DIR`` = ``fitq.convert.hout`` output (manifest checked against model, text rows,
  and seed), or built by ``driver`` into the work directory when not given.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import torch

from fitq.format.header import _file_sha256, file_sha256


class InputError(RuntimeError):
    pass


def ids_sha256(ids: torch.Tensor) -> str:
    return hashlib.sha256(ids.contiguous().to(torch.int64).numpy().tobytes()).hexdigest()


def pathfree(x):
    """x without machine locations: every 'dir' / 'path' key removed at any depth. Inputs are identified by content
    hashes; where they lay on a machine goes to the work directory's run.json, never into a file or a signature (a
    file made on another machine from the same inputs is the same file)."""
    if isinstance(x, dict):
        return {k: pathfree(v) for k, v in x.items() if k not in ("dir", "path")}
    if isinstance(x, list):
        return [pathfree(v) for v in x]
    return x


def _verify_sampletext_dir(d: Path, model_dir: str, *, role: str = "text") -> dict:
    """Built-in strict verifier for pre-packed ``hx-sampletext/1`` (and ``fitq-calib-ingest/1``) directories.

    Checks manifest structure, role, evaluation-leakage guards (all hits == 0), model config/tokenizer/chat-template
    SHA-256 bindings when recorded, and ``tokens.pt`` file SHA-256. Never silently skips a mismatch.
    """
    mp = d / "manifest.json"
    if not mp.is_file():
        raise InputError(f"{d}: missing manifest.json")
    try:
        man = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise InputError(f"{d}: unreadable manifest.json ({e})") from None
    if not isinstance(man, dict):
        raise InputError(f"{d}: manifest.json must be a JSON object")
    fmt = man.get("format")
    if fmt not in ("hx-sampletext/1", "fitq-calib-ingest/1"):
        raise InputError(f"{d}: unsupported text manifest format {fmt!r}")
    man_role = man.get("role")
    if man_role is not None:
        if str(man_role).lower() in ("eval", "scoring", "heldout", "bench", "sealed"):
            raise InputError(f"{d}: refused reserved evaluation/scoring role {man_role!r}")
        if man_role != role:
            raise InputError(f"{d}: expected text role {role!r}, manifest has {man_role!r}")
    for g in (man.get("guards") or []):
        if isinstance(g, dict) and int(g.get("hits") or 0) != 0:
            raise InputError(f"{d}: guard {g.get('name')!r} reported {g.get('hits')} overlap hit(s); refused")
    mrec = man.get("model")
    if isinstance(mrec, dict) and model_dir:
        mdir = Path(model_dir)
        for field, fname in (
            ("config_sha256", "config.json"),
            ("tokenizer_sha256", "tokenizer.json"),
            ("chat_template_sha256", "chat_template.jinja"),
        ):
            want = mrec.get(field)
            fp = mdir / fname
            if want and fp.is_file():
                got = file_sha256(fp)
                if got != want:
                    raise InputError(
                        f"{d}: manifest model.{field}={want[:16]}... does not match {fp} ({got[:16]}...)"
                    )
    tp = d / "tokens.pt"
    if not tp.is_file():
        raise InputError(f"{d}: missing tokens.pt")
    frec = ((man.get("files") or {}).get("tokens.pt")) or {}
    if not isinstance(frec, dict) or not frec.get("ids_sha256"):
        raise InputError(f"{d}: manifest missing files['tokens.pt'].ids_sha256")
    if frec.get("file_sha256"):
        got_fsha = file_sha256(tp)
        if got_fsha != frec["file_sha256"]:
            raise InputError(f"{d}: tokens.pt file_sha256 mismatch")
    return man


def openings_rule(d: Path, man: dict) -> None:
    """Thought-opening calibration prefixes are only allowed in texts without model own-answers."""
    if not man.get("openings"):
        return
    own = man.get("own_share")
    base = (man.get("arm") or {}).get("base")
    if own is None and base and (d.parent / base / "manifest.json").is_file():
        own = json.loads((d.parent / base / "manifest.json").read_text()).get("own_share")
    if own is None:
        raise InputError(f"{d}: a text with thought openings whose own-answer share cannot be read (its own_share, "
                         f"or base {base!r} beside it); openings go only with texts without own answers")
    if float(own) > 0:
        raise InputError(f"{d}: thought openings on a text with own answers (own share {own}); openings are allowed "
                         f"only with texts without own answers")


def load_text(text_dir: str | None, model_dir: str, *, row_len: int | None = None) -> tuple[torch.Tensor, dict]:
    """(ids int64 [rows, S], text record for the signature). row_len (--row-len N, the plan's calibration row length):
    a text whose rows have another length is REFUSED (a short-row text for a long-row plan, or the reverse)."""
    ids, rec = _load_text(text_dir, model_dir)
    if row_len is not None and int(ids.shape[1]) != int(row_len):
        raise InputError(f"{text_dir}: rows of {int(ids.shape[1])} tokens, but the plan says --row-len "
                         f"{int(row_len)}: refused (give the text the plan was written for)")
    return ids, rec


def _mask_sha256(mask: torch.Tensor) -> str:
    m = mask.detach().cpu().to(torch.bool).contiguous()
    return hashlib.sha256(m.view(torch.uint8).numpy().tobytes()).hexdigest()


def _validate_row_lengths(raw: object, n_rows: int, seq_len: int, src: Path) -> list[int]:
    if not isinstance(raw, list) or len(raw) != n_rows:
        raise InputError(f"{src}: manifest row_lengths must be a list of length {n_rows}")
    out: list[int] = []
    for i, v in enumerate(raw):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1 or v > seq_len:
            raise InputError(f"{src}: invalid row_lengths[{i}]={v!r} (expected int in [1, {seq_len}])")
        out.append(int(v))
    return out


def _load_text(text_dir: str | None, model_dir: str) -> tuple[torch.Tensor, dict]:
    """(ids int64 [rows, S], text record for the signature)."""
    if text_dir is None:
        raise InputError("--text DIR is required (tokenized calibration directory with tokens.pt + manifest.json)")
    d = Path(text_dir)
    mp = d / "manifest.json"
    if mp.is_file():
        try:
            man_peek = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            man_peek = None
        if isinstance(man_peek, dict) and man_peek.get("format") == "fitq-calib-ingest/1":
            ids = torch.load(d / "tokens.pt", map_location="cpu", weights_only=True)
            want_sha = ((man_peek.get("files") or {}).get("tokens.pt") or {}).get("ids_sha256")
            got_sha = ids_sha256(ids)
            if not want_sha or got_sha != want_sha:
                raise InputError(f"{d}: tokens.pt does not match its manifest")
            n_rows, seq_len = int(ids.shape[0]), int(ids.shape[1])
            trec: dict = {
                "kind": "ingest",
                "text_id": man_peek.get("text_id"),
                "ids_sha256": got_sha,
                "rows": n_rows,
                "base_rows": int(man_peek.get("base_rows") or n_rows),
                "seq_len": seq_len,
                "builder": "fitq.text.ingest",
            }
            pack_mode = man_peek.get("pack_mode")
            raw_rl = man_peek.get("row_lengths")
            if pack_mode == "single-doc" or raw_rl is not None:
                rl = _validate_row_lengths(raw_rl, n_rows, seq_len, d)
                trec["pack_mode"] = str(pack_mode or "single-doc")
                trec["row_lengths"] = rl
                trec["active_tokens"] = int(sum(rl))
                if man_peek.get("pad_token_id") is not None:
                    trec["pad_token_id"] = int(man_peek["pad_token_id"])
                vm_rec = (man_peek.get("files") or {}).get("valid_mask.pt")
                vm_path = d / "valid_mask.pt"
                if isinstance(vm_rec, dict) and vm_rec.get("mask_sha256"):
                    if not vm_path.is_file():
                        raise InputError(f"{d}: manifest declares valid_mask.pt but file is missing")
                    vm = torch.load(vm_path, map_location="cpu", weights_only=True)
                    if not (isinstance(vm, torch.Tensor) and vm.ndim == 2 and tuple(vm.shape) == (n_rows, seq_len)):
                        raise InputError(f"{d}: valid_mask.pt shape mismatch (expected {(n_rows, seq_len)})")
                    got_vm_sha = _mask_sha256(vm)
                    if got_vm_sha != vm_rec["mask_sha256"]:
                        raise InputError(f"{d}: valid_mask.pt does not match its manifest")
                    trec["valid_mask_sha256"] = got_vm_sha
            long_rec = (man_peek.get("files") or {}).get("tokens_long.pt")
            if isinstance(long_rec, dict) and long_rec.get("ids_sha256"):
                long_path = d / "tokens_long.pt"
                if not long_path.is_file():
                    raise InputError(f"{d}: manifest declares tokens_long.pt but file is missing")
                long_ids = torch.load(long_path, map_location="cpu", weights_only=True)
                if not (isinstance(long_ids, torch.Tensor) and long_ids.dtype == torch.int64 and long_ids.ndim == 2):
                    raise InputError(f"{d}: tokens_long.pt must be an int64 [rows, seq_len] tensor")
                want_lr, want_ls = int(long_rec.get("rows") or 0), int(long_rec.get("seq_len") or 0)
                if tuple(long_ids.shape) != (want_lr, want_ls) or want_lr < 1 or want_ls < 16:
                    raise InputError(f"{d}: tokens_long.pt shape {tuple(long_ids.shape)} != manifest {(want_lr, want_ls)}")
                got_lsha = ids_sha256(long_ids)
                if got_lsha != long_rec["ids_sha256"]:
                    raise InputError(f"{d}: tokens_long.pt does not match its manifest")
                trec["long_rows"] = want_lr
                trec["long_seq_len"] = want_ls
                trec["long_ids_sha256"] = got_lsha
                if man_peek.get("long_row_lengths") is not None:
                    trec["long_row_lengths"] = _validate_row_lengths(man_peek["long_row_lengths"], want_lr, want_ls, d)
                lvm_rec = (man_peek.get("files") or {}).get("valid_mask_long.pt")
                if isinstance(lvm_rec, dict) and lvm_rec.get("mask_sha256"):
                    lvm_path = d / "valid_mask_long.pt"
                    if not lvm_path.is_file():
                        raise InputError(f"{d}: manifest declares valid_mask_long.pt but file is missing")
                    lvm = torch.load(lvm_path, map_location="cpu", weights_only=True)
                    if not (isinstance(lvm, torch.Tensor) and lvm.ndim == 2 and tuple(lvm.shape) == (want_lr, want_ls)):
                        raise InputError(f"{d}: valid_mask_long.pt shape mismatch (expected {(want_lr, want_ls)})")
                    got_lvm_sha = _mask_sha256(lvm)
                    if got_lvm_sha != lvm_rec["mask_sha256"]:
                        raise InputError(f"{d}: valid_mask_long.pt does not match its manifest")
                    trec["long_valid_mask_sha256"] = got_lvm_sha
            return ids.contiguous(), trec
    man = _verify_sampletext_dir(d, str(model_dir))
    openings_rule(d, man)
    ids = torch.load(d / "tokens.pt", map_location="cpu")
    if ids_sha256(ids) != man["files"]["tokens.pt"]["ids_sha256"]:
        raise InputError(f"{d}: tokens.pt does not match its manifest")
    trec = {"kind": "sampletext", "text_id": man["text_id"], "recipe": man.get("recipe"),
            "ids_sha256": man["files"]["tokens.pt"]["ids_sha256"], "rows": int(ids.shape[0]),
            "seq_len": int(ids.shape[1]), "builder": man.get("builder")}
    if man.get("base_rows") is not None and int(man["base_rows"]) < int(ids.shape[0]):
        trec["base_rows"] = int(man["base_rows"])
    return ids.contiguous(), trec


def load_valid_mask(
    text_dir: str | Path | None,
    ids: torch.Tensor,
    text_rec: dict | None = None,
) -> torch.Tensor | None:
    """Return ``bool[rows, seq_len]`` valid-token mask for right-padded ``single-doc`` texts, else ``None``.

    Loads and verifies ``valid_mask.pt`` when present alongside ``tokens.pt``, or derives
    ``arange(seq_len) < row_lengths[:, None]`` from ``text_rec['row_lengths']`` / ``manifest.json``.
    """
    n_rows, seq_len = int(ids.shape[0]), int(ids.shape[1])
    if text_dir is not None:
        d = Path(text_dir)
        mp = d / "manifest.json"
        man: dict | None = None
        if mp.is_file():
            try:
                loaded_man = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(loaded_man, dict):
                    man = loaded_man
            except (OSError, json.JSONDecodeError) as e:
                raise InputError(f"{d}: failed reading manifest.json: {e}") from None
        vm_rec = ((man.get("files") or {}).get("valid_mask.pt") if isinstance(man, dict) else None)
        declared_sha = vm_rec.get("mask_sha256") if isinstance(vm_rec, dict) else None
        vm_path = d / "valid_mask.pt"
        if declared_sha and not vm_path.is_file():
            raise InputError(f"{d}: manifest declares valid_mask.pt (sha256={declared_sha[:12]}...) but file is missing")
        if vm_path.is_file():
            vm_full = torch.load(vm_path, map_location="cpu", weights_only=True)
            if not (isinstance(vm_full, torch.Tensor) and vm_full.ndim == 2 and int(vm_full.shape[0]) >= n_rows and int(vm_full.shape[1]) >= seq_len):
                raise InputError(f"{d}: valid_mask.pt shape mismatch for ids {(n_rows, seq_len)}")
            vm_full = vm_full.to(torch.bool).contiguous()
            want_sha = declared_sha or (text_rec or {}).get("valid_mask_sha256")
            if want_sha and _mask_sha256(vm_full) != want_sha:
                raise InputError(f"{d}: valid_mask.pt SHA-256 mismatch")
            return vm_full[:n_rows, :seq_len].contiguous()
        if text_rec is None and isinstance(man, dict) and man.get("row_lengths") is not None:
            rl = _validate_row_lengths(man["row_lengths"][:n_rows], n_rows, seq_len, d)
            rl_t = torch.tensor(rl, dtype=torch.int64).unsqueeze(1)
            return (torch.arange(seq_len, dtype=torch.int64).unsqueeze(0) < rl_t).contiguous()
    if isinstance(text_rec, dict) and text_rec.get("row_lengths") is not None:
        raw_rl = text_rec["row_lengths"]
        if not isinstance(raw_rl, list) or len(raw_rl) < n_rows:
            raise InputError(f"text_rec row_lengths has length {len(raw_rl) if isinstance(raw_rl, list) else 'invalid'}, expected >= {n_rows}")
        rl = _validate_row_lengths(raw_rl[:n_rows], n_rows, seq_len, Path(text_dir or "."))
        rl_t = torch.tensor(rl, dtype=torch.int64).unsqueeze(1)
        return (torch.arange(seq_len, dtype=torch.int64).unsqueeze(0) < rl_t).contiguous()
    return None


def load_long_text(
    text_dir: str | Path | None,
    text_rec: dict | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Load optional long-context calibration tokens ``(ids [N_long, S_long], valid_mask | None)``.

    Verifies SHA-256 digests against ``text_rec`` (refusing any missing or corrupted file). Returns ``(None, None)``
    when the calibration directory has no long-context pass.
    """
    if text_dir is None or not isinstance(text_rec, dict) or not text_rec.get("long_ids_sha256"):
        return None, None
    d = Path(text_dir)
    lp = d / "tokens_long.pt"
    if not lp.is_file():
        raise InputError(f"{d}: text record declares tokens_long.pt but file is missing")
    long_ids = torch.load(lp, map_location="cpu", weights_only=True)
    if not (isinstance(long_ids, torch.Tensor) and long_ids.dtype == torch.int64 and long_ids.ndim == 2):
        raise InputError(f"{d}: tokens_long.pt must be an int64 [rows, seq_len] tensor")
    want_r, want_s = int(text_rec.get("long_rows") or 0), int(text_rec.get("long_seq_len") or 0)
    if tuple(long_ids.shape) != (want_r, want_s):
        raise InputError(f"{d}: tokens_long.pt shape {tuple(long_ids.shape)} != expected {(want_r, want_s)}")
    if ids_sha256(long_ids) != text_rec["long_ids_sha256"]:
        raise InputError(f"{d}: tokens_long.pt SHA-256 mismatch")
    long_vm: torch.Tensor | None = None
    lvm_path = d / "valid_mask_long.pt"
    want_vm_sha = text_rec.get("long_valid_mask_sha256")
    if want_vm_sha or lvm_path.is_file():
        if not lvm_path.is_file():
            raise InputError(f"{d}: text record declares valid_mask_long.pt but file is missing")
        lvm = torch.load(lvm_path, map_location="cpu", weights_only=True)
        if not (isinstance(lvm, torch.Tensor) and lvm.ndim == 2 and tuple(lvm.shape) == (want_r, want_s)):
            raise InputError(f"{d}: valid_mask_long.pt shape mismatch for ids {(want_r, want_s)}")
        lvm = lvm.to(torch.bool).contiguous()
        if want_vm_sha and _mask_sha256(lvm) != want_vm_sha:
            raise InputError(f"{d}: valid_mask_long.pt SHA-256 mismatch")
        if not bool(lvm.all().item()):
            long_vm = lvm
    elif text_rec.get("long_row_lengths") is not None:
        rl = _validate_row_lengths(text_rec["long_row_lengths"], want_r, want_s, d)
        rl_t = torch.tensor(rl, dtype=torch.int64).unsqueeze(1)
        lvm = (torch.arange(want_s, dtype=torch.int64).unsqueeze(0) < rl_t).contiguous()
        if not bool(lvm.all().item()):
            long_vm = lvm
    return long_ids.contiguous(), long_vm


def load_coverage(cov: str | None, text: dict, ids_all: torch.Tensor, calib_n: int, model_dir: str) -> tuple[torch.Tensor, dict]:
    """(pool ids [P, S], record). 'auto': scan extra rows beyond calib_n from the calibration text (D2)."""
    if cov is None:
        raise InputError("MoE model: give --coverage DIR | auto | none")
    if cov == "none":
        return ids_all[:0], {"kind": "none"}
    if cov == "auto":
        pool = ids_all[calib_n:].contiguous()
        return pool, {"kind": "auto", "rows": int(pool.shape[0]), "ids_sha256": ids_sha256(pool)}
    d = Path(cov)
    man = _verify_sampletext_dir(d, str(model_dir), role="coverage_pool")
    if man.get("main_text_id") is not None and man.get("main_text_id") != text.get("text_id"):
        raise InputError(f"{d}: coverage pool belongs to text {man.get('main_text_id')}, not {text.get('text_id')}")
    pool = torch.load(d / "tokens.pt", map_location="cpu", weights_only=True)
    if not (isinstance(pool, torch.Tensor) and pool.dtype == torch.int64 and pool.dim() == 2):
        raise InputError(f"{d}: coverage tokens.pt must be a 2D int64 tensor")
    if ids_sha256(pool) != man["files"]["tokens.pt"]["ids_sha256"]:
        raise InputError(f"{d}: tokens.pt does not match its manifest")
    if pool.shape[0] and pool.shape[1] != ids_all.shape[1]:
        raise InputError(f"{d}: the coverage pool's rows are {tuple(pool.shape)[1:]} tokens, the base text's rows are "
                         f"{ids_all.shape[1]}: the pool streams through the same layers as the base rows, so both need "
                         f"ONE row length (long-row texts: build the pool at the same length)")
    return pool.contiguous(), {"kind": "sampletext", "text_id": man.get("text_id"),
                               "ids_sha256": man["files"]["tokens.pt"]["ids_sha256"], "rows": int(pool.shape[0])}


class HoutSource:
    """Per-layer output statistics: {'dense': {linear name: [out, out]}, 'experts': {...} | None}."""

    _MAX_RAW_CACHE_BYTES = 4 << 30
    is_safetensors: bool = False

    def __init__(self, root: Path, legacy: bool, expect: dict | None = None, experts_optional: bool = False):
        self.root, self.legacy = Path(root), legacy
        self.read: dict[str, str] = {}
        self.manifest = None
        self.is_safetensors: bool = False
        self._cached_layer: tuple[int, dict] | None = None
        self._cached_unpacked: tuple[int, dict] | None = None
        self._pf_pool: ThreadPoolExecutor | None = None
        self._pf_fut: tuple[int, bool, Future] | None = None
        if not self.root.is_dir():
            raise InputError(f"output statistics directory {self.root} does not exist")
        if not legacy:
            if (self.root / "meta" / "recipe.json").is_file() and not (self.root / "manifest.json").is_file():
                from fitq.stats_repo import StatsRepoError, verify_stats_repo

                try:
                    sres = verify_stats_repo(self.root, require_hout=True, verify_prepared=False)
                except StatsRepoError as exc:
                    raise InputError(str(exc)) from None
                self.root = Path(sres["hout_dir"])
            mp = self.root / "manifest.json"
            if not mp.exists():
                raise InputError(f"{self.root}: no manifest.json (not an fitq.convert.hout directory)")
            self.manifest = json.loads(mp.read_text())
            self.is_safetensors = bool(
                isinstance(self.manifest, dict) and self.manifest.get("format") == "fitq-hout-safetensors/1"
            )
            if expect is not None:
                estimator = self.manifest.get("estimator")
                is_fh = estimator == "fisher_hutchinson"
                fh_subset = False
                if is_fh:
                    ht = self.manifest.get("text")
                    wt = expect.get("text")
                    if (isinstance(ht, dict) and isinstance(wt, dict)
                            and isinstance(ht.get("rows"), int) and isinstance(wt.get("rows"), int)
                            and 1 <= ht["rows"] <= wt["rows"]
                            and ht.get("ids_sha256") and ht.get("ids_sha256") == wt.get("ids_sha256")
                            and ht.get("text_id") == wt.get("text_id")):
                        fh_subset = True
                for k, v in expect.items():
                    if k == "labels_k":
                        continue
                    have_v = pathfree(self.manifest.get(k))
                    want_v = pathfree(v)
                    if k == "arith" and experts_optional:
                        ha = dict(have_v) if isinstance(have_v, dict) else {}
                        wa = dict(want_v) if isinstance(want_v, dict) else {}
                        hexp = ha.pop("experts", None)
                        wa.pop("experts", None)
                        if hexp in (None, "off", "loop", "grouped_seq") and ha == wa:
                            continue
                    if is_fh and k == "text" and fh_subset:
                        # Fused fisher_hutchinson H_out is computed on a strict prefix subset of the
                        # exact same calibration corpus (identical text_id + full corpus ids_sha256).
                        continue
                    if is_fh and fh_subset and k in ("kl_mask_sha256", "valid_mask_sha256"):
                        # Prefix-subset mask hashes cover have_rows < want_rows; require matching presence.
                        if (want_v is None and have_v is None) or (
                            isinstance(want_v, str) and bool(want_v)
                            and isinstance(have_v, str) and bool(have_v)
                        ):
                            continue
                    if is_fh and k == "domain_weight_sha256" and have_v is None:
                        # Fused fisher_hutchinson uses session-weighted Fisher without domain_weight_sha256.
                        continue
                    if have_v != want_v:
                        raise InputError(f"{self.root}: output statistics were made for {k}={self.manifest.get(k)!r}, "
                                         f"this conversion needs {v!r}")
                if is_fh:
                    probes = self.manifest.get("probes")
                    if not isinstance(probes, int) or isinstance(probes, bool) or probes < 1:
                        raise InputError(
                            f"{self.root}: fisher_hutchinson output statistics require integer probes >= 1, "
                            f"got {probes!r}"
                        )
                else:
                    have = self.manifest.get("labels_k", 1)
                    if have != 1:
                        raise InputError(f"{self.root}: output statistics were made with {have} label draw(s) per "
                                         f"position, this conversion requires 1-draw Fisher statistics")

    def layer_filename(self, l: int) -> str:
        li = int(l)
        return f"layer-{li:03d}.safetensors" if self.is_safetensors else f"layer{li:03d}.pt"

    def mtp_filename(self) -> str:
        return "mtp.safetensors" if self.is_safetensors else "mtp.pt"

    def has_layer_file(self, l: int) -> bool:
        return (self.root / self.layer_filename(l)).is_file()

    def _manifest_file_sha(self, name: str) -> str | None:
        if self.manifest is None:
            return None
        rec = (self.manifest.get("files") or {}).get(name)
        if isinstance(rec, dict):
            return str(rec["sha256"]) if rec.get("sha256") else None
        return str(rec) if isinstance(rec, str) else None

    def note(self, l: int, *, prior_files_read: dict[str, str] | None = None, allow_pruned: bool = False) -> None:
        """layer l's statistics file recorded as read (sha256 checked against the manifest) without loading it: a
        resumed conversion whose layer l was rounded and written by an earlier job that stopped before its state save
        (fitq.convert.driver quantise_layer skips the layer) records the same files_read as an uninterrupted one.
        When allow_pruned is True (internal hout pruned after L###.pt was committed and state saved), a missing file
        is accepted ONLY if its sha256 is already recorded in prior_files_read and matches the manifest."""
        name = self.layer_filename(l)
        p = self.root / name
        want_sha = self._manifest_file_sha(name)
        if not p.exists():
            if allow_pruned and prior_files_read and name in prior_files_read:
                sha = prior_files_read[name]
                if self.manifest is not None and want_sha != sha:
                    raise InputError(f"{p}: recorded sha256 differs from the manifest")
                self.read[name] = sha
                return
            raise InputError(f"no output statistics for layer {l}: {p} missing")
        sha = file_sha256(p)
        if self.manifest is not None and want_sha != sha:
            raise InputError(f"{p}: sha256 differs from the manifest")
        self.read[p.name] = sha

    def verify_available(
        self,
        required_layers,
        *,
        assembled_layers: set[int] | frozenset[int] = frozenset(),
        prior_files_read: dict[str, str] | None = None,
        allow_pruned_assembled: bool = False,
        need_mtp: bool = False,
        mtp_assembled: bool = False,
    ) -> None:
        """Verify that every not-yet-assembled layer (and MTP if needed) has its output-statistics file on disk.

        Missing files are tolerated ONLY for already-assembled layers (or MTP) when ``allow_pruned_assembled`` is True
        and the file's SHA-256 is already recorded in ``prior_files_read`` (matching ``manifest['files']`` when
        present). Any missing file for a not-yet-assembled layer raises ``InputError`` immediately.
        """
        prior = prior_files_read or {}
        for l in required_layers:
            li = int(l)
            name = self.layer_filename(li)
            p = self.root / name
            if p.is_file():
                continue
            if li in assembled_layers and allow_pruned_assembled and name in prior:
                if self.manifest is not None and self._manifest_file_sha(name) != prior[name]:
                    raise InputError(f"{p}: recorded sha256 differs from the manifest")
                continue
            raise InputError(f"no output statistics for layer {li}: {p} missing (no one-sided fallback)")
        if need_mtp:
            mname = self.mtp_filename()
            p = self.root / mname
            if not p.is_file():
                if mtp_assembled and allow_pruned_assembled and mname in prior:
                    if self.manifest is not None and self._manifest_file_sha(mname) != prior[mname]:
                        raise InputError(f"{p}: recorded sha256 differs from the manifest")
                else:
                    raise InputError(f"no output statistics for the MTP block: {p} missing")

    def _can_cache_raw(self, file_bytes: int) -> bool:
        if file_bytes <= 0 or file_bytes > self._MAX_RAW_CACHE_BYTES:
            return False
        from fitq.convert.runner import available_host_ram_bytes
        avail = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        if avail is None:
            return True
        return int(file_bytes) <= max(0, int(avail) // 8)

    def _load_and_verify_file(self, li: int, *, unpack_dense: bool = False) -> tuple[str, int, dict | None, dict | None]:
        name = self.layer_filename(li)
        p = self.root / name
        if not p.exists():
            raise InputError(f"no output statistics for layer {li}: {p} missing (no one-sided fallback)")
        sha = file_sha256(p)
        if self.manifest is not None and self._manifest_file_sha(name) != sha:
            raise InputError(f"{p}: sha256 differs from the manifest")
        fsize = int(p.stat().st_size)
        if self.is_safetensors:
            from fitq.convert.hout_pack import HoutPackError, load_hout_safetensors_layer

            fmeta = (self.manifest or {}).get("files", {}).get(name)
            if not isinstance(fmeta, dict):
                raise InputError(f"{p}: missing safetensors metadata in manifest")
            try:
                if unpack_dense:
                    unpacked = load_hout_safetensors_layer(
                        p, fmeta, unpack=True, verify=True, verify_file_sha=False,
                    )
                    return sha, fsize, None, unpacked
                raw_d = load_hout_safetensors_layer(
                    p, fmeta, unpack=False, verify=True, verify_file_sha=False,
                )
                return sha, fsize, raw_d, None
            except HoutPackError as exc:
                raise InputError(str(exc)) from None
        d = torch.load(p, map_location="cpu")
        unpacked = None
        if unpack_dense and not self.legacy and isinstance(d, dict):
            from fitq.convert.hout import HOUT_DENSE_TRIU_KEY, unpack_dense_hout, unpack_expert_blocks
            dense = unpack_dense_hout(d.get("dense", {}), d.get(HOUT_DENSE_TRIU_KEY))
            unpacked = {"dense": dense, "experts": unpack_expert_blocks(d.get("experts"))}
        return sha, fsize, d, unpacked

    def prefetch(self, l: int, *, unpack_dense: bool = False) -> bool:
        """RAM-bounded 1-layer-ahead background prefetch (SHA-256 + load + optional triu unpack)."""
        raw_env = os.environ.get("FITQ_HOUT_PREFETCH", "1").strip().lower()
        if self.legacy or raw_env in ("0", "off", "false", "no"):
            return False
        li = int(l)
        if unpack_dense and self._cached_unpacked is not None and self._cached_unpacked[0] == li:
            return True
        if not unpack_dense and self._cached_layer is not None and self._cached_layer[0] == li:
            return True
        if self._pf_fut is not None:
            if self._pf_fut[0] == li and (self._pf_fut[1] or not unpack_dense):
                return True
            self._pf_fut[2].cancel()
            self._pf_fut = None
        p = self.root / self.layer_filename(li)
        if not p.is_file():
            return False
        try:
            fsize = int(p.stat().st_size)
        except OSError:
            return False
        est_need = fsize * (3 if unpack_dense else 1)
        if not self._can_cache_raw(est_need):
            return False
        if self._pf_pool is None:
            self._pf_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hout-prefetch")
        fut = self._pf_pool.submit(self._load_and_verify_file, li, unpack_dense=unpack_dense)
        self._pf_fut = (li, bool(unpack_dense), fut)
        return True

    def _consume_prefetch(self, li: int) -> bool:
        if self._pf_fut is None:
            return False
        pf_l, _pf_unp, fut = self._pf_fut
        self._pf_fut = None
        if pf_l != li:
            fut.cancel()
            return False
        sha, fsize, d, unpacked = fut.result()
        self.read[self.layer_filename(li)] = sha
        self._cached_layer = (li, d) if (not self.legacy and isinstance(d, dict) and self._can_cache_raw(fsize)) else None
        self._cached_unpacked = (li, unpacked) if unpacked is not None else None
        if self._cached_layer is None and unpacked is None:
            # Even if over cache threshold, temporarily stash raw dict for this immediate call
            self._cached_layer = (li, d)
        return True

    def _load_raw_layer(self, l: int) -> dict:
        li = int(l)
        if self._cached_layer is not None and self._cached_layer[0] == li:
            return self._cached_layer[1]
        if self._consume_prefetch(li) and self._cached_layer is not None and self._cached_layer[0] == li:
            return self._cached_layer[1]
        self._cached_layer = None
        self._cached_unpacked = None
        sha, fsize, d, _ = self._load_and_verify_file(li, unpack_dense=False)
        self.read[self.layer_filename(li)] = sha
        if not self.legacy and isinstance(d, dict) and self._can_cache_raw(fsize):
            self._cached_layer = (li, d)
        return d

    def layer_dense_keys(self, l: int) -> set[str]:
        """Verify layer SHA-256 and return available dense linear names without unpacking triu tensors."""
        d = self._load_raw_layer(l)
        if not self.legacy:
            dense = d.get("dense", {})
            return set(dense.keys()) if isinstance(dense, dict) else set()
        if "Rg" in d or "Rd" in d:
            return set()
        return set(d.keys()) if isinstance(d, dict) else set()

    def layer_dense_shapes(self, l: int) -> dict[str, tuple[int, ...]]:
        """Verify layer SHA-256 and return logical ``H_out`` shapes without unpacking triu tensors."""
        d = self._load_raw_layer(l)
        if not self.legacy:
            from fitq.convert.hout import HOUT_DENSE_TRIU_KEY
            dense = d.get("dense", {})
            if not isinstance(dense, dict):
                return {}
            triu = d.get(HOUT_DENSE_TRIU_KEY)
            out: dict[str, tuple[int, ...]] = {}
            for k, t in dense.items():
                if isinstance(triu, dict) and k in triu:
                    dim = int(triu[k])
                    out[k] = (dim, dim)
                elif isinstance(t, torch.Tensor):
                    out[k] = tuple(int(s) for s in t.shape)
            return out
        if "Rg" in d or "Rd" in d:
            return {}
        return {k: tuple(int(s) for s in t.shape) for k, t in d.items() if isinstance(t, torch.Tensor)} if isinstance(d, dict) else {}

    def layer_dense_subset(self, l: int, names) -> dict[str, torch.Tensor]:
        """Load and unpack ONLY the requested dense linear ``H_out`` matrices for layer ``l`` (0-bit exact)."""
        want = set(names)
        if not want:
            return {}
        if self.is_safetensors:
            li = int(l)
            fname = self.layer_filename(li)
            p = self.root / fname
            if not p.exists():
                raise InputError(f"H_out for layer {li} missing: {p}")
            fmeta = (self.manifest or {}).get("files", {}).get(fname)
            if not isinstance(fmeta, dict):
                raise InputError(f"{p}: missing safetensors metadata in manifest")
            from fitq.convert.hout_pack import HoutPackError, load_hout_safetensors_layer

            try:
                sha = file_sha256(p)
                if self._manifest_file_sha(fname) != sha:
                    raise InputError(f"{p}: sha256 differs from the manifest")
                self.read[fname] = sha
                rec = load_hout_safetensors_layer(
                    p, fmeta, unpack=True, dense_subset=want, verify=True, verify_file_sha=False,
                )
            except HoutPackError as exc:
                raise InputError(str(exc)) from None
            return rec["dense"]
        d = self._load_raw_layer(l)
        if not self.legacy:
            from fitq.convert.hout import HOUT_DENSE_TRIU_KEY, unpack_dense_hout
            raw_dense = d.get("dense", {})
            sub_raw = {k: raw_dense[k] for k in want if k in raw_dense}
            triu_all = d.get(HOUT_DENSE_TRIU_KEY)
            triu_sub = ({k: triu_all[k] for k in sub_raw if k in triu_all} if isinstance(triu_all, dict) else None)
            return unpack_dense_hout(sub_raw, triu_sub)
        if "Rg" in d or "Rd" in d:
            return {}
        return {k: d[k] for k in want if k in d}

    def layer(self, l: int, *, packed_dense=False) -> dict:
        li = int(l)
        if self._cached_unpacked is not None and self._cached_unpacked[0] == li and not packed_dense:
            out = self._cached_unpacked[1]
            self._cached_unpacked = None
            return out
        if self._pf_fut is not None and self._pf_fut[0] == li:
            self._consume_prefetch(li)
            if self._cached_unpacked is not None and self._cached_unpacked[0] == li and not packed_dense:
                out = self._cached_unpacked[1]
                self._cached_unpacked = None
                return out
        if self.is_safetensors and not packed_dense and not (self._cached_layer is not None and self._cached_layer[0] == li):
            fname = self.layer_filename(li)
            p = self.root / fname
            if not p.exists():
                raise InputError(f"H_out for layer {li} missing: {p}")
            fmeta = (self.manifest or {}).get("files", {}).get(fname)
            if not isinstance(fmeta, dict):
                raise InputError(f"{p}: missing safetensors metadata in manifest")
            from fitq.convert.hout_pack import HoutPackError, load_hout_safetensors_layer

            try:
                sha = file_sha256(p)
                if self._manifest_file_sha(fname) != sha:
                    raise InputError(f"{p}: sha256 differs from the manifest")
                self.read[fname] = sha
                return load_hout_safetensors_layer(
                    p, fmeta, unpack=True, verify=True, verify_file_sha=False,
                )
            except HoutPackError as exc:
                raise InputError(str(exc)) from None
        d = self._load_raw_layer(li)
        if not self.legacy:
            from fitq.convert.hout import HOUT_DENSE_TRIU_KEY, unpack_dense_hout, unpack_expert_blocks
            if packed_dense:
                return dict(d, experts=unpack_expert_blocks(d.get("experts")))
            dense = unpack_dense_hout(d.get("dense", {}), d.get(HOUT_DENSE_TRIU_KEY))
            return {"dense": dense, "experts": unpack_expert_blocks(d.get("experts"))}
        if "Rg" in d or "Rd" in d:          # MoE rounding hout_moe layout (experts only)
            return {"dense": {}, "experts": d}
        return {"dense": d, "experts": None}   # hout.py layout {linear name: H_out}

    def clear_cache(self) -> None:
        """Drop any cached packed/unpacked layer dict immediately (e.g. before pruning or switching layers)."""
        self._cached_layer = None
        self._cached_unpacked = None

    def fisher_hout_no_mtp(self) -> bool:
        """True when this fused ``fisher_hutchinson`` H_out directory intentionally omits MTP statistics."""
        mname = self.mtp_filename()
        return bool(
            self.manifest
            and self.manifest.get("estimator") == "fisher_hutchinson"
            and (self.manifest.get("labels") or {}).get("mtp") is None
            and mname not in (self.manifest.get("files") or {})
        )

    def mtp(self, *, packed_dense=False) -> dict:
        """Output statistics of the MTP block (<root>/mtp.pt or <root>/mtp.safetensors)."""
        if self.legacy:
            raise InputError("legacy output-statistics directories have no MTP statistics")
        mname = self.mtp_filename()
        p = self.root / mname
        if not p.exists():
            raise InputError(f"no output statistics for the MTP block: {p} missing")
        sha = file_sha256(p)
        if self._manifest_file_sha(mname) != sha:
            raise InputError(f"{p}: sha256 differs from the manifest")
        self.read[p.name] = sha
        if self.is_safetensors:
            fmeta = (self.manifest or {}).get("files", {}).get(mname)
            if not isinstance(fmeta, dict):
                raise InputError(f"{p}: missing safetensors metadata in manifest")
            from fitq.convert.hout_pack import HoutPackError, load_hout_safetensors_layer

            try:
                return load_hout_safetensors_layer(
                    p, fmeta, unpack=not packed_dense, unpack_experts=True, verify=True, verify_file_sha=False,
                )
            except HoutPackError as exc:
                raise InputError(str(exc)) from None
        d = torch.load(p, map_location="cpu")
        from fitq.convert.hout import HOUT_DENSE_TRIU_KEY, unpack_dense_hout, unpack_expert_blocks
        if packed_dense:
            return dict(d, experts=unpack_expert_blocks(d.get("experts")))
        dense = unpack_dense_hout(d.get("dense", {}), d.get(HOUT_DENSE_TRIU_KEY))
        return {"dense": dense, "experts": unpack_expert_blocks(d.get("experts"))}

    def describe(self) -> dict:
        """What the file records about the statistics: the manifest's data identity (no location, no job times)."""
        man = None if self.manifest is None else {k: v for k, v in pathfree(self.manifest).items()
                                                  if k not in ("jobs", "seconds")}
        if isinstance(man, dict) and isinstance(man.get("blocks"), list):
            man["blocks"] = [
                {bk: bv for bk, bv in b.items() if bk not in ("jobs", "seconds")} if isinstance(b, dict) else b
                for b in man["blocks"]
            ]
        return {"legacy": self.legacy, "manifest": man, "files_read": dict(self.read)}

    def close(self) -> None:
        """Release any held state and stop any background prefetch thread."""
        if self._pf_fut is not None:
            self._pf_fut[2].cancel()
            self._pf_fut = None
        if self._pf_pool is not None:
            self._pf_pool.shutdown(wait=True)
            self._pf_pool = None
        self._cached_layer = None
        self._cached_unpacked = None
        self.manifest = None

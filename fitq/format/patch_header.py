# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Lossless header-only FITQ 1.0 patch utility (``fitq patch-header``).

Adds explicit ``meta.names`` (SPEC §4.2.3) to an existing FITQ 1.0 file that relied on the
retired implicit Qwen default, and optionally scrubs legacy internal converter-history keys
(``trunc_reruns``, ``repaired``, ``retabled``, ``coverage_layers``, ``search_swap``), while
keeping every payload byte, ``meta.tensor_sha256``, ``meta.weights_sha256``, and external
drafter binding 100% byte-identical.

Never modifies or overwrites an existing source file: writes atomically to a new ``dst``
file or model folder and verifies the output end-to-end before publishing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

from fitq.format import container as hx

CHUNK_BYTES = 1 << 26  # 64 MiB streaming copy chunks
HISTORY_KEYS = ("trunc_reruns", "repaired", "retabled", "coverage_layers", "search_swap")

_LAYER_PFX_RE = re.compile(r"^(.+?\.)(\d+)\.")
_LAYER_BARE_RE = re.compile(r"^(layers\.)(\d+)\.")
_EXPERT_MOD_RE = re.compile(r"^.+?\.\d+\.(.+?)\.\d+\.(?:gate_up|up|down)$")


class PatchError(ValueError):
    """Hard refusal from lossless header patching or post-patch verification."""


def infer_names(tensors: dict) -> hx.Names:
    """Infer explicit ``meta.names`` from the stored tensor records of a FITQ 1.0 file.

    Refuses with ``PatchError`` if the decoder-layer prefix cannot be determined unambiguously.
    """
    layer_pfxs: set[str] = set()
    expert_mods: set[str] = set()
    emb_name: str | None = None
    head_name: str | None = None

    for name, rec in sorted(tensors.items()):
        role = str(rec.get("role") or "")
        if role == "embedding" and emb_name is None:
            emb_name = name
        elif role == "head" and head_name is None:
            head_name = name
        if rec.get("kind") == "signs" or role in ("mtp", "vision", "drafter", "table_const"):
            continue
        m = _LAYER_PFX_RE.match(name) or _LAYER_BARE_RE.match(name)
        if m:
            pfx = m.group(1)
            if not pfx.startswith("mtp."):
                layer_pfxs.add(pfx)
        me = _EXPERT_MOD_RE.match(name)
        if me and not name.startswith("mtp."):
            expert_mods.add(me.group(1))

    # Drafter-only files (all records have role == "drafter")
    if not layer_pfxs:
        for name, rec in sorted(tensors.items()):
            if rec.get("kind") == "signs":
                continue
            m = _LAYER_PFX_RE.match(name) or _LAYER_BARE_RE.match(name)
            if m:
                layer_pfxs.add(m.group(1))

    if len(layer_pfxs) != 1:
        raise PatchError(
            f"cannot infer unique layer prefix from tensors (found {sorted(layer_pfxs)}); "
            f"pass explicit --layers / --experts / --embedding / --head"
        )
    layers_pfx = next(iter(layer_pfxs))
    base_pfx = layers_pfx[: -len("layers.")] if layers_pfx.endswith("layers.") else ""

    if len(expert_mods) == 1:
        experts_mod = next(iter(expert_mods))
    elif not expert_mods:
        experts_mod = "mlp.experts"
    else:
        raise PatchError(
            f"cannot infer unique experts module (found {sorted(expert_mods)}); pass explicit --experts"
        )

    if emb_name is None:
        for cand in (
            base_pfx + "embed_tokens.weight",
            base_pfx + "embed.weight",
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        ):
            if cand in tensors:
                emb_name = cand
                break
        if emb_name is None:
            emb_name = base_pfx + "embed_tokens.weight"

    if head_name is None:
        for cand in (
            "lm_head.weight",
            base_pfx + "lm_head.weight",
            base_pfx + "unembed.weight",
        ):
            if cand in tensors:
                head_name = cand
                break
        if head_name is None:
            head_name = "lm_head.weight"

    return hx.Names(layers_pfx, experts_mod, emb_name, head_name)


def _sha256_region(path: Path, offset: int) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        f.seek(offset)
        while True:
            buf = f.read(CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
            n += len(buf)
    return h.hexdigest(), n


def patch_header(
    src: Path | str,
    dst: Path | str,
    *,
    names: hx.Names | dict | None = None,
    scrub_history: bool = False,
    unpin_drafter: bool = False,
    write_sha256: bool = False,
    corrupt_payload_byte: int | None = None,
) -> dict:
    """Create a lossless header-patched copy of FITQ 1.0 ``src`` at new path ``dst``.

    Guarantees:
      - ``src`` is opened strictly read-only and never modified.
      - ``dst`` must not already exist.
      - ``weights_sha256`` and every payload byte are verified 100% identical to ``src``.
      - Full ``fitq.verify.verify_target`` runs on the output before atomic publish.
    """
    from fitq import verify as fitq_verify

    src_p = Path(src)
    dst_p = Path(dst)
    if dst_p.exists():
        raise PatchError(f"{dst_p}: destination already exists (refusing to overwrite)")

    is_folder = src_p.is_dir()
    try:
        src_fitq = hx.resolve_weights_path(src_p)
    except hx.HxFormatError as e:
        raise PatchError(str(e)) from None
    if not src_fitq.is_file():
        raise PatchError(f"{src_fitq}: FITQ file not found")

    src_size = src_fitq.stat().st_size
    is_v2_manifest = hx.is_v2_manifest_path(src_fitq)
    try:
        src_H, hdr, src_text = hx.read_header_text(src_fitq)
    except (hx.HxFormatError, ValueError, OSError) as e:
        raise PatchError(f"{src_fitq}: unreadable FITQ header: {e}") from None

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    snap = meta.get("snapshot")
    if is_v2_manifest:
        if snap not in ("2.0-dev", "2.0"):
            raise PatchError(f"{src_fitq}: expected FITQ 2.0 snapshot ('2.0-dev' or '2.0'), got {snap!r}")
    elif snap != "1.0":
        raise PatchError(f"{src_fitq}: expected FITQ 1.0 snapshot '1.0', got {snap!r}")

    # Verify source integrity metadata before patching
    try:
        stored_sig, comp_sig = hx.stored_signature10(src_text)
        if stored_sig != comp_sig:
            raise PatchError(f"{src_fitq}: source header signature mismatch")
        src_weights_sha = hx.header_weights_sha256(hdr, src_text)
        if meta.get("weights_sha256") != src_weights_sha:
            raise PatchError(f"{src_fitq}: source weights_sha256 mismatch")
    except hx.HxFormatError as e:
        raise PatchError(f"{src_fitq}: source header integrity error: {e}") from None

    # Resolve target meta.names
    if names is not None:
        resolved_names = names if isinstance(names, hx.Names) else hx.Names.of(names)
    elif meta.get("names") is not None:
        resolved_names = hx.Names.of(meta["names"])
    else:
        resolved_names = infer_names(tensors)

    # Build clean 1.0 meta without altering tensor_sha256 or tensors
    new_meta = {k: v for k, v in meta.items() if k not in ("signature", "weights_sha256")}
    new_meta["names"] = resolved_names.as_dict()
    scrubbed: list[str] = []
    if scrub_history:
        for hk in HISTORY_KEYS:
            if hk in new_meta:
                del new_meta[hk]
                scrubbed.append(hk)
    unpinned_drafter = False
    if unpin_drafter:
        dmeta = new_meta.get("drafter")
        if not isinstance(dmeta, dict) or not isinstance(dmeta.get("target"), dict):
            raise PatchError(f"{src_fitq}: --unpin-drafter requires a drafter file with meta.drafter.target")
        dtgt = dict(dmeta["target"])
        mtype = dtgt.get("model_type")
        csha = dtgt.get("config_sha256")
        if not isinstance(mtype, str) or not mtype or not isinstance(csha, str) or not hx._HEX64_RE.match(csha):
            raise PatchError(
                f"{src_fitq}: cannot unpin drafter without valid meta.drafter.target.model_type and config_sha256"
            )
        if "weights_sha256" in dtgt:
            del dtgt["weights_sha256"]
            unpinned_drafter = True
        new_meta["drafter"] = dict(dmeta, target=dtgt)

    hdr_ver = int(hdr.get("version", hx.FORMAT_VERSION))
    new_text = hx.header10_text(new_meta, tensors, version=hdr_ver)
    new_hdr = json.loads(new_text.decode("ascii"))
    out_weights_sha = hx.header_weights_sha256(new_hdr, new_text)
    if out_weights_sha != src_weights_sha:
        raise PatchError(
            f"internal error: weights_sha256 changed during header patch "
            f"({src_weights_sha[:16]} -> {out_weights_sha[:16]})"
        )
    if is_v2_manifest:
        src_folder = src_fitq.parent
        if dst_p.name == hx.MANIFEST_NAME:
            dst_folder = dst_p.parent
            if dst_folder.resolve() == src_folder.resolve():
                raise PatchError(f"{dst_p}: destination folder must differ from source folder")
            created_folder = not dst_folder.exists()
            dst_folder.mkdir(parents=True, exist_ok=True)
            out_manifest = dst_p
        else:
            if dst_p.suffix == hx.FILE_EXT:
                raise PatchError(
                    f"{dst_p}: FITQ 2.0 destination must be a model folder or {hx.MANIFEST_NAME}, not {hx.FILE_EXT}"
                )
            dst_folder = dst_p
            created_folder = True
            dst_folder.mkdir(parents=True)
            out_manifest = dst_folder / hx.MANIFEST_NAME
        tmp_manifest = dst_folder / (out_manifest.name + ".partial")
        shards_meta = meta.get("shards") or []
        shard_hash = hashlib.sha256()
        total_payload_bytes = 0
        copied_files: list[Path] = []
        try:
            for child in sorted(src_folder.iterdir()):
                if (
                    child.name == hx.MANIFEST_NAME
                    or child.name == hx.MANIFEST_NAME + ".sha256"
                    or child.name.endswith(".partial")
                ):
                    continue
                if child.is_file():
                    dst_child = dst_folder / child.name
                    if dst_child.exists():
                        raise PatchError(f"{dst_child}: destination sibling file already exists (refusing to overwrite)")
                    shutil.copyfile(child, dst_child)
                    copied_files.append(dst_child)
            for si, sm in enumerate(shards_meta):
                sp_dst = dst_folder / sm["file"]
                if corrupt_payload_byte is not None and si == 0:
                    with open(sp_dst, "r+b") as fp:
                        c_pos = int(sm.get("data_offset", 0)) + int(corrupt_payload_byte)
                        fp.seek(c_pos)
                        b0 = fp.read(1)
                        if not b0:
                            raise PatchError(f"corrupt_payload_byte {corrupt_payload_byte} out of range")
                        fp.seek(c_pos)
                        fp.write(bytes([b0[0] ^ 0xFF]))
                        fp.flush()
                s_sha, s_nb = _sha256_region(sp_dst, 0)
                shard_hash.update(s_sha.encode("ascii"))
                total_payload_bytes += s_nb
            with open(tmp_manifest, "wb") as fo:
                fo.write(new_text)
                fo.flush()
                os.fsync(fo.fileno())
            os.replace(tmp_manifest, out_manifest)
            try:
                receipt = fitq_verify.verify_target(
                    dst_folder if is_folder else out_manifest,
                    write_sha256=write_sha256,
                    check_payloads=True,
                    require_folder_files=is_folder,
                )
            except fitq_verify.VerifyError as e:
                raise PatchError(f"post-patch verification failed: {e}") from None
            if receipt["weights_sha256"] != src_weights_sha:
                raise PatchError(
                    f"post-patch weights_sha256 mismatch: {receipt['weights_sha256']} != {src_weights_sha}"
                )
            return {
                "ok": True,
                "src": str(src_fitq),
                "dst": str(out_manifest),
                "weights_sha256": out_weights_sha,
                "weights_sha256_unchanged": out_weights_sha == src_weights_sha,
                "payload_sha256": shard_hash.hexdigest(),
                "payload_bytes": total_payload_bytes,
                "header_bytes_before": src_H,
                "header_bytes_after": len(new_text),
                "names": resolved_names.as_dict(),
                "scrubbed_keys": scrubbed,
                "unpinned_drafter": unpinned_drafter,
                "tensors_verified": receipt["tensors_total"],
            }
        except BaseException:
            tmp_manifest.unlink(missing_ok=True)
            if created_folder:
                if dst_folder.exists():
                    shutil.rmtree(dst_folder, ignore_errors=True)
            else:
                out_manifest.unlink(missing_ok=True)
                for cf in copied_files:
                    cf.unlink(missing_ok=True)
            raise

    new_H = hx._padded_header_len(len(new_text))

    if is_folder:
        dst_p.mkdir(parents=True)
        out_fitq = dst_p / src_fitq.name
        # Copy all non-fitq sibling files (config.json, tokenizer*, fitq_stats.json, LICENSE, etc.)
        for child in sorted(src_p.iterdir()):
            if (
                child.name.endswith(hx.FILE_EXT)
                or child.name.endswith(hx.FILE_EXT + ".sha256")
                or child.name.endswith(".partial")
            ):
                continue
            if child.is_file():
                shutil.copyfile(child, dst_p / child.name)
    else:
        if dst_p.suffix != hx.FILE_EXT:
            raise PatchError(f"{dst_p}: output file must end with {hx.FILE_EXT}")
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        out_fitq = dst_p

    tmp_fitq = out_fitq.with_name(out_fitq.name + ".partial")
    src_base = hx.PREFIX_BYTES + src_H
    out_base = hx.PREFIX_BYTES + new_H
    src_payload_hash = hashlib.sha256()
    copied = 0
    try:
        with open(src_fitq, "rb") as fi, open(tmp_fitq, "wb") as fo:
            fo.write(hx.FORMAT_MAGIC + hdr_ver.to_bytes(4, "little") + new_H.to_bytes(8, "little"))
            fo.write(new_text + b" " * (new_H - len(new_text)))
            fi.seek(src_base)
            while True:
                buf = fi.read(CHUNK_BYTES)
                if not buf:
                    break
                src_payload_hash.update(buf)
                if corrupt_payload_byte is not None and copied <= corrupt_payload_byte < copied + len(buf):
                    ba = bytearray(buf)
                    ba[corrupt_payload_byte - copied] ^= 0xFF
                    buf = bytes(ba)
                fo.write(buf)
                copied += len(buf)
            fo.flush()
            os.fsync(fo.fileno())

        src_payload_sha = src_payload_hash.hexdigest()
        out_payload_sha, out_payload_bytes = _sha256_region(tmp_fitq, out_base)
        if out_payload_bytes != copied or out_payload_sha != src_payload_sha:
            raise PatchError(
                f"payload mismatch after copy: src {src_payload_sha[:16]} ({copied} B) "
                f"!= out {out_payload_sha[:16]} ({out_payload_bytes} B)"
            )

        # Verify patched file thoroughly (all tensor SHA-256s, header signature, weights_sha256, meta.names, scales)
        try:
            receipt = fitq_verify.verify_target(
                tmp_fitq, write_sha256=False, check_payloads=True, require_folder_files=False
            )
        except fitq_verify.VerifyError as e:
            raise PatchError(f"post-patch verification failed: {e}") from None

        if receipt["weights_sha256"] != src_weights_sha:
            raise PatchError(
                f"post-patch weights_sha256 mismatch: {receipt['weights_sha256']} != {src_weights_sha}"
            )

        os.replace(tmp_fitq, out_fitq)

        # If folder mode, also run full folder verification (config, tokenizer, source_files, optional sha256 sidecar)
        if is_folder:
            try:
                receipt = fitq_verify.verify_target(
                    dst_p, write_sha256=write_sha256, check_payloads=False, require_folder_files=True
                )
            except fitq_verify.VerifyError as e:
                raise PatchError(f"post-patch folder verification failed: {e}") from None
        elif write_sha256:
            receipt = fitq_verify.verify_target(
                out_fitq, write_sha256=True, check_payloads=False, require_folder_files=False
            )

        return {
            "ok": True,
            "src": str(src_fitq),
            "dst": str(out_fitq),
            "weights_sha256": out_weights_sha,
            "weights_sha256_unchanged": out_weights_sha == src_weights_sha,
            "payload_sha256": out_payload_sha,
            "payload_bytes": out_payload_bytes,
            "header_bytes_before": src_H,
            "header_bytes_after": new_H,
            "names": resolved_names.as_dict(),
            "scrubbed_keys": scrubbed,
            "unpinned_drafter": unpinned_drafter,
            "tensors_verified": receipt["tensors_total"],
        }
    except BaseException:
        if tmp_fitq.exists():
            try:
                tmp_fitq.unlink()
            except OSError:
                pass
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="fitq patch-header",
        description="Lossless header-only FITQ 1.0 patcher (adds explicit meta.names; preserves weights_sha256).",
    )
    ap.add_argument("src", help="Source FITQ 1.0 file (.fitq) or model folder (read-only)")
    ap.add_argument("dst", help="Destination FITQ 1.0 file (.fitq) or model folder (must not exist)")
    ap.add_argument("--layers", default=None, help="Explicit meta.names.layers (e.g. model.language_model.layers.)")
    ap.add_argument("--experts", default=None, help="Explicit meta.names.experts (e.g. mlp.experts)")
    ap.add_argument("--embedding", default=None, help="Explicit meta.names.embedding")
    ap.add_argument("--head", default=None, help="Explicit meta.names.head")
    ap.add_argument("--scrub-history", action="store_true", help="Also remove legacy internal converter-history keys")
    ap.add_argument(
        "--unpin-drafter",
        action="store_true",
        help="Drop meta.drafter.target.weights_sha256 so a generic drafter pairs by (model_type, config_sha256)",
    )
    ap.add_argument("--write-sha256", action="store_true", help="Write <fitq file>.sha256 sidecar after verification")
    ap.add_argument(
        "--test-corrupt-payload",
        type=int,
        default=None,
        metavar="N",
        help="TEST HOOK: flip payload byte N during copy (MUST fail verification and exit 1)",
    )
    a = ap.parse_args(argv)
    explicit = [a.layers, a.experts, a.embedding, a.head]
    if any(x is not None for x in explicit):
        if not all(x is not None for x in explicit):
            ap.error("pass all four of --layers, --experts, --embedding, --head together (or none to infer)")
        names = hx.Names(a.layers, a.experts, a.embedding, a.head)
    else:
        names = None
    try:
        res = patch_header(
            a.src,
            a.dst,
            names=names,
            scrub_history=a.scrub_history,
            unpin_drafter=a.unpin_drafter,
            write_sha256=a.write_sha256,
            corrupt_payload_byte=a.test_corrupt_payload,
        )
    except PatchError as e:
        print(f"PATCH-HEADER FAIL: {e}", file=sys.stderr)
        return 1
    print(
        f"PATCH-HEADER PASS: {res['src']} -> {res['dst']}\n"
        f"  weights_sha256: {res['weights_sha256']} (unchanged={res['weights_sha256_unchanged']})\n"
        f"  payload:        {res['payload_bytes']:,} B, sha256={res['payload_sha256'][:16]}...\n"
        f"  header:         {res['header_bytes_before']} -> {res['header_bytes_after']} B\n"
        f"  meta.names:     {res['names']}\n"
        f"  scrubbed_keys:  {res['scrubbed_keys']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""``--drafter`` / ``--mtp``: a value is applied or refused at the start, and ``plan`` reports the bytes ``convert`` writes."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from fitq import plan as fq_plan
from fitq import quantize as fq
from fitq.budget.inspect_model import (
    VALID_MTP, AutoMapError, exact_stored_bytes, inspect_model, read_safetensors_headers, resolve_drafter_mode,
)
from fitq.convert import settings
from fitq.convert.ckpt import Checkpoint
from fitq.convert.enc.pmvit import PMCode
from fitq.format.blockfp import block_scale_name
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_llama_dir
from tests.test_deepseek_v41_family import _pack_fp8_e8m0_2d, _pack_mxfp4_i8
from tests.test_multi_output_convert import _base_driver_argv, _cpu_fitq2_encode, _run_driver

STORED_AS_IS = {"keep": "exact", "exact": "exact", "asshipped": "exact", "omit": "omit"}
FORMATS = ("bf16", "fp8_e8m0", "fp8_f32", "mxfp4")


def _model(root, fmt="bf16", *, drafter=True):
    """Tiny dense model and a settings file that stores its ``mtp.*`` drafter exact and has no drafting pass."""
    model = _make_tiny_llama_dir(root / "model")
    doc = json.loads((settings.DIR / "llama.json").read_text(encoding="utf-8"))
    assert doc["architecture"].get("drafting") is None
    doc["roles"].insert(0, {"role": "mtp", "match": r"^mtp\.", "kind": "exact"})
    profile = root / "profile.json"
    profile.write_text(json.dumps(doc), encoding="utf-8")
    if drafter:
        g = torch.Generator().manual_seed(3)
        t = load_file(str(model / "model.safetensors"))
        t["mtp.0.norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        t["mtp.0.hc_attn_scale"] = torch.ones(3)   # a parameter, not the scale of a block-scaled weight
        for name in ("up", "down"):
            w, key = torch.randn(64, 64, generator=g) * 0.05, f"mtp.0.{name}_proj."
            if fmt == "bf16":
                t[key + "weight"] = w.to(torch.bfloat16)
            elif fmt == "fp8_e8m0":
                t[key + "weight"], t[key + "scale"] = _pack_fp8_e8m0_2d(w)
            elif fmt == "fp8_f32":
                t[key + "weight"], t[key + "weight_scale_inv"] = (w * 20).to(torch.float8_e4m3fn), torch.full((2, 2), 0.05)
            else:
                t[key + "weight"], t[key + "scale"] = _pack_mxfp4_i8(w)
        save_file(t, str(model / "model.safetensors"))
    return model, profile


def _convert_argv(model, profile, out, *opts):
    return [str(model), str(out), "--bpw", "4", "--model-settings", str(profile), "--device", "cpu", "--dry-run", *opts]


def _driver_argv(model, calib, out, profile, *opts):
    argv = _base_driver_argv(model, calib, out, out.with_name(out.name + ".work"),
                             extra=["--model-settings", str(profile), *opts])
    argv.remove("--allow-split-groups")   # needs --width-map
    at = argv.index("--coverage")         # MoE only
    return argv[:at] + argv[at + 2:]


def _written(folder):
    """{name: bytes} of the drafter tensors and the sha256 of every shard."""
    sizes, digests = {}, {}
    for f in sorted(folder.glob("*.safetensors")):
        raw = f.read_bytes()
        digests[f.name] = hashlib.sha256(raw).hexdigest()
        n = int.from_bytes(raw[:8], "little")
        for k, v in json.loads(raw[8:8 + n]).items():
            if k.startswith("mtp."):
                sizes[k] = v["data_offsets"][1] - v["data_offsets"][0]
    return sizes, digests


@pytest.mark.parametrize("value", VALID_MTP)
def test_rule_follows_the_drafting_pass(value):
    without, with_pass = (SimpleNamespace(name="toy", drafting=d) for d in (None, {"marker": "mtp.fc.weight"}))
    calibrated = resolve_drafter_mode(value, with_pass, True)
    assert calibrated == {"keep": "fq6", "packed4": "fq4", "plain8": "int8", "asshipped": "exact"}.get(value, value)
    assert resolve_drafter_mode(value, without, False) == calibrated   # no drafter: nothing to refuse
    if value in STORED_AS_IS:
        assert resolve_drafter_mode(value, without, True) == STORED_AS_IS[value]
    else:
        with pytest.raises(AutoMapError, match=r"toy .*--drafter exact \(default\) or --drafter omit"):
            resolve_drafter_mode(value, without, True)
    with pytest.raises(AutoMapError, match="--mtp-code fq5"):
        resolve_drafter_mode("keep", without, True, code="fq5")


@pytest.mark.parametrize("path", sorted(settings.DIR.glob("*.json")), ids=lambda p: p.stem)
def test_every_profile_applies_what_it_accepts(path):
    st = settings.load(path)
    kinds = {r["kind"] for r in st.doc["roles"] if r["role"] in ("mtp", "mtp_experts", "mtp_fc")}
    accepted = set()
    for value in VALID_MTP:
        try:
            resolve_drafter_mode(value, st, True)
            accepted.add(value)
        except AutoMapError:
            pass
    if st.drafting is None:
        assert accepted == set(STORED_AS_IS)
        assert kinds <= {"exact"}, "drafter tensors that must be packed, but no drafting pass"
    else:
        assert accepted == set(VALID_MTP)
        assert "packed" in kinds, "a drafting pass, but every drafter tensor is stored exact"


def test_plan_convert_and_driver_refuse_at_the_start(tmp_path, capsys):
    model, profile = _model(tmp_path)
    calib, out = _make_calib_dir(tmp_path / "calib"), tmp_path / "out"
    for opt, value in (("--drafter", "fq6"), ("--mtp", "plain8"), ("--mtp", "packed4")):
        plan_argv = [str(model), "--model-settings", str(profile), opt, value]
        for target in (["--bpw", "4"], ["--size", "1"], []):
            assert fq_plan.main([*plan_argv, *target]) != 0
            assert "--drafter exact (default) or --drafter omit" in capsys.readouterr().err
        with pytest.raises(fq.QuantizeError, match="no drafting pass"):
            fq.build_plan(fq.parser().parse_args(_convert_argv(model, profile, out, opt, value)))
    with pytest.raises(fq.QuantizeError, match="--mtp-code fq5"):
        fq.build_plan(fq.parser().parse_args(_convert_argv(model, profile, out, "--mtp-code", "fq5")))
    for opts in (["--mtp", "fq6"], ["--mtp=packed4"], ["--mtp-code", "fq5"], ["--mtp-experts", "fq3"]):
        argv = _driver_argv(model, calib, out, profile, *opts)
        with pytest.raises(SystemExit, match="no drafting pass"):
            _run_driver(argv)
        assert not out.exists() and not out.with_name("out.work").exists()


def test_model_without_a_drafter_accepts_every_value(tmp_path):
    model, profile = _model(tmp_path, drafter=False)
    for value, stage_value in (("keep", "fq6"), ("fq6", "fq6"), ("int8", "plain8"), ("exact", "exact")):
        plan = fq.build_plan(fq.parser().parse_args(_convert_argv(model, profile, tmp_path / "out", "--drafter", value)))
        argv = next(s for s in plan["stages"] if s["name"] == "convert")["argv"]
        assert argv[argv.index("--mtp") + 1] == stage_value


@pytest.mark.parametrize("fmt", FORMATS)
def test_plan_bytes_are_the_written_bytes(tmp_path, monkeypatch, fmt):
    monkeypatch.setattr(PMCode, "_encode", _cpu_fitq2_encode)
    model, profile = _model(tmp_path, fmt)
    calib = _make_calib_dir(tmp_path / "calib")
    plan = fq.build_plan(fq.parser().parse_args(_convert_argv(model, profile, tmp_path / "out")))
    argv = next(s for s in plan["stages"] if s["name"] == "convert")["argv"]
    assert plan["mtp"] == "exact" and argv[argv.index("--mtp") + 1] == "keep"

    digests = {}
    for name, opts in {"default": [], "keep": ["--mtp", "keep"], "exact": ["--mtp", "exact"], "omit": ["--mtp", "omit"]}.items():
        _run_driver(_driver_argv(model, calib, tmp_path / name, profile, *opts))
        sizes, digests[name] = _written(tmp_path / name)
        if name == "omit":
            assert not sizes
            continue
        info = inspect_model(model, str(profile))
        assert sum(sizes.values()) == info["mtp_bytes_by_mode"]["exact"]
        headers = read_safetensors_headers(model)
        for k in [k for k in sizes if (block_scale_name(k, headers) if k in headers else None)]:
            sizes[k] += sizes.pop(block_scale_name(k, headers))   # a scale is a record of its own
        assert sizes == {k: exact_stored_bytes(k, headers) for k in sizes}
    assert digests["default"] == digests["keep"] == digests["exact"] != digests["omit"]

    as_shipped = sum(t.numel() * t.element_size() for k, t in load_file(str(model / "model.safetensors")).items()
                     if k.startswith("mtp."))
    assert info["mtp_bytes_by_mode"]["exact"] == as_shipped
    assert info["exact_growth_bytes"]["mtp"] == info["mtp_bytes_by_mode"]["exact"] - as_shipped
    with Checkpoint(model) as ck:
        assert bool(ck.blocks) == (fmt != "bf16")

    opts = fq_plan.parse_targeting_options(fq_plan.parser().parse_args(
        [str(model), "--bpw", "4", "--model-settings", str(profile)]))
    plan = fq_plan.compute_plan(model, opts)
    plan["summary"]["mtp_disk_gb"] = 1.5   # the toy drafter rounds to 0.00 GB
    assert "1.50 GB drafter (exact)" in fq_plan.format_plan_table(plan)

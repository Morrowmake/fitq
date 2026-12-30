# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""``--device mps``: conversion maths runs on the CPU (MPS has no float64), the trellis encoder on Metal."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from fitq.convert.enc import pmvit
from fitq.convert.enc.metal import is_mps_available
from fitq.format.codes import CODES_20, CodeChoice

needs_metal = pytest.mark.skipif(
    torch.cuda.is_available() or not is_mps_available(), reason="Apple Silicon MPS host without CUDA required")


@pytest.fixture(autouse=True)
def _restore_opt_in(monkeypatch):
    monkeypatch.setattr(pmvit, "_cpu_tiles_on_metal", False)


def _start_driver(device: str) -> None:
    """Run the driver's entry point up to its first option check."""
    from fitq.convert import driver
    with pytest.raises(SystemExit, match="mutually exclusive"):
        driver.main(["--model", "m", "--text", "t", "--bits", "4", "--out", "o", "--device", device,
                     "--low-disk-noresume", "--keep-work"])


def _stage_device(stage: str, device: str, monkeypatch) -> str:
    """The device that ``stage`` works on when started with ``--device device``."""
    if stage in ("fisher_sens", "looped_hybrid_sens"):
        import importlib
        mod = importlib.import_module(f"fitq.budget.{stage}")
        return mod.parser().parse_args(["--out", "o", "--device", device]).device
    # hout and hout_run build their parsers inside main(): stop right after parsing.
    from fitq.convert import hout, hout_run
    seen = {}

    class _Parsed(Exception):
        pass

    real = hout.argparse.ArgumentParser.parse_args

    def parse(self, args=None, namespace=None):
        seen["device"] = real(self, args, namespace).device
        raise _Parsed

    monkeypatch.setattr(hout.argparse.ArgumentParser, "parse_args", parse)
    argv = ["--model", "m", "--out", "o", "--device", device]
    with pytest.raises(_Parsed):
        if stage == "hout":
            hout.main([*argv, "--text", "t"])
        else:
            monkeypatch.setattr(sys, "argv", ["hout_run", *argv, "--ids", "i", "--text-json", "j", "--work", "w", "--seed", "0"])
            hout_run.main()
    return seen["device"]


@pytest.mark.parametrize("stage", ["fisher_sens", "looped_hybrid_sens", "hout", "hout_run"])
@pytest.mark.parametrize("device", ["mps", "MPS:0"])
def test_stages_run_mps_maths_on_cpu_and_say_so(stage, device, monkeypatch, capsys):
    monkeypatch.setattr(pmvit, "_use_metal_backend", lambda dev=None: True)
    assert _stage_device(stage, device, monkeypatch) == "cpu"
    assert "float64" in capsys.readouterr().err
    assert not pmvit._cpu_tiles_on_metal


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1"])
def test_other_devices_are_unchanged_and_silent(device, capsys):
    from fitq.convert.runner import driver_device
    assert driver_device(device) == device
    assert capsys.readouterr().err == ""


def test_only_device_mps_opts_the_driver_in(monkeypatch, capsys):
    from fitq.convert import driver
    from fitq.convert.runner import driver_device as _real_driver_device

    monkeypatch.setattr(pmvit, "_use_metal_backend", lambda dev=None: True)
    seen_opt_in: list[bool] = []

    def _spy_driver_device(dev: str) -> str:
        out = _real_driver_device(dev)
        seen_opt_in.append(bool(pmvit._cpu_tiles_on_metal))
        return out

    monkeypatch.setattr(driver, "driver_device", _spy_driver_device)
    _start_driver("MPS")
    assert seen_opt_in == [True]
    assert not pmvit._cpu_tiles_on_metal   # driver.main() always resets global opt-in on exit
    assert "float64" in capsys.readouterr().err
    _start_driver("cpu")
    assert seen_opt_in == [True, False]
    assert not pmvit._cpu_tiles_on_metal


def test_mps_device_fails_fast_without_metal_backend(monkeypatch):
    from fitq.convert.runner import driver_device, maths_device

    monkeypatch.setattr(pmvit, "_use_metal_backend", lambda dev=None: False)
    for bad in ("mps", "MPS", "MPS:0"):
        with pytest.raises(RuntimeError, match="Metal"):
            maths_device(bad)
        with pytest.raises(RuntimeError, match="Metal"):
            driver_device(bad)
        assert not pmvit._cpu_tiles_on_metal


@pytest.mark.parametrize("opted_in, metal", [(False, True), (False, False), (True, False)])
def test_cpu_tiles_are_refused_without_opt_in_or_metal(opted_in, metal, monkeypatch):
    monkeypatch.setattr(pmvit, "_cpu_tiles_on_metal", opted_in)
    monkeypatch.setattr(pmvit, "_use_metal_backend", lambda dev=None: metal)
    pm = CodeChoice("fq4").pm
    with pytest.raises(RuntimeError, match="requires a CUDA, ROCm, or Apple Silicon MPS device"):
        pm.encode(torch.zeros(1, 256 // pm.V, pm.V))


@needs_metal
@pytest.mark.parametrize("name", CODES_20)
def test_cpu_tiles_encode_bit_identically_to_mps_tiles(name, monkeypatch):
    monkeypatch.setattr(pmvit, "_cpu_tiles_on_metal", True)
    pm = CodeChoice(name).pm
    x = torch.randn(8, 256 // pm.V, pm.V, generator=torch.Generator().manual_seed(7))
    states, decoded = pm.encode_and_decode(x)
    want_states, want_decoded = pm.encode_and_decode(x.to("mps"))
    assert states.device.type == decoded.device.type == "cpu"
    assert torch.equal(states, want_states.cpu())
    assert torch.equal(decoded, want_decoded.cpu())
    # Planted fault: other tiles must give other states, so the equality above can fail.
    assert not torch.equal(pm.encode(-x), states)


@needs_metal
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_cpu_tiles_are_refused(bad, monkeypatch):
    monkeypatch.setattr(pmvit, "_cpu_tiles_on_metal", True)
    pm = CodeChoice("fq4").pm
    x = torch.randn(4, 256 // pm.V, pm.V)
    x[2, 5, 0] = bad
    with pytest.raises(pmvit.KernelStatusError):
        pm.encode(x)


def _tiny_model(path, moe: bool) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen3Config,
        Qwen3ForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    chars = ["<unk>", "<s>", "</s>", "<pad>", "\n", *map(chr, range(32, 127))]
    tok = Tokenizer(models.WordLevel({c: i for i, c in enumerate(chars)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
                            pad_token="<pad>").save_pretrained(path)
    kw = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=32, max_position_embeddings=1024, tie_word_embeddings=False)
    torch.manual_seed(0)
    if moe:
        model = Qwen3MoeForCausalLM(Qwen3MoeConfig(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128,
                                                   mlp_only_layers=[], **kw))
    else:
        model = Qwen3ForCausalLM(Qwen3Config(**kw))
    model.config.architectures = [type(model).__name__]
    model.config.save_pretrained(path)
    save_file({k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()},
              path / "model.safetensors", metadata={"format": "pt"})
    return str(path)


@needs_metal
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_fitq_convert_on_mps_end_to_end(moe, tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    calib = tmp_path / "calib.jsonl"
    calib.write_text("".join(f'{{"text": "Row {i}: {"the quick brown fox jumps over it. " * 12}"}}\n' for i in range(64)),
                     encoding="utf-8")
    r = subprocess.run(
        [sys.executable, "-m", "fitq.cli", "convert", _tiny_model(src, moe), str(out), "--bpw", "4", "--device", "mps",
         "--calib", str(calib), "--calib-rows", "4", "--seq-len", "128", "--long-calib-rows", "0"],
        capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"}, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "Verification Receipt — PASS" in r.stdout
    assert "float64" in r.stderr

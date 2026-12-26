# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Sizing mistakes must not trigger a Hub header fetch or full model download."""
from unittest.mock import Mock

import pytest

from fitq import plan, quantize


@pytest.fixture(autouse=True)
def disable_gpu_discovery(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def unexpected_lookup(*args, **kwargs):
    pytest.fail("invalid inputs reached model resolution")


@pytest.mark.parametrize("command,extra", [
    (plan, []),
    (plan, ["--time-probe"]),
    (quantize, ["out", "--device", "cpu", "--dry-run"]),
])
@pytest.mark.parametrize("flags,message", [
    (["--size", "bad"], "--size"),
    (["--size", "14G", "--bpw", "4"], "at most one"),
    (["--bpw", "0.49"], "[0.5, 8.0]"),
    (["--bpw", "8.01"], "[0.5, 8.0]"),
    (["--bpw", "nan"], "--bpw"),
    (["--bpw", "inf"], "--bpw"),
])
def test_invalid_target_before_model_lookup(command, extra, flags, message, monkeypatch, capsys):
    monkeypatch.setattr(command, "resolve_model_dir", unexpected_lookup)
    assert command.main(["org/model", *extra, *flags]) == 2
    assert message in capsys.readouterr().err


def test_missing_conversion_target_before_model_lookup(monkeypatch, capsys):
    monkeypatch.setattr(quantize, "resolve_model_dir", unexpected_lookup)
    assert quantize.main(["org/model", "out", "--device", "cpu"]) == 2
    assert "specify a target bitrate" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--calib", "--sensitivity"])
def test_missing_local_input_before_download(flag, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(quantize, "resolve_model_dir", unexpected_lookup)
    args = ["org/model", "out", "--device", "cpu", "--bpw", "4", flag, str(tmp_path / "missing")]
    assert quantize.main(args) == 2
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize("command,extra,headers_only", [
    (plan, [], True),  # No target requests the bitrate menu.
    (plan, ["--bpw", "0.5"], True),
    (plan, ["--bpw", "8", "--time-probe"], False),
    (quantize, ["out", "--device", "cpu", "--dry-run", "--role-widths", "core=4"], True),
    (quantize, ["out", "--device", "cpu", "--bpw", "4"], False),
])
def test_valid_target_reaches_model_lookup(command, extra, headers_only, monkeypatch):
    lookup = Mock(side_effect=plan.PlanError("offline"))
    monkeypatch.setattr(command, "resolve_model_dir", lookup)
    assert command.main(["org/model", *extra]) == 2
    lookup.assert_called_once()
    assert lookup.call_args.kwargs.get("headers_only", False) is headers_only

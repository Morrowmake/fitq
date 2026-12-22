"""Regression tests for explicit :2x effort resolution across --role-code, --width-map, and ends options."""
from __future__ import annotations

import pytest

from fitq.convert.cli_args import ends_choice, role_code_table
from fitq.convert.widthmap import width_choice
from fitq.format.codes import ASYM_MAX_EFFORT, CodeChoice, resolve_effort


@pytest.mark.parametrize("code", ["fq0p75", "fq2", "fq2p5", "fq3", "fq4", "fq5", "fq6"])
def test_role_code_resolves_explicit_2x_to_fast_kernel_cap(code: str) -> None:
    assert code in ASYM_MAX_EFFORT
    want = resolve_effort(code, "2x", fallback_default=True)
    assert want == "1x"
    tbl = role_code_table([f"experts={code}:2x"])
    assert tbl["experts"] == f"{code}:{want}"


@pytest.mark.parametrize("opt,code", [("head", "fq6"), ("vision", "fq4"), ("mtp", "fq5"), ("embedding", "fq3")])
def test_ends_choice_resolves_explicit_2x(opt: str, code: str) -> None:
    cc = ends_choice(opt, f"{code}:2x")
    assert isinstance(cc, CodeChoice)
    assert cc.name == code
    assert cc.effort == "1x"
    assert cc.keep <= 1024


@pytest.mark.parametrize("code", ["fq0p75", "fq2", "fq2p5", "fq3", "fq4", "fq6"])
def test_width_choice_resolves_explicit_2x(code: str) -> None:
    base = CodeChoice("fq3", "1x")
    cc = width_choice(f"{code}:2x", base, None, "auto")
    assert isinstance(cc, CodeChoice)
    assert cc.name == code
    assert cc.effort == "1x"
    assert cc.keep <= 1024


def test_explicit_2x_unknown_effort_still_fails_loudly() -> None:
    with pytest.raises(SystemExit):
        role_code_table(["experts=fq3:99x"])
    with pytest.raises(SystemExit):
        ends_choice("head", "fq6:99x")
    with pytest.raises(SystemExit):
        ends_choice("head", "bogus:1x")

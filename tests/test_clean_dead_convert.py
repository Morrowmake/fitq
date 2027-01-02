# SPDX-License-Identifier: Apache-2.0
"""--clean-dead through the converter: a tiny gated MoE model with planted dead neurons."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from fitq.convert import clean_dead as cd
from fitq.format.container import MANIFEST_NAME, read as fitq_read
from fitq.verify import verify_target
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _base_driver_argv,
    _make_calib_dir,
    _make_tiny_moe_ling3,
    _run_driver,
    _stub_transformers_version_if_missing,
    cpu_trellis,
)

I = 384   # three 128-neuron blocks per expert
P = "model.layers.1.mlp.experts."


def _plant(model_dir: Path, *, cancel: bool = False) -> dict[int, torch.Tensor]:
    """Expert 0: nothing dead. 1: 200 dead (down columns, gate rows, up rows, with -0.0). 2: 130 dead down
    columns. 3: every neuron dead. Returns the live mask of each expert.

    ``cancel``: expert 2 instead keeps two live neurons with equal gate rows and equal up rows, so that about half
    of the rows of its one kept block cancel to exactly zero in the rotated basis."""
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    g = torch.Generator().manual_seed(5)
    live = {e: torch.ones(I, dtype=torch.bool) for e in range(4)}
    idx = torch.randperm(I, generator=g)[:200]
    t[P + "1.down_proj.weight"][:, idx[:80]] = 0.0
    t[P + "1.down_proj.weight"][::2, idx[:80]] = -0.0
    t[P + "1.gate_proj.weight"][idx[80:140]] = -0.0
    t[P + "1.up_proj.weight"][idx[140:]] = 0.0
    live[1][idx] = False
    idx = torch.randperm(I, generator=g)[:130]
    if cancel:
        keep = torch.tensor([17, 200])
        idx = torch.tensor([j for j in range(I) if j not in keep.tolist()])
        for k in ("gate_proj", "up_proj"):
            t[P + f"2.{k}.weight"][keep[1]] = t[P + f"2.{k}.weight"][keep[0]]
    t[P + "2.down_proj.weight"][:, idx] = 0.0
    live[2][idx] = False
    t[P + "3.down_proj.weight"].zero_()
    live[3][:] = False
    save_file(t, str(f))
    return live


def _convert(tmp_path: Path, model_dir: Path, calib_dir: Path, tag: str, extra: list[str], *, device: str = "cpu") -> Path:
    out = tmp_path / f"out_{tag}"
    argv = _base_driver_argv(model_dir, calib_dir, out, tmp_path / f"work_{tag}", device=device, extra=extra)
    _run_driver([x for x in argv if x != "--allow-split-groups"])
    return out


def _file_hashes(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


@pytest.fixture
def tiny(tmp_path: Path):
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True, moe_intermediate_size=I)
    live = _plant(model_dir)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    return model_dir, calib_dir, live


def test_zero_writes_ragged_experts_and_verifies(tmp_path: Path, tiny, cpu_trellis):
    model_dir, calib_dir, live = tiny
    out = _convert(tmp_path, model_dir, calib_dir, "zero", ["--clean-dead", "zero"])
    man = json.loads((out / MANIFEST_NAME).read_text())
    meta = man["meta"]
    assert meta["required_features"] == [cd.FEATURE]
    assert meta[cd.FEATURE] == {"align_blocks": 1, "block": 128, "layers": {"1": {"blocks": [3, 2, 2, 1], "full_blocks": 3}}}
    tens = man["tensors"]
    for e, n in enumerate([3, 2, 2, 1]):
        w = 128 * n
        assert tens[f"{P}{e}.gate_up"]["shape"] == [2 * w, 64]
        assert tens[f"{P}{e}.down"]["shape"] == [64, w]
        assert tens[tens[f"{P}{e}.down"]["sign_in"]]["n"] == w
    verify_target(out, check_payloads=True)


def _swiglu(gu: torch.Tensor, limit: float) -> torch.Tensor:
    g, u = gu.chunk(2, -1)
    gate = torch.nn.functional.silu(g)
    return gate.clamp(max=limit) * u.clamp(-limit, limit) if limit else gate * u


def _expert_out(gu: torch.Tensor, dn: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(_swiglu(torch.nn.functional.linear(x, gu), 0.25), dn)


def _source_expert(model_dir: Path, e: int) -> tuple[torch.Tensor, torch.Tensor]:
    t = load_file(str(model_dir / "model.safetensors"))
    gu = torch.cat((t[P + f"{e}.gate_proj.weight"], t[P + f"{e}.up_proj.weight"])).float()
    return gu, t[P + f"{e}.down_proj.weight"].float()


def test_none_is_the_default_and_changes_no_byte(tmp_path: Path, tiny, cpu_trellis):
    model_dir, calib_dir, _ = tiny
    a = _convert(tmp_path, model_dir, calib_dir, "default", [])
    b = _convert(tmp_path, model_dir, calib_dir, "none", ["--clean-dead", "none"])
    assert _file_hashes(a) == _file_hashes(b)
    meta = json.loads((a / MANIFEST_NAME).read_text())["meta"]
    assert "required_features" not in meta and cd.FEATURE not in meta and "clean_dead" not in meta["recipe"]


def test_zero_keeps_live_neurons_in_order_and_zero_rows_get_the_smallest_normal_scale(tmp_path: Path, tiny, cpu_trellis):
    model_dir, calib_dir, live = tiny
    out_n = _convert(tmp_path, model_dir, calib_dir, "none", [])
    out_z = _convert(tmp_path, model_dir, calib_dir, "zero", ["--clean-dead", "zero"])
    x = torch.randn((256, 64), generator=torch.Generator().manual_seed(3)) * 0.5
    with fitq_read(out_n) as rn, fitq_read(out_z) as rz:
        # An expert without dead neurons is written exactly as without cleaning.
        for k in ("gate_up", "down"):
            assert rz.tensors[f"{P}0.{k}"]["shape"] == rn.tensors[f"{P}0.{k}"]["shape"]
            assert torch.equal(rz.weight(f"{P}0.{k}"), rn.weight(f"{P}0.{k}"))
        for e in (1, 2):
            gu_s, dn_s = _source_expert(model_dir, e)
            order = live[e].nonzero().flatten()
            k = int(order.numel())
            gu_q, dn_q = rz.weight(f"{P}{e}.gate_up"), rz.weight(f"{P}{e}.down")
            w = dn_q.shape[1]
            assert w == 256 and gu_q.shape[0] == 2 * w
            # Kept neurons sit in the first k slots in their original order: each decoded row is closest to its source.
            ref = torch.cat((gu_s[order], gu_s[I + order]))
            got = torch.cat((gu_q[:k], gu_q[w:w + k]))
            assert float((got - ref).norm() / ref.norm()) < 0.2
            assert float((dn_q[:, :k] - dn_s[:, order]).norm() / dn_s[:, order].norm()) < 0.2
            # Free slots hold zero neurons: after quantization they are small, not exactly zero.
            pad = torch.cat((gu_q[k:w], gu_q[w + k:]))
            assert float(pad.abs().max()) < 0.2 * float(got.abs().max())
            # Function against the source expert: cleaning must not be worse than no cleaning.
            y = _expert_out(gu_s, dn_s, x)
            err_z = float((_expert_out(gu_q, dn_q, x) - y).norm() / y.norm())
            err_n = float((_expert_out(rn.weight(f"{P}{e}.gate_up"), rn.weight(f"{P}{e}.down"), x) - y).norm() / y.norm())
            # What the zero neurons of the last block add after quantization (they are exactly inert before it).
            gu_m, dn_m = gu_q.clone(), dn_q.clone()
            gu_m[k:w] = 0
            gu_m[w + k:] = 0
            dn_m[:, k:] = 0
            leak = float((_expert_out(gu_q, dn_q, x) - _expert_out(gu_m, dn_m, x)).norm() / y.norm())
            print(f"expert {e}: kept {k} of {I} in {w}; output error vs source: cleaned {err_z:.4f}, uncleaned {err_n:.4f}; "
                  f"zero-neuron leak {leak:.2e}")
            assert err_z < 1.25 * err_n + 1e-3
            assert leak < 0.05 * err_z
        # The expert without a live neuron keeps one block of zero neurons at the smallest positive normal scale.
        for k_ in ("gate_up", "down"):
            p = rz.packed(f"{P}3.{k_}")
            assert torch.equal(p["s_row"], torch.full_like(p["s_row"], cd.ZERO_ROW_SCALE))
            assert float(rz.weight(f"{P}3.{k_}").abs().max()) < 1e-35
        assert rz.tensors[f"{P}3.down"]["shape"] == [64, 128]
    verify_target(out_z, check_payloads=True)


@pytest.mark.parametrize("also_out", [False, True])
def test_fingerprint_describes_what_the_reader_decodes(tmp_path: Path, cpu_trellis, monkeypatch, also_out: bool):
    """Rows that are exactly zero in the rotated basis (a dead expert, and cancelled rows inside a live block) are
    written with the smallest normal scale; the original-basis copy behind --fingerprint is taken after that change."""
    _check_fingerprint_describes_what_the_reader_decodes(tmp_path, monkeypatch, also_out=also_out, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("also_out", [False, True])
def test_fingerprint_describes_what_the_reader_decodes_cuda(tmp_path: Path, monkeypatch, also_out: bool):
    """Same fingerprint and ZERO_ROW_SCALE check on a real CUDA GPU."""
    _check_fingerprint_describes_what_the_reader_decodes(tmp_path, monkeypatch, also_out=also_out, device="cuda")


def _check_fingerprint_describes_what_the_reader_decodes(tmp_path: Path, monkeypatch, *, also_out: bool, device: str):
    seen: dict[tuple[str, int], list[torch.Tensor]] = {}   # one copy per output, the primary first
    store = cd.store_orig_expert

    def _spy(orig, kind, e, Q):
        store(orig, kind, e, Q)
        seen.setdefault((kind, e), []).append(orig["down_proj" if kind == "down" else "gate_up_proj"][e].clone())

    monkeypatch.setattr(cd, "store_orig_expert", _spy)   # the layer module calls it through the module
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True, moe_intermediate_size=I)
    _plant(model_dir, cancel=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    extra = ["--clean-dead", "zero", "--fingerprint"]
    if also_out:
        extra += ["--also-out", f"{tmp_path / 'out_second'}=fq3"]
    out = _convert(tmp_path, model_dir, calib_dir, "fp", extra, device=device)
    assert (tmp_path / "work_fp" / "fp").is_dir() and len(seen) == 8
    outs = [out] + ([tmp_path / "out_second"] if also_out else [])
    for oi, out_i in enumerate(outs):
        with fitq_read(out_i, device=device) as r:
            s2 = r.packed(f"{P}2.gate_up")["s_row"]
            n_zero = int((s2 == cd.ZERO_ROW_SCALE).sum())
            assert 0 < n_zero < s2.numel(), "expected cancelled rows next to live rows in one block"
            assert r.tensors[f"{P}2.down"]["shape"] == [64, 128]
            ex = r.experts(1)
            for (kind, e), copies in seen.items():
                assert len(copies) == len(outs)
                Q, R = copies[oi], ex["down_proj" if kind == "down" else "gate_up_proj"][e].cpu()
                assert float((Q - R).abs().max()) < 1e-12, (oi, kind, e)
                if e == 2:
                    # Live rows (~1e-1) and ZERO_ROW_SCALE cancelled rows (2^-126) share one 128-row Hadamard block,
                    # so FP64 dgemm accumulation order can differ by ~1e-40 (subnormal vs 0.0) on cancelled slots.
                    live_el = (Q.abs() >= 1e-35) | (R.abs() >= 1e-35)
                    assert torch.equal(
                        Q[live_el].to(torch.bfloat16).view(torch.int16),
                        R[live_el].to(torch.bfloat16).view(torch.int16),
                    ), (oi, kind, e)
                elif e != 1:
                    assert torch.equal(Q.to(torch.bfloat16).view(torch.int16), R.to(torch.bfloat16).view(torch.int16)), (oi, kind, e)
                if e == 3:
                    assert float(Q.abs().max()) < 1e-35
        verify_target(out_i, check_payloads=True)


def test_also_out_cleans_every_output_like_a_single_run(tmp_path: Path, tiny, cpu_trellis):
    from tests.test_multi_output_convert import _assert_checkpoints_0bit_identical

    model_dir, calib_dir, _ = tiny
    solo = _convert(tmp_path, model_dir, calib_dir, "solo", ["--clean-dead", "zero"])
    second = tmp_path / "out_second"
    multi = _convert(tmp_path, model_dir, calib_dir, "multi", ["--clean-dead", "zero", "--also-out", f"{second}=fq3"])
    _assert_checkpoints_0bit_identical(solo, multi)
    for out in (multi, second):
        meta = json.loads((out / MANIFEST_NAME).read_text())["meta"]
        assert meta["required_features"] == [cd.FEATURE]
        assert meta[cd.FEATURE]["layers"] == {"1": {"blocks": [3, 2, 2, 1], "full_blocks": 3}}
        verify_target(out, check_payloads=True)


@pytest.mark.parametrize("extra, said", [
    (["--clean-dead", "empirical"], "needs --clean-dead-shares PATH"),
    (["--clean-dead", "zero", "--clean-dead-epsilon", "0.01"], "--clean-dead-epsilon: only with --clean-dead empirical"),
    (["--clean-dead-shares", "SHARES"], "--clean-dead-shares: only with --clean-dead empirical"),
    (["--clean-dead", "zero", "--clean-dead-weight-limit", "0.2", "--clean-dead-min-tokens", "4"],
     "--clean-dead-weight-limit, --clean-dead-min-tokens: only with --clean-dead empirical"),
    (["--clean-dead", "empirical", "--clean-dead-shares", "SHARES", "--clean-dead-min-tokens", "0"],
     "--clean-dead-min-tokens: token floor 0: an integer of at least 1"),
    (["--clean-dead", "empirical", "--clean-dead-shares", "SHARES", "--clean-dead-weight-limit", "0"],
     "--clean-dead-weight-limit: weight limit 0.0: a finite number above 0"),
    (["--clean-dead", "empirical", "--clean-dead-shares", "SHARES", "--clean-dead-weight-limit", "inf"],
     "--clean-dead-weight-limit: weight limit inf: a finite number above 0"),
    (["--clean-dead", "empirical", "--clean-dead-shares", "SHARES", "--clean-dead-epsilon", "-1"],
     "--clean-dead-epsilon -1.0: a finite number >= 0"),
    (["--clean-dead", "empirical", "--clean-dead-shares", "SHARES"], "--clean-dead-shares: "),
    (["--clean-dead", "empirical", "--clean-dead-shares", "MISSING"], "--clean-dead-shares: "),
])
def test_bad_option_values_stop_the_conversion_before_it_writes(tmp_path: Path, tiny, cpu_trellis, extra, said):
    """``SHARES`` names a file that is no share file (plain text), ``MISSING`` a path without one."""
    model_dir, calib_dir, _ = tiny
    (tmp_path / "shares.safetensors").write_text("not a share file\n")
    paths = {"SHARES": str(tmp_path / "shares.safetensors"), "MISSING": str(tmp_path / "nowhere")}
    with pytest.raises(SystemExit) as stop:
        _convert(tmp_path, model_dir, calib_dir, "bad", [paths.get(x, x) for x in extra])
    assert said in str(stop.value)
    assert not (tmp_path / "out_bad").exists() and not (tmp_path / "work_bad").exists()      # nothing was begun


def test_a_weight_limit_of_off_is_not_an_option_value(tmp_path: Path, tiny, cpu_trellis, capsys):
    model_dir, calib_dir, _ = tiny
    with pytest.raises(SystemExit) as stop:
        _convert(tmp_path, model_dir, calib_dir, "off", ["--clean-dead", "empirical", "--clean-dead-weight-limit", "off"])
    assert stop.value.code == 2 and "--clean-dead-weight-limit: invalid float value: 'off'" in capsys.readouterr().err


def test_twosided_routed_experts_refused_with_clean_dead_zero(tmp_path: Path, tiny, cpu_trellis):
    model_dir, calib_dir, _ = tiny
    with pytest.raises(SystemExit) as stop:
        _convert(tmp_path, model_dir, calib_dir, "bad", ["--clean-dead", "zero", "--moe-experts", "twosided"])
    assert "--clean-dead needs --moe-experts onesided" in str(stop.value)
    assert not (tmp_path / "out_bad").exists()

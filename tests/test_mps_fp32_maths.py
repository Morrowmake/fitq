# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Off CUDA (``--device cpu`` / ``mps``) the conversion maths uses fp32; CUDA and ROCm keep bf16."""
from __future__ import annotations

import json
import sys

import pytest
import torch

from fitq.convert import runner
from fitq.convert.enc import pmvit
from tests.test_hout_shared_reduce import _make_packed_text_dir
from tests.test_mps_convert import _tiny_model


@pytest.fixture(autouse=True)
def _restore_process_flags(monkeypatch):
    monkeypatch.setattr(pmvit, "_cpu_tiles_on_metal", False)
    monkeypatch.setattr(pmvit, "_use_metal_backend", lambda dev=None: True)   # nothing here encodes
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("fp32")
    (root / "model").mkdir()
    model = _tiny_model(root / "model", moe=False)
    ids = torch.randint(5, 100, (2, 32), generator=torch.Generator().manual_seed(3))
    text, meta = _make_packed_text_dir(root, root / "model", ids)
    torch.save(ids, root / "ids.pt")
    (root / "text.json").write_text(json.dumps(meta), encoding="utf-8")
    return root, model, str(text)


def _stage_argv(stage: str, inputs, out, device: str) -> list[str]:
    root, model, text = inputs
    argv = ["--model", model, "--out", str(out / "out"), "--work", str(out / "work"), "--device", device, "--threads", "2"]
    if stage == "hout":
        return [*argv, "--text", text]
    if stage == "hout_run":
        return [*argv, "--ids", str(root / "ids.pt"), "--text-json", str(root / "text.json"), "--seed", "0"]
    return [*argv, "--text", text, "--bits", "4"]


def _run_stage(stage: str, argv: list[str], monkeypatch) -> None:
    import importlib
    mod = importlib.import_module(f"fitq.convert.{stage}")
    if stage == "hout_run":
        monkeypatch.setattr(sys, "argv", ["hout_run", *argv])
        mod.main()
    else:
        mod.main(argv)


class _Stop(Exception):
    pass


@pytest.mark.parametrize("device, want", [
    ("cpu", torch.float32), (torch.device("cpu"), torch.float32),
    ("cuda", torch.bfloat16), ("cuda:1", torch.bfloat16), (torch.device("cuda", 0), torch.bfloat16)])
def test_dtype_depends_only_on_the_maths_device(device, want):
    assert runner.maths_dtype(device) == want


@pytest.mark.parametrize("device", ["mps", "cpu"])
@pytest.mark.parametrize("stage", ["hout", "hout_run", "driver"])
def test_stages_off_cuda_load_the_model_in_fp32(stage, device, inputs, tmp_path, monkeypatch):
    from fitq.convert import families
    seen = {}
    real = families.load_arch

    def load(*args, **kwargs):
        seen["dtype"] = real(*args, **kwargs).dtype
        raise _Stop

    monkeypatch.setattr(families, "load_arch", load)
    with pytest.raises(_Stop):
        _run_stage(stage, _stage_argv(stage, inputs, tmp_path, device), monkeypatch)
    assert seen["dtype"] == torch.float32


@pytest.mark.parametrize("stage", ["hout", "hout_run", "driver"])
def test_stages_on_cuda_still_ask_for_bf16(stage, inputs, tmp_path, monkeypatch):
    from fitq.convert import families
    seen = {}

    def load(path, device, dtype=None, **_kwargs):
        seen.update(device=device, dtype=dtype)
        raise _Stop

    monkeypatch.setattr(families, "load_arch", load)
    with pytest.raises(_Stop):
        _run_stage(stage, _stage_argv(stage, inputs, tmp_path, "cuda:0"), monkeypatch)
    assert seen == {"device": "cuda:0", "dtype": torch.bfloat16}


def _stop_driver_at_hout(monkeypatch) -> dict:
    from fitq.convert import driver
    seen = {}

    def run(module, argv, **_kwargs):
        seen[module] = argv[argv.index("--device") + 1]
        raise _Stop

    monkeypatch.setattr(driver, "_run_stage_subprocess", run)
    return seen


@pytest.mark.parametrize("first, then", [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)])
def test_driver_does_not_resume_in_another_dtype(first, then, inputs, tmp_path, monkeypatch):
    """Planted fault: a work dir begun in one dtype (e.g. bf16 on CUDA) must be refused in the other, naming the dtype."""
    from fitq.convert import driver
    argv = _stage_argv("driver", inputs, tmp_path, "cpu")
    _stop_driver_at_hout(monkeypatch)
    monkeypatch.setattr(driver, "maths_dtype", lambda _dev: first)
    with pytest.raises(_Stop):
        driver.main(argv)
    state = tmp_path / "work" / "state.json"
    recorded = json.loads(state.read_text())["inputs"].get("dtype")
    assert recorded == (None if first == torch.bfloat16 else "torch.float32")   # bf16 keeps its old signature
    with pytest.raises(_Stop):
        driver.main(argv)   # control: the same dtype resumes
    before = state.read_bytes()
    monkeypatch.setattr(driver, "maths_dtype", lambda _dev: then)
    with pytest.raises(SystemExit, match="another configuration.*dtype"):
        driver.main(argv)
    assert state.read_bytes() == before


def test_fp32_statistics_record_their_dtype(inputs, tmp_path, monkeypatch):
    _run_stage("hout", _stage_argv("hout", inputs, tmp_path, "mps"), monkeypatch)
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["signature"]["dtype"] == "torch.float32"


def _bf16_hout(monkeypatch) -> None:
    from fitq.convert import hout
    monkeypatch.setattr(hout, "maths_dtype", lambda _dev: torch.bfloat16)


def test_unfinished_bf16_statistics_are_not_resumed_in_fp32(inputs, tmp_path, monkeypatch):
    """Planted fault: a bf16 run that stopped halfway (as before an upgrade) must not continue in fp32."""
    from fitq.convert import hout

    def stop(*_args, **_kwargs):
        raise _Stop

    argv = _stage_argv("hout", inputs, tmp_path, "cpu")
    with monkeypatch.context() as m:
        _bf16_hout(m)
        m.setattr(hout, "sampled_grad", stop)
        with pytest.raises(_Stop):
            _run_stage("hout", argv, m)
    with pytest.raises((hout.HoutError, SystemExit), match="state of another run.*dtype"):
        _run_stage("hout", argv, monkeypatch)


@pytest.mark.parametrize("recorded", [True, False])
def test_finished_bf16_statistics_are_not_reused_in_fp32(recorded, inputs, tmp_path, monkeypatch):
    """Planted fault: also when the manifest is an older merged one, which does not record its (bf16) dtype."""
    from fitq.convert import hout
    argv = _stage_argv("hout", inputs, tmp_path, "cpu")
    with monkeypatch.context() as m:
        _bf16_hout(m)
        _run_stage("hout", argv, m)
        if not recorded:
            man_p = tmp_path / "out" / "manifest.json"
            man = json.loads(man_p.read_text())
            del man["signature"]["dtype"]
            man_p.write_text(json.dumps(man))
        _run_stage("hout", argv, m)   # control: a bf16 run still reuses it
    with pytest.raises((hout.HoutError, SystemExit), match="statistics of another run.*dtype"):
        _run_stage("hout", argv, monkeypatch)


def _blocks(root, model, ids, meta, dtypes) -> list:
    from fitq.convert import hout
    from fitq.convert.families import load_arch
    from fitq.convert.sources import ids_sha256
    half, out = ids.shape[0] // 2, []
    for i, dtype in enumerate(dtypes):
        part = ids[i * half:(i + 1) * half].contiguous()
        out.append(root / f"block{i}")
        hout.build(load_arch(model, "cpu", dtype), part, out[-1], seed=0, row0=i * half, experts="off", log=lambda *_: None,
                   text=dict(meta, rows=half, base_ids_sha256=ids_sha256(part)), work_dir=root / f"work{i}")
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_merged_statistics_keep_their_dtype(dtype, inputs, tmp_path):
    from fitq.convert import hout
    root, model, _text = inputs
    ids, meta = torch.load(root / "ids.pt"), json.loads((root / "text.json").read_text())
    hout.merge(_blocks(tmp_path, model, ids, meta, [dtype, dtype]), tmp_path / "merged", ids, meta, seed=0, log=lambda *_: None)
    assert json.loads((tmp_path / "merged" / "manifest.json").read_text())["signature"]["dtype"] == str(dtype)


def test_blocks_of_different_dtypes_are_not_merged(inputs, tmp_path):
    """Planted fault: one bf16 block among fp32 ones."""
    from fitq.convert import hout
    root, model, _text = inputs
    ids, meta = torch.load(root / "ids.pt"), json.loads((root / "text.json").read_text())
    parts = _blocks(tmp_path, model, ids, meta, [torch.float32, torch.bfloat16])
    with pytest.raises(hout.HoutError, match="block1.*dtype.*bfloat16"):
        hout.merge(parts, tmp_path / "merged", ids, meta, seed=0, log=lambda *_: None)
    assert not (tmp_path / "merged").exists()


def test_shared_reduce_refuses_ranks_of_different_dtypes(inputs, tmp_path):
    """Planted fault: one bf16 rank among fp32 ones."""
    from types import SimpleNamespace
    from fitq.convert.hout_reduce import HoutError, SharedHoutReducer as Reducer
    root, model, _text = inputs
    ids, meta = torch.load(root / "ids.pt"), json.loads((root / "text.json").read_text())
    job = SimpleNamespace(ids=ids, seed=0, kl_mask=None, valid_mask=None, domain_scales=None)
    ranks = [json.loads((p / "manifest.json").read_text())
             for p in _blocks(tmp_path, model, ids, meta, [torch.float32, torch.float32])]
    Reducer._validate_rank_metas(job, ranks)   # control
    ranks[1]["signature"]["dtype"] = "torch.bfloat16"
    with pytest.raises(HoutError, match="rank 1: dtype"):
        Reducer._validate_rank_metas(job, ranks)


@pytest.mark.parametrize("device, itemsize", [("mps", 4), ("MPS:0", 4), ("cpu", 4), ("cuda", 2), ("cuda:0", 2)])
def test_scratch_estimate_uses_the_stage_number_size(device, itemsize, tmp_path):
    from fitq.budget.memory import select_hout_row_chunk, stage_itemsize
    assert stage_itemsize(device) == itemsize
    kw = dict(n_layers=2, hidden_size=128, n_rows=10, seq_len=100, is_looped=False)
    need = (2 + 3) * 100 * 128 * 10 * itemsize   # (layers + 3) files
    pick = lambda free: select_hout_row_chunk(tmp_path, itemsize=stage_itemsize(device), free_disk_fn=lambda _p: free, **kw)
    assert pick(2 * need) == "off"
    assert pick(2 * need - 1) == "auto"


@pytest.mark.parametrize("device, itemsize", [("mps", 4), ("cpu", 4), ("cuda:0", 2)])
def test_convert_plans_scratch_for_the_stage_number_size(device, itemsize, inputs, tmp_path, monkeypatch):
    from fitq import quantize
    seen = {}

    def pick(*_args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(quantize, "_select_hout_row_chunk", pick)
    with pytest.raises(_Stop):
        quantize.main([inputs[1], str(tmp_path / "out"), "--bpw", "4", "--device", device, "--dry-run"])
    assert seen["itemsize"] == itemsize


def _loop_plan(tmp_path, device) -> dict:
    from fitq import quantize
    from tests.test_fitq2_defaults_lock import _make_stub_moe
    model = tmp_path / "loop"
    if not model.exists():
        _make_stub_moe(model, loop=True)
    return quantize.build_plan(quantize.parser().parse_args(
        [str(model), str(tmp_path / f"out_{device[:4]}"), "--bpw", "4", "--device", device]))


def test_looped_model_scratch_doubles_for_fp32(tmp_path):
    scratch = {d: next(s for s in _loop_plan(tmp_path, d)["stages"] if s["name"] == "convert")["looped_scratch_bytes"]
               for d in ("cuda:0", "cpu", "mps")}
    assert scratch["mps"] == scratch["cpu"] == 2 * scratch["cuda:0"] > 0


@pytest.mark.parametrize("gpus, device, itemsize", [([], "cpu", 4), ([], "mps", 4), ([], "cuda:0", 2), (["0"], "cuda:0", 2)])
def test_hout_waves_use_the_stage_number_size(gpus, device, itemsize, tmp_path):
    from fitq.budget.memory import hout_scratch_per_row_bytes
    from fitq.convert.hout_waves import build_hout_waves_plan
    shape = dict(n_apps=4, seq_len=100, hidden_size=128, hc_mult=1, is_looped=True)
    total = 8 * hout_scratch_per_row_bytes(**shape, itemsize=itemsize)

    def waves(free):
        plan = build_hout_waves_plan(
            work_dir=tmp_path, hout_dir=tmp_path / "h", model_dir=tmp_path, effective_text_dir=tmp_path, gpus=gpus,
            stage_device=device, threads=1, hout_row_chunk="off", hout_rows=8, n_est_rows=8, model_settings=None,
            free_bytes_override=free, hout_cmd_fn=lambda *_a, **_k: [], free_disk_bytes_fn=lambda _p: free, **shape)
        return 1 if plan is None else plan["n_waves"]

    assert waves(int(total / 0.55) + 2) == 1
    assert waves(int(total / 0.55) - 2) > 1


_BIG = dict(n_layers=8, hidden_size=4096, max_layer_params=200_000_000, max_linear_dim=4096, is_moe=False, calib_rows=128,
            total_params=1_600_000_000, hout_dense_matrix_bytes=0)


@pytest.mark.parametrize("extra", [{}, {"has_history": True}, {"n_apps": 16}])
def test_resource_estimate_grows_with_the_number_size(extra):
    from fitq.budget.memory import GB, GIB, estimate_conversion_resources
    bf16, fp32 = (estimate_conversion_resources(**_BIG, **extra, itemsize=i) for i in (2, 4))
    assert estimate_conversion_resources(**_BIG, **extra) == bf16   # the default is CUDA's bf16
    assert fp32["estimated_scratch_disk_gb"] == pytest.approx(2 * bf16["estimated_scratch_disk_gb"], abs=0.11)
    assert fp32["orig_model_gb"] == bf16["orig_model_gb"]   # the source model itself does not grow
    stream = 128 * 2048 * 4096 * (9 if extra else 1) / GIB
    ram = {i: 2 * i * 200_000_000 / GIB + min(2 * i * stream, 16.0) for i in (2, 4)}
    assert fp32["estimated_host_ram_gib"] - bf16["estimated_host_ram_gib"] == pytest.approx(ram[4] - ram[2], abs=0.11)
    assert fp32["estimated_unified_ram_gib"] > bf16["estimated_unified_ram_gib"]
    assert GB == 10 ** 9


@pytest.mark.parametrize("argv, found, itemsize", [
    (["--device", "cpu"], "cuda", 4), (["--device", "mps"], "cuda", 4), (["--device", "cuda"], "cpu", 2),
    ([], "mps", 4), ([], "cpu", 4), ([], "cuda", 2), (["--gpus", "0"], "cpu", 2)])
def test_fitq_plan_sizes_resources_for_the_conversion_device(argv, found, itemsize, inputs, monkeypatch):
    from fitq import plan, probe
    from fitq.budget import automap
    seen = {}
    real = automap.mem.estimate_conversion_resources

    def estimate(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(probe, "probe_hardware", lambda **_k: {"recommended_device": found, "gpus": []})
    monkeypatch.setattr(automap.mem, "estimate_conversion_resources", estimate)
    assert plan.main([inputs[1], "--bpw", "4", *argv]) == 0
    assert seen["itemsize"] == itemsize

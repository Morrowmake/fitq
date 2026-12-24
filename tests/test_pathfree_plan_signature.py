# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 0xSandberg
"""plan_signature is path-free in --work: a moved or copied work directory resumes."""
import pytest

from fitq.quantize import _normalize_stage_for_signature, plan_signature


def _plan(stages):
    return {
        "model": "/models/m",
        "out": "/out/m.fitq",
        "stages": stages,
    }


def _stage(name, work="/work/a", extra=()):
    argv = ["--work", work, "--bits", "4", *extra]
    return {"name": name, "module": "fitq.convert.driver", "argv": argv}


def test_work_path_does_not_change_signature_per_stage_kind():
    for name in ("hout", "convert", "sensitivity", "verify"):
        a = plan_signature(_plan([_stage(name, "/work/a")]))
        b = plan_signature(_plan([_stage(name, "/elsewhere/b")]))
        assert a == b, name


def test_multi_gpu_work_paths_do_not_change_signature():
    def plan(work):
        return {
            "model": "/models/m",
            "out": "/out/m.fitq",
            "stages": [{
                "name": "convert",
                "module": "fitq.convert.driver",
                "argv": ["--work", work],
                "multi_gpu": {
                    "lead": {"argv": ["--work", work, "--pipeline", "2"]},
                    "workers": [{"argv": ["--work", work, "--worker", "0"]},
                                {"argv": ["--work", work, "--worker", "1"]}],
                    "clean_argv": ["--work", work, "--clean-only"],
                    "shards": [{"argv": ["--work", work, "--shard", "0"]}],
                },
            }],
        }
    assert plan_signature(plan("/w/a")) == plan_signature(plan("/w/moved"))


def test_normalize_strips_work_but_does_not_mutate_input():
    st = _stage("convert", "/work/a")
    norm = _normalize_stage_for_signature(st)
    assert "--work" not in norm["argv"]
    assert "--work" in st["argv"]  # the raw plan is untouched; only the signature view strips it
    assert "--bits" in norm["argv"]  # real config stays


def test_signature_still_binds_real_config_and_locations():
    base = plan_signature(_plan([_stage("convert")]))
    assert base != plan_signature(_plan([_stage("convert", extra=("--bits", "3"))]))
    other_out = {"model": "/models/m", "out": "/out/other.fitq", "stages": [_stage("convert")]}
    assert base != plan_signature(other_out)
    other_model = {"model": "/models/other", "out": "/out/m.fitq", "stages": [_stage("convert")]}
    assert base != plan_signature(other_model)


def test_row_chunk_still_stripped_for_hout_when_work_present():
    # stock strips --row-chunk from hout argvs only (it stays in convert argvs); the work-path
    # stripping must not loosen that
    a = plan_signature(_plan([_stage("hout", "/w/a", ("--row-chunk", "40"))]))
    b = plan_signature(_plan([_stage("hout", "/w/a", ("--row-chunk", "80"))]))
    assert a == b
    # convert keeps binding it (stock behavior, unchanged by this patch)
    c = plan_signature(_plan([_stage("convert", "/w/a", ("--row-chunk", "40"))]))
    d = plan_signature(_plan([_stage("convert", "/w/a", ("--row-chunk", "80"))]))
    assert c != d

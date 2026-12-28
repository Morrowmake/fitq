# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for the blockfp source-format registry and architecture plugin registry."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from fitq.format import blockfp


@pytest.mark.parametrize("elem", ["E4M3", "E5M2"])
def test_mxfp8_memmap_decode_preserves_bits_and_raw_copy_contract(tmp_path, elem):
    rng = np.random.default_rng(745)
    data = rng.integers(0, 256, size=(2, 16, 64), dtype=np.uint8)
    scales = rng.integers(0, 256, size=(2, 16, 2), dtype=np.uint8)
    data[1, 0, :2] = [0, 128]
    scales[1, 0, 0] = 127
    path = tmp_path / "mx-weights.bin"
    path.write_bytes(data.tobytes() + scales.tobytes())
    header = dict(file=str(path), base=0, dtype="U8")
    source = blockfp.BlockSource(
        "weight", "mxfp8", elem, data.shape,
        {
            "weight": dict(header, shape=data.shape, data_offsets=(0, data.nbytes)),
            "weight_scale": dict(header, shape=scales.shape, data_offsets=(data.nbytes, data.nbytes + scales.nbytes)),
        },
    )
    with np.errstate(over="ignore", invalid="ignore"):
        expected = (blockfp.ELEM[elem][data[1]].reshape(16, 2, 32) * blockfp.E8M0[scales[1]][..., None])
        expected = expected.reshape(16, 64).view(np.uint32)
    for rows in (slice(None), slice(1, None, 2), [3, 0, 3]):
        actual = source.values(1, rows)
        assert np.array_equal(actual.view(np.uint32), expected[rows])
    raw, raw_scales, _ = source.raw_bytes(1)
    raw.fill(0)
    raw_scales.fill(0)
    assert np.array_equal(source.values(1).view(np.uint32), expected)


def test_blockfp_registry_builtin_formats_and_planted_faults():
    """All 5 built-in source formats decode accurately and fail loudly on NaN scale bytes."""
    for name in ("nvfp4", "mxfp8", "mxfp4", "fp8_f32", "fp8_e8m0_2d"):
        assert name in blockfp.SOURCE_FORMATS

    # 1. MXFP4 (1x32 E2M1 + E8M0), U8 and I8 identical
    fp4_u8 = np.full((16, 16), 0x23, dtype=np.uint8)  # lo=3 (1.5), hi=2 (1.0)
    sc_e8 = np.full((16, 1), 128, dtype=np.uint8)     # 2^1 = 2.0
    out_u8 = blockfp.mxfp4_values(fp4_u8, sc_e8)
    out_i8 = blockfp.mxfp4_values(fp4_u8.view(np.int8), sc_e8)
    assert np.array_equal(out_u8, out_i8)
    assert out_u8.shape == (16, 32)
    assert np.allclose(out_u8[:, 0::2], 3.0)
    assert np.allclose(out_u8[:, 1::2], 2.0)

    # Planted fault: E8M0 0xFF (NaN) MUST raise BlockFPError
    sc_nan = sc_e8.copy()
    sc_nan[0, 0] = 255
    with pytest.raises(blockfp.BlockFPError, match="0xFF"):
        blockfp.mxfp4_values(fp4_u8, sc_nan)

    # 2. fp8_e8m0_2d ([32, 32] block E8M0)
    fp8 = np.full((64, 64), 0x38, dtype=np.uint8)  # E4M3 1.0
    sc2 = np.array([[127, 128], [129, 126]], dtype=np.uint8)  # [1, 2; 4, 0.5]
    out_2d = blockfp.fp8_e8m0_2d_values(fp8, sc2, "E4M3", block_size=(32, 32))
    assert np.allclose(out_2d[:32, :32], 1.0)
    assert np.allclose(out_2d[:32, 32:], 2.0)
    assert np.allclose(out_2d[32:, :32], 4.0)
    assert np.allclose(out_2d[32:, 32:], 0.5)

    # Planted fault: E8M0 0xFF in 2D scale MUST raise BlockFPError
    sc2_nan = sc2.copy()
    sc2_nan[1, 0] = 255
    with pytest.raises(blockfp.BlockFPError, match="0xFF"):
        blockfp.fp8_e8m0_2d_values(fp8, sc2_nan, "E4M3", block_size=(32, 32))

    # 3. Custom format registration hook works cleanly
    blockfp.register_source_format(
        "test_custom_scale2",
        decoder=lambda d, s, **_: d.astype(np.float32) * np.float32(2.0),
        passthrough=False,
        elem_bits=8.0,
    )
    try:
        arr = np.ones((4, 4), dtype=np.uint8)
        dec = blockfp.values("test_custom_scale2", arr, np.ones((4, 1), dtype=np.uint8))
        assert np.allclose(dec, 2.0)
        assert blockfp.bits_per_weight("test_custom_scale2") == 8.0
    finally:
        blockfp.SOURCE_FORMATS.pop("test_custom_scale2", None)


def test_family_and_router_plugin_discovery():
    """@register_family and @register_router auto-discover built-in plugins cleanly."""
    from fitq.convert.settings import CODE_PATHS, discover_family_code_paths
    from fitq.convert.families import ROUTER_FUNCTIONS, register_router

    cp = discover_family_code_paths(force=True)
    for expected in ("qwen35", "decoder", "qwen4x", "glm5n", "inkling2_loop", "inkling2_small", "ergo", "deepseek_v41", "hy_v4_flash"):
        assert expected in cp, f"missing registered code_path {expected!r}"

    # Verify custom router registration
    @register_router("_test_dummy_router")
    def _dummy_route(self, hidden_states):
        return hidden_states, hidden_states, hidden_states

    try:
        assert "_test_dummy_router" in ROUTER_FUNCTIONS
    finally:
        ROUTER_FUNCTIONS.pop("_test_dummy_router", None)


def test_container_submodules_and_facade_parity():
    """fitq.format.{header,writer,reader} split cleanly and fitq.format.container re-exports them identically."""
    from fitq.format import container, header, reader, writer

    assert container.Names is header.Names
    assert container.header is header.header
    assert container.check_source_files is header.check_source_files
    assert container.copy_source_files is header.copy_source_files
    assert container.HxFormatError is header.HxFormatError
    assert container.Writer is writer.Writer
    assert container.DirectWriter is writer.DirectWriter
    assert container.WritePool is writer.WritePool
    assert container.PrepackedRecord is writer.PrepackedRecord
    assert container.encode_record is writer.encode_record
    assert container.write is writer.write
    assert container.HxFile is reader.HxFile
    assert container.read is reader.read
    assert container.load is reader.load
    assert container.FitqFile is reader.FitqFile
    assert container.FitqWriter is writer.FitqWriter
    assert "BF16" in container.DTYPES and "BF16" in header.DTYPES


def test_driver_submodules_and_facade_parity():
    """fitq.convert.{cli_args,assembly} and runtime.workers split cleanly with driver re-exports."""
    from fitq.convert import assembly, cli_args, driver
    from fitq.convert.runtime import workers

    assert driver.parser is cli_args.parser
    assert driver.recipe_of is cli_args.recipe_of
    assert driver.role_code_table is cli_args.role_code_table
    assert driver.effective_moe_keep is cli_args.effective_moe_keep
    assert driver.effective_moe_experts is cli_args.effective_moe_experts
    assert driver.Stream is workers.Stream
    assert driver.claim_file is workers.claim_file
    assert driver.assemble_and_write is assembly.assemble_and_write
    assert driver._cleanup_work_after_verify is assembly._cleanup_work_after_verify
    assert assembly.table_key("model.layers.1.engram.embed.weight", False) == "model_layers_1_engram_embed_weight"
    assert assembly.table_key("model.ple.shard_0.weight", True) == "shard_0"


def test_compressed_tensors_mxfp4_names(tmp_path):
    import json
    from safetensors.torch import save_file
    from fitq.convert.ckpt import Checkpoint

    data = {"p.weight_packed": torch.full((2, 16), 0x23, dtype=torch.uint8),
            "p.weight_scale": torch.full((2, 1), 128, dtype=torch.uint8)}
    save_file(data, tmp_path / "model.safetensors")
    headers = {k: {"shape": list(t.shape), "dtype": "U8"} for k, t in data.items()}
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"quantization_config": {"format": "pack-quantized"}}))
    blockfp.normalize_packed_mxfp4(headers, tmp_path)
    assert headers.keys() == data.keys()
    config.write_text(json.dumps({"text_config": {"quantization_config": {"format": "mxfp4-pack-quantized"}}}))
    ck = Checkpoint(tmp_path)
    assert set(ck.map) == {"p.weight"} and set(ck.companions) == {"p.weight_scale"}
    assert torch.equal(ck.get("p.weight"), torch.tensor([[3., 2.]]).repeat(2, 16))
    for extra in ({"p.weight": headers["p.weight_packed"]},
                  {"p.weight_scale": {"shape": [2, 2], "dtype": "U8"}},
                  {"p.weight_scale": {"shape": [2, 1], "dtype": "F32"}}):
        with pytest.raises(blockfp.BlockFPError, match="p.weight"):
            blockfp.normalize_packed_mxfp4({**headers, **extra}, tmp_path)
    with pytest.raises(blockfp.BlockFPError, match="missing companion"):
        blockfp.normalize_packed_mxfp4({"p.weight_packed": headers["p.weight_packed"]}, tmp_path)

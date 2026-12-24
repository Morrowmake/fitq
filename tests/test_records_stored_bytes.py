"""stored_record_bytes: resident-BYTE accounting for stored records (async-commit RAM gate input).

The commit path used to pass an elements-only count (math.prod(shape)) as est_bytes, under-estimating
bf16/fp32-resident payloads by their element size. These tests pin the byte semantics: an fp32 payload
counts 4 bytes/element, plain8 counts its u8 bytes + row scales, exact/signs/table records count their
tensor fields, packed counts its int64 states + row scales. Non-tensor fields (names, code dicts, floats) count 0.
"""
import dataclasses

import pytest
import torch

from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector, stored_record_bytes
from fitq.format.tables import TableRowsTensor


@dataclasses.dataclass
class _Fp32Record:
    """Minimal record shape for the fp32 contract: one fp32 tensor field."""
    name: str
    w: torch.Tensor


def test_fp32_payload_counts_four_bytes_per_element():
    w = torch.zeros(3, 7, dtype=torch.float32)
    assert stored_record_bytes(_Fp32Record(name="x", w=w)) == 4 * w.numel()


def test_elements_only_count_would_underestimate_fp32():
    w = torch.zeros(5, 9, dtype=torch.float32)
    rec = _Fp32Record(name="x", w=w)
    elements = w.numel()
    assert stored_record_bytes(rec) == 4 * elements
    assert stored_record_bytes(rec) != elements


def test_plain8_counts_u8_and_fp16_row_scale():
    u8 = torch.zeros(6, 16, dtype=torch.uint8)
    s_row = torch.zeros(6, dtype=torch.float16)
    rec = Plain8Tensor(name="x", layer=0, shape=(6, 16), u8=u8, s_row=s_row,
                       sign_in=None, rot_in=1, out_neg=None, rot_out=1)
    assert stored_record_bytes(rec) == u8.numel() * 1 + s_row.numel() * 2


def test_exact_sign_and_table_rows_count_tensor_bytes():
    ex = ExactTensor(name="norm", tensor=torch.zeros(16, dtype=torch.bfloat16))
    assert stored_record_bytes(ex) == 16 * 2

    sv = SignVector(key="L0.in.q", neg=torch.zeros(64, dtype=torch.bool), block=16)
    assert stored_record_bytes(sv) == 64

    tbl = TableRowsTensor(
        name="embed", kind="int8row", shape=(8, 32),
        scale=torch.ones(8, dtype=torch.float16),
        data=torch.zeros((8, 32), dtype=torch.int8),
    )
    assert stored_record_bytes(tbl) == 8 * 2 + 8 * 32


def test_packed_counts_int64_states_and_fp16_s_row():
    states = torch.zeros(2, 3, 4, dtype=torch.int64)
    s_row = torch.zeros(6, dtype=torch.float16)
    rec = PackedTensor(name="x", layer=0, shape=(6, 16), code={}, states=states, s_row=s_row,
                       sign_in=None, rot_in=1, out_neg=None, rot_out=1)
    assert stored_record_bytes(rec) == states.numel() * 8 + s_row.numel() * 2


def test_non_tensor_fields_and_non_records_count_zero():
    assert stored_record_bytes(object()) == 0
    assert stored_record_bytes("not a record") == 0
    rec = Plain8Tensor(name="x", layer=0, shape=(1, 1), u8=torch.zeros(1, 1, dtype=torch.uint8),
                       s_row=torch.zeros(1, dtype=torch.float16),
                       sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="dense", stats={"a": 1})
    # name/role strings, layer/rot ints, sign_in/out_neg None, stats dict: all 0 bytes.
    assert stored_record_bytes(rec) == 1 + 2


@pytest.mark.parametrize("dtype,mult", [(torch.float32, 4), (torch.bfloat16, 2), (torch.uint8, 1)])
def test_element_size_is_the_multiplier(dtype, mult):
    w = torch.zeros(4, 4, dtype=dtype)
    assert stored_record_bytes(_Fp32Record(name="x", w=w)) == mult * w.numel()

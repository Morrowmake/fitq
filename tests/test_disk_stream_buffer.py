# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import hashlib

import pytest

from fitq.format.writer import DiskPartRef, HxFormatError, _iter_disk_part_chunks


def test_borrowed_buffer_and_truncation(tmp_path):
    p = tmp_path / "data"
    raw = bytes(range(251))
    p.write_bytes(b"offset" + raw)
    digest = hashlib.sha256()
    buffers = []
    for chunk in _iter_disk_part_chunks(DiskPartRef(str(p), len(raw), 6), 31):
        digest.update(chunk)
        buffers.append(chunk.obj)
    assert len(buffers) == 9 and all(b is buffers[0] for b in buffers)
    assert digest.digest() == hashlib.sha256(raw).digest()
    with pytest.raises(HxFormatError, match="truncated"):
        list(_iter_disk_part_chunks(DiskPartRef(str(p), len(raw)+1, 6), 31))

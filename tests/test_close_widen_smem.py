# SPDX-License-Identifier: Apache-2.0
"""PMCode.close_widen_smem (Python) must equal the shared memory pm_viterbi.cu's close_widen requests.

On ROCm the widened closure is routed by this number (close_card_fits: <= 64 KiB LDS), so a drift between
the Python copy and the C++ formula would either send a shape to a kernel that refuses it, or send a
fitting shape to the slower torch closure. CPU only: the C++ expression is read from the source and
evaluated with the kernel's own variable definitions, for every shape close_ok accepts.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from fitq.convert.enc.pmvit import PMCode

SRC = Path(__file__).resolve().parents[1] / "fitq" / "convert" / "enc" / "pm_viterbi.cu"


def _cpp_formula() -> str:
    text = SRC.read_text()
    body = text[text.index("std::vector<torch::Tensor> close_widen("):]
    m = re.search(r"const size_t sm = ([^;]+);", body)
    assert m, "close_widen's shared-memory line not found in pm_viterbi.cu"
    return m.group(1)


def _cpp_sm(expr: str, L: int, kS: int, K: int) -> int:
    # the kernel's definitions (pm_viterbi.cu close_widen): LG = L - kS, LB = LG - kS, c1 = min(kS, LB),
    # NI = 1 << (LB + kS - c1), NSL = min(K, 1 << LB)
    LG = L - kS
    LB = LG - kS
    c1 = min(kS, LB)
    env = {"NI": 1 << (LB + kS - c1), "K": K, "NSL": min(K, 1 << LB), "LB": LB}
    return int(eval(expr, {"__builtins__": {}}, env))


def test_formula_text_uses_only_known_names():
    names = set(re.findall(r"[A-Za-z_]\w*", _cpp_formula()))
    assert names <= {"NI", "K", "NSL", "LB"}, names


def test_close_widen_smem_matches_kernel():
    expr = _cpp_formula()
    checked = 0
    for L in range(3, 33):
        for kS in range(1, 17):
            if L - kS < 2:
                continue
            for K in (1, 2, 3, 4, 7, 8, 16, 31, 32, 64, 100, 128, 256, 512, 1024, 2048, 4096):
                code = SimpleNamespace(LG=L - kS, kS=kS, keep=K)
                if not PMCode.close_ok(code, K):
                    continue
                assert PMCode.close_widen_smem(code, K) == _cpp_sm(expr, L, kS, K), (L, kS, K)
                checked += 1
    assert checked > 100, checked

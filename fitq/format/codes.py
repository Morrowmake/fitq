# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 canonical trellis code registry.

Registers the 15 unified FITQ 2.0 trellis codes (fq0p5 .. fq6, 0.50–6.00 bpw):
  - V16 family: fq0p5 (V16_LIN), fq0p75 (V16_TERN)
  - V8 family:  fq1 (U4_V8), fq1p25 (Q2), fq1p5 (Q2)
  - V4 family:  fq1p75 (Q2), fq2 (Q3), fq2p5 (Q3), fq3 (Q2+1f), fq3p5 (Q2+2f),
                fq4 (Q3+2f), fq4p5 (Q3+2f), fq5 (Q3+3f), fq5p5 (Q3+4f), fq6 (Q4+4f)

Plus non-trellis storage kinds handled by the container/driver: plain8, int8row, exact.
Legacy FITQ 1.0 codes (t2..t6) and pre-2.0 formats are archived separately and refused with a clear ValueError.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from fitq.convert.quantizers import BitCount

SPECS = Path(__file__).resolve().parent / "specs"

LEGACY_FITQ10_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})

CODES_20 = {
    "fq0p5": dict(bits=0.5, rate=0.5, kind="pm", ends=("constrained",), role="2.0"),
    "fq0p75": dict(bits=0.75, rate=0.75, kind="pm", ends=("constrained",), role="2.0"),
    "fq1": dict(bits=1, rate=1.0, kind="pm", ends=("constrained",), role="2.0"),
    "fq1p25": dict(bits=1.25, rate=1.25, kind="pm", ends=("constrained",), role="2.0"),
    "fq1p5": dict(bits=1.5, rate=1.5, kind="pm", ends=("constrained",), role="2.0"),
    "fq1p75": dict(bits=1.75, rate=1.75, kind="pm", ends=("constrained",), role="2.0"),
    "fq2": dict(bits=2, rate=2.0, kind="pm", ends=("constrained",), role="2.0"),
    "fq2p5": dict(bits=2.5, rate=2.5, kind="pm", ends=("constrained",), role="2.0"),
    "fq3": dict(bits=3, rate=3.0, kind="pm", ends=("constrained",), role="2.0"),
    "fq3p5": dict(bits=3.5, rate=3.5, kind="pm", ends=("constrained",), role="2.0"),
    "fq4": dict(bits=4, rate=4.0, kind="pm", ends=("constrained",), role="2.0"),
    "fq4p5": dict(bits=4.5, rate=4.5, kind="pm", ends=("constrained",), role="2.0"),
    "fq5": dict(bits=5, rate=5.0, kind="pm", ends=("constrained",), role="2.0"),
    "fq5p5": dict(bits=5.5, rate=5.5, kind="pm", ends=("constrained",), role="2.0"),
    "fq6": dict(bits=6, rate=6.0, kind="pm", ends=("constrained",), role="2.0"),
}
CODES = CODES_20
ALL_CODES = CODES_20

DEFAULT_CODE_20 = {
    0.5: "fq0p5", 0.75: "fq0p75", 1: "fq1", 1.25: "fq1p25", 1.5: "fq1p5", 1.75: "fq1p75",
    2: "fq2", 2.5: "fq2p5", 3: "fq3", 3.5: "fq3p5", 4: "fq4", 4.5: "fq4p5", 5: "fq5", 5.5: "fq5p5", 6: "fq6",
}
DEFAULT_CODE = DEFAULT_CODE_20
DEFAULT_CODES = {"2.0-dev": DEFAULT_CODE_20, "2.0": DEFAULT_CODE_20}
VALID_BITS_20 = (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6)
VALID_BITS = VALID_BITS_20

# Per-code effort table used under --quality max / --effort 2x:
# Every FITQ 2.0 code stays at 1x so every code runs strictly inside its fused CUDA fast path
# (V16: fq0p5<=2048, fq0p75<=512; V8: fq1..fq1p5<=1024 at 7 CTAs/SM; V4: fq1p75<=2048, fq2..fq6<=1024;
# routed experts >= 3.5-bit are further capped by --moe-keep (512)).
ASYM_MAX_EFFORT: dict[str, str] = {
    "fq0p5": "1x",   # keep=2048 (fitq2_v16_fused fast_lin K<=2048)
    "fq0p75": "1x",  # keep=512  (fitq2_v16_fused fast_tern K<=512)
    "fq1": "1x",     # keep=1024 (fitq2_v8_fused 7 CTAs/SM)
    "fq1p25": "1x",  # keep=1024 (fitq2_v8_fused 7 CTAs/SM)
    "fq1p5": "1x",   # keep=512  (fitq2_v8_fused 7 CTAs/SM)
    "fq1p75": "1x",  # keep=2048 (fitq2_v4_fused fast_ok K<=2048)
    "fq2": "1x",     # keep=1024 (fitq2_v4_fused fast_ok K<=1024)
    "fq2p5": "1x",   # keep=1024 (fitq2_v4_fused fast_ok K<=1024)
    "fq3": "1x",     # keep=1024 (fitq2_v4_fused fast_ok K<=1024)
    "fq3p5": "1x",   # keep=1024 dense; routed experts capped by --moe-keep (512)
    "fq4": "1x",     # keep=1024 dense; routed experts capped by --moe-keep (512)
    "fq4p5": "1x",   # keep=1024 dense; routed experts capped by --moe-keep (512)
    "fq5": "1x",     # keep=1024 dense; routed experts capped by --moe-keep (512)
    "fq5p5": "1x",   # keep=1024 dense; routed experts capped by --moe-keep (512)
    "fq6": "1x",     # keep=1024 dense; routed experts capped by --moe-keep (512)
}

# Half-width beam widths used under --fast-conversion / --effort fast on FITQ 2.0
# (all 1x beam widths remain untouched by default).
KNEE_SAFE_KEEP: dict[str, int] = {
    "fq0p5": 512,
    "fq0p75": 256,
    "fq1": 512,
    "fq1p25": 512,
    "fq1p5": 256,
    "fq1p75": 1024,
    "fq2": 512,
    "fq2p5": 512,
    "fq3": 512,
    "fq3p5": 512,
    "fq4": 512,
    "fq4p5": 512,
    "fq5": 512,
    "fq5p5": 512,
    "fq6": 512,
}

_TILE_CLS_CACHE: dict[tuple, type] = {}

SNAPSHOTS = ("2.0-dev", "2.0")
FORMATS = ("2.0-dev", "2.0")
SNAPSHOT = "2.0-dev"

# Empty compatibility maps kept for CLI/widthmap callers.
CODES_02: dict[str, dict] = {}
READ_ONLY_02: tuple[str, ...] = ()
PUBLIC_NAME: dict[str, str] = {}
TEST_CODES: dict[str, dict] = {}
TEST_CODES_ENV = "FITQ_TEST_CODES"

LOWBIT_GATE_WEIGHTS = 1e9
_STD_RX = re.compile(r"e(\d+(?:\.\d+)?)")
_X_RX = re.compile(r"([1-9]\d*)x")
_KEEP_RX = re.compile(r"keep([1-9]\d*)")


def is_v2_snapshot(s: str | None) -> bool:
    """True when `s` is a valid FITQ 2.0 snapshot tag ('2.0-dev' or '2.0')."""
    return isinstance(s, str) and s in SNAPSHOTS


def code_set(fmt: str) -> str:
    """Return the code set of a writer format; refuse FITQ 1.0 and retired formats."""
    if fmt not in FORMATS:
        raise ValueError(
            f"format {fmt!r} is not supported; this release supports FITQ 2.0 only ({FORMATS}). "
            f"Legacy FITQ 1.0 is archived separately."
        )
    return fmt


def set_snapshot(s: str) -> None:
    global SNAPSHOT
    if s not in SNAPSHOTS:
        raise ValueError(
            f"snapshot {s!r} is not supported; this release supports FITQ 2.0 only ({SNAPSHOTS}). "
            f"Legacy FITQ 1.0 is archived separately."
        )
    SNAPSHOT = s


def is_legacy(meta: dict | None) -> bool:
    """True for pre-2.0 header snapshots ('0.1', '0.2', '1.0')."""
    return (meta or {}).get("snapshot") in ("0.1", "0.2", "1.0")


def snapshot_of(meta: dict | None) -> str:
    """Return the snapshot tag of a manifest ('2.0-dev' / '2.0', or legacy tag if present)."""
    s = (meta or {}).get("snapshot")
    if isinstance(s, str) and s in ("0.1", "0.2", "1.0", "2.0-dev", "2.0"):
        return s
    return "2.0-dev"


def code_name(name, snapshot: str | None = None):
    """Return code name unchanged."""
    return name


def canonical_value(value, snapshot: str | None = None):
    """Return option value unchanged."""
    return value


def is_legacy_10_code(name) -> bool:
    """True when `name` is a legacy FITQ 1.0 trellis code (t2..t6)."""
    return isinstance(name, str) and name in LEGACY_FITQ10_CODES


def is_code_20(name) -> bool:
    """True when `name` is one of the FITQ 2.0 (fq0p5..fq6) trellis codes."""
    return isinstance(name, str) and name in CODES_20


def read_code_set(code: str, snap: str, V: int | None = None, centre: float | None = None) -> str:
    """Return the FITQ 2.0 code set owning `code`; refuse legacy FITQ 1.0 codes."""
    if is_legacy_10_code(code):
        raise ValueError(
            f"FITQ 1.0 code {code!r} is not supported in FITQ 2.0 (use fq0p5..fq6; FITQ 1.0 is archived separately)"
        )
    return snap if snap in SNAPSHOTS else "2.0-dev"


def known_code(code) -> bool:
    """True iff `code` is a registered FITQ 2.0 trellis code."""
    return isinstance(code, str) and code in CODES_20


def parse_bits(raw, snapshot: str | None = None) -> int | float:
    """Parse and normalize a FITQ 2.0 trellis bit-width (0.5..6).

    Integer widths (e.g. '3.0', 3.0, '4.0', 4.0) normalize to ``int`` so recipes and run
    signatures stay byte-identical for ``--bits 3`` and ``--bits 4``.
    """
    snap = snapshot or SNAPSHOT
    if snap not in SNAPSHOTS:
        raise ValueError(
            f"snapshot {snap!r} is not supported; FITQ 2.0 supports {SNAPSHOTS} (FITQ 1.0 is archived separately)"
        )
    valid = VALID_BITS_20
    if isinstance(raw, bool):
        raise ValueError(f"unsupported bit-width {raw!r}; FITQ 2.0 supports {', '.join(str(b) for b in valid)}")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"unsupported bit-width {raw!r}; FITQ 2.0 supports {', '.join(str(b) for b in valid)}"
        ) from None
    if not math.isfinite(v):
        raise ValueError(f"unsupported bit-width {raw!r}; FITQ 2.0 supports {', '.join(str(b) for b in valid)}")
    norm: int | float = int(v) if v.is_integer() else v
    if norm not in DEFAULT_CODE_20:
        raise ValueError(f"unsupported bit-width {raw!r}; FITQ 2.0 supports {', '.join(str(b) for b in valid)}")
    return norm


def default_code(bits, snapshot: str | None = None) -> str | None:
    """Return the default FITQ 2.0 trellis code for `bits`, or None."""
    if isinstance(bits, bool):
        return None
    try:
        b = float(bits)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(b):
        return None
    snap = snapshot or SNAPSHOT
    table = DEFAULT_CODES.get(snap)
    if table is None:
        return None
    return table.get(int(b) if b.is_integer() else b)


def test_codes_on() -> tuple:
    return ()


def test_code_for_bits(bits) -> str | None:
    return None


def removed_message(code: str) -> str:
    return f"code type {code!r} is not supported in FITQ 2.0 (supported: {sorted(CODES_20)})"


def code_info(name: str, snapshot: str | None = None) -> dict:
    """Return code metadata for a canonical FITQ 2.0 trellis code; refuse FITQ 1.0 and unknown names."""
    if snapshot is not None and snapshot not in SNAPSHOTS:
        raise ValueError(
            f"snapshot {snapshot!r} is not supported; FITQ 2.0 supports {SNAPSHOTS} (FITQ 1.0 is archived separately)"
        )
    if is_legacy_10_code(name):
        raise ValueError(
            f"FITQ 1.0 code {name!r} is not supported in FITQ 2.0 (use fq0p5..fq6; FITQ 1.0 is archived separately)"
        )
    if isinstance(name, str) and name in CODES_20:
        return CODES_20[name]
    raise ValueError(f"unknown code {name!r}; FITQ 2.0 supports only {sorted(CODES_20)}")


def std_label(e: float) -> str:
    return f"e{float(e):g}"


def std_e(effort) -> float | None:
    m = _STD_RX.fullmatch(effort) if isinstance(effort, str) else None
    return float(m.group(1)) if m else None


def x_n(effort) -> int | None:
    m = _X_RX.fullmatch(effort) if isinstance(effort, str) else None
    return int(m.group(1)) if m else None


def keep_n(effort) -> int | None:
    m = _KEEP_RX.fullmatch(effort) if isinstance(effort, str) else None
    return int(m.group(1)) if m else None


def default_effort(name: str, snapshot: str | None = None) -> str:
    return load_spec(name, snapshot).DEFAULT_EFFORT


def efforts_of(name: str, snapshot: str | None = None) -> list:
    return sorted(load_spec(name, snapshot).EFFORTS) + ["keep<N>"]


def effort_ok(name: str, effort: str, snapshot: str | None = None) -> bool:
    if keep_n(effort) is not None:
        return True
    return effort in efforts_of(name, snapshot)


def resolve_effort(name: str, effort: str | None, *, fallback_default: bool = False) -> str | None:
    """Resolve a run-level ``--effort`` label for a specific FITQ 2.0 code.

    - ``None`` -> ``None`` (the code's spec ``DEFAULT_EFFORT``, i.e. ``1x``).
    - ``"2x"`` -> per-code max effort (``ASYM_MAX_EFFORT``: ``1x`` for all FITQ 2.0 codes so every
      code runs inside its fused CUDA fast path).
    - Any other explicit label (``"1x"``, ``"fast"``, ``"keep<N>"``, ``"e1"``) is passed through
      literally when supported by ``name`` (or ``None`` when ``fallback_default=True`` and unsupported).
    """
    if effort is None:
        return None
    if effort == "2x" and name in ASYM_MAX_EFFORT:
        return ASYM_MAX_EFFORT[name]
    if fallback_default and not effort_ok(name, effort):
        return None
    return effort


def choice_of_record(cd: dict, snapshot: str | None = None, kernel: str | None = None) -> "CodeChoice":
    """Rebuild a CodeChoice from a recorded code dict."""
    raw_code = cd.get("code")
    snap = snapshot or read_code_set(raw_code, SNAPSHOT, V=cd.get("V"), centre=cd.get("centre"))
    name = raw_code
    label = cd.get("effort")
    end, kernel = cd.get("end"), kernel or cd.get("kernel") or "auto"
    starts = int(cd.get("starts", 1))
    info = code_info(name, snap)
    if end is not None and end not in info["ends"]:
        end = None
    st = cd.get("setting")
    std = cd.get("effort_std")
    if st is None and std is not None:
        st = dict(label=label, keep=std["keep"], unit_x=std.get("unit_x", 1.0), table_sha256=std.get("table_sha256"))
    if st is None:
        c = CodeChoice(name, label, end, kernel, snapshot=snap, spec_meaning=True, starts=starts)
    else:
        if st.get("label") != label:
            raise ValueError(
                f"code {name}: record effort {label!r} differs from its setting's label {st.get('label')!r}"
            )
        c = CodeChoice(name, label, end, kernel, snapshot=snap, setting=st, starts=starts)
        if std is not None:
            c.std = {k: v for k, v in std.items() if k != "table_sha256"}
    c.describes_setting = cd.get("setting") is not None
    return c


def spec_path(name: str, snapshot: str | None = None) -> Path:
    code_info(name, snapshot)
    return SPECS / name / "spec.py"


def spec_sha(name: str, snapshot: str | None = None) -> str:
    return hashlib.sha256(spec_path(name, snapshot).read_bytes()).hexdigest()


def load_spec(name: str, snapshot: str | None = None):
    p = spec_path(name, snapshot)
    s = importlib.util.spec_from_file_location(f"fitq_spec_{name}", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


class CodeChoice:
    """A FITQ 2.0 trellis code at one effort, end rule, multi-start, and kernel setting."""

    def __init__(
        self,
        name: str,
        effort: str | None = None,
        end: str | None = None,
        kernel: str = "auto",
        snapshot: str | None = None,
        *,
        setting: dict | None = None,
        spec_meaning: bool = False,
        starts: int = 1,
    ):
        c = code_info(name, snapshot)
        self.info = c
        self.snapshot = snapshot or read_code_set(name, SNAPSHOT)
        self.starts = int(starts)
        if self.starts not in (1, 2, 4):
            raise ValueError(f"code {name}: starts must be 1, 2, or 4, got {starts!r}")
        self.spec = load_spec(name, self.snapshot)
        if setting is not None:
            effort = setting["label"]
        elif effort is None:
            effort = self.spec.DEFAULT_EFFORT
        self.std = None
        row = None
        if setting is not None:
            keep, unit_x = int(setting["keep"]), float(setting["unit_x"])
            self.table_sha256 = setting.get("table_sha256")
            if (setting.get("table_sha256") is None and effort in self.spec.EFFORTS
                    and self.spec.EFFORTS[effort][0] == keep):
                row = effort
        elif keep_n(effort) is not None:
            keep, unit_x, self.table_sha256 = keep_n(effort), 1.0, None
        elif effort in self.spec.EFFORTS:
            row, keep, unit_x, self.table_sha256 = effort, self.spec.EFFORTS[effort][0], 1.0, None
        else:
            raise ValueError(f"code {name}: effort {effort!r} not defined; defined: {efforts_of(name, self.snapshot)}")
        end = end or c["ends"][0]
        if end not in c["ends"]:
            raise ValueError(f"code {name}: end rule {end!r} not available (available: {c['ends']})")
        self.name, self.effort, self.end, self.kernel = name, effort, end, kernel
        self.bits_per_weight, self.rate, self.kind = c["bits"], c["rate"], c["kind"]
        from fitq.convert.enc.pmvit import PMCode
        base = row or self.spec.DEFAULT_EFFORT
        self.keep = keep
        pl = self.spec.plane(self.rate, base) if self.spec.EFFORTS[base][1] is not None else self.spec.plane(self.rate)
        self.unit_x = unit_x if row is None else (1.0 if row == self.spec.DEFAULT_EFFORT else None)
        self.unit = float(pl["unit"]) * unit_x if row is None else float(pl["unit"])
        self.pm = PMCode.from_spec(
            self.spec, self.rate, self.keep, self.unit, float(pl["centre"]),
            end=end, kernel=kernel, starts=self.starts,
        )
        self.centre = self.pm.centre
        self.L, self.kS, self.V = self.pm.L, self.pm.kS, self.pm.V
        self.describes_setting = True

    @property
    def setting(self) -> dict | None:
        if self.unit_x is None:
            return None
        return dict(label=self.effort, keep=int(self.keep), unit_x=float(self.unit_x), table_sha256=self.table_sha256)

    def batch_key(self) -> tuple:
        """Canonical value-equality key for lockstep encoder grouping (independent of object identity)."""
        return (
            "fitq_tile",
            self.snapshot,
            self.name,
            float(self.rate),
            int(self.keep),
            float(self.unit),
            float(self.centre),
            self.end,
            self.kernel,
            int(self.starts),
        )

    def quantizer(self, tensor_name: str = "?", *, fp32_scales: bool = True, srow_refit: bool = False):
        use_f32 = bool(fp32_scales)
        use_refit = bool(srow_refit) and use_f32
        key = self.batch_key() + (use_f32, use_refit)
        tile_cls = _TILE_CLS_CACHE.get(key)
        if tile_cls is None:
            from fitq.convert.trellis import _TileTrellisQuantizer
            default_pm = self.pm

            class Tile(_TileTrellisQuantizer):
                _batch_key = key

                def __init__(self, name: str = "?", pm=None):
                    super().__init__(name, fp32_scales=use_f32, srow_refit=use_refit)
                    self._pm = default_pm if pm is None else pm

                def _make_code(self, device):
                    return self._pm

            tile_cls = Tile
            _TILE_CLS_CACHE[key] = tile_cls
        return tile_cls(tensor_name, pm=self.pm)

    @property
    def nsteps(self) -> int:
        return 256 // self.V

    @property
    def phases(self) -> int:
        return self.pm.phases

    def bits(self, n_out: int, n_in: int, *, fp32_scales: bool = True) -> BitCount:
        from fitq.convert.quantizers import BitCount
        return BitCount(n_out * n_in * self.kS // self.V, (32 if fp32_scales else 16) * n_out)

    def qbytes_cpu(self, states: torch.Tensor) -> torch.Tensor:
        """u8 values [..., nsteps, V] (int64) of tile states [..., nsteps] (int64), pure torch."""
        import torch
        from fitq.convert.enc.pmvit import qbytes_ref
        n = states.shape[-1]
        out = torch.empty(*states.shape, self.V, dtype=torch.long, device=states.device)
        for ph in range(self.pm.phases):
            idx = torch.arange(ph, n, self.pm.phases, device=states.device)
            out[..., idx, :] = qbytes_ref(states[..., idx], ph, self.pm)
        return out

    def dequant(self, q: torch.Tensor) -> torch.Tensor:
        """(q - centre) * unit in fp32, matching the encoder's decode."""
        return (q.float() - self.centre) * self.unit

    def describe(self) -> dict:
        sp = spec_path(self.name, self.snapshot)
        d = dict(
            code=self.name, bits=self.bits_per_weight, rate=self.rate, kind=self.kind, effort=self.effort,
            keep=self.keep, unit=self.unit, centre=self.centre, end=self.end, L=self.L, kS=self.kS, V=self.V,
            role=self.info["role"], spec=f"fitq/format/specs/{sp.parent.name}/{sp.name}",
            spec_sha256=spec_sha(self.name, self.snapshot),
        )
        d.update(mode=self.pm.mode, kernel=self.kernel, kernel_plan=self.pm.kernel_plan())
        if self.starts != 1:
            d["starts"] = int(self.starts)
        if self.std is not None:
            d["effort_std"] = dict(self.std, unit_x=float(self.std.get("unit_x", 1.0)), table_sha256=self.table_sha256)
        if self.setting is not None and self.describes_setting:
            d["setting"] = self.setting
        return d

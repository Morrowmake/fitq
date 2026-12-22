# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Lazy import proxy for optional heavy dependencies (such as ``torch``).

Allows CPU-only CLI commands (``fitq probe``, ``fitq plan``, ``fitq verify``,
``fitq convert --help``) to run cleanly with NumPy + safetensors alone, while
giving an actionable install hint if a PyTorch-requiring path is invoked without
PyTorch installed.
"""
from __future__ import annotations

import importlib
from typing import Any

TORCH_INSTALL_HINT = (
    "Install PyTorch with: pip install -e '.[cuda]' (NVIDIA CUDA / AMD ROCm) "
    "or pip install -e '.[mps]' (Apple Silicon)."
)


class LazyModule:
    """Defer importing ``module_name`` until an attribute is accessed."""

    def __init__(self, module_name: str, *, install_hint: str | None = None) -> None:
        self._module_name = module_name
        self._install_hint = install_hint
        self._mod: Any = None

    def _load(self) -> Any:
        if self._mod is None:
            try:
                self._mod = importlib.import_module(self._module_name)
            except ImportError as exc:
                hint = f" {self._install_hint}" if self._install_hint else ""
                raise ImportError(
                    f"Missing optional dependency {self._module_name!r}.{hint}"
                ) from exc
        return self._mod

    def __getattr__(self, name: str) -> Any:
        return getattr(self._load(), name)

    def __repr__(self) -> str:
        state = "loaded" if self._mod is not None else "lazy"
        return f"<LazyModule {self._module_name!r} ({state})>"


def lazy_torch() -> Any:
    """Return a lazy proxy for ``torch``."""
    return LazyModule("torch", install_hint=TORCH_INSTALL_HINT)


def lazy_torch_nn() -> Any:
    """Return a lazy proxy for ``torch.nn``."""
    return LazyModule("torch.nn", install_hint=TORCH_INSTALL_HINT)


def lazy_torch_functional() -> Any:
    """Return a lazy proxy for ``torch.nn.functional``."""
    return LazyModule("torch.nn.functional", install_hint=TORCH_INSTALL_HINT)

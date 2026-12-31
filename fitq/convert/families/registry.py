# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Zero-torch AST family auto-discovery registry, router registry, and dynamic adapter loader."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any, Callable

# architecture.code_path -> (module, class), populated by AST scan + @register_family + entry points.
CODE_PATHS: dict[str, tuple[str, str]] = {}
_FAMILY_CLASSES: dict[str, type] = {}
ROUTER_FUNCTIONS: dict[str, Callable] = {}
ROUTER_CONTRACTS: dict[str, dict[str, Any]] = {}
_FAMILIES_SCANNED = False
_ENTRYPOINTS_LOADED = False


def register_code_path(code_path: str, module: str, cls_name: str) -> None:
    """Register a model-family adapter class for ``architecture.code_path``."""
    CODE_PATHS[str(code_path)] = (str(module), str(cls_name))


def register_router(name: str, *, contract: dict[str, Any] | None = None):
    """Decorator registering a pinned MoE router function under ``ROUTER_FUNCTIONS[name]``."""
    def _wrap(fn):
        ROUTER_FUNCTIONS[str(name)] = fn
        if contract is not None:
            meta = dict(contract)
            ROUTER_CONTRACTS[str(name)] = meta
            setattr(fn, "_router_choice_contract", meta)
        return fn
    return _wrap


def register_family(code_path: str):
    """Decorator registering a model-family adapter class for ``architecture.code_path``."""
    def _wrap(cls):
        cls.CODE_PATH = str(code_path)
        _FAMILY_CLASSES[str(code_path)] = cls
        register_code_path(str(code_path), cls.__module__, cls.__name__)
        return cls
    return _wrap


def _scan_file_for_register_family(py_path: Path, mod: str) -> None:
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            fn = dec.func
            fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fname == "register_family" and dec.args:
                arg0 = dec.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and arg0.value:
                    CODE_PATHS[arg0.value] = (mod, node.name)


def discover_family_code_paths(force: bool = False) -> dict[str, tuple[str, str]]:
    """Discover ``@register_family("...")`` adapters under ``fitq/convert/families/*.py`` without importing torch."""
    global _FAMILIES_SCANNED
    if _FAMILIES_SCANNED and not force:
        return CODE_PATHS
    fam_dir = Path(__file__).resolve().parent
    if fam_dir.is_dir():
        for py_path in sorted(fam_dir.glob("*.py")):
            if py_path.name.startswith("_") or py_path.stem in ("base", "registry"):
                continue
            _scan_file_for_register_family(py_path, f"fitq.convert.families.{py_path.stem}")
    _FAMILIES_SCANNED = True
    return CODE_PATHS


def _load_external_family_entrypoints() -> None:
    """Optionally load third-party ``fitq.families`` entry points (once)."""
    global _ENTRYPOINTS_LOADED
    if _ENTRYPOINTS_LOADED:
        return
    _ENTRYPOINTS_LOADED = True
    try:
        from importlib import metadata as _im
        eps = _im.entry_points(group="fitq.families")
    except Exception:
        return
    for ep in eps:
        try:
            cls = ep.load()
            if isinstance(cls, type) and hasattr(cls, "CODE_PATH"):
                _FAMILY_CLASSES[str(cls.CODE_PATH)] = cls
                register_code_path(str(cls.CODE_PATH), cls.__module__, cls.__name__)
        except Exception:
            continue


def load_arch(
    path,
    device="cuda",
    dtype=None,
    settings=None,
    *,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
    expert_source: str = "auto",
    tap_chunk: int | None = None,
) -> Any:
    """Instantiate the model source for ``path`` using ``settings.architecture.code_path``."""
    import torch
    from fitq.convert.settings import ModelSettings, for_model

    if dtype is None:
        dtype = torch.bfloat16
    st = settings if isinstance(settings, ModelSettings) else for_model(path, settings)
    cp = st.arch["code_path"]
    discover_family_code_paths()
    _load_external_family_entrypoints()
    cls_obj = _FAMILY_CLASSES.get(cp)
    if cls_obj is None:
        if cp not in CODE_PATHS:
            raise ValueError(f"{path}: unknown architecture code_path {cp!r} (known: {sorted(CODE_PATHS)})")
        mod, cls_name = CODE_PATHS[cp]
        cls_obj = getattr(importlib.import_module(mod), cls_name)
    arch = cls_obj(path, device=device, dtype=dtype, settings=st)
    arch.configure_expert_offload(
        mode=offload_experts,
        chunk_size=offload_expert_chunk,
        source=expert_source,
        tap_chunk=tap_chunk,
    )
    return arch

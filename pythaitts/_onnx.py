# -*- coding: utf-8 -*-
"""Shared ONNX Runtime session configuration for all backends."""
from __future__ import annotations

from typing import Optional, Sequence, Union

_GRAPH_LEVELS = {
    "disable": "ORT_DISABLE_ALL",
    "basic": "ORT_ENABLE_BASIC",
    "extended": "ORT_ENABLE_EXTENDED",
    "all": "ORT_ENABLE_ALL",
    "ort_disable_all": "ORT_DISABLE_ALL",
    "ort_enable_basic": "ORT_ENABLE_BASIC",
    "ort_enable_extended": "ORT_ENABLE_EXTENDED",
    "ort_enable_all": "ORT_ENABLE_ALL",
}


def resolve_providers(providers: Optional[Sequence[str]] = None) -> list:
    """Return the execution provider list (CPU-only by default)."""
    if providers:
        return list(providers)
    return ["CPUExecutionProvider"]


def build_session_options(
    ort,
    intra_op_threads: int = 0,
    inter_op_threads: int = 0,
    graph_optimization_level: Optional[Union[str, int]] = None,
):
    """Build ``ort.SessionOptions`` from the common backend knobs."""
    options = ort.SessionOptions()
    if intra_op_threads:
        options.intra_op_num_threads = int(intra_op_threads)
    if inter_op_threads:
        options.inter_op_num_threads = int(inter_op_threads)
    if graph_optimization_level is not None:
        level = graph_optimization_level
        if isinstance(level, str):
            attr = _GRAPH_LEVELS.get(level.strip().lower())
            level = getattr(ort.GraphOptimizationLevel, attr) if attr else level
        options.graph_optimization_level = level
    return options

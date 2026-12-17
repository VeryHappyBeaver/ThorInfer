"""Shared fused three-stage CUDA Graph policy for optimized end-to-end inference."""

import os


def resolve_fused_graph(config=None) -> bool:
    """Resolve the process override, explicit config, then the inference default (enabled)."""
    value = os.environ.get("FUSED_GRAPH")
    if value is None:
        return bool(config.get("fused_graph", True)) if isinstance(config, dict) else True
    if value not in ("0", "1"):
        raise ValueError("FUSED_GRAPH must be 0 or 1")
    return value == "1"

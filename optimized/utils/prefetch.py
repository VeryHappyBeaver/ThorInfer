"""Shared cross-kernel L2 prefetch policy for supported optimized stages."""

import os


def resolve_l2_prefetch(config) -> bool:
    """Resolve the process override, explicit config, then the inference default."""
    value = os.environ.get("L2_PREFETCH")
    if value is None:
        return bool(config.get("l2_prefetch", True))
    if value not in ("0", "1"):
        raise ValueError("L2_PREFETCH must be 0 or 1")
    return value == "1"

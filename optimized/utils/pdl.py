"""Shared PDL launch policy for supported optimized stages."""

import os


def resolve_pdl(config):
    """Resolve the process override, explicit config, then the inference default."""
    value = os.environ.get("PDL")
    if value is None:
        return config.get("pdl", True)
    if value not in ("0", "1"):
        raise ValueError("PDL must be 0 or 1")
    return value == "1"

"""Shared quantization precision policy for optimized stages.

Supports global PRECISION=fp8|nvfp4 (default: fp8) and per-stage overrides
ENCODE_PRECISION / PREFILL_PRECISION / DENOISE_PRECISION.
"""

from __future__ import annotations

import os
from typing import Iterable

VALID_PRECISIONS = ("fp8", "nvfp4")
DEFAULT_PRECISION = "fp8"
PRECISION_ENV_KEYS = ("PRECISION", "ENCODE_PRECISION", "PREFILL_PRECISION", "DENOISE_PRECISION")

SUPPORTED_STAGE_PRECISIONS: dict[str, tuple[str, ...]] = {
    "encode": ("fp8",),
    "prefill": ("fp8", "nvfp4"),
    "denoise": ("fp8", "nvfp4"),
}

PACKED_WEIGHT_SPECS: dict[tuple[str, str], tuple[str, str]] = {
    ("encode", "fp8"): ("encode_opt.safetensors", "encode_static_v2"),
    ("prefill", "fp8"): ("prefill_opt.safetensors", "prefill_static_v1"),
    ("prefill", "nvfp4"): ("prefill_nvfp4_opt.safetensors", "prefill_static_v3"),
    ("denoise", "fp8"): ("denoise_opt.safetensors", "denoise_static_v2"),
    ("denoise", "nvfp4"): ("denoise_nvfp4_opt.safetensors", "denoise_static_v8"),
}


def normalize_precision(raw: str, *, source: str = "PRECISION") -> str:
    """Validate and canonicalize a precision string to 'fp8' or 'nvfp4'."""
    value = str(raw).strip().lower()
    if value not in VALID_PRECISIONS:
        raise ValueError(f"{source} must be one of {VALID_PRECISIONS}, got {raw!r}")
    return value


def resolve_stage_precision(
    stage: str,
    config: dict | None = None,
    *,
    supported: Iterable[str] | None = None,
) -> str:
    """Resolve effective precision for one optimized stage.

    Precedence:
      1. <STAGE>_PRECISION env var (strict: rejected if unsupported by this stage).
      2. PRECISION global env var (validated; falls back to 'fp8' for FP8-only stages).
      3. Explicit config['precision'] (strict: rejected if unsupported by this stage).
      4. Default: 'fp8'.
    """
    if stage not in SUPPORTED_STAGE_PRECISIONS:
        raise ValueError(f"Unknown stage: {stage!r}")
    allowed = tuple(supported) if supported is not None else SUPPORTED_STAGE_PRECISIONS[stage]

    stage_key = f"{stage.upper()}_PRECISION"
    stage_raw = os.environ.get(stage_key)
    if stage_raw is not None:
        value = normalize_precision(stage_raw, source=stage_key)
        if value not in allowed:
            raise ValueError(
                f"{stage} opt_implement supports precision in {allowed}, got {value!r} via {stage_key}"
            )
        return value

    global_raw = os.environ.get("PRECISION")
    if global_raw is not None:
        value = normalize_precision(global_raw, source="PRECISION")
        return value if value in allowed else DEFAULT_PRECISION

    cfg_raw = config.get("precision") if isinstance(config, dict) else None
    if cfg_raw is not None:
        value = normalize_precision(cfg_raw, source=f"{stage} config['precision']")
        if value not in allowed:
            raise ValueError(
                f"{stage} opt_implement supports precision in {allowed}, got {value!r}"
            )
        return value

    return DEFAULT_PRECISION


def resolve_prefill_precision(config: dict | None = None) -> str:
    """Resolve effective precision ('fp8' or 'nvfp4') for optimized prefill."""
    return resolve_stage_precision("prefill", config)


def resolve_denoise_precision(config: dict | None = None) -> str:
    """Resolve effective precision ('fp8' or 'nvfp4') for optimized denoise."""
    return resolve_stage_precision("denoise", config)


def packed_weights_spec(stage: str, precision: str | None = None) -> tuple[str, str]:
    """Return (filename, safetensors_format) for a stage's packed checkpoint."""
    resolved = resolve_stage_precision(stage) if precision is None else normalize_precision(precision)
    key = (stage, resolved)
    if key not in PACKED_WEIGHT_SPECS:
        raise ValueError(f"No packed weight spec registered for stage={stage!r}, precision={resolved!r}")
    return PACKED_WEIGHT_SPECS[key]

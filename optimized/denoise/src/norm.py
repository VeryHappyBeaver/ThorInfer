# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Shared AdaRMSNorm with FP8 quantization (or BF16 final norm) and downstream weight L2 prefetch."""

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import (
    BlockedLayout, SliceLayout, SwizzledSharedLayout,
)

from optimized.denoise.src.constants import SUFFIX_TOKENS


@g.jit
def _norm_kernel(
    Residual, Alpha, Shift, OutputQuantScale, Out, PrefetchWeight,
    EPS: gl.constexpr, PDL: gl.constexpr, PREFETCH_BYTES_PER_CTA: gl.constexpr,
):
    W: gl.constexpr = gl.num_warps()
    FINAL: gl.constexpr = OutputQuantScale is None
    HAS_PREFETCH: gl.constexpr = (PrefetchWeight is not None) and (PREFETCH_BYTES_PER_CTA > 0)
    layout: gl.constexpr = BlockedLayout([1, 1024 // (32 * W)], [1, 32], [W, 1], [1, 0])
    warp = gl.arange(0, W, layout=SliceLayout(1, layout))
    channel = gl.arange(0, 1024 // W, layout=SliceLayout(0, layout))
    col = warp[:, None] * (1024 // W) + channel[None, :]

    alpha = gl.load(Alpha + col)
    shift = gl.load(Shift + col)
    if not FINAL:
        inverse_scale = gl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", constraints="=f,f",
            args=[gl.load(OutputQuantScale)], dtype=gl.float32, is_pure=True, pack=1,
        )
    row = gl.program_id(0)
    if PDL:
        row = gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; griddepcontrol.wait; mov.u32 $0, $1;",
            "=r,r,~{memory}", [row], dtype=gl.int32, is_pure=False, pack=1,
        )
    offset = row * 1024 + col
    x = gl.load(Residual + offset).to(gl.float32)

    # Issue downstream weight L2 prefetch after cold params and residual are in registers.
    if HAS_PREFETCH:
        nbytes = row * 0 + PREFETCH_BYTES_PER_CTA
        gl.inline_asm_elementwise(
            "{ .reg .u32 t; .reg .pred p; mov.u32 t, %tid.x; setp.eq.u32 p, t, 0; "
            "@p cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }",
            constraints="=r,l,r",
            args=[PrefetchWeight + row * PREFETCH_BYTES_PER_CTA, nbytes],
            dtype=gl.int32, is_pure=False, pack=1,
        )

    affine = x * alpha
    squares = x * x
    partial = gl.sum(squares, 1)
    scratch = gl.allocate_shared_memory(
        gl.float32, [W], SwizzledSharedLayout(1, 1, 1, [0]), partial,
    )
    # Replicate the final reduction to avoid a broadcast barrier.
    partial = scratch.load(BlockedLayout([1], [32], [W], [0]))
    rstd = gl.rsqrt(gl.fma(gl.sum(partial, 0), 1.0 / 1024.0, EPS))
    normalized = gl.fma(affine, rstd, shift).to(gl.bfloat16)
    if FINAL:
        gl.store(Out + offset, normalized)
    else:
        quantized = normalized.to(gl.float32) * inverse_scale
        gl.store(Out + offset, quantized.to(gl.float8e4nv))


def adarms_norm(
    residual, alpha, shift, *, output_quant_scale, out, eps, pdl=True,
    prefetch_weight=None, prefetch_bytes_per_cta=0,
):
    """Write BF16 for output_quant_scale=None, otherwise quantize the modulated norm to FP8."""
    if prefetch_weight is not None and prefetch_bytes_per_cta > 0:
        if (
            not prefetch_weight.is_contiguous()
            or prefetch_bytes_per_cta % 16 != 0
            or SUFFIX_TOKENS * prefetch_bytes_per_cta > prefetch_weight.nbytes
        ):
            raise ValueError(
                f"Invalid L2 prefetch config: bytes_per_cta={prefetch_bytes_per_cta}, "
                f"weight nbytes={prefetch_weight.nbytes}"
            )
    else:
        prefetch_weight = None
        prefetch_bytes_per_cta = 0
    _norm_kernel[(SUFFIX_TOKENS,)](
        residual, alpha, shift, output_quant_scale, out, prefetch_weight,
        eps, pdl, prefetch_bytes_per_cta,
        num_warps=8, enable_fp_fusion=False, launch_pdl=pdl,
    )

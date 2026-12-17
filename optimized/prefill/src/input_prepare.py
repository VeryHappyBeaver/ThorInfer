# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""First-layer prefix input preparation: RoPE position IDs, BF16 residual, and FP8 RMSNorm."""

import triton
import triton.language as tl

from optimized.prefill.src.constants import HIDDEN_SIZE
from optimized.prefill.src.rms_norm import rms_norm_row_fp8, wait_norm_row


@triton.jit
def _input_kernel(
    Input, NormGamma, PadMask, InputQuantInvScale,
    Positions, Residual, Normalized,
    LENGTH: tl.constexpr, MASK_BLOCK: tl.constexpr,
    ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr, GAMMA_STRIDE: tl.constexpr,
    EPS: tl.constexpr, PDL: tl.constexpr, HIDDEN_SIZE: tl.constexpr = HIDDEN_SIZE,
):
    row = tl.program_id(0)
    if PDL:
        row = wait_norm_row(row)
    col = tl.arange(0, HIDDEN_SIZE)
    x_bf16 = tl.load(Input + row * ROW_STRIDE + col * COL_STRIDE).to(tl.bfloat16)
    gamma = tl.load(NormGamma + col * GAMMA_STRIDE)
    quantized = rms_norm_row_fp8(x_bf16, gamma, tl.load(InputQuantInvScale), EPS)
    tl.store(Residual + row * HIDDEN_SIZE + col, x_bf16)
    tl.store(Normalized + row * HIDDEN_SIZE + col, quantized)

    if row == 0:
        token = tl.arange(0, MASK_BLOCK)
        valid = token < LENGTH
        pad = tl.load(PadMask + token, valid, 0).to(tl.int32)
        tl.store(Positions + token, tl.cumsum(pad, 0) - 1, valid)


def prepare_prefix_input(
    prefix_embs, norm_gamma, pad_mask, *,
    output_quant_inv_scale, position_ids, residual_bf16, normalized_fp8, eps, pdl=True,
):
    """Write per-call RoPE positions, BF16 residual and first-layer FP8 input."""
    _, length, width = prefix_embs.shape
    assert width == HIDDEN_SIZE
    _input_kernel[(length,)](
        prefix_embs, norm_gamma, pad_mask, output_quant_inv_scale,
        position_ids, residual_bf16, normalized_fp8,
        length, triton.next_power_of_2(length),
        prefix_embs.stride(1), prefix_embs.stride(2), norm_gamma.stride(0), eps, pdl,
        num_warps=4, enable_fp_fusion=True, launch_pdl=pdl,
    )

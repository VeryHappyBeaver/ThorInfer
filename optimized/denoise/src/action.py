# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Action input projection and fused output projection with Euler update."""

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from optimized.denoise.src.constants import SUFFIX_TOKENS


@triton.jit
def _action_in(Input, Weight, Bias, Residual, PDL: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    k = tl.arange(0, 32)
    weight = tl.load(Weight + col[:, None] * 32 + k).to(tl.float32)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    value = tl.load(Input + row * 32 + k).to(tl.float32)
    accum = tl.sum(weight * value[None, :], 1)
    x = accum + tl.load(Bias + col)
    tl.store(Residual + row * 1024 + col, x.to(tl.bfloat16))


def project_action_input(x, weight, bias, *, out, pdl=True):
    """Project FP32 action tokens with bias and write the BF16 expert input."""
    _action_in[(SUFFIX_TOKENS,)](
        x, weight, bias, out, pdl, num_warps=16, enable_fp_fusion=False, launch_pdl=pdl,
    )


@triton.jit
def _action_out(X, Weight, Bias, State, Dt, Out, PDL: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * 4 + tl.arange(0, 4)
    k = tl.arange(0, 1024)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    x = tl.load(X + token * 1024 + k).to(tl.float32)
    weight = tl.load(Weight + col[:, None] * 1024 + k[None, :]).to(tl.float32)
    accum = tl.sum(weight * x[None, :], 1)
    velocity = accum + tl.load(Bias + col)
    next_x = tl.load(State + token * 32 + col) + tl.load(Dt) * velocity
    tl.store(Out + token * 32 + col, next_x)


def project_action_euler_step(x, weight, bias, state, dt, *, out, pdl=True):
    """Project BF16 hidden states and write the FP32 Euler update to out."""
    _action_out[(SUFFIX_TOKENS, 8)](
        x, weight, bias, state, dt, out, pdl,
        num_warps=4, enable_fp_fusion=False, launch_pdl=pdl,
    )

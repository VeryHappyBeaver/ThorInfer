# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""FP8 split-KV attention merge writing static-scaled FP8 context for O projection."""

import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl

from optimized.denoise.src import constants
from optimized.denoise.src.attention import exp_ftz, launch_preencoded_kernel

SUFFIX_TOKENS = gl.constexpr(constants.SUFFIX_TOKENS)
QUERY_ROWS = gl.constexpr(constants.QUERY_ROWS)
PARTIAL_WIDTH = gl.constexpr(constants.PARTIAL_WIDTH)
MAX_OFFSET = gl.constexpr(constants.HEAD_DIM)
SUM_OFFSET = gl.constexpr(constants.HEAD_DIM + 1)


@g.jit
def _merge_split_attention_kernel(
    Partial, InvOS, Out, PDL: gl.constexpr, KV_SPLITS: gl.constexpr, SPLITS_BLOCK: gl.constexpr,
):
    stats: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    channels: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [4, 1], [1, 0])
    tile = gl.program_id(0)
    if PDL:
        tile = gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; griddepcontrol.wait; mov.u32 $0, $1;",
            "=r,r,~{memory}", [tile], dtype=gl.int32, is_pure=False, pack=1,
        )
    rows = tile * 4 + gl.arange(0, 4, layout=gl.SliceLayout(1, stats))
    splits = gl.arange(0, SPLITS_BLOCK, layout=gl.SliceLayout(0, stats))
    base = (rows[:, None] + QUERY_ROWS * splits[None, :]) * PARTIAL_WIDTH
    if SPLITS_BLOCK == KV_SPLITS:
        maxima = gl.load(Partial + base + MAX_OFFSET)
        totals = gl.load(Partial + base + SUM_OFFSET)
    else:
        split_valid = (rows[:, None] < QUERY_ROWS) & (splits[None, :] < KV_SPLITS)
        maxima = gl.load(Partial + base + MAX_OFFSET, split_valid, -float('inf'))
        totals = gl.load(Partial + base + SUM_OFFSET, split_valid, 0.0)
    maximum = gl.max(maxima, 1)
    factors = gl.where(maxima != -float('inf'), exp_ftz(maxima - maximum[:, None]), 0.0)
    denominator = gl.sum(factors * totals, 1)
    inv_denominator = gl.convert_layout(gl.div_rn(1.0, denominator), gl.SliceLayout(1, channels))
    inv_output_scale = gl.load(InvOS)

    rows = gl.convert_layout(rows, gl.SliceLayout(1, channels))
    d = gl.arange(0, 256, layout=gl.SliceLayout(0, channels))
    offsets = rows[:, None] * PARTIAL_WIDTH + d[None, :]
    # Preserve left-to-right FP32 accumulation.
    for split in gl.static_range(KV_SPLITS):
        index = gl.full((4, 1), split, gl.int32, layout=stats)
        factor = gl.convert_layout(gl.gather(factors, index, 1), channels)
        weighted = factor * gl.load(Partial + split * (QUERY_ROWS * PARTIAL_WIDTH) + offsets)
        if split == 0:
            value = weighted
        else:
            value = value + weighted

    context = (value * inv_denominator[:, None]).to(gl.bfloat16).to(gl.float32)
    dest = ((rows % SUFFIX_TOKENS) * 2048 + (rows // SUFFIX_TOKENS) * 256)[:, None] + d[None, :]
    gl.store(Out + dest, (context * inv_output_scale).to(gl.float8e4nv))


_merge_plans = {}


def merge_split_attention_fp8(
    split_partials, *, output_quant_inv_scale, out, kv_splits, pdl=True,
):
    """Merge split-KV attention partials and write FP8 context."""
    splits_block = triton.next_power_of_2(kv_splits)
    key = (split_partials.device, int(kv_splits), bool(pdl))
    if key not in _merge_plans:
        merge = _merge_split_attention_kernel.warmup(
            split_partials, output_quant_inv_scale, out, pdl, kv_splits, splits_block,
            grid=(20,), num_warps=4, enable_fp_fusion=False, launch_pdl=pdl,
        )
        merge._init_handles()
        _merge_plans[key] = merge
    launch_preencoded_kernel(_merge_plans[key], (20, 1, 1), (
        split_partials, output_quant_inv_scale, out, pdl, kv_splits, splits_block,
    ))

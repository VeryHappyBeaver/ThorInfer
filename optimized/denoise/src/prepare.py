# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Prefix KV FP8 quantization and shared suffix RoPE table preparation."""

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from optimized.denoise.src import constants

SUFFIX_TOKENS = tl.constexpr(constants.SUFFIX_TOKENS)
HEAD_DIM = tl.constexpr(constants.HEAD_DIM)


@triton.jit
def _divide_clamp_fp8_range(value, output_quant_scale):
    # The store performs the FP8 cast.
    value = tl.div_rn(value, output_quant_scale)
    return tl.minimum(448.0, tl.maximum(-448.0, value))


@triton.jit
def _write_suffix_rope(
    Mask, CosTable, SinTable, Cos, Sin, PREFIX_TOKENS: tl.constexpr, MASK_BLOCK: tl.constexpr,
):
    pos = tl.arange(0, MASK_BLOCK)
    count = tl.sum(tl.load(Mask + pos, pos < PREFIX_TOKENS, False).to(tl.int32), 0)
    tokens = tl.arange(0, 16)
    dim = tl.arange(0, 128)
    offset = (count + tokens[:, None]) * 128 + dim[None, :]
    cos = tl.load(CosTable + offset, tokens[:, None] < SUFFIX_TOKENS, 0)
    sin = tl.load(SinTable + offset, tokens[:, None] < SUFFIX_TOKENS, 0)
    tl.store(Cos + tokens[:, None] * 128 + dim[None, :], cos, tokens[:, None] < SUFFIX_TOKENS)
    tl.store(Sin + tokens[:, None] * 128 + dim[None, :], sin, tokens[:, None] < SUFFIX_TOKENS)


@triton.jit
def _prepare_prefix_kernel(
    Keys, Values, Scales, K8, V8, Mask, CosTable, SinTable, Cos, Sin,
    PDL: tl.constexpr, PREFIX_TOKENS: tl.constexpr, JOINT_KV_CAPACITY: tl.constexpr, MASK_BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    key_ptr, value_ptr = Keys[0], Values[0]
    k_scale, v_scale = Scales[0]
    # Prefix layers can occupy separate allocations.
    for i in tl.static_range(1, len(Keys)):
        key_ptr = tl.where(layer == i, Keys[i], key_ptr)
        value_ptr = tl.where(layer == i, Values[i], value_ptr)
        k_scale = tl.where(layer == i, Scales[i][0], k_scale)
        v_scale = tl.where(layer == i, Scales[i][1], v_scale)
    tile = tl.program_id(0)
    column_tiles: tl.constexpr = HEAD_DIM // 32
    row = tile // column_tiles * 32 + tl.arange(0, 32)
    col = tile % column_tiles * 32 + tl.arange(0, 32)
    index = row[:, None] * HEAD_DIM + col[None, :]
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    key = tl.load(key_ptr + index, row[:, None] < PREFIX_TOKENS, 0).to(tl.float32)
    value = tl.load(value_ptr + index, row[:, None] < PREFIX_TOKENS, 0).to(tl.float32)
    output = layer * JOINT_KV_CAPACITY * HEAD_DIM
    tl.store(K8 + output + index, _divide_clamp_fp8_range(key, tl.load(k_scale)))
    tl.store(
        V8 + output + col[None, :] * JOINT_KV_CAPACITY + row[:, None],
        _divide_clamp_fp8_range(value, tl.load(v_scale)),
    )
    # Suffix positions are shared across all steps.
    if (tile == 0) & (layer == 0):
        _write_suffix_rope(Mask, CosTable, SinTable, Cos, Sin, PREFIX_TOKENS, MASK_BLOCK)


def prepare_prefix_kv_and_suffix_rope(
    kv, mask, cos_table, sin_table, *,
    prefix_kv_quant_scales, key_fp8, value_fp8, suffix_cos, suffix_sin,
    prefix_tokens, joint_kv_capacity, pdl=True,
):
    """Quantize each layer's prefix K/V by its scales and write shared suffix RoPE tables."""
    if len(kv) != len(prefix_kv_quant_scales):
        raise ValueError("Prefix KV layer count must match the runner's scales")
    mask_block = triton.next_power_of_2(prefix_tokens)
    tiles_per_layer = (joint_kv_capacity // 32) * (constants.HEAD_DIM // 32)
    _prepare_prefix_kernel[(tiles_per_layer, len(kv))](
        tuple(layer["key"] for layer in kv), tuple(layer["value"] for layer in kv),
        prefix_kv_quant_scales, key_fp8, value_fp8, mask, cos_table, sin_table, suffix_cos, suffix_sin,
        pdl, prefix_tokens, joint_kv_capacity, mask_block,
        num_warps=4, enable_fp_fusion=False, launch_pdl=pdl,
    )

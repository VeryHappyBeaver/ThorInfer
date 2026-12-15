# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""FP16 patch gather and zero-padded patch projection to BF16 residual."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents
from triton.tools.tensor_descriptor import TensorDescriptor

from optimized.encode.src import constants

IMAGE_CHANNELS = tl.constexpr(constants.IMAGE_CHANNELS)
IMAGE_SIZE = tl.constexpr(constants.IMAGE_SIZE)
PATCH_SIZE = tl.constexpr(constants.PATCH_SIZE)
PATCHES_PER_SIDE = tl.constexpr(constants.PATCHES_PER_SIDE)
TOKENS_PER_IMAGE = tl.constexpr(constants.TOKENS_PER_IMAGE)
PATCH_DIM = tl.constexpr(constants.PATCH_DIM)
PADDED_PATCH_DIM = tl.constexpr(constants.PADDED_PATCH_DIM)
HIDDEN_DIM = tl.constexpr(constants.HIDDEN_DIM)


@gluon.jit
def _gather_fp16(Images, Output, IMAGE_COUNT: gl.constexpr, PDL: gl.constexpr):
    # Input layout: contiguous NCHW.
    layout: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [8, 1], [1, 0])
    tile = gl.program_id(0)
    if PDL:
        tile = gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; griddepcontrol.wait; mov.u32 $0, $1;",
            "=r,r,~{memory}", [tile], dtype=gl.int32, is_pure=False, pack=1,
        )
    patch = tile * 8 + gl.arange(0, 8, layout=gl.SliceLayout(1, layout))
    feature = gl.arange(0, 1024, layout=gl.SliceLayout(0, layout))
    image = gl.program_id(1)
    # Padded patch coordinates: [4, 16, 16].
    channel = feature // 256
    y = (feature // 16) % 16
    x = feature % 16
    valid = (channel < IMAGE_CHANNELS) & (y < PATCH_SIZE) & (x < PATCH_SIZE)
    offset = (
        channel[None, :] * (IMAGE_SIZE * IMAGE_SIZE)
        + (patch[:, None] // PATCHES_PER_SIDE * PATCH_SIZE + y[None, :]) * IMAGE_SIZE
        + patch[:, None] % PATCHES_PER_SIDE * PATCH_SIZE
        + x[None, :]
    )
    offset = gl.max_contiguous(offset, [1, 2])
    for i in gl.static_range(IMAGE_COUNT):
        if image == i:
            value = gl.load(Images[i] + offset, valid[None, :], 0).to(gl.float16)
            dst = (
                (image * TOKENS_PER_IMAGE + patch[:, None]) * PADDED_PATCH_DIM
                + channel[None, :] * (PATCH_SIZE * PATCH_SIZE)
                + y[None, :] * PATCH_SIZE
                + x[None, :]
            )
            gl.store(Output + dst, value, valid[None, :])
    pad = gl.arange(0, 64, layout=gl.SliceLayout(0, layout))
    gl.store(
        Output + (image * TOKENS_PER_IMAGE + patch[:, None]) * PADDED_PATCH_DIM + PATCH_DIM + pad[None, :],
        0,
        pad[None, :] < PADDED_PATCH_DIM - PATCH_DIM,
    )


@triton.jit
def _patch_gemm_residual(Patches, Weight, Bias, Position, Residual, PDL: tl.constexpr):
    pid = tl.program_id(0)
    if PDL:
        # Tie the first TMA address to the gather's completion.
        pid = tl.inline_asm_elementwise(
            "griddepcontrol.wait; mov.u32 $0, $1;", "=r,r,~{memory}", [pid],
            dtype=tl.int32, is_pure=False, pack=1,
        )
    m = (pid // 72) * 4 + pid % 4
    n = (pid % 72) // 4
    acc = tl.zeros((64, 64), tl.float32)
    for k in range(10):
        a = Patches.load([m * 64, k * 64])
        b = Weight.load([n * 64, k * 64])
        acc = tl.dot(a, b.T, acc)
    if PDL:
        gdc_launch_dependents()
    rows = m * 64 + tl.arange(0, 64)
    cols = n * 64 + tl.arange(0, 64)
    bias = tl.load(Bias + cols)
    position = tl.load(Position + (rows[:, None] % TOKENS_PER_IMAGE) * HIDDEN_DIM + cols[None, :])
    residual = ((acc + bias[None, :]) + position).to(tl.bfloat16)
    tl.store(Residual + rows[:, None] * HIDDEN_DIM + cols[None, :], residual)


def embed_patches(images, weight, bias, position, *, out, pdl=True):
    """Project gathered FP16 patches and write BF16 embeddings with bias and position."""
    image_count = len(images)
    rows, cols = image_count * constants.TOKENS_PER_IMAGE, constants.PADDED_PATCH_DIM
    patches = torch.empty((rows, cols), device=weight.device, dtype=torch.float16)
    _gather_fp16[(32, image_count)](tuple(images), patches, image_count, pdl, num_warps=8, launch_pdl=pdl)
    a = TensorDescriptor(patches, [rows, cols], [cols, 1], [64, 64])
    b = TensorDescriptor(weight, [constants.HIDDEN_DIM, cols], [cols, 1], [64, 64])
    grid_tiles = (rows // 64) * (constants.HIDDEN_DIM // 64)
    _patch_gemm_residual[(grid_tiles,)](
        a, b, bias, position, out, pdl, num_warps=4, num_stages=2,
        enable_fp_fusion=False, launch_pdl=pdl,
    )

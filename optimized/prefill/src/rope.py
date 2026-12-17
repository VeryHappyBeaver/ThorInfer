# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""RoPE half-dimension rotation, FP8 Q/K/V packing, and BF16 KV cache writeback."""

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from optimized.prefill.src.constants import HEAD_DIM, NUM_Q_HEADS


@triton.jit
def _rotate_halves_bf16(a, b, c, s):
    """Round products and sums separately to BF16."""
    ac = (a * c).to(tl.bfloat16).to(tl.float32)
    bs = ((-b) * s).to(tl.bfloat16).to(tl.float32)
    bc = (b * c).to(tl.bfloat16).to(tl.float32)
    ass = (a * s).to(tl.bfloat16).to(tl.float32)
    a = (ac + bs).to(tl.bfloat16).to(tl.float32)
    b = (bc + ass).to(tl.bfloat16).to(tl.float32)
    return a, b


@triton.jit
def _prepare_qkv(
    X, Positions, Cos, Sin, QQuantInvScale, KQuantInvScale, VQuantInvScale,
    Q, K, V, Key, Value, PDL: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr = HEAD_DIM,
    NUM_Q_HEADS: tl.constexpr = NUM_Q_HEADS,
):
    BLOCK_M: tl.constexpr = 8
    HEADS_PER_GROUP: tl.constexpr = 4
    GROUPS: tl.constexpr = triton.cdiv(NUM_Q_HEADS + 2, HEADS_PER_GROUP)
    if PDL:
        gdc_launch_dependents()
    task = tl.program_id(0)
    row_tile = task // GROUPS
    group = task % GROUPS
    rows = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    half = tl.arange(0, HEAD_DIM // 2)
    valid = rows[:, None] < SEQ_LEN
    kv_offset = rows[:, None] * HEAD_DIM + half[None, :]
    positions = tl.load(Positions + rows, rows < SEQ_LEN, -1)
    table = (positions[:, None] + 1) * (HEAD_DIM // 2) + half[None, :]
    c = tl.load(Cos + table, valid, 0).to(tl.float32)
    s = tl.load(Sin + table, valid, 0).to(tl.float32)
    qs = tl.load(QQuantInvScale)
    ks = tl.load(KQuantInvScale)
    vs = tl.load(VQuantInvScale)
    # Only the projection output needs the PDL wait.
    if PDL:
        gdc_wait()
    for h in tl.static_range(HEADS_PER_GROUP):
        head = group * HEADS_PER_GROUP + h
        if head < NUM_Q_HEADS + 2:
            base = rows[:, None] * ((NUM_Q_HEADS + 2) * HEAD_DIM) + head * HEAD_DIM + half[None, :]
            a = tl.load(X + base, valid, 0).to(tl.float32)
            b = tl.load(X + base + HEAD_DIM // 2, valid, 0).to(tl.float32)
            if head < NUM_Q_HEADS + 1:
                a, b = _rotate_halves_bf16(a, b, c, s)
            if head < NUM_Q_HEADS:
                q_offset = (rows[:, None] * NUM_Q_HEADS + head) * HEAD_DIM + half[None, :]
                tl.store(Q + q_offset, a * qs, valid)
                tl.store(Q + q_offset + HEAD_DIM // 2, b * qs, valid)
            elif head == NUM_Q_HEADS:
                tl.store(Key + kv_offset, a, valid)
                tl.store(Key + kv_offset + HEAD_DIM // 2, b, valid)
                tl.store(K + kv_offset, a * ks, valid)
                tl.store(K + kv_offset + HEAD_DIM // 2, b * ks, valid)
            else:
                tl.store(Value + kv_offset, a, valid)
                tl.store(Value + kv_offset + HEAD_DIM // 2, b, valid)
                tl.store(V + kv_offset, a * vs, valid)
                tl.store(V + kv_offset + HEAD_DIM // 2, b * vs, valid)


@triton.jit
def _prepare_last_kv(
    X, Positions, Cos, Sin, Key, Value, PDL: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr = HEAD_DIM,
):
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    half = tl.arange(0, HEAD_DIM // 2)
    head = tl.program_id(1)
    valid = rows[:, None] < SEQ_LEN
    base = rows[:, None] * (2 * HEAD_DIM) + head * HEAD_DIM + half[None, :]
    if PDL:
        # Terminal KV store: wait only.
        gdc_wait()
    a = tl.load(X + base, valid, 0).to(tl.float32)
    b = tl.load(X + base + HEAD_DIM // 2, valid, 0).to(tl.float32)
    if head == 0:
        positions = tl.load(Positions + rows, rows < SEQ_LEN, -1)
        offset = (positions[:, None] + 1) * (HEAD_DIM // 2) + half[None, :]
        c = tl.load(Cos + offset, valid, 0).to(tl.float32)
        s = tl.load(Sin + offset, valid, 0).to(tl.float32)
        a, b = _rotate_halves_bf16(a, b, c, s)
        dest = Key
    else:
        dest = Value
    offset = rows[:, None] * HEAD_DIM + half[None, :]
    tl.store(dest + offset, a, valid)
    tl.store(dest + offset + HEAD_DIM // 2, b, valid)


def prepare_qkv_and_cache(
    x, positions, cos, sin, *,
    q_quant_inv_scale, k_quant_inv_scale, v_quant_inv_scale, q_fp8, k_fp8, v_fp8, key_cache, value_cache,
    pdl=True,
):
    """Apply RoPE to Q/K, write token-major FP8 attention operands and populate the BF16 KV cache."""
    seq_len = x.shape[0]
    _prepare_qkv[(triton.cdiv(seq_len, 8) * triton.cdiv(NUM_Q_HEADS + 2, 4),)](
        x, positions, cos, sin, q_quant_inv_scale, k_quant_inv_scale, v_quant_inv_scale,
        q_fp8, k_fp8, v_fp8, key_cache, value_cache, pdl, seq_len,
        num_warps=4, enable_fp_fusion=False, launch_pdl=pdl,
    )


def write_final_kv_cache(x, positions, cos, sin, *, key_cache, value_cache, pdl=True):
    """Rotate the final layer's keys and write its BF16 key and value cache."""
    seq_len = x.shape[0]
    _prepare_last_kv[(triton.cdiv(seq_len, 4), 2)](
        x, positions, cos, sin, key_cache, value_cache, pdl, seq_len,
        num_warps=4, enable_fp_fusion=False, launch_pdl=pdl,
    )

# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm with FP8 quantization and fused L2 cache-line discard for dead FFN/QKV buffers."""

import triton
import triton.language as tl

from optimized.prefill.src.constants import FFN_SIZE, HIDDEN_SIZE, QKV_OUT_SIZE

_QKV_ROW_BYTES = QKV_OUT_SIZE * 2  # BF16 = 2 bytes
_QKV_LINES_PER_ROW = _QKV_ROW_BYTES // 128  # 40 lines/row


@triton.jit
def wait_norm_row(row):
    # Keep reused buffer addresses dependent on the PDL wait.
    return tl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; griddepcontrol.wait; mov.u32 $0, $1;",
        constraints="=r,r,~{memory}", args=[row], dtype=tl.int32,
        is_pure=False, pack=1,
    )


@triton.jit
def _discard_l2_128b_uncond(addr):
    # Hardware CCTL.E.RML2: invalidate dead dirty L2 cache line without DRAM writeback.
    return tl.inline_asm_elementwise(
        "discard.global.L2 [$1], 128; mov.u32 $0, 0;",
        constraints="=r,l",
        args=[addr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _discard_l2_128b_pred(addr, pred):
    return tl.inline_asm_elementwise(
        "{ .reg .pred %p; setp.ne.s32 %p, $2, 0; @%p discard.global.L2 [$1], 128; } mov.u32 $0, 0;",
        constraints="=r,l,r",
        args=[addr, pred],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def rms_norm_row_fp8(x, gamma, inverse_scale, EPS: tl.constexpr, HIDDEN_SIZE: tl.constexpr = HIDDEN_SIZE):
    x = x.to(tl.float32)
    variance = tl.sum(x * x, 0) * (1.0 / HIDDEN_SIZE)
    normalized = (x * tl.rsqrt(variance + EPS)) * gamma.to(tl.float32)
    quantized = normalized * inverse_scale
    return quantized.to(tl.float8e4nv)


@triton.jit
def _norm_discard_ffn_kernel(
    Residual, Gamma, InputQuantInvScale, Out, DeadFfnPtr,
    EPS: tl.constexpr, PDL: tl.constexpr,
    FFN_ROW_BYTES: tl.constexpr,
    FFN_LINES_PER_ROW: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr = HIDDEN_SIZE,
):
    row = tl.program_id(0)
    if PDL:
        row = wait_norm_row(row)
    col = tl.arange(0, HIDDEN_SIZE)
    offsets = row * HIDDEN_SIZE + col
    x = tl.load(Residual + offsets)
    gamma = tl.load(Gamma + col)
    inv_scale = tl.load(InputQuantInvScale)
    # Previous layer's FFN activation (FP8: 128 lines/row, NVFP4: 64 lines/row) is dead after FC2.
    line = tl.arange(0, FFN_LINES_PER_ROW)
    addr = DeadFfnPtr.to(tl.int64) + row.to(tl.int64) * FFN_ROW_BYTES + line.to(tl.int64) * 128
    _discard_l2_128b_uncond(addr)
    result = rms_norm_row_fp8(x, gamma, inv_scale, EPS)
    tl.store(Out + offsets, result)


@triton.jit
def _norm_discard_qkv_kernel(
    Residual, Gamma, InputQuantInvScale, Out, QkvBf16Ptr, QkvFp8Ptr,
    EPS: tl.constexpr, PDL: tl.constexpr,
    QKV_FP8_LINES: tl.constexpr,
    QKV_FP8_PER_ROW: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr = HIDDEN_SIZE,
    QKV_ROW_BYTES: tl.constexpr = _QKV_ROW_BYTES,
    QKV_LINES_PER_ROW: tl.constexpr = _QKV_LINES_PER_ROW,
):
    row = tl.program_id(0)
    # qkv_bf16 (dead after RoPE) and qkv_fp8 (dead after Attn) have zero dependency on O;
    # issuing L2 discard before wait_norm_row overlaps with O's epilogue under PDL.
    t = tl.arange(0, 64)
    is_a = t < QKV_LINES_PER_ROW
    idx_b = row * QKV_FP8_PER_ROW + (t - QKV_LINES_PER_ROW)
    is_b = (t >= QKV_LINES_PER_ROW) & (t < QKV_LINES_PER_ROW + QKV_FP8_PER_ROW) & (idx_b < QKV_FP8_LINES)
    addr = tl.where(
        is_a,
        QkvBf16Ptr.to(tl.int64) + row.to(tl.int64) * QKV_ROW_BYTES + t.to(tl.int64) * 128,
        QkvFp8Ptr.to(tl.int64) + idx_b.to(tl.int64) * 128,
    )
    _discard_l2_128b_pred(addr, (is_a | is_b).to(tl.int32))
    if PDL:
        row = wait_norm_row(row)
    col = tl.arange(0, HIDDEN_SIZE)
    offsets = row * HIDDEN_SIZE + col
    x = tl.load(Residual + offsets)
    gamma = tl.load(Gamma + col)
    result = rms_norm_row_fp8(x, gamma, tl.load(InputQuantInvScale), EPS)
    tl.store(Out + offsets, result)


def rms_norm_quantize_discard_ffn(
    residual, gamma, *, output_quant_inv_scale, out, dead_ffn, eps, pdl=True,
):
    """Apply RMSNorm+FP8 quantize while discarding dead FFN (FP8 or NVFP4) dirty lines from L2."""
    seq_len = residual.shape[0]
    assert dead_ffn.data_ptr() % 128 == 0 and dead_ffn.is_contiguous()
    assert dead_ffn.ndim == 2 and dead_ffn.shape[0] >= seq_len
    row_bytes = dead_ffn.shape[1] * dead_ffn.element_size()
    assert row_bytes in (FFN_SIZE, FFN_SIZE // 2) and row_bytes % 128 == 0
    _norm_discard_ffn_kernel[(seq_len,)](
        residual, gamma, output_quant_inv_scale, out, dead_ffn,
        eps, pdl, row_bytes, row_bytes // 128,
        num_warps=4, enable_fp_fusion=True, launch_pdl=pdl,
    )


def rms_norm_quantize_discard_qkv(
    residual, gamma, *, output_quant_inv_scale, out, qkv_bf16, qkv_fp8, eps, pdl=True,
):
    """Apply RMSNorm+FP8 quantize while discarding dead qkv_bf16 and qkv_fp8 dirty lines from L2."""
    seq_len = residual.shape[0]
    qkv_fp8_bytes = qkv_fp8.numel() * qkv_fp8.element_size()
    assert qkv_bf16.data_ptr() % 128 == 0 and qkv_fp8.data_ptr() % 128 == 0
    assert (qkv_bf16.numel() * qkv_bf16.element_size()) == seq_len * _QKV_ROW_BYTES
    assert qkv_fp8_bytes % 128 == 0
    qkv_fp8_lines = qkv_fp8_bytes // 128
    qkv_fp8_per_row = (qkv_fp8_lines + seq_len - 1) // seq_len
    assert _QKV_LINES_PER_ROW + qkv_fp8_per_row <= 64
    _norm_discard_qkv_kernel[(seq_len,)](
        residual, gamma, output_quant_inv_scale, out, qkv_bf16, qkv_fp8,
        eps, pdl, qkv_fp8_lines, qkv_fp8_per_row,
        num_warps=4, enable_fp_fusion=True, launch_pdl=pdl,
    )

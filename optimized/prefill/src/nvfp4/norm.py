# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Fused Prefill post-LN RMSNorm + RHT-16 + online dynamic per-token NVFP4 quantize + L2 discard(qkv)."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32, Int32, Int64, Uint32
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from optimized.prefill.src.constants import HIDDEN_SIZE, QKV_OUT_SIZE, RHT16_SIGNS
from optimized.prefill.src.cute_utils import (
    RN,
    discard_l2_128b,
    load_v4_u32,
    make_fake_tensor_like,
    store_u32x2_global,
)

_QKV_ROW_BYTES = QKV_OUT_SIZE * 2  # 2560 * 2 = 5120 B = 40 lines/row
_QKV_LINES_PER_ROW = _QKV_ROW_BYTES // 128  # 40
_QKV_FP8_LINES_PER_ROW = QKV_OUT_SIZE // 128  # 2560 / 128 = 20
_K_BLOCKS = HIDDEN_SIZE // 16  # 128
_REST_K = _K_BLOCKS // 4  # 32


@dsl_user_op
def _unpack_bf16x2_to_f32(word_u32, *, loc=None, ip=None):
    """Unpack packed bf16x2 (low 16b = even, high 16b = odd) into two FP32 values."""
    res_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    vals = llvm.inline_asm(
        res_ty,
        [Uint32(word_u32).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 lo, hi;\n"
        "  shl.b32 lo, $2, 16;\n"
        "  and.b32 hi, $2, 0xffff0000;\n"
        "  mov.b32 $0, lo;\n"
        "  mov.b32 $1, hi;\n"
        "}",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), vals, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), vals, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _unpack_f16x2_to_f32(word_u32, *, loc=None, ip=None):
    """Unpack packed f16x2 (low 16b = even, high 16b = odd) into two FP32 values."""
    res_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    vals = llvm.inline_asm(
        res_ty,
        [Uint32(word_u32).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b16 h0, h1;\n"
        "  mov.b32 {h0, h1}, $2;\n"
        "  cvt.f32.f16 $0, h0;\n"
        "  cvt.f32.f16 $1, h1;\n"
        "}",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), vals, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), vals, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _cvt_f32x8_to_e2m1x8_u32(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """Pack 8 FP32 values into 8 E2M1 nibbles (uint32) via chained HW F2FP."""
    args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)]
    res = llvm.inline_asm(
        T.i32(),
        args,
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n"
        "  mov.b32 $0, {b0, b1, b2, b3};\n"
        "}",
        "=r,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@cute.jit
def _apply_rht16_inplace(vec_reg):
    """Apply fixed RHT-16 sign flips and 4-stage H_16 butterfly in place; return block amax."""
    for j in cutlass.range_constexpr(16):
        if cutlass.const_expr(RHT16_SIGNS[j] < 0):
            vec_reg[j] = Float32(0.0) - vec_reg[j]
    for stage in cutlass.range_constexpr(4):
        half = 1 << stage
        step = half << 1
        for grp in cutlass.range_constexpr(16 // step):
            bi = grp * step
            for off in cutlass.range_constexpr(half):
                va = vec_reg[bi + off]
                vb = vec_reg[bi + off + half]
                vec_reg[bi + off] = va + vb
                vec_reg[bi + off + half] = va - vb
    blk_amax = Float32(0.0)
    for j in cutlass.range_constexpr(16):
        av = cute.math.abs(vec_reg[j])
        if av > blk_amax:
            blk_amax = av
    return blk_amax


class PrefillPostLNNVFP4Kernel:
    """Grid=(seq_len,), Block=(128,): pre-PDL QKV L2 discard + RMSNorm + RHT-16 + dynamic per-token NVFP4.

    Writes panel-batched BlockScaledBasicChunk(16) SFB via 32-bit coalesced stores for both
    img2 (panel_n=240) and img3 (panel_n=128).
    """

    def __init__(self, *, seq_len: int, panel_n: int, eps: float, pdl: bool):
        self.seq_len = int(seq_len)
        self.panel_n = int(panel_n)
        self.panel_m_pad = ((self.panel_n + 127) // 128) * 128
        self.panel_sfb_u32_stride = (self.panel_m_pad * _K_BLOCKS) // 4
        self.eps = float(eps)
        self.pdl = bool(pdl)

    @cute.jit
    def __call__(
        self,
        residual: cute.Tensor,
        gamma: cute.Tensor,
        out_fp4_u32: cute.Tensor,
        out_sfb_u32: cute.Tensor,
        out_x_gs: cute.Tensor,
        qkv_bf16: cute.Tensor,
        qkv_fp8: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual, gamma, out_fp4_u32, out_sfb_u32, out_x_gs, qkv_bf16, qkv_fp8,
        ).launch(
            grid=(self.seq_len, 1, 1),
            block=(128, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Tensor,
        gamma: cute.Tensor,
        out_fp4_u32: cute.Tensor,
        out_sfb_u32: cute.Tensor,
        out_x_gs: cute.Tensor,
        qkv_bf16: cute.Tensor,
        qkv_fp8: cute.Tensor,
    ):
        @cute.struct
        class Storage:
            warp_sums: cute.struct.MemRange[Float32, 4]
            warp_max: cute.struct.MemRange[Float32, 4]

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        scratch = storage.warp_sums.get_tensor(cute.make_layout((4,)))
        wmax_smem = storage.warp_max.get_tensor(cute.make_layout((4,)))

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32

        # 1. Pre-PDL dead QKV L2 discard (overlaps O projection epilogue under PDL).
        if tid < _QKV_LINES_PER_ROW:
            addr_a = (
                Int64(qkv_bf16.iterator.toint())
                + Int64(row) * Int64(_QKV_ROW_BYTES)
                + Int64(tid) * Int64(128)
            )
            discard_l2_128b(addr_a)
        elif tid < _QKV_LINES_PER_ROW + _QKV_FP8_LINES_PER_ROW:
            line_b = Int64(row) * Int64(_QKV_FP8_LINES_PER_ROW) + Int64(tid - _QKV_LINES_PER_ROW)
            addr_b = Int64(qkv_fp8.iterator.toint()) + line_b * Int64(128)
            discard_l2_128b(addr_b)

        # 2. Preload FP16 gamma (32 bytes = 2 x 128-bit LDG) before PDL wait.
        g_base = Int64(gamma.iterator.toint()) + Int64(tid) * Int64(32)
        gw0, gw1, gw2, gw3 = load_v4_u32(g_base)
        gw4, gw5, gw6, gw7 = load_v4_u32(g_base + Int64(16))

        g_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        g_reg[0], g_reg[1] = _unpack_f16x2_to_f32(gw0)
        g_reg[2], g_reg[3] = _unpack_f16x2_to_f32(gw1)
        g_reg[4], g_reg[5] = _unpack_f16x2_to_f32(gw2)
        g_reg[6], g_reg[7] = _unpack_f16x2_to_f32(gw3)
        g_reg[8], g_reg[9] = _unpack_f16x2_to_f32(gw4)
        g_reg[10], g_reg[11] = _unpack_f16x2_to_f32(gw5)
        g_reg[12], g_reg[13] = _unpack_f16x2_to_f32(gw6)
        g_reg[14], g_reg[15] = _unpack_f16x2_to_f32(gw7)

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # 3. Vectorized 2 x 128-bit BF16 residual load + partial sum-of-squares.
        r_base = (
            Int64(residual.iterator.toint())
            + Int64(row) * Int64(HIDDEN_SIZE * 2)
            + Int64(tid) * Int64(32)
        )
        xw0, xw1, xw2, xw3 = load_v4_u32(r_base)
        xw4, xw5, xw6, xw7 = load_v4_u32(r_base + Int64(16))

        x_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        x_reg[0], x_reg[1] = _unpack_bf16x2_to_f32(xw0)
        x_reg[2], x_reg[3] = _unpack_bf16x2_to_f32(xw1)
        x_reg[4], x_reg[5] = _unpack_bf16x2_to_f32(xw2)
        x_reg[6], x_reg[7] = _unpack_bf16x2_to_f32(xw3)
        x_reg[8], x_reg[9] = _unpack_bf16x2_to_f32(xw4)
        x_reg[10], x_reg[11] = _unpack_bf16x2_to_f32(xw5)
        x_reg[12], x_reg[13] = _unpack_bf16x2_to_f32(xw6)
        x_reg[14], x_reg[15] = _unpack_bf16x2_to_f32(xw7)

        sq_sum = Float32(0.0)
        for j in cutlass.range_constexpr(16):
            v = x_reg[j]
            sq_sum = cute.math.fma(v, v, sq_sum, rounding=RN)

        # 4. 4-warp RMS reduction.
        for off in cutlass.range_constexpr(5):
            sq_sum = sq_sum + cute.arch.shuffle_sync_op(sq_sum, 16 >> off, kind=nvvm.ShflKind.bfly)
        if lane == 0:
            scratch[warp] = sq_sum
        cute.arch.barrier()

        total_sq = (scratch[0] + scratch[1]) + (scratch[2] + scratch[3])
        mean_sq = cute.math.fma(total_sq, Float32(1.0 / float(HIDDEN_SIZE)), Float32(self.eps), rounding=RN)
        rstd = cute.math.rsqrt(mean_sq, fastmath=False)

        # 5. FP32 RMSNorm (exact match to prefill/src/rms_norm.py).
        for j in cutlass.range_constexpr(16):
            x_reg[j] = cute.math.mul(cute.math.mul(x_reg[j], rstd, rounding=RN), g_reg[j], rounding=RN)

        # 6. In-register block-16 RHT (unnormalized by 4x; folded into scale math).
        blk_amax = _apply_rht16_inplace(x_reg)

        # 7. 4-warp per-token amax reduction -> tok_gs.
        w_amax = blk_amax
        for off in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_op(w_amax, 16 >> off, kind=nvvm.ShflKind.bfly)
            if other > w_amax:
                w_amax = other
        if lane == 0:
            wmax_smem[warp] = w_amax
        cute.arch.barrier()

        m01 = wmax_smem[0]
        if wmax_smem[1] > m01:
            m01 = wmax_smem[1]
        m23 = wmax_smem[2]
        if wmax_smem[3] > m23:
            m23 = wmax_smem[3]
        tok_amax = m01
        if m23 > tok_amax:
            tok_amax = m23

        tok_gs = tok_amax / Float32(4.0 * 2688.0)
        if tok_gs < Float32(1.0e-30):
            tok_gs = Float32(1.0e-30)
        if tid == 0:
            out_x_gs[row] = tok_gs

        # 8. Block UE4M3 scale factor + E2M1x16 packing (64-bit vectorized store).
        sf_raw = blk_amax / cute.math.mul(Float32(4.0 * 6.0), tok_gs, rounding=RN)
        if sf_raw > Float32(448.0):
            sf_raw = Float32(448.0)
        sf_e4m3 = sf_raw.to(cutlass.Float8E4M3FN)
        sf_f32 = sf_e4m3.to(Float32)
        inv_denom = Float32(0.0)
        if sf_f32 > Float32(0.0):
            inv_denom = Float32(0.25) / cute.math.mul(sf_f32, tok_gs, rounding=RN)

        q_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for j in cutlass.range_constexpr(16):
            q_reg[j] = cute.math.mul(x_reg[j], inv_denom, rounding=RN)

        p0 = _cvt_f32x8_to_e2m1x8_u32(
            q_reg[0], q_reg[1], q_reg[2], q_reg[3],
            q_reg[4], q_reg[5], q_reg[6], q_reg[7],
        )
        p1 = _cvt_f32x8_to_e2m1x8_u32(
            q_reg[8], q_reg[9], q_reg[10], q_reg[11],
            q_reg[12], q_reg[13], q_reg[14], q_reg[15],
        )
        out_fp4_addr = (
            Int64(out_fp4_u32.iterator.toint())
            + Int64(row) * Int64(HIDDEN_SIZE // 2)
            + Int64(tid) * Int64(8)
        )
        store_u32x2_global(out_fp4_addr, p0, p1)

        # 9. Pack 4 consecutive UE4M3 bytes (tid = 4g..4g+3) into 1 uint32 coalesced SFB write.
        sf_rmem = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float8E4M3FN)
        sf_rmem[0] = sf_e4m3
        b0 = cute.recast_tensor(sf_rmem, cutlass.Uint8)[0].to(Uint32)
        b1 = Uint32(cute.arch.shuffle_sync_op(Int32(b0), 1, kind=nvvm.ShflKind.bfly))
        b2 = Uint32(cute.arch.shuffle_sync_op(Int32(b0), 2, kind=nvvm.ShflKind.bfly))
        b3 = Uint32(cute.arch.shuffle_sync_op(Int32(b1), 2, kind=nvvm.ShflKind.bfly))
        if (lane & 3) == 0:
            sf_u32 = b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))
            panel = row // self.panel_n
            local_row = row - panel * self.panel_n
            sfb_u32_idx = (
                panel * self.panel_sfb_u32_stride
                + ((local_row // 128) * _REST_K + (tid // 4)) * 128
                + (local_row % 32) * 4
                + ((local_row % 128) // 32)
            )
            out_sfb_u32[sfb_u32_idx] = sf_u32


_norm_plans = {}


def post_ln_nvfp4_discard_qkv(
    residual,
    gamma,
    *,
    out_fp4_u8,
    out_sfb,
    out_x_gs,
    qkv_bf16,
    qkv_fp8,
    panel_n: int,
    eps: float,
    pdl: bool = True,
):
    """Apply RMSNorm + RHT-16 + online dynamic per-token NVFP4 quantize while discarding dead QKV L2 lines."""
    seq_len = int(residual.shape[0])
    assert qkv_bf16.data_ptr() % 128 == 0 and qkv_fp8.data_ptr() % 128 == 0
    assert qkv_bf16.numel() * qkv_bf16.element_size() == seq_len * _QKV_ROW_BYTES
    assert qkv_fp8.numel() * qkv_fp8.element_size() == seq_len * (_QKV_FP8_LINES_PER_ROW * 128)
    out_fp4_u32 = out_fp4_u8.view(torch.uint32)
    out_sfb_u32 = out_sfb.view(torch.uint32)
    key = (residual.device, seq_len, int(panel_n), float(eps), bool(pdl))
    if key not in _norm_plans:
        k_obj = PrefillPostLNNVFP4Kernel(
            seq_len=seq_len, panel_n=int(panel_n), eps=float(eps), pdl=bool(pdl),
        )
        _norm_plans[key] = cute.compile(
            k_obj,
            make_fake_tensor_like(residual, cutlass.BFloat16, assumed_align=16),
            make_fake_tensor_like(gamma, cutlass.Float16, assumed_align=16),
            make_fake_tensor_like(out_fp4_u32, cutlass.Uint32, assumed_align=16),
            make_fake_tensor_like(out_sfb_u32, cutlass.Uint32, assumed_align=16),
            make_fake_tensor_like(out_x_gs, cutlass.Float32),
            make_fake_tensor_like(qkv_bf16, cutlass.BFloat16, assumed_align=16),
            make_fake_tensor_like(qkv_fp8, cutlass.Float8E4M3FN, assumed_align=16),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _norm_plans[key](
        residual, gamma, out_fp4_u32, out_sfb_u32, out_x_gs, qkv_bf16, qkv_fp8,
    )

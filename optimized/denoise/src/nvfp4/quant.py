# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Shared SM110 NVFP4 RHT-16/quantization device helpers and standalone K=4096 quantizer."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32, Uint32
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from optimized.denoise.src.constants import RHT16_SIGNS, SUFFIX_TOKENS
from optimized.denoise.src.cute_utils import RN, make_fake_tensor_like


@dsl_user_op
def cvt_f32x8_to_e2m1x8_u32(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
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
def apply_rht16_inplace(vec_reg):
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


@cute.jit
def quantize_block_to_nvfp4(
    vec_reg,
    blk_amax,
    wmax_smem,
    *,
    row,
    k_blk,
    tid,
    warp,
    lane,
    num_warps: cutlass.Constexpr[int],
    hadamard_scale: cutlass.Constexpr[float],
    out_fp4_u32,
    out_sfb,
    out_x_gs,
):
    """Reduce per-token amax across CTA warps and write packed E2M1x8, BlockScaled SFB, and x_gs."""
    w_amax = blk_amax
    for off in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_op(w_amax, 16 >> off, kind=nvvm.ShflKind.bfly)
        if other > w_amax:
            w_amax = other
    if lane == 0:
        wmax_smem[warp] = w_amax
    cute.arch.barrier()

    tok_amax = wmax_smem[0]
    for w in cutlass.range_constexpr(1, num_warps):
        mw = wmax_smem[w]
        if mw > tok_amax:
            tok_amax = mw

    # Fold unnormalized H_16 factor (hadamard_scale=4.0 or pre-scaled 1.0) into tok_gs / sf / inv_denom.
    tok_gs = tok_amax / Float32(hadamard_scale * 2688.0)
    if tok_gs < Float32(1.0e-30):
        tok_gs = Float32(1.0e-30)
    if tid == 0:
        out_x_gs[row] = tok_gs

    sf_raw = blk_amax / cute.math.mul(Float32(hadamard_scale * 6.0), tok_gs, rounding=RN)
    if sf_raw > Float32(448.0):
        sf_raw = Float32(448.0)
    sf_e4m3 = sf_raw.to(cutlass.Float8E4M3FN)
    sf_f32 = sf_e4m3.to(Float32)
    inv_denom = Float32(0.0)
    if sf_f32 > Float32(0.0):
        inv_denom = Float32(1.0 / hadamard_scale) / cute.math.mul(sf_f32, tok_gs, rounding=RN)

    q_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
    for j in cutlass.range_constexpr(16):
        q_reg[j] = cute.math.mul(vec_reg[j], inv_denom, rounding=RN)

    out_fp4_u32[row, k_blk * 2] = cvt_f32x8_to_e2m1x8_u32(
        q_reg[0], q_reg[1], q_reg[2], q_reg[3],
        q_reg[4], q_reg[5], q_reg[6], q_reg[7],
    )
    out_fp4_u32[row, k_blk * 2 + 1] = cvt_f32x8_to_e2m1x8_u32(
        q_reg[8], q_reg[9], q_reg[10], q_reg[11],
        q_reg[12], q_reg[13], q_reg[14], q_reg[15],
    )
    # Direct BlockScaledBasicChunk(16) SFB write (row < 10 < 32).
    sfb_idx = (k_blk // 4) * 512 + row * 16 + (k_blk % 4)
    out_sfb[sfb_idx] = sf_e4m3


class QuantNVFP4Kernel:
    """Grid=(10,), Block=(256,): in-register 16-pt RHT + online dynamic per-token NVFP4 over K=4096."""

    def __init__(self, *, pdl: bool = True):
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        in_f32: cute.Tensor,
        out_fp4_u32: cute.Tensor,
        out_sfb: cute.Tensor,
        out_x_gs: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(in_f32, out_fp4_u32, out_sfb, out_x_gs).launch(
            grid=(SUFFIX_TOKENS, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        in_f32: cute.Tensor,
        out_fp4_u32: cute.Tensor,
        out_sfb: cute.Tensor,
        out_x_gs: cute.Tensor,
    ):
        @cute.struct
        class Storage:
            warp_max: cute.struct.MemRange[Float32, 8]

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        wmax_smem = storage.warp_max.get_tensor(cute.make_layout((8,)))

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        base_col = tid * 16

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        v_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for j in cutlass.range_constexpr(16):
            v_reg[j] = in_f32[row, base_col + j]

        blk_amax = apply_rht16_inplace(v_reg)
        quantize_block_to_nvfp4(
            v_reg, blk_amax, wmax_smem,
            row=row, k_blk=tid, tid=tid, warp=warp, lane=lane,
            num_warps=8, hadamard_scale=4.0,
            out_fp4_u32=out_fp4_u32, out_sfb=out_sfb, out_x_gs=out_x_gs,
        )


_quant_nvfp4_plans = {}


def quant_f32_to_nvfp4(in_f32, *, out_fp4_u8, out_sfb, out_x_gs, pdl=True):
    """Apply in-register RHT-16 and online dynamic per-token NVFP4 quantization over [10, 4096]."""
    out_fp4_u32 = out_fp4_u8.view(torch.uint32)
    key = (in_f32.device, bool(pdl))
    if key not in _quant_nvfp4_plans:
        k_obj = QuantNVFP4Kernel(pdl=bool(pdl))
        _quant_nvfp4_plans[key] = cute.compile(
            k_obj,
            make_fake_tensor_like(in_f32, cutlass.Float32),
            make_fake_tensor_like(out_fp4_u32, cutlass.Uint32, assumed_align=16),
            make_fake_tensor_like(out_sfb, cutlass.Float8E4M3FN),
            make_fake_tensor_like(out_x_gs, cutlass.Float32),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _quant_nvfp4_plans[key](in_f32, out_fp4_u32, out_sfb, out_x_gs)

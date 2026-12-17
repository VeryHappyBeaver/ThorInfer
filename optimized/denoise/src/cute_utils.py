# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Shared CuTe DSL primitives, fake-tensor builders, and epilogue helpers for denoise."""

import cutlass
from cutlass import Float32, Int32, Int64
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

RN = cute.math.RoundingMode.NEAREST_EVEN


class WarpGroupBarrier(pipeline.NamedBarrier):
    """Unaligned barrier for a subset of CTA warps."""

    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None):
        nvvm.barrier_cta_sync(
            Int32(self.barrier_id).ir_value(loc=loc, ip=ip),
            thread_count=Int32(self.num_threads).ir_value(loc=loc, ip=ip),
            aligned=False, loc=loc, ip=ip,
        )


def make_fake_tensor_like(tensor, dtype, *, assumed_align=None):
    """Create a CuTe fake tensor mirroring shape, stride, and alignment of a PyTorch tensor."""
    align = (4 if dtype == cutlass.Float32 else 16) if assumed_align is None else assumed_align
    return cute.runtime.make_fake_tensor(
        dtype, tensor.shape, stride=tensor.stride(), assumed_align=align,
    )


@dsl_user_op
def bulk_prefetch_l2(addr_i64, nbytes, *, loc=None, ip=None):
    """Issue an asynchronous global-to-L2 bulk prefetch hint."""
    llvm.inline_asm(
        T.i32(),
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0;",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def encode_fp8(value, inv_scale):
    """Scale a value by inv_scale in FP32 and saturate-round to E4M3FN."""
    encoded = cute.math.mul(value.to(Float32), inv_scale, rounding=RN)
    return encoded.to(cutlass.Float8E4M3FN)


@cute.jit
def rope_bf16_to_fp8(val_lo, val_hi, factor_lo, factor_hi, c, s, inv_scale):
    """Dequantize a RoPE pair to BF16, apply exact BF16-rounded rotation, and quantize to FP8."""
    a = cute.math.mul(val_lo, factor_lo, rounding=RN).to(cutlass.BFloat16)
    b = cute.math.mul(val_hi, factor_hi, rounding=RN).to(cutlass.BFloat16)
    af, bf = a.to(Float32), b.to(Float32)
    ac = cute.math.mul(af, c, rounding=RN).to(cutlass.BFloat16).to(Float32)
    # Use 0 - b to preserve signed-zero behavior.
    negative_b = cute.math.sub(Float32(0.0), bf)
    bs = cute.math.mul(negative_b, s, rounding=RN).to(cutlass.BFloat16).to(Float32)
    bc = cute.math.mul(bf, c, rounding=RN).to(cutlass.BFloat16).to(Float32)
    as_term = cute.math.mul(af, s, rounding=RN).to(cutlass.BFloat16).to(Float32)
    lo = cute.math.add(ac, bs, rounding=RN).to(cutlass.BFloat16)
    hi = cute.math.add(bc, as_term, rounding=RN).to(cutlass.BFloat16)
    return encode_fp8(lo, inv_scale), encode_fp8(hi, inv_scale)


@cute.jit
def geglu_f32(gate, up):
    """Exact FP32 tanh-GELU(gate) * up with round-to-nearest-even arithmetic."""
    cube = cute.math.mul(cute.math.mul(gate, gate, rounding=RN), gate, rounding=RN)
    inner = cute.math.mul(
        Float32(0.7978845608028654),
        cute.math.add(
            gate, cute.math.mul(Float32(0.044715), cube, rounding=RN),
            rounding=RN,
        ), rounding=RN,
    )
    tanh = cute.math.tanh(inner, fastmath=False, approx=False)
    gelu = cute.math.mul(
        cute.math.mul(Float32(0.5), gate, rounding=RN),
        cute.math.add(Float32(1.0), tanh, rounding=RN),
        rounding=RN,
    )
    return cute.math.mul(gelu, up, rounding=RN)


@cute.jit
def tail_accumulator(v0, v1, v2, v3, quarter):
    """Route tail tokens 8 and 9 from lane-0 holders across all four SIMD quarters."""
    token9 = cute.arch.shuffle_sync_op(v3, 1, kind=nvvm.ShflKind.bfly)
    second = v2
    if quarter % 2 == 1:
        second = token9
    result = cute.arch.shuffle_sync_op(second, 2, kind=nvvm.ShflKind.bfly)
    first_token9 = cute.arch.shuffle_sync_op(v1, 1, kind=nvvm.ShflKind.bfly)
    if quarter == 0:
        result = v0
    elif quarter == 1:
        result = first_token9
    return result

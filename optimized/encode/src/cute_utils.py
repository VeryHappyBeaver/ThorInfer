# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Shared CuTe DSL primitives and linear compilation helpers for encode."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.pipeline as pipeline


@dsl_user_op
def fp8x2(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    # Reversed PTX inputs give [a, b] byte order.
    return cutlass.Uint16(
        llvm.inline_asm(
            T.i16(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
            "=h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def tanh_f32(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class WarpGroupBarrier(pipeline.NamedBarrier):
    """Unaligned barrier for a subset of CTA warps."""

    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None):
        nvvm.barrier_cta_sync(
            cutlass.Int32(self.barrier_id).ir_value(loc=loc, ip=ip),
            thread_count=cutlass.Int32(self.num_threads).ir_value(loc=loc, ip=ip),
            aligned=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def arrive(self, *, loc=None, ip=None):
        cute.arch.barrier_arrive(
            barrier_id=self.barrier_id,
            number_of_threads=self.num_threads,
            aligned=False,
            loc=loc,
            ip=ip,
        )


def compile_linear(kernel, x, weight, bias, dequant_scale, out, output_inv=None):
    """Compile a CuTe FP8 linear kernel with bias, per-channel dequant scale, and optional FP8 output scale."""
    args = [
        cute.runtime.make_fake_tensor(
            cutlass.Float8E4M3FN, tensor.shape, stride=tensor.stride(), assumed_align=16,
        )
        for tensor in (x, weight)
    ]
    args += [from_dlpack(tensor, assumed_align=16) for tensor in (bias, dequant_scale)]
    args.append(
        cute.runtime.make_fake_tensor(
            kernel.output_type, out.shape, stride=out.stride(), assumed_align=16,
        )
    )
    if output_inv is not None:
        args.append(from_dlpack(output_inv, assumed_align=16))
    return cute.compile(
        kernel,
        *args,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )

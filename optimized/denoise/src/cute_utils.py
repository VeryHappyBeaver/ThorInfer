# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Shared CuTe DSL primitives and fake-tensor helpers for denoise."""

import cutlass
from cutlass import Int32, Int64
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

RN = cute.math.RoundingMode.NEAREST_EVEN


class UnalignedNamedBarrier(pipeline.NamedBarrier):
    """Unaligned named barrier for warp-specialized CTA subsets."""

    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None):
        nvvm.barrier_cta_sync(
            Int32(self.barrier_id).ir_value(loc=loc, ip=ip),
            thread_count=Int32(self.num_threads).ir_value(loc=loc, ip=ip),
            aligned=False, loc=loc, ip=ip,
        )


def make_fake_tensor_like(tensor, dtype):
    """Create a CuTe fake tensor mirroring shape, stride, and alignment of a PyTorch tensor."""
    return cute.runtime.make_fake_tensor(
        dtype, tensor.shape, stride=tensor.stride(),
        assumed_align=4 if dtype == cutlass.Float32 else 16,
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

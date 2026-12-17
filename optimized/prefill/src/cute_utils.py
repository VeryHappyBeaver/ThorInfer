# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Shared CuTe DSL primitives, PTX helpers, fake-tensor builders, and dual-stream dispatch for prefill."""

import cutlass
from cutlass import Float32, Int32, Int64, Uint32
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

RN = cute.math.RoundingMode.NEAREST_EVEN


class WarpGroupBarrier(pipeline.NamedBarrier):
    """Unaligned barrier for a subset of CTA warps."""

    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None):
        nvvm.barrier_cta_sync(
            Int32(self.barrier_id).ir_value(loc=loc, ip=ip),
            thread_count=Int32(self.num_threads).ir_value(loc=loc, ip=ip),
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


@dsl_user_op
def evict_first_policy(*, loc=None, ip=None):
    """Create a 100% fractional L2::evict_first TMA cache policy handle."""
    return Int64(
        llvm.inline_asm(
            Int64.mlir_type,
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def tanh_approx(value, *, loc=None, ip=None):
    """Hardware MUFU approximate FP32 tanh."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def discard_l2_128b(addr, *, loc=None, ip=None):
    """Hardware CCTL.E.RML2: invalidate a dead dirty 128B L2 cache line without DRAM writeback."""
    llvm.inline_asm(
        T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "discard.global.L2 [$1], 128; mov.u32 $0, 0;",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load_v4_u32(ptr_i64, *, loc=None, ip=None):
    """Vectorized 128-bit load of four packed uint32 words from global memory."""
    res_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    vals = llvm.inline_asm(
        res_ty,
        [Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), vals, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), vals, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), vals, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), vals, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def store_u32x2_global(ptr_i64, v0, v1, *, loc=None, ip=None):
    """Vectorized 64-bit global store of two packed uint32 words."""
    llvm.inline_asm(
        T.i32(),
        [
            Int64(ptr_i64).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0;",
        "=r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def store_v4_u32_global(ptr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
    """Vectorized 128-bit global store of four packed uint32 words."""
    llvm.inline_asm(
        T.i32(),
        [
            Int64(ptr_i64).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0;",
        "=r,l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def make_fake_tensor_like(tensor, dtype, *, assumed_align=None):
    """Build a CuTe compile-time fake tensor matching a PyTorch tensor's shape and stride."""
    if assumed_align is None:
        assumed_align = 4 if tensor.dtype == torch.float32 else 16
    return cute.runtime.make_fake_tensor(
        dtype,
        tensor.shape,
        stride=tensor.stride(),
        assumed_align=assumed_align,
    )


_side_streams = {}


def run_dual_stream(main_plan, side_plan, *args, device):
    """Co-schedule main and side branches across a shared per-device side stream."""
    if device not in _side_streams:
        _side_streams[device] = (
            torch.cuda.Stream(device=device),
            torch.cuda.Event(),
            torch.cuda.Event(),
        )
    side_stream, fork_event, join_event = _side_streams[device]
    main_stream = torch.cuda.current_stream(device)
    fork_event.record(main_stream)
    main_plan(*args)
    side_stream.wait_event(fork_event)
    with torch.cuda.stream(side_stream):
        side_plan(*args)
        join_event.record(side_stream)
    main_stream.wait_event(join_event)

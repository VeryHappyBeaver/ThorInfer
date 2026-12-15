# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Shared CuTe DSL primitives and dual-stream dispatch helpers for prefill."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import dsl_user_op
import torch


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


@dsl_user_op
def evict_first_policy(*, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            cutlass.Int64.mlir_type,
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


def compile_linear(kernel, tensors, *, fmad):
    """Compile a CuTe linear kernel for four base tensors (plus optional scale)."""
    dtypes = {
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
    }
    args = [
        cute.runtime.make_fake_tensor(
            dtypes[t.dtype],
            t.shape,
            stride=t.stride(),
            assumed_align=4 if t.dtype == torch.float32 else 16,
        )
        for t in tensors
    ]
    return cute.compile(
        kernel,
        *args[:4],
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        *args[4:],
        options="--enable-tvm-ffi" + ("" if fmad else " --ptxas-options=--fmad=false"),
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

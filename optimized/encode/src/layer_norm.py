# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""FP32 LayerNorm statistics and affine with direct FP8 writeback."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op

from optimized.encode.src.constants import HIDDEN_DIM

RN = cute.math.RoundingMode.NEAREST_EVEN


@dsl_user_op
def _wait_row(row, *, loc=None, ip=None):
    # Keep addresses dependent on the PDL wait.
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [row.ir_value(loc=loc, ip=ip)],
            "griddepcontrol.launch_dependents; griddepcontrol.wait; mov.u32 $0, $1;",
            "=r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _LayerNormKernel:
    def __init__(self, num_rows, eps, pdl):
        self.num_blocks = num_rows // 8
        self.eps = eps
        self.pdl = pdl

    @cute.jit
    def __call__(self, residual, weight, bias, inverse_scale, out, stream):
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), residual.element_type, num_bits_per_copy=64,
        )
        threads = cute.make_ordered_layout((8, 32), order=(1, 0))
        values = cute.make_layout((1, 4))
        copy = cute.make_tiled_copy_tv(atom, threads, values)
        self.kernel(residual, weight, bias, inverse_scale, out, copy).launch(
            grid=(self.num_blocks, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, residual, weight, bias, inverse_scale, out, copy: cute.TiledCopy):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl):
            block = _wait_row(block)
        gx = cute.local_tile(residual, (8, HIDDEN_DIM), (block, 0))
        gy = cute.local_tile(out, (8, HIDDEN_DIM), (block, 0))
        param_layout = cute.make_layout((8, HIDDEN_DIM), stride=(0, 1))
        gw = cute.make_tensor(weight.iterator, param_layout)
        gb = cute.make_tensor(bias.iterator, param_layout)
        thread = copy.get_slice(tid)
        tx = thread.partition_S(gx)
        ty = thread.partition_S(gy)
        tw = thread.partition_S(gw)
        tb = thread.partition_S(gb)
        rx = cute.make_rmem_tensor(tx.shape, residual.element_type)
        cute.autovec_copy(tx, rx)
        mean_parts = cute.make_rmem_tensor((4,), cutlass.Float32)
        for lane_value in cutlass.range_constexpr(4):
            mean_parts[lane_value] = rx[lane_value].to(cutlass.Float32)
        for group in cutlass.range_constexpr(1, 9):
            for lane_value in cutlass.range_constexpr(4):
                mean_parts[lane_value] = cute.math.add(
                    mean_parts[lane_value],
                    rx[4 * group + lane_value].to(cutlass.Float32),
                    rounding=RN,
                )
        mean = cute.math.add(
            cute.math.add(mean_parts[0], mean_parts[1], rounding=RN),
            cute.math.add(mean_parts[2], mean_parts[3], rounding=RN),
            rounding=RN,
        )
        for shift in cutlass.range_constexpr(5):
            mean = cute.math.add(mean, cute.arch.shuffle_sync_bfly(mean, 16 >> shift), rounding=RN)
        mean = cute.math.mul(mean, cutlass.Float32(1.0 / HIDDEN_DIM), rounding=RN)
        delta = cute.make_rmem_tensor(tx.shape, cutlass.Float32)
        for i in cutlass.range_constexpr(cute.size(rx)):
            delta[i] = cute.math.add(rx[i].to(cutlass.Float32), -mean, rounding=RN)
        variance_parts = cute.make_rmem_tensor((4,), cutlass.Float32)
        for lane_value in cutlass.range_constexpr(4):
            variance_parts[lane_value] = cute.math.mul(delta[lane_value], delta[lane_value], rounding=RN)
        for group in cutlass.range_constexpr(1, 9):
            for lane_value in cutlass.range_constexpr(4):
                variance_parts[lane_value] = cute.math.fma(
                    delta[4 * group + lane_value],
                    delta[4 * group + lane_value],
                    variance_parts[lane_value],
                    rounding=RN,
                )
        variance = cute.math.add(
            cute.math.add(variance_parts[0], variance_parts[1], rounding=RN),
            cute.math.add(variance_parts[2], variance_parts[3], rounding=RN),
            rounding=RN,
        )
        for shift in cutlass.range_constexpr(5):
            variance = cute.math.add(
                variance, cute.arch.shuffle_sync_bfly(variance, 16 >> shift), rounding=RN,
            )
        variance = cute.math.mul(variance, cutlass.Float32(1.0 / HIDDEN_DIM), rounding=RN)
        rstd = cute.math.rsqrt(
            cute.math.add(variance, cutlass.Float32(self.eps), rounding=RN), fastmath=True,
        )
        rw = cute.make_rmem_tensor(tw.shape, weight.element_type)
        rb = cute.make_rmem_tensor(tb.shape, bias.element_type)
        cute.autovec_copy(tw, rw)
        cute.autovec_copy(tb, rb)
        affine = cute.make_rmem_tensor(ty.shape, cutlass.Float32)
        scale = inverse_scale[0]
        for i in cutlass.range_constexpr(cute.size(affine)):
            value = cute.math.mul(delta[i], rstd, rounding=RN)
            value = cute.math.mul(value, rw[i].to(cutlass.Float32), rounding=RN)
            affine[i] = cute.math.add(value, rb[i].to(cutlass.Float32), rounding=RN)
        # Quantize before any BF16 rounding.
        scaled = cute.make_rmem_tensor(ty.shape, cutlass.Float32)
        for i in cutlass.range_constexpr(cute.size(scaled)):
            scaled[i] = cute.math.mul(affine[i], scale, rounding=RN)
        ry = cute.make_rmem_tensor(ty.shape, out.element_type)
        ry.store(scaled.load().to(out.element_type))
        cute.autovec_copy(ry, ty)


_plans = {}


def layer_norm_quantize(residual, weight, bias, *, output_quant_inv_scale, out, eps, pdl=True):
    """Apply FP32 LayerNorm and affine transform, then quantize directly to FP8 E4M3."""
    num_rows = residual.shape[0]
    key = (residual.device, num_rows, weight.dtype, bias.dtype, eps, pdl)
    if key not in _plans:
        args = [
            from_dlpack(tensor, assumed_align=16)
            for tensor in (residual, weight, bias, output_quant_inv_scale.view(-1))
        ]
        args.append(
            cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, out.shape, stride=out.stride(), assumed_align=16,
            )
        )
        _plans[key] = cute.compile(
            _LayerNormKernel(num_rows, eps, pdl),
            *args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _plans[key](residual, weight, bias, output_quant_inv_scale.view(-1), out)

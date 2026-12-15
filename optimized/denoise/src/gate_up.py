# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Fused Gate/Up FP8 projection with exact FP32 GeGLU and FP8 quantization."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import nvvm

from optimized.denoise.src.cute_utils import RN, make_fake_tensor_like
from optimized.denoise.src.linear import LinearKernel


@cute.jit
def _geglu_q8(gate, up, inv_quant):
    cube = cute.math.mul(cute.math.mul(gate, gate, rounding=RN), gate, rounding=RN)
    inner = cute.math.mul(
        cutlass.Float32(0.7978845608028654),
        cute.math.add(
            gate, cute.math.mul(cutlass.Float32(0.044715), cube, rounding=RN),
            rounding=RN,
        ), rounding=RN,
    )
    tanh = cute.math.tanh(inner, fastmath=False, approx=False)
    gelu = cute.math.mul(
        cute.math.mul(cutlass.Float32(0.5), gate, rounding=RN),
        cute.math.add(cutlass.Float32(1.0), tanh, rounding=RN),
        rounding=RN,
    )
    product = cute.math.mul(gelu, up, rounding=RN)
    encoded = cute.math.mul(product, inv_quant, rounding=RN)
    return encoded.to(cutlass.Float8E4M3FN)


@cute.jit
def _tail_accumulator(v0, v1, v2, v3, quarter):
    # Lane 0 holds valid tail values in each four-lane group.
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


class GateUpKernel(LinearKernel):
    """FC1 paired Gate/Up kernel with 3-scalar preload and W5-only Pre-PDL."""

    def __init__(self, pdl, *, early_ld_k=-1):
        super().__init__(
            8192, 1024, tmem_load_type=cutlass.BFloat16, pdl=pdl,
            w5_only_pdl_wait=True, early_ld_k=early_ld_k,
        )
        self.output_channels = 4096

    @cute.jit
    def prepare_epilogue(self, coords, channel_tile, epilogue_args):
        accum_dequant_scale, inv_output_quant_scale = epilogue_args
        return accum_dequant_scale[0], accum_dequant_scale[1], inv_output_quant_scale[0]

    @cute.jit
    def store_epilogue(self, values, coords, channel_tile, extra, out):
        gate_scale, up_scale, inv_quant = extra
        lane = cute.arch.lane_idx()
        quarter = lane % 4
        for group in cutlass.range_constexpr(2):
            for token_half in cutlass.range_constexpr(2):
                i = group * 8 + token_half
                channel, token = coords[i]
                gate = cute.math.mul(values[i], gate_scale, rounding=RN)
                up = cute.math.mul(values[i + 2], up_scale, rounding=RN)
                dest = channel_tile * 64 + channel // 16 * 8 + channel % 8
                out[dest, token] = _geglu_q8(gate, up, inv_quant)
        # Route tokens 8 and 9 separately.
        gate_acc = _tail_accumulator(values[4], values[5], values[12], values[13], quarter)
        up_acc = _tail_accumulator(values[6], values[7], values[14], values[15], quarter)
        gate = cute.math.mul(gate_acc, gate_scale, rounding=RN)
        up = cute.math.mul(up_acc, up_scale, rounding=RN)
        channel, _ = coords[0]
        dest = channel_tile * 64 + channel // 16 * 8 + channel % 8 + (quarter // 2) * 8
        out[dest, 8 + quarter % 2] = _geglu_q8(gate, up, inv_quant)


_plans = {}


def project_gate_up_geglu_quantize(
    x, weight, *, accum_dequant_scale, output_quant_inv_scale, out, pdl=True, early_ld_k=-1,
):
    """Dequantize the paired Gate/Up projection with separate branch scales and write FP8 GeGLU."""
    key = (x.device, pdl, early_ld_k)
    if key not in _plans:
        args = [
            make_fake_tensor_like(x, cutlass.Float8E4M3FN),
            make_fake_tensor_like(weight, cutlass.Float8E4M3FN),
            make_fake_tensor_like(out, cutlass.Float8E4M3FN),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            (make_fake_tensor_like(accum_dequant_scale, cutlass.Float32),
             make_fake_tensor_like(output_quant_inv_scale, cutlass.Float32)),
        ]
        _plans[key] = cute.compile(GateUpKernel(pdl, early_ld_k=early_ld_k), *args, options="--enable-tvm-ffi")
    _plans[key](x, weight, out, (accum_dequant_scale, output_quant_inv_scale))

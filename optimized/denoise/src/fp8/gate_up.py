# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Fused Gate/Up FP8 projection with exact FP32 GeGLU and FP8 quantization."""

import cutlass
import cutlass.cute as cute

from optimized.denoise.src.cute_utils import (
    RN,
    geglu_f32,
    make_fake_tensor_like,
    tail_accumulator,
)
from optimized.denoise.src.fp8.linear import LinearKernel


@cute.jit
def _geglu_q8(gate, up, inv_quant):
    encoded = cute.math.mul(geglu_f32(gate, up), inv_quant, rounding=RN)
    return encoded.to(cutlass.Float8E4M3FN)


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
        gate_acc = tail_accumulator(values[4], values[5], values[12], values[13], quarter)
        up_acc = tail_accumulator(values[6], values[7], values[14], values[15], quarter)
        gate = cute.math.mul(gate_acc, gate_scale, rounding=RN)
        up = cute.math.mul(up_acc, up_scale, rounding=RN)
        channel, _ = coords[0]
        dest = channel_tile * 64 + channel // 16 * 8 + channel % 8 + (quarter // 2) * 8
        out[dest, 8 + quarter % 2] = _geglu_q8(gate, up, inv_quant)


_gate_up_plans = {}


def project_gate_up_geglu_quantize(
    x, weight, *, accum_dequant_scale, output_quant_inv_scale, out, pdl=True, early_ld_k=-1,
):
    """Dequantize the paired Gate/Up projection with separate branch scales and write FP8 GeGLU."""
    key = (x.device, pdl, early_ld_k)
    if key not in _gate_up_plans:
        args = [
            make_fake_tensor_like(x, cutlass.Float8E4M3FN),
            make_fake_tensor_like(weight, cutlass.Float8E4M3FN),
            make_fake_tensor_like(out, cutlass.Float8E4M3FN),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            (make_fake_tensor_like(accum_dequant_scale, cutlass.Float32),
             make_fake_tensor_like(output_quant_inv_scale, cutlass.Float32)),
        ]
        _gate_up_plans[key] = cute.compile(GateUpKernel(pdl, early_ld_k=early_ld_k), *args, options="--enable-tvm-ffi")
    _gate_up_plans[key](x, weight, out, (accum_dequant_scale, output_quant_inv_scale))

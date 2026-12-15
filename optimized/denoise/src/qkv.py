# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""64-channel QKV+RoPE projection with 1-shuffle tail balance and W4 prefix KV prefetch."""

import cutlass
from cutlass import Float32, Int32, Int64
import cutlass.cute as cute
from cutlass._mlir.dialects import nvvm

from optimized.denoise.src.constants import HEAD_DIM, QUERY_ROWS, SUFFIX_TOKENS
from optimized.denoise.src.cute_utils import RN, bulk_prefetch_l2, make_fake_tensor_like
from optimized.denoise.src.linear import LinearKernel


@cute.jit
def _encode_fp8(value, inv_scale):
    encoded = cute.math.mul(value.to(Float32), inv_scale, rounding=RN)
    return encoded.to(cutlass.Float8E4M3FN)


@cute.jit
def _rope_bf16_exact(val_lo, val_hi, factor, c, s, inv_scale):
    a = cute.math.mul(val_lo, factor, rounding=RN).to(cutlass.BFloat16)
    b = cute.math.mul(val_hi, factor, rounding=RN).to(cutlass.BFloat16)
    af, bf = a.to(Float32), b.to(Float32)
    ac = cute.math.mul(af, c, rounding=RN).to(cutlass.BFloat16).to(Float32)
    # Use 0 - b to preserve signed-zero behavior.
    negative_b = cute.math.sub(Float32(0.0), bf)
    bs = cute.math.mul(negative_b, s, rounding=RN).to(cutlass.BFloat16).to(Float32)
    bc = cute.math.mul(bf, c, rounding=RN).to(cutlass.BFloat16).to(Float32)
    as_term = cute.math.mul(af, s, rounding=RN).to(cutlass.BFloat16).to(Float32)
    lo = cute.math.add(ac, bs, rounding=RN).to(cutlass.BFloat16)
    hi = cute.math.add(bc, as_term, rounding=RN).to(cutlass.BFloat16)
    return _encode_fp8(lo, inv_scale), _encode_fp8(hi, inv_scale)


class QKVKernel(LinearKernel):
    """64-channel QKV+RoPE kernel (Grid=40, 2 CTA/SM, stages=3) parameterized by prefix layout."""

    def __init__(self, pdl, *, prefix_tokens, kv_capacity, prefetch_k=True, prefetch_v=False):
        super().__init__(2560, 1024, tmem_load_type=cutlass.BFloat16, channel_tile=64, pdl=pdl)
        self.output_channels = 2048
        self.prefix_tokens = prefix_tokens
        # 16 CTAs cover static prefix K[0:prefix_tokens] (disjoint from suffix K); optionally V[0:256, 0:kv_capacity].
        self.k_prefetch_bytes = (prefix_tokens * HEAD_DIM // 16) if prefetch_k else 0
        self.v_prefetch_bytes = (HEAD_DIM * kv_capacity // 16) if prefetch_v else 0
        self.has_mma_commit_hook = (self.k_prefetch_bytes > 0) or (self.v_prefetch_bytes > 0)

    @cute.jit
    def on_mma_commit(self, channel_tile, epilogue_args):
        if cutlass.const_expr(self.k_prefetch_bytes > 0):
            key_fp8 = epilogue_args[6]
            if channel_tile < 16:
                bulk_prefetch_l2(
                    key_fp8.iterator.toint() + Int64(channel_tile) * Int64(self.k_prefetch_bytes),
                    Int32(self.k_prefetch_bytes),
                )
        if cutlass.const_expr(self.v_prefetch_bytes > 0):
            value_fp8 = epilogue_args[7]
            if channel_tile >= 16 and channel_tile < 32:
                bulk_prefetch_l2(
                    value_fp8.iterator.toint() + Int64(channel_tile - 16) * Int64(self.v_prefetch_bytes),
                    Int32(self.v_prefetch_bytes),
                )

    @cute.jit
    def prepare_epilogue(self, coords, channel_tile, epilogue_args):
        (accum_dequant_scale, cos, sin, query_inv_scale, key_inv_scale, value_inv_scale,
         key_fp8, value_fp8) = epilogue_args
        quarter = cute.arch.lane_idx() % 4
        # 2 main tokens (0..7) + 1 balanced tail token (8/9 on quarter 0/1).
        cv = cute.make_rmem_tensor((3,), Float32)
        sv = cute.make_rmem_tensor((3,), Float32)
        if channel_tile < 36:
            for th in cutlass.range_constexpr(2):
                channel, token = coords[th]
                dim = (channel_tile % 4) * 32 + channel // 16 * 8 + channel % 8
                cv[th] = cos[token, dim].to(Float32)
                sv[th] = sin[token, dim].to(Float32)
            cv[2], sv[2] = Float32(0.0), Float32(0.0)
            if quarter < 2:
                ch0, _ = coords[0]
                tail_dim = (channel_tile % 4) * 32 + ch0 // 16 * 8 + ch0 % 8
                tail_tok = 8 + quarter
                cv[2] = cos[tail_tok, tail_dim].to(Float32)
                sv[2] = sin[tail_tok, tail_dim].to(Float32)
        # Each 64-row CTA belongs to one projection: Q 0-31 (4/head), K 32-35, V 36-39.
        branch = Int32(0)
        if channel_tile >= 32:
            branch = Int32(1) + (channel_tile - Int32(32)) // Int32(4)
        factor = accum_dequant_scale[branch]
        return cv, sv, query_inv_scale[0], key_inv_scale[0], value_inv_scale[0], key_fp8, value_fp8, factor

    @cute.jit
    def store_epilogue(self, values, coords, channel_tile, epilogue_args, out):
        cv, sv, query_inv_quant_scale, key_inv_quant_scale, value_inv_quant_scale, key_fp8, value_fp8, factor = epilogue_args
        query_fp8 = cute.make_tensor(out.iterator, cute.make_layout(QUERY_ROWS * HEAD_DIM))
        quarter = cute.arch.lane_idx() % 4
        ch0, _ = coords[0]
        if channel_tile < 36:
            head = channel_tile // 4
            for th in cutlass.range_constexpr(2):
                channel, token = coords[th]
                dim = (channel_tile % 4) * 32 + channel // 16 * 8 + channel % 8
                if head < 8:
                    lo_q, hi_q = _rope_bf16_exact(
                        values[th], values[th + 2], factor, cv[th], sv[th], query_inv_quant_scale,
                    )
                    dest = (head * SUFFIX_TOKENS + token) * HEAD_DIM + dim
                    query_fp8[dest] = lo_q
                    query_fp8[dest + 128] = hi_q
                else:
                    lo_q, hi_q = _rope_bf16_exact(
                        values[th], values[th + 2], factor, cv[th], sv[th], key_inv_quant_scale,
                    )
                    key_fp8[self.prefix_tokens + token, dim] = lo_q
                    key_fp8[self.prefix_tokens + token, dim + 128] = hi_q
            # Split tail tokens 8 (quarter==0) and 9 (quarter==1) via 1-shuffle bfly(1).
            lo_tok9 = cute.arch.shuffle_sync_op(values[5], 1, kind=nvvm.ShflKind.bfly)
            hi_tok9 = cute.arch.shuffle_sync_op(values[7], 1, kind=nvvm.ShflKind.bfly)
            lo_tail = values[4]
            hi_tail = values[6]
            if quarter == 1:
                lo_tail = lo_tok9
                hi_tail = hi_tok9
            if quarter < 2:
                tail_dim = (channel_tile % 4) * 32 + ch0 // 16 * 8 + ch0 % 8
                tail_tok = 8 + quarter
                if head < 8:
                    lo_q, hi_q = _rope_bf16_exact(
                        lo_tail, hi_tail, factor, cv[2], sv[2], query_inv_quant_scale,
                    )
                    dest = (head * SUFFIX_TOKENS + tail_tok) * HEAD_DIM + tail_dim
                    query_fp8[dest] = lo_q
                    query_fp8[dest + 128] = hi_q
                else:
                    lo_q, hi_q = _rope_bf16_exact(
                        lo_tail, hi_tail, factor, cv[2], sv[2], key_inv_quant_scale,
                    )
                    key_fp8[self.prefix_tokens + tail_tok, tail_dim] = lo_q
                    key_fp8[self.prefix_tokens + tail_tok, tail_dim + 128] = hi_q
        else:
            for sub in cutlass.range_constexpr(4):
                channel, token = coords[sub]
                dim = (channel_tile - 36) * 64 + channel
                v = cute.math.mul(values[sub], factor, rounding=RN).to(cutlass.BFloat16)
                value_fp8[dim, self.prefix_tokens + token] = _encode_fp8(v, value_inv_quant_scale)
            v_lo9 = cute.arch.shuffle_sync_op(values[5], 1, kind=nvvm.ShflKind.bfly)
            v_hi9 = cute.arch.shuffle_sync_op(values[7], 1, kind=nvvm.ShflKind.bfly)
            v_lo = values[4]
            v_hi = values[6]
            if quarter == 1:
                v_lo = v_lo9
                v_hi = v_hi9
            if quarter < 2:
                tail_tok = 8 + quarter
                dim0 = (channel_tile - 36) * 64 + ch0
                v0 = cute.math.mul(v_lo, factor, rounding=RN).to(cutlass.BFloat16)
                v1 = cute.math.mul(v_hi, factor, rounding=RN).to(cutlass.BFloat16)
                value_fp8[dim0, self.prefix_tokens + tail_tok] = _encode_fp8(v0, value_inv_quant_scale)
                value_fp8[dim0 + 8, self.prefix_tokens + tail_tok] = _encode_fp8(v1, value_inv_quant_scale)


_plans = {}


def project_qkv_rope(
    x, weight, cos, sin, *,
    accum_dequant_scale, q_quant_inv_scale, k_quant_inv_scale, v_quant_inv_scale, query_fp8, key_fp8,
    value_fp8, prefix_tokens, kv_capacity, prefetch_k=True, prefetch_v=False, pdl=True,
):
    """Write Q8[80,256] and suffix KV8 into positions prefix_tokens:prefix_tokens+10 of joint buffers."""
    cache = (prefix_tokens, kv_capacity, prefetch_k, prefetch_v, x.device, pdl)
    if cache not in _plans:
        epilogue_args = (
            make_fake_tensor_like(accum_dequant_scale, Float32),
            make_fake_tensor_like(cos, cutlass.BFloat16),
            make_fake_tensor_like(sin, cutlass.BFloat16),
            make_fake_tensor_like(q_quant_inv_scale, Float32),
            make_fake_tensor_like(k_quant_inv_scale, Float32),
            make_fake_tensor_like(v_quant_inv_scale, Float32),
            make_fake_tensor_like(key_fp8, cutlass.Float8E4M3FN),
            make_fake_tensor_like(value_fp8, cutlass.Float8E4M3FN),
        )
        args = [
            make_fake_tensor_like(x, cutlass.Float8E4M3FN),
            make_fake_tensor_like(weight, cutlass.Float8E4M3FN),
            make_fake_tensor_like(query_fp8, cutlass.Float8E4M3FN),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), epilogue_args,
        ]
        _plans[cache] = cute.compile(
            QKVKernel(
                pdl, prefix_tokens=prefix_tokens, kv_capacity=kv_capacity,
                prefetch_k=prefetch_k, prefetch_v=prefetch_v,
            ),
            *args, options="--enable-tvm-ffi",
        )
    _plans[cache](
        x, weight, query_fp8,
        (accum_dequant_scale, cos, sin, q_quant_inv_scale, k_quant_inv_scale, v_quant_inv_scale,
         key_fp8, value_fp8),
    )

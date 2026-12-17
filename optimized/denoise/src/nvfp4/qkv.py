# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""NVFP4 W4A4 QKV+RoPE projection (Grid=20, 3-stage streaming, 4-way balanced tail, W4 prefix KV prefetch)."""

import cutlass
from cutlass import Float32, Int32, Int64
import cutlass.cute as cute

from optimized.denoise.src.constants import HEAD_DIM, QUERY_ROWS, SUFFIX_TOKENS
from optimized.denoise.src.cute_utils import (
    RN,
    bulk_prefetch_l2,
    encode_fp8,
    make_fake_tensor_like,
    rope_bf16_to_fp8,
    tail_accumulator,
)
from optimized.denoise.src.nvfp4.linear import NVFP4LinearKernel


class QKVNVFP4Kernel(NVFP4LinearKernel):
    """Grid=20 single-CTA NVFP4 W4A4 QKV+RoPE (N=2560, K=1024, SMEM 67 KiB co-resident with Joint)."""

    def __init__(
        self,
        *,
        prefix_tokens: int,
        kv_capacity: int,
        prefetch_k: bool = True,
        prefetch_v: bool = False,
        pdl: bool = True,
        stages: int = 3,
        early_ld_k: int = 0,
    ):
        super().__init__(
            2560, 1024, stages=stages, tmem_load_type=cutlass.BFloat16,
            pdl=pdl, early_ld_k=early_ld_k,
        )
        self.prefix_tokens = prefix_tokens
        # 16 Q CTAs prefetch static prefix K (disjoint from suffix K); optionally V[0:256, 0:kv_capacity].
        self.k_prefetch_bytes = (prefix_tokens * HEAD_DIM // 16) if prefetch_k else 0
        self.v_prefetch_bytes = (HEAD_DIM * kv_capacity // 16) if prefetch_v else 0
        self.has_mma_commit_hook = (self.k_prefetch_bytes > 0) or (self.v_prefetch_bytes > 0)

    @cute.jit
    def make_output_view(self, out: cute.Tensor):
        return cute.make_tensor(out.iterator, cute.make_layout((QUERY_ROWS * HEAD_DIM,)))

    @cute.jit
    def prepare_commit(self, epilogue_args):
        # Hoist KV base addresses before warp branches to keep MLIR SSA dominance clean.
        key_fp8, value_fp8 = epilogue_args[7], epilogue_args[8]
        return Int64(key_fp8.iterator.toint()), Int64(value_fp8.iterator.toint())

    @cute.jit
    def on_mma_commit(self, cta_id, commit_args):
        key_base_addr, val_base_addr = commit_args
        if cutlass.const_expr(self.k_prefetch_bytes > 0):
            if cta_id < 16:
                bulk_prefetch_l2(
                    key_base_addr + Int64(cta_id) * Int64(self.k_prefetch_bytes),
                    Int32(self.k_prefetch_bytes),
                )
        if cutlass.const_expr(self.v_prefetch_bytes > 0):
            if cta_id < 16:
                bulk_prefetch_l2(
                    val_base_addr + Int64(cta_id) * Int64(self.v_prefetch_bytes),
                    Int32(self.v_prefetch_bytes),
                )

    @cute.jit
    def prepare_epilogue(self, c_local, cta_id, epilogue_args):
        w_gs, _, cos, sin, q_inv_scale, k_inv_scale, v_inv_scale, _, _ = epilogue_args
        quarter = cute.arch.lane_idx() % 4

        ch_g0, tok_g0_0 = c_local[0]
        _, tok_g0_1 = c_local[1]
        ch_g1, tok_g1_0 = c_local[8]
        _, tok_g1_1 = c_local[9]
        ch_tail = ch_g0 + (quarter // 2) * 16
        tok_tail = 8 + quarter % 2

        row_base = cta_id * 128
        w0_lo = w_gs[row_base + ch_g0]
        w0_hi = w_gs[row_base + ch_g0 + 8]
        w1_lo = w_gs[row_base + ch_g1]
        w1_hi = w_gs[row_base + ch_g1 + 8]
        wt_lo = w_gs[row_base + ch_tail]
        wt_hi = w_gs[row_base + ch_tail + 8]

        lch0 = (ch_g0 // 16) * 8 + (ch_g0 % 8)
        lch1 = (ch_g1 // 16) * 8 + (ch_g1 % 8)
        lch_tail = lch0 + (quarter // 2) * 8

        cv = cute.make_rmem_tensor(cute.make_layout((5,)), Float32)
        sv = cute.make_rmem_tensor(cute.make_layout((5,)), Float32)
        for j in cutlass.range_constexpr(5):
            cv[j] = Float32(0.0)
            sv[j] = Float32(0.0)
        dim0 = (cta_id % 2) * 64 + lch0
        dim1 = (cta_id % 2) * 64 + lch1
        dim_t = (cta_id % 2) * 64 + lch_tail
        if cta_id < 18:
            cv[0] = cos[tok_g0_0, dim0].to(Float32)
            sv[0] = sin[tok_g0_0, dim0].to(Float32)
            cv[1] = cos[tok_g0_1, dim0].to(Float32)
            sv[1] = sin[tok_g0_1, dim0].to(Float32)
            cv[2] = cos[tok_g1_0, dim1].to(Float32)
            sv[2] = sin[tok_g1_0, dim1].to(Float32)
            cv[3] = cos[tok_g1_1, dim1].to(Float32)
            sv[3] = sin[tok_g1_1, dim1].to(Float32)
            cv[4] = cos[tok_tail, dim_t].to(Float32)
            sv[4] = sin[tok_tail, dim_t].to(Float32)

        return (
            w0_lo, w0_hi, w1_lo, w1_hi, wt_lo, wt_hi,
            cv, sv, dim0, dim1, dim_t,
            q_inv_scale[0], k_inv_scale[0], v_inv_scale[0],
        )

    @cute.jit
    def load_dynamic_scales(self, c_local, epilogue_args):
        x_gs = epilogue_args[1]
        quarter = cute.arch.lane_idx() % 4
        _, tok_g0_0 = c_local[0]
        _, tok_g0_1 = c_local[1]
        _, tok_g1_0 = c_local[8]
        _, tok_g1_1 = c_local[9]
        tok_tail = 8 + quarter % 2
        return x_gs[tok_g0_0], x_gs[tok_g0_1], x_gs[tok_g1_0], x_gs[tok_g1_1], x_gs[tok_tail]

    @cute.jit
    def store_epilogue(self, values, c_local, cta_id, extra, dyn, query_flat, epilogue_args):
        (
            w0_lo, w0_hi, w1_lo, w1_hi, wt_lo, wt_hi,
            cv, sv, dim0, dim1, dim_t,
            q_inv, k_inv, v_inv,
        ) = extra
        x_g0_0, x_g0_1, x_g1_0, x_g1_1, x_tail = dyn
        key_fp8, value_fp8 = epilogue_args[7], epilogue_args[8]

        quarter = cute.arch.lane_idx() % 4
        ch_g0, tok_g0_0 = c_local[0]
        _, tok_g0_1 = c_local[1]
        ch_g1, tok_g1_0 = c_local[8]
        _, tok_g1_1 = c_local[9]
        ch_tail = ch_g0 + (quarter // 2) * 16
        tok_tail = 8 + quarter % 2

        lo_tail = tail_accumulator(values[4], values[5], values[12], values[13], quarter)
        hi_tail = tail_accumulator(values[6], values[7], values[14], values[15], quarter)

        if cta_id < 16:
            head = cta_id // 2
            lo_q0, hi_q0 = rope_bf16_to_fp8(
                values[0], values[2],
                cute.math.mul(w0_lo, x_g0_0, rounding=RN), cute.math.mul(w0_hi, x_g0_0, rounding=RN),
                cv[0], sv[0], q_inv,
            )
            d00 = (head * SUFFIX_TOKENS + tok_g0_0) * HEAD_DIM + dim0
            query_flat[d00] = lo_q0
            query_flat[d00 + 128] = hi_q0

            lo_q1, hi_q1 = rope_bf16_to_fp8(
                values[1], values[3],
                cute.math.mul(w0_lo, x_g0_1, rounding=RN), cute.math.mul(w0_hi, x_g0_1, rounding=RN),
                cv[1], sv[1], q_inv,
            )
            d01 = (head * SUFFIX_TOKENS + tok_g0_1) * HEAD_DIM + dim0
            query_flat[d01] = lo_q1
            query_flat[d01 + 128] = hi_q1

            lo_q2, hi_q2 = rope_bf16_to_fp8(
                values[8], values[10],
                cute.math.mul(w1_lo, x_g1_0, rounding=RN), cute.math.mul(w1_hi, x_g1_0, rounding=RN),
                cv[2], sv[2], q_inv,
            )
            d10 = (head * SUFFIX_TOKENS + tok_g1_0) * HEAD_DIM + dim1
            query_flat[d10] = lo_q2
            query_flat[d10 + 128] = hi_q2

            lo_q3, hi_q3 = rope_bf16_to_fp8(
                values[9], values[11],
                cute.math.mul(w1_lo, x_g1_1, rounding=RN), cute.math.mul(w1_hi, x_g1_1, rounding=RN),
                cv[3], sv[3], q_inv,
            )
            d11 = (head * SUFFIX_TOKENS + tok_g1_1) * HEAD_DIM + dim1
            query_flat[d11] = lo_q3
            query_flat[d11 + 128] = hi_q3

            lo_qt, hi_qt = rope_bf16_to_fp8(
                lo_tail, hi_tail,
                cute.math.mul(wt_lo, x_tail, rounding=RN), cute.math.mul(wt_hi, x_tail, rounding=RN),
                cv[4], sv[4], q_inv,
            )
            dt = (head * SUFFIX_TOKENS + tok_tail) * HEAD_DIM + dim_t
            query_flat[dt] = lo_qt
            query_flat[dt + 128] = hi_qt
        elif cta_id < 18:
            lo_k0, hi_k0 = rope_bf16_to_fp8(
                values[0], values[2],
                cute.math.mul(w0_lo, x_g0_0, rounding=RN), cute.math.mul(w0_hi, x_g0_0, rounding=RN),
                cv[0], sv[0], k_inv,
            )
            key_fp8[self.prefix_tokens + tok_g0_0, dim0] = lo_k0
            key_fp8[self.prefix_tokens + tok_g0_0, dim0 + 128] = hi_k0

            lo_k1, hi_k1 = rope_bf16_to_fp8(
                values[1], values[3],
                cute.math.mul(w0_lo, x_g0_1, rounding=RN), cute.math.mul(w0_hi, x_g0_1, rounding=RN),
                cv[1], sv[1], k_inv,
            )
            key_fp8[self.prefix_tokens + tok_g0_1, dim0] = lo_k1
            key_fp8[self.prefix_tokens + tok_g0_1, dim0 + 128] = hi_k1

            lo_k2, hi_k2 = rope_bf16_to_fp8(
                values[8], values[10],
                cute.math.mul(w1_lo, x_g1_0, rounding=RN), cute.math.mul(w1_hi, x_g1_0, rounding=RN),
                cv[2], sv[2], k_inv,
            )
            key_fp8[self.prefix_tokens + tok_g1_0, dim1] = lo_k2
            key_fp8[self.prefix_tokens + tok_g1_0, dim1 + 128] = hi_k2

            lo_k3, hi_k3 = rope_bf16_to_fp8(
                values[9], values[11],
                cute.math.mul(w1_lo, x_g1_1, rounding=RN), cute.math.mul(w1_hi, x_g1_1, rounding=RN),
                cv[3], sv[3], k_inv,
            )
            key_fp8[self.prefix_tokens + tok_g1_1, dim1] = lo_k3
            key_fp8[self.prefix_tokens + tok_g1_1, dim1 + 128] = hi_k3

            lo_kt, hi_kt = rope_bf16_to_fp8(
                lo_tail, hi_tail,
                cute.math.mul(wt_lo, x_tail, rounding=RN), cute.math.mul(wt_hi, x_tail, rounding=RN),
                cv[4], sv[4], k_inv,
            )
            key_fp8[self.prefix_tokens + tok_tail, dim_t] = lo_kt
            key_fp8[self.prefix_tokens + tok_tail, dim_t + 128] = hi_kt
        else:
            v_base = (cta_id - 18) * 128
            v00 = cute.math.mul(values[0], cute.math.mul(w0_lo, x_g0_0, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            v01 = cute.math.mul(values[1], cute.math.mul(w0_lo, x_g0_1, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            v02 = cute.math.mul(values[2], cute.math.mul(w0_hi, x_g0_0, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            v03 = cute.math.mul(values[3], cute.math.mul(w0_hi, x_g0_1, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            value_fp8[v_base + ch_g0, self.prefix_tokens + tok_g0_0] = encode_fp8(v00, v_inv)
            value_fp8[v_base + ch_g0, self.prefix_tokens + tok_g0_1] = encode_fp8(v01, v_inv)
            value_fp8[v_base + ch_g0 + 8, self.prefix_tokens + tok_g0_0] = encode_fp8(v02, v_inv)
            value_fp8[v_base + ch_g0 + 8, self.prefix_tokens + tok_g0_1] = encode_fp8(v03, v_inv)

            v10 = cute.math.mul(values[8], cute.math.mul(w1_lo, x_g1_0, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            v11 = cute.math.mul(values[9], cute.math.mul(w1_lo, x_g1_1, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            v12 = cute.math.mul(values[10], cute.math.mul(w1_hi, x_g1_0, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            v13 = cute.math.mul(values[11], cute.math.mul(w1_hi, x_g1_1, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            value_fp8[v_base + ch_g1, self.prefix_tokens + tok_g1_0] = encode_fp8(v10, v_inv)
            value_fp8[v_base + ch_g1, self.prefix_tokens + tok_g1_1] = encode_fp8(v11, v_inv)
            value_fp8[v_base + ch_g1 + 8, self.prefix_tokens + tok_g1_0] = encode_fp8(v12, v_inv)
            value_fp8[v_base + ch_g1 + 8, self.prefix_tokens + tok_g1_1] = encode_fp8(v13, v_inv)

            vt0 = cute.math.mul(lo_tail, cute.math.mul(wt_lo, x_tail, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            vt1 = cute.math.mul(hi_tail, cute.math.mul(wt_hi, x_tail, rounding=RN), rounding=RN).to(cutlass.BFloat16)
            value_fp8[v_base + ch_tail, self.prefix_tokens + tok_tail] = encode_fp8(vt0, v_inv)
            value_fp8[v_base + ch_tail + 8, self.prefix_tokens + tok_tail] = encode_fp8(vt1, v_inv)


_qkv_nvfp4_plans = {}


def project_qkv_nvfp4(
    x_fp4, weight_fp4, sfa, sfb, *,
    w_gs, x_gs, cos, sin, q_inv_scale, k_inv_scale, v_inv_scale,
    query_fp8, key_fp8, value_fp8,
    prefix_tokens: int, kv_capacity: int,
    prefetch_k: bool = True, prefetch_v: bool = False,
    stages: int = 3, pdl: bool = True, early_ld_k: int = 0,
):
    """Project dynamic per-token NVFP4 hidden states through QKV+RoPE and write FP8 Q/K/V."""
    key = (
        x_fp4.device, int(prefix_tokens), int(kv_capacity),
        bool(prefetch_k), bool(prefetch_v), int(stages), bool(pdl), int(early_ld_k),
    )
    if key not in _qkv_nvfp4_plans:
        k_obj = QKVNVFP4Kernel(
            prefix_tokens=int(prefix_tokens), kv_capacity=int(kv_capacity),
            prefetch_k=bool(prefetch_k), prefetch_v=bool(prefetch_v),
            pdl=bool(pdl), stages=int(stages), early_ld_k=int(early_ld_k),
        )
        epilogue_args = (
            make_fake_tensor_like(w_gs, Float32),
            make_fake_tensor_like(x_gs, Float32),
            make_fake_tensor_like(cos, cutlass.BFloat16),
            make_fake_tensor_like(sin, cutlass.BFloat16),
            make_fake_tensor_like(q_inv_scale, Float32),
            make_fake_tensor_like(k_inv_scale, Float32),
            make_fake_tensor_like(v_inv_scale, Float32),
            make_fake_tensor_like(key_fp8, cutlass.Float8E4M3FN),
            make_fake_tensor_like(value_fp8, cutlass.Float8E4M3FN),
        )
        _qkv_nvfp4_plans[key] = cute.compile(
            k_obj,
            make_fake_tensor_like(x_fp4, cutlass.Uint8, assumed_align=32),
            make_fake_tensor_like(weight_fp4, cutlass.Uint8, assumed_align=32),
            make_fake_tensor_like(sfa, cutlass.Float8E4M3FN),
            make_fake_tensor_like(sfb, cutlass.Float8E4M3FN),
            make_fake_tensor_like(query_fp8, cutlass.Float8E4M3FN),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            epilogue_args,
            options="--enable-tvm-ffi",
        )
    _qkv_nvfp4_plans[key](
        x_fp4, weight_fp4, sfa, sfb, query_fp8,
        (w_gs, x_gs, cos, sin, q_inv_scale, k_inv_scale, v_inv_scale, key_fp8, value_fp8),
    )

# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Fused split-KV attention merge with RHT-16, online dynamic per-token NVFP4, and O prefetch."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32, Int32, Int64
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from optimized.denoise.src import constants
from optimized.denoise.src.cute_utils import RN, bulk_prefetch_l2, make_fake_tensor_like
from optimized.denoise.src.nvfp4.quant import apply_rht16_inplace, quantize_block_to_nvfp4


@dsl_user_op
def _ex2_approx_ftz(val_f32, *, loc=None, ip=None):
    """Fast SM110 base-2 exponential matching exp_ftz."""
    res = llvm.inline_asm(
        T.f32(),
        [Float32(val_f32).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _ld_global_v2_f32(addr_i64, *, loc=None, ip=None):
    """8-byte aligned vectorized global load (memory-clobbered to prevent hoisting past griddepcontrol_wait)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    v0 = Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip))
    v1 = Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip))
    return v0, v1


class MergeNVFP4Kernel:
    """Grid=10 (1 CTA/token), Block=128 (1 thr/k_blk): float2 split merge + online dynamic per-token NVFP4."""

    def __init__(self, *, kv_splits: int, pdl: bool = True, l2_prefetch: bool = True):
        assert kv_splits in (3, 4)
        self.kv_splits = kv_splits
        self.pdl = pdl
        self.l2_prefetch = l2_prefetch

    @cute.jit
    def __call__(
        self,
        partial: cute.Tensor,
        out_fp4_u32: cute.Tensor,
        out_sfb: cute.Tensor,
        out_x_gs: cute.Tensor,
        o_prefetch_buf: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            partial, out_fp4_u32, out_sfb, out_x_gs, o_prefetch_buf,
        ).launch(
            grid=(constants.SUFFIX_TOKENS, 1, 1),
            block=(128, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        partial: cute.Tensor,
        out_fp4_u32: cute.Tensor,
        out_sfb: cute.Tensor,
        out_x_gs: cute.Tensor,
        o_prefetch_buf: cute.Tensor,
    ):
        allocator = utils.SmemAllocator()
        smem_amax = allocator.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)

        tid, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()

        o_pf_base = Int64(o_prefetch_buf.iterator.toint())
        partial_base = Int64(partial.iterator.toint())

        # 128 threads = 8 heads x 16 blocks/head; each thread handles 16 contiguous channels of one head.
        head = tid // 16
        blk = tid % 16
        row = head * constants.SUFFIX_TOKENS + tok
        d0 = blk * 16
        warp_id = tid // 32
        lane_id = tid % 32

        # Pre-wait L2 prefetch of static O [SFA | W_fp4] = 9 CTAs x 2 x 65,536 B = 1.125 MiB during Joint tail.
        if cutlass.const_expr(self.l2_prefetch):
            if tid == 0:
                if tok < constants.O_PREFETCH_CTAS:
                    cta_stride = Int64(constants.O_PREFETCH_CHUNKS_PER_CTA * constants.O_PREFETCH_CHUNK_BYTES)
                    base_addr = o_pf_base + Int64(tok) * cta_stride
                    for c in cutlass.range_constexpr(constants.O_PREFETCH_CHUNKS_PER_CTA):
                        bulk_prefetch_l2(
                            base_addr + Int64(c * constants.O_PREFETCH_CHUNK_BYTES),
                            Int32(constants.O_PREFETCH_CHUNK_BYTES),
                        )

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # Vectorized float2 loads of (maxima[s], totals[s]) at [s, row, 256..257] (8B aligned).
        maxima = cute.make_rmem_tensor(cute.make_layout((self.kv_splits,)), Float32)
        totals = cute.make_rmem_tensor(cute.make_layout((self.kv_splits,)), Float32)
        m_all = Float32(-3.402823466e38)
        row_byte_off = Int64(row) * Int64(constants.PARTIAL_WIDTH * 4)
        split_byte_stride = Int64(constants.QUERY_ROWS * constants.PARTIAL_WIDTH * 4)
        for s in cutlass.range_constexpr(self.kv_splits):
            mt_addr = partial_base + Int64(s) * split_byte_stride + row_byte_off + Int64(constants.HEAD_DIM * 4)
            mv, tv = _ld_global_v2_f32(mt_addr)
            maxima[s] = mv
            totals[s] = tv
            if mv > m_all:
                m_all = mv

        factors = cute.make_rmem_tensor(cute.make_layout((self.kv_splits,)), Float32)
        denom = Float32(0.0)
        log2e = Float32(1.4426950408889634)
        for s in cutlass.range_constexpr(self.kv_splits):
            f_val = Float32(0.0)
            if maxima[s] > Float32(-1.0e30):
                f_val = _ex2_approx_ftz(cute.math.mul(maxima[s] - m_all, log2e, rounding=RN))
            factors[s] = f_val
            denom = cute.math.fma(f_val, totals[s], denom, rounding=RN)
        # Fuse 1/sqrt(16) = 0.25 orthogonal Hadamard normalization into inv_denom (zero extra muls).
        inv_denom_q = Float32(0.25) / denom

        # Accumulate 16 contiguous channels left-to-right via 8x ld.global.v2.f32 per split.
        acc = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        d0_byte_off = row_byte_off + Int64(d0 * 4)
        f0 = factors[0]
        s0_base = partial_base + d0_byte_off
        for j in cutlass.range_constexpr(8):
            v0, v1 = _ld_global_v2_f32(s0_base + Int64(j * 8))
            acc[2 * j] = cute.math.mul(f0, v0, rounding=RN)
            acc[2 * j + 1] = cute.math.mul(f0, v1, rounding=RN)
        for s in cutlass.range_constexpr(1, self.kv_splits):
            fs = factors[s]
            ss_base = partial_base + Int64(s) * split_byte_stride + d0_byte_off
            for j in cutlass.range_constexpr(8):
                v0, v1 = _ld_global_v2_f32(ss_base + Int64(j * 8))
                acc[2 * j] = cute.math.fma(fs, v0, acc[2 * j], rounding=RN)
                acc[2 * j + 1] = cute.math.fma(fs, v1, acc[2 * j + 1], rounding=RN)

        # Normalize, apply in-register 16-pt RHT (0.25 already folded), and quantize to dynamic NVFP4.
        ctx = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for j in cutlass.range_constexpr(16):
            ctx[j] = cute.math.mul(acc[j], inv_denom_q, rounding=RN)

        blk_amax = apply_rht16_inplace(ctx)
        quantize_block_to_nvfp4(
            ctx, blk_amax, smem_amax,
            row=tok, k_blk=tid, tid=tid, warp=warp_id, lane=lane_id,
            num_warps=4, hadamard_scale=1.0,
            out_fp4_u32=out_fp4_u32, out_sfb=out_sfb, out_x_gs=out_x_gs,
        )


_merge_plans = {}


def merge_split_attention_nvfp4(
    split_partials, *, out_fp4_u8, out_sfb, out_x_gs, o_prefetch_buf=None,
    kv_splits, l2_prefetch=True, pdl=True,
):
    """Merge split-KV attention partials and emit dynamic per-token NVFP4 activations + SFB."""
    assert split_partials.is_contiguous(), "split_partials must be contiguous for vectorized float2 loads"
    use_pf = bool(l2_prefetch) and o_prefetch_buf is not None
    if not use_pf:
        o_prefetch_buf = out_fp4_u8.view(-1)
    out_fp4_u32 = out_fp4_u8.view(torch.uint32)
    key = (split_partials.device, int(kv_splits), bool(pdl), use_pf)
    if key not in _merge_plans:
        k_obj = MergeNVFP4Kernel(kv_splits=int(kv_splits), pdl=bool(pdl), l2_prefetch=use_pf)
        _merge_plans[key] = cute.compile(
            k_obj,
            make_fake_tensor_like(split_partials, cutlass.Float32, assumed_align=8),
            make_fake_tensor_like(out_fp4_u32, cutlass.Uint32, assumed_align=16),
            make_fake_tensor_like(out_sfb, cutlass.Float8E4M3FN),
            make_fake_tensor_like(out_x_gs, cutlass.Float32),
            make_fake_tensor_like(o_prefetch_buf, cutlass.Uint8, assumed_align=16),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _merge_plans[key](split_partials, out_fp4_u32, out_sfb, out_x_gs, o_prefetch_buf)

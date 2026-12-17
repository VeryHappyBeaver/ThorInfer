# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Online FP8 -> NVFP4 FFN activation quantizer without RHT-16 (per-token FP32 x_gs + BlockScaledBasicChunk SFB).

Reads FC1's L2-hot ffn_fp8[seq_len, 16384], quantizes each 16-element block via PTX 9.1
cvt.rn.satfinite.e2m1x2.f16x2 with 2-stage LDG.128 software prefetch, discards dead ffn_fp8
dirty L2 lines (CCTL.E.RML2), reduces exact per-token FP32 x_gs = (tok_amax / 2688) * down_input_scale,
and writes packed UE4M3 SFB in SM110 BlockScaledBasicChunk(16) layout with 128-bit coalesced STG.128.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32, Int32, Int64, Uint32, Uint8
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.utils as utils
import torch

from optimized.prefill.src.constants import FFN_SIZE
from optimized.prefill.src.cute_utils import (
    RN,
    discard_l2_128b,
    load_v4_u32,
    make_fake_tensor_like,
    store_u32x2_global,
    store_v4_u32_global,
)

_K_BLOCKS = FFN_SIZE // 16  # 1024
_REST_K = _K_BLOCKS // 4    # 256


@dsl_user_op
def _fmax2(a, b, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _quant16_fp8_to_e2m1x16_u8am(w0, w1, w2, w3, *, loc=None, ip=None):
    """Quantize 16 FP8 E4M3FN activations (4x uint32) -> (am_f32, am_fp8_u8, e2m1x8_lo, e2m1x8_hi).

    Because every input is already FP8 E4M3FN, the block maximum is itself an exact 8-bit FP8 byte,
    shrinking blk_amax SMEM and LDS traffic by 4x with zero rounding loss.
    """
    res_ty = llvm.StructType.get_literal([T.f32(), T.i32(), T.i32(), T.i32()])
    vals = llvm.inline_asm(
        res_ty,
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3)],
        "{\n"
        "  .reg .b16 b0, b1, b2, b3, b4, b5, b6, b7, h_lo, h_hi, h_am, am_e4m3;\n"
        "  .reg .b32 x0, x1, x2, x3, x4, x5, x6, x7;\n"
        "  .reg .b32 u0, u1, u2, u3, u4, u5, u6, u7, m0, m1, m2, m3, inv_h2, am_h2;\n"
        "  .reg .f32 am_f, inv_f;\n"
        "  .reg .b8 q0, q1, q2, q3;\n"
        "  .reg .pred p;\n"
        "  mov.b32 {b0, b1}, $4;\n"
        "  mov.b32 {b2, b3}, $5;\n"
        "  mov.b32 {b4, b5}, $6;\n"
        "  mov.b32 {b6, b7}, $7;\n"
        "  cvt.rn.f16x2.e4m3x2 x0, b0;  cvt.rn.f16x2.e4m3x2 x1, b1;\n"
        "  cvt.rn.f16x2.e4m3x2 x2, b2;  cvt.rn.f16x2.e4m3x2 x3, b3;\n"
        "  cvt.rn.f16x2.e4m3x2 x4, b4;  cvt.rn.f16x2.e4m3x2 x5, b5;\n"
        "  cvt.rn.f16x2.e4m3x2 x6, b6;  cvt.rn.f16x2.e4m3x2 x7, b7;\n"
        "  abs.f16x2 u0, x0; abs.f16x2 u1, x1; max.f16x2 m0, u0, u1;\n"
        "  abs.f16x2 u2, x2; abs.f16x2 u3, x3; max.f16x2 m1, u2, u3;\n"
        "  abs.f16x2 u4, x4; abs.f16x2 u5, x5; max.f16x2 m2, u4, u5;\n"
        "  abs.f16x2 u6, x6; abs.f16x2 u7, x7; max.f16x2 m3, u6, u7;\n"
        "  max.f16x2 m0, m0, m1;  max.f16x2 m2, m2, m3;  max.f16x2 m0, m0, m2;\n"
        "  mov.b32 {h_lo, h_hi}, m0;\n"
        "  max.f16 h_am, h_lo, h_hi;\n"
        "  mov.b32 am_h2, {h_am, h_am};\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 am_e4m3, am_h2;\n"
        "  cvt.u32.u16 $1, am_e4m3;\n"
        "  and.b32 $1, $1, 0xff;\n"
        "  cvt.f32.f16 am_f, h_am;\n"
        "  mov.f32 $0, am_f;\n"
        "  rcp.approx.ftz.f32 inv_f, am_f;\n"
        "  mul.f32 inv_f, inv_f, 0f40c00000;\n"
        "  setp.gt.f32 p, am_f, 0f00000000;\n"
        "  selp.f32 inv_f, inv_f, 0f00000000, p;\n"
        "  cvt.rn.f16x2.f32 inv_h2, inv_f, inv_f;\n"
        "  mul.f16x2 x0, x0, inv_h2;  mul.f16x2 x1, x1, inv_h2;\n"
        "  mul.f16x2 x2, x2, inv_h2;  mul.f16x2 x3, x3, inv_h2;\n"
        "  mul.f16x2 x4, x4, inv_h2;  mul.f16x2 x5, x5, inv_h2;\n"
        "  mul.f16x2 x6, x6, inv_h2;  mul.f16x2 x7, x7, inv_h2;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 q0, x0;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 q1, x1;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 q2, x2;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 q3, x3;\n"
        "  mov.b32 $2, {q0, q1, q2, q3};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 q0, x4;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 q1, x5;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 q2, x6;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 q3, x7;\n"
        "  mov.b32 $3, {q0, q1, q2, q3};\n"
        "}",
        "=f,=r,=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), vals, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), vals, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), vals, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), vals, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _scale_e4m3x4_fp32_to_e4m3x4_u32(am_u32, inv_s_f32, *, loc=None, ip=None):
    """Unpack 4 FP8 blk_amax bytes -> FP32 -> * inv_s_f32 -> pack 4 UE4M3 SFB bytes (overflow-proof)."""
    res = llvm.inline_asm(
        T.i32(),
        [Uint32(am_u32).ir_value(loc=loc, ip=ip), Float32(inv_s_f32).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b16 b01, b23, h0, h1, h2, h3, e0, e1;\n"
        "  .reg .b32 p01, p23;\n"
        "  .reg .f32 f0, f1, f2, f3;\n"
        "  mov.b32 {b01, b23}, $1;\n"
        "  cvt.rn.f16x2.e4m3x2 p01, b01;\n"
        "  cvt.rn.f16x2.e4m3x2 p23, b23;\n"
        "  mov.b32 {h0, h1}, p01;\n"
        "  mov.b32 {h2, h3}, p23;\n"
        "  cvt.f32.f16 f0, h0; mul.f32 f0, f0, $2;\n"
        "  cvt.f32.f16 f1, h1; mul.f32 f1, f1, $2;\n"
        "  cvt.f32.f16 f2, h2; mul.f32 f2, f2, $2;\n"
        "  cvt.f32.f16 f3, h3; mul.f32 f3, f3, $2;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 e0, f1, f0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 e1, f3, f2;\n"
        "  mov.b32 $0, {e0, e1};\n"
        "}",
        "=r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


class QuantFFNNVFP4Kernel:
    """4 tokens/CTA, 2 warps/token (256 threads), 4 KiB uint8 blk_amax SMEM, FP32 SFB scaling."""

    def __init__(self, *, seq_len: int, panel_n: int, pdl: bool = True):
        self.seq_len = int(seq_len)
        self.panel_n = int(panel_n)
        self.pdl = bool(pdl)
        self.n_threads = 256  # 4 tokens/CTA * 2 warps/token * 32 lanes
        self.iters_per_warp = 16  # 512 blocks / 32 lanes

        self.num_panels = (self.seq_len + self.panel_n - 1) // self.panel_n
        self.panel_m_pad = ((self.panel_n + 127) // 128) * 128
        self.num_rm = self.panel_m_pad // 128
        self.panel_sfb_u32_stride = (self.panel_m_pad * _K_BLOCKS) // 4
        self.grid_x = self.num_panels * self.num_rm * 32

    @cute.jit
    def __call__(
        self,
        ffn_fp8: cute.Tensor,
        down_input_scale: cute.Tensor,
        out_fp4_u8: cute.Tensor,
        out_sfb_u32: cute.Tensor,
        out_x_gs: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(ffn_fp8, down_input_scale, out_fp4_u8, out_sfb_u32, out_x_gs).launch(
            grid=(self.grid_x, 1, 1),
            block=(self.n_threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        ffn_fp8: cute.Tensor,
        down_input_scale: cute.Tensor,
        out_fp4_u8: cute.Tensor,
        out_sfb_u32: cute.Tensor,
        out_x_gs: cute.Tensor,
    ):
        @cute.struct
        class Storage:
            blk_amax_u8: cute.struct.MemRange[Uint8, 4 * _K_BLOCKS]  # 4 KiB
            wmax: cute.struct.MemRange[Float32, 8]
            inv_6gs: cute.struct.MemRange[Float32, 4]

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        smem_am_u8 = storage.blk_amax_u8.get_tensor(cute.make_layout((4, _K_BLOCKS), stride=(_K_BLOCKS, 1)))
        smem_am_u32 = cute.make_tensor(
            cute.recast_ptr(smem_am_u8.iterator, dtype=Uint32),
            cute.make_layout((4, _REST_K), stride=(_REST_K, 1)),
        )
        smem_wmax = storage.wmax.get_tensor(cute.make_layout((8,)))
        smem_inv = storage.inv_6gs.get_tensor(cute.make_layout((4,)))

        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        r = bid & Int32(31)
        tmp = bid >> Int32(5)
        rm = tmp % Int32(self.num_rm)
        panel = tmp // Int32(self.num_rm)

        sg = warp >> Int32(1)
        half = warp & Int32(1)
        local_row = rm * Int32(128) + sg * Int32(32) + r
        row = panel * Int32(self.panel_n) + local_row
        valid = (local_row < Int32(self.panel_n)) and (row < Int32(self.seq_len))

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        in_row_ptr = Int64(ffn_fp8.iterator.toint()) + Int64(row) * Int64(FFN_SIZE)
        out_row_ptr = Int64(out_fp4_u8.iterator.toint()) + Int64(row) * Int64(FFN_SIZE // 2)
        k_blk_start = half * Int32(512)

        wmax = Float32(0.0)
        if valid:
            # 2-stage software-pipelined LDG.128 -> quantize -> STG.64
            k0 = k_blk_start + lane
            w0, w1, w2, w3 = load_v4_u32(in_row_ptr + Int64(k0) * Int64(16))
            for it in cutlass.range(self.iters_per_warp - 1, unroll=2):
                k_cur = k_blk_start + it * Int32(32) + lane
                k_nxt = k_cur + Int32(32)
                n0, n1, n2, n3 = load_v4_u32(in_row_ptr + Int64(k_nxt) * Int64(16))
                am, am_b, p0, p1 = _quant16_fp8_to_e2m1x16_u8am(w0, w1, w2, w3)
                store_u32x2_global(out_row_ptr + Int64(k_cur) * Int64(8), p0, p1)
                smem_am_u8[sg, k_cur] = am_b.to(Uint8)
                wmax = _fmax2(wmax, am)
                w0, w1, w2, w3 = n0, n1, n2, n3
            k_last = k_blk_start + Int32((self.iters_per_warp - 1) * 32) + lane
            am, am_b, p0, p1 = _quant16_fp8_to_e2m1x16_u8am(w0, w1, w2, w3)
            store_u32x2_global(out_row_ptr + Int64(k_last) * Int64(8), p0, p1)
            smem_am_u8[sg, k_last] = am_b.to(Uint8)
            wmax = _fmax2(wmax, am)

            # Invalidate dead dirty ffn_fp8 lines in L2 without DRAM writeback (64 lines/warp = 128 lines/row).
            line_off = half * Int32(64)
            for c in cutlass.range_constexpr(2):
                discard_l2_128b(in_row_ptr + Int64((line_off + Int32(c * 32) + lane) * Int32(128)))

            for off in cutlass.range_constexpr(5):
                wmax = _fmax2(wmax, cute.arch.shuffle_sync_op(wmax, 16 >> off, kind=nvvm.ShflKind.bfly))

        if lane == Int32(0):
            smem_wmax[warp] = wmax
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.barrier()

        if tid < Int32(4):
            local_r_i = rm * Int32(128) + tid * Int32(32) + r
            row_i = panel * Int32(self.panel_n) + local_r_i
            if (local_r_i < Int32(self.panel_n)) and (row_i < Int32(self.seq_len)):
                tok_amax = _fmax2(smem_wmax[tid * Int32(2)], smem_wmax[tid * Int32(2) + Int32(1)])
                tok_gs_fp8 = tok_amax / Float32(2688.0)
                if tok_gs_fp8 < Float32(1.0e-30):
                    tok_gs_fp8 = Float32(1.0e-30)
                out_x_gs[row_i] = tok_gs_fp8 * down_input_scale[0]
                smem_inv[tid] = Float32(1.0) / cute.math.mul(Float32(6.0), tok_gs_fp8, rounding=RN)
            else:
                smem_inv[tid] = Float32(0.0)
        cute.arch.barrier()

        # 256 threads == _REST_K: 1-step coalesced STG.128 writing all 4 subgroup SFB words for kq=tid.
        sfb_ptr_base = Int64(out_sfb_u32.iterator.toint())
        sfb_panel_rm_r = panel * Int32(self.panel_sfb_u32_stride) + rm * Int32(_REST_K * 128) + r * Int32(4)
        kq = tid
        sf_words = cute.make_rmem_tensor((4,), Uint32)
        for w in cutlass.range_constexpr(4):
            inv_s = smem_inv[w]
            if inv_s > Float32(0.0):
                sf_words[w] = _scale_e4m3x4_fp32_to_e4m3x4_u32(smem_am_u32[w, kq], inv_s)
            else:
                sf_words[w] = Uint32(0)
        sfb_byte_ptr = sfb_ptr_base + Int64(sfb_panel_rm_r + kq * Int32(128)) * Int64(4)
        store_v4_u32_global(sfb_byte_ptr, sf_words[0], sf_words[1], sf_words[2], sf_words[3])


_plans = {}


def quant_ffn_fp8_to_nvfp4(
    ffn_fp8,
    down_input_scale,
    *,
    out_fp4_u8,
    out_sfb,
    out_x_gs,
    seq_len: int,
    panel_n: int,
    pdl: bool = True,
):
    """Quantize FC1's ffn_fp8 into NVFP4 activations + BlockScaledBasicChunk SFB + per-token x_gs."""
    out_sfb_u32 = out_sfb.view(torch.uint32)
    key = (ffn_fp8.device, int(seq_len), int(panel_n), bool(pdl))
    if key not in _plans:
        kernel = QuantFFNNVFP4Kernel(seq_len=int(seq_len), panel_n=int(panel_n), pdl=bool(pdl))
        _plans[key] = cute.compile(
            kernel,
            make_fake_tensor_like(ffn_fp8, cutlass.Float8E4M3FN, assumed_align=16),
            make_fake_tensor_like(down_input_scale, cutlass.Float32),
            make_fake_tensor_like(out_fp4_u8, cutlass.Uint8, assumed_align=16),
            make_fake_tensor_like(out_sfb_u32, cutlass.Uint32, assumed_align=16),
            make_fake_tensor_like(out_x_gs, cutlass.Float32),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _plans[key](ffn_fp8, down_input_scale, out_fp4_u8, out_sfb_u32, out_x_gs)

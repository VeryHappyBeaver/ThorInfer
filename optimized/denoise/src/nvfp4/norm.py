# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Fused AdaRMSNorm + online RHT-16 dynamic per-token NVFP4 quantization and downstream L2 prefetch."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32, Int32, Int64
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass._mlir.dialects import nvvm
import torch

from optimized.denoise.src.constants import SUFFIX_TOKENS
from optimized.denoise.src.cute_utils import RN, bulk_prefetch_l2, make_fake_tensor_like
from optimized.denoise.src.nvfp4.quant import apply_rht16_inplace, quantize_block_to_nvfp4


class AdaRMSNormNVFP4Kernel:
    """Grid=(10,), Block=(64,): AdaRMSNorm + in-register 16-pt RHT + online dynamic per-token NVFP4."""

    def __init__(self, *, eps: float, pdl: bool, prefetch_bytes_per_cta: int):
        self.eps = eps
        self.pdl = pdl
        self.prefetch_bytes_per_cta = prefetch_bytes_per_cta

    @cute.jit
    def __call__(
        self,
        residual: cute.Tensor,
        alpha: cute.Tensor,
        shift: cute.Tensor,
        out_fp4_u32: cute.Tensor,
        out_sfb: cute.Tensor,
        out_x_gs: cute.Tensor,
        prefetch_buf: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual, alpha, shift, out_fp4_u32, out_sfb, out_x_gs, prefetch_buf,
        ).launch(
            grid=(SUFFIX_TOKENS, 1, 1),
            block=(64, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Tensor,
        alpha: cute.Tensor,
        shift: cute.Tensor,
        out_fp4_u32: cute.Tensor,
        out_sfb: cute.Tensor,
        out_x_gs: cute.Tensor,
        prefetch_buf: cute.Tensor,
    ):
        @cute.struct
        class Storage:
            warp_sums: cute.struct.MemRange[Float32, 2]
            warp_max: cute.struct.MemRange[Float32, 2]

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        scratch = storage.warp_sums.get_tensor(cute.make_layout((2,)))
        wmax_smem = storage.warp_max.get_tensor(cute.make_layout((2,)))

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        base_col = tid * 16

        # Preload cold modulation parameters before PDL wait.
        a_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        s_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for j in cutlass.range_constexpr(16):
            a_reg[j] = alpha[base_col + j]
            s_reg[j] = shift[base_col + j]

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # Load residual row into registers.
        x_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        sq_sum = Float32(0.0)
        for j in cutlass.range_constexpr(16):
            v = residual[row, base_col + j].to(Float32)
            x_reg[j] = v
            sq_sum = cute.math.fma(v, v, sq_sum, rounding=RN)

        # Issue downstream [SFA | W_fp4] L2 prefetch (LN1 -> QKV, LN2 -> FC1) after residual is in registers.
        if cutlass.const_expr(self.prefetch_bytes_per_cta > 0):
            if tid == 0:
                base_ptr = prefetch_buf.iterator.toint()
                addr = Int64(base_ptr) + Int64(row) * Int64(self.prefetch_bytes_per_cta)
                bulk_prefetch_l2(addr, Int32(self.prefetch_bytes_per_cta))

        # Single-barrier 2-warp reduction for RMSNorm.
        for off in cutlass.range_constexpr(5):
            sq_sum = sq_sum + cute.arch.shuffle_sync_op(sq_sum, 16 >> off, kind=nvvm.ShflKind.bfly)
        if lane == 0:
            scratch[warp] = sq_sum
        cute.arch.barrier()
        total_sq = scratch[0] + scratch[1]
        mean_sq = cute.math.fma(total_sq, Float32(1.0 / 1024.0), Float32(self.eps), rounding=RN)
        rstd = cute.math.rsqrt(mean_sq, fastmath=False)

        # Modulate with BF16 rounding, then apply RHT-16 and online dynamic per-token NVFP4 quantization.
        n_reg = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for j in cutlass.range_constexpr(16):
            aff = cute.math.mul(x_reg[j], a_reg[j], rounding=RN)
            mod_bf16 = cute.math.fma(aff, rstd, s_reg[j], rounding=RN).to(cutlass.BFloat16)
            n_reg[j] = mod_bf16.to(Float32)

        blk_amax = apply_rht16_inplace(n_reg)
        quantize_block_to_nvfp4(
            n_reg, blk_amax, wmax_smem,
            row=row, k_blk=tid, tid=tid, warp=warp, lane=lane,
            num_warps=2, hadamard_scale=4.0,
            out_fp4_u32=out_fp4_u32, out_sfb=out_sfb, out_x_gs=out_x_gs,
        )


_norm_nvfp4_plans = {}


def adarms_norm_nvfp4(
    residual,
    alpha,
    shift,
    *,
    out_fp4_u8,
    out_sfb,
    out_x_gs,
    eps,
    pdl=True,
    prefetch_buf=None,
    prefetch_bytes_per_cta=0,
):
    """Fused AdaRMSNorm + RHT-16 -> dynamic per-token NVFP4 ([16, 512] u8 + [8192] SFB + [10] x_gs) + L2 prefetch."""
    if prefetch_buf is not None and prefetch_bytes_per_cta > 0:
        if (
            not prefetch_buf.is_contiguous()
            or prefetch_bytes_per_cta % 16 != 0
            or SUFFIX_TOKENS * prefetch_bytes_per_cta > prefetch_buf.nbytes
        ):
            raise ValueError(
                f"Invalid L2 prefetch config: bytes_per_cta={prefetch_bytes_per_cta}, "
                f"buf nbytes={prefetch_buf.nbytes}"
            )
    else:
        prefetch_buf = out_fp4_u8.view(-1)
        prefetch_bytes_per_cta = 0
    out_fp4_u32 = out_fp4_u8.view(torch.uint32)
    key = (residual.device, float(eps), bool(pdl), int(prefetch_bytes_per_cta))
    if key not in _norm_nvfp4_plans:
        k_obj = AdaRMSNormNVFP4Kernel(
            eps=float(eps), pdl=bool(pdl), prefetch_bytes_per_cta=int(prefetch_bytes_per_cta),
        )
        _norm_nvfp4_plans[key] = cute.compile(
            k_obj,
            make_fake_tensor_like(residual, cutlass.BFloat16),
            make_fake_tensor_like(alpha, cutlass.Float32),
            make_fake_tensor_like(shift, cutlass.Float32),
            make_fake_tensor_like(out_fp4_u32, cutlass.Uint32, assumed_align=16),
            make_fake_tensor_like(out_sfb, cutlass.Float8E4M3FN),
            make_fake_tensor_like(out_x_gs, cutlass.Float32),
            make_fake_tensor_like(prefetch_buf, cutlass.Uint8, assumed_align=16),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _norm_nvfp4_plans[key](
        residual, alpha, shift, out_fp4_u32, out_sfb, out_x_gs, prefetch_buf,
    )

# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Persistent NVFP4 W4A4 Gate/Up projection writing exact FP32 GeGLU activations."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as blackwell
import cutlass.utils.blockscaled_layout as blockscaled
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import LayoutEnum

from optimized.denoise.src.constants import SUFFIX_TOKENS
from optimized.denoise.src.cute_utils import (
    RN,
    WarpGroupBarrier,
    geglu_f32,
    make_fake_tensor_like,
    tail_accumulator,
)


@cute.jit
def _store_geglu_tile(
    values, out_f32, base, lch0, lch1, lch_tail,
    tok_g0_0, tok_g0_1, tok_g1_0, tok_g1_1, quarter,
    g0, u0, g1, u1, gt, ut,
    x_g0_0, x_g0_1, x_g1_0, x_g1_1, x_tail,
):
    """Dequantize one 64-output-channel GeGLU tile (tokens 0..7 + 4-way balanced tail 8..9)."""
    out_f32[tok_g0_0, base + lch0] = geglu_f32(
        cute.math.mul(values[0], cute.math.mul(g0, x_g0_0, rounding=RN), rounding=RN),
        cute.math.mul(values[2], cute.math.mul(u0, x_g0_0, rounding=RN), rounding=RN),
    )
    out_f32[tok_g0_1, base + lch0] = geglu_f32(
        cute.math.mul(values[1], cute.math.mul(g0, x_g0_1, rounding=RN), rounding=RN),
        cute.math.mul(values[3], cute.math.mul(u0, x_g0_1, rounding=RN), rounding=RN),
    )
    out_f32[tok_g1_0, base + lch1] = geglu_f32(
        cute.math.mul(values[8], cute.math.mul(g1, x_g1_0, rounding=RN), rounding=RN),
        cute.math.mul(values[10], cute.math.mul(u1, x_g1_0, rounding=RN), rounding=RN),
    )
    out_f32[tok_g1_1, base + lch1] = geglu_f32(
        cute.math.mul(values[9], cute.math.mul(g1, x_g1_1, rounding=RN), rounding=RN),
        cute.math.mul(values[11], cute.math.mul(u1, x_g1_1, rounding=RN), rounding=RN),
    )
    gate_acc = tail_accumulator(values[4], values[5], values[12], values[13], quarter)
    up_acc = tail_accumulator(values[6], values[7], values[14], values[15], quarter)
    out_f32[8 + quarter % 2, base + lch_tail] = geglu_f32(
        cute.math.mul(gate_acc, cute.math.mul(gt, x_tail, rounding=RN), rounding=RN),
        cute.math.mul(up_acc, cute.math.mul(ut, x_tail, rounding=RN), rounding=RN),
    )


class GateUpKernel:
    """Grid=40 (2 CTA/SM) persistent NVFP4 Gate/Up kernel emitting exact FP32 GeGLU [10, 4096]."""

    def __init__(self, pdl=True, *, early_ld_k=2, stages=3):
        self.n = 8192
        self.k = 1024
        self.m = SUFFIX_TOKENS
        self.m_padded = 16
        self.sf_vec_size = 16
        self.tile = (128, 16, 256)
        self.tile_sfb = (128, 128, 256)
        self.total_tiles = self.n // 128  # 64
        self.grid_ctas = 40
        self.stages = stages
        self.k_tiles = 4  # 1024 / 256
        self.mma_inst_tile_k = 4  # 256 / 64
        self.num_acc_slots = 2
        self.num_acc_cols = 16 * self.num_acc_slots  # 32 cols (0..31)
        self.num_sfa_cols = 16                       # 16 cols (32..47)
        self.num_sfb_cols_per_k = 16                 # 64 cols (48..111)
        self.num_tmem_alloc_cols = 128               # 256/512 cols per SM @ 2 CTA/SM
        self.pdl = pdl
        self.early_ld_k = early_ld_k

    @cute.jit
    def __call__(
        self,
        x_u8: cute.Tensor,
        w_u8: cute.Tensor,
        sfa_raw: cute.Tensor,
        sfb_raw: cute.Tensor,
        out_f32: cute.Tensor,
        weight_global_scale: cute.Tensor,
        fc1_x_gs: cute.Tensor,
        stream: cuda.CUstream,
    ):
        a = cute.make_tensor(
            cute.recast_ptr(w_u8.iterator, dtype=cutlass.Float4E2M1FN),
            cute.make_layout((self.n, self.k, 1), stride=(self.k, 1, self.n * self.k)),
        )
        b = cute.make_tensor(
            cute.recast_ptr(x_u8.iterator, dtype=cutlass.Float4E2M1FN),
            cute.make_layout((self.m_padded, self.k, 1), stride=(self.k, 1, self.m_padded * self.k)),
        )
        sfa = cute.make_tensor(sfa_raw.iterator, blockscaled.tile_atom_to_shape_SF(a.shape, self.sf_vec_size))
        sfb = cute.make_tensor(sfb_raw.iterator, blockscaled.tile_atom_to_shape_SF(b.shape, self.sf_vec_size))

        mma = blackwell.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            cutlass.Float8E4M3FN, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.tile[:2],
        )
        mma_sfb = blackwell.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            cutlass.Float8E4M3FN, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.tile_sfb[:2],
        )
        cluster = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        cluster_sfb = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma_sfb.thr_id.shape,))

        # W_fp4 + SFA use a `stages`-deep ring buffer; B + SFB hold all 4 K-tiles once per CTA.
        sa = blackwell.make_smem_layout_a(mma, self.tile, cutlass.Float4E2M1FN, self.stages)
        ssfa = blockscaled.make_smem_layout_sfa(mma, self.tile, self.sf_vec_size, self.stages)
        sb = blackwell.make_smem_layout_b(mma, self.tile, cutlass.Float4E2M1FN, self.k_tiles)
        ssfb = blockscaled.make_smem_layout_sfb(mma, self.tile, self.sf_vec_size, self.k_tiles)

        sa_1 = cute.slice_(sa, (None, None, None, 0))
        sb_1 = cute.slice_(sb, (None, None, None, 0))
        ssfa_1 = cute.slice_(ssfa, (None, None, None, 0))
        ssfb_1 = cute.slice_(ssfb, (None, None, None, 0))

        a_op = blackwell.cluster_shape_to_tma_atom_A((1, 1), mma.thr_id)
        b_op = blackwell.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id)
        sfb_op = blackwell.cluster_shape_to_tma_atom_SFB((1, 1), mma.thr_id)

        atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(a_op, a, sa_1, self.tile, mma, cluster.shape)
        atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(b_op, b, sb_1, self.tile, mma, cluster.shape)
        atom_sfa, tma_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, sfa, ssfa_1, self.tile, mma, cluster.shape, internal_type=cutlass.Int16,
        )
        atom_sfb, tma_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op, sfb, ssfb_1, self.tile_sfb, mma_sfb, cluster_sfb.shape, internal_type=cutlass.Int16,
        )

        tx_a = (
            cute.size_in_bytes(cutlass.Float4E2M1FN, sa_1)
            + cute.size_in_bytes(cutlass.Float8E4M3FN, ssfa_1)
        )
        tx_x_full = self.k_tiles * (
            cute.size_in_bytes(cutlass.Float4E2M1FN, sb_1)
            + cute.size_in_bytes(cutlass.Float8E4M3FN, ssfb_1)
        )

        self.kernel(
            mma, mma_sfb,
            atom_a, tma_a, atom_b, tma_b, atom_sfa, tma_sfa, atom_sfb, tma_sfb,
            out_f32, cluster, sa, sb, ssfa, ssfb, tx_a, tx_x_full,
            weight_global_scale, fc1_x_gs,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(192, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        mma_sfb: cute.TiledMma,
        atom_a: cute.CopyAtom,
        a: cute.Tensor,
        atom_b: cute.CopyAtom,
        b: cute.Tensor,
        atom_sfa: cute.CopyAtom,
        sfa: cute.Tensor,
        atom_sfb: cute.CopyAtom,
        sfb: cute.Tensor,
        out_f32: cute.Tensor,
        cluster: cute.Layout,
        sa: cute.ComposedLayout,
        sb: cute.ComposedLayout,
        ssfa: cute.Layout,
        ssfb: cute.Layout,
        tx_a: cutlass.Constexpr[int],
        tx_x_full: cutlass.Constexpr[int],
        weight_global_scale: cute.Tensor,
        fc1_x_gs: cute.Tensor,
    ):
        @cute.struct
        class Storage:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.stages]
            x_ready: cutlass.Int64
            acc_done0: cutlass.Int64
            acc_done1: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        shared_a = allocator.allocate_tensor(cutlass.Float4E2M1FN, sa.outer, byte_alignment=128, swizzle=sa.inner)
        shared_b = allocator.allocate_tensor(cutlass.Float4E2M1FN, sb.outer, byte_alignment=128, swizzle=sb.inner)
        shared_sfa = allocator.allocate_tensor(cutlass.Float8E4M3FN, ssfa, byte_alignment=128)
        shared_sfb = allocator.allocate_tensor(cutlass.Float8E4M3FN, ssfb, byte_alignment=128)

        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_id, _, _ = cute.arch.block_idx()
        has_second = cta_id < (self.total_tiles - self.grid_ctas)

        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_a,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        if tid == 0:
            cute.arch.mbarrier_init(storage.x_ready.ptr, 1)
            cute.arch.mbarrier_init(storage.acc_done0.ptr, 1)
            cute.arch.mbarrier_init(storage.acc_done1.ptr, 1)
            cute.arch.mbarrier_init_fence()

        barrier = WarpGroupBarrier(barrier_id=1, num_threads=160)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr,
            barrier_for_retrieve=barrier,
            allocator_warp_id=0,
            is_two_cta=False,
            num_allocated_columns=0,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        thr_mma = mma.get_slice(0)
        thr_mma_sfb = mma_sfb.get_slice(0)
        acc_shape = mma.partition_shape_C(self.tile[:2])
        acc_layout = mma.make_fragment_C(cute.append(acc_shape, self.num_acc_slots)).layout

        pipeline_init_wait(cluster_shape_mn=(1, 1))
        tmem.allocate(self.num_tmem_alloc_cols)
        tmem.relinquish_alloc_permit()
        if warp <= 4:
            tmem.wait_for_alloc()

        # Warp 5: Load Full-X + Full-SFB once, then stream W_fp4 + SFA for 1 or 2 tiles.
        if warp == 5:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_sfa)
            cpasync.prefetch_descriptor(atom_sfb)

            ga = cute.local_tile(a, cute.slice_(self.tile, (None, 0, None)), (None, None, None))
            gb = cute.local_tile(b, cute.slice_(self.tile, (0, None, None)), (None, None, None))
            gsfa = cute.local_tile(sfa, cute.slice_(self.tile, (None, 0, None)), (None, None, None))
            gsfb = cute.local_tile(sfb, cute.slice_(self.tile_sfb, (0, None, None)), (None, None, None))

            dst_a, src_a = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1),
                cute.group_modes(shared_a, 0, 3), cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_b, src_b = cpasync.tma_partition(
                atom_b, 0, cute.make_layout(1),
                cute.group_modes(shared_b, 0, 3), cute.group_modes(thr_mma.partition_B(gb), 0, 3),
            )
            dst_sfa, src_sfa = cpasync.tma_partition(
                atom_sfa, 0, cute.make_layout(1),
                cute.group_modes(shared_sfa, 0, 3), cute.group_modes(thr_mma.partition_A(gsfa), 0, 3),
            )
            dst_sfa, src_sfa = cute.filter_zeros(dst_sfa), cute.filter_zeros(src_sfa)
            dst_sfb, src_sfb = cpasync.tma_partition(
                atom_sfb, 0, cute.make_layout(1),
                cute.group_modes(shared_sfb, 0, 3), cute.group_modes(thr_mma_sfb.partition_B(gsfb), 0, 3),
            )
            dst_sfb, src_sfb = cute.filter_zeros(dst_sfb), cute.filter_zeros(src_sfb)

            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()

            # Load all 4 K-tiles of X_fp4 and SFB once under x_ready mbarrier.
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(storage.x_ready.ptr, tx_x_full)
            for k in cutlass.range_constexpr(self.k_tiles):
                cute.copy(atom_b, src_b[None, 0, k, 0], dst_b[None, k], tma_bar_ptr=storage.x_ready.ptr)
                cute.copy(atom_sfb, src_sfb[None, 0, k, 0], dst_sfb[None, k], tma_bar_ptr=storage.x_ready.ptr)

            # Tile 0: W_fp4 + SFA only.
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.producer_acquire(state)
                signal = ab.producer_get_barrier(state)
                cute.copy(atom_a, src_a[None, cta_id, k, 0], dst_a[None, state.index], tma_bar_ptr=signal)
                cute.copy(atom_sfa, src_sfa[None, cta_id, k, 0], dst_sfa[None, state.index], tma_bar_ptr=signal)
                state.advance()

            # Optional Tile 1: cta_id + grid_ctas.
            if has_second:
                tile1 = cta_id + self.grid_ctas
                for k in cutlass.range(self.k_tiles, unroll=1):
                    ab.producer_acquire(state)
                    signal = ab.producer_get_barrier(state)
                    cute.copy(atom_a, src_a[None, tile1, k, 0], dst_a[None, state.index], tma_bar_ptr=signal)
                    cute.copy(atom_sfa, src_sfa[None, tile1, k, 0], dst_sfa[None, state.index], tma_bar_ptr=signal)
                    state.advance()
            ab.producer_tail(state)

        # Warp 4: Copy Full-SFB once to TMEM, then run Tile 0 (and Tile 1) MMA using 2 Acc slots.
        if warp == 4:
            ra = mma.make_fragment_A(shared_a)
            rb = mma.make_fragment_B(shared_b)
            acc_tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(acc_tmem_ptr, acc_layout)

            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_cols, dtype=cutlass.Float8E4M3FN,
            )
            ssfa_1 = cute.slice_(ssfa, (None, None, None, 0))
            ssfb_1 = cute.slice_(ssfb, (None, None, None, 0))
            tCtSFA_layout = blockscaled.make_tmem_layout_sfa(mma, self.tile, self.sf_vec_size, ssfa_1)
            tCtSFB_layout = blockscaled.make_tmem_layout_sfb(mma, self.tile, self.sf_vec_size, ssfb_1)
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), cutlass.Float8E4M3FN,
            )
            s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, cute.filter_zeros(tCtSFA))
            thr_s2t_sfa = s2t_sfa.get_slice(0)
            tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
                s2t_sfa, thr_s2t_sfa.partition_S(cute.filter_zeros(shared_sfa)),
            )
            tCtSFA_s2t = thr_s2t_sfa.partition_D(cute.filter_zeros(tCtSFA))

            # Prepare 4 resident TMEM slices for Full-SFB (k=0..3).
            sfb_base = acc_tmem_ptr + self.num_acc_cols + self.num_sfa_cols
            tCtSFB_0 = cute.make_tensor(cute.recast_ptr(sfb_base + 0 * 16, dtype=cutlass.Float8E4M3FN), tCtSFB_layout)
            tCtSFB_1 = cute.make_tensor(cute.recast_ptr(sfb_base + 1 * 16, dtype=cutlass.Float8E4M3FN), tCtSFB_layout)
            tCtSFB_2 = cute.make_tensor(cute.recast_ptr(sfb_base + 2 * 16, dtype=cutlass.Float8E4M3FN), tCtSFB_layout)
            tCtSFB_3 = cute.make_tensor(cute.recast_ptr(sfb_base + 3 * 16, dtype=cutlass.Float8E4M3FN), tCtSFB_layout)

            s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, cute.filter_zeros(tCtSFB_0))
            thr_s2t_sfb = s2t_sfb.get_slice(0)
            tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                s2t_sfb, thr_s2t_sfb.partition_S(cute.filter_zeros(shared_sfb)),
            )

            # Wait once for Full-X + Full-SFB TMA, then copy all 4 SFB slices to TMEM once.
            cute.arch.mbarrier_wait(storage.x_ready.ptr, 0)
            cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, 0)], thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB_0)))
            cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, 1)], thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB_1)))
            cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, 2)], thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB_2)))
            cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, 3)], thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB_3)))

            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            sfb_slices = (tCtSFB_0, tCtSFB_1, tCtSFB_2, tCtSFB_3)

            # Tile 0 -> Acc slot 0.
            dst0 = acc[None, None, None, 0]
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for k in cutlass.range_constexpr(self.k_tiles):
                tCtSFB_k = sfb_slices[k]
                ab.consumer_wait(read)
                cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, read.index)], tCtSFA_s2t)
                for part in cutlass.range(self.mma_inst_tile_k, unroll_full=True):
                    mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, part)].iterator)
                    mma.set(tcgen05.Field.SFB, tCtSFB_k[(None, None, part)].iterator)
                    cute.gemm(
                        mma, dst0,
                        ra[(None, None, part, read.index)],
                        rb[(None, None, part, k)],
                        dst0,
                    )
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                ab.consumer_release(read)
                if cutlass.const_expr(self.pdl and self.early_ld_k >= 0 and k == self.early_ld_k):
                    if not has_second:
                        cute.arch.griddepcontrol_launch_dependents()
                read.advance()
            if cutlass.const_expr(self.pdl and self.early_ld_k < 0):
                if not has_second:
                    cute.arch.griddepcontrol_launch_dependents()
            with cute.arch.elect_one():
                tcgen05.commit(storage.acc_done0.ptr)

            # Optional Tile 1 -> Acc slot 1 (overlaps with W0-3 Tile 0 GeGLU epilogue).
            if has_second:
                dst1 = acc[None, None, None, 1]
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range_constexpr(self.k_tiles):
                    tCtSFB_k = sfb_slices[k]
                    ab.consumer_wait(read)
                    cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, read.index)], tCtSFA_s2t)
                    for part in cutlass.range(self.mma_inst_tile_k, unroll_full=True):
                        mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, part)].iterator)
                        mma.set(tcgen05.Field.SFB, tCtSFB_k[(None, None, part)].iterator)
                        cute.gemm(
                            mma, dst1,
                            ra[(None, None, part, read.index)],
                            rb[(None, None, part, k)],
                            dst1,
                        )
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab.consumer_release(read)
                    if cutlass.const_expr(self.pdl and self.early_ld_k >= 0 and k == self.early_ld_k):
                        cute.arch.griddepcontrol_launch_dependents()
                    read.advance()
                if cutlass.const_expr(self.pdl and self.early_ld_k < 0):
                    cute.arch.griddepcontrol_launch_dependents()
                with cute.arch.elect_one():
                    tcgen05.commit(storage.acc_done1.ptr)

        # Warps 0-3: Exact FP32 GeGLU (per-row w_gs + dynamic fc1_x_gs) -> direct L2-hot FP32 store.
        if warp < 4:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            epi = (cute.make_layout(self.tile[0]), cute.make_layout(self.tile[1]))
            acc_epi = cute.flat_divide(acc[(None, None), 0, 0, None], epi)
            load_atom = blackwell.get_tmem_load_op(
                self.tile, LayoutEnum.COL_MAJOR, cutlass.BFloat16, cutlass.Float32, epi, False,
            )
            load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
            thread = load.get_slice(tid)
            src = thread.partition_S(acc_epi)
            coords = thread.partition_D(
                cute.flat_divide(cute.make_identity_tensor(self.tile[:2]), epi),
            )
            values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
            c_local = coords[None, None, None, 0, 0]

            quarter = cute.arch.lane_idx() % 4
            ch_g0, tok_g0_0 = c_local[0]
            _, tok_g0_1 = c_local[1]
            ch_g1, tok_g1_0 = c_local[8]
            _, tok_g1_1 = c_local[9]
            lch0 = ch_g0 // 16 * 8 + ch_g0 % 8
            lch1 = ch_g1 // 16 * 8 + ch_g1 % 8
            lch_tail = lch0 + (quarter // 2) * 8

            # Preload Tile 0 per-row FC1 weight scales before acc_done0 (hidden behind MMA).
            base0 = cta_id * 64
            g0_t0 = weight_global_scale[0, base0 + lch0]
            u0_t0 = weight_global_scale[1, base0 + lch0]
            g1_t0 = weight_global_scale[0, base0 + lch1]
            u1_t0 = weight_global_scale[1, base0 + lch1]
            gt_t0 = weight_global_scale[0, base0 + lch_tail]
            ut_t0 = weight_global_scale[1, base0 + lch_tail]

            # Epilogue Tile 0: zero-cost PDL acquire + overlap TMEM load with dynamic fc1_x_gs reads.
            cute.arch.mbarrier_wait(storage.acc_done0.ptr, 0)
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            cute.copy(load, src[None, None, None, 0, 0, 0], values)
            x_g0_0 = fc1_x_gs[tok_g0_0]
            x_g0_1 = fc1_x_gs[tok_g0_1]
            x_g1_0 = fc1_x_gs[tok_g1_0]
            x_g1_1 = fc1_x_gs[tok_g1_1]
            x_tail = fc1_x_gs[8 + quarter % 2]
            cute.arch.fence_view_async_tmem_load()

            _store_geglu_tile(
                values, out_f32, base0, lch0, lch1, lch_tail,
                tok_g0_0, tok_g0_1, tok_g1_0, tok_g1_1, quarter,
                g0_t0, u0_t0, g1_t0, u1_t0, gt_t0, ut_t0,
                x_g0_0, x_g0_1, x_g1_0, x_g1_1, x_tail,
            )

            # Epilogue Tile 1 (if has_second; reuses dynamic token scales already in registers).
            if has_second:
                base1 = (cta_id + self.grid_ctas) * 64
                g0_t1 = weight_global_scale[0, base1 + lch0]
                u0_t1 = weight_global_scale[1, base1 + lch0]
                g1_t1 = weight_global_scale[0, base1 + lch1]
                u1_t1 = weight_global_scale[1, base1 + lch1]
                gt_t1 = weight_global_scale[0, base1 + lch_tail]
                ut_t1 = weight_global_scale[1, base1 + lch_tail]

                cute.arch.mbarrier_wait(storage.acc_done1.ptr, 0)
                cute.copy(load, src[None, None, None, 0, 0, 1], values)
                cute.arch.fence_view_async_tmem_load()

                _store_geglu_tile(
                    values, out_f32, base1, lch0, lch1, lch_tail,
                    tok_g0_0, tok_g0_1, tok_g1_0, tok_g1_1, quarter,
                    g0_t1, u0_t1, g1_t1, u1_t1, gt_t1, ut_t1,
                    x_g0_0, x_g0_1, x_g1_0, x_g1_1, x_tail,
                )

        WarpGroupBarrier(barrier_id=2, num_threads=192).arrive_and_wait()
        if warp < 4:
            tmem.free(tmem.retrieve_ptr(cutlass.Float32))


_gate_up_nvfp4_plans = {}


def project_gate_up_geglu(
    x_fp4, weight_fp4, sfa, sfb, *,
    weight_global_scale, fc1_x_gs, out_f32, pdl=True, early_ld_k=2,
):
    """Dequantize paired NVFP4 Gate/Up with per-row w_gs and dynamic fc1_x_gs; emit FP32 GeGLU."""
    key = (x_fp4.device, bool(pdl), int(early_ld_k))
    if key not in _gate_up_nvfp4_plans:
        k_obj = GateUpKernel(pdl=bool(pdl), early_ld_k=int(early_ld_k))
        _gate_up_nvfp4_plans[key] = cute.compile(
            k_obj,
            make_fake_tensor_like(x_fp4, cutlass.Uint8, assumed_align=32),
            make_fake_tensor_like(weight_fp4, cutlass.Uint8, assumed_align=32),
            make_fake_tensor_like(sfa, cutlass.Float8E4M3FN),
            make_fake_tensor_like(sfb, cutlass.Float8E4M3FN),
            make_fake_tensor_like(out_f32, cutlass.Float32),
            make_fake_tensor_like(weight_global_scale, cutlass.Float32),
            make_fake_tensor_like(fc1_x_gs, cutlass.Float32),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _gate_up_nvfp4_plans[key](x_fp4, weight_fp4, sfa, sfb, out_f32, weight_global_scale, fc1_x_gs)

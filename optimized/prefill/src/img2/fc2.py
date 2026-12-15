# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as blackwell
from cutlass.cute.nvgpu import cpasync, tcgen05

from optimized.prefill.src.constants import FFN_SIZE, HIDDEN_SIZE, IMG2_SEQ_LEN as SEQ_LEN
from optimized.prefill.src.cute_utils import WarpGroupBarrier, compile_linear, evict_first_policy, run_dual_stream
from optimized.prefill.src.linear import LinearKernel


class FC2MainKernel(LinearKernel):
    """Main branch: 3 active (2, 3, 1) 6-CTA W-multicast clusters (18 SMs) with Stream-K.

    Two-image FC2 (SEQ_LEN=712, HIDDEN_SIZE=2048, FFN_SIZE=16384 -> 8 W-blocks x 128 K-tiles
    = 1,024 W-K steps) runs on Thor's 6+6+8 GPC topology by co-scheduling two concurrent
    kernels inside the CUDA graph:
      - FC2MainKernel: (2, 3, 1) x 3 clusters (18 SMs), 918 W-K steps split 306/306/306 across
        the 3 clusters, token_tile=240 (3x240=720, 1.12% padding), 3-way hardware W multicast,
        L2::evict_first(W), true double-buffered TMEM (2x240=480 cols), ab_stages=6.
      - FC2SideKernel: (2, 1, 1) x 1 cluster (2 SMs in GPC2), remaining W7[22..128) (106 W-K
        steps x 3 token panels = 318 tile-K steps), finishing in lockstep with Main.

    Segments are ordered so split producers (W7[0..22), W4[100..128), W2[50..128)) complete
    far ahead of split consumers (W7[22..128), W4[0..100), W2[0..50)) for deterministic
    TMA Reduce-Add with zero atomic contention.
    """

    def __init__(self, pdl=True):
        super().__init__(
            HIDDEN_SIZE,
            FFN_SIZE,
            seq_len=SEQ_LEN,
            add_residual=True,
            token_tile=240,
            operand_stages=6,
            cluster_size=2,
            use_two_cta=True,
            pdl=pdl,
        )
        self.cluster_n = 3
        self.cluster_count = 3
        self.epi_n = 16
        self.output_stages = 3

    @cute.jit
    def segment_count(self, bz):
        # bz=0: 3 segs (306), bz=1: 3 segs (306), bz=2: 4 segs (306)
        n = cutlass.Int32(3)
        if bz == cutlass.Int32(2):
            n = cutlass.Int32(4)
        return n

    @cute.jit
    def get_segment(self, bz, seg):
        m_pair = cutlass.Int32(0)
        k_beg = cutlass.Int32(0)
        k_len = cutlass.Int32(128)
        if bz == cutlass.Int32(0):
            if seg == cutlass.Int32(0):
                m_pair, k_beg, k_len = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(128)
            elif seg == cutlass.Int32(1):
                m_pair, k_beg, k_len = cutlass.Int32(1), cutlass.Int32(0), cutlass.Int32(128)
            else:
                m_pair, k_beg, k_len = cutlass.Int32(2), cutlass.Int32(0), cutlass.Int32(50)
        elif bz == cutlass.Int32(1):
            if seg == cutlass.Int32(0):
                m_pair, k_beg, k_len = cutlass.Int32(3), cutlass.Int32(0), cutlass.Int32(128)
            elif seg == cutlass.Int32(1):
                m_pair, k_beg, k_len = cutlass.Int32(2), cutlass.Int32(50), cutlass.Int32(78)
            else:
                m_pair, k_beg, k_len = cutlass.Int32(4), cutlass.Int32(0), cutlass.Int32(100)
        else:
            if seg == cutlass.Int32(0):
                m_pair, k_beg, k_len = cutlass.Int32(7), cutlass.Int32(0), cutlass.Int32(22)
            elif seg == cutlass.Int32(1):
                m_pair, k_beg, k_len = cutlass.Int32(5), cutlass.Int32(0), cutlass.Int32(128)
            elif seg == cutlass.Int32(2):
                m_pair, k_beg, k_len = cutlass.Int32(4), cutlass.Int32(100), cutlass.Int32(28)
            else:
                m_pair, k_beg, k_len = cutlass.Int32(6), cutlass.Int32(0), cutlass.Int32(128)
        return m_pair, k_beg, k_len

    @cute.jit
    def _make_operands(self, x: cute.Tensor, weight: cute.Tensor):
        mma = blackwell.make_trivial_tiled_mma(
            x.element_type,
            x.element_type,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.TWO,
            self.mma_tile[:2],
        )
        cluster = cute.tiled_divide(cute.make_layout((2, self.cluster_n, 1)), (mma.thr_id.shape,))
        unit_cluster = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma.thr_id.shape,))
        sa = blackwell.make_smem_layout_a(mma, self.mma_tile, x.element_type, self.ab_stages)
        sb = blackwell.make_smem_layout_b(mma, self.mma_tile, x.element_type, self.b_stages)
        atom_a, ta = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO),
            weight,
            cute.select(sa, mode=[0, 1, 2]),
            self.mma_tile,
            mma,
            unit_cluster.shape,
        )
        atom_b, tb = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            x,
            cute.select(sb, mode=[0, 1, 2]),
            self.mma_tile,
            mma,
            cluster.shape,
        )
        return mma, cluster, sa, sb, atom_a, ta, atom_b, tb

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        accum_dequant_scale: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
        down_input_quant_inv_scale=None,
    ):
        mma, cluster, sa, sb, atom_a, ta, atom_b, tb = self._make_operands(x, weight)
        epi = (cute.make_layout(self.epilogue_channels), cute.make_layout(self.epi_n))
        sd = blackwell.make_smem_layout_epi(self.output_type, self.output_layout, epi, self.output_stages)
        out = cute.make_tensor(
            out.iterator, cute.make_layout(self.output_shape, stride=(1, self.output_shape[0]))
        )
        atom_d, td = cpasync.make_tiled_tma_atom(
            self.output_op,
            out,
            cute.slice_(sd, (None, None, 0)),
            cute.composition(cute.make_identity_layout(out.shape), epi),
        )
        self.kernel(
            mma, atom_a, ta, atom_b, tb, atom_d, td, accum_dequant_scale,
            cluster, sa, sb, sd, epi, down_input_quant_inv_scale,
        ).launch(
            grid=(2, self.cluster_n, self.cluster_count),
            block=((self.epilogue_warps + 2) * 32, 1, 1),
            cluster=(2, self.cluster_n, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def stage(
        self,
        mma,
        atom_a,
        a,
        atom_b,
        b,
        atom_d,
        out,
        accum_dequant_scale,
        cluster,
        epi,
        storage,
        shared_a,
        shared_b,
        shared_d,
        down_input_quant_inv_scale=None,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, bz = cute.arch.block_idx()
        bx = cute.arch.make_warp_uniform(bx)
        by = cute.arch.make_warp_uniform(by)
        bz = cute.arch.make_warp_uniform(bz)
        num_segs = self.segment_count(bz)

        if warp == self.epilogue_warps + 1:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_d)

        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(),
            num_stages=self.ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 1),
            enable_multicast_signaling=True,
            mcast_mode_mn=(1, 0),
            tx_count=(self.mma_tile[0] + self.tile[1]) * 128,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.accumulators.data_ptr(),
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=(self.epilogue_warps + 1) * 32)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr,
            barrier_for_retrieve=tmem_barrier,
            allocator_warp_id=0,
            is_two_cta=True,
            num_allocated_columns=0,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=(2, self.cluster_n), is_relaxed=True)
        thr_mma = mma.get_slice(bx)
        acc_shape = mma.partition_shape_C(self.mma_tile[:2])
        acc_layout = mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        pipeline_init_wait(cluster_shape_mn=(2, self.cluster_n))
        tmem.allocate(512)
        tmem.relinquish_alloc_permit()
        if warp <= self.epilogue_warps:
            tmem.wait_for_alloc()

        if warp == self.epilogue_warps + 1:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            ga = cute.local_tile(a, (self.mma_tile[0], 128), (None, None))
            gb = cute.local_tile(b, (self.tile[1], 128), (None, None))
            dst_a, src_a = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1),
                cute.group_modes(shared_a, 0, 3),
                cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_b, src_b = cpasync.tma_partition(
                atom_b, 0, cute.make_layout(1),
                cute.group_modes(shared_b, 0, 3),
                cute.group_modes(thr_mma.partition_B(gb), 0, 3),
            )
            a_mcast_mask = cpasync.create_tma_multicast_mask(cluster, (bx, 0, by, 0), mcast_mode=2)
            w_policy = evict_first_policy()
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            for seg in cutlass.range(num_segs, unroll=1):
                m_pair, k_beg, k_len = self.get_segment(bz, seg)
                for dk in cutlass.range(k_len, unroll=1):
                    k = k_beg + dk
                    ab.producer_acquire(state)
                    barrier = ab.producer_get_barrier(state)
                    if by == 0:
                        cute.copy(
                            atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                            tma_bar_ptr=barrier, mcast_mask=a_mcast_mask, cache_policy=w_policy,
                        )
                    cute.copy(
                        atom_b, src_b[None, by, k], dst_b[None, state.index],
                        tma_bar_ptr=barrier,
                    )
                    ab.producer_commit(state)
                    state.advance()
            ab.producer_tail(state)

        if warp == self.epilogue_warps:
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            if bx == 0:
                for seg in cutlass.range(num_segs, unroll=1):
                    _, _, k_len = self.get_segment(bz, seg)
                    ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_acquire(write)
                    dst = acc[None, None, None, write.index]
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for dk in cutlass.range(k_len, unroll=1):
                        ab.consumer_wait(read, ready)
                        for part in cutlass.range(4, unroll_full=True):
                            cute.gemm(
                                mma, dst,
                                ra[None, None, part, read.index],
                                rb[None, None, part, read.index],
                                dst,
                            )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab.consumer_release(read)
                        read.advance()
                        ready = cutlass.Boolean(True)
                        if dk + 1 < k_len:
                            ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_commit(write)
                    write.advance()
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            tmem_barrier.arrive()
            if bx == 0:
                acc_pipe.producer_tail(write)

        if warp < self.epilogue_warps:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self._writeback_streamk(
                acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
                tid, warp, bx, by, bz, epi, num_segs,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

    @cute.jit
    def _writeback_streamk(
        self, acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
        tid, warp, bx, by, bz, epi, num_segs,
    ):
        acc_epi = cute.flat_divide(acc[(None, None), 0, 0, None], epi)
        load_atom = blackwell.get_tmem_load_op(
            self.tile, self.output_layout, self.output_type, cutlass.Float32, epi, False
        )
        load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
        src_acc = load.get_slice(tid % 128).partition_S(acc_epi)
        coords = load.get_slice(tid % 128).partition_D(
            cute.flat_divide(cute.make_identity_tensor(self.tile[:2]), epi)
        )
        values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
        rounded = cute.make_rmem_tensor(values.shape, self.output_type)
        store_atom = blackwell.get_smem_store_op(self.output_layout, self.output_type, cutlass.Float32, load)
        store = cute.make_tiled_copy_D(store_atom, load)
        src_d = store.retile(rounded)
        dst_d = store.get_slice(tid % 128).partition_D(shared_d)
        fence = WarpGroupBarrier(barrier_id=2, num_threads=128)
        stores = pipeline.PipelineTmaStore.create(
            num_stages=self.output_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        )
        read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        store_count = cutlass.Int32(0)
        scale = accum_dequant_scale[0]
        subtiles = cutlass.Int32(self.tile[1] // self.epi_n)
        if by == self.n_tiles - 1:
            subtiles = cutlass.Int32((SEQ_LEN - (self.n_tiles - 1) * self.tile[1] + self.epi_n - 1) // self.epi_n)
        for seg in cutlass.range(num_segs, unroll=1):
            m_pair, _, _ = self.get_segment(bz, seg)
            m = cutlass.Int32(2) * m_pair + bx
            gd = cute.flat_divide(cute.local_tile(out, self.tile[:2], (m, by)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1), cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2)
            )
            acc_pipe.consumer_wait(read)
            for subtile in cutlass.range(subtiles, unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == subtiles - 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(read)
                for i in cutlass.range_constexpr(cute.size(values) // 2):
                    pair = cute.arch.mul_packed_f32x2((values[2 * i], values[2 * i + 1]), (scale, scale))
                    rounded[2 * i] = pair[0].to(self.output_type)
                    rounded[2 * i + 1] = pair[1].to(self.output_type)
                slot = store_count % self.output_stages
                cute.copy(store, src_d, dst_d[None, None, None, slot])
                cute.arch.fence_proxy("async.shared", space="cta")
                fence.arrive_and_wait()
                if warp == 0:
                    cute.copy(atom_d, tma_src[None, slot], tma_dst[None, 0, subtile])
                    stores.producer_commit()
                    stores.producer_acquire()
                fence.arrive_and_wait()
                store_count += 1
            read.advance()
        if warp == 0:
            stores.producer_tail()


class FC2SideKernel(LinearKernel):
    """Side branch: 1 active (2, 1, 1) cluster (2 SMs in GPC2) handling W7[22..128) across N0/N1/N2."""

    def __init__(self, pdl=True):
        super().__init__(
            HIDDEN_SIZE,
            FFN_SIZE,
            seq_len=SEQ_LEN,
            add_residual=True,
            token_tile=240,
            operand_stages=6,
            cluster_size=2,
            use_two_cta=True,
            pdl=pdl,
        )
        self.epi_n = 16
        self.output_stages = 3
        self.m_pair = 7
        self.k_beg = 22
        self.k_len = 106

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        accum_dequant_scale: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
        down_input_quant_inv_scale=None,
    ):
        mma, cluster, sa, sb, atom_a, ta, atom_b, tb = self._make_operands(x, weight)
        epi = (cute.make_layout(self.epilogue_channels), cute.make_layout(self.epi_n))
        sd = blackwell.make_smem_layout_epi(self.output_type, self.output_layout, epi, self.output_stages)
        out = cute.make_tensor(
            out.iterator, cute.make_layout(self.output_shape, stride=(1, self.output_shape[0]))
        )
        atom_d, td = cpasync.make_tiled_tma_atom(
            self.output_op,
            out,
            cute.slice_(sd, (None, None, 0)),
            cute.composition(cute.make_identity_layout(out.shape), epi),
        )
        self.kernel(
            mma, atom_a, ta, atom_b, tb, atom_d, td, accum_dequant_scale,
            cluster, sa, sb, sd, epi, down_input_quant_inv_scale,
        ).launch(
            grid=(2, 1, 1),
            block=((self.epilogue_warps + 2) * 32, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def stage(
        self,
        mma,
        atom_a,
        a,
        atom_b,
        b,
        atom_d,
        out,
        accum_dequant_scale,
        cluster,
        epi,
        storage,
        shared_a,
        shared_b,
        shared_d,
        down_input_quant_inv_scale=None,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, _, _ = cute.arch.block_idx()
        bx = cute.arch.make_warp_uniform(bx)

        if warp == self.epilogue_warps + 1:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_d)

        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(),
            num_stages=self.ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 1),
            enable_multicast_signaling=True,
            tx_count=(self.mma_tile[0] + self.tile[1]) * 128,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.accumulators.data_ptr(),
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=(self.epilogue_warps + 1) * 32)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr,
            barrier_for_retrieve=tmem_barrier,
            allocator_warp_id=0,
            is_two_cta=True,
            num_allocated_columns=0,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)
        thr_mma = mma.get_slice(bx)
        acc_shape = mma.partition_shape_C(self.mma_tile[:2])
        acc_layout = mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        pipeline_init_wait(cluster_shape_mn=(2, 1))
        tmem.allocate(512)
        tmem.relinquish_alloc_permit()
        if warp <= self.epilogue_warps:
            tmem.wait_for_alloc()

        if warp == self.epilogue_warps + 1:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            ga = cute.local_tile(a, (self.mma_tile[0], 128), (None, None))
            gb = cute.local_tile(b, (self.tile[1], 128), (None, None))
            dst_a, src_a = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1),
                cute.group_modes(shared_a, 0, 3),
                cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_b, src_b = cpasync.tma_partition(
                atom_b, 0, cute.make_layout(1),
                cute.group_modes(shared_b, 0, 3),
                cute.group_modes(thr_mma.partition_B(gb), 0, 3),
            )
            w_policy = evict_first_policy()
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            for panel in cutlass.range(3, unroll=1):
                for dk in cutlass.range(self.k_len, unroll=1):
                    # Reverse K on middle panel (snake) for L2 warmth.
                    k = cutlass.Int32(self.k_beg) + dk
                    if panel == cutlass.Int32(1):
                        k = cutlass.Int32(self.k_beg + self.k_len - 1) - dk
                    ab.producer_acquire(state)
                    barrier = ab.producer_get_barrier(state)
                    if panel == cutlass.Int32(2):
                        cute.copy(
                            atom_a, src_a[None, cutlass.Int32(self.m_pair), k], dst_a[None, state.index],
                            tma_bar_ptr=barrier, cache_policy=w_policy,
                        )
                    else:
                        cute.copy(
                            atom_a, src_a[None, cutlass.Int32(self.m_pair), k], dst_a[None, state.index],
                            tma_bar_ptr=barrier,
                        )
                    cute.copy(
                        atom_b, src_b[None, panel, k], dst_b[None, state.index],
                        tma_bar_ptr=barrier,
                    )
                    ab.producer_commit(state)
                    state.advance()
            ab.producer_tail(state)

        if warp == self.epilogue_warps:
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            if bx == 0:
                for panel in cutlass.range(3, unroll=1):
                    ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_acquire(write)
                    dst = acc[None, None, None, write.index]
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for dk in cutlass.range(self.k_len, unroll=1):
                        ab.consumer_wait(read, ready)
                        for part in cutlass.range(4, unroll_full=True):
                            cute.gemm(
                                mma, dst,
                                ra[None, None, part, read.index],
                                rb[None, None, part, read.index],
                                dst,
                            )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab.consumer_release(read)
                        read.advance()
                        ready = cutlass.Boolean(True)
                        if dk + 1 < self.k_len:
                            ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_commit(write)
                    write.advance()
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            tmem_barrier.arrive()
            if bx == 0:
                acc_pipe.producer_tail(write)

        if warp < self.epilogue_warps:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self._writeback_side(
                acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
                tid, warp, bx, epi,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

    @cute.jit
    def _writeback_side(self, acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe, tid, warp, bx, epi):
        acc_epi = cute.flat_divide(acc[(None, None), 0, 0, None], epi)
        load_atom = blackwell.get_tmem_load_op(
            self.tile, self.output_layout, self.output_type, cutlass.Float32, epi, False
        )
        load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
        src_acc = load.get_slice(tid % 128).partition_S(acc_epi)
        coords = load.get_slice(tid % 128).partition_D(
            cute.flat_divide(cute.make_identity_tensor(self.tile[:2]), epi)
        )
        values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
        rounded = cute.make_rmem_tensor(values.shape, self.output_type)
        store_atom = blackwell.get_smem_store_op(self.output_layout, self.output_type, cutlass.Float32, load)
        store = cute.make_tiled_copy_D(store_atom, load)
        src_d = store.retile(rounded)
        dst_d = store.get_slice(tid % 128).partition_D(shared_d)
        fence = WarpGroupBarrier(barrier_id=2, num_threads=128)
        stores = pipeline.PipelineTmaStore.create(
            num_stages=self.output_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        )
        read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        store_count = cutlass.Int32(0)
        scale = accum_dequant_scale[0]
        m = cutlass.Int32(2 * self.m_pair) + bx
        for panel in cutlass.range(3, unroll=1):
            subtiles = cutlass.Int32(self.tile[1] // self.epi_n)
            if panel == cutlass.Int32(2):
                subtiles = cutlass.Int32((SEQ_LEN - 2 * self.tile[1] + self.epi_n - 1) // self.epi_n)
            gd = cute.flat_divide(cute.local_tile(out, self.tile[:2], (m, panel)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1), cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2)
            )
            acc_pipe.consumer_wait(read)
            for subtile in cutlass.range(subtiles, unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == subtiles - 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(read)
                for i in cutlass.range_constexpr(cute.size(values) // 2):
                    pair = cute.arch.mul_packed_f32x2((values[2 * i], values[2 * i + 1]), (scale, scale))
                    rounded[2 * i] = pair[0].to(self.output_type)
                    rounded[2 * i + 1] = pair[1].to(self.output_type)
                slot = store_count % self.output_stages
                cute.copy(store, src_d, dst_d[None, None, None, slot])
                cute.arch.fence_proxy("async.shared", space="cta")
                fence.arrive_and_wait()
                if warp == 0:
                    cute.copy(atom_d, tma_src[None, slot], tma_dst[None, 0, subtile])
                    stores.producer_commit()
                    stores.producer_acquire()
                fence.arrive_and_wait()
                store_count += 1
            read.advance()
        if warp == 0:
            stores.producer_tail()


_plans = {}


def project_ffn_output_add_(x, weight, *, accum_dequant_scale, residual, pdl=True):
    """Scale the down projection, round it to BF16 and add to residual in place."""
    key = (x.device, pdl)
    if key not in _plans:
        main_plan = compile_linear(
            FC2MainKernel(pdl), (x, weight, accum_dequant_scale, residual), fmad=False,
        )
        side_plan = compile_linear(
            FC2SideKernel(pdl), (x, weight, accum_dequant_scale, residual), fmad=False,
        )
        _plans[key] = (main_plan, side_plan)
    main_plan, side_plan = _plans[key]
    run_dual_stream(main_plan, side_plan, x, weight, accum_dequant_scale, residual, device=x.device)

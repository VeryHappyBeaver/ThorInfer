# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Two-image attention output projection (20-SM 2-CTA) and prefix projector (20-SM 1-CTA)."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Int32, const_expr
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
from cutlass.utils import LayoutEnum
import cutlass.utils.blackwell_helpers as blackwell
import torch

from optimized.encode.src.constants import (
    BATCH_SIZE,
    EMBED_DIM,
    HIDDEN_DIM,
    IMG2_IMAGE_COUNT as IMAGE_COUNT,
    IMG2_IMAGE_TOKENS as IMAGE_TOKENS,
)
from optimized.encode.src.cute_utils import WarpGroupBarrier, compile_linear
from optimized.encode.src.linear import LinearKernel, write_prefix_tail, writeback_bf16_2cta


class OutProjKernel:
    """20-SM 2-CTA (2,1,1)x10 full-X resident O projection with 8-stage W ring and bit-exact TMA Reduce-Add."""

    tile = (128, 256, 128)
    cta_tile = (64, 256, 128)
    weight_stages = 8
    k_tiles = HIDDEN_DIM // tile[2]  # 9
    input_stages = k_tiles
    accumulator_stages = 2
    output_stages = 2
    tmem_columns = 256
    output_type = cutlass.BFloat16

    def __init__(self, pdl=True):
        self.pdl = pdl

    @cute.jit
    def __call__(
        self, x: cute.Tensor, weight: cute.Tensor, bias: cute.Tensor,
        dequant_scale: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream,
    ):
        mma = blackwell.make_trivial_tiled_mma(
            x.element_type, x.element_type, tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K, cutlass.Float32, tcgen05.CtaGroup.TWO,
            self.tile[:2],
        )
        cluster = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma.thr_id.shape,))
        sw = blackwell.make_smem_layout_a(mma, self.tile, x.element_type, self.weight_stages)
        sx = blackwell.make_smem_layout_b(mma, self.tile, x.element_type, self.input_stages)
        epi = (cute.make_layout(64), cute.make_layout((32, 2), stride=(1, 128)))
        sd = blackwell.make_smem_layout_epi(
            self.output_type, LayoutEnum.COL_MAJOR, epi, self.output_stages,
        )
        atom_w, tw = cute.nvgpu.make_tiled_tma_atom_A(
            blackwell.cluster_shape_to_tma_atom_A((2, 1), mma.thr_id), weight,
            cute.select(sw, mode=[0, 1, 2]), self.tile, mma, cluster.shape,
        )
        atom_x, tx = cute.nvgpu.make_tiled_tma_atom_B(
            blackwell.cluster_shape_to_tma_atom_B((2, 1), mma.thr_id), x,
            cute.select(sx, mode=[0, 1, 2]), self.tile, mma, cluster.shape,
        )
        transposed_out = cute.make_tensor(
            out.iterator,
            cute.make_layout((HIDDEN_DIM, IMAGE_TOKENS), stride=(1, HIDDEN_DIM)),
        )
        epi_coordinates = cute.composition(cute.make_identity_layout(transposed_out.shape), epi)
        atom_d, td = cpasync.make_tiled_tma_atom(
            cpasync.CopyReduceBulkTensorTileS2GOp(cpasync.ReductionOp.ADD),
            transposed_out, cute.slice_(sd, (None, None, 0)), epi_coordinates,
        )
        self.kernel(
            mma, atom_w, tw, atom_x, tx, atom_d, td, bias, dequant_scale,
            cluster, sw, sx, sd, epi,
        ).launch(
            grid=(2, 1, 10), block=(192, 1, 1), cluster=(2, 1, 1),
            stream=stream, use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self, mma: cute.TiledMma, atom_w: cute.CopyAtom, weight: cute.Tensor,
        atom_x: cute.CopyAtom, x: cute.Tensor, atom_d: cute.CopyAtom,
        out: cute.Tensor, bias: cute.Tensor, dequant_scale: cute.Tensor,
        cluster: cute.Layout, sw: cute.ComposedLayout, sx: cute.ComposedLayout,
        sd: cute.ComposedLayout, epi: cute.Tile,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        peer, _, cid = cute.arch.block_idx()
        peer = cute.arch.make_warp_uniform(peer)
        cid = cute.arch.make_warp_uniform(cid)
        # 10 pairs = 5 M-groups [2, 2, 2, 2, 1] x 2 token panels; panel 0 & 1 lockstep-share W in L2.
        m_group = cid >> 1
        panel = cid & 1
        m_start = m_group * Int32(2)
        m_count = Int32(2)
        if m_group == 4:
            m_count = Int32(1)

        @cute.struct
        class Barriers:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.weight_stages]
            accumulators: cute.struct.MemRange[cutlass.Int64, 2 * self.accumulator_stages]
            tmem_dealloc: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Barriers)
        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(), num_stages=self.weight_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.tile[0] * self.tile[2], cta_layout_vmnk=cluster, defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.accumulators.data_ptr(), num_stages=self.accumulator_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            cta_layout_vmnk=cluster, defer_sync=True,
        )
        tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=160)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr, barrier_for_retrieve=tmem_barrier, allocator_warp_id=0,
            is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)
        shared_w = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sw.outer, byte_alignment=128, swizzle=sw.inner,
        )
        shared_x = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sx.outer, byte_alignment=128, swizzle=sx.inner,
        )
        shared_d = allocator.allocate_tensor(
            self.output_type, sd.outer, byte_alignment=128, swizzle=sd.inner,
        )
        thr_mma = mma.get_slice(peer)
        acc_layout = mma.make_fragment_C(
            cute.append(mma.partition_shape_C(self.tile[:2]), self.accumulator_stages),
        ).layout
        pipeline_init_wait(cluster_shape_mn=(2, 1))
        if warp == 5:
            cpasync.prefetch_descriptor(atom_w)
            cpasync.prefetch_descriptor(atom_x)
            cpasync.prefetch_descriptor(atom_d)

        tmem.allocate(self.tmem_columns)
        tmem.relinquish_alloc_permit()
        if warp <= 4:
            tmem.wait_for_alloc()

        if warp == 5:
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            gw = cute.local_tile(weight, (128, 128), (None, None))
            gx = cute.local_tile(x, (256, 128), (panel, None))
            dst_w, src_w = cpasync.tma_partition(
                atom_w, 0, cute.make_layout(1),
                cute.group_modes(shared_w, 0, 3), cute.group_modes(thr_mma.partition_A(gw), 0, 3),
            )
            dst_x, src_x = cpasync.tma_partition(
                atom_x, 0, cute.make_layout(1),
                cute.group_modes(shared_x, 0, 3), cute.group_modes(thr_mma.partition_B(gx), 0, 3),
            )
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.weight_stages)
            tx0 = Int32((self.tile[0] + self.tile[1]) * self.tile[2])
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.producer_acquire(state, expected_tx=tx0)
                bar = ab.producer_get_barrier(state)
                cute.copy(atom_w, src_w[None, m_start, k], dst_w[None, state.index], tma_bar_ptr=bar)
                cute.copy(atom_x, src_x[None, k], dst_x[None, k], tma_bar_ptr=bar)
                ab.producer_commit(state)
                state.advance()
            if m_count == 2:
                for k in cutlass.range(self.k_tiles, unroll=1):
                    ab.producer_acquire(state)
                    bar = ab.producer_get_barrier(state)
                    cute.copy(
                        atom_w, src_w[None, m_start + Int32(1), k],
                        dst_w[None, state.index], tma_bar_ptr=bar,
                    )
                    ab.producer_commit(state)
                    state.advance()
            ab.producer_tail(state)

        if warp == 4:
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            rw, rx = mma.make_fragment_A(shared_w), mma.make_fragment_B(shared_x)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.weight_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.accumulator_stages)
            for ct in cutlass.range(m_count, unroll=1):
                ready = cutlass.Boolean(True)
                if peer == 0:
                    ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_acquire(write)
                dst = acc[None, None, None, write.index]
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range(self.k_tiles, unroll=1):
                    if peer == 0:
                        ab.consumer_wait(read, ready)
                        for part in cutlass.range(4, unroll_full=True):
                            cute.gemm(
                                mma, dst, rw[None, None, part, read.index],
                                rx[None, None, part, k], dst,
                            )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab.consumer_release(read)
                    read.advance()
                    ready = cutlass.Boolean(True)
                    if k + 1 < self.k_tiles and peer == 0:
                        ready = ab.consumer_try_wait(read)
                if peer == 0:
                    acc_pipe.producer_commit(write)
                write.advance()
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if peer == 0:
                if m_count == 1:
                    write.advance()
                    acc_pipe.producer_acquire(write)
                else:
                    for _ in cutlass.range_constexpr(self.accumulator_stages):
                        acc_pipe.producer_acquire(write)
                        write.advance()
            tmem_barrier.arrive()

        if warp < 4:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            writeback_bf16_2cta(
                acc, shared_d, out, bias, dequant_scale, atom_d, acc_pipe,
                tid, warp, peer, panel, m_start, m_count, epi,
                output_layout=LayoutEnum.COL_MAJOR,
                s_major=False,
                use_fma=False,
                accumulator_stages=self.accumulator_stages,
                output_stages=self.output_stages,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)


class ProjectorKernel(LinearKernel):
    """20-SM 1-CTA (1,1,1)x20 multimodal projector fused with two-image language prefix tail."""

    def __init__(self, pdl=True):
        self.n, self.k = EMBED_DIM, HIDDEN_DIM
        self.image_tokens = IMAGE_TOKENS
        self.add_residual = False
        self.pdl = pdl
        self.accumulator_stages = 2
        self.cluster_m, self.cluster_n = 1, 1
        self.tile = (128, 128, 128)
        self.cta_tile = self.tile
        self.epilogue_warps = 4
        self.ab_stages = 5
        self.input_stages = 5
        self.output_stages = 3
        self.tmem_columns = 512
        self.k_tiles = self.k // self.tile[2]
        self.m_tiles = self.n // self.tile[0]
        self.n_tiles = IMAGE_TOKENS // self.tile[1]
        self.tasks = self.m_tiles * self.n_tiles
        self.groups = min(20, self.tasks)
        self.output_type = cutlass.BFloat16
        self.output_layout = LayoutEnum.COL_MAJOR

    @cute.jit
    def __call__(
        self, x: cute.Tensor, weight: cute.Tensor, bias: cute.Tensor,
        dequant_scale: cute.Tensor, out: cute.Tensor,
        stream: cuda.CUstream, prefix,
    ):
        epi = (cute.make_layout(128), cute.make_layout(32))
        mma, atom_a, a, atom_b, b, atom_d, d, cluster, sa, sb, sd = self.make_operands(x, weight, out, epi)
        self.kernel(
            mma, atom_a, a, atom_b, b, atom_d, d, bias, dequant_scale,
            cluster, sa, sb, sd, epi, prefix,
        ).launch(
            grid=(1, 1, self.groups),
            block=((self.epilogue_warps + 6) * 32, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def tile_coordinates(self, task):
        group = task // (2 * self.m_tiles)
        within = task % (2 * self.m_tiles)
        m, n = within // 2, group * 2 + within % 2
        if group % 2 == 1:
            m = self.m_tiles - 1 - m
        return m, n

    @cute.jit
    def writeback(self, acc, shared_d, out, bias, dequant_scale, atom_d, acc_pipe, tid, warp, group, epi):
        acc_epi = cute.flat_divide(acc[((None, None), 0, 0, None)], epi)
        load_atom = blackwell.get_tmem_load_op(
            self.cta_tile, self.output_layout, self.output_type, cutlass.Float32, epi, False,
        )
        load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
        thread = load.get_slice(tid)
        src_acc = thread.partition_S(acc_epi)
        coords = thread.partition_D(cute.flat_divide(cute.make_identity_tensor(self.cta_tile[:2]), epi))
        values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
        rounded = cute.make_rmem_tensor(values.shape, self.output_type)
        store_atom = blackwell.get_smem_store_op(self.output_layout, self.output_type, cutlass.Float32, load)
        store = cute.make_tiled_copy_D(store_atom, load)
        src_d = store.retile(rounded)
        dst_d = store.get_slice(tid).partition_D(shared_d)
        fence = WarpGroupBarrier(barrier_id=2, num_threads=128)
        stores = pipeline.PipelineTmaStore.create(
            num_stages=self.output_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        )
        read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.accumulator_stages)
        store_count = Int32(0)
        for task in cutlass.range(group, self.tasks, self.groups, unroll=1):
            m, n = self.tile_coordinates(task)
            gd = cute.flat_divide(cute.local_tile(out, self.cta_tile[:2], (m, n)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1),
                cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2),
            )
            offset = m * self.cta_tile[0]
            layout = cute.make_layout(self.cta_tile[:2], stride=(1, 0))
            bv = cute.make_tensor(bias.iterator + offset, layout)
            sv = cute.make_tensor(dequant_scale.iterator + offset, layout)
            gb = thread.partition_D(cute.flat_divide(bv, epi))
            gs = thread.partition_D(cute.flat_divide(sv, epi))
            rb = cute.make_rmem_tensor(gb[None, None, None, 0, 0].layout, bias.element_type)
            rs = cute.make_rmem_tensor(gs[None, None, None, 0, 0].layout, dequant_scale.element_type)
            cute.autovec_copy(cute.filter_zeros(gb[None, None, None, 0, 0]), cute.filter_zeros(rb))
            cute.autovec_copy(cute.filter_zeros(gs[None, None, None, 0, 0]), cute.filter_zeros(rs))
            acc_pipe.consumer_wait(read)
            for subtile in cutlass.range(cute.size(coords, mode=[4]), unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == cute.size(coords, mode=[4]) - 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(read)
                for i in cutlass.range_constexpr(cute.size(values) // 2):
                    scales = (rs[2 * i].to(cutlass.Float32), rs[2 * i + 1].to(cutlass.Float32))
                    biases = (rb[2 * i].to(cutlass.Float32), rb[2 * i + 1].to(cutlass.Float32))
                    pair = cute.arch.mul_packed_f32x2((values[2 * i], values[2 * i + 1]), scales)
                    pair = cute.arch.add_packed_f32x2(pair, biases)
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

    @cute.kernel
    def kernel(
        self, mma: cute.TiledMma, atom_a: cute.CopyAtom, a: cute.Tensor,
        atom_b: cute.CopyAtom, b: cute.Tensor, atom_d: cute.CopyAtom,
        out: cute.Tensor, bias: cute.Tensor, dequant_scale: cute.Tensor,
        cluster: cute.Layout, sa: cute.ComposedLayout, sb: cute.ComposedLayout,
        sd: cute.ComposedLayout, epi: cute.Tile, prefix,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        _, _, group = cute.arch.block_idx()
        if warp == 5:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_d)

        @cute.struct
        class Barriers:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.ab_stages]
            accumulators: cute.struct.MemRange[cutlass.Int64, 2 * self.accumulator_stages]
            tmem_dealloc: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Barriers)
        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(), num_stages=self.ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=(128 + self.tile[1]) * 128,
            cta_layout_vmnk=cluster, defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.accumulators.data_ptr(), num_stages=self.accumulator_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            cta_layout_vmnk=cluster, defer_sync=True,
        )
        # Partial CTA requires an unaligned barrier.
        tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=160)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr, barrier_for_retrieve=tmem_barrier, allocator_warp_id=0,
            is_two_cta=False, two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        shared_a = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sa.outer, byte_alignment=128, swizzle=sa.inner,
        )
        shared_b = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sb.outer, byte_alignment=128, swizzle=sb.inner,
        )
        shared_d = allocator.allocate_tensor(
            self.output_type, sd.outer, byte_alignment=128, swizzle=sd.inner,
        )
        thr_mma = mma.get_slice(0)
        acc_layout = mma.make_fragment_C(
            cute.append(mma.partition_shape_C(self.tile[:2]), self.accumulator_stages),
        ).layout
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        # Keep TMEM column bookkeeping in scope through free().
        tmem.allocate(self.tmem_columns)
        # TMEM users share one wait; exclude the loader and prefix tail warps.
        if warp <= 4:
            tmem.wait_for_alloc()

        if warp == 5:
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            ga = cute.local_tile(a, (128, 128), (None, None))
            gb = cute.local_tile(b, (self.tile[1], 128), (None, None))
            dst_a, src_a = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1),
                cute.group_modes(shared_a, 0, 3), cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_b, src_b = cpasync.tma_partition(
                atom_b, 0, cute.make_layout(1),
                cute.group_modes(shared_b, 0, 3), cute.group_modes(thr_mma.partition_B(gb), 0, 3),
            )
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            for task in cutlass.range(group, self.tasks, self.groups, unroll=1):
                m, n = self.tile_coordinates(task)
                for k in cutlass.range(self.k_tiles, unroll=1):
                    ab.producer_acquire(state)
                    barrier = ab.producer_get_barrier(state)
                    cute.copy(atom_a, src_a[None, m, k], dst_a[None, state.index], tma_bar_ptr=barrier)
                    cute.copy(atom_b, src_b[None, n, k], dst_b[None, state.index], tma_bar_ptr=barrier)
                    ab.producer_commit(state)
                    state.advance()
            ab.producer_tail(state)

        if warp == 4:
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.accumulator_stages)
            for task in cutlass.range(group, self.tasks, self.groups, unroll=1):
                ready = ab.consumer_try_wait(read)
                acc_pipe.producer_acquire(write)
                dst = acc[None, None, None, write.index]
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range(self.k_tiles, unroll=1):
                    ab.consumer_wait(read, ready)
                    for part in cutlass.range(4, unroll_full=True):
                        cute.gemm(
                            mma, dst, ra[None, None, part, read.index],
                            rb[None, None, part, read.index], dst,
                        )
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab.consumer_release(read)
                    read.advance()
                    ready = cutlass.Boolean(True)
                    if k + 1 < self.k_tiles:
                        ready = ab.consumer_try_wait(read)
                acc_pipe.producer_commit(write)
                write.advance()
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            tmem_barrier.arrive()
            acc_pipe.producer_tail(write)

        if warp < 4:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self.writeback(acc, shared_d, out, bias, dequant_scale, atom_d, acc_pipe, tid, warp, group, epi)
            tmem.relinquish_alloc_permit()
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

        if warp >= 6:
            write_prefix_tail(prefix, tid - 6 * 32, group, self.groups, IMAGE_COUNT)


_out_proj_plans = {}
_prefix_plans = {}


def project_attention_output_add_(x, weight, bias, *, accum_dequant_scale, residual, pdl=True):
    """Dequantize per channel, add bias, round to BF16 and add to residual in place."""
    key = (x.device, pdl)
    if key not in _out_proj_plans:
        _out_proj_plans[key] = compile_linear(
            OutProjKernel(pdl=pdl), x, weight, bias, accum_dequant_scale, residual,
        )
    _out_proj_plans[key](x, weight, bias, accum_dequant_scale, residual)


def project_prefix(
    x, weight, bias, img_masks, lang_tokens, lang_masks, embed_weight, *,
    accum_dequant_scale, pdl=True,
):
    """Project vision features with per-channel scales and return the BF16 prefix and boolean masks."""
    assert len(img_masks) == IMAGE_COUNT
    shape = (BATCH_SIZE, IMAGE_TOKENS + lang_tokens.shape[1], EMBED_DIM)
    prefix = torch.empty(shape, device=x.device, dtype=torch.bfloat16)
    pad_mask = torch.empty(shape[:2], device=x.device, dtype=torch.bool)
    att_mask = torch.empty_like(pad_mask)
    tail = (*img_masks, lang_tokens, lang_masks, embed_weight, prefix, pad_mask, att_mask)
    key = (
        x.device, lang_tokens.shape, lang_tokens.stride(), lang_tokens.dtype,
        lang_masks.stride(), embed_weight.shape, embed_weight.dtype, pdl,
    )
    if key not in _prefix_plans:
        args = [
            cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, t.shape, stride=t.stride(), assumed_align=16,
            )
            for t in (x, weight)
        ]
        args += [from_dlpack(t, assumed_align=16) for t in (bias, accum_dequant_scale, prefix)]
        tail_args = tuple(
            from_dlpack(t, assumed_align=16 if (t is embed_weight or t is prefix) else t.element_size())
            for t in tail
        )
        _prefix_plans[key] = cute.compile(
            ProjectorKernel(pdl=pdl),
            *args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            tail_args,
            options="--enable-tvm-ffi",
        )
    _prefix_plans[key](x, weight, bias, accum_dequant_scale, prefix, tail)
    return prefix, pad_mask, att_mask

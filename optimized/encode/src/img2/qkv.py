# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""20-SM 2-CTA (2,1,1)x10 two-image QKV writing S-major [IMAGE_COUNT, 3*HIDDEN_DIM, TOKENS_PER_IMAGE] BF16."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Int32, const_expr
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
from cutlass.utils import LayoutEnum
import cutlass.utils.blackwell_helpers as blackwell

from optimized.encode.src.constants import (
    HIDDEN_DIM,
    IMG2_IMAGE_COUNT as IMAGE_COUNT,
    TOKENS_PER_IMAGE,
)
from optimized.encode.src.cute_utils import WarpGroupBarrier, compile_linear
from optimized.encode.src.linear import writeback_bf16_2cta


class QKVKernel:
    """20-SM (10 CTA pairs = 5 M-groups [6,6,5,5,5] x 2 panels) full-X resident S-major QKV projection."""

    tile = (128, 256, 128)
    cta_tile = (64, 256, 128)
    weight_stages = 8
    k_tiles = HIDDEN_DIM // tile[2]  # 9
    input_stages = k_tiles
    accumulator_stages = 2
    output_stages = 2
    output_type = cutlass.BFloat16
    channel_ctas_per_image = (3 * HIDDEN_DIM) // cta_tile[0]  # 54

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
            self.output_type, LayoutEnum.ROW_MAJOR, epi, self.output_stages,
        )
        atom_w, tw = cute.nvgpu.make_tiled_tma_atom_A(
            blackwell.cluster_shape_to_tma_atom_A((2, 1), mma.thr_id), weight,
            cute.select(sw, mode=[0, 1, 2]), self.tile, mma, cluster.shape,
        )
        atom_x, tx = cute.nvgpu.make_tiled_tma_atom_B(
            blackwell.cluster_shape_to_tma_atom_B((2, 1), mma.thr_id), x,
            cute.select(sx, mode=[0, 1, 2]), self.tile, mma, cluster.shape,
        )
        # Flatten S-major [IMAGE_COUNT, 3 * HIDDEN_DIM, TOKENS_PER_IMAGE] to 2D ROW_MAJOR.
        out_2d = cute.make_tensor(
            out.iterator,
            cute.make_layout(
                (IMAGE_COUNT * 3 * HIDDEN_DIM, TOKENS_PER_IMAGE),
                stride=(TOKENS_PER_IMAGE, 1),
            ),
        )
        epi_coordinates = cute.composition(cute.make_identity_layout(out_2d.shape), epi)
        atom_d, td = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out_2d,
            cute.slice_(sd, (None, None, 0)), epi_coordinates,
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
        # 10 pairs = 5 M-groups x 2 token panels; panel 0 & 1 lockstep-share W in L2.
        # M-groups 0..4 cover 27 channel tiles as [6, 6, 5, 5, 5].
        m_group = cid >> 1
        panel = cid & 1
        extra = m_group
        if m_group > 2:
            extra = Int32(2)
        m_start = m_group * Int32(5) + extra
        m_count = Int32(5)
        if m_group < 2:
            m_count = Int32(6)

        @cute.struct
        class Barriers:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.weight_stages]
            x_bar: cute.struct.MemRange[cutlass.Int64, 2 * self.input_stages]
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
        if const_expr(self.pdl):
            x_pipe = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.x_bar.data_ptr(), num_stages=self.input_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.tile[1] * self.tile[2], cta_layout_vmnk=cluster, defer_sync=True,
            )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.accumulators.data_ptr(), num_stages=self.accumulator_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            cta_layout_vmnk=cluster, defer_sync=True,
        )
        tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=160)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr,
            barrier_for_retrieve=tmem_barrier, allocator_warp_id=0, is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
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
        acc_shape = mma.partition_shape_C(self.tile[:2])
        acc_layout = mma.make_fragment_C(cute.append(acc_shape, self.accumulator_stages)).layout
        pipeline_init_wait(cluster_shape_mn=(2, 1))

        if warp == 5:
            cpasync.prefetch_descriptor(atom_w)
            cpasync.prefetch_descriptor(atom_x)
            cpasync.prefetch_descriptor(atom_d)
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
            if const_expr(self.pdl):
                # Preload up to weight_stages cold W tiles during upstream LN1 before PDL wait.
                x_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.input_stages)
                for q in cutlass.range(self.weight_stages, unroll=1):
                    ab.producer_acquire(state)
                    bar = ab.producer_get_barrier(state)
                    cute.copy(atom_w, src_w[None, m_start, q], dst_w[None, state.index], tma_bar_ptr=bar)
                    ab.producer_commit(state)
                    state.advance()
                cute.arch.griddepcontrol_wait()
                for k in cutlass.range(self.k_tiles, unroll=1):
                    x_pipe.producer_acquire(x_state)
                    xbar = x_pipe.producer_get_barrier(x_state)
                    cute.copy(atom_x, src_x[None, k], dst_x[None, k], tma_bar_ptr=xbar)
                    x_pipe.producer_commit(x_state)
                    x_state.advance()
                    if k >= self.weight_stages:
                        ab.producer_acquire(state)
                        bar = ab.producer_get_barrier(state)
                        cute.copy(atom_w, src_w[None, m_start, k], dst_w[None, state.index], tma_bar_ptr=bar)
                        ab.producer_commit(state)
                        state.advance()
                for ct in cutlass.range(1, m_count, unroll=1):
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        ab.producer_acquire(state)
                        bar = ab.producer_get_barrier(state)
                        cute.copy(atom_w, src_w[None, m_start + ct, k], dst_w[None, state.index], tma_bar_ptr=bar)
                        ab.producer_commit(state)
                        state.advance()
                ab.producer_tail(state)
                x_pipe.producer_tail(x_state)
            else:
                # Tile 0: co-issue W and resident X on shared ab barrier.
                tx0 = Int32((128 + 256) * 128)
                for k in cutlass.range(self.k_tiles, unroll=1):
                    ab.producer_acquire(state, expected_tx=tx0)
                    bar = ab.producer_get_barrier(state)
                    cute.copy(atom_w, src_w[None, m_start, k], dst_w[None, state.index], tma_bar_ptr=bar)
                    cute.copy(atom_x, src_x[None, k], dst_x[None, k], tma_bar_ptr=bar)
                    ab.producer_commit(state)
                    state.advance()
                for ct in cutlass.range(1, m_count, unroll=1):
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        ab.producer_acquire(state)
                        bar = ab.producer_get_barrier(state)
                        cute.copy(atom_w, src_w[None, m_start + ct, k], dst_w[None, state.index], tma_bar_ptr=bar)
                        ab.producer_commit(state)
                        state.advance()
                ab.producer_tail(state)

        if warp == 4:
            tmem_barrier.arrive_and_wait()
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            rw, rx = mma.make_fragment_A(shared_w), mma.make_fragment_B(shared_x)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.weight_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.accumulator_stages)
            if const_expr(self.pdl):
                x_read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.input_stages)
                ready = cutlass.Boolean(True)
                if peer == 0:
                    ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_acquire(write)
                dst0 = acc[None, None, None, write.index]
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range(self.k_tiles, unroll=1):
                    if peer == 0:
                        ab.consumer_wait(read, ready)
                        x_pipe.consumer_wait(x_read)
                        for part in cutlass.range(4, unroll_full=True):
                            cute.gemm(mma, dst0, rw[None, None, part, read.index], rx[None, None, part, k], dst0)
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab.consumer_release(read)
                        x_pipe.consumer_release(x_read)
                    read.advance()
                    x_read.advance()
                    ready = cutlass.Boolean(True)
                    if k + 1 < self.k_tiles and peer == 0:
                        ready = ab.consumer_try_wait(read)
                if peer == 0:
                    acc_pipe.producer_commit(write)
                write.advance()
                for ct in cutlass.range(1, m_count, unroll=1):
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
                                cute.gemm(mma, dst, rw[None, None, part, read.index], rx[None, None, part, k], dst)
                                mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab.consumer_release(read)
                        read.advance()
                        ready = cutlass.Boolean(True)
                        if k + 1 < self.k_tiles and peer == 0:
                            ready = ab.consumer_try_wait(read)
                    if peer == 0:
                        acc_pipe.producer_commit(write)
                    write.advance()
                cute.arch.griddepcontrol_launch_dependents()
            else:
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
                                cute.gemm(mma, dst, rw[None, None, part, read.index], rx[None, None, part, k], dst)
                                mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab.consumer_release(read)
                        read.advance()
                        ready = cutlass.Boolean(True)
                        if k + 1 < self.k_tiles and peer == 0:
                            ready = ab.consumer_try_wait(read)
                    if peer == 0:
                        acc_pipe.producer_commit(write)
                    write.advance()
            tmem_barrier.arrive()
            if peer == 0:
                for _ in cutlass.range_constexpr(self.accumulator_stages):
                    acc_pipe.producer_acquire(write)
                    write.advance()

        if warp < 4:
            tmem.allocate(256)
            tmem_barrier.arrive_and_wait()
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            writeback_bf16_2cta(
                acc, shared_d, out, bias, dequant_scale, atom_d, acc_pipe,
                tid, warp, peer, panel, m_start, m_count, epi,
                output_layout=LayoutEnum.ROW_MAJOR,
                s_major=True,
                use_fma=True,
                accumulator_stages=self.accumulator_stages,
                output_stages=self.output_stages,
                channel_ctas_per_image=self.channel_ctas_per_image,
            )
            tmem.relinquish_alloc_permit()
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)


_plans = {}


def project_qkv(x, weight, bias, *, accum_dequant_scale, out, pdl=True):
    """Write S-major BF16 QKV [IMAGE_COUNT, 3*HIDDEN_DIM, TOKENS_PER_IMAGE] using E4M3 operands."""
    key = (x.device, pdl)
    if key not in _plans:
        _plans[key] = compile_linear(QKVKernel(pdl), x, weight, bias, accum_dequant_scale, out)
    _plans[key](x, weight, bias, accum_dequant_scale, out)

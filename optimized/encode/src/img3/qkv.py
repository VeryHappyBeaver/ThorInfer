# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""18-SM 2-CTA (2,3,1)x3 three-image QKV with 3-way W multicast writing S-major BF16."""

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
    IMG3_IMAGE_COUNT as IMAGE_COUNT,
    TOKENS_PER_IMAGE,
)
from optimized.encode.src.cute_utils import WarpGroupBarrier, compile_linear
from optimized.encode.src.linear import writeback_bf16_2cta


class QKVKernel:
    """18-SM (2,3,1)x3 cluster kernel: warps 0..3 write back, warp 4 issues MMA, warp 5 loads W/X."""

    tile = (128, 256, 128)
    cta_tile = (64, 256, 128)
    weight_stages = 8
    channel_tiles = HIDDEN_DIM // tile[0]
    k_tiles = HIDDEN_DIM // tile[2]
    input_stages = k_tiles
    accumulator_stages = 4
    tmem_columns = 512
    output_stages = 2
    output_type = cutlass.BFloat16
    channel_ctas_per_image = (3 * HIDDEN_DIM) // cta_tile[0]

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
        cluster = cute.tiled_divide(cute.make_layout((2, 3, 1)), (mma.thr_id.shape,))
        pair_cluster = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma.thr_id.shape,))
        sw = blackwell.make_smem_layout_a(mma, self.tile, x.element_type, self.weight_stages)
        sx = blackwell.make_smem_layout_b(mma, self.tile, x.element_type, self.input_stages)
        epi = (cute.make_layout(64), cute.make_layout((32, 2), stride=(1, 128)))
        sd = blackwell.make_smem_layout_epi(
            self.output_type, LayoutEnum.ROW_MAJOR, epi, self.output_stages,
        )
        # Use pair_cluster so each peer multicast-loads its full 64x128 W slice to all 3 N-lanes.
        atom_w, tw = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO), weight,
            cute.select(sw, mode=[0, 1, 2]), self.tile, mma, pair_cluster.shape,
        )
        atom_x, tx = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), x,
            cute.select(sx, mode=[0, 1, 2]), self.tile, mma, pair_cluster.shape,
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
            grid=(2, 3, 3), block=(192, 1, 1), cluster=(2, 3, 1),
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
        peer, n_lane, proj = cute.arch.block_idx()
        peer = cute.arch.make_warp_uniform(peer)
        n_lane = cute.arch.make_warp_uniform(n_lane)
        proj = cute.arch.make_warp_uniform(proj)
        m_start = proj * Int32(self.channel_tiles)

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
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 3),
            tx_count=self.tile[0] * self.tile[2], cta_layout_vmnk=cluster,
            mcast_mode_mn=(1, 0), defer_sync=True,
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
        pipeline_init_arrive(cluster_shape_mn=(2, 3), is_relaxed=True)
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
        pipeline_init_wait(cluster_shape_mn=(2, 3))

        if warp == 5:
            cpasync.prefetch_descriptor(atom_w)
            cpasync.prefetch_descriptor(atom_x)
            cpasync.prefetch_descriptor(atom_d)
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            gw = cute.local_tile(weight, (128, 128), (None, None))
            gx = cute.local_tile(x, (256, 128), (n_lane, None))
            dst_w, src_w = cpasync.tma_partition(
                atom_w, 0, cute.make_layout(1),
                cute.group_modes(shared_w, 0, 3), cute.group_modes(thr_mma.partition_A(gw), 0, 3),
            )
            dst_x, src_x = cpasync.tma_partition(
                atom_x, 0, cute.make_layout(1),
                cute.group_modes(shared_x, 0, 3), cute.group_modes(thr_mma.partition_B(gx), 0, 3),
            )
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.weight_stages)
            mcast_w = cutlass.Uint16(0x15)
            if peer == 1:
                mcast_w = cutlass.Uint16(0x2A)
            tx0 = Int32((self.tile[0] + self.tile[1]) * self.tile[2])
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.producer_acquire(state, expected_tx=tx0)
                bar = ab.producer_get_barrier(state)
                if (k % Int32(3)) == n_lane:
                    cute.copy(
                        atom_w, src_w[None, m_start, k], dst_w[None, state.index],
                        tma_bar_ptr=bar, mcast_mask=mcast_w,
                    )
                cute.copy(atom_x, src_x[None, k], dst_x[None, k], tma_bar_ptr=bar)
                ab.producer_commit(state)
                state.advance()
            for ct in cutlass.range(1, self.channel_tiles, unroll=1):
                for k in cutlass.range(self.k_tiles, unroll=1):
                    ab.producer_acquire(state)
                    bar = ab.producer_get_barrier(state)
                    if ((ct + k) % Int32(3)) == n_lane:
                        cute.copy(
                            atom_w, src_w[None, m_start + ct, k], dst_w[None, state.index],
                            tma_bar_ptr=bar, mcast_mask=mcast_w,
                        )
                    ab.producer_commit(state)
                    state.advance()
            ab.producer_tail(state)

        if warp == 4:
            tmem_barrier.arrive_and_wait()
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            rw, rx = mma.make_fragment_A(shared_w), mma.make_fragment_B(shared_x)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.weight_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.accumulator_stages)
            for ct in cutlass.range(self.channel_tiles, unroll=1):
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
                for _ in cutlass.range_constexpr(self.accumulator_stages):
                    acc_pipe.producer_acquire(write)
                    write.advance()
            tmem_barrier.arrive()

        if warp < 4:
            tmem.allocate(self.tmem_columns)
            tmem_barrier.arrive_and_wait()
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            writeback_bf16_2cta(
                acc, shared_d, out, bias, dequant_scale, atom_d, acc_pipe,
                tid, warp, peer, n_lane, m_start, self.channel_tiles, epi,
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

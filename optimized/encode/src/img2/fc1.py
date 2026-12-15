# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""20-SM 2-CTA (2,1,1)x10 two-image FC1 + rescaled 5-op batched tanh-GELU + FP8 requantization."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Int32, const_expr
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
from cutlass.utils import LayoutEnum

from optimized.encode.src.constants import (
    FFN_PADDED_MID_DIM,
    HIDDEN_DIM,
    IMG2_IMAGE_TOKENS as IMAGE_TOKENS,
)
from optimized.encode.src.cute_utils import WarpGroupBarrier, compile_linear
from optimized.encode.src.linear import LinearKernel


class FC1Kernel(LinearKernel):
    """Img2 FC1 + tanh-GELU + FP8 requantization with batched SFU/FMA ILP epilogue."""

    def __init__(self, pdl=True):
        self.n, self.k = FFN_PADDED_MID_DIM, HIDDEN_DIM
        self.image_tokens = IMAGE_TOKENS
        self.add_residual = False
        self.pdl = pdl
        self.accumulator_stages = 2
        self.cluster_m, self.cluster_n = 2, 1
        self.tile = (128, 256, 128)
        self.cta_tile = (64, 256, 128)
        self.epilogue_warps = 8
        # 8 W stages (64 KiB) + 9 resident X stages (144 KiB) + 2 output stages (16 KiB) = 224 KiB SMEM.
        self.ab_stages = 8
        self.input_stages = 9
        self.output_stages = 2
        self.tmem_columns = 256
        self.gelu_batch = 32
        self.k_tiles = self.k // self.tile[2]
        self.groups = 10
        self.output_type = cutlass.Float8E4M3FN
        self.output_layout = LayoutEnum.COL_MAJOR

    @cute.jit
    def local_task_count(self, group):
        # 10 clusters = 5 M-pairs x 2 N-panels; pairs 0..3 own 7 M-tiles, pair 4 owns 6.
        num_local = Int32(7)
        if (group >> 1) == 4:
            num_local = Int32(6)
        return num_local

    @cute.jit
    def tile_coordinates(self, group, local):
        return (group >> 1) + Int32(5) * local, group & 1

    @cute.jit
    def __call__(
        self, x: cute.Tensor, weight: cute.Tensor, bias: cute.Tensor,
        dequant_scale: cute.Tensor, out: cute.Tensor,
        output_inv_scale: cute.Tensor, stream: cuda.CUstream,
    ):
        epi = (cute.make_layout(64), cute.make_layout((64, 2), stride=(1, 128)))
        mma, atom_a, a, atom_b, b, atom_d, d, cluster, sa, sb, sd = self.make_operands(x, weight, out, epi)
        self.kernel(
            mma, atom_a, a, atom_b, b, atom_d, d, bias, dequant_scale,
            output_inv_scale, cluster, sa, sb, sd, epi,
        ).launch(
            grid=(self.cluster_m, self.cluster_n, self.groups),
            block=((self.epilogue_warps + 2) * 32, 1, 1),
            cluster=(self.cluster_m, self.cluster_n, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self, mma: cute.TiledMma, atom_a: cute.CopyAtom, a: cute.Tensor,
        atom_b: cute.CopyAtom, b: cute.Tensor, atom_d: cute.CopyAtom,
        out: cute.Tensor, bias: cute.Tensor, dequant_scale: cute.Tensor,
        output_inv_scale: cute.Tensor, cluster: cute.Layout,
        sa: cute.ComposedLayout, sb: cute.ComposedLayout,
        sd: cute.ComposedLayout, epi: cute.Tile,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        peer, _, group = cute.arch.block_idx()
        peer = cute.arch.make_warp_uniform(peer)
        group = cute.arch.make_warp_uniform(group)
        if warp == 9:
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
            tx_count=128 * 128,
            cta_layout_vmnk=cluster, defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.accumulators.data_ptr(), num_stages=self.accumulator_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            cta_layout_vmnk=cluster, defer_sync=True,
        )
        # Partial CTA requires an unaligned barrier.
        tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=(self.epilogue_warps + 1) * 32)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr,
            barrier_for_retrieve=tmem_barrier, allocator_warp_id=0, is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)
        shared_a = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sa.outer, byte_alignment=128, swizzle=sa.inner,
        )
        shared_b = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sb.outer, byte_alignment=128, swizzle=sb.inner,
        )
        shared_d = allocator.allocate_tensor(
            self.output_type, sd.outer, byte_alignment=128, swizzle=sd.inner,
        )
        thr_mma = mma.get_slice(peer)
        acc_layout = mma.make_fragment_C(
            cute.append(mma.partition_shape_C(self.tile[:2]), self.accumulator_stages),
        ).layout
        pipeline_init_wait(cluster_shape_mn=(2, 1))

        # Keep TMEM column bookkeeping in scope through free().
        tmem.allocate(self.tmem_columns)
        tmem.relinquish_alloc_permit()
        # TMEM users share one wait; exclude the loader.
        if warp <= 8:
            tmem.wait_for_alloc()

        pair_id = group >> 1
        n_panel = group & 1
        num_local = self.local_task_count(group)

        if warp == 9:
            ga = cute.local_tile(a, (128, 128), (None, None))
            gb = cute.local_tile(b, (256, 128), (None, None))
            dst_a, src_a = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1),
                cute.group_modes(shared_a, 0, 3), cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_b, src_b = cpasync.tma_partition(
                atom_b, 0, cute.make_layout(1),
                cute.group_modes(shared_b, 0, 3), cute.group_modes(thr_mma.partition_B(gb), 0, 3),
            )
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            # Tile 0: issue W[pair_id, k] and L2-hot X[n_panel, k] paired in lockstep so k=0 MMA starts immediately.
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.producer_acquire(state, expected_tx=(128 + 256) * 128)
                barrier = ab.producer_get_barrier(state)
                cute.copy(atom_a, src_a[None, pair_id, k], dst_a[None, state.index], tma_bar_ptr=barrier)
                cute.copy(atom_b, src_b[None, n_panel, k], dst_b[None, k], tma_bar_ptr=barrier)
                ab.producer_commit(state)
                state.advance()
            # Tiles 1..num_local-1: X stays SMEM-resident across all M-tiles for this cluster.
            for local in cutlass.range(1, num_local, unroll=1):
                m = pair_id + Int32(5) * local
                for k in cutlass.range(self.k_tiles, unroll=1):
                    ab.producer_acquire(state, expected_tx=128 * 128)
                    barrier = ab.producer_get_barrier(state)
                    cute.copy(atom_a, src_a[None, m, k], dst_a[None, state.index], tma_bar_ptr=barrier)
                    ab.producer_commit(state)
                    state.advance()
            ab.producer_tail(state)

        if warp == 8:
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.accumulator_stages)
            if peer == 0:
                for local in cutlass.range(num_local, unroll=1):
                    ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_acquire(write)
                    dst = acc[None, None, None, write.index]
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        ab.consumer_wait(read, ready)
                        for part in cutlass.range(4, unroll_full=True):
                            cute.gemm(
                                mma, dst, ra[None, None, part, read.index],
                                rb[None, None, part, k], dst,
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
            if peer == 0:
                acc_pipe.producer_tail(write)

        if warp < 8:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self.writeback_fc1_gelu(
                acc, shared_d, out, bias, dequant_scale, output_inv_scale, atom_d,
                acc_pipe, tid, warp, peer, group, epi,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)


_plans = {}


def project_fc1_gelu_quantize(
    x, weight, bias, *,
    accum_dequant_scale, output_quant_inv_scale, out, pdl=True,
):
    """Apply per-channel dequantization, bias and tanh-GELU, then write FP8 out."""
    key = (x.device, pdl)
    output_inv = output_quant_inv_scale.view(-1)
    if key not in _plans:
        _plans[key] = compile_linear(FC1Kernel(pdl), x, weight, bias, accum_dequant_scale, out, output_inv)
    _plans[key](x, weight, bias, accum_dequant_scale, out, output_inv)

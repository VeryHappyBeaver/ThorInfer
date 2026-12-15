# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""20-SM 2-CTA (2,1,1)x10 three-image FC1 (9+1 no-switch 3-panel) + rescaled 5-op batched tanh-GELU."""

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
    IMG3_IMAGE_TOKENS as IMAGE_TOKENS,
)
from optimized.encode.src.cute_utils import WarpGroupBarrier, compile_linear
from optimized.encode.src.linear import LinearKernel


class FC1Kernel(LinearKernel):
    """9+1 no-switch 3-panel lockstep FC1 with rescaled 5-op batched tanh-GELU."""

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
        self.ab_stages = 8
        self.input_stages = 9
        self.output_stages = 2
        self.tmem_columns = 256
        self.gelu_batch = 32
        self.k_tiles = self.k // self.tile[2]
        self.m_tiles = self.n // self.tile[0]
        self.n_tiles = IMAGE_TOKENS // self.tile[1]
        self.groups = 10
        self.output_type = cutlass.Float8E4M3FN
        self.output_layout = LayoutEnum.COL_MAJOR

    @cute.jit
    def local_task_count(self, group):
        num_local = Int32(11)
        if group == 9:
            num_local = Int32(self.n_tiles)
        return num_local

    @cute.jit
    def tile_coordinates(self, group, local):
        # Clusters 0..8 form 3 M-groups x 3 N-panels (11 tiles each, zero X reload);
        # Cluster 9 owns only the 3 tail tiles (m=33, n=0..2).
        m = Int32(self.m_tiles - 1)
        n = local
        if group < 9:
            m = (group // Int32(3)) + Int32(3) * local
            n = group % Int32(3)
        return m, n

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
            tx_count=128 * 128, cta_layout_vmnk=cluster, defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.accumulators.data_ptr(), num_stages=self.accumulator_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            cta_layout_vmnk=cluster, defer_sync=True,
        )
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

        if warp == 9:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_d)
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
            tx_wx = Int32((128 + 256) * 128)
            tx_w = Int32(128 * 128)
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            m0, n0 = self.tile_coordinates(group, Int32(0))
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.producer_acquire(state, expected_tx=tx_wx)
                bar = ab.producer_get_barrier(state)
                cute.copy(atom_a, src_a[None, m0, k], dst_a[None, state.index], tma_bar_ptr=bar)
                cute.copy(atom_b, src_b[None, n0, k], dst_b[None, k], tma_bar_ptr=bar)
                ab.producer_commit(state)
                state.advance()
            if group < 9:
                m_grp = group // Int32(3)
                for local in cutlass.range(1, 11, unroll=1):
                    m = m_grp + Int32(3) * local
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        ab.producer_acquire(state, expected_tx=tx_w)
                        bar = ab.producer_get_barrier(state)
                        cute.copy(atom_a, src_a[None, m, k], dst_a[None, state.index], tma_bar_ptr=bar)
                        ab.producer_commit(state)
                        state.advance()
            else:
                for local in cutlass.range(1, self.n_tiles, unroll=1):
                    # Drain prior tile before reusing shared_b for the next N-panel.
                    ab.producer_tail(state.clone())
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        ab.producer_acquire(state, expected_tx=tx_wx)
                        bar = ab.producer_get_barrier(state)
                        cute.copy(
                            atom_a, src_a[None, Int32(self.m_tiles - 1), k],
                            dst_a[None, state.index], tma_bar_ptr=bar,
                        )
                        cute.copy(atom_b, src_b[None, local, k], dst_b[None, k], tma_bar_ptr=bar)
                        ab.producer_commit(state)
                        state.advance()
            ab.producer_tail(state)

        if warp == 8:
            tmem_barrier.arrive_and_wait()
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.accumulator_stages)
            num_tasks = self.local_task_count(group)
            if peer == 0:
                for _t in cutlass.range(num_tasks, unroll=1):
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
            if peer == 0:
                for _ in cutlass.range_constexpr(self.accumulator_stages):
                    acc_pipe.producer_acquire(write)
                    write.advance()
            tmem_barrier.arrive()

        if warp < 8:
            tmem.allocate(self.tmem_columns)
            tmem_barrier.arrive_and_wait()
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self.writeback_fc1_gelu(
                acc, shared_d, out, bias, dequant_scale, output_inv_scale, atom_d,
                acc_pipe, tid, warp, peer, group, epi,
            )
            tmem.relinquish_alloc_permit()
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

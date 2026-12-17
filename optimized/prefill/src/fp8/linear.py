# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Shared CuTe FP8 GEMM bases (2-CTA dual-stream & segmented) and final-layer KV projection."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as blackwell
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.utils import LayoutEnum
import torch

from optimized.prefill.src.constants import HEAD_DIM
from optimized.prefill.src.cute_utils import (
    WarpGroupBarrier,
    evict_first_policy,
    make_fake_tensor_like,
)


def compile_linear(kernel, tensors, *, fmad):
    """Compile a CuTe FP8 linear kernel for four base tensors plus optional extra arguments."""
    dtypes = {
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
    }
    args = [make_fake_tensor_like(t, dtypes[t.dtype]) for t in tensors]
    return cute.compile(
        kernel,
        *args[:4],
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        *args[4:],
        options="--enable-tvm-ffi" + ("" if fmad else " --ptxas-options=--fmad=false"),
    )


class LinearKernel:
    """1-CTA persistent FP8 GEMM for the final-layer KV-only projection."""

    def __init__(self, n, k, *, seq_len, token_tile=192, operand_stages=5, pdl=False):
        self.n = n
        self.seq_len = seq_len
        self.pdl = pdl
        self.tile = (128, token_tile, 128)
        self.mma_tile = (128, token_tile, 128)
        self.ab_stages = operand_stages
        self.b_stages = operand_stages
        self.k_tiles = k // 128
        self.m_tiles = n // 128
        self.n_tiles = (seq_len + token_tile - 1) // token_tile
        assert self.n == 2 * HEAD_DIM and self.n_tiles % 2 == 0
        self.tasks = self.m_tiles * self.n_tiles
        self.groups = min(20, self.tasks)
        self.epilogue_warps = 4
        self.output_type = cutlass.BFloat16
        self.output_shape = (n, seq_len)
        self.output_stages = 3
        self.epilogue_channels = 128
        self.output_layout = LayoutEnum.COL_MAJOR
        self.output_op = cpasync.CopyBulkTensorTileS2GOp()

    @cute.jit
    def tile_coordinates(self, task):
        # Pair token panels for W reuse across adjacent tiles, snake-ordered by group.
        group = task // (2 * self.m_tiles)
        within = task % (2 * self.m_tiles)
        m = within // 2
        n = group * 2 + within % 2
        if group % 2 == 1:
            m = self.m_tiles - 1 - m
        return (m, n)

    @cute.jit
    def _make_operands(self, x: cute.Tensor, weight: cute.Tensor):
        mma = blackwell.make_trivial_tiled_mma(
            x.element_type,
            x.element_type,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.ONE,
            self.mma_tile[:2],
        )
        cluster = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        sa = blackwell.make_smem_layout_a(mma, self.mma_tile, x.element_type, self.ab_stages)
        sb = blackwell.make_smem_layout_b(mma, self.mma_tile, x.element_type, self.b_stages)
        atom_a, ta = cute.nvgpu.make_tiled_tma_atom_A(
            blackwell.cluster_shape_to_tma_atom_A((1, 1), mma.thr_id),
            weight,
            cute.select(sa, mode=[0, 1, 2]),
            self.mma_tile,
            mma,
            cluster.shape,
        )
        atom_b, tb = cute.nvgpu.make_tiled_tma_atom_B(
            blackwell.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id),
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
    ):
        mma, cluster, sa, sb, atom_a, ta, atom_b, tb = self._make_operands(x, weight)
        epi = (cute.make_layout(self.epilogue_channels), cute.make_layout(32))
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
            cluster, sa, sb, sd, epi,
        ).launch(
            grid=(1, 1, self.groups),
            block=((self.epilogue_warps + 2) * 32, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        atom_a: cute.CopyAtom,
        a: cute.Tensor,
        atom_b: cute.CopyAtom,
        b: cute.Tensor,
        atom_d: cute.CopyAtom,
        out: cute.Tensor,
        accum_dequant_scale: cute.Tensor,
        cluster: cute.Layout,
        sa: cute.ComposedLayout,
        sb: cute.ComposedLayout,
        sd: cute.ComposedLayout,
        epi: cute.Tile,
    ):
        @cute.struct
        class Barriers:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.ab_stages]
            accumulators: cute.struct.MemRange[cutlass.Int64, 4]
            tmem_dealloc: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Barriers)
        shared_a = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sa.outer, byte_alignment=128, swizzle=sa.inner
        )
        shared_b = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sb.outer, byte_alignment=128, swizzle=sb.inner
        )
        shared_d = allocator.allocate_tensor(self.output_type, sd.outer, byte_alignment=128, swizzle=sd.inner)
        self.stage(
            mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
            cluster, epi, storage, shared_a, shared_b, shared_d,
        )

    @cute.jit
    def stage(
        self,
        mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
        cluster, epi, storage, shared_a, shared_b, shared_d,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        _, _, group = cute.arch.block_idx()
        if warp == self.epilogue_warps + 1:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_d)

        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(),
            num_stages=self.ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            enable_multicast_signaling=False,
            tx_count=(self.mma_tile[0] + self.tile[1]) * 128,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.accumulators.data_ptr(),
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=(self.epilogue_warps + 1) * 32)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr,
            barrier_for_retrieve=tmem_barrier,
            allocator_warp_id=0,
            is_two_cta=False,
            num_allocated_columns=0,
            two_cta_tmem_dealloc_mbar_ptr=None,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        thr_mma = mma.get_slice(0)
        acc_shape = mma.partition_shape_C(self.mma_tile[:2])
        acc_layout = mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        pipeline_init_wait(cluster_shape_mn=(1, 1))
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
        if warp == self.epilogue_warps:
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            for task in cutlass.range(group, self.tasks, self.groups, unroll=1):
                ready = ab.consumer_try_wait(read)
                acc_pipe.producer_acquire(write)
                dst = acc[None, None, None, write.index]
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range(self.k_tiles, unroll=1):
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
                    if k + 1 < self.k_tiles:
                        ready = ab.consumer_try_wait(read)
                acc_pipe.producer_commit(write)
                write.advance()
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            tmem_barrier.arrive()
            acc_pipe.producer_tail(write)
        if warp < self.epilogue_warps:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self.writeback(
                acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
                tid, warp, group, epi,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

    @cute.jit
    def writeback(
        self, acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
        tid, warp, group, epi,
    ):
        acc_epi = cute.flat_divide(acc[(None, None), 0, 0, None], epi)
        load_atom = blackwell.get_tmem_load_op(
            self.tile, self.output_layout, self.output_type, cutlass.Float32, epi, False
        )
        load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
        thread = load.get_slice(tid % 128)
        src_acc = thread.partition_S(acc_epi)
        coords = thread.partition_D(cute.flat_divide(cute.make_identity_tensor(self.tile[:2]), epi))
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
        for task in cutlass.range(group, self.tasks, self.groups, unroll=1):
            m, n = self.tile_coordinates(task)
            gd = cute.flat_divide(cute.local_tile(out, self.tile[:2], (m, n)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1), cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2)
            )
            scale = accum_dequant_scale[m * self.tile[0] // HEAD_DIM]
            acc_pipe.consumer_wait(read)
            for subtile in cutlass.range(cute.size(coords, mode=[4]), unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == cute.size(coords, mode=[4]) - 1:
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


class DualStreamFP8Kernel:
    """Shared 2-CTA Blackwell FP8 GEMM plumbing for dual-stream Main/Side projections."""

    def __init__(
        self,
        n,
        k,
        *,
        seq_len,
        token_tile,
        operand_stages,
        cluster_n,
        cluster_count,
        use_w_multicast,
        add_residual=False,
        epi_n=16,
        output_stages=3,
        epilogue_warps=4,
        output_type=cutlass.BFloat16,
        output_shape=None,
        epilogue_channels=128,
        b_stages=None,
        pdl=True,
    ):
        self.n = n
        self.seq_len = seq_len
        self.pdl = pdl
        self.tile = (128, token_tile, 128)
        self.mma_tile = (256, token_tile, 128)
        self.ab_stages = operand_stages
        self.b_stages = operand_stages if b_stages is None else b_stages
        self.k_tiles = k // 128
        self.n_tiles = (seq_len + token_tile - 1) // token_tile
        self.cluster_n = cluster_n
        self.cluster_count = cluster_count
        self.use_w_multicast = use_w_multicast
        self.epi_n = epi_n
        self.output_stages = output_stages
        self.epilogue_warps = epilogue_warps
        self.output_type = output_type
        self.output_shape = (n, seq_len) if output_shape is None else output_shape
        self.epilogue_channels = epilogue_channels
        self.output_layout = LayoutEnum.COL_MAJOR
        self.output_op = (
            cpasync.CopyReduceBulkTensorTileS2GOp(cpasync.ReductionOp.ADD)
            if add_residual
            else cpasync.CopyBulkTensorTileS2GOp()
        )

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
        if cutlass.const_expr(self.use_w_multicast):
            atom_a, ta = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO),
                weight,
                cute.select(sa, mode=[0, 1, 2]),
                self.mma_tile,
                mma,
                unit_cluster.shape,
            )
        else:
            atom_a, ta = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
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

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        atom_a: cute.CopyAtom,
        a: cute.Tensor,
        atom_b: cute.CopyAtom,
        b: cute.Tensor,
        atom_d: cute.CopyAtom,
        out: cute.Tensor,
        accum_dequant_scale: cute.Tensor,
        cluster: cute.Layout,
        sa: cute.ComposedLayout,
        sb: cute.ComposedLayout,
        sd: cute.ComposedLayout,
        epi: cute.Tile,
        down_input_quant_inv_scale=None,
    ):
        @cute.struct
        class Barriers:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.ab_stages]
            accumulators: cute.struct.MemRange[cutlass.Int64, 4]
            tmem_dealloc: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Barriers)
        shared_a = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sa.outer, byte_alignment=128, swizzle=sa.inner
        )
        shared_b = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sb.outer, byte_alignment=128, swizzle=sb.inner
        )
        shared_d = allocator.allocate_tensor(self.output_type, sd.outer, byte_alignment=128, swizzle=sd.inner)
        self.stage(
            mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
            cluster, epi, storage, shared_a, shared_b, shared_d,
            down_input_quant_inv_scale=down_input_quant_inv_scale,
        )

    @cute.jit
    def _init_two_cta_pipelines(self, mma, atom_a, atom_b, atom_d, cluster, storage, warp, bx):
        if warp == self.epilogue_warps + 1:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_d)

        if cutlass.const_expr(self.use_w_multicast):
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
        else:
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
        pipeline_init_arrive(cluster_shape_mn=(2, self.cluster_n), is_relaxed=True)
        thr_mma = mma.get_slice(bx)
        acc_shape = mma.partition_shape_C(self.mma_tile[:2])
        acc_layout = mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        pipeline_init_wait(cluster_shape_mn=(2, self.cluster_n))
        tmem.allocate(512)
        tmem.relinquish_alloc_permit()
        if warp <= self.epilogue_warps:
            tmem.wait_for_alloc()
        return ab, acc_pipe, tmem_barrier, tmem, thr_mma, acc_layout

    @cute.jit
    def _partition_ab(self, atom_a, a, atom_b, b, shared_a, shared_b, thr_mma):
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
        return dst_a, src_a, dst_b, src_b


class SegmentedFP8Kernel(DualStreamFP8Kernel):
    """2-CTA FP8 GEMM with compile-time-specialized segment schedule, W-eviction, snake K, and BF16 epilogue."""

    def __init__(
        self,
        n,
        k,
        *,
        seq_len,
        token_tile,
        operand_stages,
        cluster_n,
        cluster_count,
        use_w_multicast,
        add_residual=False,
        epi_n=16,
        output_stages=3,
        b_stages=None,
        fixed_num_segments=None,
        early_pdl_launch=False,
        evict_mode="always",
        has_k_offset=False,
        has_snake_k=False,
        scale_mode="zero",
        panel_fixed_per_cta=True,
        pdl=True,
    ):
        super().__init__(
            n,
            k,
            seq_len=seq_len,
            token_tile=token_tile,
            operand_stages=operand_stages,
            cluster_n=cluster_n,
            cluster_count=cluster_count,
            use_w_multicast=use_w_multicast,
            add_residual=add_residual,
            epi_n=epi_n,
            output_stages=output_stages,
            b_stages=b_stages,
            pdl=pdl,
        )
        self.fixed_num_segments = fixed_num_segments
        self.early_pdl_launch = early_pdl_launch
        self.evict_mode = evict_mode
        self.has_k_offset = has_k_offset
        self.has_snake_k = has_snake_k
        self.scale_mode = scale_mode
        self.panel_fixed_per_cta = panel_fixed_per_cta

    @cute.jit
    def stage(
        self,
        mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
        cluster, epi, storage, shared_a, shared_b, shared_d,
        down_input_quant_inv_scale=None,
    ):
        self._stage_segmented(
            mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
            cluster, epi, storage, shared_a, shared_b, shared_d,
        )

    @cute.jit
    def _stage_segmented(
        self,
        mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
        cluster, epi, storage, shared_a, shared_b, shared_d,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, bz = cute.arch.block_idx()
        bx = cute.arch.make_warp_uniform(bx)
        by = cute.arch.make_warp_uniform(by)
        bz = cute.arch.make_warp_uniform(bz)
        if cutlass.const_expr(self.fixed_num_segments is not None):
            num_segs = self.fixed_num_segments
        else:
            num_segs = self.dynamic_num_segments(bz)

        ab, acc_pipe, tmem_barrier, tmem, thr_mma, acc_layout = self._init_two_cta_pipelines(
            mma, atom_a, atom_b, atom_d, cluster, storage, warp, bx,
        )

        if warp == self.epilogue_warps + 1:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            dst_a, src_a, dst_b, src_b = self._partition_ab(
                atom_a, a, atom_b, b, shared_a, shared_b, thr_mma,
            )
            if cutlass.const_expr(self.use_w_multicast):
                a_mcast_mask = cpasync.create_tma_multicast_mask(cluster, (bx, 0, by, 0), mcast_mode=2)
            if cutlass.const_expr(self.evict_mode != "never"):
                w_policy = evict_first_policy()
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            for seg in cutlass.range(num_segs, unroll=1):
                m_pair, panel, k_beg, k_len, reverse_k, evict_w = self.segment_task(by, bz, seg)
                for dk in cutlass.range(k_len, unroll=1):
                    if cutlass.const_expr(self.has_k_offset):
                        k = k_beg + dk
                        if cutlass.const_expr(self.has_snake_k):
                            if reverse_k != cutlass.Int32(0):
                                k = (k_beg + cutlass.Int32(k_len) - cutlass.Int32(1)) - dk
                    else:
                        k = dk
                    ab.producer_acquire(state)
                    barrier = ab.producer_get_barrier(state)
                    if cutlass.const_expr(self.use_w_multicast):
                        if by == 0:
                            if cutlass.const_expr(self.evict_mode == "always"):
                                cute.copy(
                                    atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                    tma_bar_ptr=barrier, mcast_mask=a_mcast_mask, cache_policy=w_policy,
                                )
                            elif cutlass.const_expr(self.evict_mode == "never"):
                                cute.copy(
                                    atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                    tma_bar_ptr=barrier, mcast_mask=a_mcast_mask,
                                )
                            else:
                                if evict_w != cutlass.Int32(0):
                                    cute.copy(
                                        atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                        tma_bar_ptr=barrier, mcast_mask=a_mcast_mask, cache_policy=w_policy,
                                    )
                                else:
                                    cute.copy(
                                        atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                        tma_bar_ptr=barrier, mcast_mask=a_mcast_mask,
                                    )
                    else:
                        if cutlass.const_expr(self.evict_mode == "always"):
                            cute.copy(
                                atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                tma_bar_ptr=barrier, cache_policy=w_policy,
                            )
                        elif cutlass.const_expr(self.evict_mode == "never"):
                            cute.copy(
                                atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                tma_bar_ptr=barrier,
                            )
                        else:
                            if evict_w != cutlass.Int32(0):
                                cute.copy(
                                    atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                    tma_bar_ptr=barrier, cache_policy=w_policy,
                                )
                            else:
                                cute.copy(
                                    atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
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
            if cutlass.const_expr(self.pdl and self.early_pdl_launch):
                cute.arch.griddepcontrol_launch_dependents()
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            if bx == 0:
                for seg in cutlass.range(num_segs, unroll=1):
                    k_len = self.segment_k_len(bz, seg)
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
            if cutlass.const_expr(self.pdl and not self.early_pdl_launch):
                cute.arch.griddepcontrol_launch_dependents()
            tmem_barrier.arrive()
            if bx == 0:
                acc_pipe.producer_tail(write)

        if warp < self.epilogue_warps:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self._writeback_bf16(
                acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
                tid, warp, bx, by, bz, epi, num_segs,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

    @cute.jit
    def _writeback_bf16(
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

        full_subtiles = self.tile[1] // self.epi_n
        tail_subtiles = (self.seq_len - (self.n_tiles - 1) * self.tile[1] + self.epi_n - 1) // self.epi_n
        if cutlass.const_expr(self.scale_mode == "zero"):
            cta_scale = accum_dequant_scale[0]
        elif cutlass.const_expr(self.scale_mode == "per_cta"):
            cta_scale = accum_dequant_scale[self.cta_scale_index(bz)]
        if cutlass.const_expr(self.panel_fixed_per_cta):
            cta_panel = self.cta_panel(by, bz)
            cta_subtiles = cutlass.Int32(full_subtiles)
            if cta_panel == cutlass.Int32(self.n_tiles - 1):
                cta_subtiles = cutlass.Int32(tail_subtiles)

        for seg in cutlass.range(num_segs, unroll=1):
            m_pair, panel = self.writeback_coords(by, bz, seg)
            m = cutlass.Int32(2) * m_pair + bx
            if cutlass.const_expr(self.scale_mode == "per_segment"):
                scale = accum_dequant_scale[self.segment_scale_index(m_pair)]
            else:
                scale = cta_scale
            if cutlass.const_expr(self.panel_fixed_per_cta):
                subtiles = cta_subtiles
            else:
                subtiles = cutlass.Int32(full_subtiles)
                if panel == cutlass.Int32(self.n_tiles - 1):
                    subtiles = cutlass.Int32(tail_subtiles)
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


def project_kv(x, weight, *, accum_dequant_scale, out, pdl=True):
    """Project final-layer K/V into BF16 using separate K and V scales."""
    seq_len = x.shape[0]
    key = (seq_len, tuple(weight.shape), x.device, pdl)
    if key not in _plans:
        kernel = LinearKernel(*weight.shape, seq_len=seq_len, pdl=pdl)
        _plans[key] = compile_linear(kernel, (x, weight, accum_dequant_scale, out), fmad=True)
    _plans[key](x, weight, accum_dequant_scale, out)

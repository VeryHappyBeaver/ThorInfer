# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""18-SM 2-CTA (2,1,1)x9 three-image FC2 with unified 5-stage W/X ring and 3-WG parallel epilogue."""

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
    FFN_PADDED_MID_DIM,
    HIDDEN_DIM,
    IMG3_IMAGE_TOKENS as IMAGE_TOKENS,
)
from optimized.encode.src.cute_utils import WarpGroupBarrier, compile_linear
from optimized.encode.src.linear import LinearKernel


class FC2HiddenReuseKernel(LinearKernel):
    """2-CTA (2,1,1)x9 FC2 with unified 5-stage W/X ring and 3-WG parallel epilogue."""

    def __init__(self, pdl=True):
        self.n, self.k = HIDDEN_DIM, FFN_PADDED_MID_DIM
        self.image_tokens = IMAGE_TOKENS
        self.add_residual = True
        self.pdl = pdl
        self.accumulator_stages = 3
        self.cluster_m, self.cluster_n = 2, 1
        self.tile = (128, 256, 128)
        self.cta_tile = (64, 256, 128)
        self.epilogue_warps = 12
        self.ab_stages = 5
        self.input_stages = 5
        self.output_stages = 3
        self.tmem_columns = 512
        self.k_tiles = self.k // self.tile[2]
        self.groups = self.n // self.tile[0]
        self.output_type = cutlass.BFloat16
        self.output_layout = LayoutEnum.COL_MAJOR

    @cute.jit
    def __call__(
        self, x: cute.Tensor, weight: cute.Tensor, bias: cute.Tensor,
        dequant_scale: cute.Tensor, out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        epi = (cute.make_layout(64), cute.make_layout((32, 2), stride=(1, 128)))
        mma, atom_a, a, atom_b, b, atom_d, d, cluster, sa, sb, sd = self.make_operands(x, weight, out, epi)
        self.kernel(
            mma, atom_a, a, atom_b, b, atom_d, d, bias, dequant_scale,
            cluster, sa, sb, sd, epi,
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
        cluster: cute.Layout, sa: cute.ComposedLayout, sb: cute.ComposedLayout,
        sd: cute.ComposedLayout, epi: cute.Tile,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        peer, _, group = cute.arch.block_idx()
        peer = cute.arch.make_warp_uniform(peer)
        group = cute.arch.make_warp_uniform(group)
        m_base = Int32(3) * (group // Int32(3))
        n_tile = group % Int32(3)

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
            tx_count=(3 * 128 + 256) * 128, cta_layout_vmnk=cluster, defer_sync=True,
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
        shared_a0 = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sa.outer, byte_alignment=128, swizzle=sa.inner,
        )
        shared_a1 = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sa.outer, byte_alignment=128, swizzle=sa.inner,
        )
        shared_a2 = allocator.allocate_tensor(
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

        if warp == 13:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_d)
            ga = cute.local_tile(a, (128, 128), (None, None))
            gb = cute.local_tile(b, (256, 128), (None, None))
            dst_a0, src_a = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1),
                cute.group_modes(shared_a0, 0, 3), cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_a1, _ = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1),
                cute.group_modes(shared_a1, 0, 3), cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_a2, _ = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1),
                cute.group_modes(shared_a2, 0, 3), cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_b, src_b = cpasync.tma_partition(
                atom_b, 0, cute.make_layout(1),
                cute.group_modes(shared_b, 0, 3), cute.group_modes(thr_mma.partition_B(gb), 0, 3),
            )
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.producer_acquire(state)
                bar = ab.producer_get_barrier(state)
                cute.copy(atom_a, src_a[None, m_base, k], dst_a0[None, state.index], tma_bar_ptr=bar)
                cute.copy(atom_a, src_a[None, m_base + Int32(1), k], dst_a1[None, state.index], tma_bar_ptr=bar)
                cute.copy(atom_a, src_a[None, m_base + Int32(2), k], dst_a2[None, state.index], tma_bar_ptr=bar)
                cute.copy(atom_b, src_b[None, n_tile, k], dst_b[None, state.index], tma_bar_ptr=bar)
                ab.producer_commit(state)
                state.advance()
            ab.producer_tail(state)

        if warp == 12:
            tmem_barrier.arrive_and_wait()
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            ra0 = mma.make_fragment_A(shared_a0)
            ra1 = mma.make_fragment_A(shared_a1)
            ra2 = mma.make_fragment_A(shared_a2)
            rb = mma.make_fragment_B(shared_b)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            acc_write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.accumulator_stages)
            acq = acc_write.clone()
            if peer == 0:
                for _ in cutlass.range_constexpr(3):
                    acc_pipe.producer_acquire(acq)
                    acq.advance()
            dst0, dst1, dst2 = acc[None, None, None, 0], acc[None, None, None, 1], acc[None, None, None, 2]
            ready = cutlass.Boolean(True)
            if peer == 0:
                ready = ab.consumer_try_wait(read)
            for k in cutlass.range(self.k_tiles, unroll=1):
                if peer == 0:
                    ab.consumer_wait(read, ready)
                    mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                    for part in cutlass.range(4, unroll_full=True):
                        cute.gemm(
                            mma, dst0, ra0[None, None, part, read.index],
                            rb[None, None, part, read.index], dst0,
                        )
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    if k == self.k_tiles - 1:
                        acc_pipe.producer_commit(acc_write)
                        acc_write.advance()
                    mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                    for part in cutlass.range(4, unroll_full=True):
                        cute.gemm(
                            mma, dst1, ra1[None, None, part, read.index],
                            rb[None, None, part, read.index], dst1,
                        )
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    if k == self.k_tiles - 1:
                        acc_pipe.producer_commit(acc_write)
                        acc_write.advance()
                    mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                    for part in cutlass.range(4, unroll_full=True):
                        cute.gemm(
                            mma, dst2, ra2[None, None, part, read.index],
                            rb[None, None, part, read.index], dst2,
                        )
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    if k == self.k_tiles - 1:
                        acc_pipe.producer_commit(acc_write)
                        acc_write.advance()
                    ab.consumer_release(read)
                read.advance()
                if peer == 0:
                    ready = cutlass.Boolean(True)
                    if k + 1 < self.k_tiles:
                        ready = ab.consumer_try_wait(read)
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if peer == 0:
                for _ in cutlass.range_constexpr(3):
                    acc_pipe.producer_acquire(acc_write)
                    acc_write.advance()
            tmem_barrier.arrive()

        if warp < 12:
            tmem.allocate(self.tmem_columns)
            tmem_barrier.arrive_and_wait()
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            consumer = cute.arch.make_warp_uniform(warp // 4)
            warp_in_group = cute.arch.make_warp_uniform(warp % 4)
            acc_epi = cute.flat_divide(acc[((None, None), 0, 0, None)], epi)
            load_atom = blackwell.get_tmem_load_op(
                self.cta_tile, LayoutEnum.COL_MAJOR, cutlass.BFloat16, cutlass.Float32, epi, True,
            )
            load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
            thread = load.get_slice(tid % 128)
            src_acc = thread.partition_S(acc_epi)
            coords = thread.partition_D(
                cute.flat_divide(cute.make_identity_tensor(self.cta_tile[:2]), epi),
            )
            values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
            rounded = cute.make_rmem_tensor(values.shape, cutlass.BFloat16)
            store_atom = blackwell.get_smem_store_op(
                LayoutEnum.COL_MAJOR, cutlass.BFloat16, cutlass.Float32, load,
            )
            store = cute.make_tiled_copy_D(store_atom, load)
            src_d = store.retile(rounded)
            dst_d = store.get_slice(tid % 128).partition_D(shared_d)
            fence = WarpGroupBarrier(barrier_id=2 + consumer, num_threads=128)
            stores = pipeline.PipelineTmaStore.create(
                num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            )
            read = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.accumulator_stages,
            )
            if consumer == 1:
                read.advance()
            if consumer == 2:
                read.advance()
                read.advance()
            cta_m = (m_base + consumer) * Int32(2) + peer
            gd = cute.flat_divide(cute.local_tile(out, (64, 256), (cta_m, n_tile)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1),
                cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2),
            )
            offset = cta_m * 64
            layout = cute.make_layout((64, 256), stride=(1, 0))
            bv = cute.make_tensor(bias.iterator + offset, layout)
            sv = cute.make_tensor(dequant_scale.iterator + offset, layout)
            gb = thread.partition_D(cute.flat_divide(bv, epi))
            gs = thread.partition_D(cute.flat_divide(sv, epi))
            rb = cute.make_rmem_tensor(gb[None, None, None, 0, 0].layout, bias.element_type)
            rs = cute.make_rmem_tensor(gs[None, None, None, 0, 0].layout, dequant_scale.element_type)
            cute.autovec_copy(cute.filter_zeros(gb[None, None, None, 0, 0]), cute.filter_zeros(rb))
            cute.autovec_copy(cute.filter_zeros(gs[None, None, None, 0, 0]), cute.filter_zeros(rs))
            rb_f = cute.make_rmem_tensor(gb[None, None, None, 0, 0].layout, cutlass.Float32)
            rs_f = cute.make_rmem_tensor(gs[None, None, None, 0, 0].layout, cutlass.Float32)
            rb_in, rb_out = cute.filter_zeros(rb), cute.filter_zeros(rb_f)
            rs_in, rs_out = cute.filter_zeros(rs), cute.filter_zeros(rs_f)
            for j in cutlass.range_constexpr(cute.size(rs_out)):
                rb_out[j] = rb_in[j].to(cutlass.Float32)
                rs_out[j] = rs_in[j].to(cutlass.Float32)
            acc_pipe.consumer_wait(read)
            for subtile in cutlass.range(4, unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == 3:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(read)
                for i in cutlass.range_constexpr(cute.size(values) // 2):
                    p0, p1 = cute.arch.fma_packed_f32x2(
                        (values[2 * i], values[2 * i + 1]),
                        (rs_f[2 * i], rs_f[2 * i + 1]),
                        (rb_f[2 * i], rb_f[2 * i + 1]),
                        rnd="rn",
                    )
                    rounded[2 * i] = p0.to(cutlass.BFloat16)
                    rounded[2 * i + 1] = p1.to(cutlass.BFloat16)
                if subtile >= 1:
                    if warp_in_group == 0:
                        stores.producer_acquire()
                    fence.arrive_and_wait()
                cute.copy(store, src_d, dst_d[None, None, None, consumer])
                cute.arch.fence_proxy("async.shared", space="cta")
                fence.arrive_and_wait()
                if warp_in_group == 0:
                    cute.copy(atom_d, tma_src[None, consumer], tma_dst[None, 0, subtile])
                    stores.producer_commit()
            if warp_in_group == 0:
                stores.producer_tail()
            tmem.relinquish_alloc_permit()
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)


_plans = {}


def project_ffn_output_add_(x, weight, bias, *, accum_dequant_scale, residual, pdl=True):
    """Dequantize per channel, add bias, round to BF16 and add to residual in place."""
    key = (x.device, pdl)
    if key not in _plans:
        _plans[key] = compile_linear(
            FC2HiddenReuseKernel(pdl), x, weight, bias, accum_dequant_scale, residual,
        )
    _plans[key](x, weight, bias, accum_dequant_scale, residual)

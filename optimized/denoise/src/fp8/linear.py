# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""FP8 single-CTA small-M GEMM base class and gated-residual projection for denoise O and FC2."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as blackwell
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import LayoutEnum

from optimized.denoise.src.constants import HIDDEN_SIZE, SUFFIX_TOKENS
from optimized.denoise.src.cute_utils import RN, WarpGroupBarrier, make_fake_tensor_like


class LinearKernel:
    """Warp-specialized single-CTA FP8 GEMM mainloop for denoise projections."""

    def __init__(
        self, n, k, *, tmem_load_type=cutlass.Float32, channel_tile=128, pdl=True,
        w5_only_pdl_wait=False, early_ld_k=-1,
    ):
        self.pdl = pdl
        self.n = n
        self.m = SUFFIX_TOKENS
        self.tile = (channel_tile, 16, 128)
        self.stages = 3
        self.k_tiles = k // self.tile[2]
        self.tmem_load_type = tmem_load_type
        self.output_channels = n
        self.has_mma_commit_hook = False
        self.w5_only_pdl_wait = w5_only_pdl_wait
        self.early_ld_k = early_ld_k

    @cute.jit
    def __call__(
        self, x: cute.Tensor, weight: cute.Tensor,
        out: cute.Tensor, stream: cuda.CUstream, epilogue_args,
    ):
        mma = blackwell.make_trivial_tiled_mma(
            x.element_type, x.element_type,
            tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            cutlass.Float32, tcgen05.CtaGroup.ONE, self.tile[:2],
        )
        cluster = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        sa = blackwell.make_smem_layout_a(mma, self.tile, x.element_type, self.stages)
        sb = blackwell.make_smem_layout_b(mma, self.tile, x.element_type, self.stages)
        atom_a, a = cute.nvgpu.make_tiled_tma_atom_A(
            blackwell.cluster_shape_to_tma_atom_A((1, 1), mma.thr_id),
            weight, cute.select(sa, mode=[0, 1, 2]), self.tile, mma, cluster.shape,
        )
        atom_b, b = cute.nvgpu.make_tiled_tma_atom_B(
            blackwell.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id),
            x, cute.select(sb, mode=[0, 1, 2]), self.tile, mma, cluster.shape,
        )
        out = cute.make_tensor(
            out.iterator, cute.make_layout(
                (self.output_channels, self.m), stride=(1, self.output_channels),
            ),
        )
        self.kernel(mma, atom_a, a, atom_b, b, out, cluster, sa, sb, epilogue_args).launch(
            grid=(
                (self.n + self.tile[0] - 1) // self.tile[0],
                (self.m + self.tile[1] - 1) // self.tile[1], 1,
            ), block=(192, 1, 1),
            cluster=(1, 1, 1), stream=stream, use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self, mma: cute.TiledMma, atom_a: cute.CopyAtom, a: cute.Tensor,
        atom_b: cute.CopyAtom, b: cute.Tensor,
        out: cute.Tensor, cluster: cute.Layout,
        sa: cute.ComposedLayout, sb: cute.ComposedLayout, epilogue_args,
    ):
        @cute.struct
        class Storage:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.stages]
            accumulator: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        shared_a = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sa.outer, byte_alignment=128, swizzle=sa.inner,
        )
        shared_b = allocator.allocate_tensor(
            cutlass.Float8E4M3FN, sb.outer, byte_alignment=128, swizzle=sb.inner,
        )
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        channel_tile, token_tile, _ = cute.arch.block_idx()
        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(), num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=(self.tile[0] + self.tile[1]) * self.tile[2], cta_layout_vmnk=cluster, defer_sync=True,
        )
        if tid == 0:
            cute.arch.mbarrier_init(storage.accumulator.ptr, 1)
            cute.arch.mbarrier_init_fence()
        barrier = WarpGroupBarrier(barrier_id=1, num_threads=160)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr, barrier_for_retrieve=barrier,
            allocator_warp_id=0, is_two_cta=False, num_allocated_columns=0,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        thr_mma = mma.get_slice(0)
        acc_shape = mma.partition_shape_C(self.tile[:2])
        acc_layout = mma.make_fragment_C(cute.append(acc_shape, 1)).layout
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        tmem.allocate(32)
        # Release the allocation permit early for other CTAs.
        tmem.relinquish_alloc_permit()
        if warp <= 4:
            tmem.wait_for_alloc()
        # Both operand TMA and epilogue depend on the producer unless W5-only PDL wait is enabled.
        if cutlass.const_expr(self.pdl and not self.w5_only_pdl_wait):
            cute.arch.griddepcontrol_wait()
        if warp == 5:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            ga = cute.local_tile(a, (self.tile[0], self.tile[2]), (None, None))
            gb = cute.local_tile(b, (self.tile[1], self.tile[2]), (None, None))
            dst_a, src_a = cpasync.tma_partition(
                atom_a, 0, cute.make_layout(1), cute.group_modes(shared_a, 0, 3),
                cute.group_modes(thr_mma.partition_A(ga), 0, 3),
            )
            dst_b, src_b = cpasync.tma_partition(
                atom_b, 0, cute.make_layout(1), cute.group_modes(shared_b, 0, 3),
                cute.group_modes(thr_mma.partition_B(gb), 0, 3),
            )
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            if cutlass.const_expr(self.pdl and self.w5_only_pdl_wait):
                cute.arch.griddepcontrol_wait()
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.producer_acquire(state)
                signal = ab.producer_get_barrier(state)
                cute.copy(atom_a, src_a[None, channel_tile, k], dst_a[None, state.index],
                          tma_bar_ptr=signal)
                cute.copy(atom_b, src_b[None, token_tile, k], dst_b[None, state.index],
                          tma_bar_ptr=signal)
                state.advance()
            ab.producer_tail(state)
        if warp == 4:
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            acc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), acc_layout)
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            dst = acc[None, None, None, 0]
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.consumer_wait(read)
                for part in cutlass.range(self.tile[2] // 32, unroll_full=True):
                    cute.gemm(mma, dst, ra[None, None, part, read.index],
                              rb[None, None, part, read.index], dst)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                ab.consumer_release(read)
                if cutlass.const_expr(self.pdl and self.early_ld_k >= 0):
                    if k == self.early_ld_k:
                        cute.arch.griddepcontrol_launch_dependents()
                read.advance()
            if cutlass.const_expr(self.pdl and self.early_ld_k < 0):
                cute.arch.griddepcontrol_launch_dependents()
            with cute.arch.elect_one():
                tcgen05.commit(storage.accumulator.ptr)
                if cutlass.const_expr(self.has_mma_commit_hook):
                    self.on_mma_commit(channel_tile, epilogue_args)
        if warp < 4:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            epi = (cute.make_layout(self.tile[0]), cute.make_layout(self.tile[1]))
            acc_epi = cute.flat_divide(acc[(None, None), 0, 0, None], epi)
            load_atom = blackwell.get_tmem_load_op(
                self.tile, LayoutEnum.COL_MAJOR, self.tmem_load_type, cutlass.Float32, epi, False,
            )
            load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
            thread = load.get_slice(tid)
            src = thread.partition_S(acc_epi)
            coords = thread.partition_D(
                cute.flat_divide(cute.make_identity_tensor(self.tile[:2]), epi)
            )
            values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
            extra = self.prepare_epilogue(
                coords[None, None, None, 0, 0], channel_tile, epilogue_args,
            )
            cute.arch.mbarrier_wait(storage.accumulator.ptr, 0)
            cute.copy(load, src[None, None, None, 0, 0, 0], values)
            cute.arch.fence_view_async_tmem_load()
            self.store_epilogue(
                values, coords[None, None, None, 0, 0],
                channel_tile, extra, out,
            )
        # Wait for the TMA tail and TMEM readers before free().
        WarpGroupBarrier(barrier_id=2, num_threads=192).arrive_and_wait()
        if warp < 4:
            tmem.free(tmem.retrieve_ptr(cutlass.Float32))

    @cute.jit
    def on_mma_commit(self, channel_tile, epilogue_args):
        pass

    @cute.jit
    def prepare_epilogue(self, coords, channel_tile, epilogue_args):
        return epilogue_args


class ResidualLinear(LinearKernel):
    """Out-of-place gated-residual FP8 projection for denoise O and FC2."""

    def __init__(self, k, channel_tile, pdl, *, w5_only_pdl_wait=False, early_ld_k=-1):
        super().__init__(
            HIDDEN_SIZE, k, channel_tile=channel_tile, pdl=pdl,
            w5_only_pdl_wait=w5_only_pdl_wait, early_ld_k=early_ld_k,
        )

    @cute.jit
    def prepare_epilogue(self, coords, channel_tile, epilogue_args):
        scale, gate, previous = epilogue_args
        gates = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        prior = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        for i in cutlass.range_constexpr(cute.size(coords)):
            channel, token = coords[i]
            col = channel_tile * self.tile[0] + channel
            gates[i] = gate[col].to(cutlass.Float32)
            prior[i] = cutlass.Float32(0)
            if token < self.m:
                prior[i] = previous[token, col].to(cutlass.Float32)
        return scale[0], gates, prior

    @cute.jit
    def store_epilogue(self, values, coords, channel_tile, extra, out):
        scale, gates, prior = extra
        for i in cutlass.range_constexpr(cute.size(values)):
            channel, token = coords[i]
            if token < self.m:
                branch = cute.math.mul(values[i], scale, rounding=RN)
                updated = cute.math.fma(branch, gates[i], prior[i], rounding=RN)
                out[channel_tile * self.tile[0] + channel, token] = updated.to(cutlass.BFloat16)


_residual_plans = {}


def project_gated_residual(
    x, weight, gate, *, accum_dequant_scale, residual, out, channel_tile, pdl=True,
    w5_only_pdl_wait=False, early_ld_k=-1,
):
    """Write the gated FP8 projection plus the input residual to a distinct BF16 output."""
    k = weight.shape[1]
    key = (k, channel_tile, x.device, pdl, w5_only_pdl_wait, early_ld_k)
    if key not in _residual_plans:
        bf = cutlass.BFloat16
        args = (
            make_fake_tensor_like(accum_dequant_scale, cutlass.Float32),
            make_fake_tensor_like(gate, bf),
            make_fake_tensor_like(residual, bf),
        )
        _residual_plans[key] = cute.compile(
            ResidualLinear(
                k, channel_tile, pdl,
                w5_only_pdl_wait=w5_only_pdl_wait, early_ld_k=early_ld_k,
            ),
            make_fake_tensor_like(x, cutlass.Float8E4M3FN), make_fake_tensor_like(weight, cutlass.Float8E4M3FN),
            make_fake_tensor_like(out, bf), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            args, options="--enable-tvm-ffi",
        )
    _residual_plans[key](x, weight, out, (accum_dequant_scale, gate, residual))

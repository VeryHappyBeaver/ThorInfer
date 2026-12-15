# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""18-SM 2-CTA (2,3,1)x3 three-image full-X resident projection with 3-way W multicast for O and Projector."""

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
    IMG3_IMAGE_COUNT as IMAGE_COUNT,
    IMG3_IMAGE_TOKENS as IMAGE_TOKENS,
)
from optimized.encode.src.cute_utils import WarpGroupBarrier, compile_linear
from optimized.encode.src.linear import write_prefix_tail, writeback_bf16_2cta


class _ProjectionKernel:
    """18-SM (2,3,1)x3 full-X resident GEMM with 3-way W multicast and bit-exact BF16 writeback."""

    tile = (128, 256, 128)
    cta_tile = (64, 256, 128)
    weight_stages = 8
    k_tiles = HIDDEN_DIM // tile[2]  # 9
    input_stages = k_tiles
    accumulator_stages = 4
    output_stages = 2
    tmem_columns = 512
    output_type = cutlass.BFloat16

    def __init__(self, *, prefix=False, pdl=True):
        self.prefix = prefix
        self.n = EMBED_DIM if prefix else HIDDEN_DIM
        self.pdl = pdl

    @cute.jit
    def __call__(
        self, x: cute.Tensor, weight: cute.Tensor, bias: cute.Tensor,
        dequant_scale: cute.Tensor, out: cute.Tensor,
        stream: cuda.CUstream, prefix=None,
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
            self.output_type, LayoutEnum.COL_MAJOR, epi, self.output_stages,
        )
        # Use pair_cluster so each peer multicast-loads its full 64x128 W slice across all 3 N-lanes.
        atom_w, tw = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO), weight,
            cute.select(sw, mode=[0, 1, 2]), self.tile, mma, pair_cluster.shape,
        )
        atom_x, tx = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), x,
            cute.select(sx, mode=[0, 1, 2]), self.tile, mma, pair_cluster.shape,
        )
        transposed_out = cute.make_tensor(
            out.iterator,
            cute.make_layout((self.n, IMAGE_TOKENS), stride=(1, self.n)),
        )
        epi_coordinates = cute.composition(cute.make_identity_layout(transposed_out.shape), epi)
        op = (
            cpasync.CopyBulkTensorTileS2GOp()
            if self.prefix
            else cpasync.CopyReduceBulkTensorTileS2GOp(cpasync.ReductionOp.ADD)
        )
        atom_d, td = cpasync.make_tiled_tma_atom(
            op, transposed_out, cute.slice_(sd, (None, None, 0)), epi_coordinates,
        )
        block_threads = 320 if self.prefix else 192
        self.kernel(
            mma, atom_w, tw, atom_x, tx, atom_d, td, bias, dequant_scale,
            cluster, sw, sx, sd, epi, prefix,
        ).launch(
            grid=(2, 3, 3), block=(block_threads, 1, 1), cluster=(2, 3, 1),
            stream=stream, use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self, mma: cute.TiledMma, atom_w: cute.CopyAtom, weight: cute.Tensor,
        atom_x: cute.CopyAtom, x: cute.Tensor, atom_d: cute.CopyAtom,
        out: cute.Tensor, bias: cute.Tensor, dequant_scale: cute.Tensor,
        cluster: cute.Layout, sw: cute.ComposedLayout, sx: cute.ComposedLayout,
        sd: cute.ComposedLayout, epi: cute.Tile, prefix=None,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        peer, n_lane, m_group = cute.arch.block_idx()
        peer = cute.arch.make_warp_uniform(peer)
        n_lane = cute.arch.make_warp_uniform(n_lane)
        m_group = cute.arch.make_warp_uniform(m_group)

        if const_expr(self.prefix):
            # Partition 16 M-tiles across 3 clusters as [6, 5, 5].
            m_start = Int32(0)
            m_count = Int32(6)
            if m_group == 1:
                m_start = Int32(6)
                m_count = Int32(5)
            if m_group == 2:
                m_start = Int32(11)
                m_count = Int32(5)
        else:
            # Partition 9 M-tiles evenly across 3 clusters as [3, 3, 3].
            m_start = m_group * Int32(3)
            m_count = 3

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
        # Unaligned barrier covers only warps 0..4 (epilogue + MMA) cleanly under synccheck.
        tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=160)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr, barrier_for_retrieve=tmem_barrier, allocator_warp_id=0,
            is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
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

        # Keep TMEM column bookkeeping in scope across warp branches through free().
        tmem.allocate(self.tmem_columns)
        tmem.relinquish_alloc_permit()
        if warp <= 4:
            tmem.wait_for_alloc()

        if warp == 5:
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
            mcast_w = cutlass.Uint16(0x15)
            if peer == 1:
                mcast_w = cutlass.Uint16(0x2A)
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.weight_stages)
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
            for ct in cutlass.range(1, m_count, unroll=1):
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
                for _ in cutlass.range_constexpr(self.accumulator_stages):
                    acc_pipe.producer_acquire(write)
                    write.advance()
            tmem_barrier.arrive()

        if warp < 4:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            writeback_bf16_2cta(
                acc, shared_d, out, bias, dequant_scale, atom_d, acc_pipe,
                tid, warp, peer, n_lane, m_start, m_count, epi,
                output_layout=LayoutEnum.COL_MAJOR,
                s_major=False,
                use_fma=False,
                accumulator_stages=self.accumulator_stages,
                output_stages=self.output_stages,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

        if const_expr(self.prefix):
            if warp >= 6:
                cta_id = m_group * Int32(6) + n_lane * Int32(2) + peer
                write_prefix_tail(prefix, tid - 6 * 32, cta_id, 18, IMAGE_COUNT)


_out_proj_plans = {}
_prefix_plans = {}


def project_attention_output_add_(x, weight, bias, *, accum_dequant_scale, residual, pdl=True):
    """Dequantize per channel, add bias, round to BF16 and add to residual in place."""
    key = (x.device, pdl)
    if key not in _out_proj_plans:
        _out_proj_plans[key] = compile_linear(
            _ProjectionKernel(prefix=False, pdl=pdl),
            x, weight, bias, accum_dequant_scale, residual,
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
            _ProjectionKernel(prefix=True, pdl=pdl),
            *args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            tail_args,
            options="--enable-tvm-ffi",
        )
    _prefix_plans[key](x, weight, bias, accum_dequant_scale, prefix, tail)
    return prefix, pad_mask, att_mask

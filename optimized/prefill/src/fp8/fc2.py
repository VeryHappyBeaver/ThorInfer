# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Unified dual-stream FP8 FFN FC2 down projection (+ residual) parameterized by sequence length (img2 / img3)."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import tcgen05

from optimized.prefill.src.constants import FFN_SIZE, HIDDEN_SIZE, IMG2_SEQ_LEN, IMG3_SEQ_LEN
from optimized.prefill.src.cute_utils import evict_first_policy, run_dual_stream
from optimized.prefill.src.fp8.linear import SegmentedFP8Kernel, compile_linear

_IMG3_K_SPLIT = 28

_FC2_SPECS = {
    IMG2_SEQ_LEN: dict(
        token_tile=240,
        main_cluster_n=3,
        main_cluster_count=3,
        side_cluster_count=1,
        side_ab_stages=6,
        side_b_stages=6,
        side_k_beg=22,
        side_k_len=106,
        side_num_segments=3,
    ),
    IMG3_SEQ_LEN: dict(
        token_tile=256,
        main_cluster_n=2,
        main_cluster_count=4,
        side_cluster_count=2,
        side_ab_stages=4,
        side_b_stages=8,
        side_k_beg=_IMG3_K_SPLIT,
        side_k_len=128 - _IMG3_K_SPLIT,
        side_num_segments=4,
    ),
}


class FC2MainKernel(SegmentedFP8Kernel):
    """Main branch: W-multicast Stream-K clusters with L2::evict_first(W).

    - img2 (SEQ_LEN=712, BN=240): (2, 3, 1) x 3 clusters (18 SMs), 306 W-K steps per cluster
      (bz=0/1: 3 segments, bz=2: 4 segments), 3-way hardware W multicast.
    - img3 (SEQ_LEN=968, BN=256): (2, 2, 1) x 4 clusters (16 SMs), 412 W-K steps per cluster
      (twin clusters on W3[0..28), W0..W2 and W7[0..28), W4..W6), 2-way hardware W multicast.

    Split producers execute far ahead of split consumers for deterministic TMA Reduce-Add.
    """

    def __init__(self, seq_len, pdl=True):
        spec = _FC2_SPECS[seq_len]
        self.is_img3 = seq_len == IMG3_SEQ_LEN
        super().__init__(
            HIDDEN_SIZE,
            FFN_SIZE,
            seq_len=seq_len,
            token_tile=spec["token_tile"],
            operand_stages=6,
            cluster_n=spec["main_cluster_n"],
            cluster_count=spec["main_cluster_count"],
            use_w_multicast=True,
            add_residual=True,
            epi_n=16,
            output_stages=3,
            fixed_num_segments=4 if self.is_img3 else None,
            early_pdl_launch=False,
            evict_mode="always",
            has_k_offset=not self.is_img3,
            has_snake_k=False,
            scale_mode="zero",
            panel_fixed_per_cta=True,
            pdl=pdl,
        )

    @cute.jit
    def dynamic_num_segments(self, bz):
        # img2: bz=0: 3 segs (306), bz=1: 3 segs (306), bz=2: 4 segs (306).
        n = cutlass.Int32(3)
        if bz == cutlass.Int32(2):
            n = cutlass.Int32(4)
        return n

    @cute.jit
    def cta_panel(self, by, bz):
        if cutlass.const_expr(self.is_img3):
            panel = cutlass.Int32(2) * (bz % cutlass.Int32(2)) + by
        else:
            panel = by
        return panel

    @cute.jit
    def _img2_segment(self, bz, seg):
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
    def segment_k_len(self, bz, seg):
        if cutlass.const_expr(self.is_img3):
            k_len = cutlass.Int32(_IMG3_K_SPLIT)
            if seg > cutlass.Int32(0):
                k_len = cutlass.Int32(128)
        else:
            _, _, k_len = self._img2_segment(bz, seg)
        return k_len

    @cute.jit
    def writeback_coords(self, by, bz, seg):
        if cutlass.const_expr(self.is_img3):
            m_base = cutlass.Int32(4) * (bz // cutlass.Int32(2))
            m_pair = m_base + cutlass.Int32(3)
            if seg > cutlass.Int32(0):
                m_pair = m_base + (seg - cutlass.Int32(1))
            panel = cutlass.Int32(2) * (bz % cutlass.Int32(2)) + by
        else:
            m_pair, _, _ = self._img2_segment(bz, seg)
            panel = by
        return m_pair, panel

    @cute.jit
    def segment_task(self, by, bz, seg):
        if cutlass.const_expr(self.is_img3):
            m_pair, panel = self.writeback_coords(by, bz, seg)
            k_beg = cutlass.Int32(0)
            k_len = self.segment_k_len(bz, seg)
        else:
            m_pair, k_beg, k_len = self._img2_segment(bz, seg)
            panel = by
        return m_pair, panel, k_beg, k_len, cutlass.Int32(0), cutlass.Int32(1)


class FC2SideKernel(SegmentedFP8Kernel):
    """Side branch: (2, 1, 1) cluster(s) finishing split tails in lockstep with Main.

    - img2: 1 cluster handling W7[22..128) across N0/N1/N2 with middle-panel snake K.
    - img3: 2 clusters handling W3[28..128) and W7[28..128) across panel pairs (N0, N1)
      and (N2, N3) with in-SMEM 2-panel W reuse, snake K, and L2::evict_first(W) on pass 1.
    """

    def __init__(self, seq_len, pdl=True):
        spec = _FC2_SPECS[seq_len]
        self.is_img3 = seq_len == IMG3_SEQ_LEN
        self.paired_panels = self.is_img3
        self.k_beg = spec["side_k_beg"]
        self.k_len = spec["side_k_len"]
        super().__init__(
            HIDDEN_SIZE,
            FFN_SIZE,
            seq_len=seq_len,
            token_tile=spec["token_tile"],
            operand_stages=spec["side_ab_stages"],
            b_stages=spec["side_b_stages"],
            cluster_n=1,
            cluster_count=spec["side_cluster_count"],
            use_w_multicast=False,
            add_residual=True,
            epi_n=16,
            output_stages=3,
            fixed_num_segments=spec["side_num_segments"],
            early_pdl_launch=False,
            evict_mode="dynamic",
            has_k_offset=True,
            has_snake_k=True,
            scale_mode="zero",
            panel_fixed_per_cta=False,
            pdl=pdl,
        )

    @cute.jit
    def segment_k_len(self, bz, seg):
        return self.k_len

    @cute.jit
    def writeback_coords(self, by, bz, seg):
        if cutlass.const_expr(self.is_img3):
            m_pair = cutlass.Int32(3) + cutlass.Int32(4) * bz
        else:
            m_pair = cutlass.Int32(7)
        return m_pair, seg

    @cute.jit
    def segment_task(self, by, bz, seg):
        m_pair, panel = self.writeback_coords(by, bz, seg)
        reverse_k = cutlass.Int32(0)
        if panel == cutlass.Int32(1):
            reverse_k = cutlass.Int32(1)
        evict_w = cutlass.Int32(0)
        if panel == cutlass.Int32(self.n_tiles - 1):
            evict_w = cutlass.Int32(1)
        return m_pair, panel, cutlass.Int32(self.k_beg), self.k_len, reverse_k, evict_w

    @cute.jit
    def stage(
        self,
        mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
        cluster, epi, storage, shared_a, shared_b, shared_d,
        down_input_quant_inv_scale=None,
    ):
        if cutlass.const_expr(self.paired_panels):
            self._stage_paired(
                mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
                cluster, epi, storage, shared_a, shared_b, shared_d,
            )
        else:
            self._stage_segmented(
                mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
                cluster, epi, storage, shared_a, shared_b, shared_d,
            )

    @cute.jit
    def _stage_paired(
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
        m_pair = cutlass.Int32(3) + cutlass.Int32(4) * bz

        ab, acc_pipe, tmem_barrier, tmem, thr_mma, acc_layout = self._init_two_cta_pipelines(
            mma, atom_a, atom_b, atom_d, cluster, storage, warp, bx,
        )

        if warp == self.epilogue_warps + 1:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            dst_a, src_a, dst_b, src_b = self._partition_ab(
                atom_a, a, atom_b, b, shared_a, shared_b, thr_mma,
            )
            w_policy = evict_first_policy()
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            pair_bytes = (self.mma_tile[0] + 2 * self.tile[1]) * 128
            for pair in cutlass.range(2, unroll=1):
                p0 = cutlass.Int32(2) * pair
                p1 = p0 + cutlass.Int32(1)
                for dk in cutlass.range(self.k_len, unroll=1):
                    k = cutlass.Int32(self.k_beg) + dk
                    if pair == cutlass.Int32(1):
                        k = cutlass.Int32(self.k_beg + self.k_len - 1) - dk
                    ab.producer_acquire(state, expected_tx=pair_bytes)
                    barrier = ab.producer_get_barrier(state)
                    if pair == cutlass.Int32(1):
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
                        atom_b, src_b[None, p0, k], dst_b[None, state.index],
                        tma_bar_ptr=barrier,
                    )
                    cute.copy(
                        atom_b, src_b[None, p1, k], dst_b[None, state.index + self.ab_stages],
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
                for pair in cutlass.range(2, unroll=1):
                    ready = ab.consumer_try_wait(read)
                    pair0 = write.clone()
                    acc_pipe.producer_acquire(pair0)
                    write.advance()
                    pair1 = write.clone()
                    acc_pipe.producer_acquire(pair1)
                    write.advance()
                    dst0 = acc[None, None, None, pair0.index]
                    dst1 = acc[None, None, None, pair1.index]
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for dk in cutlass.range(self.k_len, unroll=1):
                        ab.consumer_wait(read, ready)
                        for part in cutlass.range(4, unroll_full=True):
                            cute.gemm(
                                mma, dst0,
                                ra[None, None, part, read.index],
                                rb[None, None, part, read.index],
                                dst0,
                            )
                            cute.gemm(
                                mma, dst1,
                                ra[None, None, part, read.index],
                                rb[None, None, part, read.index + self.ab_stages],
                                dst1,
                            )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab.consumer_release(read)
                        read.advance()
                        ready = cutlass.Boolean(True)
                        if dk + 1 < self.k_len:
                            ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_commit(pair0)
                    acc_pipe.producer_commit(pair1)
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            tmem_barrier.arrive()
            if bx == 0:
                acc_pipe.producer_tail(write)

        if warp < self.epilogue_warps:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self._writeback_bf16(
                acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
                tid, warp, bx, by, bz, epi, self.fixed_num_segments,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)


_plans = {}


def project_ffn_output_add_(x, weight, *, accum_dequant_scale, residual, pdl=True):
    """Scale the down projection, round it to BF16 and add to residual in place."""
    seq_len = x.shape[0]
    key = (seq_len, x.device, pdl)
    if key not in _plans:
        main_plan = compile_linear(
            FC2MainKernel(seq_len, pdl=pdl), (x, weight, accum_dequant_scale, residual), fmad=False,
        )
        side_plan = compile_linear(
            FC2SideKernel(seq_len, pdl=pdl), (x, weight, accum_dequant_scale, residual), fmad=False,
        )
        _plans[key] = (main_plan, side_plan)
    main_plan, side_plan = _plans[key]
    run_dual_stream(main_plan, side_plan, x, weight, accum_dequant_scale, residual, device=x.device)

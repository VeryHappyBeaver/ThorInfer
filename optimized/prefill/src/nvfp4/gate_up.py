# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Dual-stream CtaGroup.TWO NVFP4 Prefill FC1 (Gate/Up + FP32 GeGLU -> FP8) kernels.

Unified NVFP4 contract (matching denoise NVFP4):
  - Offline block-16 RHT + per-output-row FP32 weight_global_scale[2, 16384]
  - Online dynamic per-token FP32 x_gs[seq_pad] produced by PrefillPostLNNVFP4Kernel
  - Divergence-free FastEpi v2 epilogue writing FP8 ffn_fp8[seq_len, 16384] for NVFP4 FC2
    (via QuantFFNNVFP4Kernel).
"""

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32, Int32
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.utils import LayoutEnum
import cutlass.utils.blackwell_helpers as blackwell

from optimized.prefill.src.constants import FFN_SIZE, HIDDEN_SIZE, IMG2_SEQ_LEN, IMG3_SEQ_LEN
from optimized.prefill.src.cute_utils import (
    WarpGroupBarrier,
    evict_first_policy,
    make_fake_tensor_like,
    run_dual_stream,
    tanh_approx,
)
from optimized.prefill.src.nvfp4.linear import (
    copy_a_sfa_tile,
    copy_s2t_sf,
    init_two_cta_nvfp4_pipelines,
    make_blockscaled_operands,
    make_tmem_sf_tensors,
    partition_blockscaled_tma,
)

_GELU_C1 = 0.7978845608028654
_GELU_C3 = 0.7978845608028654 * 0.044715  # 0.035677408136300125


@dataclass(frozen=True)
class _FC1NVFP4Spec:
    seq_len: int
    bn: int
    bk: int
    ab_stages: int
    main_cluster_n: int
    main_clusters: int
    main_m_starts: tuple[int, ...]
    main_m_counts: tuple[int, ...]
    main_chunk_b: int
    main_stagger: bool
    side_clusters: int
    side_m_starts: tuple[int, ...]
    side_m_counts: tuple[int, ...]
    side_chunk_b: int
    side_stagger: bool


_STAGE_SPECS: dict[int, _FC1NVFP4Spec] = {
    # img2 (SEQ_LEN=712): 3 panels x BN=240 (seq_pad=720), single-pass 3-way W-mcast Main (18 SM) + Side (2 SM).
    IMG2_SEQ_LEN: _FC1NVFP4Spec(
        seq_len=IMG2_SEQ_LEN, bn=240, bk=128, ab_stages=7,
        main_cluster_n=3, main_clusters=3, main_m_starts=(0, 39, 78), main_m_counts=(39, 39, 38),
        main_chunk_b=39, main_stagger=False,
        side_clusters=1, side_m_starts=(116,), side_m_counts=(12,), side_chunk_b=12, side_stagger=False,
    ),
    # img3 (SEQ_LEN=968): 8 panels x BN=128 (seq_pad=1024), rolled SFB BK=256 s=7, B=4 odd-cluster stagger.
    IMG3_SEQ_LEN: _FC1NVFP4Spec(
        seq_len=IMG3_SEQ_LEN, bn=128, bk=256, ab_stages=7,
        main_cluster_n=2, main_clusters=4, main_m_starts=(0, 26, 52, 78), main_m_counts=(26, 26, 26, 26),
        main_chunk_b=4, main_stagger=True,
        side_clusters=2, side_m_starts=(104, 116), side_m_counts=(12, 12), side_chunk_b=4, side_stagger=True,
    ),
}


def fc1_nvfp4_panel_n(seq_len: int) -> int:
    """Return the token panel width BN used by NVFP4 FC1 for the given sequence length."""
    return _STAGE_SPECS[seq_len].bn


class _FC1NVFP4BaseKernel:
    """Dual-stream CtaGroup.TWO NVFP4 FC1 base kernel with rolled SFB and divergence-free FastEpi v2."""

    def __init__(
        self,
        *,
        seq_len: int,
        bn: int,
        bk: int,
        ab_stages: int,
        cluster_n: int,
        cluster_count: int,
        use_w_multicast: bool,
        m_starts: tuple[int, ...],
        m_counts: tuple[int, ...],
        chunk_b: int,
        stagger_odd: bool,
        pdl: bool = True,
    ):
        assert bk in (128, 256)
        assert bn % 16 == 0 and 128 <= bn <= 240
        self.seq_len = int(seq_len)
        self.bn = int(bn)
        self.bk = int(bk)
        self.n_rows = 2 * FFN_SIZE  # 32768
        self.k = HIDDEN_SIZE  # 2048
        self.sf_vec_size = 16
        self.mma_tile = (256, self.bn, self.bk)
        self.panel_m_pad = ((self.bn + 127) // 128) * 128
        self.tile_sfb = (128, self.panel_m_pad, self.bk)
        self.n_tiles = (self.seq_len + self.bn - 1) // self.bn
        self.seq_pad = self.n_tiles * self.bn
        assert self.n_tiles % cluster_n == 0
        self.num_pg = self.n_tiles // cluster_n
        self.k_tiles = self.k // self.bk
        self.mma_inst_k = self.bk // 64
        self.ab_stages = int(ab_stages)
        assert self.ab_stages <= self.k_tiles

        self.num_acc_cols = self.bn * 2
        self.num_sfa_cols = self.mma_inst_k * 4
        self.num_sfb_cols = (self.panel_m_pad // 128) * self.mma_inst_k * 4
        assert self.num_acc_cols + self.num_sfa_cols + self.num_sfb_cols <= 512

        self.cluster_n = int(cluster_n)
        self.cluster_count = int(cluster_count)
        self.use_w_multicast = bool(use_w_multicast)
        self.m_starts = tuple(int(x) for x in m_starts)
        self.m_counts = tuple(int(x) for x in m_counts)
        assert len(self.m_starts) == self.cluster_count and len(self.m_counts) == self.cluster_count
        self.chunk_b = int(chunk_b)
        self.stagger_odd = bool(stagger_odd)
        self.pdl = bool(pdl)

        self.epilogue_warps = 8
        self.output_type = cutlass.Float8E4M3FN
        self.output_shape = (FFN_SIZE, self.seq_len)
        self.output_layout = LayoutEnum.COL_MAJOR
        self.output_stages = 6
        self.epilogue_channels = 64
        self.epi_n = 32 if (self.bn % 32 == 0) else 16
        assert self.bn % self.epi_n == 0

    @cute.jit
    def cluster_m_range(self, bz):
        start = Int32(self.m_starts[0])
        count = Int32(self.m_counts[0])
        for i in cutlass.range_constexpr(1, self.cluster_count):
            if bz == Int32(i):
                start = Int32(self.m_starts[i])
                count = Int32(self.m_counts[i])
        return start, count

    @cute.jit
    def _regular_chunk(self, step, m_count, B, G):
        c_idx = step // (B * G)
        m_base = c_idx * B
        rem_m = m_count - m_base
        clen = B
        if rem_m < B:
            clen = rem_m
        in_chunk = step - c_idx * (B * G)
        return c_idx, m_base, clen, in_chunk

    @cute.jit
    def step_to_task(self, step, by, bz, m_count):
        """Closed-form chunked snake + optional odd-cluster half-chunk stagger."""
        if cutlass.const_expr(self.num_pg == 1):
            m_local = step
            panel_n = by
            is_evict = Int32(1)
        else:
            G = Int32(self.num_pg)
            B = Int32(self.chunk_b)
            half_b = Int32(self.chunk_b // 2)
            c_idx = Int32(0)
            m_base = Int32(0)
            clen = B
            in_chunk = Int32(0)

            if cutlass.const_expr(self.stagger_odd and self.chunk_b >= 2):
                if (bz & Int32(1)) != Int32(0):
                    first_steps = half_b * G
                    if step < first_steps:
                        c_idx = Int32(0)
                        m_base = Int32(0)
                        clen = half_b
                        in_chunk = step
                    else:
                        s1 = step - first_steps
                        c_after = s1 // (B * G)
                        c_idx = Int32(1) + c_after
                        m_base = half_b + c_after * B
                        rem_m = m_count - m_base
                        clen = B
                        if rem_m < B:
                            clen = rem_m
                        in_chunk = s1 - c_after * (B * G)
                else:
                    c_idx, m_base, clen, in_chunk = self._regular_chunk(step, m_count, B, G)
            else:
                c_idx, m_base, clen, in_chunk = self._regular_chunk(step, m_count, B, G)

            p_ord = in_chunk // clen
            off = in_chunk - p_ord * clen
            pg = p_ord
            if (c_idx & Int32(1)) != Int32(0):
                pg = G - Int32(1) - p_ord
            m_local = m_base + off
            if (p_ord & Int32(1)) != Int32(0):
                m_local = m_base + clen - Int32(1) - off
            is_evict = Int32(0)
            if p_ord == G - Int32(1):
                is_evict = Int32(1)
            panel_n = pg * Int32(self.cluster_n) + by
        return m_local, panel_n, is_evict

    @cute.jit
    def __call__(
        self,
        x_u8: cute.Tensor,
        w_u8: cute.Tensor,
        sfa_raw: cute.Tensor,
        sfb_raw: cute.Tensor,
        w_gs: cute.Tensor,
        x_gs: cute.Tensor,
        down_inv_scale: cute.Tensor,
        out_fp8: cute.Tensor,
        stream: cuda.CUstream,
    ):
        (
            mma, mma_sfb, cluster, sa, sb, ssfa, ssfb,
            atom_a, tma_a, atom_b, tma_b, atom_sfa, tma_sfa, atom_sfb, tma_sfb,
            tx_a_sfa, tx_b_sfb,
        ) = make_blockscaled_operands(
            x_u8, w_u8, sfa_raw, sfb_raw,
            m_total=self.n_rows, k_total=self.k, seq_pad=self.seq_pad,
            panel_m_pad=self.panel_m_pad, n_tiles=self.n_tiles,
            mma_tile=self.mma_tile, tile_sfb=self.tile_sfb,
            ab_stages=self.ab_stages, b_stages=self.k_tiles,
            cluster_n=self.cluster_n, use_w_multicast=self.use_w_multicast,
            sf_vec_size=self.sf_vec_size,
        )

        epi = (cute.make_layout(self.epilogue_channels), cute.make_layout(self.epi_n))
        sd = blackwell.make_smem_layout_epi(self.output_type, self.output_layout, epi, self.output_stages)
        out = cute.make_tensor(
            out_fp8.iterator, cute.make_layout(self.output_shape, stride=(1, self.output_shape[0])),
        )
        atom_d, tma_d = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            out,
            cute.slice_(sd, (None, None, 0)),
            cute.composition(cute.make_identity_layout(out.shape), epi),
        )

        self.kernel(
            mma, mma_sfb,
            atom_a, tma_a, atom_b, tma_b, atom_sfa, tma_sfa, atom_sfb, tma_sfb,
            atom_d, tma_d, w_gs, x_gs, down_inv_scale,
            cluster, sa, sb, ssfa, ssfb, sd, epi, tx_a_sfa, tx_b_sfb,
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
        mma_sfb: cute.TiledMma,
        atom_a: cute.CopyAtom,
        a: cute.Tensor,
        atom_b: cute.CopyAtom,
        b: cute.Tensor,
        atom_sfa: cute.CopyAtom,
        sfa: cute.Tensor,
        atom_sfb: cute.CopyAtom,
        sfb: cute.Tensor,
        atom_d: cute.CopyAtom,
        out: cute.Tensor,
        w_gs: cute.Tensor,
        x_gs: cute.Tensor,
        down_inv_scale: cute.Tensor,
        cluster: cute.Layout,
        sa: cute.ComposedLayout,
        sb: cute.ComposedLayout,
        ssfa: cute.Layout,
        ssfb: cute.Layout,
        sd: cute.ComposedLayout,
        epi: cute.Tile,
        tx_a_sfa: cutlass.Constexpr[int],
        tx_b_sfb: cutlass.Constexpr[int],
    ):
        @cute.struct
        class Storage:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.ab_stages]
            accumulators: cute.struct.MemRange[cutlass.Int64, 4]
            x_gs_smem: cute.struct.MemRange[Float32, 2 * self.bn]
            tmem_dealloc: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        shared_a = allocator.allocate_tensor(cutlass.Float4E2M1FN, sa.outer, byte_alignment=128, swizzle=sa.inner)
        shared_b = allocator.allocate_tensor(cutlass.Float4E2M1FN, sb.outer, byte_alignment=128, swizzle=sb.inner)
        shared_sfa = allocator.allocate_tensor(cutlass.Float8E4M3FN, ssfa, byte_alignment=128)
        shared_sfb = allocator.allocate_tensor(cutlass.Float8E4M3FN, ssfb, byte_alignment=128)
        shared_d = allocator.allocate_tensor(self.output_type, sd.outer, byte_alignment=128, swizzle=sd.inner)
        shared_x_gs = storage.x_gs_smem.get_tensor(cute.make_layout((2, self.bn), stride=(self.bn, 1)))

        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, bz = cute.arch.block_idx()
        bx = cute.arch.make_warp_uniform(bx)
        by = cute.arch.make_warp_uniform(by)
        bz = cute.arch.make_warp_uniform(bz)

        m_start, m_count = self.cluster_m_range(bz)
        num_steps = m_count * Int32(self.num_pg)

        ab, acc_pipe, tmem_barrier, tmem, thr_mma, thr_mma_sfb, acc_layout = init_two_cta_nvfp4_pipelines(
            mma, mma_sfb, atom_a, atom_b, atom_sfa, atom_sfb, atom_d, cluster, storage, warp, bx,
            ab_stages=self.ab_stages, acc_slots=2, epilogue_warps=self.epilogue_warps,
            cluster_n=self.cluster_n, use_w_multicast=self.use_w_multicast,
            mma_tile=self.mma_tile, tx_count=tx_a_sfa + tx_b_sfb,
        )

        # ---------------- Warp 9 (TMA Producer) ----------------
        if warp == self.epilogue_warps + 1:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()

            dst_a, src_a, dst_b, src_b, dst_sfa, src_sfa, dst_sfb, src_sfb = partition_blockscaled_tma(
                atom_a, a, atom_b, b, atom_sfa, sfa, atom_sfb, sfb,
                shared_a, shared_b, shared_sfa, shared_sfb, thr_mma, thr_mma_sfb,
                mma_tile=self.mma_tile, tile_sfb=self.tile_sfb,
            )

            a_mcast_mask = None
            if cutlass.const_expr(self.use_w_multicast):
                a_mcast_mask = cpasync.create_tma_multicast_mask(cluster, (bx, 0, by, 0), mcast_mode=2)
            w_policy = evict_first_policy()

            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            prev_n = Int32(-1)
            for step in cutlass.range(num_steps, unroll=1):
                m_local, panel_n, is_evict = self.step_to_task(step, by, bz, m_count)
                m_pair = m_start + m_local
                reload_x = panel_n != prev_n
                prev_n = panel_n
                expected = Int32(tx_a_sfa)
                if reload_x:
                    expected = Int32(tx_a_sfa + tx_b_sfb)

                for k in cutlass.range(self.k_tiles, unroll=1):
                    ab.producer_acquire(state, expected_tx=expected)
                    barrier = ab.producer_get_barrier(state)
                    copy_a_sfa_tile(
                        atom_a, src_a, dst_a, atom_sfa, src_sfa, dst_sfa,
                        m_pair, k, state.index, barrier, by, is_evict, w_policy,
                        use_w_multicast=self.use_w_multicast, a_mcast_mask=a_mcast_mask,
                    )
                    if reload_x:
                        cute.copy(atom_b, src_b[None, panel_n, k, 0], dst_b[None, k], tma_bar_ptr=barrier)
                        cute.copy(atom_sfb, src_sfb[None, 0, k, panel_n], dst_sfb[None, k], tma_bar_ptr=barrier)
                    ab.producer_commit(state)
                    state.advance()
            ab.producer_tail(state)

        # ---------------- Warp 8 (Rolled SFB MMA + S2T Consumer) ----------------
        if warp == self.epilogue_warps:
            ra = mma.make_fragment_A(shared_a)
            rb = mma.make_fragment_B(shared_b)
            acc_tmem_ptr = tmem.retrieve_ptr(Float32)
            acc = cute.make_tensor(acc_tmem_ptr, acc_layout)
            tCtSFA, tCtSFB = make_tmem_sf_tensors(
                mma, acc_tmem_ptr, ssfa, ssfb,
                mma_tile=self.mma_tile, sf_vec_size=self.sf_vec_size,
                num_acc_cols=self.num_acc_cols, num_sfa_cols=self.num_sfa_cols,
            )

            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stages)
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)

            if bx == 0:
                for step in cutlass.range(num_steps, unroll=1):
                    ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_acquire(write)
                    dst = acc[None, None, None, write.index]
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        ab.consumer_wait(read, ready)
                        copy_s2t_sf(shared_sfa, shared_sfb, tCtSFA, tCtSFB, read.index, k)
                        for part in cutlass.range(self.mma_inst_k, unroll_full=True):
                            mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, part)].iterator)
                            mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, part)].iterator)
                            cute.gemm(
                                mma, dst,
                                ra[(None, None, part, read.index)],
                                rb[(None, None, part, k)],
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
            if bx == 0:
                acc_pipe.producer_tail(write)

        # ---------------- Warps 0-7 (Divergence-Free FastEpi v2) ----------------
        if warp < self.epilogue_warps:
            pointer = tmem.retrieve_ptr(Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self.writeback(
                acc, shared_d, shared_x_gs, out, w_gs, x_gs, down_inv_scale, atom_d, acc_pipe,
                tid, warp, bx, by, bz, m_start, m_count, num_steps, epi,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

    @cute.jit
    def writeback(
        self,
        acc, shared_d, shared_x_gs, out, w_gs, x_gs, down_inv_scale, atom_d, acc_pipe,
        tid, warp, bx, by, bz, m_start, m_count, num_steps, epi,
    ):
        consumer = cute.arch.make_warp_uniform(warp // 4)
        warp_in_wg = cute.arch.make_warp_uniform(warp % 4)
        tid_in_wg = tid % 128
        lane = cute.arch.lane_idx()

        cta_tile = (128, self.bn, self.bk)
        acc_epi_shape = (cute.make_layout(128), cute.make_layout(self.epi_n))
        acc_epi = cute.flat_divide(acc[(None, None), 0, 0, None], acc_epi_shape)
        load_atom = blackwell.get_tmem_load_op(
            cta_tile, self.output_layout, cutlass.BFloat16, Float32, acc_epi_shape, False,
        )
        load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
        thread = load.get_slice(tid_in_wg)
        src_acc = thread.partition_S(acc_epi)
        coords = thread.partition_D(cute.flat_divide(cute.make_identity_tensor(cta_tile[:2]), acc_epi_shape))
        c_local = coords[None, None, None, 0, 0]
        values = cute.make_rmem_tensor(c_local.shape, Float32)

        fence = WarpGroupBarrier(barrier_id=2 + consumer, num_threads=128)
        stores = pipeline.PipelineTmaStore.create(
            num_stages=3, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        )
        read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        if consumer == 1:
            read.advance()

        store_count = Int32(0)
        half_recip = Float32(0.5) * down_inv_scale[0]
        pdl_waited = cutlass.Boolean(False)
        cached_panel = Int32(-1)
        num_pairs = cute.size(values) // 4
        n_subtiles_full = Int32(self.bn // self.epi_n)
        n_subtiles_last = Int32((self.seq_len - (self.n_tiles - 1) * self.bn + self.epi_n - 1) // self.epi_n)

        # Each thread owns 2 unique output channels (lch0 and lch1 = lch0 + 8).
        lch0 = warp_in_wg * Int32(16) + (lane >> 2)
        lch1 = lch0 + Int32(8)

        for step in cutlass.range(consumer, num_steps, 2, unroll=1):
            m_local, panel_n, _ = self.step_to_task(step, by, bz, m_count)
            m = Int32(2) * (m_start + m_local) + bx
            base_ch = m * Int32(64)
            subtiles = n_subtiles_full
            if panel_n == Int32(self.n_tiles - 1):
                subtiles = n_subtiles_last

            # Preload 4 per-row w_gs floats before acc_pipe.consumer_wait (hidden behind MMA).
            wg0 = w_gs[0, base_ch + lch0]
            wu0_hr = w_gs[1, base_ch + lch0] * half_recip
            wg1 = w_gs[0, base_ch + lch1]
            wu1_hr = w_gs[1, base_ch + lch1] * half_recip

            gd = cute.flat_divide(cute.local_tile(out, (64, self.bn), (m, panel_n)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1),
                cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2),
            )
            acc_pipe.consumer_wait(read)
            if cutlass.const_expr(self.pdl):
                if not pdl_waited:
                    cute.arch.griddepcontrol_wait()
                    pdl_waited = cutlass.Boolean(True)

            # Cache entire panel's x_gs[BN] into shared_x_gs[consumer, 0..BN-1] once per panel switch.
            if panel_n != cached_panel:
                panel_tok_base = panel_n * Int32(self.bn)
                shared_x_gs[consumer, tid_in_wg] = x_gs[panel_tok_base + tid_in_wg]
                if cutlass.const_expr(self.bn > 128):
                    if tid_in_wg < Int32(self.bn - 128):
                        shared_x_gs[consumer, tid_in_wg + Int32(128)] = x_gs[panel_tok_base + tid_in_wg + Int32(128)]
                fence.arrive_and_wait()
                cached_panel = panel_n

            for subtile in cutlass.range(subtiles, unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == subtiles - 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(read)
                slot = consumer * 3 + store_count % 3
                sub_off = subtile * Int32(self.epi_n)

                gs = cute.make_rmem_tensor((num_pairs * 2,), Float32)
                zs = cute.make_rmem_tensor((num_pairs * 2,), Float32)
                ths = cute.make_rmem_tensor((num_pairs * 2,), Float32)
                gus = cute.make_rmem_tensor((num_pairs * 2,), Float32)

                # Phase 1: SMEM-broadcast x_gs + fused polynomial z = g * fma(c3, g*g, c1).
                for pair in cutlass.range_constexpr(num_pairs):
                    coord0 = c_local[pair * 4]
                    wg = wg0
                    if (coord0[0] & Int32(16)) != Int32(0):
                        wg = wg1
                    col0 = coord0[1]
                    xs0 = shared_x_gs[consumer, sub_off + col0]
                    xs1 = shared_x_gs[consumer, sub_off + col0 + Int32(1)]

                    g0 = (values[pair * 4 + 0] * wg) * xs0
                    g1 = (values[pair * 4 + 1] * wg) * xs1
                    gs[pair * 2 + 0] = g0
                    gs[pair * 2 + 1] = g1
                    zs[pair * 2 + 0] = g0 * (Float32(_GELU_C1) + Float32(_GELU_C3) * (g0 * g0))
                    zs[pair * 2 + 1] = g1 * (Float32(_GELU_C1) + Float32(_GELU_C3) * (g1 * g1))

                # Phase 2: Batch all MUFU.TANH back-to-back, hide latency with independent up*wu_hr*xs*g.
                for k in cutlass.range_constexpr(num_pairs * 2):
                    ths[k] = tanh_approx(zs[k])

                for pair in cutlass.range_constexpr(num_pairs):
                    coord0 = c_local[pair * 4]
                    wu = wu0_hr
                    if (coord0[0] & Int32(16)) != Int32(0):
                        wu = wu1_hr
                    col0 = coord0[1]
                    xs0 = shared_x_gs[consumer, sub_off + col0]
                    xs1 = shared_x_gs[consumer, sub_off + col0 + Int32(1)]
                    gus[pair * 2 + 0] = gs[pair * 2 + 0] * ((values[pair * 4 + 2] * wu) * xs0)
                    gus[pair * 2 + 1] = gs[pair * 2 + 1] * ((values[pair * 4 + 3] * wu) * xs1)

                # Phase 3: Final FFMA (gu * th + gu) -> divergence-free direct shared_d FP8 store.
                for pair in cutlass.range_constexpr(num_pairs):
                    coord0 = c_local[pair * 4]
                    col0 = coord0[1]
                    ch = coord0[0] // 16 * 8 + coord0[0] % 8
                    gu0 = gus[pair * 2 + 0]
                    gu1 = gus[pair * 2 + 1]
                    shared_d[ch, col0, slot] = (gu0 * ths[pair * 2 + 0] + gu0).to(self.output_type)
                    shared_d[ch, col0 + Int32(1), slot] = (gu1 * ths[pair * 2 + 1] + gu1).to(self.output_type)

                cute.arch.fence_proxy("async.shared", space="cta")
                fence.arrive_and_wait()
                if warp_in_wg == 0:
                    cute.copy(atom_d, tma_src[None, slot], tma_dst[None, 0, subtile])
                    stores.producer_commit()
                    stores.producer_acquire()
                fence.arrive_and_wait()
                store_count += 1
            read.advance()
            read.advance()
        if warp_in_wg == 0:
            stores.producer_tail()


class FC1NVFP4MainKernel(_FC1NVFP4BaseKernel):
    """Main dual-stream NVFP4 FC1 branch with hardware W+SFA multicast."""


class FC1NVFP4SideKernel(_FC1NVFP4BaseKernel):
    """Side dual-stream NVFP4 FC1 branch filling remaining SMs."""


_plans = {}


def _compile_branch(k_obj, tensors):
    x_u8, w_u8, sfa, sfb, w_gs, x_gs, down_inv_scale, out_fp8 = tensors
    return cute.compile(
        k_obj,
        make_fake_tensor_like(x_u8, cutlass.Uint8, assumed_align=32),
        make_fake_tensor_like(w_u8, cutlass.Uint8, assumed_align=32),
        make_fake_tensor_like(sfa, cutlass.Float8E4M3FN),
        make_fake_tensor_like(sfb, cutlass.Float8E4M3FN),
        make_fake_tensor_like(w_gs, cutlass.Float32),
        make_fake_tensor_like(x_gs, cutlass.Float32),
        make_fake_tensor_like(down_inv_scale, cutlass.Float32),
        make_fake_tensor_like(out_fp8, cutlass.Float8E4M3FN, assumed_align=16),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def project_gate_up_geglu_quantize_nvfp4(
    x_u8,
    w_u8,
    sfa,
    sfb,
    *,
    w_gs,
    x_gs,
    output_quant_inv_scale,
    out,
    seq_len: int,
    pdl: bool = True,
):
    """Dual-stream NVFP4 Gate/Up GEMM with fused FP32 GeGLU and FP8 writeback."""
    spec = _STAGE_SPECS[seq_len]
    key = (seq_len, x_u8.device, bool(pdl))
    if key not in _plans:
        main_k = FC1NVFP4MainKernel(
            seq_len=spec.seq_len, bn=spec.bn, bk=spec.bk, ab_stages=spec.ab_stages,
            cluster_n=spec.main_cluster_n, cluster_count=spec.main_clusters,
            use_w_multicast=(spec.main_cluster_n > 1),
            m_starts=spec.main_m_starts, m_counts=spec.main_m_counts,
            chunk_b=spec.main_chunk_b, stagger_odd=spec.main_stagger,
            pdl=bool(pdl),
        )
        side_k = FC1NVFP4SideKernel(
            seq_len=spec.seq_len, bn=spec.bn, bk=spec.bk, ab_stages=spec.ab_stages,
            cluster_n=1, cluster_count=spec.side_clusters,
            use_w_multicast=False,
            m_starts=spec.side_m_starts, m_counts=spec.side_m_counts,
            chunk_b=spec.side_chunk_b, stagger_odd=spec.side_stagger,
            pdl=bool(pdl),
        )
        tensors = (x_u8, w_u8, sfa, sfb, w_gs, x_gs, output_quant_inv_scale, out)
        _plans[key] = (_compile_branch(main_k, tensors), _compile_branch(side_k, tensors))
    main_plan, side_plan = _plans[key]
    run_dual_stream(
        main_plan, side_plan,
        x_u8, w_u8, sfa, sfb, w_gs, x_gs, output_quant_inv_scale, out,
        device=x_u8.device,
    )

# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Unified dual-stream CtaGroup.TWO NVFP4 Prefill FC2 (down_proj -> BF16 TMA Reduce-Add).

Both img2 (seq_len=712 -> 3x256 panels) and img3 (seq_len=968 -> 4x256 panels) share the exact same
BN=256, BK=256, ab_stages=5, acc_slots=1, epi_n=32, output_stages=3 kernel architecture with rolled
1-slot TMEM SFB, hardware W+SFA multicast, producer-first deterministic Stream-K across all 20 SMs,
and per-row w_gs * per-token x_gs dequantization fused with BF16 TMA Reduce-Add into residual_bf16.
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
)
from optimized.prefill.src.nvfp4.linear import (
    copy_a_sfa_tile,
    copy_s2t_sf,
    init_two_cta_nvfp4_pipelines,
    make_blockscaled_operands,
    make_tmem_sf_tensors,
    partition_blockscaled_tma,
)


@dataclass(frozen=True)
class _FC2NVFP4Spec:
    seq_len: int
    bn: int
    bk: int
    ab_stages: int
    acc_slots: int
    epi_n: int
    output_stages: int
    main_cluster_n: int
    main_clusters: int
    # Main segments per cluster bz: (m_pair, panel_group, k_beg, k_len, evict_w)
    main_segs: tuple[tuple[tuple[int, int, int, int, int], ...], ...]
    side_clusters: int
    # Side tasks per cluster bz: (m_pair, panel_start, num_panels, k_beg, k_len, evict_last_only)
    side_tasks: tuple[tuple[tuple[int, int, int, int, int, int], ...], ...]


_FC2_SPECS: dict[int, _FC2NVFP4Spec] = {
    IMG2_SEQ_LEN: _FC2NVFP4Spec(
        seq_len=IMG2_SEQ_LEN, bn=256, bk=256, ab_stages=5, acc_slots=1,
        epi_n=32, output_stages=3,
        main_cluster_n=3, main_clusters=3,
        main_segs=(
            ((0, 0, 0, 64, 1), (1, 0, 0, 64, 1), (2, 0, 0, 25, 1)),
            ((3, 0, 0, 64, 1), (2, 0, 25, 39, 1), (4, 0, 0, 50, 1)),
            ((7, 0, 0, 11, 1), (5, 0, 0, 64, 1), (4, 0, 50, 14, 1), (6, 0, 0, 64, 1)),
        ),
        side_clusters=1,
        side_tasks=(
            ((7, 0, 3, 11, 53, 1),),
        ),
    ),
    IMG3_SEQ_LEN: _FC2NVFP4Spec(
        seq_len=IMG3_SEQ_LEN, bn=256, bk=256, ab_stages=5, acc_slots=1,
        epi_n=32, output_stages=3,
        main_cluster_n=2, main_clusters=4,
        main_segs=(
            ((3, 0, 0, 14, 1), (0, 0, 0, 64, 1), (1, 0, 0, 64, 1), (2, 0, 0, 64, 1)),
            ((3, 1, 0, 14, 1), (0, 1, 0, 64, 1), (1, 1, 0, 64, 1), (2, 1, 0, 64, 1)),
            ((7, 0, 0, 14, 1), (4, 0, 0, 64, 1), (5, 0, 0, 64, 1), (6, 0, 0, 64, 1)),
            ((7, 1, 0, 14, 1), (4, 1, 0, 64, 1), (5, 1, 0, 64, 1), (6, 1, 0, 64, 1)),
        ),
        side_clusters=2,
        side_tasks=(
            ((3, 0, 4, 14, 50, 1),),
            ((7, 0, 4, 14, 50, 1),),
        ),
    ),
}


def fc2_nvfp4_panel_n(seq_len: int) -> int:
    """Return the token panel size BN for the unified NVFP4 FC2 kernel."""
    if seq_len not in _FC2_SPECS:
        raise ValueError(f"Unsupported sequence length for NVFP4 FC2: {seq_len}")
    return _FC2_SPECS[seq_len].bn


class _FC2NVFP4BaseKernel:
    """Parameterized dual-stream CtaGroup.TWO NVFP4 FC2 kernel (Main or Side)."""

    def __init__(self, spec: _FC2NVFP4Spec, *, is_side: bool, pdl: bool = True):
        self.spec = spec
        self.is_side = bool(is_side)
        self.seq_len = int(spec.seq_len)
        self.bn = int(spec.bn)
        self.bk = int(spec.bk)
        self.m_total = HIDDEN_SIZE
        self.k_total = FFN_SIZE
        self.sf_vec_size = 16
        self.mma_tile = (256, self.bn, self.bk)
        self.cta_tile = (128, self.bn, self.bk)
        self.panel_m_pad = ((self.bn + 127) // 128) * 128
        self.tile_sfb = (128, self.panel_m_pad, self.bk)
        self.n_tiles = (self.seq_len + self.bn - 1) // self.bn
        self.seq_pad = self.n_tiles * self.bn
        self.mma_inst_k = self.bk // 64
        self.ab_stages = int(spec.ab_stages)
        self.acc_slots = int(spec.acc_slots)
        assert self.acc_slots in (1, 2)

        self.num_acc_cols = self.bn * self.acc_slots
        self.num_sfa_cols = self.mma_inst_k * 4
        self.num_sfb_cols = (self.panel_m_pad // 128) * self.mma_inst_k * 4
        assert self.num_acc_cols + self.num_sfa_cols + self.num_sfb_cols <= 512

        self.cluster_n = 1 if self.is_side else int(spec.main_cluster_n)
        self.cluster_count = int(spec.side_clusters) if self.is_side else int(spec.main_clusters)
        self.use_w_multicast = (not self.is_side) and (self.cluster_n > 1)
        self.pdl = bool(pdl)

        if self.is_side:
            flat_segs = []
            for bz_tasks in spec.side_tasks:
                segs = []
                for m_pair, p_start, num_p, k_beg, k_len, evict_last in bz_tasks:
                    for idx in range(num_p):
                        panel = p_start + idx
                        snake_rev = idx & 1
                        evict_w = 1 if (evict_last and idx == num_p - 1) else 0
                        segs.append((m_pair, panel, k_beg, k_len, evict_w, snake_rev))
                flat_segs.append(tuple(segs))
            self.segs_by_bz = tuple(flat_segs)
        else:
            flat_segs = []
            for bz_segs in spec.main_segs:
                segs = [(mp, pg, kb, kl, ev, 0) for mp, pg, kb, kl, ev in bz_segs]
                flat_segs.append(tuple(segs))
            self.segs_by_bz = tuple(flat_segs)

        self.epilogue_warps = 4
        self.output_type = cutlass.BFloat16
        self.output_shape = (HIDDEN_SIZE, self.seq_len)
        self.output_layout = LayoutEnum.COL_MAJOR
        self.output_stages = int(spec.output_stages)
        self.epilogue_channels = 128
        self.epi_n = int(spec.epi_n)
        assert self.bn % self.epi_n == 0

    @cute.jit
    def segment_count(self, bz):
        n = Int32(len(self.segs_by_bz[0]))
        for i in cutlass.range_constexpr(1, self.cluster_count):
            if bz == Int32(i):
                n = Int32(len(self.segs_by_bz[i]))
        return n

    @cute.jit
    def get_segment(self, bz, by, seg):
        m_pair = Int32(0)
        panel = Int32(0)
        k_beg = Int32(0)
        k_len = Int32(0)
        evict_w = Int32(0)
        snake_rev = Int32(0)
        for i in cutlass.range_constexpr(self.cluster_count):
            if bz == Int32(i):
                segs_i = self.segs_by_bz[i]
                for s in cutlass.range_constexpr(len(segs_i)):
                    if seg == Int32(s):
                        mp, pg_or_p, kb, kl, ev, rev = segs_i[s]
                        m_pair = Int32(mp)
                        if cutlass.const_expr(self.is_side):
                            panel = Int32(pg_or_p)
                        else:
                            panel = Int32(pg_or_p * self.cluster_n) + by
                        k_beg = Int32(kb)
                        k_len = Int32(kl)
                        evict_w = Int32(ev)
                        snake_rev = Int32(rev)
        return m_pair, panel, k_beg, k_len, evict_w, snake_rev

    @cute.jit
    def __call__(
        self,
        x_u8: cute.Tensor,
        w_u8: cute.Tensor,
        sfa_raw: cute.Tensor,
        sfb_raw: cute.Tensor,
        w_gs: cute.Tensor,
        x_gs: cute.Tensor,
        residual: cute.Tensor,
        stream: cuda.CUstream,
    ):
        (
            mma, mma_sfb, cluster, sa, sb, ssfa, ssfb,
            atom_a, tma_a, atom_b, tma_b, atom_sfa, tma_sfa, atom_sfb, tma_sfb,
            tx_a_sfa, tx_b_sfb,
        ) = make_blockscaled_operands(
            x_u8, w_u8, sfa_raw, sfb_raw,
            m_total=self.m_total, k_total=self.k_total, seq_pad=self.seq_pad,
            panel_m_pad=self.panel_m_pad, n_tiles=self.n_tiles,
            mma_tile=self.mma_tile, tile_sfb=self.tile_sfb,
            ab_stages=self.ab_stages, b_stages=self.ab_stages,
            cluster_n=self.cluster_n, use_w_multicast=self.use_w_multicast,
            sf_vec_size=self.sf_vec_size,
        )
        tx_total = tx_a_sfa + tx_b_sfb

        epi = (cute.make_layout(self.epilogue_channels), cute.make_layout(self.epi_n))
        sd = blackwell.make_smem_layout_epi(self.output_type, self.output_layout, epi, self.output_stages)
        out = cute.make_tensor(
            residual.iterator, cute.make_layout(self.output_shape, stride=(1, self.output_shape[0])),
        )
        atom_d, tma_d = cpasync.make_tiled_tma_atom(
            cpasync.CopyReduceBulkTensorTileS2GOp(cute.ReductionOp.ADD),
            out,
            cute.slice_(sd, (None, None, 0)),
            cute.composition(cute.make_identity_layout(out.shape), epi),
        )

        self.kernel(
            mma, mma_sfb,
            atom_a, tma_a, atom_b, tma_b, atom_sfa, tma_sfa, atom_sfb, tma_sfb,
            atom_d, tma_d, w_gs, x_gs,
            cluster, sa, sb, ssfa, ssfb, sd, epi, tx_total,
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
        cluster: cute.Layout,
        sa: cute.ComposedLayout,
        sb: cute.ComposedLayout,
        ssfa: cute.Layout,
        ssfb: cute.Layout,
        sd: cute.ComposedLayout,
        epi: cute.Tile,
        tx_total: cutlass.Constexpr[int],
    ):
        @cute.struct
        class Storage:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.ab_stages]
            accumulators: cute.struct.MemRange[cutlass.Int64, 2 * self.acc_slots]
            x_gs_smem: cute.struct.MemRange[Float32, self.bn]
            w_gs_smem: cute.struct.MemRange[Float32, 128]
            tmem_dealloc: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        shared_a = allocator.allocate_tensor(cutlass.Float4E2M1FN, sa.outer, byte_alignment=128, swizzle=sa.inner)
        shared_b = allocator.allocate_tensor(cutlass.Float4E2M1FN, sb.outer, byte_alignment=128, swizzle=sb.inner)
        shared_sfa = allocator.allocate_tensor(cutlass.Float8E4M3FN, ssfa, byte_alignment=128)
        shared_sfb = allocator.allocate_tensor(cutlass.Float8E4M3FN, ssfb, byte_alignment=128)
        shared_d = allocator.allocate_tensor(self.output_type, sd.outer, byte_alignment=128, swizzle=sd.inner)
        shared_x_gs = storage.x_gs_smem.get_tensor(cute.make_layout((self.bn,)))
        shared_w_gs = storage.w_gs_smem.get_tensor(cute.make_layout((128,)))

        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, bz = cute.arch.block_idx()
        bx = cute.arch.make_warp_uniform(bx)
        by = cute.arch.make_warp_uniform(by)
        bz = cute.arch.make_warp_uniform(bz)
        num_segs = self.segment_count(bz)

        ab, acc_pipe, tmem_barrier, tmem, thr_mma, thr_mma_sfb, acc_layout = init_two_cta_nvfp4_pipelines(
            mma, mma_sfb, atom_a, atom_b, atom_sfa, atom_sfb, atom_d, cluster, storage, warp, bx,
            ab_stages=self.ab_stages, acc_slots=self.acc_slots, epilogue_warps=self.epilogue_warps,
            cluster_n=self.cluster_n, use_w_multicast=self.use_w_multicast,
            mma_tile=self.mma_tile, tx_count=tx_total,
        )

        # ---------------- Warp 5 (TMA Producer) ----------------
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
            for seg in cutlass.range(num_segs, unroll=1):
                m_pair, panel, k_beg, k_len, evict_w, snake_rev = self.get_segment(bz, by, seg)
                for dk in cutlass.range(k_len, unroll=1):
                    k = k_beg + dk
                    if snake_rev != Int32(0):
                        k = k_beg + k_len - Int32(1) - dk
                    ab.producer_acquire(state)
                    barrier = ab.producer_get_barrier(state)
                    copy_a_sfa_tile(
                        atom_a, src_a, dst_a, atom_sfa, src_sfa, dst_sfa,
                        m_pair, k, state.index, barrier, by, evict_w, w_policy,
                        use_w_multicast=self.use_w_multicast, a_mcast_mask=a_mcast_mask,
                    )
                    cute.copy(atom_b, src_b[None, panel, k, 0], dst_b[None, state.index], tma_bar_ptr=barrier)
                    cute.copy(atom_sfb, src_sfb[None, 0, k, panel], dst_sfb[None, state.index], tma_bar_ptr=barrier)
                    ab.producer_commit(state)
                    state.advance()
            ab.producer_tail(state)

        # ---------------- Warp 4 (Rolled SFB MMA Consumer) ----------------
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
            write = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_slots)

            if bx == 0:
                for seg in cutlass.range(num_segs, unroll=1):
                    _, _, _, k_len, _, _ = self.get_segment(bz, by, seg)
                    ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_acquire(write)
                    dst = acc[None, None, None, write.index]
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for dk in cutlass.range(k_len, unroll=1):
                        ab.consumer_wait(read, ready)
                        copy_s2t_sf(shared_sfa, shared_sfb, tCtSFA, tCtSFB, read.index, read.index)
                        for part in cutlass.range(self.mma_inst_k, unroll_full=True):
                            mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, part)].iterator)
                            mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, part)].iterator)
                            cute.gemm(
                                mma, dst,
                                ra[(None, None, part, read.index)],
                                rb[(None, None, part, read.index)],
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
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            tmem_barrier.arrive()
            if bx == 0:
                acc_pipe.producer_tail(write)

        # ---------------- Warps 0-3 (Dequant w_gs * x_gs -> BF16 TMA Reduce-Add) ----------------
        if warp < self.epilogue_warps:
            pointer = tmem.retrieve_ptr(Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self.writeback(
                acc, shared_d, shared_x_gs, shared_w_gs, out, w_gs, x_gs, atom_d, acc_pipe,
                tid, warp, bx, by, bz, epi, num_segs,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

    @cute.jit
    def writeback(
        self, acc, shared_d, shared_x_gs, shared_w_gs, out, w_gs, x_gs, atom_d, acc_pipe,
        tid, warp, bx, by, bz, epi, num_segs,
    ):
        acc_epi = cute.flat_divide(acc[(None, None), 0, 0, None], epi)
        load_atom = blackwell.get_tmem_load_op(
            self.cta_tile, self.output_layout, self.output_type, Float32, epi, False,
        )
        load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
        src_acc = load.get_slice(tid).partition_S(acc_epi)
        coords = load.get_slice(tid).partition_D(
            cute.flat_divide(cute.make_identity_tensor(self.cta_tile[:2]), epi)
        )
        c_local = coords[None, None, None, 0, 0]
        values = cute.make_rmem_tensor(c_local.shape, Float32)
        rounded = cute.make_rmem_tensor(values.shape, self.output_type)
        store_atom = blackwell.get_smem_store_op(self.output_layout, self.output_type, Float32, load)
        store = cute.make_tiled_copy_D(store_atom, load)
        src_d = store.retile(rounded)
        dst_d = store.get_slice(tid).partition_D(shared_d)

        fence = WarpGroupBarrier(barrier_id=2, num_threads=128)
        stores = pipeline.PipelineTmaStore.create(
            num_stages=self.output_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        )
        read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_slots)
        store_count = Int32(0)
        pdl_waited = cutlass.Boolean(False)
        cached_panel = Int32(-1)
        cached_m = Int32(-1)
        n_subtiles_full = Int32(self.bn // self.epi_n)
        n_subtiles_last = Int32((self.seq_len - (self.n_tiles - 1) * self.bn + self.epi_n - 1) // self.epi_n)

        for seg in cutlass.range(num_segs, unroll=1):
            m_pair, panel, _, _, _, _ = self.get_segment(bz, by, seg)
            m = Int32(2) * m_pair + bx
            subtiles = n_subtiles_full
            if panel == Int32(self.n_tiles - 1):
                subtiles = n_subtiles_last

            if m != cached_m:
                shared_w_gs[tid] = w_gs[m * Int32(128) + tid]
                cached_m = m
                if panel == cached_panel:
                    fence.arrive_and_wait()

            gd = cute.flat_divide(cute.local_tile(out, self.cta_tile[:2], (m, panel)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1),
                cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2),
            )

            acc_pipe.consumer_wait(read)
            if cutlass.const_expr(self.pdl):
                if not pdl_waited:
                    cute.arch.griddepcontrol_wait()
                    pdl_waited = cutlass.Boolean(True)

            if panel != cached_panel:
                panel_tok_base = panel * Int32(self.bn)
                shared_x_gs[tid] = x_gs[panel_tok_base + tid]
                if cutlass.const_expr(self.bn > 128):
                    if tid < Int32(self.bn - 128):
                        shared_x_gs[tid + Int32(128)] = x_gs[panel_tok_base + tid + Int32(128)]
                fence.arrive_and_wait()
                cached_panel = panel

            for subtile in cutlass.range(subtiles, unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == subtiles - 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(read)
                sub_off = subtile * Int32(self.epi_n)
                for i in cutlass.range_constexpr(cute.size(values)):
                    ch, col = c_local[i]
                    rounded[i] = ((values[i] * shared_w_gs[ch]) * shared_x_gs[sub_off + col]).to(self.output_type)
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


class FC2NVFP4MainKernel(_FC2NVFP4BaseKernel):
    """Main dual-stream NVFP4 FC2 branch with hardware W+SFA multicast."""


class FC2NVFP4SideKernel(_FC2NVFP4BaseKernel):
    """Side dual-stream NVFP4 FC2 branch filling remaining SMs."""


_plans = {}


def _compile_branch(kernel, tensors):
    x_u8, w_u8, sfa, sfb, w_gs, x_gs, residual = tensors
    return cute.compile(
        kernel,
        make_fake_tensor_like(x_u8, cutlass.Uint8, assumed_align=32),
        make_fake_tensor_like(w_u8, cutlass.Uint8, assumed_align=32),
        make_fake_tensor_like(sfa, cutlass.Float8E4M3FN),
        make_fake_tensor_like(sfb, cutlass.Float8E4M3FN),
        make_fake_tensor_like(w_gs, cutlass.Float32),
        make_fake_tensor_like(x_gs, cutlass.Float32),
        make_fake_tensor_like(residual, cutlass.BFloat16, assumed_align=16),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def project_ffn_output_add_nvfp4_(
    x_u8,
    w_u8,
    sfa,
    sfb,
    *,
    w_gs,
    x_gs,
    residual,
    seq_len: int,
    pdl: bool = True,
):
    """Run unified dual-stream NVFP4 FC2 and accumulate BF16 output in-place into residual."""
    if seq_len not in _FC2_SPECS:
        raise ValueError(f"Unsupported sequence length for NVFP4 FC2: {seq_len}")
    key = (int(seq_len), x_u8.device, bool(pdl))
    if key not in _plans:
        spec = _FC2_SPECS[int(seq_len)]
        tensors = (x_u8, w_u8, sfa, sfb, w_gs, x_gs, residual)
        _plans[key] = (
            _compile_branch(FC2NVFP4MainKernel(spec, is_side=False, pdl=bool(pdl)), tensors),
            _compile_branch(FC2NVFP4SideKernel(spec, is_side=True, pdl=bool(pdl)), tensors),
        )
    main_plan, side_plan = _plans[key]
    run_dual_stream(main_plan, side_plan, x_u8, w_u8, sfa, sfb, w_gs, x_gs, residual, device=x_u8.device)

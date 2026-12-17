# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Shared CuTe Blackwell block-scaled NVFP4 GEMM building blocks (TMA, pipelines, TMEM SF, S2T)."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as blackwell
import cutlass.utils.blockscaled_layout as blockscaled

from optimized.prefill.src.cute_utils import WarpGroupBarrier


def sfb_num_bytes(seq_len: int, panel_n: int, k_size: int) -> int:
    """Return total BlockScaledBasicChunk(16) SFB bytes across all token panels."""
    num_panels = (seq_len + panel_n - 1) // panel_n
    panel_m_pad = ((panel_n + 127) // 128) * 128
    return num_panels * panel_m_pad * (k_size // 16)


@cute.jit
def make_blockscaled_operands(
    x_u8: cute.Tensor,
    w_u8: cute.Tensor,
    sfa_raw: cute.Tensor,
    sfb_raw: cute.Tensor,
    *,
    m_total: int,
    k_total: int,
    seq_pad: int,
    panel_m_pad: int,
    n_tiles: int,
    mma_tile: tuple,
    tile_sfb: tuple,
    ab_stages: int,
    b_stages: int,
    cluster_n: int,
    use_w_multicast: bool,
    sf_vec_size: int = 16,
):
    """Build 2-CTA block-scaled NVFP4 MMA, SMEM layouts, TMA atoms, and per-pair TX byte counts."""
    a = cute.make_tensor(
        cute.recast_ptr(w_u8.iterator, dtype=cutlass.Float4E2M1FN),
        cute.make_layout((m_total, k_total, 1), stride=(k_total, 1, m_total * k_total)),
    )
    b = cute.make_tensor(
        cute.recast_ptr(x_u8.iterator, dtype=cutlass.Float4E2M1FN),
        cute.make_layout((seq_pad, k_total, 1), stride=(k_total, 1, seq_pad * k_total)),
    )
    sfa = cute.make_tensor(
        sfa_raw.iterator,
        blockscaled.tile_atom_to_shape_SF((m_total, k_total, 1), sf_vec_size),
    )
    sfb = cute.make_tensor(
        sfb_raw.iterator,
        blockscaled.tile_atom_to_shape_SF((panel_m_pad, k_total, n_tiles), sf_vec_size),
    )

    mma = blackwell.make_blockscaled_trivial_tiled_mma(
        cutlass.Float4E2M1FN, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        cutlass.Float8E4M3FN, sf_vec_size, tcgen05.CtaGroup.TWO, mma_tile[:2],
    )
    mma_sfb = blackwell.make_blockscaled_trivial_tiled_mma(
        cutlass.Float4E2M1FN, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        cutlass.Float8E4M3FN, sf_vec_size, tcgen05.CtaGroup.ONE, tile_sfb[:2],
    )

    cluster = cute.tiled_divide(cute.make_layout((2, cluster_n, 1)), (mma.thr_id.shape,))
    unit_cluster = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma.thr_id.shape,))
    sfb_cluster = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma_sfb.thr_id.shape,))

    sa = blackwell.make_smem_layout_a(mma, mma_tile, cutlass.Float4E2M1FN, ab_stages)
    ssfa = blockscaled.make_smem_layout_sfa(mma, mma_tile, sf_vec_size, ab_stages)
    sb = blackwell.make_smem_layout_b(mma, mma_tile, cutlass.Float4E2M1FN, b_stages)
    ssfb = blockscaled.make_smem_layout_sfb(mma, mma_tile, sf_vec_size, b_stages)

    sa_1 = cute.slice_(sa, (None, None, None, 0))
    ssfa_1 = cute.slice_(ssfa, (None, None, None, 0))
    sb_1 = cute.slice_(sb, (None, None, None, 0))
    ssfb_1 = cute.slice_(ssfb, (None, None, None, 0))

    if cutlass.const_expr(use_w_multicast):
        a_op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
    else:
        a_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
    b_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)

    atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(a_op, a, sa_1, mma_tile, mma, unit_cluster.shape)
    atom_sfa, tma_sfa = cute.nvgpu.make_tiled_tma_atom_A(
        a_op, sfa, ssfa_1, mma_tile, mma, unit_cluster.shape, internal_type=cutlass.Int16,
    )
    atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(b_op, b, sb_1, mma_tile, mma, cluster.shape)
    atom_sfb, tma_sfb = cute.nvgpu.make_tiled_tma_atom_B(
        b_op, sfb, ssfb_1, tile_sfb, mma_sfb, sfb_cluster.shape, internal_type=cutlass.Int16,
    )

    # Total bytes across BOTH CTAs of a 2-CTA pair (bx=0 + bx=1).
    tx_a_sfa = 2 * (
        cute.size_in_bytes(cutlass.Float4E2M1FN, sa_1)
        + cute.size_in_bytes(cutlass.Float8E4M3FN, ssfa_1)
    )
    tx_b_sfb = 2 * (
        cute.size_in_bytes(cutlass.Float4E2M1FN, sb_1)
        + cute.size_in_bytes(cutlass.Float8E4M3FN, ssfb_1)
    )
    return (
        mma, mma_sfb, cluster, sa, sb, ssfa, ssfb,
        atom_a, tma_a, atom_b, tma_b, atom_sfa, tma_sfa, atom_sfb, tma_sfb,
        tx_a_sfa, tx_b_sfb,
    )


@cute.jit
def init_two_cta_nvfp4_pipelines(
    mma,
    mma_sfb,
    atom_a,
    atom_b,
    atom_sfa,
    atom_sfb,
    atom_d,
    cluster,
    storage,
    warp,
    bx,
    *,
    ab_stages: int,
    acc_slots: int,
    epilogue_warps: int,
    cluster_n: int,
    use_w_multicast: bool,
    mma_tile: tuple,
    tx_count: int,
):
    """Prefetch TMA descriptors, initialize 2-CTA TMA/UMMA pipelines, and allocate 512-col TMEM."""
    if warp == epilogue_warps + 1:
        cpasync.prefetch_descriptor(atom_a)
        cpasync.prefetch_descriptor(atom_b)
        cpasync.prefetch_descriptor(atom_sfa)
        cpasync.prefetch_descriptor(atom_sfb)
        cpasync.prefetch_descriptor(atom_d)

    if cutlass.const_expr(use_w_multicast):
        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(),
            num_stages=ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 1),
            enable_multicast_signaling=True,
            mcast_mode_mn=(1, 0),
            tx_count=tx_count,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
    else:
        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(),
            num_stages=ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 1),
            enable_multicast_signaling=True,
            tx_count=tx_count,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
    acc_pipe = pipeline.PipelineUmmaAsync.create(
        barrier_storage=storage.accumulators.data_ptr(),
        num_stages=acc_slots,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
        cta_layout_vmnk=cluster,
        defer_sync=True,
    )
    tmem_barrier = WarpGroupBarrier(barrier_id=1, num_threads=(epilogue_warps + 1) * 32)
    tmem = utils.TmemAllocator(
        storage.tmem_pointer.ptr,
        barrier_for_retrieve=tmem_barrier,
        allocator_warp_id=0,
        is_two_cta=True,
        num_allocated_columns=0,
        two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
    )
    pipeline_init_arrive(cluster_shape_mn=(2, cluster_n), is_relaxed=True)

    thr_mma = mma.get_slice(bx)
    thr_mma_sfb = mma_sfb.get_slice(0)
    acc_shape = mma.partition_shape_C(mma_tile[:2])
    acc_layout = mma.make_fragment_C(cute.append(acc_shape, acc_slots)).layout

    pipeline_init_wait(cluster_shape_mn=(2, cluster_n))
    tmem.allocate(512)
    tmem.relinquish_alloc_permit()
    if warp <= epilogue_warps:
        tmem.wait_for_alloc()
    return ab, acc_pipe, tmem_barrier, tmem, thr_mma, thr_mma_sfb, acc_layout


@cute.jit
def partition_blockscaled_tma(
    atom_a, a, atom_b, b, atom_sfa, sfa, atom_sfb, sfb,
    shared_a, shared_b, shared_sfa, shared_sfb,
    thr_mma, thr_mma_sfb,
    *,
    mma_tile: tuple,
    tile_sfb: tuple,
):
    """Partition global/SMEM A, B, SFA, and SFB tensors for TMA G2S copies."""
    ga = cute.local_tile(a, cute.slice_(mma_tile, (None, 0, None)), (None, None, None))
    gb = cute.local_tile(b, cute.slice_(mma_tile, (0, None, None)), (None, None, None))
    gsfa = cute.local_tile(sfa, cute.slice_(mma_tile, (None, 0, None)), (None, None, None))
    gsfb = cute.local_tile(sfb, cute.slice_(tile_sfb, (0, None, None)), (None, None, None))

    dst_a, src_a = cpasync.tma_partition(
        atom_a, 0, cute.make_layout(1),
        cute.group_modes(shared_a, 0, 3), cute.group_modes(thr_mma.partition_A(ga), 0, 3),
    )
    dst_b, src_b = cpasync.tma_partition(
        atom_b, 0, cute.make_layout(1),
        cute.group_modes(shared_b, 0, 3), cute.group_modes(thr_mma.partition_B(gb), 0, 3),
    )
    dst_sfa, src_sfa = cpasync.tma_partition(
        atom_sfa, 0, cute.make_layout(1),
        cute.group_modes(shared_sfa, 0, 3), cute.group_modes(thr_mma.partition_A(gsfa), 0, 3),
    )
    dst_sfa, src_sfa = cute.filter_zeros(dst_sfa), cute.filter_zeros(src_sfa)
    dst_sfb, src_sfb = cpasync.tma_partition(
        atom_sfb, 0, cute.make_layout(1),
        cute.group_modes(shared_sfb, 0, 3), cute.group_modes(thr_mma_sfb.partition_B(gsfb), 0, 3),
    )
    dst_sfb, src_sfb = cute.filter_zeros(dst_sfb), cute.filter_zeros(src_sfb)
    return dst_a, src_a, dst_b, src_b, dst_sfa, src_sfa, dst_sfb, src_sfb


@cute.jit
def copy_a_sfa_tile(
    atom_a, src_a, dst_a, atom_sfa, src_sfa, dst_sfa,
    m_pair, k, stage_idx, barrier, by, is_evict, w_policy,
    *,
    use_w_multicast: bool,
    a_mcast_mask=None,
):
    """Issue TMA G2S copy of weight A and scale SFA with optional multicast and L2::evict_first."""
    if cutlass.const_expr(use_w_multicast):
        if by == 0:
            if is_evict != Int32(0):
                cute.copy(
                    atom_a, src_a[None, m_pair, k, 0], dst_a[None, stage_idx],
                    tma_bar_ptr=barrier, mcast_mask=a_mcast_mask, cache_policy=w_policy,
                )
                cute.copy(
                    atom_sfa, src_sfa[None, m_pair, k, 0], dst_sfa[None, stage_idx],
                    tma_bar_ptr=barrier, mcast_mask=a_mcast_mask, cache_policy=w_policy,
                )
            else:
                cute.copy(
                    atom_a, src_a[None, m_pair, k, 0], dst_a[None, stage_idx],
                    tma_bar_ptr=barrier, mcast_mask=a_mcast_mask,
                )
                cute.copy(
                    atom_sfa, src_sfa[None, m_pair, k, 0], dst_sfa[None, stage_idx],
                    tma_bar_ptr=barrier, mcast_mask=a_mcast_mask,
                )
    else:
        if is_evict != Int32(0):
            cute.copy(
                atom_a, src_a[None, m_pair, k, 0], dst_a[None, stage_idx],
                tma_bar_ptr=barrier, cache_policy=w_policy,
            )
            cute.copy(
                atom_sfa, src_sfa[None, m_pair, k, 0], dst_sfa[None, stage_idx],
                tma_bar_ptr=barrier, cache_policy=w_policy,
            )
        else:
            cute.copy(
                atom_a, src_a[None, m_pair, k, 0], dst_a[None, stage_idx],
                tma_bar_ptr=barrier,
            )
            cute.copy(
                atom_sfa, src_sfa[None, m_pair, k, 0], dst_sfa[None, stage_idx],
                tma_bar_ptr=barrier,
            )


@cute.jit
def make_tmem_sf_tensors(
    mma, acc_tmem_ptr, ssfa, ssfb, *, mma_tile: tuple, sf_vec_size: int, num_acc_cols: int, num_sfa_cols: int,
):
    """Create rolled 1-slot TMEM views for SFA and SFB adjacent to accumulator columns."""
    ssfa_1 = cute.slice_(ssfa, (None, None, None, 0))
    ssfb_1 = cute.slice_(ssfb, (None, None, None, 0))
    sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + num_acc_cols, dtype=cutlass.Float8E4M3FN)
    tCtSFA_layout = blockscaled.make_tmem_layout_sfa(mma, mma_tile, sf_vec_size, ssfa_1)
    tCtSFB_layout = blockscaled.make_tmem_layout_sfb(mma, mma_tile, sf_vec_size, ssfb_1)
    tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
    sfb_base = acc_tmem_ptr + num_acc_cols + num_sfa_cols
    tCtSFB = cute.make_tensor(cute.recast_ptr(sfb_base, dtype=cutlass.Float8E4M3FN), tCtSFB_layout)
    return tCtSFA, tCtSFB


@cute.jit
def copy_s2t_sf(shared_sfa, shared_sfb, tCtSFA, tCtSFB, a_stage_idx, b_stage_idx):
    """Copy SFA and SFB scale-factor tiles from SMEM to TMEM via 2-CTA Cp4x32x128b."""
    copy_atom_s2t = cute.make_copy_atom(
        tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.TWO), cutlass.Float8E4M3FN,
    )
    s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, cute.filter_zeros(tCtSFA))
    thr_s2t_sfa = s2t_sfa.get_slice(0)
    tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
        s2t_sfa, thr_s2t_sfa.partition_S(cute.filter_zeros(shared_sfa)),
    )
    tCtSFA_s2t = thr_s2t_sfa.partition_D(cute.filter_zeros(tCtSFA))
    s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, cute.filter_zeros(tCtSFB))
    thr_s2t_sfb = s2t_sfb.get_slice(0)
    tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
        s2t_sfb, thr_s2t_sfb.partition_S(cute.filter_zeros(shared_sfb)),
    )
    tCtSFB_s2t = thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB))
    cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, a_stage_idx)], tCtSFA_s2t)
    cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, b_stage_idx)], tCtSFB_s2t)

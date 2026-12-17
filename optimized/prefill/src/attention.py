# Modifications Copyright (c) 2026 JL Zhan.
# Fixed-shape mainloop and numerical helpers adapted from FlashAttention eed1971f.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Unified 2-CTA FP8 grouped-query attention and Stream-KV merge for two- and three-image prefill.

Compile-time specialized by sequence length:
  - img2 (seq_len=712): 6-block KV-resident (nk <= 6), skips any fully padded tile, 3+3+4
    Stream-KV split when active Q-tiles > 20.
  - img3 (seq_len=968): 6-block KV-resident (nk <= 6) / 6-stage ring (nk in {7, 8}), never
    skips image tokens [0..767] (Q-tiles 0..23, KV-blocks 0..5), 4-way Stream-KV split on
    full-length tail tile 30 (nq == 31).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as blackwell
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from optimized.prefill.src.constants import (
    HEAD_DIM,
    IMG3_SEQ_LEN,
    NUM_Q_HEADS,
    SUPPORTED_SEQ_LENS,
)
from optimized.prefill.src.cute_utils import WarpGroupBarrier

_KV_STAGES = 6  # 6 K + 6 V + 1 Q = 226 KiB <= 227 KiB SMEM
_NUM_CLUSTERS = 10  # (2, 1, 1) x 10 = 20 SMs (1 wave)
_IMAGE_Q_TILES = 24  # img3: 3 x 256 image tokens [0..767] are never skipped
_IMAGE_KV_BLOCKS = 6  # img3: 3 x 256 image tokens [0..767] are always attended
_IMG3_SPLIT_SLOTS = 4  # img3: 4-way Stream-KV split for full-length tail tile 30
_MERGE_CTAS = 20
_MERGE_ROWS = 8


@dsl_user_op
def _fp8x4_to_f32(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
                Float32(d).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\tcvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}",
            "=f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fp8x4_to_u32(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
                Float32(d).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\tcvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _exp2_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mask_neg_inf(val: Float32, mask_bits: Uint32, bit_pos: int, *, loc=None, ip=None) -> Float32:
    bit_mask = 1 << bit_pos
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip), Uint32(mask_bits).ir_value(loc=loc, ip=ip)],
            f"{{\n\t.reg .u32 t;\n\t.reg .pred p;\n\tand.b32 t, $2, {bit_mask};\n\tsetp.ne.u32 p, t, 0;\n\tselp.f32 $0, $1, 0fFF800000, p;\n\t}}",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax(
    a: float | Float32, b: float | Float32, c: float | Float32 | None = None, *, loc=None, ip=None
) -> Float32:
    return Float32(
        nvvm.fmax(
            Float32(a).ir_value(loc=loc, ip=ip),
            Float32(b).ir_value(loc=loc, ip=ip),
            c=Float32(c).ir_value(loc=loc, ip=ip) if c is not None else None,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u64_pair(lo, hi, *, loc=None, ip=None):
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, {$1, $2};",
            "=l,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_v4_f32(addr: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0;",
            "=r,l,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _compute_split_range_img2(bz: Int32, nq: Int32, nk: Int32):
    """Map cluster bz to its Stream-KV split slice when active img2 Q-tiles > 20."""
    split_group = Int32(0)
    sub = Int32(0)
    gsize = Int32(3)
    if bz < Int32(3):
        split_group, sub, gsize = Int32(0), bz, Int32(3)
    elif bz < Int32(6):
        split_group, sub, gsize = Int32(1), bz - Int32(3), Int32(3)
    else:
        split_group, sub, gsize = Int32(2), bz - Int32(6), Int32(4)

    n_split_tiles = nq - Int32(20)
    split_beg = Int32(0)
    split_len = Int32(0)
    if split_group < n_split_tiles:
        base = nk // gsize
        rem = nk - base * gsize
        extra_before = sub if sub < rem else rem
        split_beg = sub * base + extra_before
        split_len = base + (Int32(1) if sub < rem else Int32(0))
    return split_group, Int32(20) + split_group, split_beg, split_len


@cute.jit
def _compute_schedule_img3(bz: Int32, nq: Int32, nk: Int32):
    """Map cluster bz to its full Q-tile count and optional 4-way split on img3 tail tile 30."""
    n_full_q = Int32(30) if nq == Int32(31) else nq
    n_split = Int32(1) if nq == Int32(31) else Int32(0)
    n_full_c = Int32(1) + (n_full_q - Int32(1) - bz) // Int32(10)

    has_t2 = (n_split == Int32(1)) and (bz < Int32(4))
    split_beg = Int32(0)
    split_len = Int32(0)
    if has_t2:
        base = nk >> Int32(2)
        rem = nk - base * Int32(4)
        extra_before = bz if bz < rem else rem
        split_beg = bz * base + extra_before
        split_len = base + (Int32(1) if bz < rem else Int32(0))

    return n_full_q, n_split, n_full_c, has_t2, n_full_q, split_beg, split_len


class PrefillAttnKernel:
    """2-CTA (2,1,1)x10 FP8 GQA attention with Paired-256 online softmax and Stream-KV."""

    def __init__(self, seq_len: int, *, pdl: bool = True):
        assert seq_len in SUPPORTED_SEQ_LENS
        self.seq_len = int(seq_len)
        self.is_img3 = self.seq_len == IMG3_SEQ_LEN
        self.total_q_rows = self.seq_len * NUM_Q_HEADS
        self.q_tiles = (self.total_q_rows + 255) // 256
        self.last_q_tile = self.q_tiles - 1
        self.kv_blocks = (self.seq_len + 127) // 128
        self.pad_words = 36 if self.is_img3 else 24
        self.q_list_cap = 32 if self.is_img3 else 24
        self.pdl = bool(pdl)
        self.qk_tiler = (256, 128, 256)
        self.pv_tiler = (256, 256, 128)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        pad: cute.Tensor,
        score_scale_log2: cute.Tensor,
        context_gain: cute.Tensor,
        out: cute.Tensor,
        partial_ms: cute.Tensor,
        merge_meta: cute.Tensor,
        partial_o_ptr: Int64,
        stream: cuda.CUstream,
    ):
        vt = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[1, 0]))
        qk = blackwell.make_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.TWO,
            (256, 128),
            tcgen05.OperandSource.SMEM,
        )
        pv = blackwell.make_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.TWO,
            (256, 256),
            tcgen05.OperandSource.TMEM,
        )
        cluster = cute.tiled_divide(cute.make_layout((2, 1, 1)), (qk.thr_id.shape,))
        sq = blackwell.make_smem_layout_a(qk, self.qk_tiler, cutlass.Float8E4M3FN, 1)
        sk = blackwell.make_smem_layout_b(qk, self.qk_tiler, cutlass.Float8E4M3FN, _KV_STAGES)
        sv = blackwell.make_smem_layout_b(pv, self.pv_tiler, cutlass.Float8E4M3FN, _KV_STAGES)
        tp = blackwell.make_smem_layout_a(pv, self.pv_tiler, cutlass.Float8E4M3FN, 2)

        load_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        aq, tq = cute.nvgpu.make_tiled_tma_atom_A(
            load_op, q, cute.select(sq, mode=[0, 1, 2]), self.qk_tiler, qk, cluster.shape
        )
        ak, tk = cute.nvgpu.make_tiled_tma_atom_B(
            load_op, k, cute.select(sk, mode=[0, 1, 2]), self.qk_tiler, qk, cluster.shape
        )
        av, tv = cute.nvgpu.make_tiled_tma_atom_B(
            load_op, vt, cute.select(sv, mode=[0, 1, 2]), self.pv_tiler, pv, cluster.shape
        )

        @cute.struct
        class Storage:
            q_bar: cute.struct.MemRange[Int64, 2]
            k_bar: cute.struct.MemRange[Int64, _KV_STAGES * 2]
            v_bar: cute.struct.MemRange[Int64, _KV_STAGES * 2]
            score_bar: cute.struct.MemRange[Int64, 4]
            p_bar: cute.struct.MemRange[Int64, 4]
            pv_done_bar: cute.struct.MemRange[Int64, 2]
            o_ready_bar: cute.struct.MemRange[Int64, 2]
            tmem_dealloc: Int64
            pointer: Int32
            pad_bits: cute.struct.MemRange[Uint32, self.pad_words]
            active_q: cute.struct.MemRange[Int32, self.q_list_cap]
            inactive_q: cute.struct.MemRange[Int32, self.q_list_cap]
            active_k: cute.struct.MemRange[Int32, 8]
            meta: cute.struct.MemRange[Int32, 4]
            softmax_stats: cute.struct.MemRange[Float32, 128]
            q_data: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sq)], 1024]
            k_data: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sk)], 1024]
            v_data: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sv)], 1024]

        self.storage = Storage
        self.kernel(
            tq, tk, tv, pad, score_scale_log2, context_gain, out, partial_ms, merge_meta, partial_o_ptr,
            aq, ak, av, qk, pv, cluster, sq, sk, sv, tp,
        ).launch(
            grid=(2, 1, _NUM_CLUSTERS),
            block=(384, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        pad: cute.Tensor,
        score_scale_log2: cute.Tensor,
        context_gain: cute.Tensor,
        out: cute.Tensor,
        partial_ms: cute.Tensor,
        merge_meta: cute.Tensor,
        partial_o_ptr: Int64,
        aq: cute.CopyAtom,
        ak: cute.CopyAtom,
        av: cute.CopyAtom,
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster: cute.Layout,
        sq: cute.ComposedLayout,
        sk: cute.ComposedLayout,
        sv: cute.ComposedLayout,
        tp: cute.ComposedLayout,
    ):
        tidx = cute.arch.thread_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx & 31
        bx, _, bz = cute.arch.block_idx()
        bx = cute.arch.make_warp_uniform(bx)
        bz = cute.arch.make_warp_uniform(bz)

        if warp == 9:
            cpasync.prefetch_descriptor(aq)
            cpasync.prefetch_descriptor(ak)
            cpasync.prefetch_descriptor(av)

        storage = utils.SmemAllocator().allocate(self.storage)
        group = pipeline.CooperativeGroup
        thread = pipeline.Agent.Thread

        q_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.q_bar.data_ptr(),
            num_stages=1,
            producer_group=group(thread, 1),
            consumer_group=group(pipeline.Agent.Warp, 1),
            enable_multicast_signaling=True,
            tx_count=2 * 128 * 256,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        k_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.k_bar.data_ptr(),
            num_stages=_KV_STAGES,
            producer_group=group(thread, 1),
            consumer_group=group(pipeline.Agent.Warp, 1),
            enable_multicast_signaling=True,
            tx_count=2 * 64 * 256,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        v_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.v_bar.data_ptr(),
            num_stages=_KV_STAGES,
            producer_group=group(thread, 1),
            consumer_group=group(pipeline.Agent.Warp, 1),
            enable_multicast_signaling=True,
            tx_count=2 * 128 * 128,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        score_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.score_bar.data_ptr(),
            num_stages=2,
            producer_group=group(thread, 1),
            consumer_group=group(thread, 8),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        p_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.p_bar.data_ptr(),
            num_stages=2,
            producer_group=group(thread, 8),
            consumer_group=group(thread, 1),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        pv_done_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.pv_done_bar.data_ptr(),
            num_stages=1,
            producer_group=group(thread, 1),
            consumer_group=group(thread, 8),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        o_ready_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.o_ready_bar.data_ptr(),
            num_stages=1,
            producer_group=group(thread, 8),
            consumer_group=group(thread, 1),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )

        # Bit-pack pad_mask into 32-token masks per Q-tile.
        pad_bits = storage.pad_bits.get_tensor(cute.make_layout(self.pad_words))
        active_q = storage.active_q.get_tensor(cute.make_layout(self.q_list_cap))
        inactive_q = storage.inactive_q.get_tensor(cute.make_layout(self.q_list_cap))
        active_k = storage.active_k.get_tensor(cute.make_layout(8))
        meta = storage.meta.get_tensor(cute.make_layout(4))

        if const_expr(self.is_img3):
            b0 = cute.arch.vote_ballot_sync(pad[tidx] != Uint32(0))
            if lane == 0:
                pad_bits[warp] = b0
            b1 = cute.arch.vote_ballot_sync(pad[tidx + 384] != Uint32(0))
            if lane == 0:
                pad_bits[warp + 12] = b1
            p2 = cutlass.Boolean(False)
            idx2 = tidx + 768
            if idx2 < self.seq_len:
                p2 = pad[idx2] != Uint32(0)
            b2 = cute.arch.vote_ballot_sync(p2)
            if lane == 0:
                pad_bits[warp + 24] = b2
        else:
            p0 = cutlass.Boolean(False)
            if tidx < self.seq_len:
                p0 = pad[tidx] != Uint32(0)
            b0 = cute.arch.vote_ballot_sync(p0)
            if lane == 0:
                pad_bits[warp] = b0
            p1 = cutlass.Boolean(False)
            idx1 = tidx + 384
            if idx1 < self.seq_len:
                p1 = pad[idx1] != Uint32(0)
            b1 = cute.arch.vote_ballot_sync(p1)
            if lane == 0:
                pad_bits[warp + 12] = b1

        cute.arch.barrier()
        if tidx == Int32(0):
            nq_v = Int32(0)
            niq_v = Int32(0)
            nk_v = Int32(0)
            for q_i in cutlass.range_constexpr(self.q_tiles):
                if const_expr(self.is_img3 and q_i < _IMAGE_Q_TILES):
                    active_q[nq_v] = Int32(q_i)
                    nq_v = nq_v + Int32(1)
                else:
                    if pad_bits[q_i] != Uint32(0):
                        active_q[nq_v] = Int32(q_i)
                        nq_v = nq_v + Int32(1)
                    else:
                        inactive_q[niq_v] = Int32(q_i)
                        niq_v = niq_v + Int32(1)
            for b_i in cutlass.range_constexpr(self.kv_blocks):
                if const_expr(self.is_img3 and b_i < _IMAGE_KV_BLOCKS):
                    active_k[nk_v] = Int32(b_i)
                    nk_v = nk_v + Int32(1)
                else:
                    any_k = pad_bits[4 * b_i] | pad_bits[4 * b_i + 1] | pad_bits[4 * b_i + 2] | pad_bits[4 * b_i + 3]
                    if any_k != Uint32(0):
                        active_k[nk_v] = Int32(b_i)
                        nk_v = nk_v + Int32(1)
            meta[0] = nq_v
            meta[1] = niq_v
            meta[2] = nk_v

        tbar = WarpGroupBarrier(barrier_id=2, num_threads=288)
        tmem = utils.TmemAllocator(
            storage.pointer.ptr,
            barrier_for_retrieve=tbar,
            allocator_warp_id=8,
            is_two_cta=True,
            num_allocated_columns=0,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)

        sQ = storage.q_data.get_tensor(sq.outer, swizzle=sq.inner)
        sK = storage.k_data.get_tensor(sk.outer, swizzle=sk.inner)
        sV = storage.v_data.get_tensor(sv.outer, swizzle=sv.inner)
        stats = storage.softmax_stats.get_tensor(cute.make_layout(128))

        qk_thr = qk.get_slice(bx)
        pv_thr = pv.get_slice(bx)
        scores = qk_thr.make_fragment_C(cute.append(qk_thr.partition_shape_C((256, 128)), 2))
        accum = pv_thr.make_fragment_C(pv_thr.partition_shape_C((256, 256)))
        accum = cute.make_tensor(accum.iterator + 256, accum.layout)
        p_base = pv_thr.make_fragment_A(cute.make_tensor(scores.iterator, tp.outer))[None, None, None, 0]
        probabilities = cute.make_tensor(
            p_base.iterator,
            cute.append(p_base.layout, cute.make_layout((2,), stride=(512,))),
        )

        pipeline_init_wait(cluster_shape_mn=(2, 1))
        if warp >= 8:
            cute.arch.setmaxregister_decrease(56)
        tmem.allocate(512)
        if warp <= 8:
            tmem.wait_for_alloc()

        nq = cute.arch.make_warp_uniform(meta[0])
        niq = cute.arch.make_warp_uniform(meta[1])
        nk = cute.arch.make_warp_uniform(meta[2])

        if const_expr(self.is_img3):
            n_full_q, n_split, n_full_c, has_t2, split_q_idx, split_beg, split_len = _compute_schedule_img3(
                bz, nq, nk
            )
            if warp >= 10:
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                if bz == Int32(0) and bx == Int32(0) and tidx == Int32(320):
                    merge_meta[0] = n_split
                    merge_meta[1] = active_q[n_full_q] if n_split == Int32(1) else Int32(0)
                self._zero_inactive_q(out, inactive_q, niq, bx, bz, warp, lane)
            if warp == 9:
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                self._load_img3(
                    qk_thr, pv_thr, q, k, v, sQ, sK, sV, aq, ak, av,
                    q_pipe, k_pipe, v_pipe, active_q, active_k, bz, nk,
                    n_full_c, has_t2, split_q_idx, split_beg, split_len,
                )
            if warp == 8:
                pointer = tmem.retrieve_ptr(Float32)
                if bx == 0:
                    self._mma_img3(
                        qk, pv, sQ, sK, sV, scores, accum, probabilities,
                        q_pipe, k_pipe, v_pipe, score_pipe, p_pipe, pv_done_pipe, o_ready_pipe,
                        nk, n_full_c, has_t2, split_beg, split_len,
                    )
                tmem.relinquish_alloc_permit()
                tbar.arrive_and_wait()
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                tmem.free(pointer)
            if warp < 4:
                cute.arch.setmaxregister_increase(248)
                self._softmax_img3(
                    qk_thr, scores, pad_bits, active_q, active_k, score_scale_log2, stats,
                    score_pipe, p_pipe, bx, bz, nk, n_full_c, has_t2, split_q_idx, split_beg, split_len,
                )
                tbar.arrive()
            if warp >= 4 and warp < 8:
                cute.arch.setmaxregister_decrease(168)
                self._correct_img3(
                    pv_thr, accum, stats, out, context_gain, active_q, partial_ms, partial_o_ptr,
                    pv_done_pipe, o_ready_pipe, bx, bz, nk, n_full_c, has_t2, split_q_idx, split_len,
                )
                tbar.arrive()
        else:
            split_group, split_q_idx, split_beg, split_len = _compute_split_range_img2(bz, nq, nk)
            has_t0 = (nk > Int32(0)) and (bz < nq)
            has_t1 = (nk > Int32(0)) and ((bz + Int32(10)) < nq)
            has_split_tile = (nk > Int32(0)) and (split_group < (nq - Int32(20)))
            has_t2 = has_split_tile and (split_len > Int32(0))

            if warp >= 10:
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                if bz == Int32(0) and bx == Int32(0) and tidx == Int32(320):
                    n_sp = nq - Int32(20)
                    if n_sp < Int32(0) or nk == Int32(0):
                        n_sp = Int32(0)
                    merge_meta[0] = n_sp
                    merge_meta[1] = active_q[20] if n_sp >= Int32(1) else Int32(0)
                    merge_meta[2] = active_q[21] if n_sp >= Int32(2) else Int32(0)
                    merge_meta[3] = active_q[22] if n_sp >= Int32(3) else Int32(0)
                self._zero_inactive_q(out, inactive_q, niq, bx, bz, warp, lane)
            if warp == 9:
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                if has_t0:
                    self._load_img2(
                        qk_thr, pv_thr, q, k, v, sQ, sK, sV, aq, ak, av,
                        q_pipe, k_pipe, v_pipe, active_q, active_k, bz, nk,
                        has_t1, has_t2, split_q_idx,
                    )
            if warp == 8:
                pointer = tmem.retrieve_ptr(Float32)
                if bx == 0 and has_t0:
                    self._mma_img2(
                        qk, pv, sQ, sK, sV, scores, accum, probabilities,
                        q_pipe, k_pipe, v_pipe, score_pipe, p_pipe, pv_done_pipe, o_ready_pipe,
                        nk, has_t1, has_t2, split_beg, split_len,
                    )
                tmem.relinquish_alloc_permit()
                tbar.arrive_and_wait()
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                tmem.free(pointer)
            if warp < 4:
                cute.arch.setmaxregister_increase(248)
                if has_t0:
                    self._softmax_img2(
                        qk_thr, scores, pad_bits, active_q, active_k, score_scale_log2, stats,
                        score_pipe, p_pipe, bx, bz, nk, has_t1, has_t2, split_q_idx, split_beg, split_len,
                    )
                tbar.arrive()
            if warp >= 4 and warp < 8:
                cute.arch.setmaxregister_decrease(168)
                if has_t0:
                    self._correct_img2(
                        pv_thr, accum, stats, out, context_gain, active_q, partial_ms, partial_o_ptr,
                        pv_done_pipe, o_ready_pipe, bx, bz, nk, has_t1, has_split_tile, has_t2, split_q_idx,
                    )
                tbar.arrive()

    # -----------------------------------------------------------------------
    # Shared Device Helpers
    # -----------------------------------------------------------------------

    @cute.jit
    def _zero_inactive_q(self, out, inactive_q, niq, bx, bz, warp, lane):
        if niq > Int32(0):
            dst_u64 = cute.recast_tensor(out, Uint64)
            cta_id = bz * Int32(2) + bx
            w_loc = warp - Int32(10)
            for idx_iq in cutlass.range(cta_id, niq, 20, unroll=1):
                qt = inactive_q[idx_iq]
                n_rows = Int32(64) if qt == Int32(self.last_q_tile) else Int32(256)
                r_base = qt * Int32(256)
                for r in cutlass.range(w_loc, n_rows, 2, unroll=1):
                    dst_u64[r_base + r, lane] = Uint64(0)

    @cute.jit
    def _partition_qkv_tma(self, qk_thr, pv_thr, q, k, v, sQ, sK, sV, aq, ak, av):
        gq = cute.local_tile(q, (256, 256), (None, 0))
        gk = cute.local_tile(k, (128, 256), (None, 0))
        gv = cute.local_tile(v, (256, 128), (0, None))
        dstq, srcq = cpasync.tma_partition(
            aq, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(qk_thr.partition_A(gq), 0, 3)
        )
        dstk, srck = cpasync.tma_partition(
            ak, 0, cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(qk_thr.partition_B(gk), 0, 3)
        )
        dstv, srcv = cpasync.tma_partition(
            av, 0, cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(pv_thr.partition_B(gv), 0, 3)
        )
        return dstq, srcq, dstk, srck, dstv, srcv

    @cute.jit
    def _gemm_qk(self, mma, dst, a, b):
        mma = cute.make_tiled_mma(mma.op)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        for part in cutlass.range_constexpr(8):
            cute.gemm(mma, dst, a[None, None, part], b[None, None, part], dst)
            mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _gemm_pv(self, mma, dst, a, b, accumulate):
        mma = cute.make_tiled_mma(mma.op)
        mma.set(tcgen05.Field.ACCUMULATE, accumulate)
        for part in cutlass.range_constexpr(4):
            cute.gemm(mma, dst, a[None, None, part], b[None, None, part], dst)
            mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _setup_softmax_tmem(self, qk_thr, scores, tid):
        src0 = scores[(None, None), 0, 0, 0]
        src1 = scores[(None, None), 0, 0, 1]
        prob0 = cute.make_tensor(src0.iterator, cute.composition(src0.layout, cute.make_layout((128, 32))))
        prob1 = cute.make_tensor(src1.iterator, cute.composition(src1.layout, cute.make_layout((128, 32))))
        ld_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(128)), Float32)
        st_atom = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        load0 = tcgen05.make_tmem_copy(ld_atom, src0).get_slice(tid)
        load1 = tcgen05.make_tmem_copy(ld_atom, src1).get_slice(tid)
        store0 = tcgen05.make_tmem_copy(st_atom, prob0).get_slice(tid)
        store1 = tcgen05.make_tmem_copy(st_atom, prob1).get_slice(tid)
        tS0 = load0.partition_S(src0)
        tS1 = load1.partition_S(src1)
        tP0 = store0.partition_D(prob0)
        tP1 = store1.partition_D(prob1)
        coords = qk_thr.partition_C(cute.make_identity_tensor((256, 128)))[(None, None), 0, 0]
        val_shape = load0.partition_D(coords).shape
        p_shape = store0.partition_S(cute.make_identity_tensor((128, 32))).shape
        return load0, load1, store0, store1, tS0, tS1, tP0, tP1, val_shape, p_shape

    @cute.jit
    def _softmax_fmax128(self, values, m_cur):
        mx0 = _fmax(m_cur, values[0], values[1])
        mx1 = _fmax(values[2], values[3])
        mx2 = _fmax(values[4], values[5])
        mx3 = _fmax(values[6], values[7])
        for i in cutlass.range_constexpr(8, 128, 8):
            mx0 = _fmax(mx0, values[i + 0], values[i + 1])
            mx1 = _fmax(mx1, values[i + 2], values[i + 3])
            mx2 = _fmax(mx2, values[i + 4], values[i + 5])
            mx3 = _fmax(mx3, values[i + 6], values[i + 7])
        return _fmax(_fmax(mx0, mx1), mx2, mx3)

    @cute.jit
    def _softmax_exp2_store_p(self, values, rmax, scale, slot, p_shape, store0, store1, tP0, tP1):
        packed = cute.make_rmem_tensor(p_shape, Float32)
        s0 = (Float32(0.0), Float32(0.0))
        s1 = (Float32(0.0), Float32(0.0))
        bias = Float32(8.0) - rmax * scale
        for j in cutlass.range_constexpr(32):
            i = j * 4
            x0, x1 = cute.arch.fma_packed_f32x2((values[i + 0], values[i + 1]), (scale, scale), (bias, bias))
            x2, x3 = cute.arch.fma_packed_f32x2((values[i + 2], values[i + 3]), (scale, scale), (bias, bias))
            p0 = _exp2_ftz(x0)
            p1 = _exp2_ftz(x1)
            p2 = _exp2_ftz(x2)
            p3 = _exp2_ftz(x3)
            s0 = cute.arch.add_packed_f32x2(s0, (p0, p1))
            s1 = cute.arch.add_packed_f32x2(s1, (p2, p3))
            packed[j] = _fp8x4_to_f32(p0, p1, p2, p3)
        if slot == Int32(1):
            cute.copy(store1, packed, tP1)
        else:
            cute.copy(store0, packed, tP0)
        cute.arch.fence_view_async_tmem_store()
        cute.arch.sync_warp()
        st = cute.arch.add_packed_f32x2(s0, s1)
        return st[0] + st[1]

    @cute.jit
    def _setup_correct_tmem(self, pv_thr, accum, tid):
        tOcO = pv_thr.partition_C(cute.make_identity_tensor((256, 256)))
        rs_tile = 64
        ld_rs = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(rs_tile)), Float32),
            cute.composition(accum, cute.make_layout((128, rs_tile))),
        ).get_slice(tid)
        st_rs = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(rs_tile)), Float32),
            cute.composition(accum, cute.make_layout((128, rs_tile))),
        ).get_slice(tid)
        tO_t2r_base = ld_rs.partition_S(cute.composition(accum, cute.make_layout((128, rs_tile))))
        tO_r2t_base = st_rs.partition_D(cute.composition(accum, cute.make_layout((128, rs_tile))))
        rs_shape = ld_rs.partition_D(cute.composition(tOcO, cute.make_layout((128, rs_tile)))).shape

        ld_ep = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32),
            cute.composition(accum, cute.make_layout((128, 32))),
        ).get_slice(tid)
        tO_ep_base = ld_ep.partition_S(cute.composition(accum, cute.make_layout((128, 32))))
        ep_shape = ld_ep.partition_D(cute.composition(tOcO, cute.make_layout((128, 32)))).shape
        return ld_rs, st_rs, tO_t2r_base, tO_r2t_base, rs_shape, ld_ep, tO_ep_base, ep_shape

    @cute.jit
    def _correct_rescale(self, alpha, ld_rs, st_rs, tO_t2r_base, tO_r2t_base, rs_shape):
        if cute.arch.vote_ballot_sync(alpha < Float32(1.0)) != Uint32(0):
            for i in cutlass.range_constexpr(4):
                frg = cute.make_rmem_tensor(rs_shape, Float32)
                src_i = cute.make_tensor(tO_t2r_base.iterator + i * 64, tO_t2r_base.layout)
                cute.copy(ld_rs, src_i, frg)
                for j in cutlass.range_constexpr(0, 64, 2):
                    frg[j], frg[j + 1] = cute.arch.mul_packed_f32x2((frg[j], frg[j + 1]), (alpha, alpha))
                dst_i = cute.make_tensor(tO_r2t_base.iterator + i * 64, tO_r2t_base.layout)
                cute.copy(st_rs, frg, dst_i)
            cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def _correct_store_fp8_tile(
        self, q_tile, bx, warp, lane, row_gain, ld_ep, tO_ep_base, ep_shape, dst_u64,
        release_after, o_ready_pipe, or_w,
    ):
        if q_tile < Int32(self.last_q_tile) or (bx == Int32(0) and warp < Int32(2)):
            row_base = q_tile * Int32(256) + bx * Int32(128) + warp * Int32(32) + (lane & 24)
            for chunk in cutlass.range_constexpr(4):
                words = cute.make_rmem_tensor(cute.make_layout(16), Uint32)
                for sub in cutlass.range_constexpr(2):
                    idx_s = chunk * 2 + sub
                    frg = cute.make_rmem_tensor(ep_shape, Float32)
                    src_i = cute.make_tensor(tO_ep_base.iterator + idx_s * 32, tO_ep_base.layout)
                    cute.copy(ld_ep, src_i, frg)
                    for j in cutlass.range_constexpr(0, 32, 4):
                        x0, x1 = cute.arch.mul_packed_f32x2((frg[j + 0], frg[j + 1]), (row_gain, row_gain))
                        x2, x3 = cute.arch.mul_packed_f32x2((frg[j + 2], frg[j + 3]), (row_gain, row_gain))
                        words[sub * 8 + j // 4] = _fp8x4_to_u32(x0, x1, x2, x3)
                if const_expr(chunk == 3):
                    cute.arch.fence_view_async_tmem_load()
                    if release_after:
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            o_ready_pipe.producer_commit(or_w)
                        or_w.advance()
                for bit in cutlass.range_constexpr(3):
                    mask = 1 << bit
                    for w in cutlass.range_constexpr(8):
                        if const_expr((w & mask) == 0):
                            for part in cutlass.range_constexpr(2):
                                a = words[2 * w + part]
                                b_w = words[2 * (w + mask) + part]
                                send = b_w if (lane & mask) == 0 else a
                                peer = cute.arch.shuffle_sync_bfly(send, mask)
                                words[2 * w + part] = a if (lane & mask) == 0 else peer
                                words[2 * (w + mask) + part] = peer if (lane & mask) == 0 else b_w
                col_u64 = chunk * 8 + (lane & 7)
                for r in cutlass.range_constexpr(8):
                    rr = row_base + r
                    dst_u64[rr, col_u64] = _u64_pair(words[2 * r], words[2 * r + 1])
        else:
            if release_after:
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    o_ready_pipe.producer_commit(or_w)
                or_w.advance()
        return or_w

    @cute.jit
    def _correct_store_partial_o(
        self, split_tile, bx, bz, warp, lane, ld_ep, tO_ep_base, ep_shape, partial_o_ptr,
    ):
        if split_tile < Int32(self.last_q_tile) or (bx == Int32(0) and warp < Int32(2)):
            po_slot_base = partial_o_ptr + Int64(bz) * Int64(256 * 1024)
            row_grp = bx * Int32(128) + warp * Int32(32) + (lane & 24)
            col_in_chunk = (lane & 7) * Int32(16)
            for chunk in cutlass.range(8, unroll=1):
                frg = cute.make_rmem_tensor(ep_shape, Float32)
                src_i = cute.make_tensor(tO_ep_base.iterator + chunk * 32, tO_ep_base.layout)
                cute.copy(ld_ep, src_i, frg)
                for bit in cutlass.range_constexpr(3):
                    mask = 1 << bit
                    for g in cutlass.range_constexpr(8):
                        if const_expr((g & mask) == 0):
                            for elem in cutlass.range_constexpr(4):
                                a = frg[4 * g + elem]
                                b_v = frg[4 * (g + mask) + elem]
                                send = b_v if (lane & mask) == 0 else a
                                peer = cute.arch.shuffle_sync_bfly(send, mask)
                                frg[4 * g + elem] = a if (lane & mask) == 0 else peer
                                frg[4 * (g + mask) + elem] = peer if (lane & mask) == 0 else b_v
                col_bytes = Int64(chunk * Int32(128) + col_in_chunk)
                for r in cutlass.range_constexpr(8):
                    addr = po_slot_base + Int64(row_grp + Int32(r)) * Int64(1024) + col_bytes
                    _st_v4_f32(addr, frg[4 * r + 0], frg[4 * r + 1], frg[4 * r + 2], frg[4 * r + 3])
        cute.arch.fence_view_async_tmem_load()

    # -----------------------------------------------------------------------
    # img2 Specialization (6-block KV-resident, 3+3+4 multi-tile Stream-KV)
    # -----------------------------------------------------------------------

    @cute.jit
    def _load_img2(
        self, qk_thr, pv_thr, q, k, v, sQ, sK, sV, aq, ak, av,
        q_pipe, k_pipe, v_pipe, active_q, active_k, bz, nk, has_t1, has_t2, split_q_idx,
    ):
        dstq, srcq, dstk, srck, dstv, srcv = self._partition_qkv_tma(
            qk_thr, pv_thr, q, k, v, sQ, sK, sV, aq, ak, av,
        )
        q_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        k_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _KV_STAGES)
        v_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _KV_STAGES)

        q_pipe.producer_acquire(q_state)
        cute.copy(
            aq, srcq[None, active_q[bz]], dstq[None, q_state.index], tma_bar_ptr=q_pipe.producer_get_barrier(q_state)
        )
        q_pipe.producer_commit(q_state)
        q_state.advance()

        b0 = active_k[0]
        k_pipe.producer_acquire(k_state)
        cute.copy(ak, srck[None, b0], dstk[None, k_state.index], tma_bar_ptr=k_pipe.producer_get_barrier(k_state))
        k_pipe.producer_commit(k_state)
        k_state.advance()
        for idx in cutlass.range(1, nk, unroll=1):
            bk = active_k[idx]
            k_pipe.producer_acquire(k_state)
            cute.copy(ak, srck[None, bk], dstk[None, k_state.index], tma_bar_ptr=k_pipe.producer_get_barrier(k_state))
            k_pipe.producer_commit(k_state)
            k_state.advance()
            bv = active_k[idx - Int32(1)]
            v_pipe.producer_acquire(v_state)
            cute.copy(av, srcv[None, bv], dstv[None, v_state.index], tma_bar_ptr=v_pipe.producer_get_barrier(v_state))
            v_pipe.producer_commit(v_state)
            v_state.advance()
        bv_last = active_k[nk - Int32(1)]
        v_pipe.producer_acquire(v_state)
        cute.copy(av, srcv[None, bv_last], dstv[None, v_state.index], tma_bar_ptr=v_pipe.producer_get_barrier(v_state))
        v_pipe.producer_commit(v_state)
        v_state.advance()

        if has_t1:
            q_pipe.producer_acquire(q_state)
            cute.copy(
                aq, srcq[None, active_q[bz + Int32(10)]], dstq[None, q_state.index],
                tma_bar_ptr=q_pipe.producer_get_barrier(q_state),
            )
            q_pipe.producer_commit(q_state)
            q_state.advance()

        if has_t2:
            q_pipe.producer_acquire(q_state)
            cute.copy(
                aq, srcq[None, active_q[split_q_idx]], dstq[None, q_state.index],
                tma_bar_ptr=q_pipe.producer_get_barrier(q_state),
            )
            q_pipe.producer_commit(q_state)
            q_state.advance()

        q_pipe.producer_tail(q_state)

    @cute.jit
    def _mma_img2(
        self, qk, pv, sQ, sK, sV, scores, accum, probabilities,
        q_pipe, k_pipe, v_pipe, score_pipe, p_pipe, pv_done_pipe, o_ready_pipe,
        nk, has_t1, has_t2, split_beg, split_len,
    ):
        rq = qk.make_fragment_A(sQ)
        rk = qk.make_fragment_B(sK)
        rv = pv.make_fragment_B(sV)
        q_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        k_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _KV_STAGES)
        v_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _KV_STAGES)
        sc_w = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
        p_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        pvd_w = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        or_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        n_tasks = Int32(1)
        if has_t1:
            n_tasks = Int32(2)
        if has_t2:
            n_tasks = Int32(3)

        # Invariant: before every unit (256-token pair or trailing single), its first QK(k0) is already in slot `cur`.
        cur = Int32(0)
        q_pipe.consumer_wait(q_r)
        k_pipe.consumer_wait(k_r)
        k_r.advance()
        self._gemm_qk(qk, scores[None, None, None, 0], rq[None, None, None, 0], rk[None, None, None, 0])
        score_pipe.producer_commit(sc_w)
        sc_w.advance()
        if nk == Int32(1):
            q_pipe.consumer_release(q_r)
            q_r.advance()

        for t in cutlass.range(n_tasks, unroll=1):
            k_start = split_beg if t == Int32(2) else Int32(0)
            n_blocks = split_len if t == Int32(2) else nk
            n_units = (n_blocks + Int32(1)) >> 1

            for u in cutlass.range(n_units, unroll=1):
                k0 = k_start + u * Int32(2)
                is_pair = (u * Int32(2) + Int32(1)) < n_blocks
                nxt = cur ^ Int32(1)
                is_last_u = u == (n_units - Int32(1))
                has_next_u = (not is_last_u) or ((t + Int32(1)) < n_tasks)

                next_is_new_tile = is_last_u
                next_k0 = k0 + Int32(2)
                next_releases_q = next_k0 == (k_start + n_blocks - Int32(1))
                if is_last_u:
                    next_is_split = (t + Int32(1)) == Int32(2)
                    next_k0 = split_beg if next_is_split else Int32(0)
                    next_nb = split_len if next_is_split else nk
                    next_releases_q = next_nb == Int32(1)

                if is_pair:
                    k1 = k0 + Int32(1)
                    if t == Int32(0):
                        k_pipe.consumer_wait(k_r)
                        k_r.advance()
                    self._gemm_qk(qk, scores[None, None, None, nxt], rq[None, None, None, 0], rk[None, None, None, k1])
                    score_pipe.producer_commit(sc_w)
                    sc_w.advance()
                    if is_last_u:
                        q_pipe.consumer_release(q_r)
                        q_r.advance()

                    if t == Int32(0):
                        v_pipe.consumer_wait(v_r)
                        v_r.advance()
                        v_pipe.consumer_wait(v_r)
                        v_r.advance()

                    p_pipe.consumer_wait(p_r)
                    p_r.advance()
                    if t > Int32(0) or u > Int32(0):
                        o_ready_pipe.consumer_wait(or_r)
                        or_r.advance()
                    self._gemm_pv(pv, accum, probabilities[None, None, None, nxt], rv[None, None, None, k1], u > Int32(0))

                    if has_next_u:
                        if next_is_new_tile:
                            q_pipe.consumer_wait(q_r)
                        elif t == Int32(0):
                            k_pipe.consumer_wait(k_r)
                            k_r.advance()
                        self._gemm_qk(
                            qk, scores[None, None, None, nxt], rq[None, None, None, 0], rk[None, None, None, next_k0]
                        )
                        score_pipe.producer_commit(sc_w)
                        sc_w.advance()
                        if next_releases_q:
                            q_pipe.consumer_release(q_r)
                            q_r.advance()

                    p_pipe.consumer_wait(p_r)
                    p_r.advance()
                    self._gemm_pv(pv, accum, probabilities[None, None, None, cur], rv[None, None, None, k0], True)
                    pv_done_pipe.producer_commit(pvd_w)
                    pvd_w.advance()
                else:
                    if has_next_u:
                        q_pipe.consumer_wait(q_r)
                        self._gemm_qk(
                            qk, scores[None, None, None, nxt], rq[None, None, None, 0], rk[None, None, None, next_k0]
                        )
                        score_pipe.producer_commit(sc_w)
                        sc_w.advance()
                        if next_releases_q:
                            q_pipe.consumer_release(q_r)
                            q_r.advance()

                    if t == Int32(0):
                        v_pipe.consumer_wait(v_r)
                        v_r.advance()
                    p_pipe.consumer_wait(p_r)
                    p_r.advance()
                    if t > Int32(0) or u > Int32(0):
                        o_ready_pipe.consumer_wait(or_r)
                        or_r.advance()
                    self._gemm_pv(pv, accum, probabilities[None, None, None, cur], rv[None, None, None, k0], u > Int32(0))
                    pv_done_pipe.producer_commit(pvd_w)
                    pvd_w.advance()

                cur = nxt

    @cute.jit
    def _softmax_img2(
        self, qk_thr, scores, pad_bits, active_q, active_k, score_scale_log2, stats,
        score_pipe, p_pipe, bx, bz, nk, has_t1, has_t2, split_q_idx, split_beg, split_len,
    ):
        tid = cute.arch.thread_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bar_ready = WarpGroupBarrier(barrier_id=3 + warp, num_threads=64)
        bar_empty = WarpGroupBarrier(barrier_id=7 + warp, num_threads=64)
        load0, load1, store0, store1, tS0, tS1, tP0, tP1, val_shape, p_shape = self._setup_softmax_tmem(
            qk_thr, scores, tid,
        )

        scale = score_scale_log2[0]
        sc_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        p_w = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)

        n_tasks = Int32(1)
        if has_t1:
            n_tasks = Int32(2)
        if has_t2:
            n_tasks = Int32(3)

        cur = Int32(0)
        for t in cutlass.range(n_tasks, unroll=1):
            q_tile = active_q[bz]
            k_start = Int32(0)
            n_blocks = nk
            if t == Int32(1):
                q_tile = active_q[bz + Int32(10)]
            elif t == Int32(2):
                q_tile = active_q[split_q_idx]
                k_start = split_beg
                n_blocks = split_len

            grow = q_tile * Int32(256) + bx * Int32(128) + tid
            tok = grow >> 3
            validq = cutlass.Boolean(False)
            if grow < self.total_q_rows:
                validq = ((pad_bits[tok >> 5] >> (tok & 31)) & Uint32(1)) != Uint32(0)
            warp_all_validq = cute.arch.vote_ballot_sync(validq) == Uint32(0xFFFFFFFF)
            warp_none_validq = cute.arch.vote_ballot_sync(validq) == Uint32(0)

            n_units = (n_blocks + Int32(1)) >> 1
            rmax = Float32(-1.0e30)
            rsum = Float32(0.0)

            for u in cutlass.range(n_units, unroll=1):
                k0 = k_start + u * Int32(2)
                is_pair = (u * Int32(2) + Int32(1)) < n_blocks
                nxt = cur ^ Int32(1)

                if warp_none_validq:
                    score_pipe.consumer_wait(sc_r)
                    sc_r.advance()
                    if is_pair:
                        score_pipe.consumer_wait(sc_r)
                        sc_r.advance()
                    if u > Int32(0):
                        stats[tid] = Float32(1.0)
                        bar_ready.arrive()
                    packed = cute.make_rmem_tensor(p_shape, Float32)
                    for j in cutlass.range_constexpr(32):
                        packed[j] = Float32(0.0)
                    if is_pair:
                        if nxt == Int32(1):
                            cute.copy(store1, packed, tP1)
                        else:
                            cute.copy(store0, packed, tP0)
                        cute.arch.fence_view_async_tmem_store()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            p_pipe.producer_commit(p_w)
                        p_w.advance()
                    if cur == Int32(1):
                        cute.copy(store1, packed, tP1)
                    else:
                        cute.copy(store0, packed, tP0)
                    cute.arch.fence_view_async_tmem_store()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_pipe.producer_commit(p_w)
                    p_w.advance()
                    if u > Int32(0):
                        bar_empty.arrive_and_wait()
                else:
                    # Single rolled loop for exact BN=256 pair max (step 0: pre-max cur, step 1: max+exp2 nxt, step 2: exp2 cur).
                    n_steps = Int32(3) if is_pair else Int32(1)
                    alpha = Float32(1.0)
                    unit_sum = Float32(0.0)
                    m_cur = rmax

                    for step_i in cutlass.range(n_steps, unroll=1):
                        step_id = step_i if is_pair else Int32(1)
                        is_step1 = step_id == Int32(1)
                        use_nxt = is_pair and is_step1
                        slot = nxt if use_nxt else cur
                        b_cur = active_k[k0 + Int32(1)] if use_nxt else active_k[k0]

                        if step_id != Int32(2):
                            score_pipe.consumer_wait(sc_r)
                            sc_r.advance()

                        values = cute.make_rmem_tensor(val_shape, Float32)
                        if slot == Int32(1):
                            cute.copy(load1, tS1, values)
                        else:
                            cute.copy(load0, tS0, values)
                        cute.arch.fence_view_async_tmem_load()

                        km0 = pad_bits[b_cur * 4 + 0]
                        km1 = pad_bits[b_cur * 4 + 1]
                        km2 = pad_bits[b_cur * 4 + 2]
                        km3 = pad_bits[b_cur * 4 + 3]
                        all_k_valid = (km0 & km1 & km2 & km3) == Uint32(0xFFFFFFFF)

                        if warp_all_validq and all_k_valid:
                            if step_id != Int32(2):
                                m_cur = self._softmax_fmax128(values, m_cur)
                        else:
                            em0 = km0 if validq else Uint32(0)
                            em1 = km1 if validq else Uint32(0)
                            em2 = km2 if validq else Uint32(0)
                            em3 = km3 if validq else Uint32(0)
                            max0 = m_cur
                            max1 = Float32(-Float32.inf)
                            max2 = Float32(-Float32.inf)
                            max3 = Float32(-Float32.inf)
                            for c in cutlass.range_constexpr(32):
                                v0 = _mask_neg_inf(values[c], em0, c)
                                v1 = _mask_neg_inf(values[32 + c], em1, c)
                                v2 = _mask_neg_inf(values[64 + c], em2, c)
                                v3 = _mask_neg_inf(values[96 + c], em3, c)
                                values[c] = v0
                                values[32 + c] = v1
                                values[64 + c] = v2
                                values[96 + c] = v3
                                max0 = _fmax(max0, v0)
                                max1 = _fmax(max1, v1)
                                max2 = _fmax(max2, v2)
                                max3 = _fmax(max3, v3)
                            if step_id != Int32(2):
                                m_cur = _fmax(_fmax(max0, max1), max2, max3)

                        if step_id != Int32(0):
                            if is_step1:
                                if u > Int32(0):
                                    alpha = _exp2_ftz((rmax - m_cur) * scale)
                                    stats[tid] = alpha
                                    bar_ready.arrive()
                                rmax = m_cur

                            step_sum = self._softmax_exp2_store_p(
                                values, rmax, scale, slot, p_shape, store0, store1, tP0, tP1,
                            )
                            with cute.arch.elect_one():
                                p_pipe.producer_commit(p_w)
                            p_w.advance()
                            unit_sum = unit_sum + step_sum

                    if u == Int32(0):
                        rsum = unit_sum
                    else:
                        rsum = rsum * alpha + unit_sum
                        bar_empty.arrive_and_wait()

                cur = nxt

            if t == Int32(2):
                stats[tid] = rmax * scale
                bar_ready.arrive()
                bar_empty.arrive_and_wait()
            stats[tid] = rsum
            bar_ready.arrive()
            bar_empty.arrive_and_wait()

    @cute.jit
    def _correct_img2(
        self, pv_thr, accum, stats, out, context_gain, active_q, partial_ms, partial_o_ptr,
        pv_done_pipe, o_ready_pipe, bx, bz, nk, has_t1, has_split_tile, has_t2, split_q_idx,
    ):
        tid = cute.arch.thread_idx()[0] - 128
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - 4
        lane = tid & 31
        bar_ready = WarpGroupBarrier(barrier_id=3 + warp, num_threads=64)
        bar_empty = WarpGroupBarrier(barrier_id=7 + warp, num_threads=64)

        pvd_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        or_w = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        ld_rs, st_rs, tO_t2r_base, tO_r2t_base, rs_shape, ld_ep, tO_ep_base, ep_shape = self._setup_correct_tmem(
            pv_thr, accum, tid,
        )

        gain = context_gain[0] * Float32(256.0)
        dst_u64 = cute.recast_tensor(out, Uint64)

        n_units = (nk + Int32(1)) >> 1
        n_full = Int32(2) if has_t1 else Int32(1)
        for t in cutlass.range(n_full, unroll=1):
            q_tile = active_q[bz] if t == Int32(0) else active_q[bz + Int32(10)]
            release_after = has_t1 if t == Int32(0) else has_t2

            for u in cutlass.range(1, n_units, unroll=1):
                bar_ready.arrive_and_wait()
                alpha = stats[tid]
                bar_empty.arrive()
                pv_done_pipe.consumer_wait(pvd_r)
                pvd_r.advance()
                self._correct_rescale(alpha, ld_rs, st_rs, tO_t2r_base, tO_r2t_base, rs_shape)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    o_ready_pipe.producer_commit(or_w)
                or_w.advance()

            bar_ready.arrive_and_wait()
            rsum = stats[tid]
            bar_empty.arrive()
            denom = rsum if rsum > Float32(0.0) else Float32(1.0)
            row_gain = (Float32(1.0) / denom) * gain

            pv_done_pipe.consumer_wait(pvd_r)
            pvd_r.advance()

            or_w = self._correct_store_fp8_tile(
                q_tile, bx, warp, lane, row_gain, ld_ep, tO_ep_base, ep_shape, dst_u64,
                release_after, o_ready_pipe, or_w,
            )

        # Stream-KV split chunk (split_len in {1, 2} -> always 1 Paired-256 unit -> zero intermediate rescale).
        if has_t2:
            bar_ready.arrive_and_wait()
            rmax_sc = stats[tid]
            bar_empty.arrive()
            bar_ready.arrive_and_wait()
            rsum = stats[tid]
            bar_empty.arrive()

            pv_done_pipe.consumer_wait(pvd_r)
            pvd_r.advance()

            split_tile = active_q[split_q_idx]
            row_in_tile = bx * Int32(128) + tid
            grow0 = split_tile * Int32(256) + row_in_tile
            if grow0 < self.total_q_rows:
                partial_ms[bz, row_in_tile, 0] = rmax_sc
                partial_ms[bz, row_in_tile, 1] = rsum

            self._correct_store_partial_o(
                split_tile, bx, bz, warp, lane, ld_ep, tO_ep_base, ep_shape, partial_o_ptr,
            )
        elif has_split_tile:
            split_tile = active_q[split_q_idx]
            row_in_tile = bx * Int32(128) + tid
            grow0 = split_tile * Int32(256) + row_in_tile
            if grow0 < self.total_q_rows:
                partial_ms[bz, row_in_tile, 0] = Float32(-1.0e30)
                partial_ms[bz, row_in_tile, 1] = Float32(0.0)

    # -----------------------------------------------------------------------
    # img3 Specialization (hybrid resident / 6-stage ring, image fairness, tile-30 4-way split)
    # -----------------------------------------------------------------------

    @cute.jit
    def _load_img3(
        self, qk_thr, pv_thr, q, k, v, sQ, sK, sV, aq, ak, av,
        q_pipe, k_pipe, v_pipe, active_q, active_k, bz, nk,
        n_full_c, has_t2, split_q_idx, split_beg, split_len,
    ):
        dstq, srcq, dstk, srck, dstv, srcv = self._partition_qkv_tma(
            qk_thr, pv_thr, q, k, v, sQ, sK, sV, aq, ak, av,
        )
        q_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        k_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _KV_STAGES)
        v_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _KV_STAGES)

        kv_resident = nk <= Int32(_KV_STAGES)
        n_tasks = n_full_c + (Int32(1) if has_t2 else Int32(0))

        for t in cutlass.range(n_tasks, unroll=1):
            is_split = has_t2 and (t == n_full_c)
            q_tile = active_q[split_q_idx] if is_split else active_q[bz + t * Int32(10)]
            q_pipe.producer_acquire(q_state)
            cute.copy(
                aq, srcq[None, q_tile], dstq[None, q_state.index], tma_bar_ptr=q_pipe.producer_get_barrier(q_state)
            )
            q_pipe.producer_commit(q_state)
            q_state.advance()

            if (not kv_resident) or (t == Int32(0)):
                k_start = split_beg if is_split else Int32(0)
                n_blocks = split_len if is_split else nk
                b0 = active_k[k_start]
                k_pipe.producer_acquire(k_state)
                cute.copy(
                    ak, srck[None, b0], dstk[None, k_state.index], tma_bar_ptr=k_pipe.producer_get_barrier(k_state)
                )
                k_pipe.producer_commit(k_state)
                k_state.advance()
                for idx in cutlass.range(1, n_blocks, unroll=1):
                    bk = active_k[k_start + idx]
                    k_pipe.producer_acquire(k_state)
                    cute.copy(
                        ak, srck[None, bk], dstk[None, k_state.index], tma_bar_ptr=k_pipe.producer_get_barrier(k_state)
                    )
                    k_pipe.producer_commit(k_state)
                    k_state.advance()
                    bv = active_k[k_start + idx - Int32(1)]
                    v_pipe.producer_acquire(v_state)
                    cute.copy(
                        av, srcv[None, bv], dstv[None, v_state.index], tma_bar_ptr=v_pipe.producer_get_barrier(v_state)
                    )
                    v_pipe.producer_commit(v_state)
                    v_state.advance()
                bv_last = active_k[k_start + n_blocks - Int32(1)]
                v_pipe.producer_acquire(v_state)
                cute.copy(
                    av, srcv[None, bv_last], dstv[None, v_state.index], tma_bar_ptr=v_pipe.producer_get_barrier(v_state)
                )
                v_pipe.producer_commit(v_state)
                v_state.advance()

        q_pipe.producer_tail(q_state)
        if not kv_resident:
            k_pipe.producer_tail(k_state)
            v_pipe.producer_tail(v_state)

    @cute.jit
    def _mma_img3(
        self, qk, pv, sQ, sK, sV, scores, accum, probabilities,
        q_pipe, k_pipe, v_pipe, score_pipe, p_pipe, pv_done_pipe, o_ready_pipe,
        nk, n_full_c, has_t2, split_beg, split_len,
    ):
        rq = qk.make_fragment_A(sQ)
        rk = qk.make_fragment_B(sK)
        rv = pv.make_fragment_B(sV)
        q_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        k_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _KV_STAGES)
        v_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _KV_STAGES)
        v_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _KV_STAGES)
        sc_w = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
        p_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        pvd_w = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        or_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        kv_resident = nk <= Int32(_KV_STAGES)
        n_tasks = n_full_c + (Int32(1) if has_t2 else Int32(0))

        # Invariant: before every unit (256-token pair or trailing single), its first QK(k0) is already in slot `cur`.
        cur = Int32(0)
        q_pipe.consumer_wait(q_r)
        k_pipe.consumer_wait(k_r)
        self._gemm_qk(qk, scores[None, None, None, 0], rq[None, None, None, 0], rk[None, None, None, 0])
        if not kv_resident:
            k_pipe.consumer_release(k_r)
        k_r.advance()
        score_pipe.producer_commit(sc_w)
        sc_w.advance()

        for t in cutlass.range(n_tasks, unroll=1):
            is_split = has_t2 and (t == n_full_c)
            k_start = split_beg if is_split else Int32(0)
            n_blocks = split_len if is_split else nk
            n_units = (n_blocks + Int32(1)) >> 1
            need_kv_t = (not kv_resident) or (t == Int32(0))

            for u in cutlass.range(n_units, unroll=1):
                k0 = k_start + u * Int32(2)
                is_pair = (u * Int32(2) + Int32(1)) < n_blocks
                nxt = cur ^ Int32(1)
                is_last_u = u == (n_units - Int32(1))
                has_next_u = (not is_last_u) or ((t + Int32(1)) < n_tasks)

                next_is_new_tile = is_last_u
                next_k0 = k0 + Int32(2)
                next_releases_q = next_k0 == (k_start + n_blocks - Int32(1))
                if is_last_u:
                    next_is_split = has_t2 and ((t + Int32(1)) == n_full_c)
                    next_k0 = split_beg if next_is_split else Int32(0)
                    next_nb = split_len if next_is_split else nk
                    next_releases_q = next_nb == Int32(1)

                if is_pair:
                    k1 = k0 + Int32(1)
                    k1_slot = k1
                    if need_kv_t:
                        k_pipe.consumer_wait(k_r)
                        k1_slot = k_r.index
                    self._gemm_qk(
                        qk, scores[None, None, None, nxt], rq[None, None, None, 0], rk[None, None, None, k1_slot]
                    )
                    if not kv_resident:
                        k_pipe.consumer_release(k_r)
                    if need_kv_t:
                        k_r.advance()
                    score_pipe.producer_commit(sc_w)
                    sc_w.advance()
                    if is_last_u:
                        q_pipe.consumer_release(q_r)
                        q_r.advance()

                    v0_slot = k0
                    v1_slot = k1
                    if need_kv_t:
                        v_pipe.consumer_wait(v_r)
                        v0_slot = v_r.index
                        v_r.advance()
                        v_pipe.consumer_wait(v_r)
                        v1_slot = v_r.index
                        v_r.advance()

                    p_pipe.consumer_wait(p_r)
                    p_r.advance()
                    if t > Int32(0) or u > Int32(0):
                        o_ready_pipe.consumer_wait(or_r)
                        or_r.advance()
                    self._gemm_pv(
                        pv, accum, probabilities[None, None, None, nxt], rv[None, None, None, v1_slot], u > Int32(0)
                    )

                    if has_next_u:
                        if next_is_new_tile:
                            q_pipe.consumer_wait(q_r)
                        need_k_next = (not kv_resident) or ((t == Int32(0)) and (not next_is_new_tile))
                        nk_slot = next_k0
                        if need_k_next:
                            k_pipe.consumer_wait(k_r)
                            nk_slot = k_r.index
                        self._gemm_qk(
                            qk, scores[None, None, None, nxt], rq[None, None, None, 0], rk[None, None, None, nk_slot]
                        )
                        if not kv_resident:
                            k_pipe.consumer_release(k_r)
                        if need_k_next:
                            k_r.advance()
                        score_pipe.producer_commit(sc_w)
                        sc_w.advance()
                        if next_releases_q:
                            q_pipe.consumer_release(q_r)
                            q_r.advance()

                    p_pipe.consumer_wait(p_r)
                    p_r.advance()
                    self._gemm_pv(pv, accum, probabilities[None, None, None, cur], rv[None, None, None, v0_slot], True)
                    if not kv_resident:
                        v_pipe.consumer_release(v_rel)
                        v_rel.advance()
                        v_pipe.consumer_release(v_rel)
                        v_rel.advance()
                    pv_done_pipe.producer_commit(pvd_w)
                    pvd_w.advance()
                else:
                    if has_next_u:
                        q_pipe.consumer_wait(q_r)
                        nk_slot = next_k0
                        if not kv_resident:
                            k_pipe.consumer_wait(k_r)
                            nk_slot = k_r.index
                        self._gemm_qk(
                            qk, scores[None, None, None, nxt], rq[None, None, None, 0], rk[None, None, None, nk_slot]
                        )
                        if not kv_resident:
                            k_pipe.consumer_release(k_r)
                            k_r.advance()
                        score_pipe.producer_commit(sc_w)
                        sc_w.advance()
                        if next_releases_q:
                            q_pipe.consumer_release(q_r)
                            q_r.advance()

                    v0_slot = k0
                    if need_kv_t:
                        v_pipe.consumer_wait(v_r)
                        v0_slot = v_r.index
                        v_r.advance()
                    p_pipe.consumer_wait(p_r)
                    p_r.advance()
                    if t > Int32(0) or u > Int32(0):
                        o_ready_pipe.consumer_wait(or_r)
                        or_r.advance()
                    self._gemm_pv(
                        pv, accum, probabilities[None, None, None, cur], rv[None, None, None, v0_slot], u > Int32(0)
                    )
                    if not kv_resident:
                        v_pipe.consumer_release(v_rel)
                        v_rel.advance()
                    pv_done_pipe.producer_commit(pvd_w)
                    pvd_w.advance()

                cur = nxt

    @cute.jit
    def _softmax_img3(
        self, qk_thr, scores, pad_bits, active_q, active_k, score_scale_log2, stats,
        score_pipe, p_pipe, bx, bz, nk, n_full_c, has_t2, split_q_idx, split_beg, split_len,
    ):
        tid = cute.arch.thread_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bar_ready = WarpGroupBarrier(barrier_id=3 + warp, num_threads=64)
        bar_empty = WarpGroupBarrier(barrier_id=7 + warp, num_threads=64)
        load0, load1, store0, store1, tS0, tS1, tP0, tP1, val_shape, p_shape = self._setup_softmax_tmem(
            qk_thr, scores, tid,
        )

        scale = score_scale_log2[0]
        sc_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        p_w = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)

        n_tasks = n_full_c + (Int32(1) if has_t2 else Int32(0))
        cur = Int32(0)

        for t in cutlass.range(n_tasks, unroll=1):
            is_split = has_t2 and (t == n_full_c)
            q_tile = active_q[split_q_idx] if is_split else active_q[bz + t * Int32(10)]
            k_start = split_beg if is_split else Int32(0)
            n_blocks = split_len if is_split else nk

            grow = q_tile * Int32(256) + bx * Int32(128) + tid
            tok = grow >> 3
            validq = cutlass.Boolean(False)
            if grow < self.total_q_rows:
                validq = ((pad_bits[tok >> 5] >> (tok & 31)) & Uint32(1)) != Uint32(0)
            warp_all_validq = cute.arch.vote_ballot_sync(validq) == Uint32(0xFFFFFFFF)

            n_units = (n_blocks + Int32(1)) >> 1
            rmax = Float32(-1.0e30)
            rsum = Float32(0.0)

            for u in cutlass.range(n_units, unroll=1):
                k0 = k_start + u * Int32(2)
                is_pair = (u * Int32(2) + Int32(1)) < n_blocks
                nxt = cur ^ Int32(1)

                n_steps = Int32(3) if is_pair else Int32(1)
                alpha = Float32(1.0)
                unit_sum = Float32(0.0)
                m_cur = rmax

                for step_i in cutlass.range(n_steps, unroll=1):
                    step_id = step_i if is_pair else Int32(1)
                    is_step1 = step_id == Int32(1)
                    use_nxt = is_pair and is_step1
                    slot = nxt if use_nxt else cur
                    b_cur = active_k[k0 + Int32(1)] if use_nxt else active_k[k0]

                    if step_id != Int32(2):
                        score_pipe.consumer_wait(sc_r)
                        sc_r.advance()

                    values = cute.make_rmem_tensor(val_shape, Float32)
                    if slot == Int32(1):
                        cute.copy(load1, tS1, values)
                    else:
                        cute.copy(load0, tS0, values)
                    cute.arch.fence_view_async_tmem_load()

                    km0 = pad_bits[b_cur * 4 + 0]
                    km1 = pad_bits[b_cur * 4 + 1]
                    km2 = pad_bits[b_cur * 4 + 2]
                    km3 = pad_bits[b_cur * 4 + 3]
                    all_k_valid = (km0 & km1 & km2 & km3) == Uint32(0xFFFFFFFF)

                    if not (warp_all_validq and all_k_valid):
                        em0 = km0 if validq else Uint32(0)
                        em1 = km1 if validq else Uint32(0)
                        em2 = km2 if validq else Uint32(0)
                        em3 = km3 if validq else Uint32(0)
                        for c in cutlass.range_constexpr(32):
                            values[c] = _mask_neg_inf(values[c], em0, c)
                            values[32 + c] = _mask_neg_inf(values[32 + c], em1, c)
                            values[64 + c] = _mask_neg_inf(values[64 + c], em2, c)
                            values[96 + c] = _mask_neg_inf(values[96 + c], em3, c)

                    if step_id != Int32(2):
                        m_cur = self._softmax_fmax128(values, m_cur)

                    if step_id != Int32(0):
                        if is_step1:
                            if u > Int32(0):
                                alpha = _exp2_ftz((rmax - m_cur) * scale)
                                stats[tid] = alpha
                                bar_ready.arrive()
                            rmax = m_cur

                        step_sum = self._softmax_exp2_store_p(
                            values, rmax, scale, slot, p_shape, store0, store1, tP0, tP1,
                        )
                        with cute.arch.elect_one():
                            p_pipe.producer_commit(p_w)
                        p_w.advance()
                        unit_sum = unit_sum + step_sum

                if u == Int32(0):
                    rsum = unit_sum
                else:
                    rsum = rsum * alpha + unit_sum
                    bar_empty.arrive_and_wait()

                cur = nxt

            if is_split:
                stats[tid] = rmax * scale
                bar_ready.arrive()
                bar_empty.arrive_and_wait()
            stats[tid] = rsum
            bar_ready.arrive()
            bar_empty.arrive_and_wait()

    @cute.jit
    def _correct_img3(
        self, pv_thr, accum, stats, out, context_gain, active_q, partial_ms, partial_o_ptr,
        pv_done_pipe, o_ready_pipe, bx, bz, nk, n_full_c, has_t2, split_q_idx, split_len,
    ):
        tid = cute.arch.thread_idx()[0] - 128
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - 4
        lane = tid & 31
        bar_ready = WarpGroupBarrier(barrier_id=3 + warp, num_threads=64)
        bar_empty = WarpGroupBarrier(barrier_id=7 + warp, num_threads=64)

        pvd_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        or_w = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        ld_rs, st_rs, tO_t2r_base, tO_r2t_base, rs_shape, ld_ep, tO_ep_base, ep_shape = self._setup_correct_tmem(
            pv_thr, accum, tid,
        )

        gain = context_gain[0] * Float32(256.0)
        dst_u64 = cute.recast_tensor(out, Uint64)

        n_tasks = n_full_c + (Int32(1) if has_t2 else Int32(0))
        for t in cutlass.range(n_tasks, unroll=1):
            is_split = has_t2 and (t == n_full_c)
            n_blocks = split_len if is_split else nk
            n_units = (n_blocks + Int32(1)) >> 1
            release_after = (t + Int32(1)) < n_tasks

            for u in cutlass.range(1, n_units, unroll=1):
                bar_ready.arrive_and_wait()
                alpha = stats[tid]
                bar_empty.arrive()
                pv_done_pipe.consumer_wait(pvd_r)
                pvd_r.advance()
                self._correct_rescale(alpha, ld_rs, st_rs, tO_t2r_base, tO_r2t_base, rs_shape)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    o_ready_pipe.producer_commit(or_w)
                or_w.advance()

            if not is_split:
                q_tile = active_q[bz + t * Int32(10)]
                bar_ready.arrive_and_wait()
                rsum = stats[tid]
                bar_empty.arrive()
                denom = rsum if rsum > Float32(0.0) else Float32(1.0)
                row_gain = (Float32(1.0) / denom) * gain

                pv_done_pipe.consumer_wait(pvd_r)
                pvd_r.advance()

                or_w = self._correct_store_fp8_tile(
                    q_tile, bx, warp, lane, row_gain, ld_ep, tO_ep_base, ep_shape, dst_u64,
                    release_after, o_ready_pipe, or_w,
                )
            else:
                bar_ready.arrive_and_wait()
                rmax_sc = stats[tid]
                bar_empty.arrive()
                bar_ready.arrive_and_wait()
                rsum = stats[tid]
                bar_empty.arrive()

                pv_done_pipe.consumer_wait(pvd_r)
                pvd_r.advance()

                split_tile = active_q[split_q_idx]
                row_in_tile = bx * Int32(128) + tid
                grow0 = split_tile * Int32(256) + row_in_tile
                if grow0 < self.total_q_rows:
                    partial_ms[bz, row_in_tile, 0] = rmax_sc
                    partial_ms[bz, row_in_tile, 1] = rsum

                self._correct_store_partial_o(
                    split_tile, bx, bz, warp, lane, ld_ep, tO_ep_base, ep_shape, partial_o_ptr,
                )


@triton.jit
def _exp2_ftz_tl(x):
    return tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _discard_l2_128b_tl(addr):
    return tl.inline_asm_elementwise(
        "discard.global.L2 [$1], 128; mov.u32 $0, 0;",
        constraints="=r,l,~{memory}",
        args=[addr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _merge_streamkv_kernel(
    PartialO,
    PartialMS,
    ContextGain,
    Out,
    MergeMeta,
    ROWS: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    PDL: tl.constexpr,
    TOTAL_Q_ROWS: tl.constexpr,
    IS_IMG3: tl.constexpr,
):
    """1-wave persistent Stream-KV merge with L2 discard; exits immediately when n_split == 0."""
    if PDL:
        gdc_launch_dependents()
        gdc_wait()

    n_split = tl.load(MergeMeta)
    if n_split == 0:
        return

    pid0 = tl.program_id(0)
    TILES_PER_256: tl.constexpr = 256 // ROWS
    MAX_TASKS: tl.constexpr = TILES_PER_256 if IS_IMG3 else (576 // ROWS)
    LINES: tl.constexpr = ROWS * 8
    c = tl.arange(0, 256)
    gain = tl.load(ContextGain) * 256.0
    o_stride = 256 * 256
    slot_bytes = 256 * 1024

    for task_id in range(pid0, MAX_TASKS, NUM_CTAS):
        if IS_IMG3:
            group = 0
            slot_beg = 0
            is_4 = True
            row_base = task_id * ROWS
        else:
            if task_id < TILES_PER_256:
                group = 0
                slot_beg = 0
                is_4 = False
                row_base = task_id * ROWS
            elif task_id < 2 * TILES_PER_256:
                group = 1
                slot_beg = 3
                is_4 = False
                row_base = (task_id - TILES_PER_256) * ROWS
            else:
                group = 2
                slot_beg = 6
                is_4 = True
                row_base = (task_id - 2 * TILES_PER_256) * ROWS

        if IS_IMG3 or (group < n_split):
            tile_id = tl.load(MergeMeta + 1 + group)
            r = row_base + tl.arange(0, ROWS)
            grow = tile_id * 256 + r
            valid_r = grow < TOTAL_Q_ROWS
            if tl.sum(valid_r.to(tl.int32)) > 0:
                ms_off0 = ((slot_beg + 0) * 256 + r) * 2
                ms_off1 = ((slot_beg + 1) * 256 + r) * 2
                ms_off2 = ((slot_beg + 2) * 256 + r) * 2
                m0 = tl.load(PartialMS + ms_off0, mask=valid_r, other=-1.0e30)
                s0 = tl.load(PartialMS + ms_off0 + 1, mask=valid_r, other=0.0)
                m1 = tl.load(PartialMS + ms_off1, mask=valid_r, other=-1.0e30)
                s1 = tl.load(PartialMS + ms_off1 + 1, mask=valid_r, other=0.0)
                m2 = tl.load(PartialMS + ms_off2, mask=valid_r, other=-1.0e30)
                s2 = tl.load(PartialMS + ms_off2 + 1, mask=valid_r, other=0.0)

                m_max = tl.full((ROWS,), -1.0e30, tl.float32)
                m_max = tl.where(s0 > 0.0, tl.maximum(m_max, m0), m_max)
                m_max = tl.where(s1 > 0.0, tl.maximum(m_max, m1), m_max)
                m_max = tl.where(s2 > 0.0, tl.maximum(m_max, m2), m_max)

                if is_4:
                    ms_off3 = ((slot_beg + 3) * 256 + r) * 2
                    m3 = tl.load(PartialMS + ms_off3, mask=valid_r, other=-1.0e30)
                    s3 = tl.load(PartialMS + ms_off3 + 1, mask=valid_r, other=0.0)
                    m_max = tl.where(s3 > 0.0, tl.maximum(m_max, m3), m_max)
                else:
                    m3 = tl.full((ROWS,), -1.0e30, tl.float32)
                    s3 = tl.full((ROWS,), 0.0, tl.float32)

                f0 = tl.where(s0 > 0.0, _exp2_ftz_tl(m0 - m_max), 0.0)
                f1 = tl.where(s1 > 0.0, _exp2_ftz_tl(m1 - m_max), 0.0)
                f2 = tl.where(s2 > 0.0, _exp2_ftz_tl(m2 - m_max), 0.0)
                f3 = tl.where(s3 > 0.0, _exp2_ftz_tl(m3 - m_max), 0.0)

                denom = f0 * s0 + f1 * s1 + f2 * s2 + f3 * s3
                denom = tl.where(denom > 0.0, denom, 1.0)
                row_gain = (1.0 / denom) * gain

                o_base = (slot_beg * 256 + r[:, None]) * 256 + c[None, :]
                acc = (
                    f0[:, None] * tl.load(PartialO + o_base, mask=(valid_r & (s0 > 0.0))[:, None], other=0.0)
                    + f1[:, None]
                    * tl.load(PartialO + o_base + o_stride, mask=(valid_r & (s1 > 0.0))[:, None], other=0.0)
                    + f2[:, None]
                    * tl.load(PartialO + o_base + 2 * o_stride, mask=(valid_r & (s2 > 0.0))[:, None], other=0.0)
                )
                if is_4:
                    acc = acc + f3[:, None] * tl.load(
                        PartialO + o_base + 3 * o_stride, mask=(valid_r & (s3 > 0.0))[:, None], other=0.0
                    )

                out_val = (acc * row_gain[:, None]).to(tl.float8e4nv)
                tl.store(Out + grow[:, None] * 256 + c[None, :], out_val, mask=valid_r[:, None])

                # Synchronize warps before invalidating dirty PartialO lines in L2.
                tl.debug_barrier()
                ln = tl.arange(0, LINES).to(tl.int64)
                base_ptr = PartialO.to(tl.int64) + (slot_beg * 256 + row_base).to(tl.int64) * 1024
                _discard_l2_128b_tl(base_ptr + ln * 128)
                _discard_l2_128b_tl(base_ptr + slot_bytes + ln * 128)
                _discard_l2_128b_tl(base_ptr + 2 * slot_bytes + ln * 128)
                if is_4:
                    _discard_l2_128b_tl(base_ptr + 3 * slot_bytes + ln * 128)


_plans = {}


def _split_slots(seq_len: int) -> int:
    return _IMG3_SPLIT_SLOTS if seq_len == IMG3_SEQ_LEN else _NUM_CLUSTERS


def _get_plan(seq_len: int, device, pdl: bool):
    key = (seq_len, device, pdl)
    if key not in _plans:
        total_q_rows = seq_len * NUM_Q_HEADS
        slots = _split_slots(seq_len)
        args = [
            cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (total_q_rows, HEAD_DIM), stride=(HEAD_DIM, 1), assumed_align=16
            ),
            cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (seq_len, HEAD_DIM), stride=(HEAD_DIM, 1), assumed_align=16
            ),
            cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (seq_len, HEAD_DIM), stride=(HEAD_DIM, 1), assumed_align=16
            ),
            cute.runtime.make_fake_tensor(cutlass.Uint8, (seq_len,), stride=(1,), assumed_align=1),
            cute.runtime.make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (total_q_rows, HEAD_DIM), stride=(HEAD_DIM, 1), assumed_align=16
            ),
            cute.runtime.make_fake_tensor(Float32, (slots, 256, 2), stride=(512, 2, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(Int32, (4,), stride=(1,), assumed_align=16),
            Int64(0),
        ]
        _plans[key] = cute.compile(
            PrefillAttnKernel(seq_len, pdl=pdl),
            *args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return _plans[key]


def make_attention_descriptors(q, k, v):
    """Bind attention operands and Stream-KV scratch buffers for this workspace."""
    seq_len = k.shape[0]
    assert seq_len in SUPPORTED_SEQ_LENS
    device = q.device
    total_q_rows = seq_len * NUM_Q_HEADS
    slots = _split_slots(seq_len)
    q_2d = q.view(total_q_rows, HEAD_DIM)
    partial_o = torch.empty((slots, 256, HEAD_DIM), device=device, dtype=torch.float32)
    partial_ms = torch.empty((slots, 256, 2), device=device, dtype=torch.float32)
    merge_meta = torch.empty((4,), device=device, dtype=torch.int32)
    assert partial_o.data_ptr() % 128 == 0
    return (q_2d, k, v, partial_o, partial_ms, merge_meta)


def prefix_attention(
    q, k, v, partial_o, partial_ms, merge_meta, pad, *, score_scale_log2, context_gain, out, pdl=True
):
    """Attend to valid prefix tokens with log2 score scaling and write FP8 context."""
    seq_len = k.shape[0]
    total_q_rows = seq_len * NUM_Q_HEADS
    pad_u8 = pad.reshape(-1).contiguous().view(torch.uint8)
    out_2d = out.view(total_q_rows, HEAD_DIM)
    plan = _get_plan(seq_len, q.device, pdl)
    plan(
        q,
        k,
        v,
        pad_u8,
        score_scale_log2.reshape(1),
        context_gain.reshape(1),
        out_2d,
        partial_ms,
        merge_meta,
        partial_o.data_ptr(),
    )
    _merge_streamkv_kernel[(_MERGE_CTAS,)](
        partial_o,
        partial_ms,
        context_gain,
        out_2d,
        merge_meta,
        _MERGE_ROWS,
        _MERGE_CTAS,
        pdl,
        total_q_rows,
        seq_len == IMG3_SEQ_LEN,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=pdl,
    )

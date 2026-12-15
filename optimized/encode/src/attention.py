# Modifications Copyright (c) 2026 JL Zhan.
# Fixed-shape mainloop and numerical helpers adapted from FlashAttention eed1971f.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Shared per-image S-major D=80 BF16 attention with FP8 context for encode."""

import math
from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm, nvvm
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils.blackwell_helpers as blackwell

from optimized.encode.src.constants import HEAD_DIM, NUM_HEADS, TOKENS_PER_IMAGE
from optimized.encode.src.cute_utils import WarpGroupBarrier, fp8x2

_EX2_COEFFICIENTS = (1.0, 0.6951461434364319, 0.22756439447402954, 0.07711908966302872)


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


@cute.jit
def _row_max(x: cute.TensorSSA, init_val: float | Float32 | None = None) -> Float32:
    res = cute.make_rmem_tensor(x.shape, Float32)
    res.store(x)
    local_max_0 = (
        _fmax(init_val, res[0], res[1])
        if const_expr(init_val is not None)
        else _fmax(res[0], res[1])
    )
    local_max = [local_max_0, _fmax(res[2], res[3]), _fmax(res[4], res[5]), _fmax(res[6], res[7])]
    for i in cutlass.range_constexpr(8, cute.size(x.shape), 8):
        local_max[0] = _fmax(local_max[0], res[i], res[i + 1])
        local_max[1] = _fmax(local_max[1], res[i + 2], res[i + 3])
        local_max[2] = _fmax(local_max[2], res[i + 4], res[i + 5])
        local_max[3] = _fmax(local_max[3], res[i + 6], res[i + 7])
    local_max[0] = _fmax(local_max[0], local_max[1])
    return _fmax(local_max[0], local_max[2], local_max[3])


@cute.jit
def _row_sum(x: cute.TensorSSA, init_val: float | Float32 | None = None) -> Float32:
    res = cute.make_rmem_tensor(x.shape, Float32)
    res.store(x)
    local_sum_0 = (
        cute.arch.add_packed_f32x2((init_val, 0.0), (res[0], res[1]))
        if const_expr(init_val is not None)
        else (res[0], res[1])
    )
    local_sum = [local_sum_0, (res[2], res[3]), (res[4], res[5]), (res[6], res[7])]
    for i in cutlass.range_constexpr(8, cute.size(x.shape), 8):
        local_sum[0] = cute.arch.add_packed_f32x2(local_sum[0], (res[i + 0], res[i + 1]))
        local_sum[1] = cute.arch.add_packed_f32x2(local_sum[1], (res[i + 2], res[i + 3]))
        local_sum[2] = cute.arch.add_packed_f32x2(local_sum[2], (res[i + 4], res[i + 5]))
        local_sum[3] = cute.arch.add_packed_f32x2(local_sum[3], (res[i + 6], res[i + 7]))
    local_sum[0] = cute.arch.add_packed_f32x2(local_sum[0], local_sum[1])
    local_sum[2] = cute.arch.add_packed_f32x2(local_sum[2], local_sum[3])
    local_sum[0] = cute.arch.add_packed_f32x2(local_sum[0], local_sum[2])
    return local_sum[0][0] + local_sum[0][1]


@dsl_user_op
@cute.jit
def _polynomial_pair(
    x: Float32, y: Float32, poly: Tuple[Float32, ...], *, loc=None, ip=None
) -> Tuple[Float32, Float32]:
    deg = len(poly) - 1
    out = (poly[deg], poly[deg])
    for i in cutlass.range_constexpr(deg - 1, -1, -1):
        out = cute.arch.fma_packed_f32x2(out, (x, y), (poly[i], poly[i]))
    return out


@dsl_user_op
def _combine_exp2(x_rounded: Float32, frac_ex2: Float32, *, loc=None, ip=None) -> Float32:
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(x_rounded).ir_value(loc=loc, ip=ip),
                Float32(frac_ex2).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .s32 x_rounded_i, frac_ex_i, x_rounded_e, out_i;\n\tmov.b32 x_rounded_i, $1;\n\tmov.b32 frac_ex_i, $2;\n\tshl.b32 x_rounded_e, x_rounded_i, 23;\n\tadd.s32 out_i, x_rounded_e, frac_ex_i;\n\tmov.b32 $0, out_i;\n\t}\n",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _exp2_pair(x: Float32, y: Float32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    fp32_round_int = float(2**23 + 2**22)
    xy_clamped = (cute.arch.fmax(x, -127.0), cute.arch.fmax(y, -127.0))
    xy_rounded = cute.arch.add_packed_f32x2(xy_clamped, (fp32_round_int, fp32_round_int), rnd="rm")
    xy_rounded_back = cute.arch.sub_packed_f32x2(xy_rounded, (fp32_round_int, fp32_round_int))
    xy_frac = cute.arch.sub_packed_f32x2(xy_clamped, xy_rounded_back)
    xy_frac_ex2 = _polynomial_pair(*xy_frac, _EX2_COEFFICIENTS, loc=loc, ip=ip)
    x_out = _combine_exp2(xy_rounded[0], xy_frac_ex2[0], loc=loc, ip=ip)
    y_out = _combine_exp2(xy_rounded[1], xy_frac_ex2[1], loc=loc, ip=ip)
    return (x_out, y_out)


@dsl_user_op
def _u64_pair(lo, hi, *, loc=None, ip=None):
    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, {$1, $2};",
            "=l,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _slot_state(index, phase=0):
    """Manual slot phase; never call advance()."""
    return pipeline.PipelineState(stages=0, count=Int32(0), index=index, phase=Int32(phase))


class AttentionKernel:
    """20-SM persistent S-major D=80 BF16 attention (SW128 TMA, PV N=80, kv_stages=5, 0 spill)."""

    def __init__(self, pdl=True, early_pdl=False):
        self.pdl = pdl
        self.early_pdl = early_pdl
        self.kv_stages = 5
        self.mma_tiler_qk = (128, 128, 80)
        self.mma_tiler_pv = (128, 80, 128)
        self.m_block_size = 128
        self.head_dim_v_padded = 80
        self.pv_acc_dtype = Float32
        self.tx_bytes = 128 * 80 * 2  # 20 KiB per tile

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        output_scale: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.tasks = q.shape[0] * NUM_HEADS
        # Input Q/K/V are S-major (B, H, D=72, S=256):
        #   Q, K -> (S=256, D=72, H=16, B), MN-major (S contiguous, SW128 TMA)
        #   V    -> (D=72, S=256, H=16, B), K-major  (S contiguous, SW128 TMA)
        q = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[3, 2, 1, 0]))
        k = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[3, 2, 1, 0]))
        v = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 3, 1, 0]))
        out = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[1, 3, 2, 0]))
        qk = blackwell.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            tcgen05.OperandMajorMode.MN,
            tcgen05.OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.ONE,
            (128, 128),
        )
        pv = blackwell.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (128, 80),
            tcgen05.OperandSource.TMEM,
        )
        cluster = cute.tiled_divide(cute.make_layout((1, 1, 1)), (qk.thr_id.shape,))
        sq = blackwell.make_smem_layout_a(qk, self.mma_tiler_qk, cutlass.BFloat16, 2)
        sk = blackwell.make_smem_layout_b(qk, self.mma_tiler_qk, cutlass.BFloat16, self.kv_stages)
        sv = blackwell.make_smem_layout_b(pv, self.mma_tiler_pv, cutlass.BFloat16, self.kv_stages)
        tp = blackwell.make_smem_layout_a(pv, self.mma_tiler_pv, cutlass.BFloat16, 2)
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        aq, q = cute.nvgpu.make_tiled_tma_atom_A(
            load, q, cute.select(sq, mode=[0, 1, 2]), self.mma_tiler_qk, qk, cluster.shape
        )
        ak, k = cute.nvgpu.make_tiled_tma_atom_B(
            load, k, cute.select(sk, mode=[0, 1, 2]), self.mma_tiler_qk, qk, cluster.shape
        )
        av, v = cute.nvgpu.make_tiled_tma_atom_B(
            load, v, cute.select(sv, mode=[0, 1, 2]), self.mma_tiler_pv, pv, cluster.shape
        )

        @cute.struct
        class Storage:
            q: cute.struct.MemRange[Int64, 4]
            kv: cute.struct.MemRange[Int64, 2 * self.kv_stages]
            scores: cute.struct.MemRange[Int64, 4]
            p_tail: cute.struct.MemRange[Int64, 4]
            o_acc: cute.struct.MemRange[Int64, 4]
            stats: cute.struct.MemRange[Int64, 4]
            pointer: Int32
            # Shared stats slot per query half.
            softmax_stats: cute.struct.MemRange[Float32, 256]
            q_data: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sq)], 1024]
            kv_data: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sk)], 1024
            ]

        self.storage = Storage
        self.kernel(
            q, k, v, out, output_scale, aq, ak, av, qk, pv, cluster, sq, sk, sv, tp
        ).launch(
            grid=(min(20, self.tasks), 1, 1), block=(512, 1, 1), stream=stream,
            min_blocks_per_mp=1, use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        output_scale: cute.Tensor,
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
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp == 0:
            cpasync.prefetch_descriptor(aq)
            cpasync.prefetch_descriptor(ak)
            cpasync.prefetch_descriptor(av)
        storage = cutlass.utils.SmemAllocator().allocate(self.storage)
        group = pipeline.CooperativeGroup
        thread = pipeline.Agent.Thread
        q_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.q.data_ptr(),
            num_stages=2,
            producer_group=group(thread, 1),
            consumer_group=group(thread, 1),
            tx_count=self.tx_bytes,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        kv_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.kv.data_ptr(),
            num_stages=self.kv_stages,
            producer_group=group(thread, 1),
            consumer_group=group(thread, 1),
            tx_count=self.tx_bytes,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        # PV waits for both the first 96 probability columns and output rescaling.
        score_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.scores.data_ptr(),
            num_stages=2,
            producer_group=group(thread, 1),
            consumer_group=group(thread, 256),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        # Tail barrier gates the last 32 probability columns.
        prob_tail_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.p_tail.data_ptr(),
            num_stages=2,
            producer_group=group(thread, 4),
            consumer_group=group(thread, 1),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        output_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.o_acc.data_ptr(),
            num_stages=2,
            producer_group=group(thread, 1),
            consumer_group=group(thread, 128),
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        stats_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.stats.data_ptr(),
            num_stages=2,
            producer_group=group(thread, 128),
            consumer_group=group(thread, 128),
            defer_sync=True,
        )
        tbar = WarpGroupBarrier(barrier_id=2, num_threads=416)
        tmem = cutlass.utils.TmemAllocator(
            storage.pointer.ptr, barrier_for_retrieve=tbar, allocator_warp_id=12
        )
        pipeline_init_arrive(cluster_shape_mn=cluster, is_relaxed=True)
        sQ = storage.q_data.get_tensor(sq.outer, swizzle=sq.inner)
        sK = storage.kv_data.get_tensor(sk.outer, swizzle=sk.inner)
        sV = cute.make_tensor(cute.recast_ptr(sK.iterator, sv.inner), sv.outer)
        stats = storage.softmax_stats.get_tensor(cute.make_layout(256))
        qk_thread, pv_thread = qk.get_slice(0), pv.get_slice(0)
        scores = qk_thread.make_fragment_C(cute.append(qk_thread.partition_shape_C((128, 128)), 2))
        accum = pv_thread.make_fragment_C(cute.append(pv_thread.partition_shape_C((128, 80)), 2))
        accum = cute.make_tensor(accum.iterator + 256, accum.layout)
        probabilities = pv_thread.make_fragment_A(cute.make_tensor(scores.iterator, tp.outer))[
            None, None, None, 0
        ]
        probabilities = cute.make_tensor(
            probabilities.iterator + 128,
            cute.append(probabilities.layout, cute.make_layout((2,), stride=(256,))),
        )
        pipeline_init_wait(cluster_shape_mn=cluster)
        if warp == 13 or warp == 15:
            cute.arch.setmaxregister_decrease(48)
        if warp == 12:
            cute.arch.setmaxregister_decrease(48)
        tmem.allocate(512)
        # TMEM users must wait at the same instruction.
        if warp <= 12:
            tmem.wait_for_alloc()
        if warp == 14:
            cute.arch.setmaxregister_decrease(48)
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            self.load(qk_thread, pv_thread, q, k, v, sQ, sK, sV, aq, ak, av, q_pipe, kv_pipe)
        if warp == 12:
            pointer = tmem.retrieve_ptr(Float32)
            # img3 launches downstream O early on the 12 freed Wave-3 SMs before O's PDL wait.
            if const_expr(self.pdl and self.early_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            self.mma(
                qk,
                pv,
                sQ,
                sK,
                sV,
                scores,
                accum,
                probabilities,
                q_pipe,
                kv_pipe,
                score_pipe,
                prob_tail_pipe,
                output_pipe,
            )
            # img2 overlaps downstream O setup with final writeback once final PV is issued.
            if const_expr(self.pdl and not self.early_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            tmem.relinquish_alloc_permit()
            tbar.arrive_and_wait()
            tmem.free(pointer)
        if warp < 8:
            cute.arch.setmaxregister_increase(192)
            self.softmax(
                qk_thread,
                scores,
                stats,
                score_pipe,
                prob_tail_pipe,
                stats_pipe,
                Int32(0 if warp < 4 else 1),
            )
            tbar.arrive()
        if warp >= 8 and warp < 12:
            cute.arch.setmaxregister_decrease(80)
            self.correct(
                pv_thread, accum, stats, out, output_scale, score_pipe, output_pipe, stats_pipe
            )
            tbar.arrive()

    @cute.jit
    def load(self, qk_thread, pv_thread, q, k, v, sQ, sK, sV, aq, ak, av, q_pipe, kv_pipe):
        phase = Int32(1)
        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.kv_stages)
        for task in cutlass.range(
            cute.arch.block_idx()[0], self.tasks, cute.arch.grid_dim()[0], unroll=1
        ):
            head, batch = task % NUM_HEADS, task // NUM_HEADS
            gq = cute.local_tile(q[None, None, head, batch], (256, 80), (0, 0))
            gq = cute.flat_divide(gq, (128,))
            gq = cute.make_tensor(gq.iterator, cute.select(gq.layout, mode=[0, 2, 1]))
            dstq, srcq = cpasync.tma_partition(
                aq,
                0,
                cute.make_layout(1),
                cute.group_modes(sQ, 0, 3),
                cute.group_modes(qk_thread.partition_A(gq), 0, 3),
            )
            gk = qk_thread.partition_B(
                cute.local_tile(k[None, None, head, batch], (128, 80), (None, 0))
            )
            gv = pv_thread.partition_B(
                cute.local_tile(v[None, None, head, batch], (80, 128), (0, None))
            )
            dstk, srck = cpasync.tma_partition(
                ak, 0, cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(gk, 0, 3)
            )
            dstv, srcv = cpasync.tma_partition(
                av, 0, cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(gv, 0, 3)
            )
            self.load_kv(ak, srck, dstk, 1, kv_pipe, state)
            for stage in cutlass.range_constexpr(2):
                q_pipe.producer_acquire(_slot_state(stage, phase))
                cute.copy(
                    aq,
                    srcq[None, stage],
                    dstq[None, stage],
                    tma_bar_ptr=q_pipe.sync_object_full.get_barrier(stage),
                )
            phase ^= 1
            state.advance()
            self.load_kv(av, srcv, dstv, 1, kv_pipe, state)
            state.advance()
            self.load_kv(ak, srck, dstk, 0, kv_pipe, state)
            state.advance()
            self.load_kv(av, srcv, dstv, 0, kv_pipe, state)
            state.advance()
        kv_pipe.producer_tail(state)
        q_pipe.producer_acquire(_slot_state(1, phase))

    @cute.jit
    def load_kv(self, atom, src, dst, block, pipe, state):
        pipe.producer_acquire(state)
        cute.copy(
            atom,
            src[None, block],
            dst[None, state.index],
            tma_bar_ptr=pipe.producer_get_barrier(state),
        )

    @cute.jit
    def gemm_qk(self, mma, dst, a, b):
        mma = cute.make_tiled_mma(mma.op)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        # D72 padded to D80 uses five K16 chunks with zero TMA over-fetch.
        for part in cutlass.range_constexpr(5):
            cute.gemm(mma, dst, a[None, None, part], b[None, None, part], dst)
            mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def gemm_pv(self, mma, dst, a, b, accumulate, pipe, stage, phase):
        mma = cute.make_tiled_mma(mma.op)
        mma.set(tcgen05.Field.ACCUMULATE, accumulate)
        for part in cutlass.range_constexpr(8):
            if const_expr(part == 6):
                pipe.consumer_wait(_slot_state(stage, phase))
            cute.gemm(mma, dst, a[None, None, part], b[None, None, part], dst)
            mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def mma(
        self,
        qk,
        pv,
        sQ,
        sK,
        sV,
        scores,
        accum,
        p,
        q_pipe,
        kv_pipe,
        score_pipe,
        prob_tail_pipe,
        output_pipe,
    ):
        rq, rk, rv = qk.make_fragment_A(sQ), qk.make_fragment_B(sK), pv.make_fragment_B(sV)
        q_phase = Int32(0)
        prob_phase = Int32(0)
        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.kv_stages)
        for task in cutlass.range(
            cute.arch.block_idx()[0], self.tasks, cute.arch.grid_dim()[0], unroll=1
        ):
            for stage in cutlass.range_constexpr(2):
                q_pipe.consumer_wait(_slot_state(stage, q_phase))
                if const_expr(stage == 0):
                    kv_pipe.consumer_wait(state)
                self.gemm_qk(
                    qk,
                    scores[None, None, None, stage],
                    rq[None, None, None, stage],
                    rk[None, None, None, state.index],
                )
                score_pipe.producer_commit(_slot_state(stage))
            q_phase ^= 1
            kv_pipe.consumer_release(state)
            state.advance()
            kv_pipe.consumer_wait(state)
            release = state.clone()
            vi = state.index
            for stage in cutlass.range_constexpr(2):
                score_pipe.producer_acquire(_slot_state(stage, prob_phase))
                self.gemm_pv(
                    pv,
                    accum[None, None, None, stage],
                    p[None, None, None, stage],
                    rv[None, None, None, vi],
                    False,
                    prob_tail_pipe,
                    stage,
                    prob_phase,
                )
                if const_expr(stage == 1):
                    kv_pipe.consumer_release(release)
                if const_expr(stage == 0):
                    state.advance()
                    kv_pipe.consumer_wait(state)
                self.gemm_qk(
                    qk,
                    scores[None, None, None, stage],
                    rq[None, None, None, stage],
                    rk[None, None, None, state.index],
                )
                score_pipe.producer_commit(_slot_state(stage))
            kv_pipe.consumer_release(state)
            state.advance()
            prob_phase ^= 1
            for stage in cutlass.range_constexpr(2):
                q_pipe.consumer_release(_slot_state(stage))
            kv_pipe.consumer_wait(state)
            for stage in cutlass.range_constexpr(2):
                score_pipe.producer_acquire(_slot_state(stage, prob_phase))
                self.gemm_pv(
                    pv,
                    accum[None, None, None, stage],
                    p[None, None, None, stage],
                    rv[None, None, None, state.index],
                    True,
                    prob_tail_pipe,
                    stage,
                    prob_phase,
                )
                output_pipe.producer_commit(_slot_state(stage))
            prob_phase ^= 1
            kv_pipe.consumer_release(state)
            state.advance()

    @cute.jit
    def softmax(self, qk_thread, scores, stats, score_pipe, prob_tail_pipe, stats_pipe, stage):
        tid = cute.arch.thread_idx()[0] % 128
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        src = scores[(None, None), 0, 0, stage]
        prob = cute.make_tensor(
            src.iterator + 64, cute.composition(src.layout, cute.make_layout((128, 64)))
        )
        load = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32), src
        ).get_slice(tid)
        store = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32), prob
        ).get_slice(tid)
        source = load.partition_S(src)
        target = store.partition_D(prob)
        coords = qk_thread.partition_C(cute.make_identity_tensor((128, 128)))[(None, None), 0, 0]
        phase = Int32(0)
        stats_phase = Int32(1)
        # Keep the packed FP32 reduction order.
        softmax_log2_scale = Float32(72**-0.5) * math.log2(math.e)
        for task in cutlass.range(
            cute.arch.block_idx()[0], self.tasks, cute.arch.grid_dim()[0], unroll=1
        ):
            # Reuse alpha's slot for row_sum only after correction releases it.
            stats_pipe.producer_acquire(_slot_state(stage, stats_phase))
            stats_phase ^= 1
            row_max = Float32(-Float32.inf)
            row_sum = Float32(0.0)
            for block in cutlass.range_constexpr(2):
                score_pipe.consumer_wait(_slot_state(stage, phase))
                values = cute.make_rmem_tensor(load.partition_D(coords).shape, Float32)
                cute.copy(load, source, values)
                maximum = _row_max(values.load(), None if const_expr(block == 0) else row_max)
                rescale_alpha = Float32(0.0)
                if const_expr(block == 1):
                    exponent = (row_max - maximum) * softmax_log2_scale
                    rescale_alpha = cute.math.exp2(exponent, fastmath=True)
                    if exponent >= -8.0:
                        maximum = row_max
                        rescale_alpha = 1.0
                    stats[tid + stage * 128] = rescale_alpha
                row_max = maximum
                WarpGroupBarrier(barrier_id=3 + stage * 4 + warp, num_threads=64).arrive()
                bias = 0.0 - row_max * softmax_log2_scale
                for i in cutlass.range_constexpr(0, cute.size(values), 2):
                    values[i], values[i + 1] = cute.arch.fma_packed_f32x2(
                        (values[i], values[i + 1]), (softmax_log2_scale, softmax_log2_scale), (bias, bias)
                    )
                packed = cute.make_rmem_tensor(
                    store.partition_S(cute.make_identity_tensor((128, 64))).shape, Float32
                )
                rounded = cute.make_tensor(
                    cute.recast_ptr(packed.iterator, dtype=cutlass.BFloat16), values.layout
                )
                vf = cute.logical_divide(values, cute.make_layout(32))
                rf = cute.logical_divide(rounded, cute.make_layout(32))
                for j in cutlass.range_constexpr(cute.size(values) // 32):
                    for i in cutlass.range_constexpr(0, 32, 2):
                        if const_expr(i % 16 < 12 or j >= cute.size(values) // 32 - 1 or j < 1):
                            vf[i, j] = cute.math.exp2(vf[i, j], fastmath=True)
                            vf[i + 1, j] = cute.math.exp2(vf[i + 1, j], fastmath=True)
                        else:
                            vf[i, j], vf[i + 1, j] = _exp2_pair(vf[i, j], vf[i + 1, j])
                    rf[None, j].store(vf[None, j].load().to(cutlass.BFloat16))
                for i in cutlass.range_constexpr(cute.size(target.shape[2])):
                    cute.copy(store, packed[None, None, i], target[None, None, i])
                    if const_expr(i + 1 == cute.size(target.shape[2]) * 3 // 4):
                        cute.arch.fence_view_async_tmem_store()
                        score_pipe.consumer_release(_slot_state(stage))
                cute.arch.fence_view_async_tmem_store()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    prob_tail_pipe.producer_commit(_slot_state(stage))
                stats_pipe.producer_acquire(_slot_state(stage, stats_phase))
                row_sum = _row_sum(
                    values.load(), None if const_expr(block == 0) else row_sum * rescale_alpha
                )
                phase ^= 1
                stats_phase ^= 1
            stats[tid + stage * 128] = row_sum
            WarpGroupBarrier(barrier_id=3 + stage * 4 + warp, num_threads=64).arrive()
        stats_pipe.producer_acquire(_slot_state(stage, stats_phase))

    @cute.jit
    def correct(
        self, pv_thread, accum, stats, out, output_scale, score_pipe, output_pipe, stats_pipe
    ):
        tid = cute.arch.thread_idx()[0] % 128
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        for stage in cutlass.range(2):
            score_pipe.consumer_release(_slot_state(stage))
        phase = Int32(0)
        inv_out_scale = cute.arch.rcp_approx(output_scale[0])
        for task in cutlass.range(
            cute.arch.block_idx()[0], self.tasks, cute.arch.grid_dim()[0], unroll=1
        ):
            dest = out[None, None, task % NUM_HEADS, task // NUM_HEADS]
            tiles = cute.flat_divide(cute.local_tile(dest, (256, 128), (0, 0)), (128,))
            tiles = cute.make_tensor(tiles.iterator, cute.select(tiles.layout, mode=[0, 2, 1]))
            tiles = cute.flat_divide(tiles, (128,))[None, 0, None, None]
            # Barriers 3..10 pair softmax and correction warps.
            WarpGroupBarrier(barrier_id=3 + warp, num_threads=64).arrive_and_wait()
            stats_pipe.consumer_release(_slot_state(0))
            WarpGroupBarrier(barrier_id=7 + warp, num_threads=64).arrive_and_wait()
            for stage in cutlass.range_constexpr(2):
                WarpGroupBarrier(barrier_id=3 + stage * 4 + warp, num_threads=64).arrive_and_wait()
                rescale_alpha = stats[tid + stage * 128]
                if cute.arch.vote_ballot_sync(rescale_alpha < 1.0) != 0:
                    self.correction_rescale(
                        pv_thread, accum[None, None, None, stage], tid, rescale_alpha
                    )
                score_pipe.consumer_release(_slot_state(stage))
                stats_pipe.consumer_release(_slot_state(1 - stage))
            stats_pipe.consumer_release(_slot_state(1))
            for stage in cutlass.range_constexpr(2):
                WarpGroupBarrier(barrier_id=3 + stage * 4 + warp, num_threads=64).arrive_and_wait()
                row_sum = stats[tid + stage * 128]
                stats_pipe.consumer_release(_slot_state(stage))
                row_sum_inv = cute.arch.rcp_approx(
                    row_sum if row_sum != 0.0 and row_sum == row_sum else 1.0
                )
                output_pipe.consumer_wait(_slot_state(stage, phase))
                self.correction_epilogue(
                    pv_thread,
                    accum[None, None, None, stage],
                    tid,
                    row_sum_inv * inv_out_scale,
                    tiles[None, None, stage],
                )
                score_pipe.consumer_release(_slot_state(stage))
            phase ^= 1

    @cute.jit
    def correction_rescale(
        self, thr_mma: cute.ThrMma, tOtO: cute.Tensor, tidx: Int32, rescale_alpha: Float32
    ):
        tOcO = thr_mma.partition_C(cute.make_identity_tensor(self.mma_tiler_pv[:2]))
        corr_tile_size = 16
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr_tile_size)), self.pv_acc_dtype
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr_tile_size)), self.pv_acc_dtype
        )
        tOtO_i = cute.composition(tOtO, cute.make_layout((self.m_block_size, corr_tile_size)))
        tOcO_i = cute.composition(tOcO, cute.make_layout((self.m_block_size, corr_tile_size)))
        thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_i).get_slice(tidx)
        thr_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tOtO_i).get_slice(tidx)
        tOtO_t2r = thr_tmem_load.partition_S(tOtO_i)
        tOrO_t2r_shape = thr_tmem_load.partition_D(tOcO_i).shape
        tOtO_r2t = thr_tmem_store.partition_D(tOtO_i)
        frg_count = self.head_dim_v_padded // corr_tile_size
        for i in cutlass.range_constexpr(frg_count):
            tOrO_frg = cute.make_rmem_tensor(tOrO_t2r_shape, self.pv_acc_dtype)
            tOtO_t2r_i = cute.make_tensor(tOtO_t2r.iterator + i * corr_tile_size, tOtO_t2r.layout)
            cute.copy(thr_tmem_load, tOtO_t2r_i, tOrO_frg)
            for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                    (tOrO_frg[j], tOrO_frg[j + 1]), (rescale_alpha, rescale_alpha)
                )
            tOtO_r2t_i = cute.make_tensor(tOtO_r2t.iterator + i * corr_tile_size, tOtO_r2t.layout)
            cute.copy(thr_tmem_store, tOrO_frg, tOtO_r2t_i)
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def correction_epilogue(
        self,
        thr_mma: cute.ThrMma,
        tOtO: cute.Tensor,
        tidx: Int32,
        factor: Float32,
        gO: cute.Tensor,
    ):
        tOcO = thr_mma.partition_C(cute.make_identity_tensor((128, 80)))
        tOtO_i = cute.logical_divide(tOtO, cute.make_layout((128, 16)))
        tOcO_i = cute.logical_divide(tOcO, cute.make_layout((128, 16)))
        atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32
        )
        load = tcgen05.make_tmem_copy(atom, tOtO_i[(None, None), 0])
        thr = load.get_slice(tidx)
        src = thr.partition_S(tOtO_i[(None, None), None])
        coords = thr.partition_D(tOcO_i[(None, None), None])
        # Store 72 valid channels from the 80-wide epilogue.
        pairs = cute.make_rmem_tensor(cute.make_layout(40), cutlass.Uint16)
        for i in cutlass.range_constexpr(5):
            rc = coords[None, 0, 0, i]
            values = cute.make_rmem_tensor(rc.shape, Float32)
            cute.copy(load, src[None, 0, 0, i], values)
            for j in cutlass.range_constexpr(0, cute.size(values), 2):
                x, y = cute.arch.mul_packed_f32x2(
                    (values[j], values[j + 1]), (factor, factor)
                )
                pairs[i * 8 + j // 2] = fp8x2(x, y)
        words = cute.recast_tensor(pairs, cutlass.Uint32)
        lane = tidx % 32
        # Swap three lane bits with the 8-byte column index.
        for bit in cutlass.range_constexpr(3):
            mask = 1 << bit
            for word in cutlass.range_constexpr(8):
                if const_expr((word & mask) == 0):
                    for part in cutlass.range_constexpr(2):
                        a = words[2 * word + part]
                        b = words[2 * (word + mask) + part]
                        send = b if (lane & mask) == 0 else a
                        peer = cute.arch.shuffle_sync_bfly(send, mask)
                        words[2 * word + part] = a if (lane & mask) == 0 else peer
                        words[2 * (word + mask) + part] = peer if (lane & mask) == 0 else b
        dst = cute.recast_tensor(gO, cutlass.Uint64)
        for row in cutlass.range_constexpr(8):
            rr = (tidx // 32) * 32 + (lane & 24) + row
            dst[rr, lane & 7] = _u64_pair(words[2 * row], words[2 * row + 1])
        dst[tidx, 8] = _u64_pair(words[16], words[17])


_ATTENTION_PLANS = {}


def vision_attention(qkv_bf16, *, output_quant_scale, out, pdl=True, early_pdl=False):
    """S-major BF16 QKV [B, 3*H*D, S] per image; contiguous FP8 context with saturating conversion."""
    if (
        qkv_bf16.ndim != 3
        or qkv_bf16.shape[1] != 3 * NUM_HEADS * HEAD_DIM
        or qkv_bf16.shape[2] != TOKENS_PER_IMAGE
    ):
        raise ValueError("encode attention requires S-major QKV [B, 3*H*D, S] with H=16, D=72, S=256")
    q, k, v = qkv_bf16.view(-1, 3, NUM_HEADS, HEAD_DIM, TOKENS_PER_IMAGE).unbind(1)
    output = out.view(-1, TOKENS_PER_IMAGE, NUM_HEADS, HEAD_DIM)
    key = (q.shape, q.stride(), output.stride(), q.device, pdl, early_pdl)
    if key not in _ATTENTION_PLANS:
        args = [from_dlpack(t, assumed_align=16) for t in (q, k, v)]
        # FP8 descriptor from metadata: PyTorch 2.9 DLPack lacks FP8.
        args += [
            cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, output.shape, stride=output.stride(), assumed_align=16
            ),
            from_dlpack(output_quant_scale, assumed_align=16),
        ]
        _ATTENTION_PLANS[key] = cute.compile(
            AttentionKernel(pdl=pdl, early_pdl=early_pdl),
            *args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _ATTENTION_PLANS[key](q, k, v, output, output_quant_scale)

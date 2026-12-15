# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as blackwell
from cutlass.cute.nvgpu import cpasync, tcgen05

from optimized.prefill.src.constants import FFN_SIZE, HIDDEN_SIZE, IMG3_SEQ_LEN as SEQ_LEN
from optimized.prefill.src.cute_utils import WarpGroupBarrier, compile_linear, evict_first_policy, run_dual_stream
from optimized.prefill.src.linear import LinearKernel


@dsl_user_op
def _tanh(value, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _FC1DualBaseKernel(LinearKernel):
    """Shared 1-CTA/SM persistent FC1 kernel base for heterogeneous dual-cluster co-scheduling.

    Three-image Prefill (SEQ_LEN=968, 4 token panels, 128 M-pairs) runs on Thor's
    6+6+8 GPC topology by co-scheduling two concurrent kernels inside the CUDA graph:
      - FC1MainKernel: (2, 2, 1) x 4 clusters (16 SMs), M-pairs [0, 104), 2-way W-multicast.
      - FC1SideKernel: (2, 1, 1) x 2 clusters (4 SMs), M-pairs [104, 128), filling the 2+2
        remaining SMs on the two 6-SM GPCs simultaneously.

    Both branches use B=2 double-snake chunking with odd-cluster half-chunk phase staggering
    (spreading the 64 MiB cold DRAM weight read smoothly across the full execution window
    while keeping live W working set in L2 to ~6 MiB), L2::evict_first on each weight tile's
    final pass, and zero panel-switch ab.producer_tail() drains (safe since k_tiles=16 >=
    x_resident_stages(5) + ab_stages(4)).
    """

    def __init__(
        self,
        *,
        cluster_n: int,
        cluster_count: int,
        m_base_offset: int,
        m_stride: int,
        steps_per_cluster: int,
        use_w_multicast: bool,
        pdl: bool = True,
    ):
        super().__init__(
            2 * FFN_SIZE, HIDDEN_SIZE, seq_len=SEQ_LEN, token_tile=256, operand_stages=4,
            cluster_size=2, use_two_cta=True, pdl=pdl,
        )
        self.cluster_n = cluster_n
        self.cluster_count = cluster_count
        self.m_base_offset = m_base_offset
        self.m_stride = m_stride
        self.steps_per_cluster = steps_per_cluster
        self.use_w_multicast = use_w_multicast
        self.x_resident_stages = 5
        self.b_stages += self.x_resident_stages
        self.epilogue_warps = 8
        self.output_type = cutlass.Float8E4M3FN
        self.output_shape = (FFN_SIZE, SEQ_LEN)
        self.output_stages = 6
        self.epilogue_channels = 64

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
            cluster, sa, sb, sd, epi, down_input_quant_inv_scale,
        ).launch(
            grid=(2, self.cluster_n, self.cluster_count),
            block=((self.epilogue_warps + 2) * 32, 1, 1),
            cluster=(2, self.cluster_n, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def stage(
        self,
        mma,
        atom_a,
        a,
        atom_b,
        b,
        atom_d,
        out,
        accum_dequant_scale,
        cluster,
        epi,
        storage,
        shared_a,
        shared_b,
        shared_d,
        down_input_quant_inv_scale=None,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, bz = cute.arch.block_idx()
        bx = cute.arch.make_warp_uniform(bx)
        by = cute.arch.make_warp_uniform(by)
        bz = cute.arch.make_warp_uniform(bz)
        m_start = cutlass.Int32(self.m_base_offset) + bz * cutlass.Int32(self.m_stride)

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

        if warp == self.epilogue_warps + 1:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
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
            if cutlass.const_expr(self.use_w_multicast):
                a_mcast_mask = cpasync.create_tma_multicast_mask(cluster, (bx, 0, by, 0), mcast_mode=2)
            w_policy = evict_first_policy()
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            prev_n = cutlass.Int32(-1)
            for step in cutlass.range(self.steps_per_cluster, unroll=1):
                m_local, panel_n, is_evict = self.step_to_task(step, by, bz)
                m_pair = m_start + m_local
                reload_input = panel_n != prev_n
                prev_n = panel_n
                for k in cutlass.range(self.k_tiles, unroll=1):
                    x_slot = self.x_resident_stages + state.index
                    if k < self.x_resident_stages:
                        x_slot = k
                    load_x = reload_input | (k >= self.x_resident_stages)
                    expected = cutlass.Int32(self.mma_tile[0] * 128)
                    if load_x:
                        expected += cutlass.Int32(self.tile[1] * 128)
                    ab.producer_acquire(state, expected_tx=expected)
                    barrier = ab.producer_get_barrier(state)
                    if cutlass.const_expr(self.use_w_multicast):
                        if by == 0:
                            if is_evict != cutlass.Int32(0):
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
                        if is_evict != cutlass.Int32(0):
                            cute.copy(
                                atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                tma_bar_ptr=barrier, cache_policy=w_policy,
                            )
                        else:
                            cute.copy(
                                atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                tma_bar_ptr=barrier,
                            )
                    if load_x:
                        cute.copy(
                            atom_b, src_b[None, panel_n, k], dst_b[None, x_slot],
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
                for step in cutlass.range(self.steps_per_cluster, unroll=1):
                    ready = ab.consumer_try_wait(read)
                    acc_pipe.producer_acquire(write)
                    dst = acc[None, None, None, write.index]
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        ab.consumer_wait(read, ready)
                        x_slot = self.x_resident_stages + read.index
                        if k < self.x_resident_stages:
                            x_slot = k
                        for part in cutlass.range(4, unroll_full=True):
                            cute.gemm(
                                mma, dst,
                                ra[None, None, part, read.index],
                                rb[None, None, part, x_slot],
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

        if warp < self.epilogue_warps:
            pointer = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(pointer, acc_layout)
            self.writeback(
                acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
                tid, warp, bx, by, bz, m_start, epi, down_input_quant_inv_scale,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

    @cute.jit
    def writeback(
        self,
        acc,
        shared_d,
        out,
        accum_dequant_scale,
        atom_d,
        acc_pipe,
        tid,
        warp,
        bx,
        by,
        bz,
        m_start,
        epi,
        down_input_quant_inv_scale,
    ):
        consumer = cute.arch.make_warp_uniform(warp // 4)
        warp = cute.arch.make_warp_uniform(warp % 4)
        acc_epi_shape = (cute.make_layout(128), cute.make_layout(32))
        acc_epi = cute.flat_divide(acc[(None, None), 0, 0, None], acc_epi_shape)
        # Paired gate/up rows are eight channels apart.
        load_atom = blackwell.get_tmem_load_op(
            self.tile, self.output_layout, cutlass.BFloat16, cutlass.Float32, acc_epi_shape, False
        )
        load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
        thread = load.get_slice(tid % 128)
        src_acc = thread.partition_S(acc_epi)
        coords = thread.partition_D(cute.flat_divide(cute.make_identity_tensor(self.tile[:2]), acc_epi_shape))
        values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
        fence = WarpGroupBarrier(barrier_id=2 + consumer, num_threads=128)
        stores = pipeline.PipelineTmaStore.create(
            num_stages=3, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
        )
        read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        if consumer == 1:
            read.advance()
        store_count = cutlass.Int32(0)
        reciprocal = down_input_quant_inv_scale[0]
        gate_scale = accum_dequant_scale[0]
        up_scale = accum_dequant_scale[1]
        for step in cutlass.range(consumer, self.steps_per_cluster, 2, unroll=1):
            m_local, panel_n, _ = self.step_to_task(step, by, bz)
            m = cutlass.Int32(2) * (m_start + m_local) + bx
            subtiles = cutlass.Int32(self.tile[1] // 32)
            if panel_n == self.n_tiles - 1:
                subtiles = cutlass.Int32((SEQ_LEN - (self.n_tiles - 1) * self.tile[1] + 31) // 32)
            gd = cute.flat_divide(cute.local_tile(out, (64, self.tile[1]), (m, panel_n)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1), cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2)
            )
            acc_pipe.consumer_wait(read)
            # Every consumer releases after its last valid TMEM load.
            for subtile in cutlass.range(subtiles, unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == subtiles - 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(read)
                slot = consumer * 3 + store_count % 3
                # BF16 projections; FP32 GeGLU.
                gates = cute.make_rmem_tensor((2,), cutlass.Float32)
                ups = cute.make_rmem_tensor((2,), cutlass.Float32)
                zs = cute.make_rmem_tensor((2,), cutlass.Float32)
                gelus = cute.make_rmem_tensor((2,), cutlass.Float32)
                for pair in cutlass.range_constexpr(cute.size(values) // 4):
                    for lane in cutlass.range_constexpr(2):
                        i = pair * 4 + lane
                        gates[lane] = (values[i] * gate_scale).to(cutlass.BFloat16).to(cutlass.Float32)
                        ups[lane] = (values[i + 2] * up_scale).to(cutlass.BFloat16).to(cutlass.Float32)
                        value = gates[lane]
                        zs[lane] = 0.7978845608028654 * (value + 0.044715 * value * value * value)
                    for lane in cutlass.range_constexpr(2):
                        gelus[lane] = 0.5 * gates[lane] * (1.0 + _tanh(zs[lane]))
                    for lane in cutlass.range_constexpr(2):
                        i = pair * 4 + lane
                        product = gelus[lane] * ups[lane]
                        q = product * reciprocal
                        coordinate = coords[None, None, None, 0, 0][i]
                        channel = coordinate[0] // 16 * 8 + coordinate[0] % 8
                        shared_d[channel, coordinate[1], slot] = q.to(self.output_type)
                cute.arch.fence_proxy("async.shared", space="cta")
                fence.arrive_and_wait()
                if warp == 0:
                    cute.copy(atom_d, tma_src[None, slot], tma_dst[None, 0, subtile])
                    stores.producer_commit()
                    stores.producer_acquire()
                fence.arrive_and_wait()
                store_count += 1
            read.advance()
            read.advance()
        if warp == 0:
            stores.producer_tail()


class FC1MainKernel(_FC1DualBaseKernel):
    """Main branch: 4 active (2, 2, 1) clusters (16 SMs) with 2-way W-multicast over M-pairs [0, 104)."""

    def __init__(self, pdl=True):
        super().__init__(
            cluster_n=2,
            cluster_count=4,
            m_base_offset=0,
            m_stride=26,
            steps_per_cluster=52,
            use_w_multicast=True,
            pdl=pdl,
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
        atom_a, ta = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO),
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
    def step_to_task(self, step, by, bz):
        # Even clusters: chunks [2]*13; odd clusters: staggered [1, 2*12, 1] (52 steps).
        c = cutlass.Int32(0)
        off = cutlass.Int32(0)
        chunk_len = cutlass.Int32(2)
        m_base = cutlass.Int32(0)
        if bz % cutlass.Int32(2) != cutlass.Int32(0):
            if step < cutlass.Int32(2):
                c = cutlass.Int32(0)
                off = step
                chunk_len = cutlass.Int32(1)
                m_base = cutlass.Int32(0)
            elif step < cutlass.Int32(50):
                s1 = step - cutlass.Int32(2)
                c = cutlass.Int32(1) + s1 // cutlass.Int32(4)
                off = s1 % cutlass.Int32(4)
                chunk_len = cutlass.Int32(2)
                m_base = cutlass.Int32(1) + (c - cutlass.Int32(1)) * cutlass.Int32(2)
            else:
                c = cutlass.Int32(13)
                off = step - cutlass.Int32(50)
                chunk_len = cutlass.Int32(1)
                m_base = cutlass.Int32(25)
        else:
            c = step // cutlass.Int32(4)
            off = step % cutlass.Int32(4)
            chunk_len = cutlass.Int32(2)
            m_base = c * cutlass.Int32(2)

        is_pass1 = cutlass.Int32(0)
        m_local = m_base + off
        if off >= chunk_len:
            is_pass1 = cutlass.Int32(1)
            m_local = m_base + (cutlass.Int32(2) * chunk_len - cutlass.Int32(1) - off)
        pg = (c + is_pass1) % cutlass.Int32(2)
        panel_n = pg * cutlass.Int32(2) + by
        return m_local, panel_n, is_pass1


class FC1SideKernel(_FC1DualBaseKernel):
    """Side branch: 2 active (2, 1, 1) clusters (4 SMs) covering M-pairs [104, 128)."""

    def __init__(self, pdl=True):
        super().__init__(
            cluster_n=1,
            cluster_count=2,
            m_base_offset=104,
            m_stride=12,
            steps_per_cluster=48,
            use_w_multicast=False,
            pdl=pdl,
        )

    @cute.jit
    def step_to_task(self, step, by, bz):
        # Even cluster: chunks [2]*6; odd cluster: staggered [1, 2*5, 1] (48 steps).
        c = cutlass.Int32(0)
        p = cutlass.Int32(0)
        off = cutlass.Int32(0)
        chunk_len = cutlass.Int32(2)
        m_base = cutlass.Int32(0)
        if bz == cutlass.Int32(1):
            if step < cutlass.Int32(4):
                c = cutlass.Int32(0)
                p = step
                off = cutlass.Int32(0)
                chunk_len = cutlass.Int32(1)
                m_base = cutlass.Int32(0)
            elif step < cutlass.Int32(44):
                s1 = step - cutlass.Int32(4)
                c = cutlass.Int32(1) + s1 // cutlass.Int32(8)
                rem = s1 % cutlass.Int32(8)
                p = rem // cutlass.Int32(2)
                off = rem % cutlass.Int32(2)
                chunk_len = cutlass.Int32(2)
                m_base = cutlass.Int32(1) + (c - cutlass.Int32(1)) * cutlass.Int32(2)
            else:
                s2 = step - cutlass.Int32(44)
                c = cutlass.Int32(6)
                p = s2
                off = cutlass.Int32(0)
                chunk_len = cutlass.Int32(1)
                m_base = cutlass.Int32(11)
        else:
            c = step // cutlass.Int32(8)
            rem = step % cutlass.Int32(8)
            p = rem // cutlass.Int32(2)
            off = rem % cutlass.Int32(2)
            chunk_len = cutlass.Int32(2)
            m_base = c * cutlass.Int32(2)

        m_local = m_base + off
        if p % cutlass.Int32(2) != cutlass.Int32(0):
            m_local = m_base + (chunk_len - cutlass.Int32(1) - off)
        panel_n = p
        if c % cutlass.Int32(2) != cutlass.Int32(0):
            panel_n = cutlass.Int32(3) - p
        is_evict = cutlass.Int32(0)
        if p == cutlass.Int32(3):
            is_evict = cutlass.Int32(1)
        return m_local, panel_n, is_evict


_plans = {}


def project_gate_up_geglu_quantize(x, weight, *, accum_dequant_scale, output_quant_inv_scale, out, pdl=True):
    """Dequantize paired Gate/Up branches with separate scales and write FP8 GeGLU."""
    key = (x.device, pdl)
    if key not in _plans:
        main_plan = compile_linear(
            FC1MainKernel(pdl),
            (x, weight, accum_dequant_scale, out, output_quant_inv_scale),
            fmad=False,
        )
        side_plan = compile_linear(
            FC1SideKernel(pdl),
            (x, weight, accum_dequant_scale, out, output_quant_inv_scale),
            fmad=False,
        )
        _plans[key] = (main_plan, side_plan)
    main_plan, side_plan = _plans[key]
    run_dual_stream(main_plan, side_plan, x, weight, accum_dequant_scale, out, output_quant_inv_scale, device=x.device)

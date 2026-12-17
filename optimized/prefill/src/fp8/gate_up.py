# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Unified dual-stream FP8 FFN FC1 (Gate/Up + GeGLU + FP8 quant) parameterized by sequence length (img2 / img3)."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as blackwell
from cutlass.cute.nvgpu import cpasync, tcgen05

from optimized.prefill.src.constants import FFN_SIZE, HIDDEN_SIZE, IMG2_SEQ_LEN, IMG3_SEQ_LEN
from optimized.prefill.src.cute_utils import (
    WarpGroupBarrier,
    evict_first_policy,
    run_dual_stream,
    tanh_approx,
)
from optimized.prefill.src.fp8.linear import DualStreamFP8Kernel, compile_linear

_FC1_SPECS = {
    IMG2_SEQ_LEN: dict(
        operand_stages=5,
        x_resident_stages=3,
        main_cluster_n=3,
        main_cluster_count=3,
        side_cluster_count=1,
    ),
    IMG3_SEQ_LEN: dict(
        operand_stages=4,
        x_resident_stages=5,
        main_cluster_n=2,
        main_cluster_count=4,
        side_cluster_count=2,
    ),
}


class _FC1DualBaseKernel(DualStreamFP8Kernel):
    """Shared 1-CTA/SM persistent FP8 FC1 kernel base for heterogeneous dual-cluster co-scheduling.

    - img2 (SEQ_LEN=712, ab_stages=5, x_resident_stages=3):
      Main (2, 3, 1) x 3 clusters (18 SMs, M-pairs [0, 116) split 39/39/38, 3-way W multicast)
      + Side (2, 1, 1) x 1 cluster (2 SMs, M-pairs [116, 128) panel-major snake).
    - img3 (SEQ_LEN=968, ab_stages=4, x_resident_stages=5):
      Main (2, 2, 1) x 4 clusters (16 SMs, M-pairs [0, 104), 2-way W multicast)
      + Side (2, 1, 1) x 2 clusters (4 SMs, M-pairs [104, 128)), both using B=2 odd-staggered
      double-snake chunking with L2::evict_first on each weight tile's final pass.
    """

    def __init__(
        self,
        seq_len,
        *,
        cluster_n: int,
        cluster_count: int,
        use_w_multicast: bool,
        fixed_steps: int | None,
        single_panel_per_cta: bool,
        always_evict_w: bool,
        pdl: bool = True,
    ):
        spec = _FC1_SPECS[seq_len]
        self.is_img3 = seq_len == IMG3_SEQ_LEN
        self.x_resident_stages = spec["x_resident_stages"]
        self.fixed_steps = fixed_steps
        self.single_panel_per_cta = single_panel_per_cta
        self.always_evict_w = always_evict_w
        super().__init__(
            2 * FFN_SIZE,
            HIDDEN_SIZE,
            seq_len=seq_len,
            token_tile=256,
            operand_stages=spec["operand_stages"],
            b_stages=spec["operand_stages"] + spec["x_resident_stages"],
            cluster_n=cluster_n,
            cluster_count=cluster_count,
            use_w_multicast=use_w_multicast,
            add_residual=False,
            epi_n=32,
            output_stages=6,
            epilogue_warps=8,
            output_type=cutlass.Float8E4M3FN,
            output_shape=(FFN_SIZE, seq_len),
            epilogue_channels=64,
            pdl=pdl,
        )

    @cute.jit
    def stage(
        self,
        mma, atom_a, a, atom_b, b, atom_d, out, accum_dequant_scale,
        cluster, epi, storage, shared_a, shared_b, shared_d,
        down_input_quant_inv_scale=None,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, bz = cute.arch.block_idx()
        bx = cute.arch.make_warp_uniform(bx)
        by = cute.arch.make_warp_uniform(by)
        bz = cute.arch.make_warp_uniform(bz)
        m_start, dyn_steps = self.cluster_schedule(bz)
        if cutlass.const_expr(self.fixed_steps is not None):
            num_steps = self.fixed_steps
        else:
            num_steps = dyn_steps

        ab, acc_pipe, tmem_barrier, tmem, thr_mma, acc_layout = self._init_two_cta_pipelines(
            mma, atom_a, atom_b, atom_d, cluster, storage, warp, bx,
        )

        if warp == self.epilogue_warps + 1:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            dst_a, src_a, dst_b, src_b = self._partition_ab(
                atom_a, a, atom_b, b, shared_a, shared_b, thr_mma,
            )
            if cutlass.const_expr(self.use_w_multicast):
                a_mcast_mask = cpasync.create_tma_multicast_mask(cluster, (bx, 0, by, 0), mcast_mode=2)
            w_policy = evict_first_policy()
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
            prev_n = cutlass.Int32(-1)
            for step in cutlass.range(num_steps, unroll=1):
                m_local, panel_n, is_evict = self.step_to_task(step, by, bz)
                m_pair = m_start + m_local
                if cutlass.const_expr(self.single_panel_per_cta):
                    reload_input = step == 0
                else:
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
                            if cutlass.const_expr(self.always_evict_w):
                                cute.copy(
                                    atom_a, src_a[None, m_pair, k], dst_a[None, state.index],
                                    tma_bar_ptr=barrier, mcast_mask=a_mcast_mask, cache_policy=w_policy,
                                )
                            else:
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
                for step in cutlass.range(num_steps, unroll=1):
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
                tid, warp, bx, by, bz, m_start, epi, num_steps, down_input_quant_inv_scale,
            )
            tmem_barrier.arrive_and_wait()
            tmem.free(pointer)

    @cute.jit
    def writeback(
        self,
        acc, shared_d, out, accum_dequant_scale, atom_d, acc_pipe,
        tid, warp, bx, by, bz, m_start, epi, num_steps, down_input_quant_inv_scale,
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
        tail_subtiles = (self.seq_len - (self.n_tiles - 1) * self.tile[1] + 31) // 32
        for step in cutlass.range(consumer, num_steps, 2, unroll=1):
            m_local, panel_n, _ = self.step_to_task(step, by, bz)
            m = cutlass.Int32(2) * (m_start + m_local) + bx
            subtiles = cutlass.Int32(self.tile[1] // 32)
            if panel_n == self.n_tiles - 1:
                subtiles = cutlass.Int32(tail_subtiles)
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
                        gelus[lane] = 0.5 * gates[lane] * (1.0 + tanh_approx(zs[lane]))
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
    """Main branch: W-multicast clusters covering M-pairs [0, 116) (img2) or [0, 104) (img3)."""

    def __init__(self, seq_len, pdl=True):
        spec = _FC1_SPECS[seq_len]
        is_img3 = seq_len == IMG3_SEQ_LEN
        super().__init__(
            seq_len,
            cluster_n=spec["main_cluster_n"],
            cluster_count=spec["main_cluster_count"],
            use_w_multicast=True,
            fixed_steps=52 if is_img3 else None,
            single_panel_per_cta=not is_img3,
            always_evict_w=not is_img3,
            pdl=pdl,
        )

    @cute.jit
    def cluster_schedule(self, bz):
        if cutlass.const_expr(self.is_img3):
            start = bz * cutlass.Int32(26)
            count = cutlass.Int32(52)
        else:
            # img2: 116 M-pairs across 3 clusters: 39, 39, 38.
            start = cutlass.Int32(0)
            count = cutlass.Int32(39)
            if bz == cutlass.Int32(1):
                start = cutlass.Int32(39)
            elif bz == cutlass.Int32(2):
                start = cutlass.Int32(78)
                count = cutlass.Int32(38)
        return start, count

    @cute.jit
    def step_to_task(self, step, by, bz):
        if cutlass.const_expr(self.is_img3):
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

            is_evict = cutlass.Int32(0)
            m_local = m_base + off
            if off >= chunk_len:
                is_evict = cutlass.Int32(1)
                m_local = m_base + (cutlass.Int32(2) * chunk_len - cutlass.Int32(1) - off)
            pg = (c + is_evict) % cutlass.Int32(2)
            panel_n = pg * cutlass.Int32(2) + by
        else:
            m_local = step
            panel_n = by
            is_evict = cutlass.Int32(1)
        return m_local, panel_n, is_evict


class FC1SideKernel(_FC1DualBaseKernel):
    """Side branch: (2, 1, 1) cluster(s) covering M-pairs [116, 128) (img2) or [104, 128) (img3)."""

    def __init__(self, seq_len, pdl=True):
        spec = _FC1_SPECS[seq_len]
        is_img3 = seq_len == IMG3_SEQ_LEN
        super().__init__(
            seq_len,
            cluster_n=1,
            cluster_count=spec["side_cluster_count"],
            use_w_multicast=False,
            fixed_steps=48 if is_img3 else 36,
            single_panel_per_cta=False,
            always_evict_w=False,
            pdl=pdl,
        )

    @cute.jit
    def cluster_schedule(self, bz):
        if cutlass.const_expr(self.is_img3):
            start = cutlass.Int32(104) + bz * cutlass.Int32(12)
            count = cutlass.Int32(48)
        else:
            start = cutlass.Int32(116)
            count = cutlass.Int32(36)
        return start, count

    @cute.jit
    def step_to_task(self, step, by, bz):
        if cutlass.const_expr(self.is_img3):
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
        else:
            # Panel-major snake across N0 (0..11) -> N1 (11..0) -> N2 (0..11, evict_first).
            p = step // cutlass.Int32(12)
            off = step % cutlass.Int32(12)
            m_local = off
            if p % cutlass.Int32(2) != cutlass.Int32(0):
                m_local = cutlass.Int32(11) - off
            panel_n = p
            is_evict = cutlass.Int32(0)
            if p == cutlass.Int32(2):
                is_evict = cutlass.Int32(1)
        return m_local, panel_n, is_evict


_plans = {}


def project_gate_up_geglu_quantize(x, weight, *, accum_dequant_scale, output_quant_inv_scale, out, pdl=True):
    """Dequantize paired Gate/Up branches with separate scales and write FP8 GeGLU."""
    seq_len = x.shape[0]
    key = (seq_len, x.device, pdl)
    if key not in _plans:
        main_plan = compile_linear(
            FC1MainKernel(seq_len, pdl=pdl),
            (x, weight, accum_dequant_scale, out, output_quant_inv_scale),
            fmad=False,
        )
        side_plan = compile_linear(
            FC1SideKernel(seq_len, pdl=pdl),
            (x, weight, accum_dequant_scale, out, output_quant_inv_scale),
            fmad=False,
        )
        _plans[key] = (main_plan, side_plan)
    main_plan, side_plan = _plans[key]
    run_dual_stream(main_plan, side_plan, x, weight, accum_dequant_scale, out, output_quant_inv_scale, device=x.device)

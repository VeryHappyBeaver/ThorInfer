# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""NVFP4 W4A4 streaming single-CTA GEMM base class and gated-residual projection for denoise O and FC2."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as blackwell
import cutlass.utils.blockscaled_layout as blockscaled
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import LayoutEnum

from optimized.denoise.src.constants import HIDDEN_SIZE, SUFFIX_TOKENS
from optimized.denoise.src.cute_utils import RN, WarpGroupBarrier, make_fake_tensor_like


class NVFP4LinearKernel:
    """Warp-specialized streaming single-CTA NVFP4 W4A4 GEMM base class (M=10->16, BK=256)."""

    def __init__(
        self,
        n: int,
        k: int,
        *,
        stages: int,
        tmem_load_type=cutlass.Float32,
        pdl: bool = True,
        early_ld_k: int = -1,
    ):
        self.n = n
        self.k = k
        self.m = SUFFIX_TOKENS
        self.m_padded = 16
        self.sf_vec_size = 16
        self.bk = 256
        self.tile = (128, 16, self.bk)
        self.tile_sfb = (128, 128, self.bk)
        self.n_tiles = self.n // 128
        self.stages = stages
        self.k_tiles = self.k // self.bk
        self.mma_inst_tile_k = self.bk // 64
        self.acc_cols = 16
        self.sfa_cols = 16
        self.sfb_cols = 16
        self.tmem_alloc_cols = 64
        self.tmem_load_type = tmem_load_type
        self.pdl = pdl
        self.early_ld_k = early_ld_k
        self.has_mma_commit_hook = False

    @cute.jit
    def make_output_view(self, out: cute.Tensor):
        return cute.make_tensor(
            out.iterator, cute.make_layout((self.n, self.m), stride=(1, self.n)),
        )

    @cute.jit
    def __call__(
        self,
        x_u8: cute.Tensor,
        w_u8: cute.Tensor,
        sfa_raw: cute.Tensor,
        sfb_raw: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
        epilogue_args,
    ):
        a = cute.make_tensor(
            cute.recast_ptr(w_u8.iterator, dtype=cutlass.Float4E2M1FN),
            cute.make_layout((self.n, self.k, 1), stride=(self.k, 1, self.n * self.k)),
        )
        b = cute.make_tensor(
            cute.recast_ptr(x_u8.iterator, dtype=cutlass.Float4E2M1FN),
            cute.make_layout((self.m_padded, self.k, 1), stride=(self.k, 1, self.m_padded * self.k)),
        )
        sfa = cute.make_tensor(sfa_raw.iterator, blockscaled.tile_atom_to_shape_SF(a.shape, self.sf_vec_size))
        sfb = cute.make_tensor(sfb_raw.iterator, blockscaled.tile_atom_to_shape_SF(b.shape, self.sf_vec_size))

        mma = blackwell.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            cutlass.Float8E4M3FN, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.tile[:2],
        )
        mma_sfb = blackwell.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            cutlass.Float8E4M3FN, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.tile_sfb[:2],
        )
        cluster = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        cluster_sfb = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma_sfb.thr_id.shape,))

        sa = blackwell.make_smem_layout_a(mma, self.tile, cutlass.Float4E2M1FN, self.stages)
        sb = blackwell.make_smem_layout_b(mma, self.tile, cutlass.Float4E2M1FN, self.stages)
        ssfa = blockscaled.make_smem_layout_sfa(mma, self.tile, self.sf_vec_size, self.stages)
        ssfb = blockscaled.make_smem_layout_sfb(mma, self.tile, self.sf_vec_size, self.stages)

        sa_1 = cute.slice_(sa, (None, None, None, 0))
        sb_1 = cute.slice_(sb, (None, None, None, 0))
        ssfa_1 = cute.slice_(ssfa, (None, None, None, 0))
        ssfb_1 = cute.slice_(ssfb, (None, None, None, 0))

        a_op = blackwell.cluster_shape_to_tma_atom_A((1, 1), mma.thr_id)
        b_op = blackwell.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id)
        sfb_op = blackwell.cluster_shape_to_tma_atom_SFB((1, 1), mma.thr_id)

        atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(a_op, a, sa_1, self.tile, mma, cluster.shape)
        atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(b_op, b, sb_1, self.tile, mma, cluster.shape)
        atom_sfa, tma_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, sfa, ssfa_1, self.tile, mma, cluster.shape, internal_type=cutlass.Int16,
        )
        atom_sfb, tma_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op, sfb, ssfb_1, self.tile_sfb, mma_sfb, cluster_sfb.shape, internal_type=cutlass.Int16,
        )
        tx_bytes = (
            cute.size_in_bytes(cutlass.Float4E2M1FN, sa_1)
            + cute.size_in_bytes(cutlass.Float4E2M1FN, sb_1)
            + cute.size_in_bytes(cutlass.Float8E4M3FN, ssfa_1)
            + cute.size_in_bytes(cutlass.Float8E4M3FN, ssfb_1)
        )
        out_view = self.make_output_view(out)

        self.kernel(
            mma, mma_sfb,
            atom_a, tma_a, atom_b, tma_b, atom_sfa, tma_sfa, atom_sfb, tma_sfb,
            out_view, cluster, sa, sb, ssfa, ssfb, tx_bytes, epilogue_args,
        ).launch(
            grid=(self.n_tiles, 1, 1),
            block=(192, 1, 1),
            cluster=(1, 1, 1),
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
        out: cute.Tensor,
        cluster: cute.Layout,
        sa: cute.ComposedLayout,
        sb: cute.ComposedLayout,
        ssfa: cute.Layout,
        ssfb: cute.Layout,
        tx_bytes: cutlass.Constexpr[int],
        epilogue_args,
    ):
        @cute.struct
        class Storage:
            operands: cute.struct.MemRange[cutlass.Int64, 2 * self.stages]
            acc_done: cutlass.Int64
            tmem_pointer: cutlass.Int32

        allocator = utils.SmemAllocator()
        storage = allocator.allocate(Storage)
        shared_a = allocator.allocate_tensor(cutlass.Float4E2M1FN, sa.outer, byte_alignment=128, swizzle=sa.inner)
        shared_b = allocator.allocate_tensor(cutlass.Float4E2M1FN, sb.outer, byte_alignment=128, swizzle=sb.inner)
        shared_sfa = allocator.allocate_tensor(cutlass.Float8E4M3FN, ssfa, byte_alignment=128)
        shared_sfb = allocator.allocate_tensor(cutlass.Float8E4M3FN, ssfb, byte_alignment=128)

        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_id, _, _ = cute.arch.block_idx()

        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operands.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_bytes,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        if tid == 0:
            cute.arch.mbarrier_init(storage.acc_done.ptr, 1)
            cute.arch.mbarrier_init_fence()

        barrier = WarpGroupBarrier(barrier_id=1, num_threads=160)
        tmem = utils.TmemAllocator(
            storage.tmem_pointer.ptr,
            barrier_for_retrieve=barrier,
            allocator_warp_id=0,
            is_two_cta=False,
            num_allocated_columns=0,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        thr_mma = mma.get_slice(0)
        thr_mma_sfb = mma_sfb.get_slice(0)
        acc_shape = mma.partition_shape_C(self.tile[:2])
        acc_layout = mma.make_fragment_C(cute.append(acc_shape, 1)).layout

        pipeline_init_wait(cluster_shape_mn=(1, 1))
        tmem.allocate(self.tmem_alloc_cols)
        tmem.relinquish_alloc_permit()
        if warp <= 4:
            tmem.wait_for_alloc()

        commit_args = self.prepare_commit(epilogue_args)

        # Warp 5: Streaming TMA producer over K (BK=256).
        if warp == 5:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(atom_sfa)
            cpasync.prefetch_descriptor(atom_sfb)

            ga = cute.local_tile(a, cute.slice_(self.tile, (None, 0, None)), (None, None, None))
            gb = cute.local_tile(b, cute.slice_(self.tile, (0, None, None)), (None, None, None))
            gsfa = cute.local_tile(sfa, cute.slice_(self.tile, (None, 0, None)), (None, None, None))
            gsfb = cute.local_tile(sfb, cute.slice_(self.tile_sfb, (0, None, None)), (None, None, None))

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

            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()

            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.producer_acquire(state)
                sig = ab.producer_get_barrier(state)
                cute.copy(atom_a, src_a[None, cta_id, k, 0], dst_a[None, state.index], tma_bar_ptr=sig)
                cute.copy(atom_b, src_b[None, 0, k, 0], dst_b[None, state.index], tma_bar_ptr=sig)
                cute.copy(atom_sfa, src_sfa[None, cta_id, k, 0], dst_sfa[None, state.index], tma_bar_ptr=sig)
                cute.copy(atom_sfb, src_sfb[None, 0, k, 0], dst_sfb[None, state.index], tma_bar_ptr=sig)
                state.advance()
            ab.producer_tail(state)

        # Warp 4: Block-scaled NVFP4 MMA consumer with early PDL dependent launch.
        if warp == 4:
            ra, rb = mma.make_fragment_A(shared_a), mma.make_fragment_B(shared_b)
            acc_ptr = tmem.retrieve_ptr(cutlass.Float32)
            acc = cute.make_tensor(acc_ptr, acc_layout)
            ssfa_1 = cute.slice_(ssfa, (None, None, None, 0))
            ssfb_1 = cute.slice_(ssfb, (None, None, None, 0))
            tCtSFA = cute.make_tensor(
                cute.recast_ptr(acc_ptr + self.acc_cols, dtype=cutlass.Float8E4M3FN),
                blockscaled.make_tmem_layout_sfa(mma, self.tile, self.sf_vec_size, ssfa_1),
            )
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(acc_ptr + self.acc_cols + self.sfa_cols, dtype=cutlass.Float8E4M3FN),
                blockscaled.make_tmem_layout_sfb(mma, self.tile, self.sf_vec_size, ssfb_1),
            )
            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), cutlass.Float8E4M3FN,
            )
            s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, cute.filter_zeros(tCtSFA))
            thr_sfa = s2t_sfa.get_slice(0)
            tCsSFA = tcgen05.get_s2t_smem_desc_tensor(s2t_sfa, thr_sfa.partition_S(cute.filter_zeros(shared_sfa)))
            tCtSFA_d = thr_sfa.partition_D(cute.filter_zeros(tCtSFA))
            s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, cute.filter_zeros(tCtSFB))
            thr_sfb = s2t_sfb.get_slice(0)
            tCsSFB = tcgen05.get_s2t_smem_desc_tensor(s2t_sfb, thr_sfb.partition_S(cute.filter_zeros(shared_sfb)))
            tCtSFB_d = thr_sfb.partition_D(cute.filter_zeros(tCtSFB))

            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            dst = acc[None, None, None, 0]
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for k in cutlass.range(self.k_tiles, unroll=1):
                ab.consumer_wait(read)
                cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, read.index)], tCtSFA_d)
                cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, read.index)], tCtSFB_d)
                for part in cutlass.range(self.mma_inst_tile_k, unroll_full=True):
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
                if cutlass.const_expr(self.pdl and self.early_ld_k >= 0):
                    if k == self.early_ld_k:
                        cute.arch.griddepcontrol_launch_dependents()
                read.advance()
            if cutlass.const_expr(self.pdl and self.early_ld_k < 0):
                cute.arch.griddepcontrol_launch_dependents()
            with cute.arch.elect_one():
                tcgen05.commit(storage.acc_done.ptr)
                if cutlass.const_expr(self.has_mma_commit_hook):
                    self.on_mma_commit(cta_id, commit_args)

        # Warps 0-3: Preload static parameters during MMA, overlap TMEM load with dynamic x_gs, then store.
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
            coords = thread.partition_D(cute.flat_divide(cute.make_identity_tensor(self.tile[:2]), epi))
            values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
            c_local = coords[None, None, None, 0, 0]

            extra = self.prepare_epilogue(c_local, cta_id, epilogue_args)
            cute.arch.mbarrier_wait(storage.acc_done.ptr, 0)
            # Zero-cost PDL acquire in epilogue warps before reading dynamic per-token x_gs from producer.
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            cute.copy(load, src[None, None, None, 0, 0, 0], values)
            dyn = self.load_dynamic_scales(c_local, epilogue_args)
            cute.arch.fence_view_async_tmem_load()
            self.store_epilogue(values, c_local, cta_id, extra, dyn, out, epilogue_args)

        WarpGroupBarrier(barrier_id=2, num_threads=192).arrive_and_wait()
        if warp < 4:
            tmem.free(tmem.retrieve_ptr(cutlass.Float32))

    @cute.jit
    def prepare_commit(self, epilogue_args):
        return None

    @cute.jit
    def on_mma_commit(self, cta_id, commit_args):
        pass

    @cute.jit
    def prepare_epilogue(self, c_local, cta_id, epilogue_args):
        return None

    @cute.jit
    def load_dynamic_scales(self, c_local, epilogue_args):
        return None


class ResidualNVFP4Kernel(NVFP4LinearKernel):
    """Grid=8 single-CTA NVFP4 W4A4 gated-residual projection (O: K=2048/s=5; FC2: K=4096/s=4)."""

    def __init__(self, k: int, *, stages: int, pdl: bool = True, early_ld_k: int = -1):
        super().__init__(
            HIDDEN_SIZE, k, stages=stages, tmem_load_type=cutlass.Float32,
            pdl=pdl, early_ld_k=early_ld_k,
        )

    @cute.jit
    def prepare_epilogue(self, c_local, cta_id, epilogue_args):
        w_gs, _, gate, residual = epilogue_args
        ch0, _ = c_local[0]
        col = cta_id * 128 + ch0
        w_sc_g = cute.math.mul(w_gs[col], gate[col].to(Float32), rounding=RN)
        prior = cute.make_rmem_tensor(cute.make_layout((self.m,)), Float32)
        for tok in cutlass.range_constexpr(self.m):
            prior[tok] = residual[tok, col].to(Float32)
        return w_sc_g, prior

    @cute.jit
    def load_dynamic_scales(self, c_local, epilogue_args):
        x_gs = epilogue_args[1]
        x_sc = cute.make_rmem_tensor(cute.make_layout((self.m,)), Float32)
        for tok in cutlass.range_constexpr(self.m):
            x_sc[tok] = x_gs[tok]
        return x_sc

    @cute.jit
    def store_epilogue(self, values, c_local, cta_id, extra, x_sc, out, epilogue_args):
        w_sc_g, prior = extra
        for i in cutlass.range_constexpr(cute.size(values)):
            ch, tok = c_local[i]
            if tok < self.m:
                branch = cute.math.mul(values[i], x_sc[tok], rounding=RN)
                updated = cute.math.fma(branch, w_sc_g, prior[tok], rounding=RN)
                out[cta_id * 128 + ch, tok] = updated.to(cutlass.BFloat16)


_residual_nvfp4_plans = {}


def project_gated_residual_nvfp4(
    x_fp4,
    weight_fp4,
    sfa,
    sfb,
    *,
    w_gs,
    x_gs,
    gate,
    residual,
    out,
    stages: int,
    pdl: bool = True,
    early_ld_k: int = -1,
):
    """Run NVFP4 W4A4 gated-residual projection (O: K=2048; FC2: K=4096) and write BF16 output."""
    k = weight_fp4.shape[1] * 2
    key = (k, x_fp4.device, int(stages), bool(pdl), int(early_ld_k))
    if key not in _residual_nvfp4_plans:
        k_obj = ResidualNVFP4Kernel(k, stages=int(stages), pdl=bool(pdl), early_ld_k=int(early_ld_k))
        epilogue_args = (
            make_fake_tensor_like(w_gs, cutlass.Float32),
            make_fake_tensor_like(x_gs, cutlass.Float32),
            make_fake_tensor_like(gate, cutlass.BFloat16),
            make_fake_tensor_like(residual, cutlass.BFloat16),
        )
        _residual_nvfp4_plans[key] = cute.compile(
            k_obj,
            make_fake_tensor_like(x_fp4, cutlass.Uint8, assumed_align=32),
            make_fake_tensor_like(weight_fp4, cutlass.Uint8, assumed_align=32),
            make_fake_tensor_like(sfa, cutlass.Float8E4M3FN),
            make_fake_tensor_like(sfb, cutlass.Float8E4M3FN),
            make_fake_tensor_like(out, cutlass.BFloat16),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            epilogue_args,
            options="--enable-tvm-ffi",
        )
    _residual_nvfp4_plans[key](
        x_fp4, weight_fp4, sfa, sfb, out, (w_gs, x_gs, gate, residual),
    )

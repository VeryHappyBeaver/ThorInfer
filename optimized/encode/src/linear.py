# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../THIRD_PARTY_NOTICES.txt

"""Shared CuTe GEMM operand builders, writeback helpers, and prefix tail writer for encode."""

import cutlass
from cutlass import Float32, Int32, const_expr
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
from cutlass.utils import LayoutEnum
import cutlass.utils.blackwell_helpers as blackwell

from optimized.encode.src.constants import EMBED_DIM, TOKENS_PER_IMAGE
from optimized.encode.src.cute_utils import WarpGroupBarrier, fp8x2, tanh_f32

_GELU_SQRT_2_OVER_PI = 0.7978845608028654
_GELU_CUBIC_COEFF = 0.035677408136300125  # sqrt(2/pi) * 0.044715


@cute.jit
def write_prefix_tail(args, tid, cta, ctas: cutlass.Constexpr, image_count: cutlass.Constexpr):
    """Embed language tokens scaled by sqrt(EMBED_DIM) and populate prefix pad/attention masks."""
    tokens, lang_mask, embedding, prefix, pad_mask, att_mask = args[image_count:]
    image_tokens = image_count * TOKENS_PER_IMAGE
    width = EMBED_DIM
    copy = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), embedding.element_type, num_bits_per_copy=128,
        ),
        cute.make_layout(128),
        cute.make_layout(128 // embedding.element_type.width),
    )
    thread = copy.get_slice(tid)
    for row in cutlass.range(cta, tokens.shape[1], ctas, unroll=1):
        token = tokens[0, row]
        # Preserve 4096-byte row alignment for vector copies.
        source = cute.make_tensor(
            embedding.iterator + cute.assume(token * width, divby=8), cute.make_layout(width),
        )
        target = cute.make_tensor(
            prefix.iterator + cute.assume((image_tokens + row) * width, divby=8),
            cute.make_layout(width),
        )
        src = thread.partition_S(source)
        dst = thread.partition_D(target)
        values = cute.make_rmem_tensor(src.shape, embedding.element_type)
        rounded = cute.make_rmem_tensor(src.shape, cutlass.BFloat16)
        cute.copy(copy, src, values)
        rounded.store(
            (values.load().to(cutlass.Float32) * cutlass.Float32(width ** 0.5)).to(cutlass.BFloat16)
        )
        cute.copy(copy, rounded, dst)
    for row in cutlass.range(cta * 128 + tid, image_tokens + tokens.shape[1], ctas * 128, unroll=1):
        valid = cutlass.Boolean(False)
        if const_expr(image_count == 2):
            if row < TOKENS_PER_IMAGE:
                valid = args[0][0]
            elif row < image_tokens:
                valid = args[1][0]
            else:
                valid = lang_mask[0, row - image_tokens]
        else:
            if row < TOKENS_PER_IMAGE:
                valid = args[0][0]
            elif row < 2 * TOKENS_PER_IMAGE:
                valid = args[1][0]
            elif row < image_tokens:
                valid = args[2][0]
            else:
                valid = lang_mask[0, row - image_tokens]
        pad_mask[0, row] = valid
        att_mask[0, row] = False


@cute.jit
def writeback_bf16_2cta(
    acc, shared_d, out, bias, dequant_scale, atom_d, acc_pipe,
    tid, warp, peer, panel, m_start, m_count, epi,
    *,
    output_layout: cutlass.Constexpr,
    s_major: cutlass.Constexpr,
    use_fma: cutlass.Constexpr,
    accumulator_stages: cutlass.Constexpr,
    output_stages: cutlass.Constexpr,
    channel_ctas_per_image: cutlass.Constexpr = 0,
):
    """Shared 2-CTA 4-subtile BF16 writeback for full-X resident QKV, O, and Projector kernels."""
    cta_tile = (64, 256, 128)
    acc_epi = cute.flat_divide(acc[((None, None), 0, 0, None)], epi)
    load_atom = blackwell.get_tmem_load_op(
        cta_tile, output_layout, cutlass.BFloat16, cutlass.Float32, epi, True,
    )
    load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
    thread = load.get_slice(tid)
    src_acc = thread.partition_S(acc_epi)
    coords = thread.partition_D(cute.flat_divide(cute.make_identity_tensor((64, 256)), epi))
    values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
    rounded = cute.make_rmem_tensor(values.shape, cutlass.BFloat16)
    store_atom = blackwell.get_smem_store_op(output_layout, cutlass.BFloat16, cutlass.Float32, load)
    store = cute.make_tiled_copy_D(store_atom, load)
    src_d = store.retile(rounded)
    dst_d = store.get_slice(tid).partition_D(shared_d)
    fence = WarpGroupBarrier(barrier_id=2, num_threads=128)
    stores = pipeline.PipelineTmaStore.create(
        num_stages=output_stages,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
    )
    read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, accumulator_stages)
    store_count = Int32(0)
    for ct in cutlass.range(m_count, unroll=1):
        cta_channel = (m_start + ct) * Int32(2) + peer
        if const_expr(s_major):
            out_row_tile = panel * Int32(channel_ctas_per_image) + cta_channel
            gd = cute.flat_divide(cute.local_tile(out, (64, 256), (out_row_tile, 0)), epi)
        else:
            gd = cute.flat_divide(cute.local_tile(out, (64, 256), (cta_channel, panel)), epi)
        tma_src, tma_dst = cpasync.tma_partition(
            atom_d, 0, cute.make_layout(1),
            cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2),
        )
        bv = cute.make_tensor(
            bias.iterator + cta_channel * 64, cute.make_layout((64, 256), stride=(1, 0)),
        )
        sv = cute.make_tensor(
            dequant_scale.iterator + cta_channel * 64, cute.make_layout((64, 256), stride=(1, 0)),
        )
        gb = thread.partition_D(cute.flat_divide(bv, epi))[None, None, None, 0, 0]
        gs = thread.partition_D(cute.flat_divide(sv, epi))[None, None, None, 0, 0]
        rb = cute.make_rmem_tensor(gb.layout, bias.element_type)
        rs = cute.make_rmem_tensor(gs.layout, dequant_scale.element_type)
        cute.autovec_copy(cute.filter_zeros(gb), cute.filter_zeros(rb))
        cute.autovec_copy(cute.filter_zeros(gs), cute.filter_zeros(rs))
        # Pre-convert per-channel scale and bias once per M-tile before draining subtiles.
        rb_f = cute.make_rmem_tensor(gb.layout, cutlass.Float32)
        rs_f = cute.make_rmem_tensor(gs.layout, cutlass.Float32)
        rb_in, rb_out = cute.filter_zeros(rb), cute.filter_zeros(rb_f)
        rs_in, rs_out = cute.filter_zeros(rs), cute.filter_zeros(rs_f)
        for j in cutlass.range_constexpr(cute.size(rs_out)):
            rb_out[j] = rb_in[j].to(cutlass.Float32)
            rs_out[j] = rs_in[j].to(cutlass.Float32)

        acc_pipe.consumer_wait(read)
        for subtile in cutlass.range_constexpr(4):
            cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
            if subtile == 3:
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_pipe.consumer_release(read)
            for i in cutlass.range_constexpr(cute.size(values) // 2):
                if const_expr(use_fma):
                    p0, p1 = cute.arch.fma_packed_f32x2(
                        (values[2 * i], values[2 * i + 1]),
                        (rs_f[2 * i], rs_f[2 * i + 1]),
                        (rb_f[2 * i], rb_f[2 * i + 1]),
                        rnd="rn",
                    )
                else:
                    # Preserve exact mul + add FP32 rounding before BF16 for bitwise parity.
                    p0, p1 = cute.arch.mul_packed_f32x2(
                        (values[2 * i], values[2 * i + 1]),
                        (rs_f[2 * i], rs_f[2 * i + 1]),
                    )
                    p0, p1 = cute.arch.add_packed_f32x2(
                        (p0, p1),
                        (rb_f[2 * i], rb_f[2 * i + 1]),
                    )
                rounded[2 * i] = p0.to(cutlass.BFloat16)
                rounded[2 * i + 1] = p1.to(cutlass.BFloat16)
            slot = store_count % output_stages
            if store_count >= output_stages:
                if warp == 0:
                    stores.producer_acquire()
                fence.arrive_and_wait()
            cute.copy(store, src_d, dst_d[None, None, None, slot])
            cute.arch.fence_proxy("async.shared", space="cta")
            fence.arrive_and_wait()
            if warp == 0:
                cute.copy(atom_d, tma_src[None, slot], tma_dst[None, 0, subtile])
                stores.producer_commit()
            store_count += 1
        read.advance()
    if warp == 0:
        stores.producer_tail()


@cute.jit
def gelu_requantize_subtile(values, rounded_pairs, rs_u, rb_u, k1, k2, batch: cutlass.Constexpr):
    """Exact rescaled 5-op batched tanh-GELU + FP8 packing across MUFU.TANH latency."""
    n_elem = cute.size(values)
    u_buf = cute.make_rmem_tensor((batch,), cutlass.Float32)
    z_buf = cute.make_rmem_tensor((batch,), cutlass.Float32)
    for blk in cutlass.range_constexpr(n_elem // batch):
        base = blk * batch
        for j in cutlass.range_constexpr(batch // 2):
            idx = base + 2 * j
            u0, u1 = cute.arch.fma_packed_f32x2(
                (values[idx], values[idx + 1]),
                (rs_u[idx], rs_u[idx + 1]),
                (rb_u[idx], rb_u[idx + 1]),
                rnd="rn",
            )
            u_buf[2 * j] = u0
            u_buf[2 * j + 1] = u1
            z_buf[2 * j] = u0 * (u0 * u0 * k2 + k1)
            z_buf[2 * j + 1] = u1 * (u1 * u1 * k2 + k1)
        for j in cutlass.range_constexpr(batch):
            z_buf[j] = tanh_f32(z_buf[j])
        for j in cutlass.range_constexpr(batch // 2):
            u0, u1 = u_buf[2 * j], u_buf[2 * j + 1]
            rounded_pairs[blk * (batch // 2) + j] = fp8x2(
                u0 * z_buf[2 * j] + u0, u1 * z_buf[2 * j + 1] + u1,
            )


class LinearKernel:
    """Shared GEMM operand builder and FC1 epilogue; subclasses own the CTA schedule."""

    @cute.jit
    def make_operands(
        self, x: cute.Tensor, weight: cute.Tensor, out: cute.Tensor, epi: cute.Tile,
    ):
        mma = blackwell.make_trivial_tiled_mma(
            x.element_type,
            x.element_type,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.TWO if self.cluster_m == 2 else tcgen05.CtaGroup.ONE,
            self.tile[:2],
        )
        cluster = cute.tiled_divide(
            cute.make_layout((self.cluster_m, self.cluster_n, 1)), (mma.thr_id.shape,),
        )
        sa = blackwell.make_smem_layout_a(mma, self.tile, x.element_type, self.ab_stages)
        sb = blackwell.make_smem_layout_b(mma, self.tile, x.element_type, self.input_stages)
        sd = blackwell.make_smem_layout_epi(
            self.output_type, self.output_layout, epi, self.output_stages,
        )
        atom_a, ta = cute.nvgpu.make_tiled_tma_atom_A(
            blackwell.cluster_shape_to_tma_atom_A((self.cluster_m, self.cluster_n), mma.thr_id),
            weight,
            cute.select(sa, mode=[0, 1, 2]),
            self.tile,
            mma,
            cluster.shape,
        )
        atom_b, tb = cute.nvgpu.make_tiled_tma_atom_B(
            blackwell.cluster_shape_to_tma_atom_B((self.cluster_m, self.cluster_n), mma.thr_id),
            x,
            cute.select(sb, mode=[0, 1, 2]),
            self.tile,
            mma,
            cluster.shape,
        )
        out = cute.make_tensor(
            out.iterator, cute.make_layout((self.n, self.image_tokens), stride=(1, self.n)),
        )
        op = (
            cpasync.CopyReduceBulkTensorTileS2GOp(cpasync.ReductionOp.ADD)
            if self.add_residual
            else cpasync.CopyBulkTensorTileS2GOp()
        )
        atom_d, td = cpasync.make_tiled_tma_atom(
            op, out, cute.slice_(sd, (None, None, 0)),
            cute.composition(cute.make_identity_layout(out.shape), epi),
        )
        return mma, atom_a, ta, atom_b, tb, atom_d, td, cluster, sa, sb, sd

    @cute.jit
    def writeback_fc1_gelu(
        self, acc, shared_d, out, bias, dequant_scale, output_inv_scale, atom_d,
        acc_pipe, tid, warp, peer, group, epi,
    ):
        """Dual-warpgroup FP8 tanh-GELU writeback shared by img2 and img3 FC1 kernels."""
        consumer = cute.arch.make_warp_uniform(warp // 4)
        warp_in_group = cute.arch.make_warp_uniform(warp % 4)
        acc_epi = cute.flat_divide(acc[((None, None), 0, 0, None)], epi)
        load_atom = blackwell.get_tmem_load_op(
            self.cta_tile, LayoutEnum.COL_MAJOR, self.output_type, cutlass.Float32, epi, True,
        )
        load = tcgen05.make_tmem_copy(load_atom, acc_epi[None, None, 0, 0, 0])
        thread = load.get_slice(tid % 128)
        src_acc = thread.partition_S(acc_epi)
        coords = thread.partition_D(
            cute.flat_divide(cute.make_identity_tensor(self.cta_tile[:2]), epi),
        )
        values = cute.make_rmem_tensor(coords[None, None, None, 0, 0].shape, cutlass.Float32)
        rounded = cute.make_rmem_tensor(values.shape, self.output_type)
        rounded_pairs = cute.recast_tensor(rounded, cutlass.Uint16)
        store_atom = blackwell.get_smem_store_op(
            LayoutEnum.COL_MAJOR, self.output_type, cutlass.Float32, load,
        )
        store = cute.make_tiled_copy_D(store_atom, load)
        src_d = store.retile(rounded)
        dst_d = store.get_slice(tid % 128).partition_D(shared_d)
        fence = WarpGroupBarrier(barrier_id=2 + consumer, num_threads=128)
        stores = pipeline.PipelineTmaStore.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        )
        read = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.accumulator_stages,
        )
        if consumer == 1:
            read.advance()
        store_count = Int32(0)
        half_inv = Float32(0.5) * output_inv_scale[0]
        inv_half_inv = Float32(1.0) / half_inv
        k1 = Float32(_GELU_SQRT_2_OVER_PI) * inv_half_inv
        k2 = Float32(_GELU_CUBIC_COEFF) * (inv_half_inv * inv_half_inv * inv_half_inv)

        num_local = self.local_task_count(group)
        for local in cutlass.range(consumer, num_local, 2, unroll=1):
            m, n = self.tile_coordinates(group, local)
            cta_m = m * Int32(2) + peer
            gd = cute.flat_divide(cute.local_tile(out, (64, 256), (cta_m, n)), epi)
            tma_src, tma_dst = cpasync.tma_partition(
                atom_d, 0, cute.make_layout(1),
                cute.group_modes(shared_d, 0, 2), cute.group_modes(gd, 0, 2),
            )
            offset = cta_m * 64
            layout = cute.make_layout((64, 256), stride=(1, 0))
            bv = cute.make_tensor(bias.iterator + offset, layout)
            sv = cute.make_tensor(dequant_scale.iterator + offset, layout)
            gb = thread.partition_D(cute.flat_divide(bv, epi))
            gs = thread.partition_D(cute.flat_divide(sv, epi))
            rb = cute.make_rmem_tensor(gb[None, None, None, 0, 0].layout, bias.element_type)
            rs = cute.make_rmem_tensor(gs[None, None, None, 0, 0].layout, dequant_scale.element_type)
            cute.autovec_copy(cute.filter_zeros(gb[None, None, None, 0, 0]), cute.filter_zeros(rb))
            cute.autovec_copy(cute.filter_zeros(gs[None, None, None, 0, 0]), cute.filter_zeros(rs))
            # Pre-scale per-channel bias/dequant once per tile while waiting on TMEM.
            rb_u = cute.make_rmem_tensor(gb[None, None, None, 0, 0].layout, cutlass.Float32)
            rs_u = cute.make_rmem_tensor(gs[None, None, None, 0, 0].layout, cutlass.Float32)
            rb_f, rs_f = cute.filter_zeros(rb), cute.filter_zeros(rs)
            rb_uf, rs_uf = cute.filter_zeros(rb_u), cute.filter_zeros(rs_u)
            for j in cutlass.range_constexpr(cute.size(rb_uf)):
                rb_uf[j] = rb_f[j].to(cutlass.Float32) * half_inv
                rs_uf[j] = rs_f[j].to(cutlass.Float32) * half_inv

            acc_pipe.consumer_wait(read)
            for subtile in cutlass.range(2, unroll=1):
                cute.copy(load, src_acc[None, None, None, 0, subtile, read.index], values)
                if subtile == 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(read)
                gelu_requantize_subtile(values, rounded_pairs, rs_u, rb_u, k1, k2, self.gelu_batch)
                if store_count >= 1:
                    if warp_in_group == 0:
                        stores.producer_acquire()
                    fence.arrive_and_wait()
                cute.copy(store, src_d, dst_d[None, None, None, consumer])
                cute.arch.fence_proxy("async.shared", space="cta")
                fence.arrive_and_wait()
                if warp_in_group == 0:
                    cute.copy(atom_d, tma_src[None, consumer], tma_dst[None, 0, subtile])
                    stores.producer_commit()
                store_count += 1
            read.advance()
            read.advance()
        if warp_in_group == 0:
            stores.producer_tail()

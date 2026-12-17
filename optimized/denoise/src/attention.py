# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""Shared split-KV joint FP8 attention over 256-key tiles (precision-agnostic merge handled per backend)."""

from dataclasses import dataclass

import torch
import triton
from triton.backends.nvidia.driver import make_tensordesc_arg
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from optimized.denoise.src import constants

SUFFIX_TOKENS = gl.constexpr(constants.SUFFIX_TOKENS)
QUERY_ROWS = gl.constexpr(constants.QUERY_ROWS)
PARTIAL_WIDTH = gl.constexpr(constants.PARTIAL_WIDTH)
MAX_OFFSET = gl.constexpr(constants.HEAD_DIM)
SUM_OFFSET = gl.constexpr(constants.HEAD_DIM + 1)
JOINT_QUERY_TILES = gl.constexpr(constants.QUERY_ROWS // 16)
GATE_UP_PREFETCH_START_ROW = gl.constexpr(constants.FC1_PREFETCH_START_KB)
GATE_UP_ROW_BYTES = gl.constexpr(1024)


@g.jit
def exp_ftz(x):
    return gl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;", constraints="=f,f",
        args=[x * 1.4426950408889634], dtype=gl.float32,
        is_pure=True, pack=1,
    )


@g.jit
def _load_split_kv(KP, VP, k, v, k_ready, v_ready, pv_done, PDL: gl.constexpr, KV_SPLITS: gl.constexpr):
    split = gl.program_id(2)
    # Only the final split reads suffix KV written by QKV; earlier splits read static prefix KV.
    if PDL:
        if split == KV_SPLITS - 1:
            split = gl.inline_asm_elementwise(
                "griddepcontrol.wait; mov.u32 $0, $1;", "=r,r,~{memory}", [split],
                dtype=gl.int32, is_pure=False, pack=1,
            )
    start = split * 256
    mbarrier.expect(k_ready, 256 * 256)
    tma.async_copy_global_to_shared(KP, [start, 0], k_ready, k)
    mbarrier.expect(v_ready, 256 * 256)
    tma.async_copy_global_to_shared(VP, [0, start], v_ready, v)
    # Keep TMA operands live through the final MMA.
    mbarrier.wait(pv_done, 0)


@g.jit
def _prefetch_gate_up_rows(GateUpWeight, first, last):
    gl.inline_asm_elementwise(
        "{ .reg .u32 lane; .reg .pred p; mov.u32 lane, %laneid; setp.eq.u32 p, lane, 0; @p cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }",
        constraints="=r,l,r",
        args=[GateUpWeight + first * GATE_UP_ROW_BYTES, (last - first) * GATE_UP_ROW_BYTES],
        dtype=gl.int32, is_pure=False, pack=1,
    )


@g.jit
def _issue_split_mma(
    GateUpWeight, q, k, v, p, qk, pv, q_ready, k_ready, v_ready, qk_done, p_ready, pv_done,
    PREFETCH: gl.constexpr, KV_SPLITS: gl.constexpr, GATE_UP_PREFETCH_ROWS: gl.constexpr,
):
    mbarrier.wait(k_ready, 0)
    mbarrier.wait(q_ready, 0)
    bw.tcgen05_mma(k, q.permute((1, 0)), qk, use_acc=False, mbarriers=[qk_done])
    if PREFETCH:
        cta_count: gl.constexpr = JOINT_QUERY_TILES * KV_SPLITS
        cid = gl.program_id(0) + JOINT_QUERY_TILES * gl.program_id(2)
        first = GATE_UP_PREFETCH_START_ROW + cid * GATE_UP_PREFETCH_ROWS // cta_count
        last = GATE_UP_PREFETCH_START_ROW + (cid + 1) * GATE_UP_PREFETCH_ROWS // cta_count
        middle = (first + last) // 2
        _prefetch_gate_up_rows(GateUpWeight, first, middle)
    mbarrier.wait(v_ready, 0)
    mbarrier.wait(p_ready, 0)
    bw.tcgen05_mma(v, p.permute((1, 0)), pv, use_acc=False, mbarriers=[pv_done])
    if PREFETCH:
        _prefetch_gate_up_rows(GateUpWeight, middle, last)


@g.jit
def _write_split_state(
    Q8, Mask, ScoreScale, PVScale, Partial, q, p, qk, pv, q_ready, qk_done, p_ready, pv_done,
    PDL: gl.constexpr, PREFIX_TOKENS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    tm: gl.constexpr = bw.TensorMemoryLayout([128, 16], col_stride=1)
    regs: gl.constexpr = bw.get_tmem_reg_layout(gl.float32, [256, 16], tm, 4)
    split = gl.program_id(2)
    cols = gl.arange(0, 256, layout=gl.SliceLayout(0, layout))
    keys = split * 256 + cols
    # Preload read-only scales and prefix mask before PDL wait.
    score_scale = gl.load(ScoreScale)
    pv_scale = gl.load(PVScale)
    valid = (
        gl.load(Mask + keys, keys < PREFIX_TOKENS, False)
        | ((keys >= PREFIX_TOKENS) & (keys < PREFIX_TOKENS + SUFFIX_TOKENS))
    )
    tile = gl.program_id(0)
    if PDL:
        tile = gl.inline_asm_elementwise(
            "griddepcontrol.wait; mov.u32 $0, $1;", "=r,r,~{memory}", [tile],
            dtype=gl.int32, is_pure=False, pack=1,
        )
    rows = tile * 16 + gl.arange(0, 16, layout=gl.SliceLayout(1, layout))
    q.store(gl.load(Q8 + rows[:, None] * 256 + cols[None, :]))
    bw.fence_async_shared()
    mbarrier.arrive(q_ready)

    mbarrier.wait(qk_done, 0)
    scores = gl.convert_layout(qk.load(regs).trans(), layout)
    scores = scores * score_scale
    scores = gl.where(valid[None, :], scores, -float('inf'))
    row_max = gl.max(scores, 1)
    # Empty split: max=-inf, both sums zero.
    exp_values = gl.where(valid[None, :], exp_ftz(scores - row_max[:, None]), 0.0)
    p.store((exp_values * 448.0).to(gl.float8e4nv))
    bw.fence_async_shared()
    mbarrier.arrive(p_ready)
    total = gl.sum(exp_values, 1)
    if PDL:
        gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1,
        )
    mbarrier.wait(pv_done, 0)
    weighted_values = gl.convert_layout(pv.load(regs).trans(), layout) * pv_scale
    base = (split * QUERY_ROWS + rows) * PARTIAL_WIDTH
    gl.store(Partial + base[:, None] + cols[None, :], weighted_values)
    gl.store(Partial + base + MAX_OFFSET, row_max)
    gl.store(Partial + base + SUM_OFFSET, total)


@g.jit
def _joint_attention_kernel(
    GateUpWeight, Q8, KP, VP, Mask, ScoreScale, PVScale, Partial,
    PDL: gl.constexpr, L2_PREFETCH: gl.constexpr, PREFIX_TOKENS: gl.constexpr, KV_SPLITS: gl.constexpr,
    GATE_UP_PREFETCH_ROWS: gl.constexpr,
):
    mma: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
    tm: gl.constexpr = bw.TensorMemoryLayout([128, 16], col_stride=1)
    q = gl.allocate_shared_memory(gl.float8e4nv, [16, 256], mma)
    k = gl.allocate_shared_memory(gl.float8e4nv, [256, 256], mma)
    v = gl.allocate_shared_memory(gl.float8e4nv, [256, 256], mma)
    p = gl.allocate_shared_memory(gl.float8e4nv, [16, 256], mma)
    qk = bw.allocate_tensor_memory(gl.float32, [256, 16], tm)
    pv = bw.allocate_tensor_memory(gl.float32, [256, 16], tm)
    q_ready = mbarrier.allocate_mbarrier()
    k_ready = mbarrier.allocate_mbarrier()
    v_ready = mbarrier.allocate_mbarrier()
    qk_done = mbarrier.allocate_mbarrier()
    p_ready = mbarrier.allocate_mbarrier()
    pv_done = mbarrier.allocate_mbarrier()
    mbarrier.init(q_ready, count=1)
    mbarrier.init(k_ready, count=1)
    mbarrier.init(v_ready, count=1)
    mbarrier.init(qk_done, count=1)
    mbarrier.init(p_ready, count=1)
    mbarrier.init(pv_done, count=1)
    gl.warp_specialize([
        (_write_split_state, (
            Q8, Mask, ScoreScale, PVScale, Partial, q, p, qk, pv, q_ready, qk_done, p_ready, pv_done,
            PDL, PREFIX_TOKENS,
        )),
        (_load_split_kv, (KP, VP, k, v, k_ready, v_ready, pv_done, PDL, KV_SPLITS)),
        (_issue_split_mma, (
            GateUpWeight, q, k, v, p, qk, pv, q_ready, k_ready, v_ready, qk_done, p_ready, pv_done,
            L2_PREFETCH, KV_SPLITS, GATE_UP_PREFETCH_ROWS,
        )),
    ], [1, 1])


_joint_plans = {}


@dataclass
class JointKV:
    """Per-layer KV views and address-bound TMA descriptors."""
    key_fp8: torch.Tensor
    value_fp8: torch.Tensor
    key_descriptor: TensorDescriptor
    value_descriptor: TensorDescriptor
    key_tma_arg: object = None
    value_tma_arg: object = None


def make_joint_kv(key_fp8, value_fp8):
    layout = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=8, rank=2,
    )
    key_descriptor = TensorDescriptor(
        key_fp8, list(key_fp8.shape), list(key_fp8.stride()), [256, 256], layout,
    )
    value_descriptor = TensorDescriptor(
        value_fp8, list(value_fp8.shape), list(value_fp8.stride()), [256, 256], layout,
    )
    return JointKV(key_fp8, value_fp8, key_descriptor, value_descriptor)


def launch_preencoded_kernel(kernel, grid, args):
    """Launch a warmed-up Triton/Gluon kernel with pre-encoded TMA descriptors."""
    launcher = kernel.run
    md = kernel.metadata
    assert md.global_scratch_size == 0 and md.profile_scratch_size == 0
    triton.runtime.driver.active.utils.launch(
        *grid, torch.cuda.current_stream().cuda_stream, kernel.function,
        md.launch_cooperative_grid, md.launch_pdl, kernel.packed_metadata,
        None, None, None, None, None,
        launcher.arg_annotations, launcher.kernel_signature, args,
    )


def joint_attention_split(
    query_fp8, joint_kv, mask, *,
    score_scale, pv_dequant_scale, split_partials, gate_up_weight,
    prefix_tokens, kv_splits, gate_up_prefetch_rows, l2_prefetch=True, pdl=True,
):
    """Attend over prefix and suffix KV into split_partials, with complementary FC1 L2 prefetch."""
    joint_grid = (constants.QUERY_ROWS // 16, 1, kv_splits)
    key = (
        prefix_tokens, kv_splits, int(gate_up_prefetch_rows), gate_up_weight.dtype,
        query_fp8.device, pdl, l2_prefetch,
    )
    if key not in _joint_plans:
        main = _joint_attention_kernel.warmup(
            gate_up_weight, query_fp8, joint_kv.key_descriptor, joint_kv.value_descriptor,
            mask, score_scale, pv_dequant_scale, split_partials,
            pdl, l2_prefetch, prefix_tokens, kv_splits, int(gate_up_prefetch_rows),
            grid=joint_grid, num_warps=4, enable_fp_fusion=False, launch_pdl=pdl,
        )
        main._init_handles()
        _joint_plans[key] = main
    main = _joint_plans[key]
    metadata = main.metadata.tensordesc_meta
    if joint_kv.key_tma_arg is None:
        joint_kv.key_tma_arg = make_tensordesc_arg(joint_kv.key_descriptor, metadata[0])
    if joint_kv.value_tma_arg is None:
        joint_kv.value_tma_arg = make_tensordesc_arg(joint_kv.value_descriptor, metadata[1])
    launch_preencoded_kernel(main, joint_grid, (
        gate_up_weight, query_fp8, *joint_kv.key_tma_arg, *joint_kv.value_tma_arg, mask,
        score_scale, pv_dequant_scale, split_partials,
        pdl, l2_prefetch, prefix_tokens, kv_splits, int(gate_up_prefetch_rows),
    ))

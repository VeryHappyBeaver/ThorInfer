# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Unified dual-stream FP8 QKV projection kernels parameterized by sequence length (img2 / img3)."""

import cutlass
import cutlass.cute as cute

from optimized.prefill.src.constants import (
    HIDDEN_SIZE,
    IMG2_SEQ_LEN,
    IMG3_SEQ_LEN,
    QKV_OUT_SIZE,
)
from optimized.prefill.src.cute_utils import run_dual_stream
from optimized.prefill.src.fp8.linear import SegmentedFP8Kernel, compile_linear

_QKV_SPECS = {
    IMG2_SEQ_LEN: dict(
        token_tile=240,
        operand_stages=7,
        epi_n=16,
        output_stages=2,
        main_cluster_n=3,
        main_cluster_count=3,
        side_cluster_count=1,
        num_segments=3,
        main_evict_mode="always",
        main_scale_mode="per_segment",
    ),
    IMG3_SEQ_LEN: dict(
        token_tile=256,
        operand_stages=6,
        epi_n=32,
        output_stages=3,
        main_cluster_n=2,
        main_cluster_count=4,
        side_cluster_count=2,
        num_segments=4,
        main_evict_mode="never",
        main_scale_mode="zero",
    ),
}


class QKVMainKernel(SegmentedFP8Kernel):
    """Main branch: W-multicast clusters covering Q (and K for img2) across token panels.

    - img2 (SEQ_LEN=712, BN=240, ab_stages=7, epi_n=16, output_stages=2):
      (2, 3, 1) x 3 clusters (18 SMs), bz=0..2 cover W0..2 / W3..5 / W6..8 with 3-way W multicast
      and L2::evict_first(W).
    - img3 (SEQ_LEN=968, BN=256, ab_stages=6, epi_n=32, output_stages=3):
      (2, 2, 1) x 4 clusters (16 SMs), twin clusters bz=0/1 cover W0..W3 and bz=2/3 cover W4..W7
      with 2-way W multicast and twin-cluster L2 W sharing.
    """

    def __init__(self, seq_len, pdl=True):
        spec = _QKV_SPECS[seq_len]
        self.is_img3 = seq_len == IMG3_SEQ_LEN
        super().__init__(
            QKV_OUT_SIZE,
            HIDDEN_SIZE,
            seq_len=seq_len,
            token_tile=spec["token_tile"],
            operand_stages=spec["operand_stages"],
            cluster_n=spec["main_cluster_n"],
            cluster_count=spec["main_cluster_count"],
            use_w_multicast=True,
            add_residual=False,
            epi_n=spec["epi_n"],
            output_stages=spec["output_stages"],
            fixed_num_segments=spec["num_segments"],
            early_pdl_launch=False,
            evict_mode=spec["main_evict_mode"],
            has_k_offset=False,
            has_snake_k=False,
            scale_mode=spec["main_scale_mode"],
            panel_fixed_per_cta=True,
            pdl=pdl,
        )

    @cute.jit
    def cta_panel(self, by, bz):
        if cutlass.const_expr(self.is_img3):
            panel = cutlass.Int32(2) * (bz % cutlass.Int32(2)) + by
        else:
            panel = by
        return panel

    @cute.jit
    def segment_k_len(self, bz, seg):
        return self.k_tiles

    @cute.jit
    def segment_scale_index(self, m_pair):
        scale_index = cutlass.Int32(0)
        if m_pair == cutlass.Int32(8):
            scale_index = cutlass.Int32(1)
        return scale_index

    @cute.jit
    def writeback_coords(self, by, bz, seg):
        if cutlass.const_expr(self.is_img3):
            m_pair = cutlass.Int32(4) * (bz // cutlass.Int32(2)) + seg
            panel = cutlass.Int32(2) * (bz % cutlass.Int32(2)) + by
        else:
            m_pair = cutlass.Int32(3) * bz + seg
            panel = by
        return m_pair, panel

    @cute.jit
    def segment_task(self, by, bz, seg):
        m_pair, panel = self.writeback_coords(by, bz, seg)
        return m_pair, panel, cutlass.Int32(0), self.k_tiles, cutlass.Int32(0), cutlass.Int32(1)


class QKVSideKernel(SegmentedFP8Kernel):
    """Side branch: (2, 1, 1) cluster(s) covering V (img2: W9) or K/V (img3: W8, W9) across all panels."""

    def __init__(self, seq_len, pdl=True):
        spec = _QKV_SPECS[seq_len]
        self.is_img3 = seq_len == IMG3_SEQ_LEN
        super().__init__(
            QKV_OUT_SIZE,
            HIDDEN_SIZE,
            seq_len=seq_len,
            token_tile=spec["token_tile"],
            operand_stages=spec["operand_stages"],
            cluster_n=1,
            cluster_count=spec["side_cluster_count"],
            use_w_multicast=False,
            add_residual=False,
            epi_n=spec["epi_n"],
            output_stages=spec["output_stages"],
            fixed_num_segments=spec["num_segments"],
            early_pdl_launch=False,
            evict_mode="dynamic",
            has_k_offset=False,
            has_snake_k=False,
            scale_mode="per_cta",
            panel_fixed_per_cta=False,
            pdl=pdl,
        )

    @cute.jit
    def cta_scale_index(self, bz):
        if cutlass.const_expr(self.is_img3):
            idx = cutlass.Int32(1) + bz
        else:
            idx = cutlass.Int32(2)
        return idx

    @cute.jit
    def segment_k_len(self, bz, seg):
        return self.k_tiles

    @cute.jit
    def writeback_coords(self, by, bz, seg):
        if cutlass.const_expr(self.is_img3):
            m_pair = cutlass.Int32(8) + bz
        else:
            m_pair = cutlass.Int32(9)
        return m_pair, seg

    @cute.jit
    def segment_task(self, by, bz, seg):
        m_pair, panel = self.writeback_coords(by, bz, seg)
        evict_w = cutlass.Int32(0)
        if panel == cutlass.Int32(self.n_tiles - 1):
            evict_w = cutlass.Int32(1)
        return m_pair, panel, cutlass.Int32(0), self.k_tiles, cutlass.Int32(0), evict_w


_plans = {}


def project_qkv(x, weight, *, accum_dequant_scale, out, pdl=True):
    """FP8 Q/K/V projection with per-branch scales and BF16 output."""
    seq_len = x.shape[0]
    key = (seq_len, x.device, pdl)
    if key not in _plans:
        main_plan = compile_linear(
            QKVMainKernel(seq_len, pdl=pdl), (x, weight, accum_dequant_scale, out), fmad=True,
        )
        side_plan = compile_linear(
            QKVSideKernel(seq_len, pdl=pdl), (x, weight, accum_dequant_scale, out), fmad=True,
        )
        _plans[key] = (main_plan, side_plan)
    main_plan, side_plan = _plans[key]
    run_dual_stream(main_plan, side_plan, x, weight, accum_dequant_scale, out, device=x.device)

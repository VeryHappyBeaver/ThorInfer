# Modifications Copyright (c) 2026 JL Zhan.
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# See ../../../THIRD_PARTY_NOTICES.txt

"""Unified dual-stream FP8 attention O projection (+ residual) parameterized by sequence length (img2 / img3)."""

import cutlass
import cutlass.cute as cute

from optimized.prefill.src.constants import HIDDEN_SIZE, IMG2_SEQ_LEN, IMG3_SEQ_LEN
from optimized.prefill.src.cute_utils import run_dual_stream
from optimized.prefill.src.fp8.linear import SegmentedFP8Kernel, compile_linear

_O_SPECS = {
    IMG2_SEQ_LEN: dict(
        token_tile=240,
        epi_n=16,
        main_cluster_n=3,
        main_cluster_count=3,
        side_cluster_count=1,
        num_segments=3,
        side_k_beg=4,
        side_k_len=12,
    ),
    IMG3_SEQ_LEN: dict(
        token_tile=256,
        epi_n=32,
        main_cluster_n=2,
        main_cluster_count=4,
        side_cluster_count=2,
        num_segments=4,
        side_k_beg=5,
        side_k_len=11,
    ),
}


class OMainKernel(SegmentedFP8Kernel):
    """Main branch: W-multicast Stream-K clusters with early PDL launch for post-LN overlap.

    - img2 (SEQ_LEN=712, BN=240, epi_n=16): (2, 3, 1) x 3 clusters (18 SMs), 2-split Stream-K
      (40/40/36 W-K steps, 3 segments/cluster).
    - img3 (SEQ_LEN=968, BN=256, epi_n=32): (2, 2, 1) x 4 clusters (16 SMs), twin clusters on
      W3[0..5), W0..W2 and W7[0..5), W4..W6 (53 W-K steps/cluster).

    Split producers execute as segment 0 far ahead of split consumers for deterministic TMA
    Reduce-Add; W4 issues griddepcontrol_launch_dependents() at entry so post-LN overlaps its
    dead QKV L2 discard under PDL.
    """

    def __init__(self, seq_len, pdl=True):
        spec = _O_SPECS[seq_len]
        self.is_img3 = seq_len == IMG3_SEQ_LEN
        self.k_split = spec["side_k_beg"]
        super().__init__(
            HIDDEN_SIZE,
            HIDDEN_SIZE,
            seq_len=seq_len,
            token_tile=spec["token_tile"],
            operand_stages=6,
            cluster_n=spec["main_cluster_n"],
            cluster_count=spec["main_cluster_count"],
            use_w_multicast=True,
            add_residual=True,
            epi_n=spec["epi_n"],
            output_stages=3,
            fixed_num_segments=spec["num_segments"],
            early_pdl_launch=True,
            evict_mode="always",
            has_k_offset=not self.is_img3,
            has_snake_k=False,
            scale_mode="zero",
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
    def _img2_segment(self, bz, seg):
        # bz=0 (40): W0[0..16), W1[0..16), W2[0..8)
        # bz=1 (40): W2[8..16) [prod], W3[0..16), W4[0..16)
        # bz=2 (36): W7[0..4)  [prod], W5[0..16), W6[0..16)
        m_pair = cutlass.Int32(0)
        k_beg = cutlass.Int32(0)
        k_len = cutlass.Int32(16)
        if bz == cutlass.Int32(0):
            if seg == cutlass.Int32(0):
                m_pair, k_beg, k_len = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(16)
            elif seg == cutlass.Int32(1):
                m_pair, k_beg, k_len = cutlass.Int32(1), cutlass.Int32(0), cutlass.Int32(16)
            else:
                m_pair, k_beg, k_len = cutlass.Int32(2), cutlass.Int32(0), cutlass.Int32(8)
        elif bz == cutlass.Int32(1):
            if seg == cutlass.Int32(0):
                m_pair, k_beg, k_len = cutlass.Int32(2), cutlass.Int32(8), cutlass.Int32(8)
            elif seg == cutlass.Int32(1):
                m_pair, k_beg, k_len = cutlass.Int32(3), cutlass.Int32(0), cutlass.Int32(16)
            else:
                m_pair, k_beg, k_len = cutlass.Int32(4), cutlass.Int32(0), cutlass.Int32(16)
        else:
            if seg == cutlass.Int32(0):
                m_pair, k_beg, k_len = cutlass.Int32(7), cutlass.Int32(0), cutlass.Int32(4)
            elif seg == cutlass.Int32(1):
                m_pair, k_beg, k_len = cutlass.Int32(5), cutlass.Int32(0), cutlass.Int32(16)
            else:
                m_pair, k_beg, k_len = cutlass.Int32(6), cutlass.Int32(0), cutlass.Int32(16)
        return m_pair, k_beg, k_len

    @cute.jit
    def segment_k_len(self, bz, seg):
        if cutlass.const_expr(self.is_img3):
            k_len = cutlass.Int32(self.k_split)
            if seg > cutlass.Int32(0):
                k_len = cutlass.Int32(16)
        else:
            _, _, k_len = self._img2_segment(bz, seg)
        return k_len

    @cute.jit
    def writeback_coords(self, by, bz, seg):
        if cutlass.const_expr(self.is_img3):
            m_base = cutlass.Int32(4) * (bz // cutlass.Int32(2))
            m_pair = m_base + cutlass.Int32(3)
            if seg > cutlass.Int32(0):
                m_pair = m_base + (seg - cutlass.Int32(1))
            panel = cutlass.Int32(2) * (bz % cutlass.Int32(2)) + by
        else:
            m_pair, _, _ = self._img2_segment(bz, seg)
            panel = by
        return m_pair, panel

    @cute.jit
    def segment_task(self, by, bz, seg):
        if cutlass.const_expr(self.is_img3):
            m_pair, panel = self.writeback_coords(by, bz, seg)
            k_beg = cutlass.Int32(0)
            k_len = self.segment_k_len(bz, seg)
        else:
            m_pair, k_beg, k_len = self._img2_segment(bz, seg)
            panel = by
        return m_pair, panel, k_beg, k_len, cutlass.Int32(0), cutlass.Int32(1)


class OSideKernel(SegmentedFP8Kernel):
    """Side branch: (2, 1, 1) cluster(s) finishing split tails with odd-panel snake K."""

    def __init__(self, seq_len, pdl=True):
        spec = _O_SPECS[seq_len]
        self.is_img3 = seq_len == IMG3_SEQ_LEN
        self.k_beg = spec["side_k_beg"]
        self.k_len = spec["side_k_len"]
        super().__init__(
            HIDDEN_SIZE,
            HIDDEN_SIZE,
            seq_len=seq_len,
            token_tile=spec["token_tile"],
            operand_stages=6,
            cluster_n=1,
            cluster_count=spec["side_cluster_count"],
            use_w_multicast=False,
            add_residual=True,
            epi_n=spec["epi_n"],
            output_stages=3,
            fixed_num_segments=spec["num_segments"],
            early_pdl_launch=True,
            evict_mode="dynamic",
            has_k_offset=True,
            has_snake_k=True,
            scale_mode="zero",
            panel_fixed_per_cta=False,
            pdl=pdl,
        )

    @cute.jit
    def segment_k_len(self, bz, seg):
        return self.k_len

    @cute.jit
    def writeback_coords(self, by, bz, seg):
        if cutlass.const_expr(self.is_img3):
            m_pair = cutlass.Int32(3) + cutlass.Int32(4) * bz
        else:
            m_pair = cutlass.Int32(7)
        return m_pair, seg

    @cute.jit
    def segment_task(self, by, bz, seg):
        m_pair, panel = self.writeback_coords(by, bz, seg)
        reverse_k = cutlass.Int32(0)
        if (panel % cutlass.Int32(2)) == cutlass.Int32(1):
            reverse_k = cutlass.Int32(1)
        evict_w = cutlass.Int32(0)
        if panel == cutlass.Int32(self.n_tiles - 1):
            evict_w = cutlass.Int32(1)
        return m_pair, panel, cutlass.Int32(self.k_beg), self.k_len, reverse_k, evict_w


_plans = {}


def project_attention_output_add_(x, weight, *, accum_dequant_scale, residual, pdl=True):
    """Project attention context, round to BF16 and add to residual in place."""
    seq_len = x.shape[0]
    key = (seq_len, x.device, pdl)
    if key not in _plans:
        main_plan = compile_linear(
            OMainKernel(seq_len, pdl=pdl), (x, weight, accum_dequant_scale, residual), fmad=False,
        )
        side_plan = compile_linear(
            OSideKernel(seq_len, pdl=pdl), (x, weight, accum_dequant_scale, residual), fmad=False,
        )
        _plans[key] = (main_plan, side_plan)
    main_plan, side_plan = _plans[key]
    run_dual_stream(main_plan, side_plan, x, weight, accum_dequant_scale, residual, device=x.device)

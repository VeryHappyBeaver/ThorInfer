# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 FFN backend (weight binding, scratch allocation, and per-layer post-LN + FC1 + Quant + FC2)."""

from typing import NamedTuple

import torch

from optimized.prefill.src.constants import (
    FC1_PACKED_BYTES,
    FC1_SFA_BYTES,
    FC2_PACKED_BYTES,
    FC2_SFA_BYTES,
    FFN_SIZE,
    HIDDEN_SIZE,
)
from optimized.prefill.src.nvfp4.fc2 import fc2_nvfp4_panel_n, project_ffn_output_add_nvfp4_
from optimized.prefill.src.nvfp4.gate_up import fc1_nvfp4_panel_n, project_gate_up_geglu_quantize_nvfp4
from optimized.prefill.src.nvfp4.linear import sfb_num_bytes
from optimized.prefill.src.nvfp4.norm import post_ln_nvfp4_discard_qkv
from optimized.prefill.src.nvfp4.quant_ffn import quant_ffn_fp8_to_nvfp4


class _NVFP4RowProjection(NamedTuple):
    packed_buf: torch.Tensor
    sfa: torch.Tensor
    w_fp4: torch.Tensor
    weight_global_scale: torch.Tensor


class _NVFP4FFNWeights(NamedTuple):
    post_norm_gamma: torch.Tensor
    gate_up: _NVFP4RowProjection
    down_inv_scale: torch.Tensor
    down_scale: torch.Tensor
    down: _NVFP4RowProjection


class _NVFP4FFNWorkspace(NamedTuple):
    fc1_panel_n: int
    fc2_panel_n: int
    fc1_fp4_u8: torch.Tensor
    fc1_sfb: torch.Tensor
    fc1_x_gs: torch.Tensor
    ffn_fp4_u8: torch.Tensor
    ffn_sfb: torch.Tensor
    ffn_x_gs: torch.Tensor


def validate_weights(weights):
    """Verify required NVFP4 FFN packed weight keys exist."""
    for sentinel in (
        "language_model.layers.0.mlp.gate_up_proj.nvfp4_packed",
        "language_model.layers.0.mlp.down_proj.nvfp4_packed",
    ):
        if sentinel not in weights:
            raise ValueError(
                f"Prefill precision='nvfp4' requires NVFP4 FC1+FC2 packed weights "
                f"(prefill_nvfp4_opt.safetensors / prefill_static_v3), missing {sentinel!r}"
            )


def _bind_row_projection(weights, name, *, packed_bytes, sfa_bytes, rows, cols, w_gs_shape):
    packed = weights[name + ".nvfp4_packed"]
    if packed.dtype != torch.uint8 or not packed.is_contiguous() or packed.numel() != packed_bytes:
        raise ValueError(
            f"Expected contiguous uint8[{packed_bytes}] for {name}.nvfp4_packed, "
            f"got {packed.dtype}{tuple(packed.shape)}"
        )
    w_gs = weights[name + ".weight_global_scale"]
    if w_gs.dtype != torch.float32 or not w_gs.is_contiguous() or w_gs.shape != w_gs_shape:
        raise ValueError(
            f"Expected contiguous float32[{w_gs_shape}] for {name}.weight_global_scale, "
            f"got {w_gs.dtype}{tuple(w_gs.shape)}"
        )
    return _NVFP4RowProjection(
        packed_buf=packed,
        sfa=packed[:sfa_bytes].view(torch.float8_e4m3fn),
        w_fp4=packed[sfa_bytes:].view(rows, cols),
        weight_global_scale=w_gs,
    )


def bind_ffn_weights(weights, index):
    """Bind one transformer layer's NVFP4 post-LN and MLP projection weights."""
    layer = f"language_model.layers.{index}"
    mlp = layer + ".mlp"
    gate_up = mlp + ".gate_up_proj"
    down = mlp + ".down_proj"
    return _NVFP4FFNWeights(
        post_norm_gamma=weights[layer + ".post_attention_layernorm.fp16_gamma"],
        gate_up=_bind_row_projection(
            weights, gate_up,
            packed_bytes=FC1_PACKED_BYTES, sfa_bytes=FC1_SFA_BYTES,
            rows=2 * FFN_SIZE, cols=HIDDEN_SIZE // 2, w_gs_shape=(2, FFN_SIZE),
        ),
        down_inv_scale=weights[down + ".input_quant_inv_scale"],
        down_scale=weights[down + ".input_quant_scale"],
        down=_bind_row_projection(
            weights, down,
            packed_bytes=FC2_PACKED_BYTES, sfa_bytes=FC2_SFA_BYTES,
            rows=HIDDEN_SIZE, cols=FFN_SIZE // 2, w_gs_shape=(HIDDEN_SIZE,),
        ),
    )


def allocate_ffn_workspace(device, seq_len):
    """Allocate zero-initialized NVFP4 FC1 and FC2 activation, SFB, and x_gs scratch buffers."""
    fc1_panel_n = fc1_nvfp4_panel_n(seq_len)
    fc2_panel_n = fc2_nvfp4_panel_n(seq_len)
    seq_pad1 = ((seq_len + fc1_panel_n - 1) // fc1_panel_n) * fc1_panel_n
    seq_pad2 = ((seq_len + fc2_panel_n - 1) // fc2_panel_n) * fc2_panel_n
    # Zero-initialized so padded tail rows [seq_len..seq_pad-1] never carry UE4M3 NaN or garbage scales.
    return _NVFP4FFNWorkspace(
        fc1_panel_n=fc1_panel_n,
        fc2_panel_n=fc2_panel_n,
        fc1_fp4_u8=torch.zeros((seq_pad1, HIDDEN_SIZE // 2), device=device, dtype=torch.uint8),
        fc1_sfb=torch.zeros(
            (sfb_num_bytes(seq_len, fc1_panel_n, HIDDEN_SIZE),), device=device, dtype=torch.float8_e4m3fn,
        ),
        fc1_x_gs=torch.zeros((seq_pad1,), device=device, dtype=torch.float32),
        ffn_fp4_u8=torch.zeros((seq_pad2, FFN_SIZE // 2), device=device, dtype=torch.uint8),
        ffn_sfb=torch.zeros(
            (sfb_num_bytes(seq_len, fc2_panel_n, FFN_SIZE),), device=device, dtype=torch.float8_e4m3fn,
        ),
        ffn_x_gs=torch.zeros((seq_pad2,), device=device, dtype=torch.float32),
    )


def dead_ffn_buffer(work):
    """Return the dead NVFP4 FFN buffer to discard from L2 on the next layer's input-LN."""
    return work.ffn_work.ffn_fp4_u8


def run_layer_ffn(ffn, work, *, seq_len, eps, pdl):
    """Run NVFP4 post-LN (with QKV L2 discard), FC1 GeGLU, FP8->NVFP4 quant, and FC2 residual add."""
    fw = work.ffn_work
    post_ln_nvfp4_discard_qkv(
        work.residual_bf16,
        ffn.post_norm_gamma,
        out_fp4_u8=fw.fc1_fp4_u8,
        out_sfb=fw.fc1_sfb,
        out_x_gs=fw.fc1_x_gs,
        qkv_bf16=work.qkv_bf16,
        qkv_fp8=work.qkv_fp8,
        panel_n=fw.fc1_panel_n,
        eps=eps,
        pdl=pdl,
    )
    project_gate_up_geglu_quantize_nvfp4(
        fw.fc1_fp4_u8,
        ffn.gate_up.w_fp4,
        ffn.gate_up.sfa,
        fw.fc1_sfb,
        w_gs=ffn.gate_up.weight_global_scale,
        x_gs=fw.fc1_x_gs,
        output_quant_inv_scale=ffn.down_inv_scale,
        out=work.ffn_fp8,
        seq_len=seq_len,
        pdl=pdl,
    )
    quant_ffn_fp8_to_nvfp4(
        work.ffn_fp8,
        ffn.down_scale,
        out_fp4_u8=fw.ffn_fp4_u8[:seq_len],
        out_sfb=fw.ffn_sfb,
        out_x_gs=fw.ffn_x_gs,
        seq_len=seq_len,
        panel_n=fw.fc2_panel_n,
        pdl=pdl,
    )
    project_ffn_output_add_nvfp4_(
        fw.ffn_fp4_u8,
        ffn.down.w_fp4,
        ffn.down.sfa,
        fw.ffn_sfb,
        w_gs=ffn.down.weight_global_scale,
        x_gs=fw.ffn_x_gs,
        residual=work.residual_bf16,
        seq_len=seq_len,
        pdl=pdl,
    )

# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""FP8 FFN backend (weight binding and per-layer post-LN + FC1 + FC2 execution)."""

from typing import NamedTuple

import torch

from optimized.prefill.src.fp8.fc2 import project_ffn_output_add_
from optimized.prefill.src.fp8.gate_up import project_gate_up_geglu_quantize
from optimized.prefill.src.rms_norm import rms_norm_quantize_discard_qkv


class _FP8FFNWeights(NamedTuple):
    post_norm_gamma: torch.Tensor
    post_norm_inv_scale: torch.Tensor
    gate_up_weight: torch.Tensor
    gate_up_scale: torch.Tensor
    down_inv_scale: torch.Tensor
    down_weight: torch.Tensor
    down_scale: torch.Tensor


def validate_weights(weights):
    """Verify required FP8 FFN packed weight keys exist."""
    sentinel = "language_model.layers.0.mlp.gate_up_proj.fp8_weight"
    if sentinel not in weights:
        raise ValueError(
            f"Prefill precision='fp8' requires FP8 packed weights "
            f"(prefill_opt.safetensors / prefill_static_v1), missing {sentinel!r}"
        )


def bind_ffn_weights(weights, index):
    """Bind one transformer layer's FP8 post-LN and MLP projection weights."""
    layer = f"language_model.layers.{index}"
    mlp = layer + ".mlp"
    gate_up = mlp + ".gate_up_proj"
    down = mlp + ".down_proj"
    return _FP8FFNWeights(
        post_norm_gamma=weights[layer + ".post_attention_layernorm.fp16_gamma"],
        post_norm_inv_scale=weights[gate_up + ".input_quant_inv_scale"],
        gate_up_weight=weights[gate_up + ".fp8_weight"],
        gate_up_scale=weights[gate_up + ".accum_dequant_scale"],
        down_inv_scale=weights[down + ".input_quant_inv_scale"],
        down_weight=weights[down + ".fp8_weight"],
        down_scale=weights[down + ".accum_dequant_scale"],
    )


def allocate_ffn_workspace(device, seq_len):
    """FP8 FFN reuses shared Workspace.hidden_fp8 and Workspace.ffn_fp8 directly."""
    return None


def dead_ffn_buffer(work):
    """Return the dead FFN activation buffer to discard from L2 on the next layer's input-LN."""
    return work.ffn_fp8


def run_layer_ffn(ffn, work, *, seq_len, eps, pdl):
    """Run FP8 post-LN (with QKV L2 discard), Gate/Up GeGLU, and FC2 residual add."""
    rms_norm_quantize_discard_qkv(
        work.residual_bf16,
        ffn.post_norm_gamma,
        output_quant_inv_scale=ffn.post_norm_inv_scale,
        out=work.hidden_fp8,
        qkv_bf16=work.qkv_bf16,
        qkv_fp8=work.qkv_fp8,
        eps=eps,
        pdl=pdl,
    )
    project_gate_up_geglu_quantize(
        work.hidden_fp8,
        ffn.gate_up_weight,
        accum_dequant_scale=ffn.gate_up_scale,
        output_quant_inv_scale=ffn.down_inv_scale,
        out=work.ffn_fp8,
        pdl=pdl,
    )
    project_ffn_output_add_(
        work.ffn_fp8,
        ffn.down_weight,
        accum_dequant_scale=ffn.down_scale,
        residual=work.residual_bf16,
        pdl=pdl,
    )

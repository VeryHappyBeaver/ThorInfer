# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""FP8 denoise backend: weight binding, workspace, and LN1->QKV / Merge->O->LN2->FC1->FC2."""

from typing import NamedTuple

import torch

from optimized.denoise.src.constants import (
    FFN_SIZE,
    FP8_FC1_PREFETCH_ROWS,
    HEAD_DIM,
    HIDDEN_SIZE,
    IMG2_PREFIX_TOKENS,
    IMG3_PREFIX_TOKENS,
    NORM_PREFETCH_BYTES_PER_CTA,
    PARTIAL_WIDTH,
    QUERY_ROWS,
    SUFFIX_TOKENS,
)
from optimized.denoise.src.fp8.gate_up import project_gate_up_geglu_quantize
from optimized.denoise.src.fp8.linear import project_gated_residual
from optimized.denoise.src.fp8.merge import merge_split_attention_fp8
from optimized.denoise.src.fp8.qkv import project_qkv_rope
from optimized.denoise.src.norm import adarms_norm
from optimized.denoise.src.pipeline import StageSpec

GATE_UP_PREFETCH_ROWS = FP8_FC1_PREFETCH_ROWS

# Per-image-count (fc1_early_ld_k, fc2_early_ld_k) PDL launch schedules.
_EARLY_LD_K = {
    IMG2_PREFIX_TOKENS: (-1, 24),
    IMG3_PREFIX_TOKENS: (4, 16),
}


class _Projection(NamedTuple):
    weight: torch.Tensor
    accum_dequant_scale: torch.Tensor


class _LayerWeights(NamedTuple):
    qkv: _Projection
    qkv_input_quant_scale: torch.Tensor
    suffix_q_input_quant_inv_scale: torch.Tensor
    suffix_k_input_quant_inv_scale: torch.Tensor
    suffix_v_input_quant_inv_scale: torch.Tensor
    score_scale: torch.Tensor
    pv_dequant_scale: torch.Tensor
    out_proj: _Projection
    out_proj_input_quant_inv_scale: torch.Tensor
    gate_up: _Projection
    gate_up_input_quant_scale: torch.Tensor
    down: _Projection
    down_input_quant_inv_scale: torch.Tensor


def validate_weights(weights: dict) -> None:
    sentinel = "gemma_expert.layers.0.mlp.gate_up_proj.fp8_weight"
    if sentinel not in weights:
        raise ValueError(
            f"Denoise precision='fp8' requires FP8 packed weights (denoise_opt.safetensors / denoise_static_v2), "
            f"missing {sentinel!r}"
        )


def bind_layer_weights(weights: dict, index: int) -> _LayerWeights:
    def projection(name: str) -> _Projection:
        return _Projection(weights[name + ".fp8_weight"], weights[name + ".accum_dequant_scale"])

    layer = f"gemma_expert.layers.{index}"
    att, mlp = layer + ".self_attn", layer + ".mlp"
    qkv, out = att + ".qkv_proj", att + ".o_proj"
    gate_up, down = mlp + ".gate_up_proj", mlp + ".down_proj"
    return _LayerWeights(
        qkv=projection(qkv),
        qkv_input_quant_scale=weights[qkv + ".input_quant_scale"],
        suffix_q_input_quant_inv_scale=weights[att + ".q.input_quant_inv_scale"],
        suffix_k_input_quant_inv_scale=weights[att + ".k.input_quant_inv_scale"],
        suffix_v_input_quant_inv_scale=weights[att + ".v.input_quant_inv_scale"],
        score_scale=weights[att + ".score_scale"],
        pv_dequant_scale=weights[att + ".pv_dequant_scale"],
        out_proj=projection(out),
        out_proj_input_quant_inv_scale=weights[out + ".input_quant_inv_scale"],
        gate_up=projection(gate_up),
        gate_up_input_quant_scale=weights[gate_up + ".input_quant_scale"],
        down=projection(down),
        down_input_quant_inv_scale=weights[down + ".input_quant_inv_scale"],
    )


class _Workspace(NamedTuple):
    residual_bf16: torch.Tensor
    norm_fp8: torch.Tensor
    query_fp8: torch.Tensor
    split_partials: torch.Tensor
    attn_output_fp8: torch.Tensor
    post_attn_residual_bf16: torch.Tensor
    mlp_hidden_fp8: torch.Tensor
    final_norm_bf16: torch.Tensor
    states: tuple[torch.Tensor, torch.Tensor]


def allocate_workspace(noise: torch.Tensor, kv_splits: int) -> _Workspace:
    device = noise.device
    return _Workspace(
        residual_bf16=torch.empty((SUFFIX_TOKENS, HIDDEN_SIZE), device=device, dtype=torch.bfloat16),
        norm_fp8=torch.empty((SUFFIX_TOKENS, HIDDEN_SIZE), device=device, dtype=torch.float8_e4m3fn),
        query_fp8=torch.empty((QUERY_ROWS, HEAD_DIM), device=device, dtype=torch.float8_e4m3fn),
        split_partials=torch.empty((kv_splits, QUERY_ROWS, PARTIAL_WIDTH), device=device, dtype=torch.float32),
        attn_output_fp8=torch.empty((SUFFIX_TOKENS, 2048), device=device, dtype=torch.float8_e4m3fn),
        post_attn_residual_bf16=torch.empty((SUFFIX_TOKENS, HIDDEN_SIZE), device=device, dtype=torch.bfloat16),
        mlp_hidden_fp8=torch.empty((SUFFIX_TOKENS, FFN_SIZE), device=device, dtype=torch.float8_e4m3fn),
        final_norm_bf16=torch.empty((SUFFIX_TOKENS, HIDDEN_SIZE), device=device, dtype=torch.bfloat16),
        states=(torch.empty_like(noise), torch.empty_like(noise)),
    )


def gate_up_prefetch_buffer(layer: _LayerWeights) -> torch.Tensor:
    return layer.gate_up.weight


def run_layer_qkv(
    layer: _LayerWeights,
    work: _Workspace,
    joint_kv,
    *,
    suffix_cos: torch.Tensor,
    suffix_sin: torch.Tensor,
    attn_alpha: torch.Tensor,
    attn_shift: torch.Tensor,
    spec: StageSpec,
    eps: float,
    pdl: bool,
    l2_prefetch: bool,
) -> None:
    adarms_norm(
        work.residual_bf16, attn_alpha, attn_shift,
        output_quant_scale=layer.qkv_input_quant_scale,
        out=work.norm_fp8, eps=eps, pdl=pdl,
        prefetch_weight=layer.qkv.weight if l2_prefetch else None,
        prefetch_bytes_per_cta=NORM_PREFETCH_BYTES_PER_CTA if l2_prefetch else 0,
    )
    project_qkv_rope(
        work.norm_fp8, layer.qkv.weight, suffix_cos, suffix_sin,
        accum_dequant_scale=layer.qkv.accum_dequant_scale,
        q_quant_inv_scale=layer.suffix_q_input_quant_inv_scale,
        k_quant_inv_scale=layer.suffix_k_input_quant_inv_scale,
        v_quant_inv_scale=layer.suffix_v_input_quant_inv_scale,
        query_fp8=work.query_fp8, key_fp8=joint_kv.key_fp8, value_fp8=joint_kv.value_fp8,
        prefix_tokens=spec.prefix_tokens, kv_capacity=spec.joint_kv_capacity,
        prefetch_k=l2_prefetch, prefetch_v=(spec.qkv_prefetch_v and l2_prefetch), pdl=pdl,
    )


def run_layer_tail(
    layer: _LayerWeights,
    work: _Workspace,
    *,
    ffn_alpha: torch.Tensor,
    ffn_shift: torch.Tensor,
    attn_gate: torch.Tensor,
    ffn_gate: torch.Tensor,
    spec: StageSpec,
    eps: float,
    pdl: bool,
    l2_prefetch: bool,
) -> None:
    fc1_early_ld_k, fc2_early_ld_k = _EARLY_LD_K[spec.prefix_tokens]
    merge_split_attention_fp8(
        work.split_partials,
        output_quant_inv_scale=layer.out_proj_input_quant_inv_scale,
        out=work.attn_output_fp8,
        kv_splits=spec.kv_splits,
        pdl=pdl,
    )
    project_gated_residual(
        work.attn_output_fp8, layer.out_proj.weight, attn_gate,
        accum_dequant_scale=layer.out_proj.accum_dequant_scale,
        residual=work.residual_bf16, out=work.post_attn_residual_bf16,
        channel_tile=64, pdl=pdl,
    )
    adarms_norm(
        work.post_attn_residual_bf16, ffn_alpha, ffn_shift,
        output_quant_scale=layer.gate_up_input_quant_scale,
        out=work.norm_fp8, eps=eps, pdl=pdl,
        prefetch_weight=layer.gate_up.weight if l2_prefetch else None,
        prefetch_bytes_per_cta=NORM_PREFETCH_BYTES_PER_CTA if l2_prefetch else 0,
    )
    project_gate_up_geglu_quantize(
        work.norm_fp8, layer.gate_up.weight,
        accum_dequant_scale=layer.gate_up.accum_dequant_scale,
        output_quant_inv_scale=layer.down_input_quant_inv_scale,
        out=work.mlp_hidden_fp8, pdl=pdl, early_ld_k=fc1_early_ld_k,
    )
    project_gated_residual(
        work.mlp_hidden_fp8, layer.down.weight, ffn_gate,
        accum_dequant_scale=layer.down.accum_dequant_scale,
        residual=work.post_attn_residual_bf16, out=work.residual_bf16,
        channel_tile=64, pdl=pdl, w5_only_pdl_wait=True, early_ld_k=fc2_early_ld_k,
    )

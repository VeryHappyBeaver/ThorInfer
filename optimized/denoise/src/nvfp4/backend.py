# Copyright (c) 2026 JL Zhan.
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 denoise backend: unified 4-projection NVFP4RowLinear binding, workspace, QKV head, and FFN tail."""

from typing import NamedTuple

import torch

from optimized.denoise.src.constants import (
    FC1_PACKED_BYTES,
    FC1_SFA_BYTES,
    FC2_PACKED_BYTES,
    FC2_SFA_BYTES,
    FFN_SIZE,
    HEAD_DIM,
    HIDDEN_SIZE,
    NORM_PREFETCH_BYTES_PER_CTA,
    NVFP4_FC1_PREFETCH_ROWS,
    O_PACKED_BYTES,
    O_SFA_BYTES,
    PARTIAL_WIDTH,
    QKV_PACKED_BYTES,
    QKV_PREFETCH_BYTES_PER_CTA,
    QKV_SFA_BYTES,
    QUERY_ROWS,
    SUFFIX_TOKENS,
)
from optimized.denoise.src.nvfp4.gate_up import project_gate_up_geglu
from optimized.denoise.src.nvfp4.linear import project_gated_residual_nvfp4
from optimized.denoise.src.nvfp4.merge import merge_split_attention_nvfp4
from optimized.denoise.src.nvfp4.norm import adarms_norm_nvfp4
from optimized.denoise.src.nvfp4.qkv import project_qkv_nvfp4
from optimized.denoise.src.nvfp4.quant import quant_f32_to_nvfp4
from optimized.denoise.src.pipeline import StageSpec

GATE_UP_PREFETCH_ROWS = NVFP4_FC1_PREFETCH_ROWS

# Image-count-invariant NVFP4 pipeline depths and PDL early-launch K-tiles.
_QKV_STAGES = 3
_QKV_EARLY_LD_K = 0
_O_STAGES = 5
_O_EARLY_LD_K = 4
_FC1_EARLY_LD_K = 2
_FC2_STAGES = 4
_FC2_EARLY_LD_K = 10


class _NVFP4RowProjection(NamedTuple):
    packed_buf: torch.Tensor
    sfa: torch.Tensor
    w_fp4: torch.Tensor
    weight_global_scale: torch.Tensor


class _LayerWeights(NamedTuple):
    qkv: _NVFP4RowProjection
    suffix_q_input_quant_inv_scale: torch.Tensor
    suffix_k_input_quant_inv_scale: torch.Tensor
    suffix_v_input_quant_inv_scale: torch.Tensor
    score_scale: torch.Tensor
    pv_dequant_scale: torch.Tensor
    out_proj: _NVFP4RowProjection
    gate_up: _NVFP4RowProjection
    down: _NVFP4RowProjection


def validate_weights(weights: dict) -> None:
    sentinel = "gemma_expert.layers.0.self_attn.qkv_proj.nvfp4_packed"
    if sentinel not in weights:
        raise ValueError(
            f"Denoise precision='nvfp4' requires unified 4-projection NVFP4 packed weights "
            f"(denoise_nvfp4_opt.safetensors / denoise_static_v8), missing {sentinel!r}"
        )


def bind_layer_weights(weights: dict, index: int) -> _LayerWeights:
    def nvfp4_row_projection(name: str, packed_bytes: int, sfa_bytes: int, w_shape, gs_shape) -> _NVFP4RowProjection:
        packed = weights[name + ".nvfp4_packed"]
        if packed.dtype != torch.uint8 or not packed.is_contiguous() or packed.numel() != packed_bytes:
            raise ValueError(
                f"Expected contiguous uint8[{packed_bytes}] for {name}.nvfp4_packed, "
                f"got {packed.dtype}{tuple(packed.shape)}"
            )
        w_gs = weights[name + ".weight_global_scale"]
        if w_gs.dtype != torch.float32 or not w_gs.is_contiguous() or w_gs.shape != gs_shape:
            raise ValueError(
                f"Expected contiguous float32[{gs_shape}] for {name}.weight_global_scale, "
                f"got {w_gs.dtype}{tuple(w_gs.shape)}"
            )
        return _NVFP4RowProjection(
            packed_buf=packed,
            sfa=packed[:sfa_bytes].view(torch.float8_e4m3fn),
            w_fp4=packed[sfa_bytes:].view(*w_shape),
            weight_global_scale=w_gs,
        )

    layer = f"gemma_expert.layers.{index}"
    att, mlp = layer + ".self_attn", layer + ".mlp"
    qkv, out = att + ".qkv_proj", att + ".o_proj"
    gate_up, down = mlp + ".gate_up_proj", mlp + ".down_proj"
    return _LayerWeights(
        qkv=nvfp4_row_projection(qkv, QKV_PACKED_BYTES, QKV_SFA_BYTES, (2560, 512), (2560,)),
        suffix_q_input_quant_inv_scale=weights[att + ".q.input_quant_inv_scale"],
        suffix_k_input_quant_inv_scale=weights[att + ".k.input_quant_inv_scale"],
        suffix_v_input_quant_inv_scale=weights[att + ".v.input_quant_inv_scale"],
        score_scale=weights[att + ".score_scale"],
        pv_dequant_scale=weights[att + ".pv_dequant_scale"],
        out_proj=nvfp4_row_projection(out, O_PACKED_BYTES, O_SFA_BYTES, (HIDDEN_SIZE, 1024), (HIDDEN_SIZE,)),
        gate_up=nvfp4_row_projection(gate_up, FC1_PACKED_BYTES, FC1_SFA_BYTES, (2 * FFN_SIZE, 512), (2, FFN_SIZE)),
        down=nvfp4_row_projection(down, FC2_PACKED_BYTES, FC2_SFA_BYTES, (HIDDEN_SIZE, 2048), (HIDDEN_SIZE,)),
    )


class _Workspace(NamedTuple):
    residual_bf16: torch.Tensor
    norm_fp4: torch.Tensor
    norm_sfb: torch.Tensor
    norm_x_gs: torch.Tensor
    query_fp8: torch.Tensor
    split_partials: torch.Tensor
    attn_output_fp4: torch.Tensor
    attn_output_sfb: torch.Tensor
    attn_output_x_gs: torch.Tensor
    post_attn_residual_bf16: torch.Tensor
    mlp_hidden_f32: torch.Tensor
    mlp_hidden_fp4: torch.Tensor
    mlp_hidden_sfb: torch.Tensor
    mlp_hidden_x_gs: torch.Tensor
    final_norm_bf16: torch.Tensor
    states: tuple[torch.Tensor, torch.Tensor]


def allocate_workspace(noise: torch.Tensor, kv_splits: int) -> _Workspace:
    device = noise.device
    return _Workspace(
        residual_bf16=torch.empty((SUFFIX_TOKENS, HIDDEN_SIZE), device=device, dtype=torch.bfloat16),
        # Zero-initialized so padded rows (10..15 / 10..127) never carry UE4M3 NaN bytes.
        norm_fp4=torch.zeros((16, 512), device=device, dtype=torch.uint8),
        norm_sfb=torch.zeros((8192,), device=device, dtype=torch.float8_e4m3fn),
        norm_x_gs=torch.zeros((SUFFIX_TOKENS,), device=device, dtype=torch.float32),
        query_fp8=torch.empty((QUERY_ROWS, HEAD_DIM), device=device, dtype=torch.float8_e4m3fn),
        split_partials=torch.empty((kv_splits, QUERY_ROWS, PARTIAL_WIDTH), device=device, dtype=torch.float32),
        attn_output_fp4=torch.zeros((16, 1024), device=device, dtype=torch.uint8),
        attn_output_sfb=torch.zeros((16384,), device=device, dtype=torch.float8_e4m3fn),
        attn_output_x_gs=torch.zeros((SUFFIX_TOKENS,), device=device, dtype=torch.float32),
        post_attn_residual_bf16=torch.empty((SUFFIX_TOKENS, HIDDEN_SIZE), device=device, dtype=torch.bfloat16),
        mlp_hidden_f32=torch.empty((SUFFIX_TOKENS, FFN_SIZE), device=device, dtype=torch.float32),
        mlp_hidden_fp4=torch.zeros((16, 2048), device=device, dtype=torch.uint8),
        mlp_hidden_sfb=torch.zeros((32768,), device=device, dtype=torch.float8_e4m3fn),
        mlp_hidden_x_gs=torch.zeros((SUFFIX_TOKENS,), device=device, dtype=torch.float32),
        final_norm_bf16=torch.empty((SUFFIX_TOKENS, HIDDEN_SIZE), device=device, dtype=torch.bfloat16),
        states=(torch.empty_like(noise), torch.empty_like(noise)),
    )


def gate_up_prefetch_buffer(layer: _LayerWeights) -> torch.Tensor:
    return layer.gate_up.packed_buf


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
    adarms_norm_nvfp4(
        work.residual_bf16, attn_alpha, attn_shift,
        out_fp4_u8=work.norm_fp4, out_sfb=work.norm_sfb, out_x_gs=work.norm_x_gs,
        eps=eps, pdl=pdl,
        prefetch_buf=layer.qkv.packed_buf if l2_prefetch else None,
        prefetch_bytes_per_cta=QKV_PREFETCH_BYTES_PER_CTA if l2_prefetch else 0,
    )
    project_qkv_nvfp4(
        work.norm_fp4, layer.qkv.w_fp4, layer.qkv.sfa, work.norm_sfb,
        w_gs=layer.qkv.weight_global_scale, x_gs=work.norm_x_gs,
        cos=suffix_cos, sin=suffix_sin,
        q_inv_scale=layer.suffix_q_input_quant_inv_scale,
        k_inv_scale=layer.suffix_k_input_quant_inv_scale,
        v_inv_scale=layer.suffix_v_input_quant_inv_scale,
        query_fp8=work.query_fp8, key_fp8=joint_kv.key_fp8, value_fp8=joint_kv.value_fp8,
        prefix_tokens=spec.prefix_tokens, kv_capacity=spec.joint_kv_capacity,
        prefetch_k=l2_prefetch, prefetch_v=(spec.qkv_prefetch_v and l2_prefetch),
        stages=_QKV_STAGES, pdl=pdl, early_ld_k=_QKV_EARLY_LD_K,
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
    merge_split_attention_nvfp4(
        work.split_partials,
        out_fp4_u8=work.attn_output_fp4,
        out_sfb=work.attn_output_sfb,
        out_x_gs=work.attn_output_x_gs,
        o_prefetch_buf=layer.out_proj.packed_buf if l2_prefetch else None,
        kv_splits=spec.kv_splits,
        l2_prefetch=l2_prefetch,
        pdl=pdl,
    )
    project_gated_residual_nvfp4(
        work.attn_output_fp4, layer.out_proj.w_fp4, layer.out_proj.sfa, work.attn_output_sfb,
        w_gs=layer.out_proj.weight_global_scale,
        x_gs=work.attn_output_x_gs,
        gate=attn_gate, residual=work.residual_bf16, out=work.post_attn_residual_bf16,
        stages=_O_STAGES, pdl=pdl, early_ld_k=_O_EARLY_LD_K,
    )
    adarms_norm_nvfp4(
        work.post_attn_residual_bf16, ffn_alpha, ffn_shift,
        out_fp4_u8=work.norm_fp4, out_sfb=work.norm_sfb, out_x_gs=work.norm_x_gs,
        eps=eps, pdl=pdl,
        prefetch_buf=layer.gate_up.packed_buf if l2_prefetch else None,
        prefetch_bytes_per_cta=NORM_PREFETCH_BYTES_PER_CTA if l2_prefetch else 0,
    )
    project_gate_up_geglu(
        work.norm_fp4, layer.gate_up.w_fp4, layer.gate_up.sfa, work.norm_sfb,
        weight_global_scale=layer.gate_up.weight_global_scale,
        fc1_x_gs=work.norm_x_gs,
        out_f32=work.mlp_hidden_f32,
        pdl=pdl, early_ld_k=_FC1_EARLY_LD_K,
    )
    quant_f32_to_nvfp4(
        work.mlp_hidden_f32,
        out_fp4_u8=work.mlp_hidden_fp4,
        out_sfb=work.mlp_hidden_sfb,
        out_x_gs=work.mlp_hidden_x_gs,
        pdl=pdl,
    )
    project_gated_residual_nvfp4(
        work.mlp_hidden_fp4, layer.down.w_fp4, layer.down.sfa, work.mlp_hidden_sfb,
        w_gs=layer.down.weight_global_scale,
        x_gs=work.mlp_hidden_x_gs,
        gate=ffn_gate, residual=work.post_attn_residual_bf16, out=work.residual_bf16,
        stages=_FC2_STAGES, pdl=pdl, early_ld_k=_FC2_EARLY_LD_K,
    )

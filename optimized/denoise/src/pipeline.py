"""Shared FP8 action denoising schedule parameterized by prefix length."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from optimized.denoise.src.action import project_action_euler_step, project_action_input
from optimized.denoise.src.attention import JointKV, joint_attention, make_joint_kv
from optimized.denoise.src.constants import (
    DENOISE_STEPS,
    HEAD_DIM,
    IMG2_JOINT_KV_CAPACITY,
    IMG2_KV_SPLITS,
    IMG2_PREFIX_TOKENS,
    IMG3_JOINT_KV_CAPACITY,
    IMG3_KV_SPLITS,
    IMG3_PREFIX_TOKENS,
    NORM_PREFETCH_BYTES_PER_CTA,
    PARTIAL_WIDTH,
    QUERY_ROWS,
    SUFFIX_TOKENS,
    SUPPORTED_PREFIX_LENS,
)
from optimized.denoise.src.gate_up import project_gate_up_geglu_quantize
from optimized.denoise.src.linear import project_gated_residual
from optimized.denoise.src.norm import adarms_norm
from optimized.denoise.src.prepare import prepare_prefix_kv_and_suffix_rope
from optimized.denoise.src.qkv import project_qkv_rope


class _StageSpec(NamedTuple):
    prefix_tokens: int
    joint_kv_capacity: int
    kv_splits: int
    qkv_prefetch_v: bool
    fc1_early_ld_k: int
    fc2_early_ld_k: int


_STAGE_SPECS = {
    IMG2_PREFIX_TOKENS: _StageSpec(
        prefix_tokens=IMG2_PREFIX_TOKENS,
        joint_kv_capacity=IMG2_JOINT_KV_CAPACITY,
        kv_splits=IMG2_KV_SPLITS,
        qkv_prefetch_v=True,
        fc1_early_ld_k=-1,
        fc2_early_ld_k=24,
    ),
    IMG3_PREFIX_TOKENS: _StageSpec(
        prefix_tokens=IMG3_PREFIX_TOKENS,
        joint_kv_capacity=IMG3_JOINT_KV_CAPACITY,
        kv_splits=IMG3_KV_SPLITS,
        qkv_prefetch_v=False,
        fc1_early_ld_k=4,
        fc2_early_ld_k=16,
    ),
}


def stage_spec(prefix_len):
    """Return the compile-time layout and tuning spec for a supported prefix length."""
    spec = _STAGE_SPECS.get(prefix_len)
    if spec is None:
        raise ValueError(
            f"Static denoise requires prefix length in {SUPPORTED_PREFIX_LENS}, got {prefix_len}"
        )
    return spec


@dataclass
class AttentionBuffers:
    """Persistent per-layer FP8 KV buffers and shared suffix RoPE tables."""
    suffix_cos: torch.Tensor
    suffix_sin: torch.Tensor
    keys_fp8: torch.Tensor
    values_fp8: torch.Tensor
    joint_kv: list[JointKV]

    @classmethod
    def allocate(cls, num_layers, joint_kv_capacity, device):
        suffix_cos = torch.empty((SUFFIX_TOKENS, HEAD_DIM // 2), device=device, dtype=torch.bfloat16)
        suffix_sin = torch.empty_like(suffix_cos)
        keys = torch.empty((num_layers, joint_kv_capacity, HEAD_DIM), device=device, dtype=torch.float8_e4m3fn)
        values = torch.empty((num_layers, HEAD_DIM, joint_kv_capacity), device=device, dtype=torch.float8_e4m3fn)
        joint_kv = [make_joint_kv(keys[i], values[i]) for i in range(num_layers)]
        return cls(suffix_cos, suffix_sin, keys, values, joint_kv)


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

    @classmethod
    def allocate(cls, noise, kv_splits):
        device = noise.device
        return cls(
            residual_bf16=torch.empty((SUFFIX_TOKENS, 1024), device=device, dtype=torch.bfloat16),
            norm_fp8=torch.empty((SUFFIX_TOKENS, 1024), device=device, dtype=torch.float8_e4m3fn),
            query_fp8=torch.empty((QUERY_ROWS, HEAD_DIM), device=device, dtype=torch.float8_e4m3fn),
            split_partials=torch.empty((kv_splits, QUERY_ROWS, PARTIAL_WIDTH), device=device, dtype=torch.float32),
            attn_output_fp8=torch.empty((SUFFIX_TOKENS, 2048), device=device, dtype=torch.float8_e4m3fn),
            post_attn_residual_bf16=torch.empty((SUFFIX_TOKENS, 1024), device=device, dtype=torch.bfloat16),
            mlp_hidden_fp8=torch.empty((SUFFIX_TOKENS, 4096), device=device, dtype=torch.float8_e4m3fn),
            final_norm_bf16=torch.empty((SUFFIX_TOKENS, 1024), device=device, dtype=torch.bfloat16),
            states=(torch.empty_like(noise), torch.empty_like(noise)),
        )


def _run_layer(index, layer, work, mask, buffers, alpha, shift, gate, spec, *, eps, pdl, l2_prefetch):
    joint_kv = buffers.joint_kv[index]
    attn_norm = 2 * index
    ffn_norm = attn_norm + 1
    adarms_norm(
        work.residual_bf16, alpha[attn_norm], shift[attn_norm],
        output_quant_scale=layer.qkv_input_quant_scale,
        out=work.norm_fp8, eps=eps, pdl=pdl,
        prefetch_weight=layer.qkv.weight if l2_prefetch else None,
        prefetch_bytes_per_cta=NORM_PREFETCH_BYTES_PER_CTA if l2_prefetch else 0,
    )
    project_qkv_rope(
        work.norm_fp8, layer.qkv.weight, buffers.suffix_cos, buffers.suffix_sin,
        accum_dequant_scale=layer.qkv.accum_dequant_scale,
        q_quant_inv_scale=layer.suffix_q_input_quant_inv_scale,
        k_quant_inv_scale=layer.suffix_k_input_quant_inv_scale,
        v_quant_inv_scale=layer.suffix_v_input_quant_inv_scale,
        query_fp8=work.query_fp8, key_fp8=joint_kv.key_fp8, value_fp8=joint_kv.value_fp8,
        prefix_tokens=spec.prefix_tokens, kv_capacity=spec.joint_kv_capacity,
        prefetch_k=l2_prefetch, prefetch_v=(spec.qkv_prefetch_v and l2_prefetch), pdl=pdl,
    )
    joint_attention(
        work.query_fp8, joint_kv, mask,
        score_scale=layer.score_scale,
        pv_dequant_scale=layer.pv_dequant_scale,
        output_quant_inv_scale=layer.out_proj_input_quant_inv_scale,
        out=work.attn_output_fp8, split_partials=work.split_partials, gate_up_weight=layer.gate_up.weight,
        prefix_tokens=spec.prefix_tokens, kv_splits=spec.kv_splits,
        l2_prefetch=l2_prefetch, pdl=pdl,
    )
    project_gated_residual(
        work.attn_output_fp8, layer.out_proj.weight, gate[attn_norm],
        accum_dequant_scale=layer.out_proj.accum_dequant_scale,
        residual=work.residual_bf16, out=work.post_attn_residual_bf16, channel_tile=64, pdl=pdl,
    )
    adarms_norm(
        work.post_attn_residual_bf16, alpha[ffn_norm], shift[ffn_norm],
        output_quant_scale=layer.gate_up_input_quant_scale,
        out=work.norm_fp8, eps=eps, pdl=pdl,
        prefetch_weight=layer.gate_up.weight if l2_prefetch else None,
        prefetch_bytes_per_cta=NORM_PREFETCH_BYTES_PER_CTA if l2_prefetch else 0,
    )
    project_gate_up_geglu_quantize(
        work.norm_fp8, layer.gate_up.weight,
        accum_dequant_scale=layer.gate_up.accum_dequant_scale,
        output_quant_inv_scale=layer.down_input_quant_inv_scale,
        out=work.mlp_hidden_fp8, pdl=pdl, early_ld_k=spec.fc1_early_ld_k,
    )
    project_gated_residual(
        work.mlp_hidden_fp8, layer.down.weight, gate[ffn_norm],
        accum_dequant_scale=layer.down.accum_dequant_scale,
        residual=work.post_attn_residual_bf16, out=work.residual_bf16,
        channel_tile=64, pdl=pdl, w5_only_pdl_wait=True, early_ld_k=spec.fc2_early_ld_k,
    )


def _run_step(x_t, next_x, step, work, mask, buffers, weights, spec, *, eps, pdl, l2_prefetch):
    alpha, shift, gate = weights.alpha[step], weights.shift[step], weights.gate[step]
    project_action_input(
        x_t, weights.action_in.weight, weights.action_in.bias,
        out=work.residual_bf16, pdl=pdl,
    )
    for index, layer in enumerate(weights.layers):
        _run_layer(
            index, layer, work, mask, buffers, alpha, shift, gate, spec,
            eps=eps, pdl=pdl, l2_prefetch=l2_prefetch,
        )

    final_norm = 2 * len(weights.layers)
    adarms_norm(
        work.residual_bf16, alpha[final_norm], shift[final_norm],
        output_quant_scale=None,
        out=work.final_norm_bf16, eps=eps, pdl=pdl,
    )
    project_action_euler_step(
        work.final_norm_bf16, weights.action_out.weight, weights.action_out.bias, x_t, weights.dt,
        out=next_x, pdl=pdl,
    )


def prepare_attention_inputs(kv, mask, buffers, weights, spec, *, pdl):
    """Quantize prefix KV into persistent joint buffers and prepare suffix RoPE tables."""
    prepare_prefix_kv_and_suffix_rope(
        kv, mask, weights.cos, weights.sin,
        prefix_kv_quant_scales=weights.prefix_kv_input_quant_scales,
        key_fp8=buffers.keys_fp8, value_fp8=buffers.values_fp8,
        suffix_cos=buffers.suffix_cos, suffix_sin=buffers.suffix_sin,
        prefix_tokens=spec.prefix_tokens, joint_kv_capacity=spec.joint_kv_capacity, pdl=pdl,
    )


def run_schedule(noise, mask, buffers, weights, spec, config):
    """Execute the ten-step FP8 denoising schedule inside a CUDA Graph body."""
    work = _Workspace.allocate(noise, spec.kv_splits)
    l2_prefetch = config["l2_prefetch"]
    x_t = noise
    for step in range(DENOISE_STEPS):
        next_x = work.states[step % 2]
        _run_step(
            x_t, next_x, step, work, mask, buffers, weights, spec,
            eps=config["rms_norm_eps"], pdl=config["pdl"], l2_prefetch=l2_prefetch,
        )
        x_t = next_x
    return x_t

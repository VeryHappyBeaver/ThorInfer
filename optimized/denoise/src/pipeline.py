"""Shared action denoising schedule parameterized by prefix length and precision."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from optimized.denoise.src.action import project_action_euler_step, project_action_input
from optimized.denoise.src.attention import JointKV, joint_attention_split, make_joint_kv
from optimized.denoise.src.constants import (
    DENOISE_STEPS,
    HEAD_DIM,
    IMG2_JOINT_KV_CAPACITY,
    IMG2_KV_SPLITS,
    IMG2_PREFIX_TOKENS,
    IMG3_JOINT_KV_CAPACITY,
    IMG3_KV_SPLITS,
    IMG3_PREFIX_TOKENS,
    SUFFIX_TOKENS,
    SUPPORTED_PREFIX_LENS,
)
from optimized.denoise.src.norm import adarms_norm
from optimized.denoise.src.prepare import prepare_prefix_kv_and_suffix_rope


class StageSpec(NamedTuple):
    """Precision-independent prefix geometry and QKV prefetch flags per image count."""
    prefix_tokens: int
    joint_kv_capacity: int
    kv_splits: int
    qkv_prefetch_v: bool


_STAGE_SPECS = {
    IMG2_PREFIX_TOKENS: StageSpec(
        prefix_tokens=IMG2_PREFIX_TOKENS,
        joint_kv_capacity=IMG2_JOINT_KV_CAPACITY,
        kv_splits=IMG2_KV_SPLITS,
        qkv_prefetch_v=True,
    ),
    IMG3_PREFIX_TOKENS: StageSpec(
        prefix_tokens=IMG3_PREFIX_TOKENS,
        joint_kv_capacity=IMG3_JOINT_KV_CAPACITY,
        kv_splits=IMG3_KV_SPLITS,
        qkv_prefetch_v=False,
    ),
}


def stage_spec(prefix_len: int) -> StageSpec:
    """Return the split-KV layout specification for a supported prefix length."""
    spec = _STAGE_SPECS.get(prefix_len)
    if spec is None:
        raise ValueError(
            f"Static denoise requires prefix length in {SUPPORTED_PREFIX_LENS}, got {prefix_len}"
        )
    return spec


_BACKEND_CACHE = {}


def load_precision_backend(precision: str):
    """Lazily load the precision-specific denoise backend ('fp8' or 'nvfp4')."""
    backend = _BACKEND_CACHE.get(precision)
    if backend is not None:
        return backend
    if precision == "fp8":
        from optimized.denoise.src.fp8 import backend as mod
    elif precision == "nvfp4":
        from optimized.denoise.src.nvfp4 import backend as mod
    else:
        raise ValueError(f"Unsupported denoise precision: {precision!r}")
    _BACKEND_CACHE[precision] = mod
    return mod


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


def _run_layer(index, layer, work, mask, buffers, alpha, shift, gate, spec, backend, *, eps, pdl, l2_prefetch):
    joint_kv = buffers.joint_kv[index]
    attn_norm = 2 * index
    ffn_norm = attn_norm + 1
    backend.run_layer_qkv(
        layer, work, joint_kv,
        suffix_cos=buffers.suffix_cos, suffix_sin=buffers.suffix_sin,
        attn_alpha=alpha[attn_norm], attn_shift=shift[attn_norm],
        spec=spec, eps=eps, pdl=pdl, l2_prefetch=l2_prefetch,
    )
    joint_attention_split(
        work.query_fp8, joint_kv, mask,
        score_scale=layer.score_scale,
        pv_dequant_scale=layer.pv_dequant_scale,
        split_partials=work.split_partials,
        gate_up_weight=backend.gate_up_prefetch_buffer(layer),
        prefix_tokens=spec.prefix_tokens,
        kv_splits=spec.kv_splits,
        gate_up_prefetch_rows=backend.GATE_UP_PREFETCH_ROWS,
        l2_prefetch=l2_prefetch,
        pdl=pdl,
    )
    backend.run_layer_tail(
        layer, work,
        ffn_alpha=alpha[ffn_norm], ffn_shift=shift[ffn_norm],
        attn_gate=gate[attn_norm], ffn_gate=gate[ffn_norm],
        spec=spec, eps=eps, pdl=pdl, l2_prefetch=l2_prefetch,
    )


def _run_step(x_t, next_x, step, work, mask, buffers, weights, spec, backend, *, eps, pdl, l2_prefetch):
    alpha, shift, gate = weights.alpha[step], weights.shift[step], weights.gate[step]
    project_action_input(
        x_t, weights.action_in.weight, weights.action_in.bias,
        out=work.residual_bf16, pdl=pdl,
    )
    for index, layer in enumerate(weights.layers):
        _run_layer(
            index, layer, work, mask, buffers, alpha, shift, gate, spec, backend,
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


def run_schedule(noise, mask, buffers, weights, spec, backend, config, *, work=None):
    """Execute the ten-step denoising schedule inside a CUDA Graph body."""
    if work is None:
        work = backend.allocate_workspace(noise, spec.kv_splits)
    l2_prefetch = config["l2_prefetch"]
    x_t = noise
    for step in range(DENOISE_STEPS):
        next_x = work.states[step % 2]
        _run_step(
            x_t, next_x, step, work, mask, buffers, weights, spec, backend,
            eps=config["rms_norm_eps"], pdl=config["pdl"], l2_prefetch=l2_prefetch,
        )
        x_t = next_x
    return x_t

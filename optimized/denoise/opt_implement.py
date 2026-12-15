"""FP8 action denoising."""

from functools import partial
from typing import NamedTuple

import torch

from optimized.denoise.src.constants import (
    DENOISE_STEPS,
    HEAD_DIM,
    SUFFIX_TOKENS,
    SUPPORTED_PREFIX_LENS,
)
from optimized.denoise.src.pipeline import (
    AttentionBuffers,
    prepare_attention_inputs,
    run_schedule,
    stage_spec,
)
from optimized.utils.cuda_graph import capture_cuda_graph
from optimized.utils.pdl import resolve_pdl
from optimized.utils.prefetch import resolve_l2_prefetch

SUPPORTED_IMAGE_COUNTS = (2, 3)


class _Projection(NamedTuple):
    weight: torch.Tensor
    accum_dequant_scale: torch.Tensor


class _ActionProjection(NamedTuple):
    weight: torch.Tensor
    bias: torch.Tensor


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


class _Weights(NamedTuple):
    layers: tuple[_LayerWeights, ...]
    prefix_kv_input_quant_scales: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    cos: torch.Tensor
    sin: torch.Tensor
    alpha: torch.Tensor
    shift: torch.Tensor
    gate: torch.Tensor
    action_in: _ActionProjection
    action_out: _ActionProjection
    dt: torch.Tensor


def _bind_weights(weights, num_layers):
    def projection(name):
        return _Projection(weights[name + ".fp8_weight"], weights[name + ".accum_dequant_scale"])

    layers = []
    prefix_scales = []
    for index in range(num_layers):
        layer = f"gemma_expert.layers.{index}"
        att, mlp = layer + ".self_attn", layer + ".mlp"
        qkv, out = att + ".qkv_proj", att + ".o_proj"
        gate_up, down = mlp + ".gate_up_proj", mlp + ".down_proj"
        prefix_scales.append((weights[att + ".k.input_quant_scale"], weights[att + ".v.input_quant_scale"]))
        layers.append(_LayerWeights(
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
        ))
    return _Weights(
        layers=tuple(layers),
        prefix_kv_input_quant_scales=tuple(prefix_scales),
        cos=weights["gemma_expert.rotary_emb.cos_half_bf16"],
        sin=weights["gemma_expert.rotary_emb.sin_half_bf16"],
        alpha=weights["gemma_expert.adarms.alpha"],
        shift=weights["gemma_expert.adarms.shift"],
        gate=weights["gemma_expert.adarms.gate"],
        action_in=_ActionProjection(weights["action_in_proj.weight"], weights["action_in_proj.bias"]),
        action_out=_ActionProjection(weights["action_out_proj.weight"], weights["action_out_proj.bias"]),
        dt=weights["schedule.dt"],
    )


class _GraphRunner:
    def __init__(self, prefix_len, mask, kv, noise, weights, config, signature):
        self.prefix_len = prefix_len
        self.weights = weights
        self.config = config
        self.signature = signature
        self.mask = mask.clone()
        self.noise = noise.clone()
        self.bound = _bind_weights(weights, config["num_hidden_layers"])
        self.spec = stage_spec(prefix_len)
        self.attention_buffers = AttentionBuffers.allocate(
            len(kv), self.spec.joint_kv_capacity, mask.device,
        )
        self._prepare_attention_inputs(kv)

        body = partial(
            run_schedule, self.noise, self.mask, self.attention_buffers, self.bound, self.spec, config,
        )
        self.graph, self.output = capture_cuda_graph(body, device=self.noise.device)

    def _prepare_attention_inputs(self, kv):
        prepare_attention_inputs(
            kv, self.mask, self.attention_buffers, self.bound, self.spec, pdl=self.config["pdl"],
        )

    def update_inputs(self, mask, kv, noise):
        self.noise.copy_(noise)
        self.mask.copy_(mask)
        self._prepare_attention_inputs(kv)

    def replay(self):
        self.graph.replay()
        return self.output.clone()


_runners = {}


@torch.no_grad()
def denoise(prefix_pad_masks, kv, noise, num_steps, weights, config):
    """Return owned FP32 actions after ten Euler steps.
    Serialize calls on one CUDA stream and keep weight bindings fixed.
    """
    if num_steps != DENOISE_STEPS or noise.shape != (1, SUFFIX_TOKENS, 32):
        raise ValueError("Static denoise requires ten steps and noise [1,10,32]")
    if prefix_pad_masks.ndim != 2 or prefix_pad_masks.shape[0] != 1:
        raise ValueError(
            f"Static denoise requires prefix_pad_masks [1, prefix_len], got {tuple(prefix_pad_masks.shape)}"
        )
    if prefix_pad_masks.dtype != torch.bool:
        raise ValueError(f"Static denoise requires bool prefix_pad_masks, got {prefix_pad_masks.dtype}")
    prefix_len = prefix_pad_masks.shape[1]
    if prefix_len not in SUPPORTED_PREFIX_LENS:
        raise ValueError(
            f"Static denoise requires prefix length in {SUPPORTED_PREFIX_LENS}, got {prefix_len}"
        )
    if prefix_pad_masks.stride(1) != 1:
        raise ValueError("Static denoise requires contiguous prefix_pad_masks along the sequence dimension")
    num_layers = config["num_hidden_layers"]
    if len(kv) != num_layers:
        raise ValueError(f"Static denoise requires {num_layers} KV layers, got {len(kv)}")
    expected_kv_shape = (1, 1, prefix_len, HEAD_DIM)
    for index, layer in enumerate(kv):
        key, value = layer["key"], layer["value"]
        if key.shape != expected_kv_shape or value.shape != expected_kv_shape:
            raise ValueError(
                f"Layer {index} KV shapes {tuple(key.shape)}, {tuple(value.shape)} "
                f"do not match expected {expected_kv_shape}"
            )
        if not (key.is_contiguous() and value.is_contiguous()):
            raise ValueError(f"Layer {index} KV tensors must be contiguous")

    pdl = resolve_pdl(config)
    l2_prefetch = resolve_l2_prefetch(config)
    signature = (prefix_len, num_layers, config["rms_norm_eps"], pdl, l2_prefetch)
    runner = _runners.get(prefix_len)
    if (
        runner is None
        or runner.weights is not weights
        or runner.signature != signature
        or runner.noise.device != noise.device
    ):
        runner_config = dict(config, pdl=pdl, l2_prefetch=l2_prefetch)
        runner = _GraphRunner(prefix_len, prefix_pad_masks, kv, noise, weights, runner_config, signature)
        _runners[prefix_len] = runner
    else:
        runner.update_inputs(prefix_pad_masks, kv, noise)
    return runner.replay()


denoise.SUPPORTED_IMAGE_COUNTS = SUPPORTED_IMAGE_COUNTS

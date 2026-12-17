"""FP8 and NVFP4 prefix prefill entrypoint with lazy precision backend dispatch."""

from functools import partial
from typing import Any, NamedTuple

import torch

from optimized.prefill.src.constants import (
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_LAYERS,
    SUPPORTED_SEQ_LENS,
)
from optimized.prefill.src.pipeline import load_precision_backend, prefill_body
from optimized.utils.cuda_graph import capture_cuda_graph
from optimized.utils.pdl import resolve_pdl
from optimized.utils.precision import resolve_prefill_precision

SUPPORTED_IMAGE_COUNTS = (2, 3)
SUPPORTED_PRECISIONS = ("fp8", "nvfp4")


class _Projection(NamedTuple):
    weight: torch.Tensor
    accum_dequant_scale: torch.Tensor


class _Norm(NamedTuple):
    gamma: torch.Tensor
    output_quant_inv_scale: torch.Tensor


class _LayerWeights(NamedTuple):
    input_norm: _Norm
    qkv: _Projection
    q_input_quant_inv_scale: torch.Tensor
    k_input_quant_inv_scale: torch.Tensor
    v_input_quant_inv_scale: torch.Tensor
    score_scale_log2: torch.Tensor
    context_gain: torch.Tensor
    out_proj: _Projection
    ffn: Any


class _LastLayerWeights(NamedTuple):
    input_norm: _Norm
    kv: _Projection


class _Weights(NamedTuple):
    layers: tuple[_LayerWeights, ...]
    last_layer: _LastLayerWeights
    cos: torch.Tensor
    sin: torch.Tensor


def _bind_weights(weights, backend):
    backend.validate_weights(weights)

    def projection(name):
        return _Projection(weights[name + ".fp8_weight"], weights[name + ".accum_dequant_scale"])

    def norm(name, next_projection):
        return _Norm(weights[name + ".fp16_gamma"], weights[next_projection + ".input_quant_inv_scale"])

    layers = []
    for index in range(NUM_LAYERS - 1):
        layer = f"language_model.layers.{index}"
        att = layer + ".self_attn"
        qkv = att + ".qkv_proj"
        layers.append(_LayerWeights(
            input_norm=norm(layer + ".input_layernorm", qkv),
            qkv=projection(qkv),
            q_input_quant_inv_scale=weights[att + ".q.input_quant_inv_scale"],
            k_input_quant_inv_scale=weights[att + ".k.input_quant_inv_scale"],
            v_input_quant_inv_scale=weights[att + ".v.input_quant_inv_scale"],
            score_scale_log2=weights[att + ".score_scale_log2"],
            context_gain=weights[att + ".context_gain"],
            out_proj=projection(att + ".o_proj"),
            ffn=backend.bind_ffn_weights(weights, index),
        ))
    last = f"language_model.layers.{NUM_LAYERS - 1}"
    kv = last + ".self_attn.kv_proj"
    return _Weights(
        layers=tuple(layers),
        last_layer=_LastLayerWeights(norm(last + ".input_layernorm", kv), projection(kv)),
        cos=weights["language_model.rotary_emb.cos_half_bf16"],
        sin=weights["language_model.rotary_emb.sin_half_bf16"],
    )


class _GraphRunner:
    def __init__(self, prefix_embs, prefix_pad_masks, weights, config, signature):
        self.weights = weights
        self.signature = signature
        self.prefix_embs = prefix_embs.clone(memory_format=torch.contiguous_format)
        self.prefix_pad_masks = prefix_pad_masks.clone(memory_format=torch.contiguous_format)
        self.backend = load_precision_backend(config["precision"])

        bound = _bind_weights(weights, self.backend)
        body = partial(prefill_body, self.prefix_embs, self.prefix_pad_masks, bound, self.backend, config)
        self.graph, self.outputs = capture_cuda_graph(body, device=self.prefix_embs.device)

    def update_inputs(self, prefix_embs, prefix_pad_masks):
        self.prefix_embs.copy_(prefix_embs)
        self.prefix_pad_masks.copy_(prefix_pad_masks)

    def replay(self):
        self.graph.replay()
        # Clone both banks once; return per-layer views.
        keys, values = (output.clone() for output in self.outputs)
        return [{"key": keys[i], "value": values[i]} for i in range(NUM_LAYERS)]


_runners = {}


@torch.no_grad()
def prefill(prefix_embs, prefix_pad_masks, prefix_att_masks, weights, config):
    """Return owned BF16 KV. Attention mask: all false. Both masks: unit token stride.
    Serialize calls on one CUDA stream and keep weight bindings fixed.
    """
    seq_len = prefix_embs.shape[1]
    assert seq_len in SUPPORTED_SEQ_LENS
    assert prefix_embs.shape == (1, seq_len, HIDDEN_SIZE)
    assert prefix_pad_masks.shape == prefix_att_masks.shape == (1, seq_len)
    assert config["num_hidden_layers"] == NUM_LAYERS and config["head_dim"] == HEAD_DIM
    assert prefix_pad_masks.stride(1) == prefix_att_masks.stride(1) == 1
    pdl = resolve_pdl(config)
    precision = resolve_prefill_precision(config)
    signature = (
        seq_len, precision, config["num_hidden_layers"], config["head_dim"], config["rms_norm_eps"], pdl,
        prefix_embs.dtype, prefix_pad_masks.dtype,
    )
    runner_key = (seq_len, precision)
    runner = _runners.get(runner_key)
    if (
        runner is None
        or runner.weights is not weights
        or runner.signature != signature
        or runner.prefix_embs.device != prefix_embs.device
    ):
        runner_config = dict(config, pdl=pdl, precision=precision)
        runner = _GraphRunner(prefix_embs, prefix_pad_masks, weights, runner_config, signature)
        _runners[runner_key] = runner
    else:
        runner.update_inputs(prefix_embs, prefix_pad_masks)
    return runner.replay()


prefill.SUPPORTED_IMAGE_COUNTS = SUPPORTED_IMAGE_COUNTS
prefill.SUPPORTED_PRECISIONS = SUPPORTED_PRECISIONS

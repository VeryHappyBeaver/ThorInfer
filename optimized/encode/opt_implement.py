"""FP8 vision encoder."""

from functools import partial
from typing import NamedTuple

import torch

from optimized.encode.src.constants import (
    BATCH_SIZE,
    EMBED_DIM,
    FFN_PADDED_MID_DIM,
    HIDDEN_DIM,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    IMG2_IMAGE_COUNT,
    IMG3_IMAGE_COUNT,
    NUM_HEADS,
    PADDED_PATCH_DIM,
)
from optimized.encode.src.pipeline import encode_body
from optimized.utils.cuda_graph import capture_cuda_graph
from optimized.utils.pdl import resolve_pdl

SUPPORTED_IMAGE_COUNTS = (IMG2_IMAGE_COUNT, IMG3_IMAGE_COUNT)
SUPPORTED_PRECISIONS = ("fp8",)


class _Linear(NamedTuple):
    weight: torch.Tensor
    bias: torch.Tensor
    accum_dequant_scale: torch.Tensor


class _Norm(NamedTuple):
    weight: torch.Tensor
    bias: torch.Tensor
    output_quant_inv_scale: torch.Tensor


class _LayerWeights(NamedTuple):
    norm1: _Norm
    qkv: _Linear
    out_proj_input_quant_scale: torch.Tensor
    out_proj: _Linear
    norm2: _Norm
    fc1: _Linear
    fc2_input_quant_inv_scale: torch.Tensor
    fc2: _Linear


class _Weights(NamedTuple):
    patch_weight: torch.Tensor
    patch_bias: torch.Tensor
    position_embedding: torch.Tensor
    layers: tuple[_LayerWeights, ...]
    post_norm: _Norm
    projector: _Linear
    token_embedding: torch.Tensor


def _bind_weights(weights, num_layers):
    def linear(name):
        return _Linear(
            weights[name + ".fp8_weight"],
            weights[name + ".bf16_bias"],
            weights[name + ".accum_dequant_scale"],
        )

    def norm(name, next_projection):
        return _Norm(
            weights[name + ".weight"],
            weights[name + ".bias"],
            weights[next_projection + ".input_quant_inv_scale"],
        )

    root = "vision_tower.vision_model"
    patch = root + ".embeddings.patch_embedding"
    projector = "multi_modal_projector.linear"
    layers = []
    for index in range(num_layers):
        layer = f"{root}.encoder.layers.{index}"
        qkv, out = layer + ".self_attn.qkv_proj", layer + ".self_attn.out_proj"
        fc1, fc2 = layer + ".mlp.fc1", layer + ".mlp.fc2"
        layers.append(_LayerWeights(
            norm1=norm(layer + ".layer_norm1", qkv),
            qkv=linear(qkv),
            out_proj_input_quant_scale=weights[out + ".input_quant_scale"],
            out_proj=linear(out),
            norm2=norm(layer + ".layer_norm2", fc1),
            fc1=linear(fc1),
            fc2_input_quant_inv_scale=weights[fc2 + ".input_quant_inv_scale"],
            fc2=linear(fc2),
        ))
    return _Weights(
        patch_weight=weights[patch + ".fp16_weight"],
        patch_bias=weights[patch + ".bias"],
        position_embedding=weights[root + ".embeddings.position_embedding.weight"],
        layers=tuple(layers),
        post_norm=norm(root + ".post_layernorm", projector),
        projector=linear(projector),
        token_embedding=weights["language_model.embed_tokens.weight"],
    )


class _GraphRunner:
    def __init__(self, images, img_masks, lang_tokens, lang_masks, weights, config, signature):
        self.weights = weights
        self.signature = signature
        self.images = tuple(x.clone(memory_format=torch.contiguous_format) for x in images)
        self.img_masks = tuple(x.clone(memory_format=torch.contiguous_format) for x in img_masks)
        self.lang_tokens = lang_tokens.clone(memory_format=torch.contiguous_format)
        self.lang_masks = lang_masks.clone(memory_format=torch.contiguous_format)

        bound = _bind_weights(weights, config["num_hidden_layers"])
        body = partial(
            encode_body, self.images, self.img_masks, self.lang_tokens, self.lang_masks, bound, config,
        )
        self.graph, self.outputs = capture_cuda_graph(body, device=self.images[0].device)

    def update_inputs(self, images, img_masks, lang_tokens, lang_masks):
        for buffer, image in zip(self.images, images):
            buffer.copy_(image)
        for buffer, mask in zip(self.img_masks, img_masks):
            buffer.copy_(mask)
        self.lang_tokens.copy_(lang_tokens)
        self.lang_masks.copy_(lang_masks)

    def replay(self):
        self.graph.replay()
        return tuple(output.clone() for output in self.outputs)


_runners = {}


@torch.no_grad()
def encode(images, img_masks, lang_tokens, lang_masks, weights, config):
    """Return an owned BF16 prefix and masks. Strided inputs are supported.
    Serialize calls on one CUDA stream and keep weight bindings fixed.
    """
    image_count = len(images)
    assert image_count in SUPPORTED_IMAGE_COUNTS
    assert all(image.shape == (BATCH_SIZE, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE) for image in images)
    assert config["num_attention_heads"] == NUM_HEADS
    assert weights["vision_tower.vision_model.embeddings.patch_embedding.fp16_weight"].shape == (
        HIDDEN_DIM, PADDED_PATCH_DIM,
    )
    assert weights["vision_tower.vision_model.encoder.layers.0.mlp.fc1.fp8_weight"].shape == (
        FFN_PADDED_MID_DIM, HIDDEN_DIM,
    )
    assert weights["multi_modal_projector.linear.fp8_weight"].shape == (EMBED_DIM, HIDDEN_DIM)
    assert len(img_masks) == image_count

    pdl = resolve_pdl(config)
    signature = (
        config["num_hidden_layers"], config["num_attention_heads"], config["layer_norm_eps"],
        pdl,
        *((tuple(x.shape), x.dtype) for x in (*images, *img_masks, lang_tokens, lang_masks)),
    )
    runner = _runners.get(image_count)
    if (
        runner is None
        or runner.weights is not weights
        or runner.signature != signature
        or runner.images[0].device != images[0].device
    ):
        runner_config = dict(config, pdl=pdl)
        runner = _GraphRunner(images, img_masks, lang_tokens, lang_masks, weights, runner_config, signature)
        _runners[image_count] = runner
    else:
        runner.update_inputs(images, img_masks, lang_tokens, lang_masks)
    return runner.replay()


encode.SUPPORTED_IMAGE_COUNTS = SUPPORTED_IMAGE_COUNTS
encode.SUPPORTED_PRECISIONS = SUPPORTED_PRECISIONS

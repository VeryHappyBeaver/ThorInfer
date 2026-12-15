"""Shared FP8 vision encoder pipeline body parameterized by image count."""

from typing import Callable, NamedTuple

import torch

from optimized.encode.src.attention import vision_attention
from optimized.encode.src.constants import (
    FFN_PADDED_MID_DIM,
    HIDDEN_DIM,
    IMG2_IMAGE_COUNT,
    IMG3_IMAGE_COUNT,
    TOKENS_PER_IMAGE,
)
from optimized.encode.src.layer_norm import layer_norm_quantize
from optimized.encode.src.patch_gemm import embed_patches


class _StageOps(NamedTuple):
    project_qkv: Callable
    project_attention_output_add_: Callable
    project_fc1_gelu_quantize: Callable
    project_ffn_output_add_: Callable
    project_prefix: Callable
    early_attn_pdl: bool


_OPS_CACHE = {}


def _load_stage_ops(image_count):
    ops = _OPS_CACHE.get(image_count)
    if ops is not None:
        return ops
    if image_count == IMG2_IMAGE_COUNT:
        from optimized.encode.src.img2.fc1 import project_fc1_gelu_quantize
        from optimized.encode.src.img2.fc2 import project_ffn_output_add_
        from optimized.encode.src.img2.o import project_attention_output_add_, project_prefix
        from optimized.encode.src.img2.qkv import project_qkv
        early_attn_pdl = False
    elif image_count == IMG3_IMAGE_COUNT:
        from optimized.encode.src.img3.fc1 import project_fc1_gelu_quantize
        from optimized.encode.src.img3.fc2 import project_ffn_output_add_
        from optimized.encode.src.img3.o import project_attention_output_add_, project_prefix
        from optimized.encode.src.img3.qkv import project_qkv
        early_attn_pdl = True
    else:
        raise ValueError(f"Unsupported image count for encode pipeline: {image_count}")
    ops = _StageOps(
        project_qkv=project_qkv,
        project_attention_output_add_=project_attention_output_add_,
        project_fc1_gelu_quantize=project_fc1_gelu_quantize,
        project_ffn_output_add_=project_ffn_output_add_,
        project_prefix=project_prefix,
        early_attn_pdl=early_attn_pdl,
    )
    _OPS_CACHE[image_count] = ops
    return ops


class _Workspace(NamedTuple):
    residual_bf16: torch.Tensor
    qkv_bf16: torch.Tensor
    hidden_fp8: torch.Tensor
    ffn_mid_fp8: torch.Tensor

    @classmethod
    def allocate(cls, device, image_count):
        image_tokens = image_count * TOKENS_PER_IMAGE
        residual = torch.empty((image_tokens, HIDDEN_DIM), device=device, dtype=torch.bfloat16)
        # S-major [image_count, 3 * HIDDEN_DIM, TOKENS_PER_IMAGE] aligns S=256 (512 B) for SW128 TMA.
        qkv = torch.empty(
            (image_count, 3 * HIDDEN_DIM, TOKENS_PER_IMAGE), device=device, dtype=torch.bfloat16,
        )
        hidden = torch.empty((image_tokens, HIDDEN_DIM), device=device, dtype=torch.float8_e4m3fn)
        # QKV storage becomes the FFN intermediate after attention.
        ffn_mid = qkv.view(torch.float8_e4m3fn).flatten()[: image_tokens * FFN_PADDED_MID_DIM]
        return cls(residual, qkv, hidden, ffn_mid.view(image_tokens, FFN_PADDED_MID_DIM))


def _run_layer(ops, layer, work, *, eps, pdl):
    layer_norm_quantize(
        work.residual_bf16, layer.norm1.weight, layer.norm1.bias,
        output_quant_inv_scale=layer.norm1.output_quant_inv_scale,
        out=work.hidden_fp8, eps=eps, pdl=pdl,
    )
    ops.project_qkv(
        work.hidden_fp8, layer.qkv.weight, layer.qkv.bias,
        accum_dequant_scale=layer.qkv.accum_dequant_scale,
        out=work.qkv_bf16, pdl=pdl,
    )
    vision_attention(
        work.qkv_bf16,
        output_quant_scale=layer.out_proj_input_quant_scale,
        out=work.hidden_fp8, pdl=pdl, early_pdl=ops.early_attn_pdl,
    )
    ops.project_attention_output_add_(
        work.hidden_fp8, layer.out_proj.weight, layer.out_proj.bias,
        accum_dequant_scale=layer.out_proj.accum_dequant_scale,
        residual=work.residual_bf16, pdl=pdl,
    )

    layer_norm_quantize(
        work.residual_bf16, layer.norm2.weight, layer.norm2.bias,
        output_quant_inv_scale=layer.norm2.output_quant_inv_scale,
        out=work.hidden_fp8, eps=eps, pdl=pdl,
    )
    ops.project_fc1_gelu_quantize(
        work.hidden_fp8, layer.fc1.weight, layer.fc1.bias,
        accum_dequant_scale=layer.fc1.accum_dequant_scale,
        output_quant_inv_scale=layer.fc2_input_quant_inv_scale,
        out=work.ffn_mid_fp8, pdl=pdl,
    )
    ops.project_ffn_output_add_(
        work.ffn_mid_fp8, layer.fc2.weight, layer.fc2.bias,
        accum_dequant_scale=layer.fc2.accum_dequant_scale,
        residual=work.residual_bf16, pdl=pdl,
    )


def _encode_trunk(ops, images, weights, *, eps, pdl):
    work = _Workspace.allocate(images[0].device, len(images))
    embed_patches(
        images, weights.patch_weight, weights.patch_bias, weights.position_embedding,
        out=work.residual_bf16, pdl=pdl,
    )
    for layer in weights.layers:
        _run_layer(ops, layer, work, eps=eps, pdl=pdl)
    norm = weights.post_norm
    layer_norm_quantize(
        work.residual_bf16, norm.weight, norm.bias,
        output_quant_inv_scale=norm.output_quant_inv_scale,
        out=work.hidden_fp8, eps=eps, pdl=pdl,
    )
    return work.hidden_fp8


def encode_body(images, img_masks, lang_tokens, lang_masks, weights, config):
    ops = _load_stage_ops(len(images))
    # Release trunk scratch before allocating the prefix.
    hidden = _encode_trunk(ops, images, weights, eps=config["layer_norm_eps"], pdl=config["pdl"])
    proj = weights.projector
    return ops.project_prefix(
        hidden, proj.weight, proj.bias, img_masks, lang_tokens, lang_masks, weights.token_embedding,
        accum_dequant_scale=proj.accum_dequant_scale,
        pdl=config["pdl"],
    )

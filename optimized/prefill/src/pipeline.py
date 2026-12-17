"""Shared FP8 and NVFP4 prefix prefill pipeline body parameterized by sequence length and precision."""

from typing import Any, NamedTuple

import torch

from optimized.prefill.src.attention import make_attention_descriptors, prefix_attention
from optimized.prefill.src.constants import (
    FFN_SIZE,
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_LAYERS,
    NUM_Q_HEADS,
    QKV_OUT_SIZE,
)
from optimized.prefill.src.fp8.linear import project_kv
from optimized.prefill.src.fp8.o import project_attention_output_add_
from optimized.prefill.src.fp8.qkv import project_qkv
from optimized.prefill.src.input_prepare import prepare_prefix_input
from optimized.prefill.src.rms_norm import rms_norm_quantize_discard_ffn
from optimized.prefill.src.rope import prepare_qkv_and_cache, write_final_kv_cache

_BACKEND_CACHE = {}


def load_precision_backend(precision: str):
    """Lazily load the precision-specific prefill FFN backend ('fp8' or 'nvfp4')."""
    backend = _BACKEND_CACHE.get(precision)
    if backend is not None:
        return backend
    if precision == "fp8":
        from optimized.prefill.src.fp8 import backend as mod
    elif precision == "nvfp4":
        from optimized.prefill.src.nvfp4 import backend as mod
    else:
        raise ValueError(f"Unsupported prefill precision: {precision!r}")
    _BACKEND_CACHE[precision] = mod
    return mod


class Workspace(NamedTuple):
    """Per-graph prefill activation buffers shared across layers plus backend FFN scratch."""

    position_ids: torch.Tensor
    residual_bf16: torch.Tensor
    hidden_fp8: torch.Tensor
    qkv_bf16: torch.Tensor
    ffn_fp8: torch.Tensor
    qkv_fp8: torch.Tensor
    q_fp8: torch.Tensor
    k_fp8: torch.Tensor
    v_fp8: torch.Tensor
    attention_descriptors: tuple
    ffn_work: Any = None

    @classmethod
    def allocate(cls, device, seq_len, backend):
        positions = torch.empty((seq_len,), device=device, dtype=torch.int32)
        residual = torch.empty((seq_len, HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
        hidden = torch.empty((seq_len, HIDDEN_SIZE), device=device, dtype=torch.float8_e4m3fn)
        qkv = torch.empty((seq_len, QKV_OUT_SIZE), device=device, dtype=torch.bfloat16)
        ffn = torch.empty((seq_len, FFN_SIZE), device=device, dtype=torch.float8_e4m3fn)
        # Keep token-major Q, K, V FP8 operands contiguous (128B-aligned) so post-LN discards all three in one pass.
        qkv_fp8 = torch.empty((seq_len * (NUM_Q_HEADS + 2), HEAD_DIM), device=device, dtype=torch.float8_e4m3fn)
        q_rows = seq_len * NUM_Q_HEADS
        q = qkv_fp8[:q_rows]
        k = qkv_fp8[q_rows : q_rows + seq_len]
        v = qkv_fp8[q_rows + seq_len :]
        return cls(
            positions,
            residual,
            hidden,
            qkv,
            ffn,
            qkv_fp8,
            q,
            k,
            v,
            make_attention_descriptors(q, k, v),
            backend.allocate_ffn_workspace(device, seq_len),
        )


def _run_layer(layer, work, pad_mask, cos, sin, key_cache, value_cache, backend, *, seq_len, eps, pdl):
    """Execute one full transformer layer assuming work.hidden_fp8 is already normalized."""
    project_qkv(
        work.hidden_fp8, layer.qkv.weight,
        accum_dequant_scale=layer.qkv.accum_dequant_scale,
        out=work.qkv_bf16, pdl=pdl,
    )
    prepare_qkv_and_cache(
        work.qkv_bf16, work.position_ids, cos, sin,
        q_quant_inv_scale=layer.q_input_quant_inv_scale,
        k_quant_inv_scale=layer.k_input_quant_inv_scale,
        v_quant_inv_scale=layer.v_input_quant_inv_scale,
        q_fp8=work.q_fp8, k_fp8=work.k_fp8, v_fp8=work.v_fp8,
        key_cache=key_cache, value_cache=value_cache, pdl=pdl,
    )
    prefix_attention(
        *work.attention_descriptors, pad_mask,
        score_scale_log2=layer.score_scale_log2,
        context_gain=layer.context_gain,
        out=work.hidden_fp8, pdl=pdl,
    )
    project_attention_output_add_(
        work.hidden_fp8, layer.out_proj.weight,
        accum_dequant_scale=layer.out_proj.accum_dequant_scale,
        residual=work.residual_bf16, pdl=pdl,
    )
    backend.run_layer_ffn(layer.ffn, work, seq_len=seq_len, eps=eps, pdl=pdl)


def prefill_body(prefix_embs, prefix_pad_masks, weights, backend, config, *, work=None):
    """Execute the 18-layer prefix prefill graph body and return stacked BF16 K/V caches."""
    device = prefix_embs.device
    seq_len = prefix_embs.shape[1]
    eps, pdl = config["rms_norm_eps"], config["pdl"]
    if work is None:
        work = Workspace.allocate(device, seq_len, backend)
    keys = torch.empty((NUM_LAYERS, 1, 1, seq_len, HEAD_DIM), device=device, dtype=torch.bfloat16)
    values = torch.empty_like(keys)

    first_norm = weights.layers[0].input_norm
    prepare_prefix_input(
        prefix_embs, first_norm.gamma, prefix_pad_masks,
        output_quant_inv_scale=first_norm.output_quant_inv_scale,
        position_ids=work.position_ids, residual_bf16=work.residual_bf16, normalized_fp8=work.hidden_fp8,
        eps=eps, pdl=pdl,
    )
    dead_ffn = backend.dead_ffn_buffer(work)
    for index, layer in enumerate(weights.layers):
        if index != 0:  # First RMSNorm is fused into input preparation.
            rms_norm_quantize_discard_ffn(
                work.residual_bf16, layer.input_norm.gamma,
                output_quant_inv_scale=layer.input_norm.output_quant_inv_scale,
                out=work.hidden_fp8, dead_ffn=dead_ffn, eps=eps, pdl=pdl,
            )
        _run_layer(
            layer, work, prefix_pad_masks, weights.cos, weights.sin, keys[index], values[index],
            backend, seq_len=seq_len, eps=eps, pdl=pdl,
        )

    # Reuse the contiguous QKV prefix for the KV-only final layer.
    last = weights.last_layer
    last_kv = work.qkv_bf16.view(-1)[: seq_len * 2 * HEAD_DIM].view(seq_len, 2 * HEAD_DIM)
    rms_norm_quantize_discard_ffn(
        work.residual_bf16, last.input_norm.gamma,
        output_quant_inv_scale=last.input_norm.output_quant_inv_scale,
        out=work.hidden_fp8, dead_ffn=dead_ffn, eps=eps, pdl=pdl,
    )
    project_kv(
        work.hidden_fp8, last.kv.weight,
        accum_dequant_scale=last.kv.accum_dequant_scale,
        out=last_kv, pdl=pdl,
    )
    write_final_kv_cache(
        last_kv, work.position_ids, weights.cos, weights.sin,
        key_cache=keys[-1], value_cache=values[-1], pdl=pdl,
    )
    return keys, values

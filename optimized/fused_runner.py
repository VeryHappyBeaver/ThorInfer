"""Fused end-to-end CUDA Graph runner bridging encode, prefill, and denoise without inter-stage copies."""

from __future__ import annotations

import torch

from optimized.denoise.opt_implement import (
    SUPPORTED_PRECISIONS as DENOISE_SUPPORTED_PRECISIONS,
    _bind_weights as _bind_denoise_weights,
)
from optimized.denoise.src.constants import (
    DENOISE_STEPS,
    HEAD_DIM as DENOISE_HEAD_DIM,
    SUFFIX_TOKENS,
    SUPPORTED_PREFIX_LENS,
)
from optimized.denoise.src.pipeline import (
    AttentionBuffers,
    load_precision_backend as load_denoise_backend,
    prepare_attention_inputs,
    run_schedule,
    stage_spec,
)
from optimized.encode.opt_implement import (
    SUPPORTED_IMAGE_COUNTS as ENCODE_SUPPORTED_IMAGE_COUNTS,
    SUPPORTED_PRECISIONS as ENCODE_SUPPORTED_PRECISIONS,
    _bind_weights as _bind_encode_weights,
)
from optimized.encode.src.constants import (
    BATCH_SIZE,
    EMBED_DIM,
    FFN_PADDED_MID_DIM,
    HIDDEN_DIM,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    NUM_HEADS,
    PADDED_PATCH_DIM,
    TOKENS_PER_IMAGE,
)
from optimized.encode.src.pipeline import encode_body
from optimized.prefill.opt_implement import (
    SUPPORTED_PRECISIONS as PREFILL_SUPPORTED_PRECISIONS,
    _bind_weights as _bind_prefill_weights,
)
from optimized.prefill.src.constants import (
    HEAD_DIM as PREFILL_HEAD_DIM,
    NUM_LAYERS as PREFILL_NUM_LAYERS,
    SUPPORTED_SEQ_LENS,
)
from optimized.prefill.src.pipeline import (
    Workspace as PrefillWorkspace,
    load_precision_backend as load_prefill_backend,
    prefill_body,
)
from optimized.utils.cuda_graph import capture_cuda_graph
from optimized.utils.pdl import resolve_pdl
from optimized.utils.precision import resolve_stage_precision
from optimized.utils.prefetch import resolve_l2_prefetch


def _validate_inputs(
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    noise,
    num_steps,
    encode_weights,
    encode_config,
    prefill_config,
    denoise_config,
):
    """Validate static shape/config invariants matching the three standalone opt_implement stages."""
    image_count = len(images)
    if image_count not in ENCODE_SUPPORTED_IMAGE_COUNTS:
        raise ValueError(f"Fused graph supports image_count in {ENCODE_SUPPORTED_IMAGE_COUNTS}, got {image_count}")
    if len(img_masks) != image_count:
        raise ValueError(f"Expected {image_count} image masks, got {len(img_masks)}")
    expected_img_shape = (BATCH_SIZE, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
    if not all(image.shape == expected_img_shape for image in images):
        raise ValueError(f"Fused graph requires images of shape {expected_img_shape}")
    if lang_tokens.ndim != 2 or lang_tokens.shape[0] != BATCH_SIZE or lang_masks.shape != lang_tokens.shape:
        raise ValueError(
            f"Fused graph requires matching [1, lang_len] lang_tokens/lang_masks, "
            f"got {tuple(lang_tokens.shape)} and {tuple(lang_masks.shape)}"
        )
    if encode_config["num_attention_heads"] != NUM_HEADS:
        raise ValueError(f"Expected encode num_attention_heads={NUM_HEADS}, got {encode_config['num_attention_heads']}")
    if encode_weights["vision_tower.vision_model.embeddings.patch_embedding.fp16_weight"].shape != (
        HIDDEN_DIM, PADDED_PATCH_DIM,
    ):
        raise ValueError("Unexpected encode patch_embedding.fp16_weight shape")
    if encode_weights["vision_tower.vision_model.encoder.layers.0.mlp.fc1.fp8_weight"].shape != (
        FFN_PADDED_MID_DIM, HIDDEN_DIM,
    ):
        raise ValueError("Unexpected encode fc1.fp8_weight shape")
    if encode_weights["multi_modal_projector.linear.fp8_weight"].shape != (EMBED_DIM, HIDDEN_DIM):
        raise ValueError("Unexpected encode multi_modal_projector.linear.fp8_weight shape")

    seq_len = image_count * TOKENS_PER_IMAGE + lang_tokens.shape[1]
    if seq_len not in SUPPORTED_SEQ_LENS or seq_len not in SUPPORTED_PREFIX_LENS:
        raise ValueError(f"Fused graph requires prefix seq_len in {SUPPORTED_SEQ_LENS}, got {seq_len}")
    if prefill_config["num_hidden_layers"] != PREFILL_NUM_LAYERS or prefill_config["head_dim"] != PREFILL_HEAD_DIM:
        raise ValueError(
            f"Fused graph requires prefill layers={PREFILL_NUM_LAYERS}, head_dim={PREFILL_HEAD_DIM}"
        )
    if num_steps != DENOISE_STEPS or noise.shape != (BATCH_SIZE, SUFFIX_TOKENS, 32):
        raise ValueError(f"Fused graph requires {DENOISE_STEPS} denoise steps and noise [1, {SUFFIX_TOKENS}, 32]")
    if denoise_config["num_hidden_layers"] != PREFILL_NUM_LAYERS or denoise_config["head_dim"] != DENOISE_HEAD_DIM:
        raise ValueError(
            f"Fused graph requires denoise layers={PREFILL_NUM_LAYERS}, head_dim={DENOISE_HEAD_DIM}"
        )

    device = images[0].device
    if device.type != "cuda":
        raise ValueError(f"Fused graph requires CUDA inputs, got {device}")
    for tensor in (*images[1:], *img_masks, lang_tokens, lang_masks, noise):
        if tensor.device != device:
            raise ValueError(f"All fused graph inputs must reside on {device}, got {tensor.device}")
    return image_count, seq_len, device


def build_fused_signature(
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    noise,
    num_steps,
    encode_config,
    prefill_config,
    denoise_config,
):
    """Build the cache invalidation key and resolved runtime configs for a fused execution."""
    enc_prec = resolve_stage_precision("encode", encode_config, supported=ENCODE_SUPPORTED_PRECISIONS)
    pre_prec = resolve_stage_precision("prefill", prefill_config, supported=PREFILL_SUPPORTED_PRECISIONS)
    den_prec = resolve_stage_precision("denoise", denoise_config, supported=DENOISE_SUPPORTED_PRECISIONS)
    enc_pdl = resolve_pdl(encode_config)
    pre_pdl = resolve_pdl(prefill_config)
    den_pdl = resolve_pdl(denoise_config)
    l2_prefetch = resolve_l2_prefetch(denoise_config)

    image_count = len(images)
    seq_len = image_count * TOKENS_PER_IMAGE + lang_tokens.shape[1]
    signature = (
        image_count,
        seq_len,
        num_steps,
        enc_prec,
        pre_prec,
        den_prec,
        enc_pdl,
        pre_pdl,
        den_pdl,
        l2_prefetch,
        encode_config["num_hidden_layers"],
        encode_config["num_attention_heads"],
        encode_config["layer_norm_eps"],
        prefill_config["num_hidden_layers"],
        prefill_config["head_dim"],
        prefill_config["rms_norm_eps"],
        denoise_config["num_hidden_layers"],
        denoise_config["head_dim"],
        denoise_config["rms_norm_eps"],
        *((tuple(x.shape), x.dtype) for x in (*images, *img_masks, lang_tokens, lang_masks, noise)),
    )
    resolved = {
        "encode": dict(encode_config, pdl=enc_pdl),
        "prefill": dict(prefill_config, pdl=pre_pdl, precision=pre_prec),
        "denoise": dict(denoise_config, pdl=den_pdl, l2_prefetch=l2_prefetch, precision=den_prec),
    }
    return signature, resolved


class FusedGraphRunner:
    """Single CUDA Graph executing encode -> prefill -> prepare_attention_inputs -> denoise in place."""

    def __init__(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        noise,
        num_steps,
        stage_weights,
        signature,
        resolved_configs,
    ):
        enc_weights, enc_raw_cfg = stage_weights["encode"]
        pre_weights, pre_raw_cfg = stage_weights["prefill"]
        den_weights, den_raw_cfg = stage_weights["denoise"]
        _, seq_len, device = _validate_inputs(
            images, img_masks, lang_tokens, lang_masks, noise, num_steps,
            enc_weights, enc_raw_cfg, pre_raw_cfg, den_raw_cfg,
        )

        self.device = device
        self.signature = signature
        self.weight_refs = (enc_weights, pre_weights, den_weights)

        # Static contiguous input buffers copied before each graph replay.
        self.images = tuple(x.clone(memory_format=torch.contiguous_format) for x in images)
        self.img_masks = tuple(x.clone(memory_format=torch.contiguous_format) for x in img_masks)
        self.lang_tokens = lang_tokens.clone(memory_format=torch.contiguous_format)
        self.lang_masks = lang_masks.clone(memory_format=torch.contiguous_format)
        self.noise = noise.clone(memory_format=torch.contiguous_format)

        enc_cfg = resolved_configs["encode"]
        pre_cfg = resolved_configs["prefill"]
        den_cfg = resolved_configs["denoise"]

        self.enc_bound = _bind_encode_weights(enc_weights, enc_cfg["num_hidden_layers"])
        self.pre_backend = load_prefill_backend(pre_cfg["precision"])
        self.pre_bound = _bind_prefill_weights(pre_weights, self.pre_backend)
        self.den_backend = load_denoise_backend(den_cfg["precision"])
        self.den_bound = _bind_denoise_weights(den_weights, den_cfg["num_hidden_layers"], self.den_backend)
        self.den_spec = stage_spec(seq_len)

        # Allocate and zero-initialize NVFP4 padding workspaces ONCE outside CUDA Graph capture so
        # graph replays execute zero cudaMemsetAsync nodes and tail rows never alias graph pool memory.
        self.prefill_work = PrefillWorkspace.allocate(device, seq_len, self.pre_backend)
        self.attention_buffers = AttentionBuffers.allocate(
            den_cfg["num_hidden_layers"], self.den_spec.joint_kv_capacity, device,
        )
        self.denoise_work = self.den_backend.allocate_workspace(self.noise, self.den_spec.kv_splits)

        num_layers = den_cfg["num_hidden_layers"]

        def _body():
            prefix_embs, prefix_pad_masks, prefix_att_masks = encode_body(
                self.images, self.img_masks, self.lang_tokens, self.lang_masks, self.enc_bound, enc_cfg,
            )
            del prefix_att_masks
            keys, values = prefill_body(
                prefix_embs, prefix_pad_masks, self.pre_bound, self.pre_backend, pre_cfg,
                work=self.prefill_work,
            )
            del prefix_embs
            kv_views = [{"key": keys[i], "value": values[i]} for i in range(num_layers)]
            # Serialize _prepare_prefix_kernel (pdl=False) before step-0 denoise: prefill's terminal
            # _prepare_last_kv does not emit launch_dependents, and retiring _prepare_prefix_kernel
            # guarantees suffix_cos/sin and K8/V8 are complete before QKV's prepare_epilogue reads them.
            prepare_attention_inputs(
                kv_views, prefix_pad_masks, self.attention_buffers, self.den_bound, self.den_spec,
                pdl=False,
            )
            del kv_views, keys, values
            actions = run_schedule(
                self.noise, prefix_pad_masks, self.attention_buffers, self.den_bound,
                self.den_spec, self.den_backend, den_cfg, work=self.denoise_work,
            )
            return actions

        self.graph, self.output = capture_cuda_graph(_body, device=device)

    def matches(self, stage_weights, signature, device) -> bool:
        return (
            self.device == device
            and self.signature == signature
            and self.weight_refs[0] is stage_weights["encode"][0]
            and self.weight_refs[1] is stage_weights["prefill"][0]
            and self.weight_refs[2] is stage_weights["denoise"][0]
        )

    def update_inputs(self, images, img_masks, lang_tokens, lang_masks, noise):
        for buf, image in zip(self.images, images, strict=True):
            buf.copy_(image)
        for buf, mask in zip(self.img_masks, img_masks, strict=True):
            buf.copy_(mask)
        self.lang_tokens.copy_(lang_tokens)
        self.lang_masks.copy_(lang_masks)
        self.noise.copy_(noise)

    def replay(self) -> torch.Tensor:
        self.graph.replay()
        return self.output.clone()

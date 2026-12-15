"""PyTorch SigLIP/PaliGemma reference, adapted from OpenPI 215abfb and optimized/model.py."""

import math

import torch
import torch.nn.functional as F


def _linear(x, weights, name):
    return F.linear(x, weights[name + ".weight"], weights.get(name + ".bias"))


def _layer_norm(x, weights, name, eps):
    return F.layer_norm(x, x.shape[-1:], weights[name + ".weight"], weights[name + ".bias"], eps)


def _attention(x, weights, name, num_heads):
    batch, length, width = x.shape
    head_dim = width // num_heads
    q = _linear(x, weights, name + ".q_proj").view(batch, length, num_heads, head_dim).transpose(1, 2)
    k = _linear(x, weights, name + ".k_proj").view(batch, length, num_heads, head_dim).transpose(1, 2)
    v = _linear(x, weights, name + ".v_proj").view(batch, length, num_heads, head_dim).transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-1, -2)) * head_dim**-0.5
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probabilities, v).transpose(1, 2).contiguous().reshape(batch, length, width)
    return _linear(out, weights, name + ".out_proj")


def _encode_image(image, weights, config):
    root = "vision_tower.vision_model"
    patch = root + ".embeddings.patch_embedding"
    patch_weight = weights[patch + ".weight"]
    x = F.conv2d(image.to(patch_weight.dtype), patch_weight, weights[patch + ".bias"],
                 stride=patch_weight.shape[-2:])
    x = x.flatten(2).transpose(1, 2)
    positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    x = x + F.embedding(positions, weights[root + ".embeddings.position_embedding.weight"])
    x = x.to(weights[root + ".encoder.layers.0.self_attn.q_proj.weight"].dtype)

    for index in range(config["num_hidden_layers"]):
        layer = f"{root}.encoder.layers.{index}"
        residual = x
        x = _layer_norm(x, weights, layer + ".layer_norm1", config["layer_norm_eps"])
        x = residual + _attention(x, weights, layer + ".self_attn", config["num_attention_heads"])
        residual = x
        x = _layer_norm(x, weights, layer + ".layer_norm2", config["layer_norm_eps"])
        x = _linear(x, weights, layer + ".mlp.fc1")
        x = F.gelu(x, approximate="tanh")
        x = residual + _linear(x, weights, layer + ".mlp.fc2")

    x = _layer_norm(x, weights, root + ".post_layernorm", config["layer_norm_eps"])
    return _linear(x, weights, "multi_modal_projector.linear")


@torch.no_grad()
def encode(images, img_masks, lang_tokens, lang_masks, weights, config):
    """Return prefix embeddings, padding masks and attention masks."""
    embs = []
    pad_masks = []
    att_masks = []
    for image, image_mask in zip(images, img_masks, strict=True):
        image_emb = _encode_image(image, weights, config)
        batch, length = image_emb.shape[:2]
        embs.append(image_emb)
        pad_masks.append(image_mask[:, None].expand(batch, length))
        att_masks += [0] * length

    lang_emb = F.embedding(lang_tokens, weights["language_model.embed_tokens.weight"])
    lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
    embs.append(lang_emb)
    pad_masks.append(lang_masks)
    att_masks += [0] * lang_emb.shape[1]

    prefix_embs = torch.cat(embs, dim=1)
    prefix_pad_masks = torch.cat(pad_masks, dim=1)
    prefix_att_masks = torch.tensor(att_masks, dtype=torch.bool, device=prefix_pad_masks.device)
    prefix_att_masks = prefix_att_masks[None, :].expand(prefix_pad_masks.shape[0], len(att_masks))
    return prefix_embs, prefix_pad_masks, prefix_att_masks

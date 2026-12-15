"""PyTorch Gemma prefix reference, adapted from OpenPI 215abfb and optimized/model.py."""

import torch
import torch.nn.functional as F


def _linear(x, weights, name):
    return F.linear(x, weights[name + ".weight"], weights.get(name + ".bias"))


def _position_embedding(x, position_ids, inv_freq, scaling):
    inv_freq = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
    with torch.autocast(device_type=x.device.type, enabled=False):
        freqs = (inv_freq @ position_ids[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * scaling
        sin = emb.sin() * scaling
    return cos.to(x.dtype).unsqueeze(1), sin.to(x.dtype).unsqueeze(1)


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def _repeat_kv(x, groups):
    batch, heads, length, width = x.shape
    return x[:, :, None, :, :].expand(batch, heads, groups, length, width).reshape(
        batch, heads * groups, length, width
    )


def _attention(q, k, v, mask):
    groups = q.shape[1] // k.shape[1]
    k = _repeat_kv(k, groups)
    v = _repeat_kv(v, groups)
    scores = torch.matmul(q, k.transpose(2, 3)) * q.shape[-1]**-0.5
    scores = scores + mask
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probabilities, v).transpose(1, 2).contiguous()


def _mlp(x, weights, name):
    gate = F.gelu(_linear(x, weights, name + ".gate_proj"), approximate="tanh")
    return _linear(gate * _linear(x, weights, name + ".up_proj"), weights, name + ".down_proj")


def _rms_norm(x, weight, eps):
    variance = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    normed = x * torch.rsqrt(variance + eps)
    return (normed * (1.0 + weight.float())).to(x.dtype)


@torch.no_grad()
def prefill(prefix_embs, prefix_pad_masks, prefix_att_masks, weights, config):
    """Return per-layer rotated keys and unrotated values."""
    blocks = torch.cumsum(prefix_att_masks, dim=1)
    mask = (blocks[:, None, :] <= blocks[:, :, None]) & (
        prefix_pad_masks[:, None, :] * prefix_pad_masks[:, :, None]
    )
    dtype = weights["layers.0.self_attn.q_proj.weight"].dtype
    mask = torch.where(mask[:, None, :, :], 0.0, -2.3819763e38).to(dtype)
    position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    x = prefix_embs.to(dtype)
    cos, sin = _position_embedding(
        x, position_ids, weights["rotary_emb.inv_freq"], config["rope_attention_scaling"]
    )
    batch, length = x.shape[:2]
    kv = []
    for index in range(config["num_hidden_layers"]):
        layer = f"layers.{index}"
        residual = x
        x = _rms_norm(x, weights[layer + ".input_layernorm.weight"], config["rms_norm_eps"])
        shape = (batch, length, -1, config["head_dim"])
        q = _linear(x, weights, layer + ".self_attn.q_proj").view(shape).transpose(1, 2)
        k = _linear(x, weights, layer + ".self_attn.k_proj").view(shape).transpose(1, 2)
        v = _linear(x, weights, layer + ".self_attn.v_proj").view(shape).transpose(1, 2)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        kv.append({"key": k, "value": v})
        x = _attention(q, k, v, mask).reshape(batch, length, -1)
        x = residual + _linear(x, weights, layer + ".self_attn.o_proj")
        residual = x
        x = _rms_norm(x, weights[layer + ".post_attention_layernorm.weight"], config["rms_norm_eps"])
        x = residual + _mlp(x, weights, layer + ".mlp")
    # KV is independent of the final hidden-state norm.
    return kv

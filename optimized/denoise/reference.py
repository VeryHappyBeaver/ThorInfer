"""PyTorch action expert, adapted from OpenPI 215abfb and optimized/model.py."""

import math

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


def _adaptive_rms_norm(x, condition, weights, name, eps):
    variance = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    normed = x * torch.rsqrt(variance + eps)
    modulation = _linear(condition, weights, name + ".dense").unsqueeze(1)
    scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
    normed = normed * (1 + scale.float()) + shift.float()
    return normed.to(x.dtype), gate.to(x.dtype)


@torch.no_grad()
def denoise_step(prefix_pad_masks, kv, x_t, timestep, weights, config):
    """Return velocity at the given timestep."""
    width = weights["action_in_proj.weight"].shape[0]
    fraction = torch.linspace(0.0, 1.0, width // 2, dtype=torch.float64, device=timestep.device)
    period = 4e-3 * (4.0 / 4e-3) ** fraction
    scaling = 1.0 / period * 2 * math.pi
    sin_input = scaling[None, :] * timestep[:, None]
    time_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1).to(timestep.dtype)
    time_emb = F.silu(_linear(time_emb, weights, "time_mlp_in"))
    condition = F.silu(_linear(time_emb, weights, "time_mlp_out"))
    x = _linear(x_t, weights, "action_in_proj")
    x = torch.cat([x], dim=1)

    batch, length = x.shape[:2]
    suffix_pad_masks = torch.ones(batch, length, dtype=torch.bool, device=x.device)
    suffix_att_masks = torch.tensor([1] + [0] * (length - 1), dtype=x.dtype, device=x.device)
    blocks = torch.cumsum(suffix_att_masks[None, :].expand(batch, length), dim=1)
    suffix_mask = (blocks[:, None, :] <= blocks[:, :, None]) & (
        suffix_pad_masks[:, None, :] * suffix_pad_masks[:, :, None]
    )
    prefix_mask = prefix_pad_masks[:, None, :].expand(batch, length, prefix_pad_masks.shape[1])
    mask = torch.cat([prefix_mask, suffix_mask], dim=2)
    dtype = weights["layers.0.self_attn.q_proj.weight"].dtype
    mask = torch.where(mask[:, None, :, :], 0.0, -2.3819763e38).to(dtype)
    position_ids = torch.sum(prefix_pad_masks, dim=-1)[:, None] + torch.cumsum(suffix_pad_masks, dim=1) - 1
    x = x.to(dtype)
    cos, sin = _position_embedding(
        x, position_ids, weights["rotary_emb.inv_freq"], config["rope_attention_scaling"]
    )

    for index in range(config["num_hidden_layers"]):
        layer = f"layers.{index}"
        residual = x
        x, gate = _adaptive_rms_norm(x, condition, weights, layer + ".input_layernorm", config["rms_norm_eps"])
        shape = (batch, length, -1, config["head_dim"])
        q = _linear(x, weights, layer + ".self_attn.q_proj").view(shape).transpose(1, 2)
        k = _linear(x, weights, layer + ".self_attn.k_proj").view(shape).transpose(1, 2)
        v = _linear(x, weights, layer + ".self_attn.v_proj").view(shape).transpose(1, 2)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        k = torch.cat([kv[index]["key"], k], dim=2)
        v = torch.cat([kv[index]["value"], v], dim=2)
        x = _attention(q, k, v, mask).reshape(batch, length, -1)
        x = residual + _linear(x, weights, layer + ".self_attn.o_proj") * gate
        residual = x
        x, gate = _adaptive_rms_norm(
            x, condition, weights, layer + ".post_attention_layernorm", config["rms_norm_eps"]
        )
        x = residual + _mlp(x, weights, layer + ".mlp") * gate

    x, _ = _adaptive_rms_norm(x, condition, weights, "norm", config["rms_norm_eps"])
    return _linear(x[:, -x_t.shape[1]:].to(torch.float32), weights, "action_out_proj")


@torch.no_grad()
def denoise(prefix_pad_masks, kv, noise, num_steps, weights, config):
    """Return raw actions with FP32 Euler time accumulation."""
    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=noise.device)
    time = torch.tensor(1.0, dtype=torch.float32, device=noise.device)
    x_t = noise
    while time >= -dt / 2:
        timestep = time.expand(noise.shape[0])
        v_t = denoise_step(prefix_pad_masks, kv, x_t, timestep, weights, config)
        x_t = x_t + dt * v_t
        time += dt
    return x_t

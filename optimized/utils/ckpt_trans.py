"""Pack the official PI0.5 LIBERO checkpoint into offline stage weights."""

import argparse
import hashlib
import math
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


CHECKSUMS = Path(__file__).resolve().parents[2] / "checkpoints" / "SHA256SUMS"
MODEL_PREFIX = "paligemma_with_expert.paligemma.model."
EXPERT_PREFIX = "paligemma_with_expert.gemma_expert.model."
VISION = "vision_tower.vision_model"
# The original GPU packer scales by the FP32 reciprocal of the E4M3 maximum.
INV_FP8_MAX = 1.0 / torch.finfo(torch.float8_e4m3fn).max


def input_checksums():
    entries = {}
    names = {"pi05_libero_pytorch/model.safetensors", "pi05_libero_pytorch/calibration_amax.safetensors"}
    for line in CHECKSUMS.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*")
        if name in names:
            if name in entries:
                raise ValueError(f"Duplicate entry for {name} in {CHECKSUMS}")
            entries[name] = digest
    missing = names - entries.keys()
    if missing:
        raise ValueError(f"Missing entries in {CHECKSUMS}: {', '.join(sorted(missing))}")
    return entries


@contextmanager
def verified_tensors(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path} against {CHECKSUMS}")
        with safe_open(path, framework="pt", device="cpu") as tensors:
            # A concurrent atomic replacement must not change the file between verification and mapping.
            if not os.path.samestat(os.fstat(stream.fileno()), path.stat()):
                raise ValueError(f"{path} was replaced during verification")
            yield tensors


def store_input_scales(output, target, maxima, amax_key):
    """Store the FP32 input divisor and its reciprocal, and return the divisor."""
    amax = maxima.get_tensor(amax_key)
    if amax.shape != (1,) or amax.dtype != torch.float32 or not torch.isfinite(amax).all() or amax.item() <= 0:
        raise ValueError(f"Expected one finite, positive FP32 activation maximum for {amax_key}")
    scale = amax * INV_FP8_MAX
    output[target + ".input_quant_scale"] = scale
    output[target + ".input_quant_inv_scale"] = scale.reciprocal()
    return scale


def quantize_weight(model, source, *, prefix=MODEL_PREFIX):
    """Quantize one original projection branch, keeping its own weight scale."""
    weight = model.get_tensor(prefix + source + ".weight").float()
    scale = weight.abs().amax() * INV_FP8_MAX
    return (weight / scale).to(torch.float8_e4m3fn), scale


def encode_projection(model, maxima, output, target, sources, pad_rows=0, pad_cols=0):
    projection = target.removeprefix(f"{VISION}.encoder.")
    input_scale = store_input_scales(output, target, maxima, f"encode.{projection}.amax")
    weights, biases, accum_scales = [], [], []
    for source in sources:
        weight, weight_scale = quantize_weight(model, source)
        bias = model.get_tensor(MODEL_PREFIX + source + ".bias")
        weights.append(weight)
        biases.append(bias)
        accum_scales.append((weight_scale * input_scale).expand(bias.numel()))

    # Pack Q,K,V in output-row order. The extra FC1/FC2 lanes are zeros;
    # the neutral writeback scale for a padded FC1 row is one.
    output[target + ".fp8_weight"] = F.pad(torch.cat(weights), (0, pad_cols, 0, pad_rows))
    output[target + ".bf16_bias"] = F.pad(torch.cat(biases), (0, pad_rows))
    output[target + ".accum_dequant_scale"] = F.pad(
        torch.cat(accum_scales), (0, pad_rows), value=1.0
    )


def encode_weights(model, maxima, output):
    patch = f"{VISION}.embeddings.patch_embedding"
    weight = model.get_tensor(MODEL_PREFIX + patch + ".weight")
    output[patch + ".fp16_weight"] = F.pad(weight.flatten(1).half(), (0, 52))
    # The runtime keeps the patch bias and position table in FP32.
    output[patch + ".bias"] = model.get_tensor(MODEL_PREFIX + patch + ".bias").float()
    position = f"{VISION}.embeddings.position_embedding.weight"
    output[position] = model.get_tensor(MODEL_PREFIX + position).float()

    # The official safetensors file stores the tied token embedding under lm_head.
    tokens = "language_model.embed_tokens.weight"
    source = MODEL_PREFIX + tokens
    output[tokens] = model.get_tensor((model.metadata() or {}).get(source, source))
    for param in ("weight", "bias"):
        name = f"{VISION}.post_layernorm.{param}"
        output[name] = model.get_tensor(MODEL_PREFIX + name)

    for i in range(27):
        layer = f"{VISION}.encoder.layers.{i}"
        for norm in ("layer_norm1", "layer_norm2"):
            for param in ("weight", "bias"):
                name = f"{layer}.{norm}.{param}"
                output[name] = model.get_tensor(MODEL_PREFIX + name)
        attention = layer + ".self_attn"
        qkv = [f"{attention}.{letter}_proj" for letter in "qkv"]
        encode_projection(model, maxima, output, attention + ".qkv_proj", qkv)
        out = attention + ".out_proj"
        encode_projection(model, maxima, output, out, [out])
        fc1 = layer + ".mlp.fc1"
        fc2 = layer + ".mlp.fc2"
        encode_projection(model, maxima, output, fc1, [fc1], pad_rows=48)
        encode_projection(model, maxima, output, fc2, [fc2], pad_cols=48)

    projector = "multi_modal_projector.linear"
    encode_projection(model, maxima, output, projector, [projector])


def prefill_projection(model, maxima, output, name, branches):
    parent, op = name.rsplit(".", 1)
    projection = name.removeprefix("language_model.")
    input_scale = store_input_scales(output, name, maxima, f"prefill.{projection}.amax")
    weights, coefficients = [], []
    for branch in branches:
        weight, weight_scale = quantize_weight(model, f"{parent}.{branch}")
        weights.append(weight)
        coefficients.append(weight_scale * input_scale)
    if op == "gate_up_proj":
        # The native FC1 epilogue consumes eight Gate rows followed by eight Up rows.
        gate, up = (weight.unflatten(0, (-1, 8)) for weight in weights)
        packed = torch.stack((gate, up), dim=1).flatten(0, 2)
    else:
        packed = torch.cat(weights) if len(weights) > 1 else weights[0]
    output[name + ".fp8_weight"] = packed
    output[name + ".accum_dequant_scale"] = torch.cat(coefficients)


def store_rope(output, name, start, stop):
    # The official policy rounds RoPE frequencies to BF16 before the FP32 phase product.
    inv_freq = (1.0 / (10000 ** (torch.arange(0, 256, 2).float() / 256))).bfloat16()
    phase = torch.arange(start, stop, dtype=torch.float32)[:, None] * inv_freq.float()
    output[name + ".cos_half_bf16"] = phase.cos().bfloat16()
    output[name + ".sin_half_bf16"] = phase.sin().bfloat16()


def prefill_weights(model, maxima, output):
    store_rope(output, "language_model.rotary_emb", -1, 968)
    for i in range(18):
        layer = f"language_model.layers.{i}"
        norms = ("input_layernorm",) if i == 17 else ("input_layernorm", "post_attention_layernorm")
        for norm in norms:
            name = f"{layer}.{norm}"
            weight = model.get_tensor(MODEL_PREFIX + name + ".weight")
            output[name + ".fp16_gamma"] = (1.0 + weight.float()).half()
        att = layer + ".self_attn."
        if i == 17:
            prefill_projection(model, maxima, output, att + "kv_proj", ("k_proj", "v_proj"))
            break
        prefill_projection(model, maxima, output, att + "qkv_proj", ("q_proj", "k_proj", "v_proj"))
        prefill_projection(model, maxima, output, att + "o_proj", ("o_proj",))
        mlp = layer + ".mlp."
        prefill_projection(model, maxima, output, mlp + "gate_up_proj", ("gate_proj", "up_proj"))
        prefill_projection(model, maxima, output, mlp + "down_proj", ("down_proj",))
        for operand in "qkv":
            store_input_scales(output, att + operand, maxima, f"prefill.layers.{i}.self_attn.{operand}.amax")
        q, k, v = (output[att + op + ".input_quant_scale"] for op in "qkv")
        output[att + "score_scale_log2"] = (q * k / 16) * math.log2(math.e)
        output[att + "context_gain"] = (v / 256) / output[att + "o_proj.input_quant_scale"]


def denoise_projection(model, maxima, output, name, branches):
    parent, op = name.rsplit(".", 1)
    target = "gemma_expert." + name
    input_scale = store_input_scales(output, target, maxima, f"denoise.{name}.amax")
    parts, coefficients = [], []
    for branch in branches:
        weight, weight_scale = quantize_weight(model, f"{parent}.{branch}", prefix=EXPERT_PREFIX)
        parts.append(weight)
        coefficients.append(weight_scale * input_scale)
    if op == "qkv_proj":
        q, k, v = parts
        # Within each Q/K head, alternate eight rows from the lower and upper RoPE halves.
        parts = [x.reshape(-1, 2, 16, 8, 1024).transpose(1, 2).reshape(-1, 1024) for x in (q, k)] + [v]
    elif op == "gate_up_proj":
        gate, up = (part.unflatten(0, (-1, 8)) for part in parts)
        parts = [torch.stack((gate, up), dim=1).flatten(0, 2)]
    output[target + ".fp8_weight"] = torch.cat(parts) if len(parts) > 1 else parts[0]
    output[target + ".accum_dequant_scale"] = torch.cat(coefficients)


def denoise_modulation(model, output):
    # Reproduce the official CUDA GEMV for each individual timestep. CPU or batched
    # GEMMs can change both FP32 modulation coefficients and rounded BF16 gates.
    dt = torch.tensor(-0.1, dtype=torch.float32)
    output["schedule.dt"] = dt
    fraction = torch.linspace(0.0, 1.0, 512, dtype=torch.float64, device="cuda")
    period = 4e-3 * (4.0 / 4e-3) ** fraction
    frequency = (1.0 / period) * 2 * math.pi

    def linear_parameters(name):
        return tuple(model.get_tensor(name + "." + key).to(device="cuda", dtype=torch.float32)
                     for key in ("weight", "bias"))

    time_in = linear_parameters("time_mlp_in")
    time_out = linear_parameters("time_mlp_out")
    conditions = []
    time = torch.ones((), dtype=torch.float32, device="cuda")
    device_dt = dt.to("cuda")
    for _ in range(10):
        phase = frequency[None, :] * time
        embedding = torch.cat((phase.sin(), phase.cos()), dim=1).float()
        hidden = F.silu(F.linear(embedding, *time_in))
        conditions.append(F.silu(F.linear(hidden, *time_out)))
        time += device_dt

    alpha = torch.empty((10, 37, 1024), dtype=torch.float32)
    shift = torch.empty_like(alpha)
    gate = torch.empty((10, 36, 1024), dtype=torch.bfloat16)
    norms = [f"layers.{i}.{norm}" for i in range(18) for norm in ("input_layernorm", "post_attention_layernorm")]
    for index, norm in enumerate([*norms, "norm"]):
        dense = linear_parameters(EXPERT_PREFIX + norm + ".dense")
        modulation = torch.cat([F.linear(condition, *dense) for condition in conditions])
        scale, bias, residual_gate = modulation.chunk(3, dim=1)
        alpha[:, index] = 1.0 + scale
        shift[:, index] = bias
        if index < len(norms):
            gate[:, index] = residual_gate.bfloat16()
    output["gemma_expert.adarms.alpha"] = alpha
    output["gemma_expert.adarms.shift"] = shift
    output["gemma_expert.adarms.gate"] = gate


def denoise_weights(model, maxima, output):
    denoise_modulation(model, output)
    store_rope(output, "gemma_expert.rotary_emb", 0, 978)
    for projection in ("action_in_proj", "action_out_proj"):
        for field in ("weight", "bias"):
            name = f"{projection}.{field}"
            output[name] = model.get_tensor(name).float()
    for i in range(18):
        layer = f"layers.{i}."
        att = layer + "self_attn."
        denoise_projection(model, maxima, output, att + "qkv_proj", ("q_proj", "k_proj", "v_proj"))
        denoise_projection(model, maxima, output, att + "o_proj", ("o_proj",))
        denoise_projection(model, maxima, output, layer + "mlp.gate_up_proj", ("gate_proj", "up_proj"))
        denoise_projection(model, maxima, output, layer + "mlp.down_proj", ("down_proj",))
        target = "gemma_expert." + att
        for op in "qkv":
            store_input_scales(output, target + op, maxima, f"denoise.{att}{op}.amax")
        q, k, v = (output[target + op + ".input_quant_scale"] for op in "qkv")
        output[target + "score_scale"] = (q * k) / 16
        output[target + "pv_dequant_scale"] = v * INV_FP8_MAX


STAGES = {
    "encode": (encode_weights, "encode_static_v2"),
    "prefill": (prefill_weights, "prefill_static_v1"),
    "denoise": (denoise_weights, "denoise_static_v2"),
}


def pack_stage(path: Path, stage: str):
    checksums = input_checksums()
    calibration = path.with_name("calibration_amax.safetensors")
    output = {}
    with (
        verified_tensors(calibration, checksums["pi05_libero_pytorch/calibration_amax.safetensors"]) as maxima,
        verified_tensors(path, checksums["pi05_libero_pytorch/model.safetensors"]) as model,
    ):
        if (maxima.metadata() or {}).get("format") != "pi05_calibration_amax_v1":
            raise ValueError(f"Unsupported calibration format in {calibration}")
        build, format_name = STAGES[stage]
        build(model, maxima, output)

    destination = path.with_name(f"{stage}_opt.safetensors")
    # Publish the complete artifact atomically, including when regenerating it.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        save_file(output, pending, metadata={"format": format_name})
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination


def pack_encode(path: Path):
    return pack_stage(path, "encode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the official model.safetensors")
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    print(pack_stage(args.checkpoint, args.stage))


if __name__ == "__main__":
    main()

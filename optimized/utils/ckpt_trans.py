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
E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
E2M1_MAX = 6.0
INV_FP8_MAX = 1.0 / E4M3_MAX
FC1_SFA_BYTES = 8192 * (1024 // 16)
FC1_W_FP4_BYTES = 8192 * (1024 // 2)
FC1_PACKED_BYTES = FC1_SFA_BYTES + FC1_W_FP4_BYTES
FC2_SFA_BYTES = 1024 * (4096 // 16)
FC2_W_FP4_BYTES = 1024 * (4096 // 2)
FC2_PACKED_BYTES = FC2_SFA_BYTES + FC2_W_FP4_BYTES
O_SFA_BYTES = 1024 * (2048 // 16)
O_W_FP4_BYTES = 1024 * (2048 // 2)
O_PACKED_BYTES = O_SFA_BYTES + O_W_FP4_BYTES
QKV_SFA_BYTES = 2560 * (1024 // 16)
QKV_W_FP4_BYTES = 2560 * (1024 // 2)
QKV_PACKED_BYTES = QKV_SFA_BYTES + QKV_W_FP4_BYTES
PREFILL_FC1_SFA_BYTES = 32768 * (2048 // 16)
PREFILL_FC1_W_FP4_BYTES = 32768 * (2048 // 2)
PREFILL_FC1_PACKED_BYTES = PREFILL_FC1_SFA_BYTES + PREFILL_FC1_W_FP4_BYTES
PREFILL_FC2_SFA_BYTES = 2048 * (16384 // 16)
PREFILL_FC2_W_FP4_BYTES = 2048 * (16384 // 2)
PREFILL_FC2_PACKED_BYTES = PREFILL_FC2_SFA_BYTES + PREFILL_FC2_W_FP4_BYTES
# Fixed orthogonal 16-point RHT sign pattern matching MergeNVFP4Kernel, AdaRMSNormNVFP4Kernel, QuantNVFP4Kernel, and PrefillPostLNNVFP4Kernel (H_rht = diag(s) @ H_16 / 4).
RHT16_SIGNS = (1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1)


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


def encode_e2m1_rne_codes(x):
    """Encode FP32 values into 4-bit E2M1 sign-magnitude codes (0..15) using RNE."""
    neg = x < 0
    a = x.abs()
    code = torch.zeros(a.shape, dtype=torch.uint8, device=x.device)
    code = torch.where((a > 0.25) & (a < 0.75), torch.tensor(1, dtype=torch.uint8, device=x.device), code)
    code = torch.where((a >= 0.75) & (a <= 1.25), torch.tensor(2, dtype=torch.uint8, device=x.device), code)
    code = torch.where((a > 1.25) & (a < 1.75), torch.tensor(3, dtype=torch.uint8, device=x.device), code)
    code = torch.where((a >= 1.75) & (a <= 2.5), torch.tensor(4, dtype=torch.uint8, device=x.device), code)
    code = torch.where((a > 2.5) & (a < 3.5), torch.tensor(5, dtype=torch.uint8, device=x.device), code)
    code = torch.where((a >= 3.5) & (a <= 5.0), torch.tensor(6, dtype=torch.uint8, device=x.device), code)
    code = torch.where(a > 5.0, torch.tensor(7, dtype=torch.uint8, device=x.device), code)
    return torch.where(neg, code | 8, code)


def pack_e2m1_pairs(codes):
    """Pack [..., K] 4-bit E2M1 codes into [..., K//2] uint8 (low nibble=even k, high=odd k)."""
    even = codes[..., 0::2]
    odd = codes[..., 1::2]
    return (even & 0x0F) | ((odd & 0x0F) << 4)


def pack_sf_blockscaled_atom(sf_e4m3):
    """Pack [M, K//16] float8_e4m3fn scales into SM100/SM110 BlockScaledBasicChunk(16) layout."""
    m, sk = sf_e4m3.shape
    m_pad = ((m + 127) // 128) * 128
    sk_pad = ((sk + 3) // 4) * 4
    sf_u8 = sf_e4m3.view(torch.uint8)
    if m_pad != m or sk_pad != sk:
        padded = torch.zeros((m_pad, sk_pad), dtype=torch.uint8, device=sf_e4m3.device)
        padded[:m, :sk] = sf_u8
        sf_u8 = padded
    rest_m = m_pad // 128
    rest_k = sk_pad // 4
    packed = (
        sf_u8.view(rest_m, 4, 32, rest_k, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )
    return packed.view(torch.float8_e4m3fn)


def _rht16_matrix(device):
    """Build orthogonal 16x16 Random Hadamard Transform matrix diag(RHT16_SIGNS) @ H_16 / 4."""
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    signs = torch.tensor(RHT16_SIGNS, device=device, dtype=torch.float32)
    return signs[:, None] * (h * 0.25)


def quantize_row_nvfp4(weight_bf16):
    """Quantize [O, I] weight to NVFP4 with per-row global scale w_gs[O]."""
    wf = weight_bf16.float()
    rows, cols = wf.shape
    blocks = wf.view(rows, -1, 16)
    blk_amax = blocks.abs().amax(dim=-1, keepdim=True)
    row_amax = wf.abs().amax(dim=-1)
    gs_row = (row_amax / (E4M3_MAX * E2M1_MAX)).clamp_min(1e-30)
    gs_b = gs_row.view(rows, 1, 1)
    sf_f32 = (blk_amax / (E2M1_MAX * gs_b)).clamp(max=E4M3_MAX)
    sf_e4m3 = sf_f32.to(torch.float8_e4m3fn)
    sf_q = sf_e4m3.float()
    denom = (sf_q * gs_b).clamp_min(1e-30)
    scaled = torch.where(sf_q > 0, blocks / denom, torch.zeros_like(blocks))
    codes = encode_e2m1_rne_codes(scaled).view(rows, cols)
    return pack_e2m1_pairs(codes), sf_e4m3.squeeze(-1), gs_row.contiguous().to(torch.float32)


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


def prefill_gate_up_nvfp4(model, output, name, branches):
    """Pack prefill Gate/Up with block-16 RHT + per-row w_gs[2, 16384] into [SFA (4.0 MiB) | W_fp4 (32.0 MiB)]."""
    parent, _ = name.rsplit(".", 1)
    gate_w = model.get_tensor(f"{MODEL_PREFIX}{parent}.{branches[0]}.weight").to(device="cuda", dtype=torch.float32)
    up_w = model.get_tensor(f"{MODEL_PREFIX}{parent}.{branches[1]}.weight").to(device="cuda", dtype=torch.float32)
    h_rht = _rht16_matrix(gate_w.device)
    gate_w_rot = (gate_w.view(16384, 128, 16) @ h_rht).view(16384, 2048)
    up_w_rot = (up_w.view(16384, 128, 16) @ h_rht).view(16384, 2048)
    gw_p, gsf, g_gs = quantize_row_nvfp4(gate_w_rot)
    uw_p, usf, u_gs = quantize_row_nvfp4(up_w_rot)

    # Interleave 8 Gate rows and 8 Up rows to match FC1NVFP4 epilogue pairing.
    w_il = torch.stack((gw_p.unflatten(0, (-1, 8)), uw_p.unflatten(0, (-1, 8))), dim=1).flatten(0, 2)
    sf_il = torch.stack((gsf.unflatten(0, (-1, 8)), usf.unflatten(0, (-1, 8))), dim=1).flatten(0, 2)
    sfa_packed = pack_sf_blockscaled_atom(sf_il)

    packed_buf = torch.empty(PREFILL_FC1_PACKED_BYTES, dtype=torch.uint8, device="cuda")
    packed_buf[:PREFILL_FC1_SFA_BYTES].copy_(sfa_packed.view(torch.uint8))
    packed_buf[PREFILL_FC1_SFA_BYTES:].copy_(w_il.contiguous().view(-1))

    w_gs = torch.stack((g_gs, u_gs), dim=0).contiguous().to(torch.float32)
    output[name + ".nvfp4_packed"] = packed_buf.cpu()
    output[name + ".weight_global_scale"] = w_gs.cpu()


def prefill_down_nvfp4(model, maxima, output, name):
    """Pack prefill FC2 (down_proj) without RHT-16 + per-row w_gs[2048] into [SFA (2.0 MiB) | W_fp4 (16.0 MiB)]."""
    projection = name.removeprefix("language_model.")
    # Retain down_proj FP8 input scales: FC1NVFP4 quantizes ffn_fp8 using input_quant_inv_scale,
    # and QuantFFNNVFP4Kernel folds input_quant_scale into online per-token FP32 x_gs.
    store_input_scales(output, name, maxima, f"prefill.{projection}.amax")
    down_w = model.get_tensor(f"{MODEL_PREFIX}{name}.weight").to(device="cuda", dtype=torch.float32)
    w_p, sf, w_gs = quantize_row_nvfp4(down_w)
    sfa_packed = pack_sf_blockscaled_atom(sf)

    packed_buf = torch.empty(PREFILL_FC2_PACKED_BYTES, dtype=torch.uint8, device="cuda")
    packed_buf[:PREFILL_FC2_SFA_BYTES].copy_(sfa_packed.view(torch.uint8))
    packed_buf[PREFILL_FC2_SFA_BYTES:].copy_(w_p.contiguous().view(-1))

    output[name + ".nvfp4_packed"] = packed_buf.cpu()
    output[name + ".weight_global_scale"] = w_gs.cpu()


def _prefill_common_weights(model, maxima, output, *, fc1_nvfp4: bool, fc2_nvfp4: bool = False):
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
        if fc1_nvfp4:
            prefill_gate_up_nvfp4(model, output, mlp + "gate_up_proj", ("gate_proj", "up_proj"))
        else:
            prefill_projection(model, maxima, output, mlp + "gate_up_proj", ("gate_proj", "up_proj"))
        if fc2_nvfp4:
            prefill_down_nvfp4(model, maxima, output, mlp + "down_proj")
        else:
            prefill_projection(model, maxima, output, mlp + "down_proj", ("down_proj",))
        for operand in "qkv":
            store_input_scales(output, att + operand, maxima, f"prefill.layers.{i}.self_attn.{operand}.amax")
        q, k, v = (output[att + op + ".input_quant_scale"] for op in "qkv")
        output[att + "score_scale_log2"] = (q * k / 16) * math.log2(math.e)
        output[att + "context_gain"] = (v / 256) / output[att + "o_proj.input_quant_scale"]


def prefill_weights(model, maxima, output):
    """Build FP8 prefill weights (prefill_static_v1, 449 tensors)."""
    _prefill_common_weights(model, maxima, output, fc1_nvfp4=False, fc2_nvfp4=False)


def prefill_nvfp4_weights(model, maxima, output):
    """Build NVFP4 FC1+FC2 prefill weights (prefill_static_v3, 415 tensors)."""
    _prefill_common_weights(model, maxima, output, fc1_nvfp4=True, fc2_nvfp4=True)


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


def denoise_qkv_nvfp4(model, output, name, branches):
    """Pack denoise QKV with block-16 RHT + per-row w_gs[2560] + Q/K 8-row RoPE interleave into [SFA | W_fp4]."""
    parent, _ = name.rsplit(".", 1)
    target = "gemma_expert." + name
    wq = model.get_tensor(f"{EXPERT_PREFIX}{parent}.{branches[0]}.weight").to(device="cuda", dtype=torch.float32)
    wk = model.get_tensor(f"{EXPERT_PREFIX}{parent}.{branches[1]}.weight").to(device="cuda", dtype=torch.float32)
    wv = model.get_tensor(f"{EXPERT_PREFIX}{parent}.{branches[2]}.weight").to(device="cuda", dtype=torch.float32)
    h_rht = _rht16_matrix(wq.device)

    def _rot_quant(w):
        rows = w.shape[0]
        return quantize_row_nvfp4((w.view(rows, 64, 16) @ h_rht).view(rows, 1024))

    qw, qsf, qgs = _rot_quant(wq)
    kw, ksf, kgs = _rot_quant(wk)
    vw, vsf, vgs = _rot_quant(wv)

    # Alternate 8 lower-half and 8 upper-half RoPE rows per Q/K head, matching QKVNVFP4Kernel epilogue.
    def _interleave_qk_2d(t):
        cols = t.shape[1]
        return t.reshape(-1, 2, 16, 8, cols).transpose(1, 2).reshape(-1, cols)

    def _interleave_qk_1d(t):
        return t.reshape(-1, 2, 16, 8).transpose(1, 2).reshape(-1)

    w_cat = torch.cat((_interleave_qk_2d(qw), _interleave_qk_2d(kw), vw), dim=0).contiguous()
    sf_cat = torch.cat((_interleave_qk_2d(qsf), _interleave_qk_2d(ksf), vsf), dim=0).contiguous()
    w_gs = torch.cat((_interleave_qk_1d(qgs), _interleave_qk_1d(kgs), vgs), dim=0).contiguous().to(torch.float32)
    sfa_packed = pack_sf_blockscaled_atom(sf_cat)

    packed_buf = torch.empty(QKV_PACKED_BYTES, dtype=torch.uint8, device="cuda")
    packed_buf[:QKV_SFA_BYTES].copy_(sfa_packed.view(torch.uint8))
    packed_buf[QKV_SFA_BYTES:].copy_(w_cat.view(-1))

    output[target + ".nvfp4_packed"] = packed_buf.cpu()
    output[target + ".weight_global_scale"] = w_gs.cpu()


def denoise_out_nvfp4(model, output, name):
    """Pack denoise O projection with block-16 RHT + per-row w_gs into [SFA (128 KiB) | W_fp4 (1,024 KiB)]."""
    target = "gemma_expert." + name
    out_w = model.get_tensor(f"{EXPERT_PREFIX}{name}.weight").to(device="cuda", dtype=torch.float32)
    h_rht = _rht16_matrix(out_w.device)
    out_w_rot = (out_w.view(1024, 128, 16) @ h_rht).view(1024, 2048)
    w_p, sf, w_gs_row = quantize_row_nvfp4(out_w_rot)
    sfa_packed = pack_sf_blockscaled_atom(sf)

    packed_buf = torch.empty(O_PACKED_BYTES, dtype=torch.uint8, device="cuda")
    packed_buf[:O_SFA_BYTES].copy_(sfa_packed.view(torch.uint8))
    packed_buf[O_SFA_BYTES:].copy_(w_p.contiguous().view(-1))

    output[target + ".nvfp4_packed"] = packed_buf.cpu()
    output[target + ".weight_global_scale"] = w_gs_row.cpu()


def denoise_gate_up_nvfp4(model, output, name, branches):
    """Pack denoise Gate/Up with block-16 RHT + per-row w_gs[2, 4096] into [SFA (0.5 MiB) | W_fp4 (4.0 MiB)] NVFP4."""
    parent, _ = name.rsplit(".", 1)
    target = "gemma_expert." + name
    gate_w = model.get_tensor(f"{EXPERT_PREFIX}{parent}.{branches[0]}.weight").to(device="cuda", dtype=torch.float32)
    up_w = model.get_tensor(f"{EXPERT_PREFIX}{parent}.{branches[1]}.weight").to(device="cuda", dtype=torch.float32)
    h_rht = _rht16_matrix(gate_w.device)
    gate_w_rot = (gate_w.view(4096, 64, 16) @ h_rht).view(4096, 1024)
    up_w_rot = (up_w.view(4096, 64, 16) @ h_rht).view(4096, 1024)
    gw_p, gsf, g_gs = quantize_row_nvfp4(gate_w_rot)
    uw_p, usf, u_gs = quantize_row_nvfp4(up_w_rot)

    # Interleave 8 Gate rows and 8 Up rows to match GateUpKernel epilogue pairing.
    w_il = torch.stack((gw_p.unflatten(0, (-1, 8)), uw_p.unflatten(0, (-1, 8))), dim=1).flatten(0, 2)
    sf_il = torch.stack((gsf.unflatten(0, (-1, 8)), usf.unflatten(0, (-1, 8))), dim=1).flatten(0, 2)
    sfa_packed = pack_sf_blockscaled_atom(sf_il)

    packed_buf = torch.empty(FC1_PACKED_BYTES, dtype=torch.uint8, device="cuda")
    packed_buf[:FC1_SFA_BYTES].copy_(sfa_packed.view(torch.uint8))
    packed_buf[FC1_SFA_BYTES:].copy_(w_il.contiguous().view(-1))

    w_gs = torch.stack((g_gs, u_gs), dim=0).contiguous().to(torch.float32)
    output[target + ".nvfp4_packed"] = packed_buf.cpu()
    output[target + ".weight_global_scale"] = w_gs.cpu()


def denoise_down_nvfp4(model, output, name):
    """Pack denoise Down (FC2) with block-16 RHT + per-row w_gs into [SFA (0.25 MiB) | W_fp4 (2.00 MiB)]."""
    target = "gemma_expert." + name
    down_w = model.get_tensor(f"{EXPERT_PREFIX}{name}.weight").to(device="cuda", dtype=torch.float32)
    h_rht = _rht16_matrix(down_w.device)
    down_w_rot = (down_w.view(1024, 256, 16) @ h_rht).view(1024, 4096)
    w_p, sf, w_gs_row = quantize_row_nvfp4(down_w_rot)
    sfa_packed = pack_sf_blockscaled_atom(sf)

    packed_buf = torch.empty(FC2_PACKED_BYTES, dtype=torch.uint8, device="cuda")
    packed_buf[:FC2_SFA_BYTES].copy_(sfa_packed.view(torch.uint8))
    packed_buf[FC2_SFA_BYTES:].copy_(w_p.contiguous().view(-1))

    output[target + ".nvfp4_packed"] = packed_buf.cpu()
    output[target + ".weight_global_scale"] = w_gs_row.cpu()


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


def _denoise_common_header(model, output):
    denoise_modulation(model, output)
    store_rope(output, "gemma_expert.rotary_emb", 0, 978)
    for projection in ("action_in_proj", "action_out_proj"):
        for field in ("weight", "bias"):
            name = f"{projection}.{field}"
            output[name] = model.get_tensor(name).float()


def _denoise_common_attention_scales(maxima, output, att):
    target = "gemma_expert." + att
    for op in "qkv":
        store_input_scales(output, target + op, maxima, f"denoise.{att}{op}.amax")
    q, k, v = (output[target + op + ".input_quant_scale"] for op in "qkv")
    output[target + "score_scale"] = (q * k) / 16
    output[target + "pv_dequant_scale"] = v * INV_FP8_MAX


def denoise_weights(model, maxima, output):
    """Build FP8 denoise weights (denoise_static_v2, 442 tensors)."""
    _denoise_common_header(model, output)
    for i in range(18):
        layer = f"layers.{i}."
        att = layer + "self_attn."
        denoise_projection(model, maxima, output, att + "qkv_proj", ("q_proj", "k_proj", "v_proj"))
        denoise_projection(model, maxima, output, att + "o_proj", ("o_proj",))
        denoise_projection(model, maxima, output, layer + "mlp.gate_up_proj", ("gate_proj", "up_proj"))
        denoise_projection(model, maxima, output, layer + "mlp.down_proj", ("down_proj",))
        _denoise_common_attention_scales(maxima, output, att)


def denoise_nvfp4_weights(model, maxima, output):
    """Build unified 4-projection NVFP4 denoise weights (denoise_static_v8, 298 tensors)."""
    _denoise_common_header(model, output)
    for i in range(18):
        layer = f"layers.{i}."
        att = layer + "self_attn."
        denoise_qkv_nvfp4(model, output, att + "qkv_proj", ("q_proj", "k_proj", "v_proj"))
        denoise_out_nvfp4(model, output, att + "o_proj")
        denoise_gate_up_nvfp4(model, output, layer + "mlp.gate_up_proj", ("gate_proj", "up_proj"))
        denoise_down_nvfp4(model, output, layer + "mlp.down_proj")
        _denoise_common_attention_scales(maxima, output, att)


STAGES = {
    "encode": (encode_weights, "encode_static_v2", "encode_opt.safetensors"),
    "prefill": (prefill_weights, "prefill_static_v1", "prefill_opt.safetensors"),
    "prefill_nvfp4": (prefill_nvfp4_weights, "prefill_static_v3", "prefill_nvfp4_opt.safetensors"),
    "denoise": (denoise_weights, "denoise_static_v2", "denoise_opt.safetensors"),
    "denoise_nvfp4": (denoise_nvfp4_weights, "denoise_static_v8", "denoise_nvfp4_opt.safetensors"),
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
        build, format_name, filename = STAGES[stage]
        build(model, maxima, output)

    destination = path.with_name(filename)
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

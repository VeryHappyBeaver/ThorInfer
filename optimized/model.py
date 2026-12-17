"""Independent pi0.5 inference, adapted from OpenPI commit 215abfb.

Source: openpi/models_pytorch/pi0_pytorch.py and preprocessing_pytorch.py.
Keep checkpoint names and inference boundaries compatible with the baseline.
Backbone modules are reused; training and pi0-only paths are excluded.
"""

import gc
from importlib import import_module
import json
import math
import os
from pathlib import Path

import safetensors.torch
from safetensors import safe_open
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.auto import CONFIG_MAPPING

import openpi.models.gemma as _gemma
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
from openpi.models_pytorch.preprocessing_pytorch import IMAGE_KEYS, IMAGE_RESOLUTION
from openpi.shared import image_tools

from optimized.policy import IMAGE_COUNT
from optimized.utils.fused_graph import resolve_fused_graph
from optimized.utils.precision import packed_weights_spec, resolve_stage_precision


PACKED_STAGES = ("encode", "prefill", "denoise")


def _is_opt_implementation(stage, implementation):
    return getattr(implementation, "__module__", None) == f"optimized.{stage}.opt_implement"


def has_packed_weights(checkpoint):
    checkpoint = Path(checkpoint)
    return all((checkpoint / packed_weights_spec(stage)[0]).is_file() for stage in PACKED_STAGES)


def can_load_packed_only(checkpoint):
    """Return True when all three stages use opt_implement and all packed stage weights exist."""
    full_model = os.environ.get("PROFILE_FULL_MODEL", "").strip().lower() in ("1", "true", "yes", "on")
    if full_model:
        return False
    if not all(_is_opt_implementation(stage, _select_stage(stage)) for stage in PACKED_STAGES):
        return False
    return has_packed_weights(checkpoint)


def _check_image_count(stage, implementation):
    if _is_opt_implementation(stage, implementation):
        supported = getattr(implementation, "SUPPORTED_IMAGE_COUNTS", (3,))
        if IMAGE_COUNT not in supported:
            raise ValueError(f"{stage} opt_implement supports IMAGE_COUNT in {supported}, got {IMAGE_COUNT}")


def _check_precision(stage, implementation):
    if _is_opt_implementation(stage, implementation):
        supported = getattr(implementation, "SUPPORTED_PRECISIONS", ("fp8",))
        resolve_stage_precision(stage, supported=supported)


def _select_stage(stage):
    choice = os.environ.get(f"{stage.upper()}_IMPL", os.environ.get("STAGE_IMPL", "opt_implement"))
    if choice not in ("reference", "opt_implement"):
        raise ValueError(f"{stage.upper()}_IMPL must be reference or opt_implement, got {choice!r}")
    implementation = getattr(import_module(f"optimized.{stage}.{choice}"), stage)
    _check_image_count(stage, implementation)
    _check_precision(stage, implementation)
    return implementation


def stage_weights(model, stage, implementation):
    """Built-ins receive exactly their own weights. External candidates may use either layout."""
    module = getattr(implementation, "__module__", None)
    is_opt = _is_opt_implementation(stage, implementation)
    is_ref = module == f"optimized.{stage}.reference"
    _check_image_count(stage, implementation)
    _check_precision(stage, implementation)
    if getattr(model, "_packed_only", False):
        if not is_opt:
            raise RuntimeError(
                f"Packed-only model cannot provide BF16 weights for non-opt implementation {implementation}"
            )
        return model._stage_weights[stage]
    backbone = model.paligemma_with_expert
    if stage == "encode":
        trunk = backbone.paligemma.model
        vision = trunk.vision_tower.vision_model.config
        config = {key: getattr(vision, key) for key in ("num_hidden_layers", "num_attention_heads", "layer_norm_eps")}
    else:
        trunk = backbone.paligemma.language_model if stage == "prefill" else backbone.gemma_expert.model
        config = {key: getattr(trunk.config, key) for key in ("num_hidden_layers", "head_dim", "rms_norm_eps")}

    weights = {}
    if not is_opt:
        if stage == "encode":
            weights = {key: value for key, value in trunk.state_dict().items()
                       if key.startswith(("vision_tower.", "multi_modal_projector."))
                       or key == "language_model.embed_tokens.weight"}
        else:
            weights = {key: value for key, value in trunk.state_dict().items()
                       if stage == "denoise" or key.startswith("layers.")}
            weights["rotary_emb.inv_freq"] = trunk.rotary_emb.inv_freq.detach()
            config["rope_attention_scaling"] = trunk.rotary_emb.attention_scaling
            if stage == "denoise":
                for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
                    weights.update({f"{name}.{key}": value for key, value in getattr(model, name).state_dict().items()})
    if not is_ref:
        precision = resolve_stage_precision(
            stage, supported=getattr(implementation, "SUPPORTED_PRECISIONS", None),
        )
        cache_key = (stage, precision)
        packed = model._packed_weights.get(cache_key)
        if packed is None:
            packed = _load_packed_weights(
                model._checkpoint_dir, stage, model.action_in_proj.weight.device, precision=precision,
            )
            model._packed_weights[cache_key] = packed
        if is_opt:
            return packed, config
        weights.update(packed)
    return weights, config


def _load_packed_weights(checkpoint, stage, device, *, precision=None):
    filename, format_name = packed_weights_spec(stage, precision)
    path = Path(checkpoint) / filename
    with safe_open(path, framework="pt", device=str(device)) as artifact:
        if (artifact.metadata() or {}).get("format") != format_name:
            raise ValueError(f"Regenerate {path} with ckpt_trans.py for {format_name}")
        return {key: artifact.get_tensor(key) for key in artifact.keys()}


def _stage_config_from_checkpoint(checkpoint, stage):
    defaults = Pi0Config(pi05=True)
    meta_path = Path(checkpoint) / "config.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if stage == "encode":
        vision = CONFIG_MAPPING["paligemma"]().vision_config
        return {key: getattr(vision, key) for key in ("num_hidden_layers", "num_attention_heads", "layer_norm_eps")}
    if stage == "prefill":
        vlm_cfg = _gemma.get_config(meta.get("paligemma_variant", defaults.paligemma_variant))
        text = CONFIG_MAPPING["paligemma"]().text_config
        return {"num_hidden_layers": vlm_cfg.depth, "head_dim": vlm_cfg.head_dim, "rms_norm_eps": text.rms_norm_eps}
    if stage == "denoise":
        expert_cfg = _gemma.get_config(meta.get("action_expert_variant", defaults.action_expert_variant))
        expert = CONFIG_MAPPING["gemma"](
            head_dim=expert_cfg.head_dim,
            hidden_size=expert_cfg.width,
            intermediate_size=expert_cfg.mlp_dim,
            num_attention_heads=expert_cfg.num_heads,
            num_hidden_layers=expert_cfg.depth,
            num_key_value_heads=expert_cfg.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=True,
            adarms_cond_dim=expert_cfg.width,
        )
        return {key: getattr(expert, key) for key in ("num_hidden_layers", "head_dim", "rms_norm_eps")}
    raise ValueError(f"Unknown stage: {stage!r}")


def load_stage_weights(checkpoint, stage, implementation, *, device="cuda"):
    """Load packed weights directly for opt-only implementations, else fall back to the full policy."""
    _check_image_count(stage, implementation)
    _check_precision(stage, implementation)
    module = getattr(implementation, "__module__", None)
    is_opt = module == f"optimized.{stage}.opt_implement"
    packed_only = is_opt or bool(getattr(implementation, "PACKED_WEIGHTS_ONLY", False))
    full_model = os.environ.get("PROFILE_FULL_MODEL", "").strip().lower() in ("1", "true", "yes", "on")
    if packed_only and not full_model:
        checkpoint = Path(checkpoint)
        precision = resolve_stage_precision(
            stage, supported=getattr(implementation, "SUPPORTED_PRECISIONS", None),
        )
        return (
            _load_packed_weights(checkpoint, stage, device, precision=precision),
            _stage_config_from_checkpoint(checkpoint, stage),
        )
    from optimized.utils.benchmark import load_stage_policy

    model = load_stage_policy(checkpoint)._model
    return stage_weights(model, stage, implementation)


def create_sinusoidal_pos_embedding(
    time: Tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Match the baseline's float64 frequency construction and operation order."""
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def make_att_2d_masks(pad_masks, att_masks):
    """Allow valid keys in the same or an earlier attention block."""
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class OptimizedPI0Pytorch(nn.Module):
    """Pi0.5 inference with the original sample_actions interface."""

    def __init__(self, config, *, packed_only=False):
        super().__init__()
        if not config.pi05:
            raise ValueError("OptimizedPI0Pytorch supports pi0.5 inference only")
        self.ENCODE_IMPL = _select_stage("encode")
        self.PREFILL_IMPL = _select_stage("prefill")
        self.DENOISE_IMPL = _select_stage("denoise")
        self.config = config
        self.pi05 = config.pi05
        self._packed_only = packed_only
        self._fused_runner = None
        self._gc_frozen = False
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

        if not packed_only:
            paligemma_config = _gemma.get_config(config.paligemma_variant)
            action_expert_config = _gemma.get_config(config.action_expert_variant)
            self.paligemma_with_expert = PaliGemmaWithExpertModel(
                paligemma_config,
                action_expert_config,
                use_adarms=[False, True],
                precision=config.dtype,
            )
            self.action_in_proj = nn.Linear(config.action_dim, action_expert_config.width)
            self.action_out_proj = nn.Linear(action_expert_config.width, config.action_dim)
            self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
            self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        torch.set_float32_matmul_precision("high")
        if config.pytorch_compile_mode is not None:
            self.sample_actions = torch.compile(self.sample_actions, mode=config.pytorch_compile_mode)

    def _apply(self, fn, recurse=True):
        # Policy moves the model after checkpoint loading and BF16 conversion.
        super()._apply(fn, recurse=recurse)
        self._packed_weights = {}
        self._stage_weights = {}
        self._fused_runner = None
        if not hasattr(self, "_checkpoint_dir"):
            return self
        if self._packed_only:
            device = self._device_anchor.device
            for stage in PACKED_STAGES:
                precision = resolve_stage_precision(stage)
                packed = _load_packed_weights(self._checkpoint_dir, stage, device, precision=precision)
                self._packed_weights[(stage, precision)] = packed
                self._stage_weights[stage] = (packed, _stage_config_from_checkpoint(self._checkpoint_dir, stage))
            return self
        self._stage_weights = {
            stage: stage_weights(self, stage, fn) for stage, fn in self.stage_implementations().items()
            if fn is not None
        }
        return self

    def stage_implementations(self):
        return {"encode": self.ENCODE_IMPL, "prefill": self.PREFILL_IMPL, "denoise": self.DENOISE_IMPL}

    def _can_use_fused_graph(self, num_steps=10) -> bool:
        """Return True when all three opt_implement stages can run inside one zero-copy CUDA Graph."""
        if not resolve_fused_graph():
            return False
        if self.config.pytorch_compile_mode is not None or num_steps != 10:
            return False
        # Instance-level overrides (e.g. optimized/model_latency.py breakdown hooks) require per-stage dispatch.
        if any(stage in self.__dict__ for stage in PACKED_STAGES):
            return False
        return all(_is_opt_implementation(stage, fn) for stage, fn in self.stage_implementations().items())

    def _maybe_freeze_gc(self) -> None:
        """Freeze long-lived imported/JIT objects out of Gen-2 GC after initial capture."""
        if self._gc_frozen or not self._packed_only:
            return
        if os.environ.get("GC_FREEZE", "1").strip().lower() in ("0", "false", "no", "off"):
            self._gc_frozen = True
            return
        if not all(_is_opt_implementation(stage, fn) for stage, fn in self.stage_implementations().items()):
            self._gc_frozen = True
            return
        gc.collect()
        gc.freeze()
        self._gc_frozen = True

    def _sample_actions_fused(self, images, img_masks, lang_tokens, lang_masks, noise, num_steps) -> Tensor:
        from optimized.fused_runner import FusedGraphRunner, build_fused_signature

        enc_cfg = self._stage_weights["encode"][1]
        pre_cfg = self._stage_weights["prefill"][1]
        den_cfg = self._stage_weights["denoise"][1]
        signature, resolved = build_fused_signature(
            images, img_masks, lang_tokens, lang_masks, noise, num_steps,
            enc_cfg, pre_cfg, den_cfg,
        )
        runner = self._fused_runner
        if runner is None or not runner.matches(self._stage_weights, signature, images[0].device):
            self._fused_runner = None
            runner = FusedGraphRunner(
                images, img_masks, lang_tokens, lang_masks, noise, num_steps,
                self._stage_weights, signature, resolved,
            )
            self._fused_runner = runner
        else:
            runner.update_inputs(images, img_masks, lang_tokens, lang_masks, noise)
        return runner.replay()

    def execution_description(self):
        stages = self.stage_implementations()
        opt_precisions = {
            stage: resolve_stage_precision(
                stage, supported=getattr(fn, "SUPPORTED_PRECISIONS", ("fp8",)),
            )
            for stage, fn in stages.items()
            if fn is not None and _is_opt_implementation(stage, fn)
        }
        if not opt_precisions:
            precision = "selective_BF16/FP32"
        elif "nvfp4" in opt_precisions.values():
            precision = "FP8+NVFP4"
        else:
            precision = "FP8_mixed"
        names = " ".join(f"{stage}={fn.__module__}:{fn.__name__}" if fn else f"{stage}=original"
                         for stage, fn in stages.items())
        graph = "fused" if self._can_use_fused_graph() else "per_stage"
        return f"image_count={IMAGE_COUNT} mode=eager precision={precision} graph={graph} {names}"

    def prepare(self, observation):
        """Prepare images in the baseline order, retaining their input layout."""
        images = []
        img_masks = []
        for key in IMAGE_KEYS[:IMAGE_COUNT]:
            image = observation.images[key]
            is_channels_first = image.shape[1] == 3
            if is_channels_first:
                image = image.permute(0, 2, 3, 1)
            if image.shape[1:3] != IMAGE_RESOLUTION:
                image = image_tools.resize_with_pad_torch(image, *IMAGE_RESOLUTION)
            if is_channels_first:
                image = image.permute(0, 3, 1, 2)
            images.append(image)
            if key in observation.image_masks:
                img_masks.append(observation.image_masks[key])
            else:
                img_masks.append(torch.ones(
                    observation.state.shape[:-1], dtype=torch.bool, device=observation.state.device
                ))
        return (
            images,
            img_masks,
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    def encode(self, images, img_masks, lang_tokens, lang_masks):
        """Encode images and language tokens into the prefill prefix."""
        if self.ENCODE_IMPL is not None:
            weights, config = self._stage_weights["encode"]
            return self.ENCODE_IMPL(images, img_masks, lang_tokens, lang_masks, weights, config)
        embs = []
        pad_masks = []
        att_masks = []
        for img, img_mask in zip(images, img_masks, strict=True):
            img_emb = self.paligemma_with_expert.embed_image(img)
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :].expand(pad_masks.shape[0], len(att_masks))
        return embs, pad_masks, att_masks

    def embed_suffix(self, state, noisy_actions, timestep):
        """Encode actions and the timestep; pi0.5 receives state through the prefix."""
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)
        action_emb = self.action_in_proj(noisy_actions)
        time_emb = self.time_mlp_in(time_emb)
        time_emb = F.silu(time_emb)
        time_emb = self.time_mlp_out(time_emb)
        adarms_cond = F.silu(time_emb)

        bsize, action_time_dim = action_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        # Retain the baseline concatenations and mask dtype for the initial equivalent implementation.
        embs = torch.cat([action_emb], dim=1)
        pad_masks = torch.cat([action_time_mask], dim=1)
        att_masks = [1] + [0] * (self.config.action_horizon - 1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks, adarms_cond

    def _prepare_attention_masks_4d(self, att_2d_masks):
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=10) -> Tensor:
        """Run prepare, encode, prefill and denoise; return [batch, horizon, action_dim]."""
        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        # Prepare.
        images, img_masks, lang_tokens, lang_masks, state = self.prepare(observation)

        if self._can_use_fused_graph(num_steps):
            actions = self._sample_actions_fused(images, img_masks, lang_tokens, lang_masks, noise, num_steps)
            if not self._gc_frozen:
                self._maybe_freeze_gc()
            return actions

        # Encode.
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.encode(images, img_masks, lang_tokens, lang_masks)

        # Prefill.
        past_key_values = self.prefill(prefix_embs, prefix_pad_masks, prefix_att_masks)

        # Denoise.
        actions = self.denoise(device, state, prefix_pad_masks, past_key_values, noise, num_steps)
        if not self._gc_frozen:
            self._maybe_freeze_gc()
        return actions

    def prefill(self, prefix_embs, prefix_pad_masks, prefix_att_masks):
        """Build prefix attention masks and positions, then return the KV cache."""
        if self.PREFILL_IMPL is not None:
            weights, config = self._stage_weights["prefill"]
            kv = self.PREFILL_IMPL(prefix_embs, prefix_pad_masks, prefix_att_masks, weights, config)
            return DynamicCache.from_legacy_cache(tuple((layer["key"], layer["value"]) for layer in kv))
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        return past_key_values

    def denoise(self, device, state, prefix_pad_masks, past_key_values, noise, num_steps) -> Tensor:
        """Run the complete denoising schedule and Euler updates; return raw actions."""
        if self.DENOISE_IMPL is not None:
            weights, config = self._stage_weights["denoise"]
            kv = [{"key": key, "value": value} for key, value in past_key_values]
            return self.DENOISE_IMPL(prefix_pad_masks, kv, noise, num_steps, weights, config)
        bsize = state.shape[0]
        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t + dt * v_t
            time += dt
        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)


class OptimizedPi0Config(Pi0Config):
    """Use the official policy factory with the independent inference model."""

    def load_pytorch(self, train_config, weight_path: str):
        model = OptimizedPI0Pytorch(config=train_config.model)
        safetensors.torch.load_model(model, weight_path)
        model._checkpoint_dir = Path(weight_path).parent
        return model


def create_packed_policy(
    train_config,
    checkpoint_dir,
    *,
    repack_transforms=None,
    sample_kwargs=None,
    default_prompt=None,
    norm_stats=None,
    pytorch_device=None,
):
    """Create an optimized Policy directly from packed stage weights without loading model.safetensors."""
    from openpi import transforms
    from openpi.policies import policy as _policy
    from openpi.shared import download
    from openpi.training import checkpoints as _checkpoints

    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = Path(download.maybe_download(str(checkpoint_dir)))

    model = OptimizedPI0Pytorch(config=train_config.model, packed_only=True)
    model._checkpoint_dir = checkpoint_dir

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    if pytorch_device is None:
        pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=True,
        pytorch_device=pytorch_device,
    )

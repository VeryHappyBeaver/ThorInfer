"""Dump model I/O and prepare/encode/prefill/denoise tensors using the real policy.

Each images_2 or images_3 directory receives model.pt and stages.pt (CPU tensors).
Replay prepare from model.inputs.observation; encode from stages.prepare;
prefill from stages.encode; denoise from state, prefix_pad_masks, KV and noise.
Prefill replay includes mask/position construction before the prefix forward.
Denoise replay includes dt/time setup, all denoise steps and Euler updates.
The hooks capture boundary tensors; replay runs the surrounding stage operations.
The saved noise is explicit, so prepare does not generate random noise.
"""
from contextlib import ExitStack
from dataclasses import fields
import hashlib
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
import torch
import tyro

from infer import DEFAULT_CHECKPOINT, load_observation, load_policy
from infer_latency import prepare_policy_for_benchmark
from optimized.policy import IMAGE_COUNT, dump_dir, install_two_camera_input_transform

# Match the stage outputs unpacked by PI0Pytorch.sample_actions.
PREPARE_FIELDS = ("images", "img_masks", "lang_tokens", "lang_masks", "state")
ENCODE_FIELDS = ("prefix_embs", "prefix_pad_masks", "prefix_att_masks")


def prepare_two_cameras(observation, *, train=True):
    from openpi.models_pytorch.preprocessing_pytorch import IMAGE_KEYS, preprocess_observation_pytorch

    obs = preprocess_observation_pytorch(observation, train=train, image_keys=IMAGE_KEYS[:2])
    return (list(obs.images.values()), list(obs.image_masks.values()),
            obs.tokenized_prompt, obs.tokenized_prompt_mask, obs.state)


def snapshot(value):
    """Copy immediately: views such as timestep can change after a hook returns."""
    return jax.tree.map(
        lambda x: x.detach().to(device="cpu", copy=True) if isinstance(x, torch.Tensor) else x,
        value,
    )


def capture(policy, observation, noise):
    model = policy._model
    backbone = model.paligemma_with_expert
    original_sample = policy._sample_actions
    original_prepare = model._preprocess_observation
    original_encode = model.embed_prefix
    original_forward = backbone.forward
    original_step = model.denoise_step
    model_data = {}
    stages = {"denoise": {"steps": []}}

    def sample_call(device, observation, noise=None, num_steps=10):
        inputs = {
            "observation": {field.name: getattr(observation, field.name) for field in fields(observation)},
            "noise": noise,
            "num_steps": num_steps,
        }
        model_data["inputs"] = snapshot(inputs)
        actions = original_sample(device, observation, noise=noise, num_steps=num_steps)
        model_data["outputs"] = snapshot({"actions": actions})
        return actions

    def prepare_call(*args, **kwargs):
        values = original_prepare(*args, **kwargs)
        stages["prepare"] = snapshot(dict(zip(PREPARE_FIELDS, values, strict=True)))
        return values

    def encode_call(*args, **kwargs):
        values = original_encode(*args, **kwargs)
        stages["encode"] = snapshot(dict(zip(ENCODE_FIELDS, values, strict=True)))
        return values

    def prefill_call(*args, **kwargs):
        # The shared forward also serves the expert; capture only prefix outputs.
        values = original_forward(*args, **kwargs)
        if kwargs["inputs_embeds"][1] is None:
            cache = values[1]
            stages["prefill"] = snapshot({
                "kv": [{"key": cache[i][0], "value": cache[i][1]} for i in range(len(cache))]
            })
        return values

    def denoise_call(state, prefix_pad_masks, past_key_values, x_t, timestep):
        entry = snapshot({"x_t": x_t, "timestep": timestep})
        v_t = original_step(state, prefix_pad_masks, past_key_values, x_t, timestep)
        entry["v_t"] = snapshot(v_t)
        stages["denoise"]["steps"].append(entry)
        return v_t

    with ExitStack() as stack:
        for obj, name, replacement in (
            (policy, "_sample_actions", sample_call),
            (model, "_preprocess_observation", prepare_call),
            (model, "embed_prefix", encode_call),
            (backbone, "forward", prefill_call),
            (model, "denoise_step", denoise_call),
        ):
            stack.enter_context(patch.object(obj, name, replacement))
        policy.infer(observation, noise=noise)
    return model_data, stages


def main(
    dataset: Path = Path("dataset/pi05_libero"),
    checkpoint: Path = DEFAULT_CHECKPOINT,
    seed: int = 7,
    num_steps: int = 10,
    case_ids: tuple[str, ...] = (),
):
    """Load the baseline once and dump each selected observation.

    Args:
        dataset: Root containing suite/task_XX/observation.npz.
        checkpoint: Official PyTorch checkpoint and normalization assets.
        seed: Base noise seed; each case ID derives a stable seed.
        num_steps: Number of denoising steps.
        case_ids: Optional dataset-relative case IDs; empty selects all observations.
    """
    if num_steps < 1:
        raise ValueError("Require num_steps >= 1")
    observations = {
        str(path.parent.relative_to(dataset)): path
        for path in sorted(dataset.glob("*/task_*/observation.npz"))
    }
    if not observations or set(case_ids) - observations.keys():
        raise ValueError("No observations found, or unknown case_ids")
    selected = {key: path for key, path in observations.items() if not case_ids or key in case_ids}
    # Protect existing dumps before loading the model.
    for path in selected.values():
        for name in ("model.pt", "stages.pt"):
            if (dump_dir(path.parent) / name).exists():
                raise FileExistsError(dump_dir(path.parent) / name)

    repo_root = Path(__file__).resolve().parents[1]
    checkpoint_path = checkpoint.resolve()
    if checkpoint_path.is_relative_to(repo_root):
        checkpoint_path = checkpoint_path.relative_to(repo_root)

    policy = load_policy(checkpoint, sample_kwargs={"num_steps": num_steps}, compile_mode=None)
    if IMAGE_COUNT == 2:
        install_two_camera_input_transform(policy)
        policy._model._preprocess_observation = prepare_two_cameras
    prepare_policy_for_benchmark(policy)
    config = policy._model.config
    for index, (case_id, path) in enumerate(selected.items(), 1):
        noise_seed = (seed + int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)) % 2**32
        noise = np.random.default_rng(noise_seed).standard_normal(
            (config.action_horizon, config.action_dim), dtype=np.float32)
        model_data, stages = capture(policy, load_observation(path), noise)
        model_data["checkpoint"] = checkpoint_path.as_posix()
        output = dump_dir(path.parent)
        output.mkdir(exist_ok=True)
        for name, data in (("model.pt", model_data), ("stages.pt", stages)):
            with (output / name).open("xb") as stream:
                torch.save(data, stream)
        print(f"[{index}/{len(selected)}] {case_id} image_count={IMAGE_COUNT} output={output} noise_seed={noise_seed} num_steps={num_steps}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)

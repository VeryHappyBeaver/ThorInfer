"""PyTorch fast-infer adapted from NVIDIA Jetson AI Lab commit 99d4634.

Source: public/code-samples/openpi_on_thor/deployment_scripts/trt_model_forward.py.
Keep OpenPI transforms and sampling; bypass Observation's dataclass type checking.
"""

import os
import time
import types
import weakref

IMAGE_COUNT = int(os.environ.get("IMAGE_COUNT", "3"))
if IMAGE_COUNT not in (2, 3):
    raise ValueError("IMAGE_COUNT must be 2 or 3")


def dump_dir(case):
    return case / f"images_{IMAGE_COUNT}"


def two_camera_inputs(data):
    """The two physical LIBERO cameras, before normalization, resize and GPU transfer."""
    import numpy as np
    from openpi.policies.libero_policy import _parse_image

    return {
        "state": data["observation/state"],
        "image": {
            "base_0_rgb": _parse_image(data["observation/image"]),
            "left_wrist_0_rgb": _parse_image(data["observation/wrist_image"]),
        },
        "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_},
        **{key: data[key] for key in ("actions", "prompt") if key in data},
    }


def install_two_camera_input_transform(policy):
    from openpi import transforms
    from openpi.policies.libero_policy import LiberoInputs

    inputs = list(policy._input_transform.transforms)
    index, = (i for i, transform in enumerate(inputs) if isinstance(transform, LiberoInputs))
    inputs[index] = two_camera_inputs
    policy._input_transform = transforms.compose(inputs)


class _WeakBoundMethod:
    """Bind a function to an instance without creating a self-reference cycle."""

    __slots__ = ("_func", "_ref")

    def __init__(self, func, instance):
        self._func = func
        self._ref = weakref.ref(instance)

    def __call__(self, *args, **kwargs):
        instance = self._ref()
        if instance is None:
            raise RuntimeError("Bound policy instance has been garbage collected")
        return self._func(instance, *args, **kwargs)


def install_fast_infer(policy):
    """Use lightweight observations on this optimized policy instance only."""

    import jax
    import numpy as np
    import torch

    if IMAGE_COUNT == 2:
        install_two_camera_input_transform(policy)

    def fast_infer(self, obs, *, noise=None):
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(
            lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs
        )
        if ("tokenized_prompt" in inputs) != ("tokenized_prompt_mask" in inputs):
            raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")
        images = inputs["image"]
        for key, img in images.items():
            if img.dtype == torch.uint8:
                images[key] = img.to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0
        observation = types.SimpleNamespace(
            images=images,
            image_masks=inputs["image_mask"],
            state=inputs["state"],
            tokenized_prompt=inputs.get("tokenized_prompt"),
            tokenized_prompt_mask=inputs.get("tokenized_prompt_mask"),
            token_ar_mask=inputs.get("token_ar_mask"),
            token_loss_mask=inputs.get("token_loss_mask"),
        )

        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device)
            if noise.ndim == 2:
                noise = noise[None, ...]
            sample_kwargs["noise"] = noise

        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(self._pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {"infer_ms": model_time * 1000}
        return outputs

    policy.infer = _WeakBoundMethod(fast_infer, policy)

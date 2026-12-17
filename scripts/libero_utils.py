"""Shared LIBERO setup and observation processing for export and rollouts."""

import os
import sys
from pathlib import Path

import numpy as np
import yaml
from openpi_client import image_tools

ROOT = Path(__file__).resolve().parents[1]
RENDER_SIZE = 256
IMAGE_SIZE = 224
DUMMY_ACTION = [0.0] * 6 + [-1.0]


def _configure_runtime() -> None:
    """Configure EGL and project-local paths before importing LIBERO."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    config_dir = ROOT / ".cache/libero"
    (config_dir / "datasets").mkdir(parents=True, exist_ok=True)
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    source = ROOT / "third_party/libero"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    base = source / "libero/libero"
    paths = {
        "benchmark_root": str(base),
        "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"),
        "assets": str(base / "assets"),
        "datasets": str(config_dir / "datasets"),
    }
    config_file = config_dir / "config.yaml"
    content = yaml.safe_dump(paths)
    if not config_file.exists() or config_file.read_text() != content:
        temporary = config_dir / f"config.yaml.{os.getpid()}.tmp"
        temporary.write_text(content)
        temporary.replace(config_file)


def create_env(suite_name: str, task_id: int, seed: int = 7):
    """Return (environment, task prompt, initial states) with task order 0."""
    _configure_runtime()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    np.random.seed(seed)
    suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
    if not 0 <= task_id < suite.n_tasks:
        raise ValueError(f"task_id must be in [0, {suite.n_tasks}), got {task_id}")
    task = suite.get_task(task_id)
    initial_states = suite.get_task_init_states(task_id)
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(task_id),
        camera_heights=RENDER_SIZE,
        camera_widths=RENDER_SIZE,
    )
    env.seed(seed)
    return env, str(task.language), initial_states


def reset_env(env, initial_state: np.ndarray) -> dict:
    """Reset and restore a task's initial state; settling belongs to the caller."""
    env.reset()
    return env.set_init_state(initial_state)


def build_observation(obs: dict, prompt: str) -> dict:
    """Build the unbatched policy input using OpenPI's LIBERO preprocessing."""
    from robosuite.utils.transform_utils import quat2axisangle

    images = {}
    for key, camera in (
        ("observation/image", "agentview_image"),
        ("observation/wrist_image", "robot0_eye_in_hand_image"),
    ):
        # Match the training orientation before resizing to the policy input size.
        pixels = np.ascontiguousarray(obs[camera][::-1, ::-1])
        images[key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(pixels, IMAGE_SIZE, IMAGE_SIZE))
    state = np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"])
    )
    return {**images, "observation/state": state, "prompt": prompt}

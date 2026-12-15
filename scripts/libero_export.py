"""Export one fixed LIBERO observation as an input for direct or served inference."""

from pathlib import Path

import numpy as np
import tyro
from libero_utils import DUMMY_ACTION, build_observation, create_env, reset_env


def main(
    output: Path,
    *,
    suite: str = "libero_spatial",
    task_id: int = 0,
    init_state_id: int = 0,
    seed: int = 7,
    settle_steps: int = 10,
) -> None:
    """Capture an observation after restoring and settling a LIBERO task.

    Args:
        output: Output NPZ path; an existing file will not be overwritten.
        suite: LIBERO suite name, such as libero_spatial, libero_object or libero_goal.
        task_id: Zero-based task index, using the official task order 0.
        init_state_id: Zero-based index into the task's official initial states.
        seed: NumPy and simulator random seed.
        settle_steps: Number of official dummy actions before capturing the observation.
    """
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")

    env, prompt, initial_states = create_env(suite, task_id, seed)
    try:
        if not 0 <= init_state_id < len(initial_states):
            raise ValueError(f"init_state_id must be in [0, {len(initial_states)}), got {init_state_id}")
        obs = reset_env(env, initial_states[init_state_id])
        for _ in range(settle_steps):
            obs, _, _, _ = env.step(DUMMY_ACTION)
        observation = build_observation(obs, prompt)
    finally:
        env.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **observation)
    print(f"Saved: {output.resolve()}")
    print(
        f"Suite: {suite}, task: {task_id}, initial state: {init_state_id}, seed: {seed}, settle steps: {settle_steps}"
    )
    print(f"Prompt: {prompt}")
    for key, value in observation.items():
        array = np.asarray(value)
        print(f"{key}: shape={array.shape}, dtype={array.dtype}")


if __name__ == "__main__":
    tyro.cli(main)

"""Run one LIBERO episode through a model service and record the full rollout."""

import json
import logging
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import tyro
from libero_utils import DUMMY_ACTION, build_observation, create_env, reset_env
from openpi_client.base_policy import BasePolicy
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Model-controlled steps, excluding settling; matches OpenPI's LIBERO example.
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def run_episode(
    policy: BasePolicy,
    output_dir: Path,
    *,
    suite: str = "libero_spatial",
    task_id: int = 0,
    init_state_id: int = 0,
    seed: int = 7,
    settle_steps: int = 10,
    replan_steps: int = 5,
    max_steps: int | None = None,
    save_observations: bool = False,
    save_video: bool = True,
    task_env: tuple | None = None,
) -> dict:
    """Run one episode; a supplied (env, prompt, initial_states) stays owned by the caller."""
    max_steps = MAX_STEPS[suite] if max_steps is None else max_steps
    if settle_steps < 0 or max_steps < 1 or not 1 <= replan_steps <= 10:
        raise ValueError("Require settle_steps >= 0, max_steps >= 1 and 1 <= replan_steps <= 10")
    output_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "suite": suite,
        "task_id": task_id,
        "init_state_id": init_state_id,
        "seed": seed,
        "settle_steps": settle_steps,
        "replan_steps": replan_steps,
        "max_steps": max_steps,
        "save_observations": save_observations,
        "save_video": save_video,
        "success": False,
        "stop_reason": "error",
    }
    actions = []
    observations = []
    action_plan = deque()
    settle_done = model_steps = requests = frames = 0
    success = False
    started = time.perf_counter()
    try:
        with ExitStack() as resources:
            if task_env is None:
                env, prompt, initial_states = create_env(suite, task_id, seed)
                resources.callback(env.close)
            else:
                env, prompt, initial_states = task_env
            if not 0 <= init_state_id < len(initial_states):
                raise ValueError(f"init_state_id must be in [0, {len(initial_states)}), got {init_state_id}")
            result.update(prompt=prompt, fps=env.env.control_freq)
            policy.reset()
            obs = reset_env(env, initial_states[init_state_id])
            writer = (
                resources.enter_context(
                    imageio.get_writer(output_dir / "episode.mp4", fps=result["fps"], codec="libx264")
                )
                if save_video
                else None
            )

            def record(observation: dict) -> None:
                nonlocal frames
                if writer is not None:
                    images = [observation[key][::-1, ::-1] for key in ("agentview_image", "robot0_eye_in_hand_image")]
                    writer.append_data(np.ascontiguousarray(np.concatenate(images, axis=1)))
                    frames += 1
                if save_observations:
                    observations.append(build_observation(observation, prompt))

            record(obs)
            success = bool(env.check_success())
            logging.info("Task: %s", prompt)
            while not success and (settle_done < settle_steps or model_steps < max_steps):
                settling = settle_done < settle_steps
                if settling:
                    action = np.asarray(DUMMY_ACTION)
                else:
                    if not action_plan:
                        requests += 1
                        logging.info("Policy request %d at model step %d", requests, model_steps)
                        chunk = np.asarray(policy.infer(build_observation(obs, prompt))["actions"])
                        if chunk.shape != (10, 7) or not np.isfinite(chunk).all():
                            raise ValueError(f"Expected finite actions with shape (10, 7), got {chunk.shape}")
                        action_plan.extend(chunk[:replan_steps])
                    action = action_plan.popleft()
                obs, _, done, _ = env.step(action.tolist())
                actions.append(action.copy())
                if settling:
                    settle_done += 1
                else:
                    model_steps += 1
                record(obs)
                success = bool(done)
            result.update(success=success, stop_reason="success" if success else "max_steps")
    except KeyboardInterrupt:
        result["stop_reason"] = "interrupted"
        raise
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        # Retain completed steps even if a request fails or the user interrupts.
        np.savez_compressed(output_dir / "actions.npz", actions=np.asarray(actions).reshape(-1, 7))
        if observations:
            trajectory = {
                key: np.stack([item[key] for item in observations])
                for key in ("observation/image", "observation/wrist_image", "observation/state")
            }
            np.savez_compressed(output_dir / "observations.npz", **trajectory, prompt=observations[0]["prompt"])
        result.update(
            settle_steps_executed=settle_done,
            model_steps=model_steps,
            total_steps=len(actions),
            inference_requests=requests,
            video_frames=frames,
            elapsed_s=round(time.perf_counter() - started, 3),
        )
        (output_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        logging.info("Episode %s: %s (%d model steps)", output_dir, result["stop_reason"], model_steps)
    return result


def main(
    output_dir: Path,
    *,
    suite: str = "libero_spatial",
    task_id: int = 0,
    init_state_id: int = 0,
    seed: int = 7,
    settle_steps: int = 10,
    replan_steps: int = 5,
    max_steps: int | None = None,
    save_observations: bool = False,
    save_video: bool = True,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Run one task with a running infer.py service.

    Args:
        output_dir: New directory for the result, executed actions and optional dual-camera video.
        suite: LIBERO task suite; determines the default step limit.
        task_id: Zero-based task index in official task order 0.
        init_state_id: Zero-based index into the task's official initial states.
        seed: Simulator random seed; does not seed the model service.
        settle_steps: Fixed dummy actions before the model takes control.
        replan_steps: Execute this many predicted actions before requesting a new chunk (1-10).
        max_steps: Model-controlled step limit; defaults to OpenPI's limit for the suite.
        save_observations: Also save all policy observations, including initial and terminal frames.
        save_video: Record dual-camera episode.mp4; disable with --no-save-video to skip H.264 encoding.
        host: Model server hostname or IP address.
        port: Model server WebSocket port.
    """
    policy = WebsocketClientPolicy(host=host, port=port)
    result = run_episode(
        policy,
        output_dir,
        suite=suite,
        task_id=task_id,
        init_state_id=init_state_id,
        seed=seed,
        settle_steps=settle_steps,
        replan_steps=replan_steps,
        max_steps=max_steps,
        save_observations=save_observations,
        save_video=save_video,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if save_video:
        print(f"Video: {(output_dir / 'episode.mp4').resolve()}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.cli(main)

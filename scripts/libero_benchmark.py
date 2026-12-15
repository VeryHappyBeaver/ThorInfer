"""Evaluate LIBERO success rates by reusing the single-episode rollout."""

import json
import logging
import time
from pathlib import Path

import tyro
from libero_episode import run_episode
from libero_utils import create_env
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from tqdm import tqdm

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def main(
    output_dir: Path,
    *,
    suites: tuple[str, ...] = SUITES,
    task_ids: tuple[int, ...] = tuple(range(10)),
    num_trials: int = 50,
    seed: int = 7,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Run selected tasks and initial states, showing one overall progress bar.

    Args:
        output_dir: New directory for the summary and per-episode artifacts.
        suites: One or more of libero_spatial, libero_object, libero_goal, libero_10.
        task_ids: Task indices (0-9); defaults to all ten tasks in each selected suite.
        num_trials: Initial states per task (1-50), selected in order from state 0.
        seed: Simulator seed, set once per task; does not seed the model service.
        host: Model server hostname or IP address.
        port: Model server WebSocket port.
    """
    if not suites or len(set(suites)) != len(suites) or any(suite not in SUITES for suite in suites):
        raise ValueError(f"Select distinct suites from {SUITES}")
    if not task_ids or len(set(task_ids)) != len(task_ids) or any(task not in range(10) for task in task_ids):
        raise ValueError("task_ids must contain distinct integers in 0-9")
    if not 1 <= num_trials <= 50:
        raise ValueError("num_trials must be in 1-50")
    output_dir.mkdir(parents=True, exist_ok=False)
    full_suites = set(task_ids) == set(range(10)) and num_trials == 50
    summary = {
        "status": "running",
        "scope": "full_suite" if full_suites else "subset",
        "suites": suites,
        "task_ids": task_ids,
        "num_trials": num_trials,
        "seed": seed,
        "host": host,
        "port": port,
        "settle_steps": 10,
        "replan_steps": 5,
        "expected": len(suites) * len(task_ids) * num_trials,
        "completed": 0,
        "successes": 0,
        "suite_results": {},
    }
    started = time.perf_counter()

    def save_summary() -> None:
        summary["elapsed_s"] = round(time.perf_counter() - started, 3)
        temporary = output_dir / "summary.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(output_dir / "summary.json")

    def count(result: dict, success: bool) -> None:
        result["completed"] += 1
        result["successes"] += int(success)
        result["success_rate"] = 100 * result["successes"] / result["completed"]

    save_summary()
    try:
        policy = WebsocketClientPolicy(host=host, port=port)
        with tqdm(total=summary["expected"], desc="LIBERO", unit="ep", dynamic_ncols=True) as progress:
            for suite in suites:
                suite_result = {"expected": len(task_ids) * num_trials, "completed": 0, "successes": 0, "tasks": {}}
                summary["suite_results"][suite] = suite_result
                for task_id in task_ids:
                    task_result = {"expected": num_trials, "completed": 0, "successes": 0}
                    suite_result["tasks"][str(task_id)] = task_result
                    task_env = create_env(suite, task_id, seed)
                    try:
                        for initial_state in range(num_trials):
                            progress.set_postfix_str(f"{suite} task={task_id} init={initial_state}", refresh=False)
                            result = run_episode(
                                policy,
                                output_dir / suite / f"task_{task_id:02d}" / f"init_{initial_state:02d}",
                                suite=suite,
                                task_id=task_id,
                                init_state_id=initial_state,
                                seed=seed,
                                task_env=task_env,
                            )
                            for counts in (task_result, suite_result, summary):
                                count(counts, result["success"])
                            save_summary()
                            progress.update(1)
                    finally:
                        task_env[0].close()
        summary["status"] = "complete"
        if full_suites and set(suites) == set(SUITES):
            summary["average"] = sum(item["success_rate"] for item in summary["suite_results"].values()) / len(SUITES)
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
        raise
    except Exception as error:
        summary.update(status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_summary()

    for suite, result in summary["suite_results"].items():
        label = suite if full_suites else f"{suite} (subset)"
        print(f"{label}: {result['successes']}/{result['completed']} = {result['success_rate']:.2f}%")
    if "average" in summary:
        print(f"Average: {summary['average']:.2f}%")
    print(f"Summary: {(output_dir / 'summary.json').resolve()}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, force=True)
    tyro.cli(main)

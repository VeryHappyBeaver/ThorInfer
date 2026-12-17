"""Evaluate LIBERO success rates by reusing the single-episode rollout."""

import json
import logging
import multiprocessing
import os
import queue
import time
import traceback
from pathlib import Path

import tyro
from libero_episode import MAX_STEPS, run_episode
from libero_utils import _configure_runtime, create_env
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from tqdm import tqdm

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _benchmark_worker(
    worker_id: int,
    task_queue: multiprocessing.Queue,
    result_queue: multiprocessing.Queue,
    output_dir: Path,
    num_trials: int,
    seed: int,
    host: str,
    port: int,
    save_video: bool,
) -> None:
    """Pull independent (suite, task_id) units and stream episode outcomes back to the parent."""
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_var, "1")
    logging.basicConfig(level=logging.WARNING, force=True)

    current_suite: str | None = None
    current_task: int | None = None
    policy: WebsocketClientPolicy | None = None
    try:
        policy = WebsocketClientPolicy(host=host, port=port)
        while True:
            item = task_queue.get()
            if item is None:
                break
            current_suite, current_task = item
            task_env = create_env(current_suite, current_task, seed)
            try:
                for initial_state in range(num_trials):
                    result = run_episode(
                        policy,
                        output_dir / current_suite / f"task_{current_task:02d}" / f"init_{initial_state:02d}",
                        suite=current_suite,
                        task_id=current_task,
                        init_state_id=initial_state,
                        seed=seed,
                        save_video=save_video,
                        task_env=task_env,
                    )
                    result_queue.put(("episode", current_suite, current_task, initial_state, bool(result["success"])))
            finally:
                task_env[0].close()
        result_queue.put(("done", worker_id))
    except KeyboardInterrupt:
        return
    except Exception as error:
        result_queue.put(
            ("error", worker_id, current_suite, current_task, f"{type(error).__name__}: {error}", traceback.format_exc())
        )
    finally:
        ws = getattr(policy, "_ws", None)
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def main(
    output_dir: Path,
    *,
    suites: tuple[str, ...] = SUITES,
    task_ids: tuple[int, ...] = tuple(range(10)),
    num_trials: int = 50,
    seed: int = 7,
    host: str = "127.0.0.1",
    port: int = 8000,
    save_video: bool = True,
    workers: int = 1,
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
        save_video: Record dual-camera episode.mp4 per episode; pass --no-save-video to skip H.264 encoding.
        workers: Parallel LIBERO worker processes sharing the model server (1 = single-process serial).
    """
    if not suites or len(set(suites)) != len(suites) or any(suite not in SUITES for suite in suites):
        raise ValueError(f"Select distinct suites from {SUITES}")
    if not task_ids or len(set(task_ids)) != len(task_ids) or any(task not in range(10) for task in task_ids):
        raise ValueError("task_ids must contain distinct integers in 0-9")
    if not 1 <= num_trials <= 50:
        raise ValueError("num_trials must be in 1-50")
    if workers < 1:
        raise ValueError("workers must be >= 1")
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
        "save_video": save_video,
        "workers": workers,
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
    task_specs = [(suite, task_id) for suite in suites for task_id in task_ids]
    effective_workers = min(workers, len(task_specs))
    try:
        if effective_workers == 1:
            policy = WebsocketClientPolicy(host=host, port=port)
            try:
                with tqdm(total=summary["expected"], desc="LIBERO", unit="ep", dynamic_ncols=True) as progress:
                    for suite in suites:
                        suite_result = {
                            "expected": len(task_ids) * num_trials,
                            "completed": 0,
                            "successes": 0,
                            "tasks": {},
                        }
                        summary["suite_results"][suite] = suite_result
                        for task_id in task_ids:
                            task_result = {"expected": num_trials, "completed": 0, "successes": 0}
                            suite_result["tasks"][str(task_id)] = task_result
                            task_env = create_env(suite, task_id, seed)
                            try:
                                for initial_state in range(num_trials):
                                    progress.set_postfix_str(
                                        f"{suite} task={task_id} init={initial_state}", refresh=False
                                    )
                                    result = run_episode(
                                        policy,
                                        output_dir / suite / f"task_{task_id:02d}" / f"init_{initial_state:02d}",
                                        suite=suite,
                                        task_id=task_id,
                                        init_state_id=initial_state,
                                        seed=seed,
                                        save_video=save_video,
                                        task_env=task_env,
                                    )
                                    for counts in (task_result, suite_result, summary):
                                        count(counts, result["success"])
                                    save_summary()
                                    progress.update(1)
                            finally:
                                task_env[0].close()
            finally:
                ws = getattr(policy, "_ws", None)
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
        else:
            _configure_runtime()
            for suite in suites:
                summary["suite_results"][suite] = {
                    "expected": len(task_ids) * num_trials,
                    "completed": 0,
                    "successes": 0,
                    "tasks": {
                        str(task_id): {"expected": num_trials, "completed": 0, "successes": 0}
                        for task_id in task_ids
                    },
                }
            suite_order = {suite: idx for idx, suite in enumerate(suites)}
            scheduled = sorted(task_specs, key=lambda item: (-MAX_STEPS[item[0]], suite_order[item[0]], item[1]))

            ctx = multiprocessing.get_context("spawn")
            task_queue = ctx.Queue()
            result_queue = ctx.Queue()
            for spec in scheduled:
                task_queue.put(spec)
            for _ in range(effective_workers):
                task_queue.put(None)

            processes = [
                ctx.Process(
                    target=_benchmark_worker,
                    args=(worker_id, task_queue, result_queue, output_dir, num_trials, seed, host, port, save_video),
                    name=f"libero-worker-{worker_id}",
                )
                for worker_id in range(effective_workers)
            ]
            try:
                for proc in processes:
                    proc.start()

                finished_workers = 0
                with tqdm(
                    total=summary["expected"],
                    desc=f"LIBERO ({effective_workers}w)",
                    unit="ep",
                    dynamic_ncols=True,
                ) as progress:
                    while finished_workers < effective_workers:
                        try:
                            event = result_queue.get(timeout=1.0)
                        except queue.Empty:
                            crashed = [p for p in processes if p.exitcode not in (None, 0)]
                            if crashed:
                                details = ", ".join(f"{p.name}(exit={p.exitcode})" for p in crashed)
                                raise RuntimeError(f"LIBERO worker exited unexpectedly: {details}")
                            if all(not p.is_alive() for p in processes):
                                break
                            continue

                        kind = event[0]
                        if kind == "episode":
                            _, suite, task_id, initial_state, success = event
                            suite_result = summary["suite_results"][suite]
                            task_result = suite_result["tasks"][str(task_id)]
                            for counts in (task_result, suite_result, summary):
                                count(counts, success)
                            save_summary()
                            progress.set_postfix_str(f"{suite} task={task_id} init={initial_state}", refresh=False)
                            progress.update(1)
                        elif kind == "done":
                            finished_workers += 1
                        elif kind == "error":
                            _, worker_id, err_suite, err_task, message, tb = event
                            raise RuntimeError(
                                f"Worker {worker_id} failed on {err_suite} task={err_task}: {message}\n{tb}"
                            )
                        else:
                            raise RuntimeError(f"Unexpected worker event: {event!r}")

                for proc in processes:
                    proc.join()
                if summary["completed"] != summary["expected"]:
                    raise RuntimeError(
                        f"Incomplete benchmark: completed {summary['completed']} of {summary['expected']} episodes"
                    )
            finally:
                for proc in processes:
                    if proc.is_alive():
                        proc.terminate()
                for proc in processes:
                    proc.join(timeout=5.0)
                task_queue.close()
                result_queue.close()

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

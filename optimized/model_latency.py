"""Measure optimized model total and stable prepare/encode/prefill/denoise boundaries."""

from contextlib import ExitStack
import logging
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import tyro

# Reuse the existing script helpers without changing their direct-script imports.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from infer import DEFAULT_CHECKPOINT, load_observation, load_policy
from infer_latency import prepare_policy_for_benchmark
from model_latency import print_report

LOG = logging.getLogger("model_latency")


def benchmark(policy, observation, *, warmup, iterations, breakdown=False):
    """Use five synchronized timestamps; prepare includes noise, and stages include adapters."""
    model = policy._model
    sample_actions, encode, prefill = policy._sample_actions, model.encode, model.prefill
    marks = []

    def mark():
        torch.cuda.synchronize()
        marks.append(time.perf_counter_ns())

    def sample_call(*args, **kwargs):
        mark()
        value = sample_actions(*args, **kwargs)
        mark()
        return value

    def encode_call(*args, **kwargs):
        mark()
        value = encode(*args, **kwargs)
        mark()
        return value

    def prefill_call(*args, **kwargs):
        value = prefill(*args, **kwargs)
        mark()
        return value

    LOG.info("%s: warmup=%d samples=%d", "breakdown" if breakdown else "model", warmup, iterations)
    samples = np.empty((iterations, 5 if breakdown else 1), dtype=np.float64)
    with ExitStack() as stack:
        stack.enter_context(patch.object(policy, "_sample_actions", sample_call))
        if breakdown:
            stack.enter_context(patch.object(model, "encode", encode_call))
            stack.enter_context(patch.object(model, "prefill", prefill_call))
        for index in range(warmup + iterations):
            marks.clear()
            result = policy.infer(observation)
            boundaries = np.asarray(marks, dtype=np.int64)
            if len(boundaries) != (5 if breakdown else 2) or np.any(np.diff(boundaries) < 0):
                raise RuntimeError(f"Invalid model boundary timestamps: {boundaries}")
            if index == 0:
                actions = np.asarray(result["actions"])
                if not actions.size or not np.isfinite(actions).all():
                    raise ValueError("Expected non-empty, finite actions")
            if index >= warmup:
                elapsed = np.diff(boundaries) / 1e6
                samples[index - warmup] = np.append(elapsed, elapsed.sum()) if breakdown else elapsed
    return samples


def main(
    checkpoint: Path = DEFAULT_CHECKPOINT,
    observation: Path = Path("dataset/pi05_libero/libero_spatial/task_00/observation.npz"),
    warmup: int = 50,
    iterations: int = 200,
    breakdown_iterations: int = 50,
    log: Path | None = None,
):
    """Measure the optimized backend, including whichever stage implementations are selected.

    Args:
        checkpoint: PyTorch checkpoint and normalization assets.
        observation: Exported NPZ; loading and policy transforms are outside timing.
        warmup: Model warmup calls, including initialization and kernel JIT compilation; at least 1.
        iterations: Model total samples; at least 1.
        breakdown_iterations: Stage samples after 10 extra warmups; 0 measures only model total.
        log: Optional new log file; existing files are rejected.
    """
    if warmup < 1 or iterations < 1 or breakdown_iterations < 0:
        raise ValueError("Require warmup >= 1, iterations >= 1 and breakdown_iterations >= 0")
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    LOG.handlers = [logging.StreamHandler(sys.stdout)]
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        LOG.addHandler(logging.FileHandler(log, mode="x", encoding="utf-8"))

    LOG.info("backend=optimized mask_dtype_fix=true seed=7 timing=synchronized_wall_clock")
    LOG.info("torch=%s cuda=%s gpu=%s", torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    LOG.info("checkpoint=%s observation=%s", checkpoint.resolve(), observation.resolve())
    np.random.seed(7)
    torch.manual_seed(7)
    inputs = load_observation(observation)
    policy = load_policy(
        checkpoint, sample_kwargs={"num_steps": 10},
        backend="optimized",
    )
    prepare_policy_for_benchmark(policy)
    config = policy._model.config
    LOG.info("%s", policy._model.execution_description())
    LOG.info("batch=1 horizon=%d action_dim=%d num_steps=10",
             config.action_horizon, config.action_dim)
    LOG.info("boundary=policy._sample_actions only; policy transforms and transfers excluded")
    total = benchmark(policy, inputs, warmup=warmup, iterations=iterations)
    stages = None
    if breakdown_iterations:
        stages = benchmark(policy, inputs, warmup=10, iterations=breakdown_iterations,
                           breakdown=True)
    print_report(total, stages)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    tyro.cli(main)

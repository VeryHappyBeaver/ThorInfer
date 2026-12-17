"""Measure the model inside Policy.infer, with optional eager/compile stages."""

from contextlib import ExitStack
import logging
from pathlib import Path
import sys
import time
from typing import Literal
from unittest.mock import patch

import numpy as np
import torch
import tyro

from infer import Backend, DEFAULT_CHECKPOINT, load_observation, load_policy
from infer_latency import configure_compiler, prepare_policy_for_benchmark

LOG = logging.getLogger("model_latency")
STAGES = ("prepare", "encode", "prefill", "denoise")


class ModelStageTimer:
    """Record model boundaries without timing policy preprocessing/postprocessing."""

    def __init__(self, policy, *, breakdown=False):
        self.policy = policy
        self.model = policy._model
        self.backbone = self.model.paligemma_with_expert
        self.sample_actions = policy._sample_actions
        self.embed_prefix = self.model.embed_prefix
        self.forward = self.backbone.forward
        self.breakdown = breakdown
        self.marks: list[int] = []

    def __enter__(self):
        # Standard contexts restore instance overrides and inherited methods alike.
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.policy, "_sample_actions", self.sample_call))
            if self.breakdown:
                stack.enter_context(patch.object(self.model, "embed_prefix", self.prefix_call))
                stack.enter_context(patch.object(self.backbone, "forward", self.forward_call))
            self.restore = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.restore.close()

    @torch.compiler.disable
    def mark(self):
        # Keep synchronization and CPU timestamps outside compiled regions.
        torch.cuda.synchronize()
        self.marks.append(time.perf_counter_ns())

    def sample_call(self, *args, **kwargs):
        self.mark()
        value = self.sample_actions(*args, **kwargs)
        self.mark()
        return value

    def prefix_call(self, *args, **kwargs):
        self.mark()
        value = self.embed_prefix(*args, **kwargs)
        self.mark()
        return value

    def forward_call(self, *args, **kwargs):
        value = self.forward(*args, **kwargs)
        if kwargs["inputs_embeds"][1] is None:  # Prefix only; exclude expert calls.
            self.mark()
        return value

    def finish(self):
        boundaries = np.asarray(self.marks, dtype=np.int64)
        if len(boundaries) != (5 if self.breakdown else 2) or np.any(np.diff(boundaries) < 0):
            raise RuntimeError(f"Invalid model boundary timestamps: {boundaries}")
        stages = np.diff(boundaries) / 1e6
        return np.append(stages, (boundaries[-1] - boundaries[0]) / 1e6) if self.breakdown else stages


def benchmark(policy, observation, *, warmup, iterations, compiled=False, breakdown=False):
    """Run the real policy; only the model wrapper records elapsed time."""
    LOG.info("%s: warmup=%d samples=%d", "breakdown" if breakdown else "model", warmup, iterations)
    samples = np.empty((iterations, 5 if breakdown else 1), dtype=np.float64)
    with ModelStageTimer(policy, breakdown=breakdown) as timer, ExitStack() as stack:
        for i in range(warmup + iterations):
            if i == warmup and compiled:
                stack.enter_context(torch.compiler.set_stance("fail_on_recompile"))
            timer.marks.clear()
            result = policy.infer(observation)
            values = timer.finish()
            if i == 0:
                actions = np.asarray(result["actions"])
                if not actions.size or not np.isfinite(actions).all():
                    raise ValueError("Expected non-empty, finite actions")
            if i >= warmup:
                samples[i - warmup] = values
    return samples


def print_report(total, stages):
    LOG.info("Latency (ms):                 N       mean        p50        p95")
    rows = [("model_total", total[:, 0])]
    if stages is not None:
        rows.extend(zip((*STAGES, "breakdown_total"), stages.T, strict=True))
    for name, values in rows:
        LOG.info("%-25s %5d %10.3f %10.3f %10.3f", name, len(values), values.mean(),
                 np.percentile(values, 50), np.percentile(values, 95))
    if stages is not None:
        LOG.info("breakdown_vs_model_total=%+.2f%%", (stages[:, -1].mean() / total[:, 0].mean() - 1) * 100)
        LOG.info("Stages sum to breakdown_total; synchronization and compile markers can add overhead.")


def main(
    mode: Literal["eager", "compile"] = "eager",
    checkpoint: Path = DEFAULT_CHECKPOINT,
    observation: Path = Path("dataset/pi05_libero/libero_spatial/task_00/observation.npz"),
    warmup: int = 50,
    iterations: int = 200,
    breakdown_iterations: int = 50,
    log: Path | None = None,
    backend: Backend = "baseline",
    engine: Path | None = None,
):
    """Measure model total and four stages within policy.infer().

    Args:
        backend: Baseline, optimized, or NVIDIA TensorRT model implementation.
        engine: Required with --backend tensorrt; also set --breakdown-iterations 0.
        mode: Eager or max-autotune compile; stage markers split compiled regions.
        checkpoint: PyTorch checkpoint directory with normalization assets.
        observation: Exported observation NPZ; preparation is outside timing.
        warmup: Model warmup calls, including initialization/compilation; at least 1.
        iterations: Clean model samples; at least 1.
        breakdown_iterations: Stage samples after 10 warmups; 0 disables stages.
        log: Optional summary log mirrored to stdout; refuses existing files.
    """
    if warmup < 1 or iterations < 1 or breakdown_iterations < 0:
        raise ValueError("Require warmup >= 1, iterations >= 1, breakdown_iterations >= 0")
    if backend == "tensorrt" and (mode != "eager" or breakdown_iterations):
        raise ValueError("TensorRT requires --mode eager and --breakdown-iterations 0; the engine is fused")
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    LOG.handlers = [logging.StreamHandler(sys.stdout)]
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        LOG.addHandler(logging.FileHandler(log, mode="x", encoding="utf-8"))

    compiled = mode == "compile"
    if compiled:
        configure_compiler()
        torch._dynamo.config.suppress_errors = False
        torch._dynamo.config.fail_on_recompile_limit_hit = True
    LOG.info("mode=%s compile_mode=%s mask_dtype_fix=%s seed=7 timing=synchronized_wall_clock",
             mode, "max-autotune" if compiled else None, backend != "tensorrt")
    LOG.info("backend=%s", backend)
    LOG.info("torch=%s cuda=%s gpu=%s", torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    LOG.info("checkpoint=%s observation=%s", checkpoint.resolve(), observation.resolve())
    np.random.seed(7)
    torch.manual_seed(7)
    inputs = load_observation(observation)
    policy = load_policy(
        checkpoint, sample_kwargs={"num_steps": 10},
        compile_mode="max-autotune" if compiled else None, backend=backend, engine=engine,
    )
    prepare_policy_for_benchmark(policy)
    config = policy._model.config
    if backend == "optimized" and hasattr(policy._model, "execution_description"):
        LOG.info("%s", policy._model.execution_description())
        LOG.info("batch=1 horizon=%d action_dim=%d num_steps=10",
                 config.action_horizon, config.action_dim)
    else:
        LOG.info("batch=1 horizon=%d action_dim=%d num_steps=10 precision=%s",
                 config.action_horizon, config.action_dim,
                 "selective_BF16" if backend == "baseline" else "FP8_mixed")
    LOG.info("boundary=policy._sample_actions; excludes policy transforms and CPU transfers; "
             "includes backend input packing")

    total = benchmark(policy, inputs, warmup=warmup, iterations=iterations, compiled=compiled)
    stages = None
    if breakdown_iterations:
        stages = benchmark(policy, inputs, warmup=10, iterations=breakdown_iterations,
                           compiled=compiled, breakdown=True)
    print_report(total, stages)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    tyro.cli(main)

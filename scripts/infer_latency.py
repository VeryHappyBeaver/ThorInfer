"""Measure policy.infer() E2E and five synchronized stages; print summaries only."""

import gc
import logging
import os
from pathlib import Path
import sys
import time
import types
from typing import Literal

import numpy as np
import torch
import tyro

from infer import Backend, DEFAULT_CHECKPOINT, load_observation, load_policy

LOG = logging.getLogger("infer_latency")
STAGES = (
    "1 input_preprocess",
    "2 input_to_gpu",
    "3 model",
    "4 output_to_cpu",
    "5 output_postprocess",
)


def configure_compiler():
    """Preserve BF16 intermediate rounding and configure CUDA 13 ptxas for Thor."""
    from torch._inductor import config as inductor_config

    inductor_config.emulate_precision_casts = True
    is_thor = torch.cuda.get_device_capability() == (11, 0)
    if is_thor and not os.environ.get("TRITON_PTXAS_PATH"):
        candidate = Path("/usr/local/cuda/bin/ptxas")
        if not candidate.is_file():
            raise RuntimeError("Thor compilation requires CUDA 13 ptxas; set TRITON_PTXAS_PATH")
        os.environ["TRITON_PTXAS_PATH"] = str(candidate)
    from triton.backends.nvidia.compiler import get_ptxas

    compiler = get_ptxas()
    LOG.info("compiler.ptxas=%s version=%s", compiler.path, compiler.version)
    if is_thor and int(compiler.version.split(".")[0]) < 13:
        raise RuntimeError("Selected ptxas does not support Thor; set TRITON_PTXAS_PATH to CUDA 13 ptxas")


def prepare_policy_for_benchmark(policy):
    """Apply the BF16 mask fix only when the model executes through PyTorch."""
    if hasattr(policy._model, "trt_engine") or not hasattr(policy._model, "paligemma_with_expert"):
        return
    if not policy._is_pytorch_model:
        raise TypeError("This benchmark requires an OpenPI PyTorch Policy")
    model = policy._model
    original = model._prepare_attention_masks_4d
    dtype = model.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype

    def fixed_mask(self, mask):
        return original(mask).to(dtype=dtype)

    # Compile is lazy: install this before the first sample_actions call.
    model._prepare_attention_masks_4d = types.MethodType(fixed_mask, model)


class StageTimer:
    """Record four inner boundaries without changing Policy.infer or compiled code."""

    def __init__(self, policy):
        self.policy = policy
        self.input_transform = policy._input_transform
        self.sample_actions = policy._sample_actions
        self.output_transform = policy._output_transform
        self.marks: list[int] = []

    def __enter__(self):
        self.policy._input_transform = self.input_call
        self.policy._sample_actions = self.sample_call
        self.policy._output_transform = self.output_call
        return self

    def __exit__(self, exc_type, exc, tb):
        self.policy._input_transform = self.input_transform
        self.policy._sample_actions = self.sample_actions
        self.policy._output_transform = self.output_transform

    def input_call(self, *args, **kwargs):
        value = self.input_transform(*args, **kwargs)
        self.marks.append(time.perf_counter_ns())
        return value

    def sample_call(self, *args, **kwargs):
        torch.cuda.synchronize()
        self.marks.append(time.perf_counter_ns())
        value = self.sample_actions(*args, **kwargs)
        torch.cuda.synchronize()
        self.marks.append(time.perf_counter_ns())
        return value

    def output_call(self, *args, **kwargs):
        self.marks.append(time.perf_counter_ns())
        return self.output_transform(*args, **kwargs)

    def finish(self, start: int, end: int) -> np.ndarray:
        # Six ordered timestamps define the five stages and their total.
        boundaries = np.asarray([start, *self.marks, end], dtype=np.int64)
        if len(boundaries) != 6 or np.any(np.diff(boundaries) < 0):
            raise RuntimeError(f"Invalid stage boundaries: {boundaries}")
        return np.append(np.diff(boundaries), end - start) / 1e6


def benchmark(policy, observation, *, warmup: int, iterations: int, timer: StageTimer | None = None):
    LOG.info("%s: warmup=%d samples=%d", "breakdown" if timer else "e2e", warmup, iterations)
    samples = np.empty((iterations, 6 if timer else 1), dtype=np.float64)
    for i in range(warmup + iterations):
        if timer is not None:
            timer.marks.clear()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        result = policy.infer(observation)
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        # Check one warmup output; validation and bookkeeping stay outside timing.
        if i == 0:
            actions = np.asarray(result["actions"])
            if not actions.size or not np.isfinite(actions).all():
                raise ValueError("Expected non-empty, finite actions")
        if i == warmup - 1:
            # Flush startup/JIT garbage and reset GC generation counters before timed sampling.
            gc.collect()
        if i >= warmup:
            samples[i - warmup] = timer.finish(start, end) if timer else [(end - start) / 1e6]
    return samples


def print_report(e2e: np.ndarray, stages: np.ndarray | None):
    LOG.info("Latency (ms):                 N       mean        p50        p95        std")
    rows = [("policy_e2e", e2e[:, 0])]
    if stages is not None:
        rows.extend(zip((*STAGES, "breakdown_total"), stages.T, strict=True))
    for name, values in rows:
        LOG.info(
            "%-25s %5d %10.3f %10.3f %10.3f %10.3f",
            name, len(values), values.mean(), np.percentile(values, 50),
            np.percentile(values, 95), values.std(),
        )
    if stages is not None:
        LOG.info("Stages sum to breakdown_total; extra synchronization can make it differ from policy_e2e.")


def main(
    mode: Literal["eager", "compile"] | None = None,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    observation: Path = Path("dataset/pi05_libero/libero_spatial/task_00/observation.npz"),
    warmup: int = 50,
    iterations: int = 200,
    breakdown_iterations: int = 50,
    log: Path | None = None,
    backend: Backend = "baseline",
    engine: Path | None = None,
):
    """Measure policy.infer() E2E and optionally its five stages.

    Args:
        backend: Baseline, optimized, or NVIDIA TensorRT model implementation.
        engine: Required with --backend tensorrt.
        mode: Baseline only: eager (default) or max-autotune torch.compile; omit for optimized or tensorrt.
        checkpoint: PyTorch checkpoint directory.
        observation: Pre-exported NPZ; file reading is outside timing.
        warmup: E2E warmup calls, including initialization/compilation; at least 1.
        iterations: Number of clean E2E samples; at least 1.
        breakdown_iterations: Stage samples after 10 extra warmups; 0 disables stages.
        log: Optional summary log mirrored to stdout; existing files are rejected.
    """
    if warmup < 1 or iterations < 1 or breakdown_iterations < 0:
        raise ValueError("Require warmup >= 1, iterations >= 1, breakdown_iterations >= 0")
    if backend != "baseline" and mode is not None:
        raise ValueError("--mode is only supported for --backend baseline; omit it for optimized/tensorrt")
    if backend == "baseline" and mode is None:
        mode = "eager"
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    LOG.handlers = [logging.StreamHandler(sys.stdout)]
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        LOG.addHandler(logging.FileHandler(log, mode="x", encoding="utf-8"))

    compile_mode = "max-autotune" if mode == "compile" else None
    LOG.info("backend=%s mask_dtype_fix=%s seed=7", backend, backend != "tensorrt")
    if backend == "baseline":
        LOG.info("mode=%s compile_mode=%s", mode, compile_mode)
    LOG.info("torch=%s cuda=%s gpu=%s", torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    LOG.info("checkpoint=%s observation=%s", checkpoint.resolve(), observation.resolve())
    np.random.seed(7)
    torch.manual_seed(7)
    inputs = load_observation(observation)
    if mode == "compile":
        configure_compiler()
    LOG.info("Loading policy; initialization/compilation runs during warmup.")
    policy = load_policy(
        checkpoint, sample_kwargs={"num_steps": 10}, compile_mode=compile_mode, backend=backend, engine=engine
    )
    prepare_policy_for_benchmark(policy)
    config = policy._model.config
    if backend == "optimized":
        LOG.info("%s", policy._model.execution_description())
    else:
        LOG.info("image_count=3 precision=%s", "selective_BF16" if backend == "baseline" else "FP8_mixed")
    LOG.info("batch=1 horizon=%d action_dim=%d num_steps=10", config.action_horizon, config.action_dim)
    LOG.info("boundary=in-memory observation -> CPU NumPy actions; file I/O/load/warmup excluded")

    e2e = benchmark(policy, inputs, warmup=warmup, iterations=iterations)
    stages = None
    if breakdown_iterations:
        with StageTimer(policy) as timer:
            stages = benchmark(policy, inputs, warmup=10, iterations=breakdown_iterations, timer=timer)
    print_report(e2e, stages)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    tyro.cli(main)

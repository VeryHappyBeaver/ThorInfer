"""Run pi0.5 LIBERO inference directly or through the official WebSocket API."""

import dataclasses
import logging
import os
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np
import tyro
from openpi_client.base_policy import BasePolicy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


DEFAULT_CHECKPOINT = Path("checkpoints/pi05_libero_pytorch")
Backend = Literal["baseline", "optimized", "tensorrt"]


def load_observation(path: Path) -> dict:
    """Read an exported observation, including its scalar task prompt."""
    with np.load(path, allow_pickle=False) as data:
        observation = {key: data[key] for key in data.files}
    observation["prompt"] = observation["prompt"].item()
    return observation


def load_policy(
    checkpoint: Path, *, sample_kwargs: dict | None = None, compile_mode: str | None = None,
    backend: Backend = "baseline", engine: Path | None = None,
) -> BasePolicy:
    """Load a policy and optionally attach NVIDIA's official TensorRT runtime."""
    if backend == "tensorrt":
        if engine is None or not engine.is_file():
            raise FileNotFoundError(f"--backend tensorrt requires an existing --engine: {engine}")
        if compile_mode is not None or (sample_kwargs or {}).get("num_steps", 10) != 10:
            raise ValueError("TensorRT uses the engine's fixed 10 steps; torch.compile is unsupported")
    elif engine is not None:
        raise ValueError("--engine requires --backend tensorrt")
    use_packed_only = False
    if backend == "optimized":
        from optimized.model import can_load_packed_only

        use_packed_only = can_load_packed_only(checkpoint)
    # An incorrect path must not fall through to the official JAX loader.
    if not use_packed_only and not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(checkpoint / "model.safetensors")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from openpi.training import config

    train_config = config.get_config("pi05_libero")
    train_config = dataclasses.replace(
        train_config, model=dataclasses.replace(train_config.model, pytorch_compile_mode=compile_mode)
    )
    started = time.perf_counter()
    if use_packed_only:
        from optimized.model import create_packed_policy

        policy = create_packed_policy(
            train_config, checkpoint, pytorch_device="cuda", sample_kwargs=sample_kwargs
        )
    else:
        from openpi.policies import policy_config

        if backend == "optimized":
            from optimized.model import OptimizedPi0Config

            train_config = dataclasses.replace(
                train_config, model=OptimizedPi0Config(**dataclasses.asdict(train_config.model))
            )
        policy = policy_config.create_trained_policy(
            train_config, checkpoint, pytorch_device="cuda", sample_kwargs=sample_kwargs
        )
    if backend == "optimized":
        from optimized.policy import install_fast_infer

        install_fast_infer(policy)
        execution = policy._model.execution_description() + " fast-infer"
    elif backend == "tensorrt":
        from deployment_scripts.trt_model_forward import setup_pi0_tensorrt_engine

        policy = setup_pi0_tensorrt_engine(policy, str(engine))
        execution = "image_count=3 NVIDIA TensorRT FP8"
    else:
        execution = f"official BF16, {compile_mode or 'eager'}"
    print(
        f"Loaded: {checkpoint.resolve()} ({backend}, CUDA, {execution}; "
        f"{time.perf_counter() - started:.2f} s)",
        flush=True,
    )
    return policy


def run_once(policy: BasePolicy, observation: Path, output: Path | None = None) -> np.ndarray:
    """Infer once, check the LIBERO action chunk, and optionally save it as NPY."""
    if output is not None and output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    inputs = load_observation(observation)
    started = time.perf_counter()
    result = policy.infer(inputs)
    elapsed_ms = (time.perf_counter() - started) * 1000
    actions = np.asarray(result["actions"])
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite LIBERO actions with shape (10, 7), got {actions.shape}")
    print(f"Observation: {observation.resolve()}", flush=True)
    print(
        f"Actions: shape={actions.shape}, dtype={actions.dtype}, finite=True, "
        f"range=[{actions.min():.6f}, {actions.max():.6f}]",
        flush=True,
    )
    print(f"First action: {np.array2string(actions[0], precision=6)}", flush=True)
    print(f"Call latency: {elapsed_ms:.2f} ms (includes preprocessing and postprocessing)", flush=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            np.save(stream, actions, allow_pickle=False)
        print(f"Saved: {output.resolve()}", flush=True)
    return actions


def direct(
    observation: Path, output: Path | None = None, checkpoint: Path = DEFAULT_CHECKPOINT,
    backend: Backend = "baseline", engine: Path | None = None,
) -> None:
    """Load a model and infer once from an exported observation.

    Args:
        observation: Input NPZ from libero_export.py.
        output: Optional output NPY; an existing file will not be overwritten.
        checkpoint: PyTorch checkpoint directory, including normalization assets.
        backend: Baseline, optimized, or NVIDIA TensorRT model implementation.
        engine: Required for TensorRT; path to the batch-one FP8 engine.
    """
    run_once(load_policy(checkpoint, backend=backend, engine=engine), observation, output)


def serve(
    checkpoint: Path = DEFAULT_CHECKPOINT, host: str = "127.0.0.1", port: int = 8000,
    backend: Backend = "baseline", engine: Path | None = None,
) -> None:
    """Load a model once and serve inference requests until interrupted.

    Args:
        checkpoint: PyTorch checkpoint directory, including normalization assets.
        backend: Baseline, optimized, or NVIDIA TensorRT model implementation.
        engine: Required for TensorRT; path to the batch-one FP8 engine.
        host: Address to bind; defaults to local connections only.
        port: WebSocket listening port.
    """
    policy = load_policy(checkpoint, backend=backend, engine=engine)
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    print(f"Serving: ws://{host}:{port} (Ctrl+C to stop)", flush=True)
    WebsocketPolicyServer(policy=policy, host=host, port=port, metadata=policy.metadata).serve_forever()


def client(observation: Path, output: Path | None = None, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Send one observation to a running service; no local model is loaded.

    Args:
        observation: Input NPZ from libero_export.py.
        output: Optional output NPY; an existing file will not be overwritten.
        host: Model server hostname or IP address.
        port: Model server port.
    """
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    run_once(WebsocketClientPolicy(host=host, port=port), observation, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.extras.subcommand_cli_from_dict({"direct": direct, "serve": serve, "client": client})

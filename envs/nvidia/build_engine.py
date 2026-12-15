"""Build the official pi05_libero FP8 ONNX for the repository's batch-one policy."""

import json
from pathlib import Path
import time

import tensorrt as trt
import tyro


def main(onnx: Path, engine: Path) -> None:
    """Build a static batch=1, language=208, horizon=10 TensorRT engine.

    Args:
        onnx: Official FP8 ONNX path; its external .data must be alongside it.
        engine: New engine file; existing engine and timing cache are rejected.
    """
    if not onnx.is_file():
        raise FileNotFoundError(onnx)
    cache_path = engine.with_suffix(".timing.cache")
    for path in (engine, cache_path):
        if path.exists():
            raise FileExistsError(path)
    engine.parent.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, "")
    started = time.perf_counter()
    with trt.Builder(logger) as builder:
        with builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)) as network:
            with trt.OnnxParser(network, logger) as parser:
                if not parser.parse_from_file(str(onnx)):
                    raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
                shapes = {
                    "images": (1, 9, 224, 224),
                    "img_masks": (1, 3),
                    "lang_tokens": (1, 208),
                    "lang_masks": (1, 208),
                    "state": (1, 32),
                    "noise": (1, 10, 32),
                }
                if {network.get_input(i).name for i in range(network.num_inputs)} != shapes.keys():
                    raise ValueError("Expected official pi05_libero ONNX inputs")
                for i in range(network.num_inputs):
                    tensor = network.get_input(i)
                    tensor.shape = shapes[tensor.name]
                config = builder.create_builder_config()
                config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
                config.set_timing_cache(config.create_timing_cache(b""), ignore_mismatch=False)
                print(f"Building TensorRT {trt.__version__}: {shapes}", flush=True)
                serialized = builder.build_serialized_network(network, config)
                if serialized is None:
                    raise RuntimeError("TensorRT engine build failed; see builder log")
                with engine.open("xb") as stream:
                    stream.write(serialized)
                with cache_path.open("xb") as stream:
                    stream.write(config.get_timing_cache().serialize())
    print(json.dumps({"engine": str(engine.resolve()), "bytes": engine.stat().st_size,
                      "elapsed_seconds": time.perf_counter() - started, "shapes": shapes}), flush=True)


if __name__ == "__main__":
    tyro.cli(main)

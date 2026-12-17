"""Evaluate end-to-end post-processed action cosine similarity across fixed LIBERO observations.

Reproduces the README cosine table by generating the same deterministic noise per
sample as scripts/model_dump.py (base seed + sha256(case_id)) and comparing flattened
70-dim [10, 7] final policy actions against OpenPI PyTorch BF16 eager.

Examples:
    # 1) Save baseline eager reference actions (root environment)
    uv run --locked python scripts/eval_cosine.py \
      --backend baseline --save-actions temp/baseline_actions.npz

    # 2) Compare ThorInfer FP8 (3-image opt_implement) against the saved baseline
    IMAGE_COUNT=3 STAGE_IMPL=opt_implement \
      uv run --locked --project envs/optimized python scripts/eval_cosine.py \
      --backend optimized --reference temp/baseline_actions.npz

    # 3) Compare NVIDIA TensorRT FP8 against the saved baseline (envs/nvidia)
    uv run --locked --project envs/nvidia python scripts/eval_cosine.py \
      --backend tensorrt --engine checkpoints/nvidia_pi05_libero_fp8/engine/model_fp8_b1.engine \
      --reference temp/baseline_actions.npz
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import tyro

from infer import Backend, DEFAULT_CHECKPOINT, load_observation, load_policy
from infer_latency import prepare_policy_for_benchmark


def derive_noise(case_id: str, seed: int, shape: tuple[int, int]) -> np.ndarray:
    """Derive deterministic FP32 noise matching scripts/model_dump.py."""
    noise_seed = (seed + int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)) % 2**32
    return np.random.default_rng(noise_seed).standard_normal(shape, dtype=np.float32)


def collect_cases(dataset: Path, case_ids: tuple[str, ...]) -> list[tuple[str, Path]]:
    manifest = dataset / "manifest.json"
    if manifest.is_file():
        entries = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
        observations = {entry["id"]: dataset / entry["observation"] for entry in entries}
    else:
        observations = {
            str(path.parent.relative_to(dataset)): path
            for path in sorted(dataset.glob("*/task_*/observation.npz"))
        }
    if not observations:
        raise FileNotFoundError(f"No observations found under {dataset}")
    if set(case_ids) - observations.keys():
        unknown = sorted(set(case_ids) - observations.keys())
        raise ValueError(f"Unknown case_ids: {unknown}")
    if case_ids:
        return [(cid, observations[cid]) for cid in case_ids]
    return list(observations.items())


def run_backend(
    cases: list[tuple[str, Path]],
    *,
    backend: Backend,
    checkpoint: Path,
    engine: Path | None,
    seed: int,
    num_steps: int,
) -> tuple[dict[str, np.ndarray], str]:
    policy = load_policy(
        checkpoint,
        backend=backend,
        engine=engine,
        compile_mode=None,
        sample_kwargs={"num_steps": num_steps},
    )
    if backend == "baseline":
        prepare_policy_for_benchmark(policy)

    if hasattr(policy._model, "execution_description"):
        execution = policy._model.execution_description()
    elif backend == "tensorrt":
        execution = "image_count=3 NVIDIA TensorRT FP8"
    else:
        execution = "official BF16, eager"

    if hasattr(policy._model, "config"):
        shape = (policy._model.config.action_horizon, policy._model.config.action_dim)
    else:
        shape = (10, 32)

    actions_map: dict[str, np.ndarray] = {}
    for index, (case_id, path) in enumerate(cases, 1):
        obs = load_observation(path)
        noise = derive_noise(case_id, seed, shape)
        out = np.asarray(policy.infer(obs, noise=noise)["actions"], dtype=np.float32)
        if out.shape != (10, 7) or not np.isfinite(out).all():
            raise RuntimeError(f"Invalid actions for {case_id}: shape={out.shape}, finite={np.isfinite(out).all()}")
        actions_map[case_id] = out
        if index % 10 == 0 or index == len(cases):
            print(f"[{backend}] {index}/{len(cases)} completed", flush=True)
    return actions_map, execution


def cosine_and_max_abs(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    a = np.asarray(actual, dtype=np.float64).reshape(-1)
    e = np.asarray(expected, dtype=np.float64).reshape(-1)
    max_abs = float(np.max(np.abs(a - e)))
    a_norm = float(np.linalg.norm(a))
    e_norm = float(np.linalg.norm(e))
    if a_norm == 0.0 or e_norm == 0.0:
        cos = 1.0 if (a_norm == 0.0 and e_norm == 0.0) else 0.0
    else:
        cos = float(np.clip(np.dot(a, e) / (a_norm * e_norm), -1.0, 1.0))
    return cos, max_abs


def main(
    *,
    backend: Backend = "optimized",
    checkpoint: Path = DEFAULT_CHECKPOINT,
    engine: Path | None = None,
    dataset: Path = Path("dataset/pi05_libero"),
    reference: Path | None = None,
    save_actions: Path | None = None,
    output_json: Path | None = None,
    seed: int = 7,
    num_steps: int = 10,
    case_ids: tuple[str, ...] = (),
) -> None:
    """Run deterministic policy inference and compute final-action cosine similarity.

    Args:
        backend: Policy backend to evaluate (baseline, optimized, or tensorrt).
        checkpoint: Official PyTorch checkpoint and normalization assets directory.
        engine: TensorRT engine path (required when backend=tensorrt).
        dataset: Root directory containing manifest.json and suite/task_XX/observation.npz.
        reference: Reference actions .npz produced by --backend baseline --save-actions.
            If omitted and backend != baseline, baseline eager is run in the same process.
        save_actions: Optional .npz path to save this backend's [10, 7] actions.
        output_json: Optional JSON path to save detailed per-case and aggregate metrics.
        seed: Base noise seed matching scripts/model_dump.py (default: 7).
        num_steps: Number of denoising steps (default: 10).
        case_ids: Optional subset of case IDs (empty selects all dataset cases).
    """
    if save_actions is not None and save_actions.exists():
        raise FileExistsError(f"Output already exists: {save_actions}")
    if output_json is not None and output_json.exists():
        raise FileExistsError(f"Output already exists: {output_json}")

    cases = collect_cases(dataset, case_ids)
    actual, execution = run_backend(
        cases,
        backend=backend,
        checkpoint=checkpoint,
        engine=engine,
        seed=seed,
        num_steps=num_steps,
    )

    if save_actions is not None:
        save_actions.parent.mkdir(parents=True, exist_ok=True)
        with save_actions.open("xb") as stream:
            np.savez(stream, **actual)
        print(f"Saved {len(actual)} action arrays to {save_actions}", flush=True)

    if reference is None and backend != "baseline":
        default_ref = dataset / "baseline_actions.npz"
        if (
            seed == 7
            and num_steps == 10
            and not (checkpoint / "model.safetensors").is_file()
            and default_ref.is_file()
        ):
            print(
                f"No --reference provided and {checkpoint / 'model.safetensors'} is absent; "
                f"using repository reference {default_ref}.",
                flush=True,
            )
            reference = default_ref

    if reference is not None:
        with np.load(reference, allow_pickle=False) as ref_data:
            ref = {key: ref_data[key] for key in ref_data.files}
        missing = [cid for cid, _ in cases if cid not in ref]
        if missing:
            raise KeyError(f"Reference {reference} is missing cases: {missing[:5]}")
    elif backend == "baseline":
        return
    else:
        print("No --reference provided; running baseline eager in current environment...", flush=True)
        ref, _ = run_backend(
            cases,
            backend="baseline",
            checkpoint=checkpoint,
            engine=None,
            seed=seed,
            num_steps=num_steps,
        )

    per_case = {}
    by_suite: dict[str, list[float]] = {}
    for cid, _ in cases:
        cos, max_abs = cosine_and_max_abs(actual[cid], ref[cid])
        per_case[cid] = {"cosine": cos, "max_abs": max_abs}
        suite = cid.split("/", 1)[0]
        by_suite.setdefault(suite, []).append(cos)

    cosines = [v["cosine"] for v in per_case.values()]
    max_abs_vals = [v["max_abs"] for v in per_case.values()]
    min_case = min(per_case, key=lambda k: per_case[k]["cosine"])
    worst_abs_case = max(per_case, key=lambda k: per_case[k]["max_abs"])

    runtime_env = {
        key: os.environ.get(key)
        for key in (
            "IMAGE_COUNT", "STAGE_IMPL", "ENCODE_IMPL", "PREFILL_IMPL", "DENOISE_IMPL",
            "PRECISION", "ENCODE_PRECISION", "PREFILL_PRECISION", "DENOISE_PRECISION",
        )
    }
    summary = {
        "backend": backend,
        "execution": execution,
        "runtime_env": runtime_env,
        "checkpoint": str(checkpoint),
        "engine": str(engine) if engine is not None else None,
        "dataset": str(dataset),
        "reference": str(reference) if reference is not None else "in-process baseline",
        "seed": seed,
        "num_steps": num_steps,
        "num_cases": len(cases),
        "mean_cosine": float(np.mean(cosines)),
        "min_cosine": float(per_case[min_case]["cosine"]),
        "min_cosine_case": min_case,
        "mean_max_abs": float(np.mean(max_abs_vals)),
        "worst_max_abs": float(per_case[worst_abs_case]["max_abs"]),
        "worst_max_abs_case": worst_abs_case,
        "task_00_cosine": per_case["libero_spatial/task_00"]["cosine"]
        if "libero_spatial/task_00" in per_case
        else None,
        "suites": {
            suite: {
                "count": len(vals),
                "mean_cosine": float(np.mean(vals)),
                "min_cosine": float(np.min(vals)),
            }
            for suite, vals in by_suite.items()
        },
        "cases": per_case,
    }

    print(f"\n=== Final Action Cosine Summary ({backend}, {execution}, N={len(cases)}) ===")
    print(f"Mean cosine:            {summary['mean_cosine']:.6f}")
    print(f"Min cosine:             {summary['min_cosine']:.6f} ({min_case})")
    if summary["task_00_cosine"] is not None:
        print(f"libero_spatial/task_00: {summary['task_00_cosine']:.6f}")
    print(f"Mean / worst max_abs:   {summary['mean_max_abs']:.6f} / {summary['worst_max_abs']:.6f} ({worst_abs_case})")
    print("Per-suite breakdown:")
    for suite, stats in summary["suites"].items():
        print(f"  {suite:16s} (n={stats['count']:2d}): mean={stats['mean_cosine']:.6f}, min={stats['min_cosine']:.6f}")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON summary to {output_json}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)

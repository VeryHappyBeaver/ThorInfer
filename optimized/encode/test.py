from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import importlib
import os
from pathlib import Path
from typing import Literal

import torch
import tyro

from optimized.policy import IMAGE_COUNT, dump_dir
from optimized.model import stage_weights as bind_weights
from optimized.utils.benchmark import (
    evaluate,
    iter_stage_test_runs,
    load_stage_dump,
    load_stage_policy,
    robot_actions,
    validate_comparison,
)
from optimized.encode.reference import encode
from optimized.prefill.reference import prefill
from optimized.prefill.test import stage_weights as prefill_stage_weights
from optimized.denoise.reference import denoise
from optimized.denoise.test import stage_weights as denoise_stage_weights

ROOT = Path(__file__).resolve().parents[2]


def stage_weights(model, implementation=None):
    return bind_weights(model, "encode", implementation)


def load_inputs(path):
    stages = load_stage_dump(path)
    return tuple(stages["prepare"][key] for key in ("images", "img_masks", "lang_tokens", "lang_masks"))


def load_outputs(path):
    """Saved baseline, excluded from timing."""
    stages = torch.load(path / "stages.pt", map_location="cuda", weights_only=True)
    return tuple(stages["encode"][key] for key in ("prefix_embs", "prefix_pad_masks", "prefix_att_masks"))


def main(
    suite: Literal["libero_spatial", "libero_object", "libero_goal", "libero_10"] = "libero_spatial",
    task_id: int = 0,
    dataset: Path = ROOT / "dataset/pi05_libero",
    checkpoint: Path = ROOT / "checkpoints/pi05_libero_pytorch",
    candidate: str = "dataset",
    mode: Literal["action_cosine", "elementwise", "l2"] = "action_cosine",
    min_cosine: float = 0.9995,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    matched_ratio: float = 0.95,
    max_diff: float = 1e-5,
    warmup: int = 10,
    iterations: int = 50,
    repeat: int = 1,
    cooldown: float = 30.0,
    configs: tuple[str, ...] = (),
) -> int:
    """Compare encode on one saved task.

    Args:
        task_id: Suite task index.
        candidate: module:function, or dataset for saved outputs.
        mode: Final actions (action_cosine) or stage outputs (elementwise/l2).
        min_cosine: Floor for both action comparisons (FP8+NVFP4: 0.995).
        atol: Absolute tolerance.
        rtol: Relative tolerance.
        matched_ratio: Minimum per-tensor matching fraction.
        max_diff: Strict normalized squared L2 limit.
        repeat: Repeat count under a single model load (e.g. 2 for A1/A2 or B1/B2).
        cooldown: Cooldown seconds between consecutive runs when repeat > 1 or multiple configs.
        configs: Optional comma-separated KEY=VAL env override sets (e.g. PDL=1 PDL=0).
    """
    comparison = dict(mode=mode, min_cosine=min_cosine, atol=atol, rtol=rtol,
                      required_matched_ratio=matched_ratio, max_diff=max_diff)
    validate_comparison(**comparison)
    if warmup < 0 or iterations < 1:
        raise ValueError("Require warmup >= 0 and iterations >= 1")
    if repeat < 1 or cooldown < 0:
        raise ValueError("Require repeat >= 1 and cooldown >= 0")
    path = dump_dir(dataset / suite / f"task_{task_id:02d}")
    filenames = ("stages.pt", "model.pt") if mode == "action_cosine" else ("stages.pt",)
    for filename in filenames:
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    implementation = None
    if candidate != "dataset":
        module, name = candidate.split(":")
        implementation = getattr(importlib.import_module(module), name)
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        policy = load_stage_policy(checkpoint)
        model = policy._model
    inputs = load_inputs(path)
    reference_fn = partial(encode, *inputs, *stage_weights(model, encode))
    candidate_fn = (partial(load_outputs, path) if implementation is None
                    else partial(implementation, *inputs, *stage_weights(model, implementation)))
    action_comparison = {}
    if mode == "action_cosine":
        saved_model = torch.load(path / "model.pt", map_location="cuda", weights_only=True)
        saved = saved_model["inputs"]
        postprocess = partial(robot_actions, output_transform=policy._output_transform,
                              state=saved["observation"]["state"])
        baseline_actions = postprocess(saved_model["outputs"]["actions"])
        prefill_weights, prefill_config = prefill_stage_weights(model, prefill)
        denoise_weights, denoise_config = denoise_stage_weights(model, denoise)

        def to_actions(output):
            prefix_embs, pad_masks, att_masks = output
            kv = prefill(prefix_embs, pad_masks, att_masks, prefill_weights, prefill_config)
            actions = denoise(pad_masks, kv, saved["noise"], saved["num_steps"],
                              denoise_weights, denoise_config)
            return postprocess(actions)

        action_comparison = dict(to_actions=to_actions, baseline_actions=baseline_actions)

    thresholds = {
        "action_cosine": f"min_cosine={min_cosine:g}",
        "elementwise": f"atol={atol:g} | rtol={rtol:g} | required_matched_ratio={matched_ratio:g}",
        "l2": f"max_diff={max_diff:g}",
    }
    columns = {
        "action_cosine": [("cosine", "ref_cosine", ".8f"), ("max_abs", "ref_max_abs", ".6g"),
                          ("baseline_cosine", "baseline_cosine", ".8f"),
                          ("baseline_max_abs", "baseline_max_abs", ".6g")],
        "elementwise": [("matched_min", "matched_min", ".6f")],
        "l2": [("diff_max", "diff_max", ".6g")],
    }[mode] + [("ref_ms", "ref_ms", ".3f"), ("candidate_ms", "candidate_ms", ".3f"),
              ("speedup", "speedup", ".2f")]
    print(f"encode | suite={suite} | image_count={IMAGE_COUNT} | candidate={candidate} | cases=1 | mode={mode} | {thresholds[mode]}\n", flush=True)
    print(f"{'case':<24}  {'status':<6}  " + "  ".join(f"{label:>16}" for _, label, _ in columns), flush=True)

    eval_once = partial(
        evaluate, reference_fn, candidate_fn, **comparison, **action_comparison,
        warmup=warmup, iterations=iterations, time_candidate=implementation is not None, steady=True,
    )
    results = []
    for run_label, result in iter_stage_test_runs(eval_once, repeat=repeat, cooldown=cooldown, configs=configs):
        results.append((run_label, result))
        if run_label:
            print(f"# {run_label}", flush=True)
        status = "PASS" if result["passed"] else "FAIL"
        values = [format(result[key], fmt) if result[key] is not None else "-" for key, _, fmt in columns]
        speedup = values[-1] + "x" if result["speedup"] is not None else "-"
        values[-1] = speedup
        print(f"{str(path.relative_to(dataset)):<24}  {status:<6}  " + "  ".join(f"{v:>16}" for v in values), flush=True)
        for item in result["outputs"]:
            if not item["passed"]:
                details = ", ".join(f"{key}={value}" for key, value in item.items()
                                    if key not in ("path", "passed", "floating"))
                print(f"  {item['path']}: {details}", flush=True)

    passed_count = sum(int(r["passed"]) for _, r in results)
    all_passed = passed_count == len(results)
    overall = "PASS" if all_passed else "FAIL"
    print(f"\nOverall: {overall} | passed={passed_count}/{len(results)}", flush=True)
    if len(results) == 1:
        speedup_s = f"{results[0][1]['speedup']:.2f}x" if results[0][1]["speedup"] is not None else "-"
        print(f"Geometric mean speedup: {speedup_s}", flush=True)
    else:
        cand_ms = [r["candidate_ms"] for _, r in results if r["candidate_ms"] is not None]
        if cand_ms and not configs:
            print(f"Mean candidate_ms: {sum(cand_ms) / len(cand_ms):.3f} ms", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(tyro.cli(main))

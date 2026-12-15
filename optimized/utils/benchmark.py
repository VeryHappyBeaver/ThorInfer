"""Stage and final-action validation and CUDA-event timing for stage callables.

Stage outputs must preserve structure, shape, dtype, finite values and exact
non-floating values. Default action_cosine compares final actions with reference
and saved baseline; elementwise/l2 compare stage tensors. Continuation and
postprocessing stay outside stage timing. Inputs are read-only.
"""

from contextlib import nullcontext
import math
import os
import time

import torch

from optimized.policy import IMAGE_COUNT
from optimized.utils.frequency import FrequencyMonitor, warmup_until_stable


def load_stage_policy(checkpoint):
    """Stage tools call their chosen function directly, using the official weights and postprocessing."""
    from scripts.infer import load_policy

    policy = load_policy(checkpoint, backend="baseline")
    policy._model._checkpoint_dir = checkpoint
    policy._model._packed_weights = {}
    return policy


def load_stage_dump(path):
    stages = torch.load(path / "stages.pt", map_location="cuda", weights_only=True)
    prepare, encode = stages["prepare"], stages["encode"]
    images = len(prepare["images"])
    prefix = IMAGE_COUNT * 256 + prepare["lang_tokens"].shape[1]
    if (images != IMAGE_COUNT or len(prepare["img_masks"]) != IMAGE_COUNT
            or any(t.shape[1] != prefix for t in encode.values())
            or any(t.shape[2] != prefix for layer in stages["prefill"]["kv"] for t in layer.values())):
        raise ValueError(f"Inconsistent stage shapes for IMAGE_COUNT={IMAGE_COUNT} in {path}")
    print(f"dump={path} images={images} prefix_tokens={prefix} kv_tokens={prefix}", flush=True)
    return stages


def validate_comparison(*, mode="action_cosine", min_cosine=0.9995, atol=1e-3,
                        rtol=1e-3, required_matched_ratio=0.95, max_diff=1e-5):
    """Validate the selected mode's thresholds before loading or running a model."""
    if mode == "action_cosine":
        if not math.isfinite(min_cosine) or not 0 < min_cosine <= 1:
            raise ValueError("Require finite 0 < min-cosine <= 1")
    elif mode == "elementwise":
        if not all(math.isfinite(tol) and tol >= 0 for tol in (atol, rtol)) or not 0 < required_matched_ratio <= 1:
            raise ValueError("Require finite atol/rtol >= 0 and 0 < matched-ratio <= 1")
    elif mode == "l2":
        if not math.isfinite(max_diff) or max_diff <= 0:
            raise ValueError("Require finite max-diff > 0")
    else:
        raise ValueError(f"Unknown comparison mode: {mode}")


def _compare_tensor(actual, expected, *, mode, atol, rtol, required_matched_ratio, max_diff):
    """Validate a tensor pair, then compare exact values or floating-point errors."""
    result = dict(passed=False, floating=False)
    if mode == "elementwise":
        result.update(matched_ratio=0.0, max_abs=math.nan, max_rel=math.nan)
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return {**result, "reason": "output structure mismatch"}
    result["floating"] = expected.is_floating_point()
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        reason = f"shape/dtype mismatch: {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
        return {**result, "reason": reason}
    if not (torch.isfinite(actual).all() & torch.isfinite(expected).all()).item():
        return {**result, "reason": "non-finite output"}

    count = expected.numel()
    if not result["floating"]:
        equal = actual == expected
        result["passed"] = equal.all().item()
        if mode == "elementwise":
            result.update(matched_ratio=equal.float().mean().item() if count else 1.0,
                          max_abs=math.nan if count else 0.0, max_rel=math.nan if count else 0.0)
        if not result["passed"]:
            result["reason"] = "non-floating output mismatch"
        return result

    if mode == "action_cosine":
        return dict(passed=True, floating=True)

    if mode == "l2":
        a, e = actual.double(), expected.double()
        denominator = (a.square() + e.square()).sum().item()
        diff = (a - e).square().sum().item() / denominator if denominator else 0.0
        return dict(passed=diff < max_diff, floating=True, diff=diff)

    if not count:
        return dict(passed=True, floating=True, matched_ratio=1.0, max_abs=0.0, max_rel=0.0)
    error = (actual.float() - expected.float()).abs()
    relative = error / (expected.float().abs() + 1e-8)
    mismatches = ((error > atol) & (relative > rtol)).sum().item()
    ratio = 1.0 - mismatches / count
    return dict(passed=ratio >= required_matched_ratio, floating=True, matched_ratio=ratio,
                max_abs=error.max().item(), max_rel=relative.max().item())


@torch.no_grad()
def compare_outputs(actual, expected, *, mode="action_cosine", atol=1e-3, rtol=1e-3,
                    required_matched_ratio=0.95, max_diff=1e-5):
    """Check stage contracts; compare float errors only for elementwise/l2 modes.

    D = sum((actual - expected)**2) / sum(actual**2 + expected**2), in float64.
    """
    if mode not in ("action_cosine", "elementwise", "l2"):
        raise ValueError(f"Unknown comparison mode: {mode}")
    outputs = []

    def visit(actual, expected, path):
        if isinstance(expected, dict) and isinstance(actual, dict) and actual.keys() == expected.keys():
            for key in expected:
                visit(actual[key], expected[key], f"{path}.{key}")
            return
        if type(expected) in (tuple, list) and type(actual) is type(expected) and len(actual) == len(expected):
            for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
                visit(a, e, f"{path}[{index}]")
            return
        outputs.append(dict(path=path, **_compare_tensor(
            actual, expected, mode=mode, atol=atol, rtol=rtol,
            required_matched_ratio=required_matched_ratio, max_diff=max_diff,
        )))

    visit(actual, expected, "output")
    result = {"passed": bool(outputs) and all(item["passed"] for item in outputs), "outputs": outputs}
    if mode == "elementwise":
        result["matched_min"] = min(
            (item["matched_ratio"] for item in outputs if item["floating"]), default=1.0)
    elif mode == "l2":
        result["diff_max"] = max((item["diff"] for item in outputs if "diff" in item), default=None)
    return result


def robot_actions(actions, *, output_transform, state):
    """Apply the policy's existing output transform to one saved batch=1 case."""
    outputs = {
        "state": state[0].detach().cpu().numpy().copy(),
        "actions": actions[0].detach().cpu().numpy().copy(),
    }
    return torch.as_tensor(output_transform(outputs)["actions"])


@torch.no_grad()
def compare_actions(actual, expected, *, min_cosine):
    """Compare the whole robot action chunk in float64; max_abs is diagnostic."""
    result = dict(passed=False, cosine=None, max_abs=None)
    if actual.shape != expected.shape or actual.numel() == 0:
        return {**result, "reason": "final action shape mismatch or empty output"}
    if not (torch.isfinite(actual).all() & torch.isfinite(expected).all()).item():
        return {**result, "reason": "non-finite final actions"}
    a, e = actual.double().reshape(-1), expected.double().reshape(-1)
    a_norm, e_norm = a.norm().item(), e.norm().item()
    max_abs = (a - e).abs().max().item()
    if not a_norm or not e_norm:
        both_zero = a_norm == e_norm == 0
        return dict(passed=both_zero, cosine=1.0 if both_zero else 0.0, max_abs=max_abs)
    cosine = (torch.dot(a, e) / (a_norm * e_norm + 1e-8)).clamp(-1, 1).item()
    return dict(passed=cosine >= min_cosine, cosine=cosine, max_abs=max_abs)


@torch.no_grad()
def measure_latency(fn, *, warmup, iterations, steady=False):
    """Mean CUDA-event interval in ms; L2 clearing is outside each timed call."""
    cache = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    with FrequencyMonitor() if steady else nullcontext() as monitor:
        if steady:
            def warmup_call():
                cache.zero_()
                fn()

            warmup_until_stable(warmup_call, monitor, min_iterations=warmup)
        else:
            for _ in range(warmup):
                cache.zero_()
                fn()
        for start, end in zip(starts, ends, strict=True):
            cache.zero_()
            torch.cuda.synchronize()
            start.record()
            fn()
            end.record()
        torch.cuda.synchronize()
        return sum(start.elapsed_time(end) for start, end in zip(starts, ends, strict=True)) / iterations


@torch.no_grad()
def evaluate(reference_fn, candidate_fn, *, mode="action_cosine", to_actions=None,
             baseline_actions=None, min_cosine=0.9995, atol=1e-3, rtol=1e-3,
             required_matched_ratio=0.95, max_diff=1e-5, warmup=10, iterations=50,
             time_candidate=True, steady=False):
    """Select comparison by mode, then time only successful stage callables.

    action_cosine requires to_actions and baseline_actions. The other modes
    compare stage outputs directly and do not call to_actions.
    """
    validate_comparison(mode=mode, min_cosine=min_cosine, atol=atol, rtol=rtol,
                        required_matched_ratio=required_matched_ratio, max_diff=max_diff)
    expected = reference_fn()
    actual = candidate_fn()
    result = compare_outputs(actual, expected, mode=mode, atol=atol, rtol=rtol,
                             required_matched_ratio=required_matched_ratio, max_diff=max_diff)
    result.update(cosine=None, max_abs=None, baseline_cosine=None, baseline_max_abs=None,
                  ref_ms=None, candidate_ms=None, speedup=None)
    if not result["passed"]:
        return result

    if mode == "action_cosine":
        expected_actions = to_actions(expected)
        actual_actions = to_actions(actual)
        for prefix, target in (("", expected_actions), ("baseline_", baseline_actions)):
            comparison = compare_actions(actual_actions, target, min_cosine=min_cosine)
            result.update({prefix + key: comparison[key] for key in ("cosine", "max_abs")})
            result["outputs"].append(dict(path=prefix + "actions", **comparison))
            result["passed"] &= comparison["passed"]
        del actual_actions, expected_actions
    del actual, expected
    if not result["passed"]:
        return result

    result["ref_ms"] = measure_latency(reference_fn, warmup=warmup, iterations=iterations, steady=steady)
    if time_candidate:
        result["candidate_ms"] = measure_latency(candidate_fn, warmup=warmup, iterations=iterations, steady=steady)
        result["speedup"] = result["ref_ms"] / result["candidate_ms"]
    return result


def iter_stage_test_runs(eval_fn, *, repeat=1, cooldown=30.0, configs=()):
    """Execute evaluate() across repeats and optional KEY=VAL env configs under one model load."""
    if repeat < 1:
        raise ValueError("Require repeat >= 1")
    if cooldown < 0:
        raise ValueError("Require cooldown >= 0")

    def _parse_cfg(spec):
        pairs = {}
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Invalid config entry {item!r}; expected KEY=VAL")
            k, v = item.split("=", 1)
            pairs[k.strip()] = v.strip()
        return pairs

    cfg_list = list(configs) if configs else [None]
    total_runs = len(cfg_list) * repeat
    run_idx = 0
    for cfg_spec in cfg_list:
        env_patch = _parse_cfg(cfg_spec) if cfg_spec is not None else {}
        saved_env = {k: os.environ.get(k) for k in env_patch}
        try:
            for k, v in env_patch.items():
                os.environ[k] = v
            for r in range(repeat):
                if run_idx > 0 and cooldown > 0:
                    time.sleep(cooldown)
                run_idx += 1
                label_parts = []
                if cfg_spec is not None:
                    label_parts.append(cfg_spec)
                if repeat > 1:
                    label_parts.append(f"run_{r + 1}/{repeat}")
                yield " | ".join(label_parts), eval_fn()
        finally:
            for k, old in saved_env.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

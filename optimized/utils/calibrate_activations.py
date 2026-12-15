"""Calibrate the official eager PI0.5 on pinned LeRobot LIBERO frames and ten noises.

Uses the same evenly spaced global frame selection from physical-intelligence/libero
as NVIDIA TensorRT FP8 calibration, reading parquet episodes directly via pyarrow.

From the repository root:
    uv run --locked --project envs/optimized python scripts/download_calibration_data.py
    uv run --locked --project envs/optimized python -m optimized.utils.calibrate_activations
"""

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack
import hashlib
import io
from itertools import accumulate
import json
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from safetensors.torch import load_file, save_file
import torch
import transformers
from transformers.models.gemma import modeling_gemma

# infer_latency imports its sibling modules by their script names.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from infer import DEFAULT_CHECKPOINT, load_policy
from infer_latency import prepare_policy_for_benchmark


DEFAULT_REPO_ID = "physical-intelligence/libero"
DEFAULT_REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"
DEFAULT_DATASET = Path("dataset/lerobot") / DEFAULT_REPO_ID
DEFAULT_NUM_SAMPLES = 32
SEED = 7
NOISE_SHAPE = (10, 1, 10, 32)
STEPS = 10


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _normalize_safetensors_metadata(path: Path) -> None:
    """Sort safetensors __metadata__ keys so repeated runs produce identical SHA-256."""
    blob = path.read_bytes()
    size = struct.unpack_from("<Q", blob)[0]
    header = json.loads(blob[8 : 8 + size])
    if "__metadata__" in header:
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    normalized = struct.pack("<Q", len(encoded)) + encoded + blob[8 + size :]
    if normalized != blob:
        path.write_bytes(normalized)


def save_artifact(path: Path, tensors: dict, metadata: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        save_file(tensors, pending, metadata=dict(sorted(metadata.items())))
        _normalize_safetensors_metadata(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def calibration_noises(path: Path) -> np.ndarray:
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    expected = torch.randn(NOISE_SHAPE, dtype=torch.float32, device="cpu", generator=generator)
    if not path.exists():
        save_artifact(path, {"noise": expected}, {
            "format": "pi05_calibration_noise_v1", "seed": str(SEED), "generator": "torch.Generator(cpu)",
        })
    noise = load_file(path)["noise"]
    if noise.dtype != torch.float32 or not torch.equal(noise, expected):
        raise ValueError(f"{path} does not match the seed-{SEED} FP32 noise bank")
    return noise.numpy()


def resolve_dataset_root(dataset: Path, repo_id: str) -> Path:
    if (dataset / "meta/info.json").is_file():
        return dataset
    nested = dataset / repo_id
    if (nested / "meta/info.json").is_file():
        return nested
    raise FileNotFoundError(
        f"LeRobot dataset metadata not found under {dataset}. "
        f"Run: uv run --locked --project envs/optimized python scripts/download_calibration_data.py"
    )


def load_lerobot_calibration_frames(
    dataset_root: Path, num_samples: int
) -> tuple[list[tuple[str, dict]], list[int], dict[str, str]]:
    """Read evenly spaced calibration frames directly from LeRobot parquet files."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    info_path = dataset_root / "meta/info.json"
    episodes_path = dataset_root / "meta/episodes.jsonl"
    tasks_path = dataset_root / "meta/tasks.jsonl"
    info = json.loads(info_path.read_text(encoding="utf-8"))

    episodes: dict[int, dict] = {}
    with episodes_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                entry = json.loads(line)
                episodes[int(entry["episode_index"])] = entry

    tasks: dict[int, str] = {}
    with tasks_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                entry = json.loads(line)
                tasks[int(entry["task_index"])] = str(entry["task"])

    total_frames = int(info["total_frames"])
    step_size = max(total_frames // num_samples, 1)
    global_indices = list(range(0, min(total_frames, num_samples * step_size), step_size))

    episode_ids = sorted(episodes)
    episode_ends = list(accumulate(int(episodes[i]["length"]) for i in episode_ids))
    if not episode_ends or episode_ends[-1] != total_frames:
        raise RuntimeError(
            f"Metadata total_frames ({total_frames}) does not match episode lengths ({episode_ends[-1] if episode_ends else 0})"
        )

    chunks_size = int(info["chunks_size"])
    data_path_template = info["data_path"]

    plan: list[tuple[int, int, int, str]] = []
    for gidx in global_indices:
        pos = bisect_right(episode_ends, gidx)
        ep_id = episode_ids[pos]
        gstart = episode_ends[pos - 1] if pos else 0
        local_row = gidx - gstart
        rel = data_path_template.format(episode_chunk=ep_id // chunks_size, episode_index=ep_id)
        plan.append((gidx, ep_id, local_row, rel))

    required_files = sorted({rel for _, _, _, rel in plan})
    missing = [rel for rel in required_files if not (dataset_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} calibration parquet file(s) under {dataset_root} (first: {missing[0]}). "
            f"Run: uv run --locked --project envs/optimized python scripts/download_calibration_data.py --num-samples {num_samples}"
        )

    source_hashes = {
        "meta/info.json": file_sha(info_path),
        "meta/episodes.jsonl": file_sha(episodes_path),
        "meta/tasks.jsonl": file_sha(tasks_path),
    }
    for rel in required_files:
        source_hashes[rel] = file_sha(dataset_root / rel)

    table_cache: dict[str, pq.Table] = {}
    samples: list[tuple[str, dict]] = []
    for gidx, ep_id, local_row, rel in plan:
        table = table_cache.get(rel)
        if table is None:
            table = pq.read_table(
                dataset_root / rel,
                columns=["image", "wrist_image", "state", "task_index", "index"],
            )
            table_cache[rel] = table

        actual_index = int(table["index"][local_row].as_py())
        if actual_index != gidx:
            raise RuntimeError(f"Frame index mismatch in {rel}[{local_row}]: expected {gidx}, got {actual_index}")

        img_bytes = table["image"][local_row].as_py()["bytes"]
        wrist_bytes = table["wrist_image"][local_row].as_py()["bytes"]
        image = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.uint8)
        wrist_image = np.asarray(Image.open(io.BytesIO(wrist_bytes)).convert("RGB"), dtype=np.uint8)
        state = np.asarray(table["state"][local_row].as_py(), dtype=np.float32)
        prompt = tasks[int(table["task_index"][local_row].as_py())]

        observation = {
            "observation/image": image,
            "observation/wrist_image": wrist_image,
            "observation/state": state,
            "prompt": prompt,
        }
        samples.append((f"ep_{ep_id:06d}/frame_{gidx}", observation))

    return samples, global_indices, source_hashes


class Observer:
    def __init__(self):
        self.maxima = {}
        self.counts = Counter()
        self.attention_names = {}

    def record(self, key, tensor):
        peak = tensor.detach().abs().amax().float()
        prior = self.maxima.get(key)
        self.maxima[key] = peak if prior is None else torch.maximum(prior, peak)
        self.counts[key] += 1

    def observe_input(self, stack, linear, key):
        def hook(module, args):
            self.record(key, args[0])
        stack.callback(linear.register_forward_pre_hook(hook).remove)

    def install(self, stack, model):
        backbone = model.paligemma_with_expert
        vision = backbone.paligemma.model.vision_tower.vision_model
        for index, layer in enumerate(vision.encoder.layers):
            name = f"encode.layers.{index}"
            self.observe_input(stack, layer.self_attn.q_proj, name + ".self_attn.qkv_proj")
            self.observe_input(stack, layer.self_attn.out_proj, name + ".self_attn.out_proj")
            self.observe_input(stack, layer.mlp.fc1, name + ".mlp.fc1")
            self.observe_input(stack, layer.mlp.fc2, name + ".mlp.fc2")
        self.observe_input(stack, backbone.paligemma.model.multi_modal_projector.linear,
                           "encode.multi_modal_projector.linear")

        for stage, trunk in (("prefill", backbone.paligemma.language_model),
                             ("denoise", backbone.gemma_expert.model)):
            for index, layer in enumerate(trunk.layers):
                name = f"{stage}.layers.{index}"
                last_kv_only = stage == "prefill" and index == len(trunk.layers) - 1
                attn = layer.self_attn
                self.attention_names[attn] = (stage, index, last_kv_only)
                fused = "kv_proj" if last_kv_only else "qkv_proj"
                self.observe_input(stack, attn.k_proj, name + ".self_attn." + fused)
                if not last_kv_only:
                    self.observe_input(stack, attn.o_proj, name + ".self_attn.o_proj")
                    self.observe_input(stack, layer.mlp.gate_proj, name + ".mlp.gate_up_proj")
                    self.observe_input(stack, layer.mlp.down_proj, name + ".mlp.down_proj")
        self.observe_input(stack, model.action_in_proj, "denoise.action_in_proj")
        self.observe_input(stack, model.action_out_proj, "denoise.action_out_proj")

        eager = modeling_gemma.eager_attention_forward

        def observe_attention(module, query, key, value, attention_mask, **kwargs):
            result = eager(module, query, key, value, attention_mask, **kwargs)
            stage, index, last_kv_only = self.attention_names[module]
            name = f"{stage}.layers.{index}.self_attn"
            expert = f"denoise.layers.{index}.self_attn"
            if stage == "prefill":
                # Prefix cache includes the original padded tokens and the last layer.
                self.record(expert + ".prefix_k", key)
                self.record(expert + ".prefix_v", value)
                if not last_kv_only:
                    self.record(name + ".k", key)
                    self.record(name + ".v", value)
                    self.record(name + ".p", result[1])
            else:
                # Gemma has already concatenated the read-only prefix and current suffix.
                split = key.shape[-2] - query.shape[-2]
                self.record(name + ".suffix_k", key[..., split:, :])
                self.record(name + ".suffix_v", value[..., split:, :])
                # The historical prefix PV quantized only this joint-softmax slice.
                self.record(name + ".p", result[1][..., :split])
                self.record(name + ".p_full", result[1])
            if not last_kv_only:
                self.record(name + ".q", query)
            return result

        stack.enter_context(patch.object(modeling_gemma, "eager_attention_forward", observe_attention))

    def finish(self, cases):
        for key, count in self.counts.items():
            if key.startswith("encode."):
                expected = cases * 3
            elif key.startswith("prefill.") or key.endswith((".prefix_k", ".prefix_v")):
                expected = cases
            else:
                expected = cases * NOISE_SHAPE[0] * STEPS
            if count != expected:
                raise RuntimeError(f"{key} was observed {count} times, expected {expected}")

        maxima = {key: value.cpu().reshape(1) for key, value in self.maxima.items()}
        for i in range(18):
            attn = f"denoise.layers.{i}.self_attn"
            for operand in ("k", "v"):
                maxima[attn + "." + operand] = torch.maximum(
                    maxima[f"{attn}.prefix_{operand}"], maxima[f"{attn}.suffix_{operand}"]
                )
        if len(maxima) != 482 or not all(torch.isfinite(v).all() and (v > 0).all() for v in maxima.values()):
            raise RuntimeError("Incomplete or invalid calibration maxima")
        return {key + ".amax": value for key, value in maxima.items()}


def sample_noises(policy, observation, noises):
    """Run official policy.infer and sample_actions. Share only this observation's prefix."""
    model = policy._model
    backbone = model.paligemma_with_expert
    embed_prefix = model.embed_prefix
    forward = backbone.forward
    encoded = prefilled = None

    def encode_once(*args, **kwargs):
        nonlocal encoded
        if encoded is None:
            encoded = embed_prefix(*args, **kwargs)
        return encoded

    def forward_with_shared_prefix(*args, **kwargs):
        nonlocal prefilled
        if kwargs["inputs_embeds"][1] is not None:
            return forward(*args, **kwargs)
        if prefilled is None:
            prefilled = forward(*args, **kwargs)
        return prefilled

    with patch.object(model, "embed_prefix", encode_once), patch.object(backbone, "forward", forward_with_shared_prefix):
        for noise in noises:
            policy.infer(observation, noise=noise)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Official checkpoint directory")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Local LeRobot dataset directory")
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES, help="Evenly spaced calibration frames")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Source Hugging Face dataset repo ID for provenance")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Source dataset revision for provenance")
    args = parser.parse_args()

    dataset_root = resolve_dataset_root(args.dataset, args.repo_id)
    samples, global_indices, source_hashes = load_lerobot_calibration_frames(dataset_root, args.num_samples)
    num_cases = len(samples)

    noise_path = args.checkpoint / "calibration_noise.safetensors"
    noises = calibration_noises(noise_path)
    checkpoint_sha = file_sha(args.checkpoint / "model.safetensors")
    policy = load_policy(args.checkpoint, backend="baseline", sample_kwargs={"num_steps": STEPS})
    prepare_policy_for_benchmark(policy)

    observer = Observer()
    with ExitStack() as stack:
        observer.install(stack, policy._model)
        for index, (label, obs) in enumerate(samples, 1):
            sample_noises(policy, obs, noises)
            print(f"[{index}/{num_cases}] {label} x {len(noises)} trajectories", flush=True)

    maxima = observer.finish(num_cases)
    output = args.checkpoint / "calibration_amax.safetensors"
    denoise_steps = num_cases * len(noises) * STEPS
    save_artifact(output, maxima, {
        "format": "pi05_calibration_amax_v1",
        "checkpoint_sha256": checkpoint_sha,
        "dataset_repo": args.repo_id,
        "dataset_revision": args.revision,
        "num_samples": str(num_cases),
        "global_indices": json.dumps(global_indices),
        "source_files_sha256": json.dumps(source_hashes, sort_keys=True),
        "noise_file": noise_path.name,
        "noise_payload_sha256": hashlib.sha256(noises.tobytes()).hexdigest(),
        "seed": str(SEED),
        "noise_count": str(len(noises)),
        "euler_steps": str(STEPS),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allow_bf16_reduced_precision_reduction": str(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
        "script_sha256": file_sha(Path(__file__)),
        "model": "official eager baseline, native mixed precision, finite BF16 attention mask",
        "statistic": "global max(abs(actual operand)) over all elements, samples and applicable noise trajectories/steps",
        "attention": "Q/K after RoPE; V projected; P full joint softmax rounded to Q dtype; denoise.p prefix slice, p_full full",
        "joint_kv": f"denoise k/v = max(prefix_k/v of {num_cases} caches, suffix_k/v of {denoise_steps} steps)",
        "diagnostics": "denoise prefix/suffix k/v, p_full and FP32 action_in_proj/action_out_proj",
        "observations_per_key": f"encode={num_cases * 3}, prefill={num_cases}, denoise.prefix_k/v={num_cases}, other observed denoise={denoise_steps}",
    })
    print(f"Saved {len(maxima)} FP32 amax values to {output}", flush=True)


if __name__ == "__main__":
    main()

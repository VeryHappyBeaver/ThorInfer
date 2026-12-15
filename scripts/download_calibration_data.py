"""Download the pinned LeRobot LIBERO calibration subset for ThorInfer FP8 and TensorRT.

Fetches meta/* and only the episode parquet files covering the evenly spaced
calibration frames used by both NVIDIA TensorRT and ThorInfer FP8.

From the repository root:
    uv run --locked --project envs/optimized python scripts/download_calibration_data.py
"""

import argparse
from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = "physical-intelligence/libero"
DEFAULT_REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"
DEFAULT_OUTPUT = Path("dataset/lerobot")
EXPECTED_TOTAL_FRAMES = 273465


def load_metadata(dataset_root: Path) -> tuple[dict, dict[int, dict]]:
    """Read LeRobot info.json and episodes.jsonl without importing lerobot/datasets."""
    info = json.loads((dataset_root / "meta/info.json").read_text(encoding="utf-8"))
    episodes: dict[int, dict] = {}
    with (dataset_root / "meta/episodes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            entry = json.loads(line)
            episodes[int(entry["episode_index"])] = entry
    return info, episodes


def select_calibration_frames(
    info: dict,
    episodes: dict[int, dict],
    num_samples: int,
) -> tuple[list[int], list[int], list[str]]:
    """Match NVIDIA's official global frame selection and map to episode parquet paths."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    total_frames = int(info["total_frames"])
    step_size = max(total_frames // num_samples, 1)
    global_indices = list(range(0, min(total_frames, num_samples * step_size), step_size))

    episode_ids = sorted(episodes)
    episode_ends = list(accumulate(int(episodes[i]["length"]) for i in episode_ids))
    if not episode_ends or episode_ends[-1] != total_frames:
        raise RuntimeError(
            f"Metadata total_frames ({total_frames}) does not match episode length sum ({episode_ends[-1] if episode_ends else 0})"
        )

    selected_positions = sorted({bisect_right(episode_ends, index) for index in global_indices})
    selected_episodes = [episode_ids[pos] for pos in selected_positions]

    chunks_size = int(info["chunks_size"])
    data_path_template = info["data_path"]
    files = [
        data_path_template.format(episode_chunk=ep_id // chunks_size, episode_index=ep_id)
        for ep_id in selected_episodes
    ]
    return global_indices, selected_episodes, files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repo ID")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned dataset Git revision")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="HF_LEROBOT_HOME root directory (dataset lands under <output>/<repo-id>)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=32,
        help="Number of evenly spaced calibration frames to cover (default: 32)",
    )
    args = parser.parse_args()

    dataset_root = args.output / args.repo_id
    dataset_root.mkdir(parents=True, exist_ok=True)
    source = dict(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(dataset_root),
    )

    print(f"Downloading metadata for {args.repo_id}@{args.revision} into {dataset_root}...", flush=True)
    snapshot_download(**source, allow_patterns=["meta/*"])

    info, episodes = load_metadata(dataset_root)
    total_frames = int(info["total_frames"])
    if args.repo_id == DEFAULT_REPO_ID and args.revision == DEFAULT_REVISION and total_frames != EXPECTED_TOTAL_FRAMES:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL_FRAMES} total_frames, got {total_frames}")

    global_indices, selected_episodes, files = select_calibration_frames(info, episodes, args.num_samples)
    print(
        f"Downloading {len(files)} episode parquet files covering {len(global_indices)} calibration frames...",
        flush=True,
    )
    snapshot_download(**source, allow_patterns=files)

    missing = [rel for rel in files if not (dataset_root / rel).is_file()]
    if missing:
        raise RuntimeError(f"Missing downloaded files: {missing}")

    total_bytes = sum((dataset_root / rel).stat().st_size for rel in files)
    print(
        f"Ready: {len(files)} episodes ({total_bytes / (1024 ** 2):.1f} MiB) for {len(global_indices)} frames in {dataset_root}",
        flush=True,
    )
    print(f"Episodes: {selected_episodes}", flush=True)
    print(f"Global frame indices: {global_indices}", flush=True)


if __name__ == "__main__":
    main()

"""Download pre-packed ThorInfer pi0.5 LIBERO weights and test fixtures from Hugging Face.

Eliminates Google Cloud Storage downloads, JAX->PyTorch conversion, and 32-frame
calibration for fast onboarding on Jetson AGX Thor. Honors HF_ENDPOINT mirrors
(e.g. HF_ENDPOINT=https://hf-mirror.com) and HF_TOKEN (for private pre-release repos).

From the repository root:
    # NVFP4 pack (~2.60 GiB): pre-packed SM110 FP8+NVFP4 stage weights + config + norm_stats + tokenizer
    uv run --locked --project envs/optimized python scripts/download_weights.py --pack nvfp4

    # Fast FP8 pack (~3.42 GiB, v1.0 compatible): pre-packed SM110 FP8 stage weights + tokenizer
    uv run --locked --project envs/optimized python scripts/download_weights.py --pack fast

    # All packed pack (~4.63 GiB): both FP8 and FP8+NVFP4 pre-packed stage weights + tokenizer
    uv run --locked --project envs/optimized python scripts/download_weights.py --pack all

    # Full pack (~11.41 GiB): also includes PyTorch BF16 model.safetensors + task_00 stage-test fixtures
    uv run --locked --project envs/optimized python scripts/download_weights.py --pack full

    # Fixtures only (~42 MiB): task_00 images_{2,3}/{model,stages}.pt for optimized/*/test.py
    uv run --locked --project envs/optimized python scripts/download_weights.py --pack fixtures
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time

from huggingface_hub import hf_hub_download, snapshot_download

DEFAULT_REPO_ID = "VeryHappyBeaver/ThorInfer-pi05-libero"
DEFAULT_CHECKPOINTS = Path("checkpoints")
DEFAULT_DATASET = Path("dataset/pi05_libero")

COMMON_PATTERNS = [
    "pi05_libero_pytorch/config.json",
    "pi05_libero_pytorch/assets/physical-intelligence/libero/norm_stats.json",
    "pi05_libero_pytorch/calibration_amax.safetensors",
    "pi05_libero_pytorch/calibration_noise.safetensors",
    "pi05_libero_pytorch/encode_opt.safetensors",
]
FP8_EXTRA_PATTERNS = [
    "pi05_libero_pytorch/prefill_opt.safetensors",
    "pi05_libero_pytorch/denoise_opt.safetensors",
]
NVFP4_EXTRA_PATTERNS = [
    "pi05_libero_pytorch/prefill_nvfp4_opt.safetensors",
    "pi05_libero_pytorch/denoise_nvfp4_opt.safetensors",
]
TOKENIZER_HF_REL = "tokenizer/paligemma_tokenizer.model"

FAST_PATTERNS = [*COMMON_PATTERNS, *FP8_EXTRA_PATTERNS, TOKENIZER_HF_REL]
NVFP4_PATTERNS = [*COMMON_PATTERNS, *NVFP4_EXTRA_PATTERNS, TOKENIZER_HF_REL]
ALL_PACKED_PATTERNS = [*COMMON_PATTERNS, *FP8_EXTRA_PATTERNS, *NVFP4_EXTRA_PATTERNS, TOKENIZER_HF_REL]
FULL_EXTRA_PATTERNS = [
    "pi05_libero_pytorch/model.safetensors",
]
FIXTURES_HF_PREFIX = "fixtures/"
FIXTURE_PATTERNS = [
    "fixtures/libero_spatial/task_00/images_3/model.pt",
    "fixtures/libero_spatial/task_00/images_3/stages.pt",
    "fixtures/libero_spatial/task_00/images_2/model.pt",
    "fixtures/libero_spatial/task_00/images_2/stages.pt",
]


def default_tokenizer_dest() -> Path:
    cache_dir = Path(os.getenv("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser().resolve()
    return cache_dir / "big_vision/paligemma_tokenizer.model"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not path.is_file():
        return mapping
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            mapping[parts[1].strip()] = parts[0].strip()
    return mapping


def fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GiB"
    return f"{num_bytes / (1024 ** 2):.1f} MiB"


def _reset_hf_http_sessions() -> None:
    try:
        from huggingface_hub.utils._http import reset_sessions

        reset_sessions()
    except Exception:
        pass


def _retry_hf_call(fn, *, attempts: int = 3, base_delay: float = 1.0):
    """Retry transient HF Hub connection drops (e.g. stale keep-alive sockets after large downloads)."""
    from huggingface_hub.errors import (
        DisabledRepoError,
        EntryNotFoundError,
        GatedRepoError,
        HFValidationError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    fatal = (
        DisabledRepoError,
        EntryNotFoundError,
        GatedRepoError,
        HFValidationError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except fatal:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts:
                raise
            delay = base_delay * attempt
            print(
                f"[warn] Transient Hugging Face request error ({exc.__class__.__name__}); "
                f"resetting HTTP session and retrying ({attempt}/{attempts - 1}) in {delay:.0f}s...",
                flush=True,
            )
            _reset_hf_http_sessions()
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _fetch_hf_sha256sums(repo_id: str, revision: str | None, token: str | None) -> dict[str, str]:
    with tempfile.TemporaryDirectory(prefix=".hf_meta_") as meta_str:
        meta_dir = Path(meta_str)
        _retry_hf_call(
            lambda: hf_hub_download(
                repo_id=repo_id,
                filename="SHA256SUMS",
                repo_type="model",
                revision=revision,
                local_dir=str(meta_dir),
                token=token,
            )
        )
        return parse_sha256sums(meta_dir / "SHA256SUMS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face model repo ID")
    parser.add_argument("--revision", default=None, help="Optional Git revision / tag on Hugging Face")
    parser.add_argument(
        "--pack",
        choices=("fast", "nvfp4", "all", "full", "fixtures"),
        default="fast",
        help=(
            "Download preset: 'fast' (3.42 GiB FP8 + tokenizer), "
            "'nvfp4' (2.60 GiB FP8+NVFP4 + tokenizer), "
            "'all' (4.63 GiB FP8 + NVFP4 + tokenizer), "
            "'full' (11.41 GiB incl. BF16 model.safetensors + task_00 fixtures), "
            "or 'fixtures' (42 MiB task_00 stage-test fixtures only)"
        ),
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=DEFAULT_CHECKPOINTS,
        help="Destination checkpoints root directory (default: checkpoints)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Destination LIBERO offline dataset directory for stage-test fixtures (default: dataset/pi05_libero)",
    )
    parser.add_argument(
        "--tokenizer-dest",
        type=Path,
        default=default_tokenizer_dest(),
        help="Destination for paligemma_tokenizer.model (default: $OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model)",
    )
    parser.add_argument("--token", default=None, help="Optional HF token (defaults to HF_TOKEN or cached login)")
    parser.add_argument("--skip-verify", action="store_true", help="Skip SHA-256 verification after download")
    args = parser.parse_args()

    ckpt_dir = args.checkpoints.resolve()
    dataset_dir = args.dataset.resolve()
    if args.pack == "fast":
        ckpt_patterns = list(FAST_PATTERNS)
        fixture_patterns: list[str] = []
    elif args.pack == "nvfp4":
        ckpt_patterns = list(NVFP4_PATTERNS)
        fixture_patterns = []
    elif args.pack == "all":
        ckpt_patterns = list(ALL_PACKED_PATTERNS)
        fixture_patterns = []
    elif args.pack == "full":
        ckpt_patterns = list(ALL_PACKED_PATTERNS) + list(FULL_EXTRA_PATTERNS)
        fixture_patterns = list(FIXTURE_PATTERNS)
    else:
        ckpt_patterns = []
        fixture_patterns = list(FIXTURE_PATTERNS)

    token = args.token or os.getenv("HF_TOKEN")
    print(
        f"Downloading pack='{args.pack}' from {args.repo_id}"
        + (f"@{args.revision}" if args.revision else "")
        + "...",
        flush=True,
    )
    if os.getenv("HF_ENDPOINT"):
        print(f"Using HF_ENDPOINT={os.getenv('HF_ENDPOINT')}", flush=True)

    # Prefetch HF SHA256SUMS before large downloads so verification needs no post-download HTTP round-trip
    # (avoids stale keep-alive RemoteDisconnected after multi-minute downloads).
    hf_sha256sums: dict[str, str] = {}
    if not args.skip_verify:
        hf_sha256sums = _fetch_hf_sha256sums(args.repo_id, args.revision, token)

    verified_targets: list[tuple[str, Path]] = []

    if ckpt_patterns:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        _retry_hf_call(
            lambda: snapshot_download(
                repo_id=args.repo_id,
                repo_type="model",
                revision=args.revision,
                local_dir=str(ckpt_dir),
                allow_patterns=ckpt_patterns,
                token=token,
            )
        )
        for rel in ckpt_patterns:
            verified_targets.append((rel, ckpt_dir / rel))

        # Install tokenizer directly into OpenPI cache so PaligemmaTokenizer never needs GCS access
        if TOKENIZER_HF_REL in ckpt_patterns:
            tok_src = ckpt_dir / TOKENIZER_HF_REL
            tok_dst = args.tokenizer_dest.expanduser().resolve()
            if not tok_src.is_file():
                raise RuntimeError(f"Missing downloaded tokenizer at {tok_src}")
            tok_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tok_src, tok_dst)
            print(f"[ok] Installed PaliGemma tokenizer -> {tok_dst}", flush=True)

    if fixture_patterns:
        if ckpt_patterns:
            _reset_hf_http_sessions()
        dataset_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".hf_fixtures_", dir=dataset_dir) as tmp_str:
            tmp_dir = Path(tmp_str)
            _retry_hf_call(
                lambda: snapshot_download(
                    repo_id=args.repo_id,
                    repo_type="model",
                    revision=args.revision,
                    local_dir=str(tmp_dir),
                    allow_patterns=fixture_patterns,
                    token=token,
                )
            )
            for rel in fixture_patterns:
                src = tmp_dir / rel
                if not src.is_file():
                    raise RuntimeError(f"Missing downloaded fixture at {src}")
                dst = dataset_dir / rel[len(FIXTURES_HF_PREFIX):]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                verified_targets.append((rel, dst))
        print(f"[ok] Installed {len(fixture_patterns)} stage-test fixtures -> {dataset_dir}", flush=True)

    if args.skip_verify:
        print("[warn] Skipped SHA-256 verification (--skip-verify).", flush=True)
        return

    # Prefer repo's local checkpoints/SHA256SUMS for checkpoint verification, plus HF SHA256SUMS for tokenizer/fixtures
    expected_map = parse_sha256sums(ckpt_dir / "SHA256SUMS")
    for k, v in hf_sha256sums.items():
        expected_map.setdefault(k, v)

    print("Verifying SHA-256 digests...", flush=True)
    for rel, target in verified_targets:
        if not target.is_file():
            raise RuntimeError(f"Missing expected file after download: {target}")
        actual = sha256_file(target)
        expected = expected_map.get(rel)
        if not expected:
            raise RuntimeError(f"No reference SHA-256 found for {rel}")
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: actual={actual}, expected={expected}")
        print(f"  OK  {rel}", flush=True)

    if TOKENIZER_HF_REL in ckpt_patterns:
        tok_dst = args.tokenizer_dest.expanduser().resolve()
        tok_actual = sha256_file(tok_dst)
        tok_expected = expected_map.get(TOKENIZER_HF_REL)
        if tok_expected and tok_actual != tok_expected:
            raise RuntimeError(f"SHA-256 mismatch for installed tokenizer {tok_dst}")
        print(f"  OK  {tok_dst} (OpenPI cache)", flush=True)

    total_bytes = sum(target.stat().st_size for _, target in verified_targets)
    print(f"\nReady! Verified {len(verified_targets)} files ({fmt_size(total_bytes)}).", flush=True)


if __name__ == "__main__":
    main()

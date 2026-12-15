# NVIDIA pi0.5 FP8 native environment

Independent uv project for NVIDIA's pi0.5 FP8 export and TensorRT runtime. Commands below run from the repository root. It does not share a virtual environment or lockfile with baseline, optimized, or LIBERO.

## Install

```bash
export PATH="$HOME/.local/bin:$PATH"
git submodule update --init third_party/openpi third_party/nvidia_pi05
uv sync --locked --project envs/nvidia
uv run --locked --project envs/nvidia python scripts/patch_env.py
uv sync --locked --check --project envs/nvidia
```

Python is pinned to 3.12.14. `link-mode = "copy"` keeps environment patches out of uv's shared package cache. Re-run `patch_env.py` after updating the NVIDIA submodule or compatibility patch, reinstalling Transformers or recreating the environment.

| Component | Version / source |
| --- | --- |
| PyTorch / torchvision | 2.9.1+cu130 / 0.24.1, official PyTorch index |
| TensorRT | 10.16.1.11, CUDA 13 bindings and NVIDIA library wheel |
| ModelOpt | 0.43.0 with ONNX dependencies |
| ONNX / onnxscript / onnx-ir | 1.19.1 / 0.5.3 / 0.1.10 |
| JAX | 0.5.3, CPU only; use `JAX_PLATFORMS=cpu` |
| ml-dtypes / NumPy | 0.5.3 / 1.26.4 |
| datasets | 3.6.0; pinned LeRobot requires list-valued columns |
| Transformers | 4.53.2 plus OpenPI replacements and NVIDIA Gemma export fixes |
| OpenPI / LeRobot | Existing pinned OpenPI submodule / existing pinned LeRobot commit |
| NVIDIA deployment scripts | Git submodule `third_party/nvidia_pi05`; environment copy installed by `patch_env.py` |

TensorRT and ModelOpt follow the versions shipped in the tutorial's [NGC PyTorch 26.05 container](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-05.html). PyTorch uses ThorInfer's existing CUDA 13 wheel; the pinned native versions are listed above.

Only TensorRT libraries use the explicit NVIDIA index; other packages do not resolve from that index. `tensorrt-cu13-libs` is a direct dependency so uv downloads the real, hash-locked ARM64 wheel instead of invoking PyPI's wheel-stub downloader. All transitive versions are in `uv.lock`. The lock was resolved from ThorInfer's existing baseline lock, retaining common dependency versions except the required ml-dtypes upgrade. PyArrow is constrained below 26 because its 26.0.0 wheel requires NumPy 2 at import time; this environment uses baseline's PyArrow 25.0.1 with NumPy 1.26.4. `datasets<4` resolves to 3.6.0: the pinned LeRobot passes dataset columns directly to `torch.stack`, while newer datasets returns a `Column` object. The compatible lock also selects its required fsspec/gcsfs, dill and multiprocess versions.

## Source and patches

NVIDIA's [jetson-ai-lab](https://github.com/NVIDIA-AI-IOT/jetson-ai-lab) is a Git submodule pinned to `99d4634d3d1e8b8fb8e23b6c7a507acbcd687461`. The deployment source is under `public/code-samples/openpi_on_thor/`. The parent repository records the URL in `.gitmodules` and the revision in its gitlink; updates use the normal submodule workflow.

Only this tutorial directory is needed. To limit the local checkout after initialization:

```bash
git -C third_party/nvidia_pi05 sparse-checkout set public/code-samples/openpi_on_thor
```

`patch_env.py` copies the deployment Python files into the NVIDIA environment's `site-packages/deployment_scripts`, then applies [nvidia_pi05.patch](nvidia_pi05.patch). It also installs the five OpenPI Transformers replacements, selecting the tutorial's Gemma file only in this environment. Both source submodules remain unchanged; strict checkpoint loading stays enabled. The patch preserves the existing LeRobot imports, official calibration frame selection, episode subset loading and checks for failed or non-finite calibration.

The deployment package is importable without `PYTHONPATH` after patching. Run its CLI as a module:

```bash
JAX_PLATFORMS=cpu uv run --locked --project envs/nvidia \
  python -m deployment_scripts.pytorch_to_onnx --help
JAX_PLATFORMS=cpu uv run --locked --project envs/nvidia \
  python -m deployment_scripts.pi05_inference --help
```

The tutorial's `download.sh` copies source overlays into OpenPI, including changing checkpoint loading to `strict=False`; use the installation steps above instead. Its Dockerfile and dependency manifest remain upstream references. The tutorial pins OpenPI revision `15a9616a00943ada6c20a0f158e3adb39df2ccac`; ThorInfer retains its own OpenPI submodule revision. The upstream repository license and per-file notices remain in the submodule and copied source.

OpenPI's original package metadata still requires torch 2.7.1, gym-aloha, and opencv-python. Like the baseline environment, this project explicitly overrides torch and omits ALOHA/GUI OpenCV in favor of opencv-python-headless; `uv pip check` reports those known metadata differences. Unexpected additional differences must be investigated.

## TensorRT build tooling

[TensorRT pip wheels](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html) provide the full Python Builder/ONNX Parser and runtime, but not `trtexec`. The upstream shell builder retains its original `/usr/src/tensorrt/bin/trtexec` path. Use `envs/nvidia/build_engine.py` for the native batch-one build. It uses a strongly typed network, static language length 208, detailed profiling, an 8 GiB workspace limit, and saves a timing cache. The upstream shell script remains a reference. See [runtime commands and rebuild notes](../../docs/usage.md#nvidia-tensorrt-fp8).

## Runtime options

CUDA Graph, tokenizer caching and fast inference are enabled by default. Set these environment variables before starting the inference process to disable individual optimizations for debugging:

| Variable | Effect |
| --- | --- |
| `TRT_TORCH_CUDA_GRAPH=0` | Use eager TensorRT enqueue instead of CUDA Graph replay |
| `OPENPI_TOKENIZE_CACHE=0` | Disable tokenizer caching |
| `OPENPI_FAST_INFER=0` | Use the original OpenPI `Policy.infer()` path |

## Scope

This environment supports FP8 calibration/export, native engine building and TensorRT inference. Required artifacts and calibration provenance are documented in [docs/weights.md](../../docs/weights.md); commands are in [docs/usage.md](../../docs/usage.md#nvidia-tensorrt-fp8). The upstream source includes optional NVFP4 code, which is not enabled or validated here.

## Validation (Thor / L4T R39.2)

Passed:

- Locked synchronization reports `Would make no changes` after applying patches.
- Official ONNX exporter and inference CLI `--help` both succeed.
- ModelOpt quantization, ONNX tooling, NVIDIA TensorRT wrapper and `pi05_libero` configuration import successfully.
- PyTorch BF16 matrix multiplication executes correctly on NVIDIA Thor (SM110); JAX CPU arithmetic succeeds.
- TensorRT plugins, CUDA Builder and ONNX Parser initialize successfully.
- The pinned submodule files match the original NVIDIA snapshot; applying the compatibility patch reproduces the existing deployment Python files byte for byte.
- Baseline and optimized environments retain their original Gemma files; only NVIDIA uses the export-patched version.
- `uv pip check` reports only the three explicitly documented OpenPI metadata differences.

A short repeatable GPU/Builder check, after installation:

```bash
JAX_PLATFORMS=cpu uv run --locked --project envs/nvidia python - <<'PYTHON'
import torch
import tensorrt as trt
from deployment_scripts import pytorch_to_onnx, trt_model_forward
from transformers.models.siglip import check
assert check.check_whether_transformers_replace_is_installed_correctly()
x = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
assert torch.equal(x @ x, torch.full_like(x, 32))
logger = trt.Logger(trt.Logger.WARNING)
assert trt.init_libnvinfer_plugins(logger, "")
with trt.Builder(logger) as builder:
    assert builder is not None
print("PASS", torch.__version__, trt.__version__, torch.cuda.get_device_name())
PYTHON
```

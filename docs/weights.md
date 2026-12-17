# π0.5 LIBERO 权重与校验说明

本页说明 `checkpoints/` 的目录布局、Hugging Face 预打包权重包、官方上游来源、严格加载检查以及 NVIDIA TensorRT FP8 Engine 规格。端到端上手流程见 [Quick Start](quick_start.md)。

## 目录与文件布局

所有模型权重由 Git 忽略，仓库仅跟踪统一校验清单 [checkpoints/SHA256SUMS](../checkpoints/SHA256SUMS)。

| 路径 | 内容 | 所需路径 |
| --- | --- | --- |
| `checkpoints/SHA256SUMS` | 官方 JAX、PyTorch BF16、校准文件、FP8 / NVFP4 阶段权重与 TensorRT engine 的逐文件 SHA-256 清单（共 27 项） | 全路径（Git 跟踪） |
| `checkpoints/pi05_libero_pytorch/{encode,prefill,denoise}_opt.safetensors` | 三阶段离线打包 FP8 权重（共 `3.42 GiB`，含 `config.json`、`assets/.../norm_stats.json` 与校准文件） | 路径 A（`--pack fast/all`）与路径 B |
| `checkpoints/pi05_libero_pytorch/{prefill,denoise}_nvfp4_opt.safetensors` | `prefill` / `denoise` 离线打包 NVFP4 权重（`1.22 GiB`；配合 `encode_opt.safetensors` 与共享文件共 `2.60 GiB`，供 `PRECISION=nvfp4` 使用） | 路径 A（`--pack nvfp4/all`）与路径 B |
| `checkpoints/pi05_libero_pytorch/model.safetensors` | 官方转换后的 PyTorch BF16 权重（`6.74 GiB`） | 路径 B（校准、打包、`test.py`、baseline / TRT 对照） |
| `checkpoints/pi05_libero/` | 官方 JAX `params/` 与归一化 `assets/`（`11.58 GiB`，16 个文件） | 仅路径 B 从零转换需要 |
| `checkpoints/nvidia_pi05_libero_fp8/engine/model_fp8_b1.engine` | Thor SM110 上通过闭环验收的 NVIDIA TensorRT FP8 engine（`3.43 GiB`） | 仅 NVIDIA TensorRT 对照需要 |

## Hugging Face 预打包权重包

预打包权重托管在 [`VeryHappyBeaver/ThorInfer-pi05-libero`](https://huggingface.co/VeryHappyBeaver/ThorInfer-pi05-libero)，通过 [`scripts/download_weights.py`](../scripts/download_weights.py) 一键拉取并自动完成 SHA-256 校验与 `paligemma_tokenizer.model` 缓存安装（无需访问 Google Cloud Storage；国内网络可设置 `HF_ENDPOINT=https://hf-mirror.com`）：

| 预设（`--pack`） | 下载体积 | 包含文件 | 适用场景 |
| --- | ---: | --- | --- |
| `nvfp4` | `2.60 GiB` | `encode_opt.safetensors`、`{prefill,denoise}_nvfp4_opt.safetensors`、`config.json`、`norm_stats.json`、`calibration_{amax,noise}.safetensors`、`paligemma_tokenizer.model` | 快速体验 FP8+NVFP4（`PRECISION=nvfp4`，下载体积最小、延迟最低） |
| `fast`（默认） | `3.42 GiB` | `encode/prefill/denoise_opt.safetensors`、`config.json`、`norm_stats.json`、`calibration_{amax,noise}.safetensors`、`paligemma_tokenizer.model` | 快速体验全三阶段 FP8（`PRECISION=fp8`，与 v1.0 完全兼容） |
| `all` | `4.63 GiB` | 全部 5 份 FP8 + NVFP4 离线打包权重 + 共享配置/校准/tokenizer | 同机无缝切换对比 `PRECISION=fp8` 与 `PRECISION=nvfp4` |
| `full` | `11.41 GiB` | `all` 全部文件 + `model.safetensors`（BF16）+ `task_00/images_{3,2}/{model,stages}.pt` | 单阶段 `optimized/*/test.py`、PyTorch reference/baseline 对照、重建 TensorRT engine |
| `fixtures` | `42 MiB` | `task_00/images_{3,2}/{model,stages}.pt`（自动安装至 `dataset/pi05_libero/`） | 已有本地 BF16 权重、单独补齐 `optimized/*/test.py` 阶段回归样本 |

```bash
# 下载 nvfp4 最小包（2.60 GiB，供 PRECISION=nvfp4 快速体验）
uv run --locked --project envs/optimized python scripts/download_weights.py --pack nvfp4

# 或下载 fast FP8 包（3.42 GiB，默认，与 v1.0 兼容）
uv run --locked --project envs/optimized python scripts/download_weights.py --pack fast

# 或下载 all 全量打包权重（4.63 GiB，同时含 FP8 与 NVFP4）
uv run --locked --project envs/optimized python scripts/download_weights.py --pack all

# 或下载 full 完整包（11.41 GiB，含 6.74 GiB BF16 model.safetensors 与 42 MiB task_00 阶段回归样本）
uv run --locked --project envs/optimized python scripts/download_weights.py --pack full

# 或仅下载 task_00 阶段回归样本（42 MiB）
uv run --locked --project envs/optimized python scripts/download_weights.py --pack fixtures
```

## 校验清单与摘要更新

在仓库根目录核验本地权重与清单一致性：

```bash
# 核验全部 27 项（含官方 JAX、BF16、FP8/NVFP4 阶段权重与 TensorRT engine）
(cd checkpoints && sha256sum -c SHA256SUMS)

# 仅核验 optimized FP8 所需的 7 项核心文件（对应 --pack fast）
(cd checkpoints && awk '$2 ~ /^pi05_libero_pytorch\/(config\.json|assets\/|calibration_|(encode|prefill|denoise)_opt\.safetensors)/' SHA256SUMS | sha256sum -c -)

# 仅核验 optimized FP8+NVFP4 所需的 7 项核心文件（对应 --pack nvfp4）
(cd checkpoints && awk '$2 ~ /^pi05_libero_pytorch\/(config\.json|assets\/|calibration_|encode_opt\.safetensors|(prefill|denoise)_nvfp4_opt\.safetensors)/' SHA256SUMS | sha256sum -c -)

# 仅核验全部 9 项离线打包文件（对应 --pack all）
(cd checkpoints && awk '$2 ~ /^pi05_libero_pytorch\/(config\.json|assets\/|calibration_|.*_opt\.safetensors)/' SHA256SUMS | sha256sum -c -)
```

> **关于跨环境从零重建**：`optimized/utils/ckpt_trans.py` 在打包阶段权重前会按 `checkpoints/SHA256SUMS` 校验 `model.safetensors` 与 `calibration_amax.safetensors`。在项目锁定环境及 `seed=7` 下会直接匹配清单；若你在不同软件/驱动环境中从零重建导致本地 BF16 或校准文件摘要变化，请先通过样本回归与闭环验证，再更新工作树 `checkpoints/SHA256SUMS` 中对应条目后重新运行 `ckpt_trans`。

## 官方 JAX 权重并行下载与严格加载

官方来源为 `gs://openpi-assets/checkpoints/pi05_libero`（见 [OpenPI 权重列表](https://github.com/Physical-Intelligence/openpi#model-checkpoints)）。除了 [Quick Start B.2](quick_start.md#b2-下载官方-jax-权重并转换为-bf16) 中的 `curl` 串行校验下载外，也可使用内置 Google Cloud Storage 客户端匿名并行下载并校验 CRC32C（目标目录须不存在）：

```bash
uv run --locked python - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from google.cloud import storage

client = storage.Client.create_anonymous_client()
prefix = "checkpoints/pi05_libero/"
blobs = [blob for blob in client.list_blobs("openpi-assets", prefix=prefix) if not blob.name.endswith("/")]
if not blobs:
    raise RuntimeError("The official checkpoint contains no files.")
destination = Path("checkpoints/pi05_libero")
destination.mkdir(parents=True, exist_ok=False)
print(f"Downloading {len(blobs)} official objects ({sum(blob.size for blob in blobs):,} bytes)", flush=True)


def download(blob):
    relative = Path(blob.name).relative_to(prefix)
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(
        target, checksum="crc32c", if_generation_match=blob.generation, timeout=120,
    )
    if target.stat().st_size != blob.size:
        raise RuntimeError(f"Size mismatch: {relative}")
    print(f"Downloaded and verified: {relative} ({blob.size:,} bytes)", flush=True)


with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(download, blobs))
print("Official checkpoint download complete.", flush=True)
PY
```

完成 BF16 转换后，可用官方严格加载入口（`strict=True`）核对结构兼容与归一化资产一致（支持 `CKPT` 环境变量指定待检目录）：

```bash
JAX_PLATFORMS=cpu uv run --locked python - <<'PY'
import os
from dataclasses import replace
from pathlib import Path

from openpi.training import checkpoints, config

root = Path.cwd()
source = root / "checkpoints/pi05_libero"
converted = Path(os.environ.get("CKPT", root / "checkpoints/pi05_libero_pytorch"))
train_config = config.get_config("pi05_libero")
train_config = replace(train_config, model=replace(train_config.model, pytorch_compile_mode=None))
model = train_config.model.load_pytorch(train_config, str(converted / "model.safetensors"))
print("Official PyTorch loader: strict load PASS", flush=True)
print(f"Model config: pi05={model.pi05}, action_dim={model.config.action_dim}, action_horizon={model.config.action_horizon}")
asset = Path("assets/physical-intelligence/libero/norm_stats.json")
assert (source / asset).read_bytes() == (converted / asset).read_bytes()
stats = checkpoints.load_norm_stats(converted / "assets", "physical-intelligence/libero")
assert {"state", "actions"}.issubset(stats)
print("Normalization assets: identical and loadable PASS")
PY
```

## NVIDIA TensorRT FP8 Engine

Engine 路径：`checkpoints/nvidia_pi05_libero_fp8/engine/model_fp8_b1.engine`（运行时仍需 `checkpoints/pi05_libero_pytorch/` 的配置、归一化资产与原始权重）。

| 项目 | 配置 |
| --- | --- |
| 运行环境 | Thor SM110，TensorRT 10.16.1.11，`envs/nvidia` |
| 精度 | 官方 FP8 混合精度 Q/DQ；未量化算子保留浮点精度 |
| 固定形状 | `batch=1`、`language=208`、`action_horizon=10`、去噪 `10` 步（固定三图） |
| 校准数据 | `physical-intelligence/libero`（rev `a4336d589d589045d1c56423ffdf3b88a0e19b1f`）等间隔 32 帧，`seed=7`（与 ThorInfer FP8 共用 `dataset/lerobot/`） |
| 文件大小 | `3,682,641,444` 字节 |
| SHA-256 | `9d41de058474772c336b070ed52da597082af42f2110c6ffaeb01982cdb9b423` |

按统一清单单独校验已安装的 engine：

```bash
(cd checkpoints && awk '$2 == "nvidia_pi05_libero_fp8/engine/model_fp8_b1.engine"' SHA256SUMS | sha256sum -c -)
```

推理与从零重建 engine 的完整命令见 [TensorRT 使用与重建说明](usage.md#nvidia-tensorrt-fp8)，部署补丁说明见 [NVIDIA 环境文档](../envs/nvidia/README.md#source-and-patches)。

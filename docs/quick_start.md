# ThorInfer Quick Start

在 NVIDIA Jetson AGX Thor（SM110）上运行 π0.5 LIBERO。根据使用目标，直接选择以下两条路径之一，单页即可从头跑到尾：

- **路径 A（快速体验 · 约 5 分钟）**：直接拉取预打包权重（`--pack nvfp4` 仅 `2.60 GiB`、`--pack fast` FP8 `3.42 GiB`，或 `--pack all` 含双精度 `4.63 GiB`），仅装 1 个 `uv` 环境，快速验证 **FP8 / FP8+NVFP4 双路与三路图像 40 组余弦相似度**与 **MAXN 端到端推理延迟**。
- **路径 B（完整复现 · 从零构建）**：从官方 Google Cloud Storage JAX 权重出发，依次完成 **BF16 转换 → 32 帧校准与 FP8/NVFP4 三阶段打包 → 阶段/余弦/延迟测试 → LIBERO 闭环验证**。

## 两条路径选型对照

| 维度 | 路径 A：快速体验（推荐） | 路径 B：完整复现（从零构建） |
| --- | --- | --- |
| 适用目标 | 验证 FP8 / FP8+NVFP4 双路与三路图像动作余弦相似度、MAXN 端到端与四阶段延迟（可选补装 LIBERO 跑闭环） | 从官方 JAX 权重自行转换、校准、打包 FP8 与 NVFP4 权重，并完整跑通阶段测试、延迟与 LIBERO 闭环 |
| 需初始化子模块 | 仅 `third_party/openpi`（1 个） | `third_party/openpi` + `third_party/libero`（2 个） |
| 需安装 `uv` 环境 | 仅 `envs/optimized`（Python 3.12） | 根目录 `.` + `envs/optimized` + `envs/libero`（3 个） |
| 下载来源与体积 | Hugging Face **`2.60 GiB`**（`--pack nvfp4`）/ **`3.42 GiB`**（`--pack fast`）/ **`4.63 GiB`**（`--pack all`，支持 `HF_ENDPOINT` 镜像，无需 GCS） | GCS 官方 JAX 权重 `~12 GiB` + LeRobot 校准子集 `~735 MiB`（本机共生成约 `11.4 GiB` 权重） |
| 是否需要 BF16 `model.safetensors` | **否**（`packed-only` 直接加载预打包阶段权重） | 是（用于校准、打包、单阶段 `test.py` 与 baseline 对照） |

> **硬件与系统前提**：NVIDIA Jetson AGX Thor（Linux `aarch64`），已验证环境为 Ubuntu 24.04、L4T R39.2、驱动 595.78、`uv 0.12.15`。以下命令默认在**仓库根目录**执行。

---

## 路径 A：快速体验（预打包权重）

仓库已随 Git 分发校验清单 `checkpoints/SHA256SUMS`、40 份 held-out 固定观测（`observation.npz`）与 40 组 BF16 eager 参考动作（`dataset/pi05_libero/baseline_actions.npz`）。使用 `--pack nvfp4` / `--pack fast` / `--pack all` 预打包权重均无需下载 `6.74 GiB` 的 BF16 `model.safetensors`，也无需访问 GCS。

### A.1 克隆仓库并安装 `envs/optimized`

```bash
git clone https://github.com/VeryHappyBeaver/ThorInfer.git
cd ThorInfer
git submodule update --init third_party/openpi

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.12.15/install.sh | sh
uv python install 3.12.14

uv sync --locked --project envs/optimized
uv run --locked --project envs/optimized python scripts/patch_env.py
uv sync --locked --check --project envs/optimized
```

最后一条命令应输出 `Would make no changes`。

### A.2 一键下载预打包权重与 Tokenizer

从 Hugging Face 仓库 [`VeryHappyBeaver/ThorInfer-pi05-libero`](https://huggingface.co/VeryHappyBeaver/ThorInfer-pi05-libero) 拉取预打包阶段权重、配置、归一化资产、校准文件与 `paligemma_tokenizer.model`。脚本会自动将 tokenizer 安装到 `${OPENPI_DATA_HOME:-~/.cache/openpi}/big_vision/paligemma_tokenizer.model` 并完成逐文件 SHA-256 校验：

```bash
# 仅体验 FP8+NVFP4（2.60 GiB，体积最小、延迟最低）
uv run --locked --project envs/optimized python scripts/download_weights.py --pack nvfp4

# 或仅体验全三阶段 FP8（3.42 GiB，默认，与 v1.0 兼容）
# uv run --locked --project envs/optimized python scripts/download_weights.py --pack fast

# 或同时下载 FP8 + NVFP4 全部预打包权重（4.63 GiB，便于同机对比）
# uv run --locked --project envs/optimized python scripts/download_weights.py --pack all

# 国内网络可使用 Hugging Face 镜像加速：
# HF_ENDPOINT=https://hf-mirror.com uv run --locked --project envs/optimized \
#   python scripts/download_weights.py --pack nvfp4
```

`--pack nvfp4` 完成后输出 `Ready! Verified 8 files (2.60 GiB).`（`--pack fast` 为 `8 files (3.42 GiB).`，`--pack all` 为 `10 files (4.63 GiB).`）。

### A.3 单帧推理冒烟（三路图像 / 双路图像）

确认 `packed-only` 模式下三路图像输入（默认 `IMAGE_COUNT=3`）与双路图像输入（`IMAGE_COUNT=2`）均可正常加载并输出有效动作（首次调用含 kernel JIT 编译，约十几秒；若下载 `--pack fast` 则将 `PRECISION=nvfp4` 改为 `PRECISION=fp8` 或省略）：

```bash
OBS=dataset/pi05_libero/libero_spatial/task_00/observation.npz

PRECISION=nvfp4 IMAGE_COUNT=3 uv run --locked --project envs/optimized python scripts/infer.py direct \
  --backend optimized --observation "$OBS"

PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/infer.py direct \
  --backend optimized --observation "$OBS"
```

两项输出均应包含 `Actions: shape=(10, 7)` 与 `finite=True`。

### A.4 双路与三路图像输入 40 组余弦相似度验证

直接复用仓内预存的 40 组 OpenPI PyTorch BF16 eager 参考动作（`dataset/pi05_libero/baseline_actions.npz`，`seed=7`、`num_steps=10`），一键校验全四套件 40 份固定观测的最终动作余弦相似度与最大绝对误差：

```bash
# FP8+NVFP4（三路图像 / 双路图像）
PRECISION=nvfp4 IMAGE_COUNT=3 STAGE_IMPL=opt_implement \
  uv run --locked --project envs/optimized python scripts/eval_cosine.py \
  --backend optimized --reference dataset/pi05_libero/baseline_actions.npz

PRECISION=nvfp4 IMAGE_COUNT=2 STAGE_IMPL=opt_implement \
  uv run --locked --project envs/optimized python scripts/eval_cosine.py \
  --backend optimized --reference dataset/pi05_libero/baseline_actions.npz

# 若已下载 --pack fast 或 --pack all，可同样验证全三阶段 FP8（PRECISION=fp8）
PRECISION=fp8 IMAGE_COUNT=3 STAGE_IMPL=opt_implement \
  uv run --locked --project envs/optimized python scripts/eval_cosine.py \
  --backend optimized --reference dataset/pi05_libero/baseline_actions.npz

PRECISION=fp8 IMAGE_COUNT=2 STAGE_IMPL=opt_implement \
  uv run --locked --project envs/optimized python scripts/eval_cosine.py \
  --backend optimized --reference dataset/pi05_libero/baseline_actions.npz
```

> 提示：在无 `model.safetensors` 的 `--pack nvfp4 / fast / all` 目录下，若省略 `--reference`（默认 `seed=7, num_steps=10`），脚本也会自动回退读取 `dataset/pi05_libero/baseline_actions.npz`。

参考验收值（Jetson AGX Thor）：

| 配置 | 40 组平均 cosine | 最低 cosine | `libero_spatial/task_00` | 平均 / 最差 `max_abs` |
| --- | ---: | ---: | ---: | ---: |
| ThorInfer FP8（三路图像） | `0.999958` | `0.999791` | `0.999969` | `0.014803 / 0.033303` |
| ThorInfer FP8（双路图像） | `0.999957` | `0.999793` | `0.999984` | `0.014458 / 0.033381` |
| ThorInfer FP8+NVFP4（三路图像） | `0.999776` | `0.999281` | `0.999749` | `0.029706 / 0.051376` |
| ThorInfer FP8+NVFP4（双路图像） | `0.999754` | `0.999325` | `0.999820` | `0.031056 / 0.053751` |

### A.5 双路与三路图像输入 MAXN 端到端延迟与四阶段拆解

测量 `policy.infer()` 端到端延迟（`policy_e2e`：内存观测至 CPU NumPy 动作，排除文件 I/O、模型加载与预热，默认启用三阶段融合单图 `FUSED_GRAPH=1`）及模型内部四阶段拆解（`prepare / encode / prefill / denoise`）。建议测试前确认处于出厂 **MAXN** 模式（`nvpmodel -q`，必要时 `sudo nvpmodel -m 0`），串行执行并组间冷却约 20 秒：

```bash
nvpmodel -q

# 1. 端到端 policy_e2e 与五段拆解（FP8+NVFP4；测 FP8 改为 PRECISION=fp8）
PRECISION=nvfp4 IMAGE_COUNT=3 uv run --locked --project envs/optimized python scripts/infer_latency.py --backend optimized
sleep 20
PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/infer_latency.py --backend optimized

# 2. 可选：模型内部总延迟（graph=fused）与四阶段拆解（自动回退分段同步计时）
sleep 20
PRECISION=nvfp4 IMAGE_COUNT=3 uv run --locked --project envs/optimized python -m optimized.model_latency
sleep 20
PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python -m optimized.model_latency
```

参考实测延迟（Jetson AGX Thor 出厂 **MAXN**，`ID 0`：GPC `1.575 GHz` / EMC `4.266 GHz`，算术均值，默认 `FUSED_GRAPH=1`；每次推理均执行完整 10 步去噪、输出 `action_horizon=10`，推理频率按 `replan_steps=1` 单次推理口径折算）：

| 配置 | `policy_e2e`（MAXN） | `model`（MAXN） | 单次推理频率 |
| --- | ---: | ---: | ---: |
| ThorInfer FP8（三路图像） | `32.5 ms` | `31.8 ms` | `30.8 Hz` |
| ThorInfer FP8（双路图像） | `27.9 ms` | `27.4 ms` | `35.9 Hz` |
| ThorInfer FP8+NVFP4（三路图像） | `23.6 ms` | `22.7 ms` | `42.3 Hz` |
| ThorInfer FP8+NVFP4（双路图像） | `19.0 ms` | `18.3 ms` | `52.6 Hz` |

### A.6 按需扩展

- **用 `--pack nvfp4 / fast / all` 直接跑 LIBERO 闭环**（仍无需下载 BF16 权重）：仅补装 `third_party/libero` 与 `envs/libero`（Python 3.11），即可按下方 [B.5 LIBERO 闭环测试](#b5-libero-闭环测试) 运行单局或全量闭环仿真：
  ```bash
  git submodule update --init third_party/libero
  uv python install 3.11.14
  uv sync --locked --project envs/libero
  ```
- **运行单阶段 `optimized/*/test.py` 对比 BF16 reference**：将下载参数改为 `--pack full`（`11.41 GiB`，包含全部 FP8/NVFP4 权重、`model.safetensors` 与 `task_00` 三图/两图阶段回归样本）即可直接运行 B.4 中的单阶段测试。

---

## 路径 B：完整复现（从官方权重到 LIBERO 闭环）

不依赖预打包权重，直接从官方 JAX 权重出发，5 步线性完成**环境配置 → 权重下载与 BF16 转换 → FP8 量化校准与三阶段打包 → 延迟与精度回归 → LIBERO 闭环**。请预留充足磁盘空间（官方 JAX 权重 `~12 GiB`、BF16 权重 `~6.8 GiB`、校准子集 `~735 MiB` 及虚拟环境）。

### B.1 安装完整环境

初始化 OpenPI 与 LIBERO 子模块，并安装三套锁定 `uv` 环境（根目录 baseline、optimized、LIBERO 仿真）：

```bash
git clone https://github.com/VeryHappyBeaver/ThorInfer.git
cd ThorInfer
git submodule update --init third_party/openpi third_party/libero

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.12.15/install.sh | sh
uv python install 3.12.14 3.11.14

(
  set -e
  for project in . envs/optimized envs/libero; do
    uv sync --locked --project "$project"
    if [ "$project" != envs/libero ]; then
      uv run --locked --project "$project" python scripts/patch_env.py
    fi
    uv sync --locked --check --project "$project"
  done
)
```

三套环境均输出 `Would make no changes` 即就绪。

### B.2 下载官方 JAX 权重并转换为 BF16

先按 `checkpoints/SHA256SUMS` 从 Google Cloud Storage 下载并逐文件校验官方 `pi05_libero/` 的 16 个文件（如需多线程并行下载，见 [权重文档](weights.md#官方-jax-权重并行下载与严格加载)）：

```bash
(
  set -e
  cd checkpoints
  while read -r digest file; do
    [[ "$file" == pi05_libero/* ]] || continue
    if [[ -f "$file" ]]; then
      printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
      continue
    fi
    mkdir -p "$(dirname "$file")"
    curl -fLsS --retry 3 -o "$file.part" "https://storage.googleapis.com/openpi-assets/checkpoints/$file"
    printf '%s  %s\n' "$digest" "$file.part" | sha256sum -c -
    mv "$file.part" "$file"
  done < SHA256SUMS
)
```

固定 CPU `seed=7` 将 JAX 权重转换为 BF16 PyTorch 权重、复制归一化资产，并运行一次 baseline 推理（该步同时会自动拉取官方 `PaligemmaTokenizer` 并校验加载畅通）：

```bash
(
  set -e
  JAX_PLATFORMS=cpu uv run --locked python - \
    --checkpoint-dir checkpoints/pi05_libero --config-name pi05_libero \
    --output-path checkpoints/pi05_libero_pytorch --precision bfloat16 <<'PY'
import runpy, torch
torch.manual_seed(7)
runpy.run_path("third_party/openpi/examples/convert_jax_model_to_pytorch.py", run_name="__main__")
PY
  cp -a checkpoints/pi05_libero/assets/. checkpoints/pi05_libero_pytorch/assets/
  uv run --locked python scripts/infer.py direct --backend baseline \
    --checkpoint checkpoints/pi05_libero_pytorch \
    --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz
)
```

输出包含 `Actions: shape=(10, 7)` 与 `finite=True` 即通过。

### B.3 量化校准与三阶段权重生成

下载固定 revision 的 32-episode LeRobot 校准子集（约 `735 MiB`），在三路图像输入模式下采集 482 项激活 `amax` 与固定噪声，再依次打包 FP8（`encode_opt`、`prefill_opt`、`denoise_opt`）与 NVFP4（`prefill_nvfp4_opt`、`denoise_nvfp4_opt`）全部 5 份阶段权重：

```bash
(
  set -e
  uv run --locked --project envs/optimized python scripts/download_calibration_data.py
  IMAGE_COUNT=3 uv run --locked --project envs/optimized python -m optimized.utils.calibrate_activations \
    --checkpoint checkpoints/pi05_libero_pytorch \
    --dataset dataset/lerobot/physical-intelligence/libero
  for stage in encode prefill denoise prefill_nvfp4 denoise_nvfp4; do
    uv run --locked --project envs/optimized python -m optimized.utils.ckpt_trans \
      checkpoints/pi05_libero_pytorch/model.safetensors "$stage"
  done
  (cd checkpoints && awk '$2 ~ /^pi05_libero/' SHA256SUMS | sha256sum -c -)
)
```

> 在相同锁定环境与 `seed=7` 下，转换与校准产物会直接匹配 `checkpoints/SHA256SUMS`（26 项全绿）；若因硬件/驱动差异导致摘要微变而触发 `ckpt_trans` 校验中断，核验方式见 [权重文档 · 校验清单与摘要更新](weights.md#校验清单与摘要更新)。

### B.4 阶段回归、余弦相似度与端到端延迟测试

1. **三阶段单算子测试（三路图像 & 双路图像，FP8 & NVFP4）**：先通过 `download_weights.py --pack fixtures`（`42 MiB`）从 Hugging Face 拉取 `task_00/images_{3,2}/{model,stages}.pt` 回归样本（或按 [使用说明](usage.md#π05-模型阶段数据导出) 运行 `scripts/model_dump.py` 本地导出），再对比 BF16 reference（自动读取当前电源模式 `max_freq` 门控稳频；出厂 MAXN 下为 GPC `1.575 GHz` / EMC `4.266 GHz`）：
   ```bash
   uv run --locked --project envs/optimized python scripts/download_weights.py --pack fixtures
   for img in 3 2; do
     for stage in encode prefill denoise; do
       PRECISION=fp8 IMAGE_COUNT=$img uv run --locked --project envs/optimized python -m "optimized.${stage}.test" \
         --candidate "optimized.${stage}.opt_implement:${stage}" --mode action_cosine
     done
     for stage in prefill denoise; do
       PRECISION=nvfp4 IMAGE_COUNT=$img uv run --locked --project envs/optimized python -m "optimized.${stage}.test" \
         --candidate "optimized.${stage}.opt_implement:${stage}" --mode action_cosine
     done
   done
   ```
2. **40 组余弦相似度验证**（从自己转换的 BF16 权重导出参考动作，再测 FP8 与 FP8+NVFP4 的三路 / 双路图像配置）：
   ```bash
   mkdir -p temp
   uv run --locked python scripts/eval_cosine.py \
     --backend baseline --save-actions temp/baseline_actions.npz

   for prec in fp8 nvfp4; do
     for img in 3 2; do
       PRECISION=$prec IMAGE_COUNT=$img STAGE_IMPL=opt_implement \
         uv run --locked --project envs/optimized python scripts/eval_cosine.py \
         --backend optimized --reference temp/baseline_actions.npz
     done
   done
   ```
3. **端到端与模型内部四阶段延迟测试**（同 [A.5](#a5-双路与三路图像输入-maxn-端到端延迟与四阶段拆解)，组间冷却 20 秒）：
   ```bash
   for prec in fp8 nvfp4; do
     for img in 3 2; do
       PRECISION=$prec IMAGE_COUNT=$img uv run --locked --project envs/optimized python scripts/infer_latency.py --backend optimized
       sleep 20
     done
   done
   for prec in fp8 nvfp4; do
     for img in 3 2; do
       PRECISION=$prec IMAGE_COUNT=$img uv run --locked --project envs/optimized python -m optimized.model_latency
       sleep 20
     done
   done
   ```

### B.5 LIBERO 闭环测试

1. **固定种子单局快速验收（约 25 秒）**：

   终端 1 固定 `torch.manual_seed(7)` 启动 optimized 服务（测双路图像改为 `IMAGE_COUNT=2`，测 NVFP4 加上 `PRECISION=nvfp4`）：
   ```bash
   PRECISION=nvfp4 IMAGE_COUNT=2 STAGE_IMPL=opt_implement uv run --locked --project envs/optimized python - <<'PYTHON'
   from pathlib import Path
   import torch
   from scripts.infer import load_policy
   from openpi.serving.websocket_policy_server import WebsocketPolicyServer

   policy = load_policy(Path("checkpoints/pi05_libero_pytorch"), backend="optimized")
   torch.manual_seed(7)
   WebsocketPolicyServer(
       policy=policy, host="127.0.0.1", port=8000, metadata=policy.metadata,
   ).serve_forever()
   PYTHON
   ```

   终端 2 运行 `libero_spatial/task_00/init_00`（`--seed 7`）：
   ```bash
   uv run --locked --project envs/libero python scripts/libero_benchmark.py \
     --suites libero_spatial --task-ids 0 --num-trials 1 --seed 7 \
     --output-dir "temp/spatial_task0_nvfp4_img2_$(date +%Y%m%d-%H%M%S)"
   ```

   核对输出目录：`summary.json` 应为 `status=complete`、`completed=1`、`successes=1`，`result.json` 中 `success=true`（参考 `model_steps=78`）。完成后在终端 1 按 Ctrl-C 退出。

2. **全量四套件闭环成功率评测（4 套件 × 10 任务 × 50 初始状态，`replan_steps=5`）**：
   ```bash
   # 终端 1：启动标准推理服务（按需切换 PRECISION=fp8|nvfp4 与 IMAGE_COUNT=3|2）
   PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/infer.py serve --backend optimized

   # 终端 2（方式一：默认单进程串行并逐局录制 episode.mp4）
   uv run --locked --project envs/libero python scripts/libero_benchmark.py \
     --output-dir "data/benchmarks/optimized_nvfp4_img2_seed7_$(date +%Y%m%d-%H%M%S)"

   # 终端 2（方式二，推荐：先预热 1 次服务，再 4 进程并发跳过 MP4 编码，约 1 小时内跑完 2,000 局）
   uv run --locked --project envs/libero python scripts/infer.py client \
     --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz
   uv run --locked --project envs/libero python scripts/libero_benchmark.py \
     --workers 4 --no-save-video \
     --output-dir "data/benchmarks/optimized_nvfp4_img2_seed7_$(date +%Y%m%d-%H%M%S)"
   ```

---

## 进阶与参考文档

- **权重清单、HF 权重包与校验说明**（含 `--pack nvfp4/fast/all/full/fixtures` 明细、GCS 并行下载与 TensorRT Engine 校验）：[docs/weights.md](weights.md)
- **激活校准算法与 FP8 / NVFP4 Safetensors 离线格式规范**：[docs/safetensors.md](safetensors.md)
- **四套 `uv` 环境规格与依赖说明**：[docs/environment.md](environment.md)
- **全量脚本参数、固定观测重导与 NVIDIA TensorRT FP8 重建**：[docs/usage.md](usage.md)

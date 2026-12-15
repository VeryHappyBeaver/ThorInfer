<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/assets/brand/logo_lockup_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="showcase/assets/brand/logo_lockup_light.svg">
  <img alt="ThorInfer — 面向 NVIDIA Jetson AGX Thor (SM110) 的实时 π0.5 VLA 推理实现" src="showcase/assets/brand/logo_lockup_light.svg" width="540">
</picture>

<p>
  <a href="https://veryhappybeaver.github.io/ThorInfer/"><b>项目主页</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/VeryHappyBeaver/ThorInfer-pi05-libero"><b>Hugging Face 权重</b></a> &nbsp;·&nbsp;
  <a href="#快速开始"><b>快速开始</b></a> &nbsp;·&nbsp;
  <a href="#性能实测"><b>性能实测</b></a> &nbsp;·&nbsp;
  <a href="README.md"><b>English</b></a>
</p>

</div>

**ThorInfer** 是面向 **NVIDIA Jetson AGX Thor（Blackwell SM110）** 深度定制的 **π0.5**（`pi05_libero`）原生 FP8 实时 VLA 推理实现。

MAXN 模式下，双路图像输入实测 **`27.8 ms（36.0 Hz）`**，三路图像输入 **`32.2 ms（31.1 Hz）`**，较 NVIDIA TensorRT FP8 分别提速 **`1.88× / 1.62×`**，同时保持 **0.99995+ 动作余弦相似度**，LIBERO 四套件闭环成功率与 BF16 基线持平。

`CuTe DSL` · `Triton Gluon` · `tcgen05` · `20-SM 异构双流` · `CUDA Graph + L2/PDL`

<p align="center">
  <a href="https://veryhappybeaver.github.io/ThorInfer/#rollouts">
    <img src="showcase/assets/race/wallclock_race_keyframe_zh.png" alt="Jetson AGX Thor（MAXN）下 30 Hz 与 20 Hz 连续重规划推理速度模拟对比" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://veryhappybeaver.github.io/ThorInfer/#rollouts">
    <img src="showcase/assets/rollouts/libero_strip.png" alt="LIBERO 四套件闭环实录（三路图像 96.43% / 双路图像 96.08%）" width="100%">
  </a>
</p>

---

## 性能实测

以下本地实测数据均在 **NVIDIA Jetson AGX Thor 出厂 MAXN** 下测得（`pi05_libero`，10 步 Euler 去噪，`action_horizon=10`，200 次均值；推理频率 = `1000 / policy_e2e`）。完整原始数据见 [`showcase/benchmarks.json`](showcase/benchmarks.json)。

### 多后端延迟与推理频率（MAXN）

| 推理后端（`pi05_libero`） | `policy_e2e` (MAXN) | `model` (MAXN) | 推理频率 (`e2e`) | 较 NV FP8 TRT (`e2e`) |
| :--- | ---: | ---: | ---: | ---: |
| PyTorch BF16 (`eager`) | 240.0 ms | 236.4 ms | 4.2 Hz | 0.22× |
| PyTorch BF16 (`compile`) | 128.3 ms | 124.3 ms | 7.8 Hz | 0.41× |
| NVIDIA TRT FP8 | 52.1 ms | 51.3 ms | 19.2 Hz | 1.00× |
| TRT FP8+NVFP4* | 48.8 ms | 48.1 ms | 20.5 Hz | 1.07× |
| **ThorInfer FP8（三路图像）** | **32.2 ms** | **31.6 ms** | **31.1 Hz** | **1.62×** |
| **ThorInfer FP8（双路图像）** | **27.8 ms** | **27.2 ms** | **36.0 Hz** | **1.88×** |

<sub>*TRT FP8+NVFP4 引自 <a href="https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/#performance">NVIDIA Jetson AI Lab 官方教程</a>（MAXN）。<b>三路图像</b>（968 tokens）保留 LIBERO 零填充占位计算，与 NVIDIA TRT 输入形态完全对齐；<b>双路图像</b>（712 tokens）跳过零填充占位。</sub>

### 动作保真度与 LIBERO 闭环成功率

动作保真度基于 40 组 LIBERO 留出观测（每套件 10 组，固定噪声，两 FP8 后端共用同源 32 帧校准集）与 PyTorch BF16 逐帧对比；闭环成功率遵循 OpenPI 官方协议（`replan_steps=5`，4 套件 × 10 任务 × 50 初始状态，`seed=7`，每配置独立测 2 轮取均值）。

**40 组留出动作余弦相似度（vs PyTorch BF16）**

| 套件 / 指标 | NV FP8 TRT | ThorInfer 三路 FP8 | ThorInfer 双路 FP8 |
| :--- | ---: | ---: | ---: |
| Spatial | 0.999754 | **0.999971** | **0.999967** |
| Object | 0.999681 | **0.999969** | **0.999969** |
| Goal | 0.999712 | **0.999950** | **0.999944** |
| LIBERO-10 | 0.999712 | **0.999940** | **0.999946** |
| **平均余弦** | **0.999715** | **0.999958** | **0.999957** |
| 最低余弦 (Min) | 0.999372 | 0.999791 | 0.999793 |

**LIBERO 四套件闭环成功率（%）**

| 套件 | OpenPI BF16 | ThorInfer 三路图像 FP8（R1 / R2 / 平均） | ThorInfer 双路图像 FP8（R1 / R2 / 平均） |
| :--- | ---: | ---: | ---: |
| Spatial | 98.8% | 98.2 / 99.4 / **98.80%** | 97.8 / 98.6 / **98.20%** |
| Object | 98.2% | 97.8 / 98.2 / **98.00%** | 98.4 / 99.0 / **98.70%** |
| Goal | 98.0% | 98.0 / 98.4 / **98.20%** | 97.8 / 97.2 / **97.50%** |
| LIBERO-10 | 92.4% | 89.8 / 91.6 / **90.70%** | 88.6 / 91.2 / **89.90%** |
| **平均成功率** | **96.85%** | 95.95 / 96.90 / **96.43%** | 95.65 / 96.50 / **96.08%** |

---

## SM110 核心优化

- **全链路原生 `tcgen05` FP8（`0 寄存器溢出`）**
- **20-SM 异构双流并发（`20/20 SM 满载`）**
- **Denoise 单次 CUDA Graph + 跨算子 L2/PDL（`−11.9% 协同降延`）**

---

## 快速开始

**运行前提：** NVIDIA Jetson AGX Thor（Blackwell SM110）、CUDA 13 与 [`uv`](https://docs.astral.sh/uv/)。快速体验路径（`--pack fast`）仅需 `envs/optimized` 单一环境与 `3.42 GiB` 预打包 FP8 权重（托管于 Hugging Face，支持镜像，无需 GCS 或完整 BF16 权重）。

```bash
# 1. 克隆仓库、初始化 OpenPI 子模块、同步环境并应用 SM110 补丁
git clone https://github.com/VeryHappyBeaver/ThorInfer.git && cd ThorInfer
git submodule update --init third_party/openpi
uv sync --locked --project envs/optimized
uv run --locked --project envs/optimized python scripts/patch_env.py

# 2. 拉取预打包 SM110 FP8 权重（3.42 GiB，自动 SHA-256 校验）
uv run --locked --project envs/optimized python scripts/download_weights.py --pack fast

# 3. 验证 40 组动作余弦与 MAXN 端到端延迟（设 IMAGE_COUNT=2 切换双路图像）
IMAGE_COUNT=3 uv run --locked --project envs/optimized python scripts/eval_cosine.py --backend optimized
IMAGE_COUNT=3 uv run --locked --project envs/optimized python scripts/infer_latency.py --backend optimized
```

| 环境名称 | 项目路径 | 说明 |
| :--- | :--- | :--- |
| **ThorInfer 推理实现** | `envs/optimized` | 核心 SM110 FP8 环境（*快速体验仅需此项*） |
| LIBERO 仿真客户端 | `envs/libero` | 四套件 MuJoCo 闭环评测 |
| PyTorch BF16 基线 | `.venv` | OpenPI 官方 PyTorch 基线环境 |
| NVIDIA TRT 对照 | `envs/nvidia` | 本地 TensorRT FP8 对照基线 |

**详细文档：** [`docs/quick_start.md`](docs/quick_start.md)（含 LIBERO 闭环与从零校准完整复现）· [`docs/weights.md`](docs/weights.md) · [`docs/usage.md`](docs/usage.md) · [`docs/environment.md`](docs/environment.md) · [`docs/safetensors.md`](docs/safetensors.md)

---

## 版本规划

- **v1.0（已发布）**
  - `π0.5` 原生 SM110 FP8 双/三路推理实现
  - LIBERO 闭环复现
  - `3.42 GiB` 预打包权重
- **Next（规划中）**
  - 推进 SM110 NVFP4 量化

## 引用

```bibtex
@software{thorinfer2026,
  title  = {ThorInfer: Real-Time FP8 pi0.5 VLA Inference on NVIDIA Jetson AGX Thor (SM110)},
  author = {JL Zhan},
  year   = {2026},
  url    = {https://github.com/VeryHappyBeaver/ThorInfer}
}
```

## 致谢与开源协议

ThorInfer 代码基于 [Apache-2.0 协议](LICENSE) 开源；托管于 Hugging Face 的 PaliGemma / Gemma 派生权重与分词器遵循 [Google Gemma 使用条款](https://ai.google.dev/gemma/terms)。完整第三方声明见 [`NOTICE`](NOTICE) 与 [`optimized/THIRD_PARTY_NOTICES.txt`](optimized/THIRD_PARTY_NOTICES.txt)。

- [**OpenPI**](https://github.com/Physical-Intelligence/openpi) — `π0.5` 模型结构、上游 `pi05_libero` 权重与 LIBERO 评测协议（Apache-2.0）
- [**NVIDIA Jetson AI Lab**](https://github.com/NVIDIA-AI-IOT/jetson-ai-lab) 与 [**CUTLASS / CuTe DSL**](https://github.com/NVIDIA/cutlass) — TensorRT FP8 对照基线与 Blackwell SM110 算子基础设施（Apache-2.0 / BSD-3-Clause）
- [**FlashAttention / QuACK**](https://github.com/Dao-AILab/flash-attention) 与 [**Triton**](https://github.com/triton-lang/triton) — 注意力主循环数值辅助与 SM110 算子工具链（BSD-3-Clause / MIT）
- [**LIBERO**](https://github.com/Lifelong-Robot-Learning/LIBERO) — 四套件 MuJoCo 闭环操作仿真基准（MIT）

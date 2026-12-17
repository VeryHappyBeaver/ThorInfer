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

**ThorInfer** 是面向 **NVIDIA Jetson AGX Thor（Blackwell SM110）** 深度定制的 **π0.5**（`pi05_libero`）原生 **FP8 & NVFP4** 实时 VLA 推理实现。

出厂 MAXN 模式下，**ThorInfer FP8+NVFP4** 实测达到 **`19.0 ms（52.6 Hz）`**（较 NVIDIA TRT FP8+NVFP4 提速 **`2.57×`**），**ThorInfer FP8** 达到 **`27.9 ms（35.9 Hz）`**（较 NVIDIA TRT FP8 提速 **`1.94×`**），同时保持 **`0.999754 / 0.999957`** 40 组动作余弦相似度与 **`96.68% / 96.08%`** LIBERO 四套件闭环成功率（对齐 OpenPI 官方 BF16 基线）。

`CuTe DSL` · `Triton Gluon` · `tcgen05 FP8/NVFP4` · `三阶段融合单图` · `PDL + L2`

<p align="center">
  <a href="https://veryhappybeaver.github.io/ThorInfer/#rollouts">
    <img src="showcase/assets/race/wallclock_race_keyframe_zh.png" alt="Jetson AGX Thor（MAXN）下 50 Hz 与 30 Hz 连续重规划推理速度模拟对比" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://veryhappybeaver.github.io/ThorInfer/#rollouts">
    <img src="showcase/assets/rollouts/libero_strip.png" alt="LIBERO 四套件闭环实录（FP8+NVFP4 96.68% / FP8 96.08%）" width="100%">
  </a>
</p>

---

## 性能实测

以下本地实测数据均在 **NVIDIA Jetson AGX Thor 出厂 MAXN** 下测得（`pi05_libero`，LIBERO 双目有效输入 712 tokens，10 步 Euler 去噪，`action_horizon=10`，200 次均值；推理频率 = `1000 / policy_e2e`）。`FP8` 为全三阶段 FP8；`FP8+NVFP4` 保持 SigLIP Encode 为 FP8，Prefill FFN 与 Denoise 18 层切至 SM110 W4A4 NVFP4，并采用三阶段融合 CUDA Graph。完整原始数据见 [`showcase/benchmarks.json`](showcase/benchmarks.json)。

### 多后端延迟与推理频率（MAXN）

| 推理后端（`pi05_libero`） | `policy_e2e` (MAXN) | `model` (MAXN) | 推理频率 (`e2e`) | 同精度较 NV TRT (`e2e`) |
| :--- | ---: | ---: | ---: | ---: |
| PyTorch BF16 (`eager`) | 243.5 ms | 239.3 ms | 4.1 Hz | — |
| PyTorch BF16 (`compile`) | 131.0 ms | 126.6 ms | 7.6 Hz | — |
| NVIDIA TRT FP8 | 54.0 ms | 53.0 ms | 18.5 Hz | 1.00× |
| NVIDIA TRT FP8+NVFP4 | 48.8 ms | 48.1 ms | 20.5 Hz | 1.00× |
| **ThorInfer FP8** | **27.9 ms** | **27.4 ms** | **35.9 Hz** | **1.94×** |
| **ThorInfer FP8+NVFP4** | **19.0 ms** | **18.3 ms** | **52.6 Hz** | **2.57×** |

<sub><b>外部基线来源：</b>NVIDIA TRT FP8（~54 ms / ~53 ms）与 NVIDIA TRT FP8+NVFP4（48.8 ms / 48.1 ms）引自 <a href="https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/#performance">NVIDIA Jetson AI Lab 官方教程（openpi_on_thor）</a>；加速比严格按同精度对照（FP8 对 TRT FP8，FP8+NVFP4 对 TRT FP8+NVFP4）。<br><b>输入规格与通信实测：</b>计入本机 WebSocket 环回通信（+0.56 ms）后，ThorInfer FP8+NVFP4 实测 RTT 为 19.7 ms（50.8 Hz），仍处于 50 Hz 预算内（FP8 环回 RTT 为 28.5 ms / 35.1 Hz）。若保留 LIBERO 第 3 路零填充占位槽（968 tokens），ThorInfer FP8 与 FP8+NVFP4 分别为 32.5 ms（30.8 Hz，1.66×）与 23.6 ms（42.3 Hz，2.07×）。</sub>

### 动作保真度与 LIBERO 闭环成功率

动作保真度基于 40 组 LIBERO 留出观测（每套件 10 组，固定噪声种子）与 PyTorch BF16 逐帧对比，Denoise NVFP4 线性投影零离线激活校准；闭环成功率遵循 OpenPI 官方协议（`replan_steps=5`，4 套件 × 10 任务 × 50 初始状态，`seed=7`），FP8 与 FP8+NVFP4 各独立评测 2 轮（R1 / R2，每精度共 4,000 局）取均值。

**40 组留出动作余弦相似度（vs PyTorch BF16）**

| 套件 / 指标 | ThorInfer FP8 | ThorInfer FP8+NVFP4 |
| :--- | ---: | ---: |
| Spatial | 0.999967 | 0.999765 |
| Object | 0.999969 | 0.999755 |
| Goal | 0.999944 | 0.999821 |
| LIBERO-10 | 0.999946 | 0.999673 |
| **平均余弦** | **0.999957** | **0.999754** |

<sub><b>三路输入与最低余弦：</b>保留第 3 路零填充占位槽（968 tokens）时，40 组平均余弦为 0.999958（FP8）与 0.999776（FP8+NVFP4）；40 组最低余弦分别为 0.999793（FP8）与 0.999325（FP8+NVFP4）。两档精度均优于 <a href="https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/#performance">NVIDIA Jetson AI Lab 官方教程</a> 给出的参考余弦（TRT FP8 ≈ 0.9995，TRT FP8+NVFP4 ≈ 0.99，单样本示例 0.9946）。</sub>

**LIBERO 四套件闭环成功率（%）**

| 套件 | OpenPI BF16 | ThorInfer FP8（R1 / R2 / 平均） | ThorInfer FP8+NVFP4（R1 / R2 / 平均） |
| :--- | ---: | ---: | ---: |
| Spatial | 98.8% | 97.8 / 98.6 / **98.20%** | 98.2 / 97.6 / **97.90%** |
| Object | 98.2% | 98.4 / 99.0 / **98.70%** | 98.0 / 99.0 / **98.50%** |
| Goal | 98.0% | 97.8 / 97.2 / **97.50%** | 97.2 / 97.4 / **97.30%** |
| LIBERO-10 | 92.4% | 88.6 / 91.2 / **89.90%** | 92.8 / 93.2 / **93.00%** |
| **平均成功率** | **96.85%** | 95.65 / 96.50 / **96.08%** | 96.55 / 96.80 / **96.68%** |

<sub><b>外部基线来源：</b>OpenPI BF16 闭环基线（96.85%）引自 <a href="https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md#results">OpenPI 官方 LIBERO 评测结果</a>。保留第 3 路零填充占位槽（968 tokens）时，ThorInfer FP8 三路闭环双轮均值为 96.43%（R1 95.95% / R2 96.90%）。</sub>

---

## SM110 核心优化

- **原生 `tcgen05` FP8 & NVFP4 + 三阶段融合单图（`0 寄存器溢出`）** — 三个阶段合入单张 CUDA Graph 发射（共 `2,085` 核：`193 Encode + 241 Prefill + 1 Prepare + 1,650 Denoise`），图内跨阶段 D2D 拷贝为 `0 B`，零 `cuBLAS` / `cuDNN` 回退（37 个 NVFP4 与 34 个 FP8 cubin 静态审计全量 0 溢出）。
- **20-SM 异构双流 Prefill NVFP4（`20/20 SM 满载`）** — `16+4` SM 异构双簇精确适配 Jetson Thor `6+6+8` GPC 拓扑，结合 2-CTA 广播与在线 RHT-16 量化（Prefill：`48.50 → 10.66 → 6.74 ms`，较 BF16 提速 `7.2×`）。
- **Denoise NVFP4 单图 + 跨算子 L2/PDL（`−23.4% 协同降延`）** — 全部 4 个线性投影（`QKV / O / FC1 / FC2`）× 18 层 × 10 步 Euler 去噪全量切至 W4A4 NVFP4 且零离线激活校准（`12.10 → 9.27 ms`，L2 预取 `−9.3%` + PDL `−12.6%`，较 BF16 提速 `12.8×`）。

---

## 快速开始

**运行前提：** NVIDIA Jetson AGX Thor（Blackwell SM110）、CUDA 13 与 [`uv`](https://docs.astral.sh/uv/)。快速体验路径（`--pack nvfp4`）仅需 `envs/optimized` 单一环境与 `2.60 GiB` 预打包 FP8+NVFP4 权重（托管于 Hugging Face，支持镜像，无需 GCS 或完整 BF16 权重）。

```bash
# 1. 克隆仓库、初始化 OpenPI 子模块、同步环境并应用 SM110 补丁
git clone https://github.com/VeryHappyBeaver/ThorInfer.git && cd ThorInfer
git submodule update --init third_party/openpi
uv sync --locked --project envs/optimized
uv run --locked --project envs/optimized python scripts/patch_env.py

# 2. 拉取预打包 SM110 权重（自动 SHA-256 校验，支持 HF_ENDPOINT 镜像）
#    --pack nvfp4 (2.60 GiB, FP8+NVFP4) | --pack fast (3.42 GiB, FP8) | --pack all (4.63 GiB, 双精度)
uv run --locked --project envs/optimized python scripts/download_weights.py --pack nvfp4

# 3. 验证 40 组动作余弦与 MAXN 端到端延迟（测 FP8 设 PRECISION=fp8，三路输入设 IMAGE_COUNT=3）
PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/eval_cosine.py --backend optimized
PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/infer_latency.py --backend optimized
```

| 环境名称 | 项目路径 | 说明 |
| :--- | :--- | :--- |
| **ThorInfer 推理实现** | `envs/optimized` | 核心 SM110 FP8 & NVFP4 环境（*快速体验仅需此项*） |
| LIBERO 仿真客户端 | `envs/libero` | 四套件 MuJoCo 闭环评测 |
| PyTorch BF16 基线 | `.venv` | OpenPI 官方 PyTorch 基线环境 |
| NVIDIA TRT 对照 | `envs/nvidia` | 本地 TensorRT 对照环境 |

**详细文档：** [`docs/quick_start.md`](docs/quick_start.md)（含 LIBERO 闭环与从零校准完整复现）· [`docs/weights.md`](docs/weights.md) · [`docs/usage.md`](docs/usage.md) · [`docs/environment.md`](docs/environment.md) · [`docs/safetensors.md`](docs/safetensors.md)

---

## 版本演进

- **v1.1（最新）**
  - 原生 SM110 FP8+NVFP4 推理实现（`19.0 ms` · `52.6 Hz`，同精度较 NVIDIA TRT FP8+NVFP4 提速 `2.57×`）
  - 三阶段融合单图 CUDA Graph（图内 `0 B` D2D · `2,085` 核）与跨算子 L2/PDL（Denoise `−23.4%` 协同降延）
  - `2.60 GiB` NVFP4 预打包权重与 LIBERO 四套件 `96.68%` 双轮闭环验证
- **v1.0（已发布）**
  - 原生 SM110 FP8 推理实现（`27.9 ms` · `35.9 Hz`）、`3.42 GiB` FP8 预打包权重与 LIBERO 闭环评测

## 引用

```bibtex
@software{thorinfer2026,
  title  = {ThorInfer: Real-Time FP8 & NVFP4 pi0.5 VLA Inference on NVIDIA Jetson AGX Thor (SM110)},
  author = {JL Zhan},
  year   = {2026},
  url    = {https://github.com/VeryHappyBeaver/ThorInfer}
}
```

## 致谢与开源协议

ThorInfer 代码基于 [Apache-2.0 协议](LICENSE) 开源；托管于 Hugging Face 的 PaliGemma / Gemma 派生权重与分词器遵循 [Google Gemma 使用条款](https://ai.google.dev/gemma/terms)。完整第三方声明见 [`NOTICE`](NOTICE) 与 [`optimized/THIRD_PARTY_NOTICES.txt`](optimized/THIRD_PARTY_NOTICES.txt)。

- [**OpenPI**](https://github.com/Physical-Intelligence/openpi) — `π0.5` 模型结构、上游 `pi05_libero` 权重与 LIBERO 评测协议（Apache-2.0）
- [**NVIDIA Jetson AI Lab**](https://github.com/NVIDIA-AI-IOT/jetson-ai-lab) 与 [**CUTLASS / CuTe DSL**](https://github.com/NVIDIA/cutlass) — TensorRT 对照基线与 Blackwell SM110 算子基础设施（Apache-2.0 / BSD-3-Clause）
- [**FlashAttention / QuACK**](https://github.com/Dao-AILab/flash-attention) 与 [**Triton**](https://github.com/triton-lang/triton) — 注意力主循环数值辅助与 SM110 算子工具链（BSD-3-Clause / MIT）
- [**LIBERO**](https://github.com/Lifelong-Robot-Learning/LIBERO) — 四套件 MuJoCo 闭环操作仿真基准（MIT）

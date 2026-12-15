<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/assets/brand/logo_lockup_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="showcase/assets/brand/logo_lockup_light.svg">
  <img alt="ThorInfer — Real-Time π0.5 VLA Runtime for NVIDIA Jetson AGX Thor (SM110)" src="showcase/assets/brand/logo_lockup_light.svg" width="540">
</picture>

<p>
  <a href="https://veryhappybeaver.github.io/ThorInfer/"><b>Project Page</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/VeryHappyBeaver/ThorInfer-pi05-libero"><b>Hugging Face Weights</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#benchmarks"><b>Benchmarks</b></a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md"><b>简体中文</b></a>
</p>

</div>

**ThorInfer** is a hardware-native **Blackwell SM110 FP8** runtime for **π0.5** (`pi05_libero`) Vision-Language-Action control on **NVIDIA Jetson AGX Thor**. 

Under MAXN, it sustains **36.0 Hz (`27.8 ms`)** on 2-Image inputs and **31.1 Hz (`32.2 ms`)** on 3-Image inputs (**1.88× / 1.62×** faster than NVIDIA TensorRT FP8), while achieving **0.99995+ action cosine** and **BF16-level LIBERO closed-loop success**.

`CuTe DSL` · `Triton Gluon` · `tcgen05` · `20-SM Dual-Stream` · `CUDA Graph + L2/PDL`

<p align="center">
  <a href="https://veryhappybeaver.github.io/ThorInfer/#rollouts">
    <img src="showcase/assets/race/wallclock_race_keyframe.png" alt="30 Hz & 20 Hz Continuous Replanning Simulation on Jetson AGX Thor (MAXN)" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://veryhappybeaver.github.io/ThorInfer/#rollouts">
    <img src="showcase/assets/rollouts/libero_strip.png" alt="LIBERO 4-Suite Closed-Loop Rollouts (3-Image 96.43% / 2-Image 96.08%)" width="100%">
  </a>
</p>

---

## Benchmarks

All local results are measured on **NVIDIA Jetson AGX Thor** in stock **MAXN** (`pi05_libero`, 10-step Euler denoise, `action_horizon=10`, 200-iter mean; Rate = `1000 / policy_e2e`). Full raw numbers live in [`showcase/benchmarks.json`](showcase/benchmarks.json).

### Multi-Backend Latency & Inference Rate (MAXN)

| Backend (`pi05_libero`) | `policy_e2e` (MAXN) | `model` (MAXN) | Infer Rate (`e2e`) | vs NV FP8 TRT (`e2e`) |
| :--- | ---: | ---: | ---: | ---: |
| PyTorch BF16 (`eager`) | 240.0 ms | 236.4 ms | 4.2 Hz | 0.22× |
| PyTorch BF16 (`compile`) | 128.3 ms | 124.3 ms | 7.8 Hz | 0.41× |
| NVIDIA TRT FP8 | 52.1 ms | 51.3 ms | 19.2 Hz | 1.00× |
| TRT FP8+NVFP4* | 48.8 ms | 48.1 ms | 20.5 Hz | 1.07× |
| **ThorInfer FP8 (3-Image)** | **32.2 ms** | **31.6 ms** | **31.1 Hz** | **1.62×** |
| **ThorInfer FP8 (2-Image)** | **27.8 ms** | **27.2 ms** | **36.0 Hz** | **1.88×** |

<sub>*TRT FP8+NVFP4: <a href="https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/#performance">NVIDIA Jetson AI Lab official benchmark</a> (MAXN). <b>3-Image</b> (968 tokens) computes LIBERO’s zero-padded 3rd slot to match NVIDIA TRT’s fixed shape; <b>2-Image</b> (712 tokens) skips the zero-padded slot.</sub>

### Action Fidelity & LIBERO Closed-Loop Success Rate

Action fidelity compares 40 held-out LIBERO observations (10/suite, fixed noise, shared 32-frame calibration) against PyTorch BF16 eager; closed-loop evaluation follows the official OpenPI protocol (`replan_steps=5`, 4 suites × 10 tasks × 50 states, `seed=7`, 2 independent runs averaged per config).

**40-Case Action Cosine (vs PyTorch BF16)**

| Suite / Metric | NV FP8 TRT | ThorInfer 3-Image FP8 | ThorInfer 2-Image FP8 |
| :--- | ---: | ---: | ---: |
| Spatial | 0.999754 | **0.999971** | **0.999967** |
| Object | 0.999681 | **0.999969** | **0.999969** |
| Goal | 0.999712 | **0.999950** | **0.999944** |
| LIBERO-10 | 0.999712 | **0.999940** | **0.999946** |
| **Mean Cosine** | **0.999715** | **0.999958** | **0.999957** |
| Min Cosine | 0.999372 | 0.999791 | 0.999793 |

**LIBERO 4-Suite Closed-Loop Success Rate (%)**

| Suite | OpenPI BF16 | ThorInfer 3-Image FP8 (R1 / R2 / Avg) | ThorInfer 2-Image FP8 (R1 / R2 / Avg) |
| :--- | ---: | ---: | ---: |
| Spatial | 98.8% | 98.2 / 99.4 / **98.80%** | 97.8 / 98.6 / **98.20%** |
| Object | 98.2% | 97.8 / 98.2 / **98.00%** | 98.4 / 99.0 / **98.70%** |
| Goal | 98.0% | 98.0 / 98.4 / **98.20%** | 97.8 / 97.2 / **97.50%** |
| LIBERO-10 | 92.4% | 89.8 / 91.6 / **90.70%** | 88.6 / 91.2 / **89.90%** |
| **Average** | **96.85%** | 95.95 / 96.90 / **96.43%** | 95.65 / 96.50 / **96.08%** |

---

## SM110 Optimization Highlights

- **Full-Stack Native `tcgen05` FP8 (`0 Reg Spills`)**
- **20-SM Topology-Aware Dual-Stream (`20/20 SM Active`)**
- **Denoise Single CUDA Graph + Cross-Op L2/PDL (`−11.9% Synergy`)**

---

## Quick Start

**Prerequisites:** NVIDIA Jetson AGX Thor (Blackwell SM110), CUDA 13, and [`uv`](https://docs.astral.sh/uv/). The `--pack fast` path requires only `envs/optimized` and `3.42 GiB` of prepacked FP8 weights from Hugging Face (no GCS access or BF16 checkpoint needed).

```bash
# 1. Clone repo, init OpenPI submodule, sync environment & apply SM110 patch
git clone https://github.com/VeryHappyBeaver/ThorInfer.git && cd ThorInfer
git submodule update --init third_party/openpi
uv sync --locked --project envs/optimized
uv run --locked --project envs/optimized python scripts/patch_env.py

# 2. Download prepacked SM110 FP8 weights (3.42 GiB, auto SHA-256 verified)
uv run --locked --project envs/optimized python scripts/download_weights.py --pack fast

# 3. Verify 40-case action cosine & MAXN end-to-end latency (set IMAGE_COUNT=2 for 2-Image)
IMAGE_COUNT=3 uv run --locked --project envs/optimized python scripts/eval_cosine.py --backend optimized
IMAGE_COUNT=3 uv run --locked --project envs/optimized python scripts/infer_latency.py --backend optimized
```

| Environment | Project Path | Role |
| :--- | :--- | :--- |
| **ThorInfer Runtime** | `envs/optimized` | Primary SM110 FP8 runtime *(only env needed for Quick Start)* |
| LIBERO Sim Client | `envs/libero` | 4-suite MuJoCo closed-loop evaluation |
| PyTorch BF16 Ref | `.venv` | Official OpenPI PyTorch baseline |
| NVIDIA TRT Ref | `envs/nvidia` | Local TensorRT FP8 comparison baseline |

**Documentation:** [`docs/quick_start.md`](docs/quick_start.md) (LIBERO closed-loop & full calibration repro) · [`docs/weights.md`](docs/weights.md) · [`docs/usage.md`](docs/usage.md) · [`docs/environment.md`](docs/environment.md) · [`docs/safetensors.md`](docs/safetensors.md)

---

## Roadmap

- **v1.0 (Released)**
  - Native SM110 FP8 2/3-Image `π0.5` runtime
  - LIBERO closed-loop evaluation
  - `3.42 GiB` prepacked FP8 weights
- **Next (Planned)**
  - SM110 NVFP4 quantization

## Citation

```bibtex
@software{thorinfer2026,
  title  = {ThorInfer: Real-Time FP8 pi0.5 VLA Inference on NVIDIA Jetson AGX Thor (SM110)},
  author = {JL Zhan},
  year   = {2026},
  url    = {https://github.com/VeryHappyBeaver/ThorInfer}
}
```

## Acknowledgments & License

ThorInfer is released under the [Apache-2.0 License](LICENSE); derived PaliGemma/Gemma weights and tokenizer hosted on Hugging Face remain subject to the [Google Gemma Terms of Use](https://ai.google.dev/gemma/terms). Full third-party notices are listed in [`NOTICE`](NOTICE) and [`optimized/THIRD_PARTY_NOTICES.txt`](optimized/THIRD_PARTY_NOTICES.txt).

- [**OpenPI**](https://github.com/Physical-Intelligence/openpi) — `π0.5` architecture, upstream `pi05_libero` checkpoint, and LIBERO evaluation protocol (Apache-2.0)
- [**NVIDIA Jetson AI Lab**](https://github.com/NVIDIA-AI-IOT/jetson-ai-lab) & [**CUTLASS / CuTe DSL**](https://github.com/NVIDIA/cutlass) — TensorRT FP8 baseline reference and Blackwell SM110 kernel infrastructure (Apache-2.0 / BSD-3-Clause)
- [**FlashAttention / QuACK**](https://github.com/Dao-AILab/flash-attention) & [**Triton**](https://github.com/triton-lang/triton) — attention mainloop helpers and SM110 kernel toolchain (BSD-3-Clause / MIT)
- [**LIBERO**](https://github.com/Lifelong-Robot-Learning/LIBERO) — 4-suite MuJoCo closed-loop manipulation benchmark (MIT)

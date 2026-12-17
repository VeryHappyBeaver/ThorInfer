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

**ThorInfer** is a hardware-native **Blackwell SM110 FP8 & NVFP4** runtime for **π0.5** (`pi05_libero`) Vision-Language-Action control on **NVIDIA Jetson AGX Thor**.

Under stock MAXN, **ThorInfer FP8+NVFP4** sustains **52.6 Hz (`19.0 ms`)** (**2.57×** faster than NVIDIA TRT FP8+NVFP4) and **ThorInfer FP8** sustains **35.9 Hz (`27.9 ms`)** (**1.94×** faster than NVIDIA TRT FP8), while achieving **0.999754 / 0.999957** 40-case action cosine and **96.68% / 96.08%** LIBERO 4-suite closed-loop success (matching OpenPI's official BF16 baseline).

`CuTe DSL` · `Triton Gluon` · `tcgen05 FP8/NVFP4` · `3-Stage Fused Graph` · `PDL + L2`

<p align="center">
  <a href="https://veryhappybeaver.github.io/ThorInfer/#rollouts">
    <img src="showcase/assets/race/wallclock_race_keyframe.png" alt="50 Hz & 30 Hz Continuous Replanning Simulation on Jetson AGX Thor (MAXN)" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://veryhappybeaver.github.io/ThorInfer/#rollouts">
    <img src="showcase/assets/rollouts/libero_strip.png" alt="LIBERO 4-Suite Closed-Loop Rollouts (FP8+NVFP4 96.68% / FP8 96.08%)" width="100%">
  </a>
</p>

---

## Benchmarks

All local results are measured on **NVIDIA Jetson AGX Thor** in stock **MAXN** (`pi05_libero`, LIBERO's 2 active cameras / 712 tokens, 10-step Euler denoise, `action_horizon=10`, 200-iter mean; Rate = `1000 / policy_e2e`). `FP8` runs all 3 stages in FP8; `FP8+NVFP4` keeps SigLIP Encode in FP8 and runs Prefill FFN + Denoise 18L in SM110 W4A4 NVFP4 inside a 3-stage fused CUDA Graph. Full raw numbers live in [`showcase/benchmarks.json`](showcase/benchmarks.json).

### Multi-Backend Latency & Inference Rate (MAXN)

| Backend (`pi05_libero`) | `policy_e2e` (MAXN) | `model` (MAXN) | Infer Rate (`e2e`) | vs NV TRT (matched prec.) |
| :--- | ---: | ---: | ---: | ---: |
| PyTorch BF16 (`eager`) | 243.5 ms | 239.3 ms | 4.1 Hz | — |
| PyTorch BF16 (`compile`) | 131.0 ms | 126.6 ms | 7.6 Hz | — |
| NVIDIA TRT FP8 | 54.0 ms | 53.0 ms | 18.5 Hz | 1.00× |
| NVIDIA TRT FP8+NVFP4 | 48.8 ms | 48.1 ms | 20.5 Hz | 1.00× |
| **ThorInfer FP8** | **27.9 ms** | **27.4 ms** | **35.9 Hz** | **1.94×** |
| **ThorInfer FP8+NVFP4** | **19.0 ms** | **18.3 ms** | **52.6 Hz** | **2.57×** |

<sub><b>External Reference:</b> NVIDIA TRT FP8 (~54 ms / ~53 ms) and NVIDIA TRT FP8+NVFP4 (48.8 ms / 48.1 ms) are cited from the <a href="https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/#performance">NVIDIA Jetson AI Lab official tutorial (openpi_on_thor)</a>. Speedups compare matched precision (FP8 vs TRT FP8; FP8+NVFP4 vs TRT FP8+NVFP4).<br><b>Input Spec &amp; IPC:</b> Including real localhost WebSocket IPC (+0.56 ms), ThorInfer FP8+NVFP4 RTT is 19.7 ms (50.8 Hz), still within the 20.0 ms 50 Hz budget (FP8 IPC RTT: 28.5 ms / 35.1 Hz). With LIBERO's 3rd zero-padded camera slot retained (968 tokens), ThorInfer FP8 is 32.5 ms (30.8 Hz, 1.66×) and FP8+NVFP4 is 23.6 ms (42.3 Hz, 2.07×).</sub>

### Action Fidelity & LIBERO Closed-Loop Success Rate

Action fidelity compares 40 held-out LIBERO observations (10/suite, fixed deterministic noise) against PyTorch BF16 eager; Denoise NVFP4 linear projections use zero offline activation calibration. Closed-loop evaluation follows the official OpenPI protocol (`replan_steps=5`, 4 suites × 10 tasks × 50 initial states, `seed=7`), with 2 independent full runs (R1 / R2, 4,000 episodes total) averaged per precision.

**40-Case Action Cosine (vs PyTorch BF16)**

| Suite / Metric | ThorInfer FP8 | ThorInfer FP8+NVFP4 |
| :--- | ---: | ---: |
| Spatial | 0.999967 | 0.999765 |
| Object | 0.999969 | 0.999755 |
| Goal | 0.999944 | 0.999821 |
| LIBERO-10 | 0.999946 | 0.999673 |
| **Mean Cosine** | **0.999957** | **0.999754** |

<sub><b>3-Image &amp; Min Cosine:</b> With the 3rd zero-padded slot retained (968 tokens), 40-case mean cosine is 0.999958 (FP8) and 0.999776 (FP8+NVFP4); 40-case minimum cosine is 0.999793 (FP8) and 0.999325 (FP8+NVFP4). Both exceed the approximate cosine reported in the <a href="https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/#performance">NVIDIA Jetson AI Lab official tutorial</a> (TRT FP8 ≈ 0.9995; TRT FP8+NVFP4 ≈ 0.99, single-case sample 0.9946).</sub>

**LIBERO 4-Suite Closed-Loop Success Rate (%)**

| Suite | OpenPI BF16 | ThorInfer FP8 (R1 / R2 / Avg) | ThorInfer FP8+NVFP4 (R1 / R2 / Avg) |
| :--- | ---: | ---: | ---: |
| Spatial | 98.8% | 97.8 / 98.6 / **98.20%** | 98.2 / 97.6 / **97.90%** |
| Object | 98.2% | 98.4 / 99.0 / **98.70%** | 98.0 / 99.0 / **98.50%** |
| Goal | 98.0% | 97.8 / 97.2 / **97.50%** | 97.2 / 97.4 / **97.30%** |
| LIBERO-10 | 92.4% | 88.6 / 91.2 / **89.90%** | 92.8 / 93.2 / **93.00%** |
| **Average** | **96.85%** | 95.65 / 96.50 / **96.08%** | 96.55 / 96.80 / **96.68%** |

<sub><b>External Baseline:</b> OpenPI BF16 closed-loop baseline (96.85%) from <a href="https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md#results">OpenPI Official LIBERO Results</a>. With the 3rd zero-padded slot retained (968 tokens), ThorInfer FP8 3-Image 2-run average is 96.43% (R1 95.95% / R2 96.90%).</sub>

---

## SM110 Optimization Highlights

- **Native `tcgen05` FP8 & NVFP4 + 3-Stage Fused Graph (`0 Reg Spills`)** — All 3 stages launch inside a single CUDA Graph (`2,085` kernels: `193 Encode + 241 Prefill + 1 Prepare + 1,650 Denoise`) with `0 B` in-graph cross-stage D2D copy and zero `cuBLAS` / `cuDNN` fallback (`0` register spills verified across all 37 NVFP4 & 34 FP8 cubins).
- **20-SM Dual-Stream Prefill NVFP4 (`20/20 SM Active`)** — `16+4` SM dual-cluster on Jetson Thor's `6+6+8` GPC topology with 2-CTA multicast and online RHT-16 quantization (`Prefill`: `48.50 → 10.66 → 6.74 ms`, `7.2×` vs BF16).
- **Denoise NVFP4 Single Graph + Cross-Op L2/PDL (`−23.4% Synergy`)** — All 4 linear projections (`QKV / O / FC1 / FC2`) × 18 layers × 10 Euler steps in W4A4 NVFP4 with zero offline activation calibration (`12.10 → 9.27 ms`, L2 `−9.3%` + PDL `−12.6%`, `12.8×` vs BF16).

---

## Quick Start

**Prerequisites:** NVIDIA Jetson AGX Thor (Blackwell SM110), CUDA 13, and [`uv`](https://docs.astral.sh/uv/). The `--pack nvfp4` path requires only `envs/optimized` and `2.60 GiB` of prepacked FP8+NVFP4 weights from Hugging Face (no GCS access or BF16 checkpoint needed).

```bash
# 1. Clone repo, init OpenPI submodule, sync environment & apply SM110 patch
git clone https://github.com/VeryHappyBeaver/ThorInfer.git && cd ThorInfer
git submodule update --init third_party/openpi
uv sync --locked --project envs/optimized
uv run --locked --project envs/optimized python scripts/patch_env.py

# 2. Download prepacked SM110 weights (auto SHA-256 verified; supports HF_ENDPOINT mirror)
#    --pack nvfp4 (2.60 GiB, FP8+NVFP4) | --pack fast (3.42 GiB, FP8) | --pack all (4.63 GiB, both)
uv run --locked --project envs/optimized python scripts/download_weights.py --pack nvfp4

# 3. Verify 40-case action cosine & MAXN end-to-end latency (use PRECISION=fp8 for FP8; IMAGE_COUNT=3 for 3-Image)
PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/eval_cosine.py --backend optimized
PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/infer_latency.py --backend optimized
```

| Environment | Project Path | Role |
| :--- | :--- | :--- |
| **ThorInfer Runtime** | `envs/optimized` | Primary SM110 FP8 & NVFP4 runtime *(only env needed for Quick Start)* |
| LIBERO Sim Client | `envs/libero` | 4-suite MuJoCo closed-loop evaluation |
| PyTorch BF16 Ref | `.venv` | Official OpenPI PyTorch baseline |
| NVIDIA TRT Ref | `envs/nvidia` | Local TensorRT comparison environment |

**Documentation:** [`docs/quick_start.md`](docs/quick_start.md) (LIBERO closed-loop & full calibration guide) · [`docs/weights.md`](docs/weights.md) · [`docs/usage.md`](docs/usage.md) · [`docs/environment.md`](docs/environment.md) · [`docs/safetensors.md`](docs/safetensors.md)

---

## Releases

- **v1.1 (Latest)**
  - Native SM110 FP8+NVFP4 runtime (`19.0 ms` · `52.6 Hz`, `2.57×` vs NVIDIA TRT FP8+NVFP4)
  - 3-stage fused CUDA Graph (`0 B` in-graph D2D · `2,085` kernels) & cross-op L2/PDL (`−23.4%` Denoise synergy)
  - `2.60 GiB` NVFP4 weight pack & `96.68%` LIBERO 4-suite closed-loop verified (2 runs averaged)
- **v1.0 (Released)**
  - Native SM110 FP8 runtime (`27.9 ms` · `35.9 Hz`), `3.42 GiB` FP8 weight pack & LIBERO closed-loop evaluation

## Citation

```bibtex
@software{thorinfer2026,
  title  = {ThorInfer: Real-Time FP8 & NVFP4 pi0.5 VLA Inference on NVIDIA Jetson AGX Thor (SM110)},
  author = {JL Zhan},
  year   = {2026},
  url    = {https://github.com/VeryHappyBeaver/ThorInfer}
}
```

## Acknowledgments & License

ThorInfer is released under the [Apache-2.0 License](LICENSE); derived PaliGemma/Gemma weights and tokenizer hosted on Hugging Face remain subject to the [Google Gemma Terms of Use](https://ai.google.dev/gemma/terms). Full third-party notices are listed in [`NOTICE`](NOTICE) and [`optimized/THIRD_PARTY_NOTICES.txt`](optimized/THIRD_PARTY_NOTICES.txt).

- [**OpenPI**](https://github.com/Physical-Intelligence/openpi) — `π0.5` architecture, upstream `pi05_libero` checkpoint, and LIBERO evaluation protocol (Apache-2.0)
- [**NVIDIA Jetson AI Lab**](https://github.com/NVIDIA-AI-IOT/jetson-ai-lab) & [**CUTLASS / CuTe DSL**](https://github.com/NVIDIA/cutlass) — TensorRT baseline reference and Blackwell SM110 kernel infrastructure (Apache-2.0 / BSD-3-Clause)
- [**FlashAttention / QuACK**](https://github.com/Dao-AILab/flash-attention) & [**Triton**](https://github.com/triton-lang/triton) — attention mainloop helpers and SM110 kernel toolchain (BSD-3-Clause / MIT)
- [**LIBERO**](https://github.com/Lifelong-Robot-Learning/LIBERO) — 4-suite MuJoCo closed-loop manipulation benchmark (MIT)

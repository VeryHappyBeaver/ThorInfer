# Thor 运行环境

baseline 推理、optimized 推理、NVIDIA TensorRT 和仿真使用同一仓库中的四个独立 uv 项目，各自管理 Python、依赖、锁文件和虚拟环境，不组成共享锁文件的 uv workspace。

| 环境 | Python / 虚拟环境 | 从仓库根目录运行 |
| --- | --- | --- |
| baseline 推理 | 3.12.14 / `.venv/` | `uv run --locked python ...` |
| optimized 推理 | 3.12.14 / `envs/optimized/.venv/` | `uv run --locked --project envs/optimized python ...` |
| NVIDIA FP8 导出 / TensorRT | 3.12.14 / `envs/nvidia/.venv/` | `uv run --locked --project envs/nvidia python ...` |
| LIBERO 仿真客户端 | 3.11.14 / `envs/libero/.venv/` | `uv run --locked --project envs/libero python ...` |

以下命令均从仓库根目录执行。无需手工激活虚拟环境；临时检查代码和产物放在已忽略的 `temp/`。

## NVIDIA TensorRT 环境

`envs/nvidia` 用于官方 FP8 校准、ONNX 导出、engine 构建和 TensorRT 推理。从仓库根目录初始化 OpenPI 和 NVIDIA 子模块、安装环境并应用兼容补丁：

```bash
git submodule update --init third_party/openpi third_party/nvidia_pi05
uv sync --locked --project envs/nvidia
uv run --locked --project envs/nvidia python scripts/patch_env.py
uv sync --locked --check --project envs/nvidia
```

`patch_env.py` 将 NVIDIA 子模块中的部署代码复制到当前虚拟环境的 `site-packages/deployment_scripts`，并应用 `envs/nvidia/nvidia_pi05.patch`；子模块源码保持不变。更新 NVIDIA 子模块或兼容补丁后，需重新运行该脚本，刷新环境中的代码。

依赖版本、兼容约束和环境检查见 [NVIDIA 原生环境](../envs/nvidia/README.md)，运行命令见 [TensorRT 使用说明](usage.md#nvidia-tensorrt-fp8)。

## baseline 推理环境

PyTorch 使用 GPU，JAX 使用 CPU，供权重转换与数值参考使用。

### 文件与版本

| 文件 | 作用 |
| --- | --- |
| `pyproject.toml` | 项目依赖、Thor 版本覆盖、包来源；OpenPI 和 client 从子模块以 editable 方式安装 |
| `uv.lock` | 固定完整依赖版本、来源和可用发行包的校验值 |
| `.python-version` | 固定 Python 3.12.14 |
| `scripts/patch_env.py` | 安装官方 Transformers 替换文件，修正 cuSPARSELt 的平台标签 |

环境在根目录 `.venv/`；临时验证脚本和日志放在 `temp/`，均已忽略。所有命令从 **ThorInfer 根目录**执行，不进入子模块运行 `uv sync`。

| 组件 | 固定版本 |
| --- | --- |
| Python | 3.12.14（uv 管理） |
| PyTorch / torchvision | 2.9.1+cu130 / 0.24.1 |
| Transformers | 4.53.2 + OpenPI 官方替换文件 |
| JAX / jaxlib | 0.5.3 / 0.5.3（CPU） |
| NumPy | 1.26.4 |
| LeRobot | OpenPI 指定提交 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` |

锁定的 3 个子模块提交如下（本地可用 `git submodule status` 核对）：

| 子模块路径 | 锁定提交 | 用途 |
| --- | --- | --- |
| `third_party/openpi` | `215abfb217dbac7d5f1273282331b9b1866c0479` | OpenPI 策略接口与 PyTorch BF16 参考实现 |
| `third_party/libero` | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | LIBERO 四套件仿真环境 |
| `third_party/nvidia_pi05` | `99d4634d3d1e8b8fb8e23b6c7a507acbcd687461` | NVIDIA TensorRT FP8 对照基线 |

本环境保留 LeRobot，因为官方 `policy_config` 经 `checkpoints`、`data_loader` 导入它；不启用上游 dev、RLDS 可选依赖组。

### 安装与使用

前提：Linux aarch64 的 Thor，GPU 驱动可用（`nvidia-smi`）。本机验证环境为 Ubuntu 24.04、L4T R39.2、驱动 595.78、uv 0.12.15。uv 安装方式见 [官方文档](https://docs.astral.sh/uv/getting-started/installation/)。

```bash
export PATH="$HOME/.local/bin:$PATH"

# 初始化根仓库的子模块，不递归拉取 OpenPI 内嵌的副本。
git submodule update --init third_party/openpi third_party/libero third_party/nvidia_pi05
uv python install 3.12.14
uv sync --locked
uv run --locked python scripts/patch_env.py
```

`patch_env.py` 根据运行它的解释器选择环境，支持根目录 `.venv/`、`envs/optimized/.venv/` 和 `envs/nvidia/.venv/`（NVIDIA 环境还安装部署代码和专用 Gemma 补丁），可以重复执行：

- 把 `third_party/openpi/src/openpi/models_pytorch/transformers_replace/` 中的 5 个官方 Python 文件复制到已安装的 Transformers，并调用官方补丁检查函数。
- 当 cuSPARSELt 0.8.0 的安装元数据带有错误的 `manylinux2014_sbsa` 标签时，核对 aarch64 ELF 后修正标签及 RECORD，避免 uv 每次运行都重装；不修改动态库。

依赖采用 `link-mode = "copy"`，补丁不会污染 uv 缓存。重建环境或重装 Transformers 后重新执行补丁；普通 `uv sync --locked` 保留已应用的补丁。

日常用 `uv run --locked python ...` 运行命令，无需手工激活虚拟环境。正常安装不运行 `uv lock --upgrade`，保持当前基线。

### 验证

先检查锁文件和安装状态，再确认官方服务脚本可以导入（`--help` 不加载权重或启动服务）：

```bash
uv sync --locked --check
uv run --locked python third_party/openpi/scripts/serve_policy.py --help
```

以下命令检查官方代码来源、π0.5 配置、补丁、GPU BF16 运算与 JAX CPU 运算，不加载模型：

```bash
uv run --locked python - <<'PY'
from pathlib import Path
import jax
import jax.numpy as jnp
import torch
import openpi
import openpi_client
from openpi.policies import policy_config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.training.config import get_config
from transformers.models.siglip import check

root = Path.cwd()
assert Path(openpi.__file__).resolve().is_relative_to(root / "third_party/openpi")
assert Path(openpi_client.__file__).resolve().is_relative_to(root / "third_party/openpi/packages/openpi-client")
assert get_config("pi05_libero").model.pi05
assert check.check_whether_transformers_replace_is_installed_correctly()
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
x = torch.ones((32, 32), dtype=torch.bfloat16, device="cuda")
y = x @ x
assert y.dtype == torch.bfloat16 and torch.isfinite(y).all().item()
assert (y == 32).all().item()
assert jax.default_backend() == "cpu"
assert float(jnp.sum(jnp.ones((4,)))) == 4
print("PASS: official imports, pi05_libero, Transformers patch, GPU BF16, JAX CPU")
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(), "JAX:", jax.devices())
PY
```

JAX 提示未安装 CUDA 版 jaxlib、回退到 CPU 属于预期行为。需要关闭该提示时，在运行命令前设置 `JAX_PLATFORMS=cpu`。

本节仅验证基础推理环境，权重准备与加载检查见 [权重文档](weights.md)。

### 与官方依赖声明的差异

覆盖项集中在根目录 `pyproject.toml`，不修改子模块，遵循 [uv 根项目依赖覆盖规则](https://docs.astral.sh/uv/reference/settings/#override-dependencies)。

- **PyTorch**：官方固定 2.7.1；Thor 使用官方 cu130 索引的 2.9.1，配套 torchvision 0.24.1。
- **JAX**：移除官方 `cuda12` extra，保留 CPU 0.5.3；沿用 OpenPI 对 `ml-dtypes==0.4.1`、`tensorstore==0.1.74` 的覆盖。
- **ALOHA**：排除 `gym-aloha`，不属于当前 π0.5 推理范围。
- **OpenCV**：用 `opencv-python-headless==4.11.0.86` 提供 `cv2`，排除图形版 `opencv-python`，避免两个发行包覆盖同一模块。

`uv pip check` 仍会按 OpenPI 原始包元数据报告三项差异：缺少 `gym-aloha`、缺少 `opencv-python`、torch 不等于 2.7.1。这三项对应上述显式适配，不代表该检查全绿；如出现其他差异，应单独排查。环境验收结合 `uv sync --locked --check` 与上面的实际运行检查。

## optimized 推理环境

`envs/optimized/` 是独立的完整 uv 项目：`pyproject.toml` 声明依赖与来源，`uv.lock` 锁定版本，`.python-version` 固定 Python 3.12.14，安装产物位于该目录的 `.venv/`。与 baseline 共用仓库源码、模型权重和数据，第三方依赖分别安装，不设置跨环境 `PYTHONPATH`。

baseline 和 optimized 均使用 PyTorch **2.9.1+cu130**，并声明 Ninja、QuACK、FlashAttention 和 CuTe DSL。baseline 锁定 Triton **3.5.1**；为使用 SM110 的 MMA v5，optimized 显式依赖 Triton **3.7.1**，覆盖 PyTorch 的版本约束。完整依赖见 [optimized 项目配置](../envs/optimized/pyproject.toml)和[锁文件](../envs/optimized/uv.lock)。

从仓库根目录安装并应用同一份补丁：

```bash
uv sync --locked --project envs/optimized
uv run --locked --project envs/optimized python scripts/patch_env.py
uv sync --locked --check --project envs/optimized
```

首次安装可能因 cuSPARSELt 原始标签而重装一次；补丁完成后同步检查应为 `Would make no changes`。与 baseline 一样使用 `link-mode = "copy"`，补丁只修改所选环境。

optimized 的阶段测试和推理服务统一使用 `uv run --locked --project envs/optimized python ...`。阶段测试命令见 [optimized 阶段测试](usage.md#optimized-阶段测试)。LIBERO 客户端仍在 `envs/libero` 环境运行，通过 WebSocket 连接 optimized 服务。

`uv pip check --python envs/optimized/.venv/bin/python` 会报告 baseline 已说明的三项 OpenPI 差异，以及 PyTorch 要求 Triton 3.5.1 而实际为 3.7.1，共四项；其他差异需排查。当前验证范围为 eager 推理、定制算子与三阶段融合 CUDA Graph，`torch.compile` 尚未验收；现有编译辅助代码中的 `get_ptxas()` 在新版需要传入架构参数，启用 compile 模式前需适配并单独验证。

## LIBERO 仿真环境

`envs/libero/pyproject.toml` 声明仿真运行依赖及本地源码路径，`uv.lock` 锁定完整依赖，`.python-version` 固定 Python 3.11.14。LIBERO 使用 `third_party/libero`，客户端使用 `third_party/openpi/packages/openpi-client`，均以 editable 方式安装。

| 组件 | 固定版本 / 用途 |
| --- | --- |
| robosuite / MuJoCo | 1.4.1 / 2.3.7 |
| NumPy / Numba | 1.26.4 / 0.61.2 |
| PyTorch | 2.5.1，aarch64 CPU 版，用于读取 LIBERO 初始状态等仿真侧功能 |
| imageio / imageio-ffmpeg | 2.37.0 / 0.6.0，视频写入；后者自带 aarch64 FFmpeg |

此环境不安装 OpenPI 模型包、Transformers 或 CUDA PyTorch。MuJoCo 通过 EGL 使用 Thor GPU 渲染，与仿真环境的 CPU PyTorch 无关。

LIBERO 的 `setup.py` 未声明仿真运行依赖，因此这里显式管理运行所需的依赖，未整体安装其训练用 `requirements.txt`。这些版本以此前验证过的组合为基础，并已在当前 LIBERO 子模块上完成下述检查。

### 安装

```bash
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.11.14
uv sync --locked --project envs/libero
uv pip check --python envs/libero/.venv/bin/python
```

初始化项目内的 LIBERO 资源路径；移动仓库后重新执行此步骤：

```bash
uv run --locked --project envs/libero python - <<'PY'
from pathlib import Path
import yaml

root = Path.cwd()
base = root / "third_party/libero/libero/libero"
config = root / ".cache/libero"
(config / "datasets").mkdir(parents=True, exist_ok=True)
paths = {
    "benchmark_root": str(base),
    "bddl_files": str(base / "bddl_files"),
    "init_states": str(base / "init_files"),
    "assets": str(base / "assets"),
    "datasets": str(config / "datasets"),
}
(config / "config.yaml").write_text(yaml.safe_dump(paths))
PY
```

任务、初始状态和场景资产来自子模块，不需要下载训练数据集。这里的 `datasets` 目录只是供 LIBERO 路径配置使用的空目录。

### 运行设置

当前 `scripts/libero_{export,episode,benchmark}.py` 均会通过 `libero_utils.py` 自动初始化项目路径和 EGL，使用方式见 [脚本文档](usage.md)。下面的手工路径初始化和环境变量设置用于直接运行官方接口及本页环境检查。

在运行仿真的终端中，从仓库根目录设置：

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$PWD/.cache/libero"
export PYTHONPATH="$PWD/third_party/libero${PYTHONPATH:+:$PYTHONPATH}"
```

这些变量只作用于当前终端。当前 LIBERO 的 editable 安装仍需补充源码导入路径，`PYTHONPATH` 的设置沿用 [OpenPI 官方 LIBERO 示例](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md)。项目配置写入 `.cache/libero/config.yaml`，不使用全局 `~/.libero`。

后续仿真脚本使用 `uv run --locked --project envs/libero python ...`。正常安装和运行使用已有锁文件，不执行依赖升级。

### 验证

先检查同步状态；预期返回 `Would make no changes`：

```bash
uv sync --locked --check --project envs/libero
```

执行下面的环境检查前，先完成上面的路径初始化和运行设置。它使用 `libero_spatial` 的任务 0、初始状态 0、种子 7，检查恢复状态、双相机、动作执行和视频编解码；不加载模型。

```bash
mkdir -p temp
uv run --locked --project envs/libero python - <<'PY'
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from OpenGL import GL
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
task = suite.get_task(0)
initial_state = suite.get_task_init_states(0)[0]
env = OffScreenRenderEnv(
    bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
    camera_heights=256, camera_widths=256,
)
video = Path("temp/libero-env-check.mp4")
try:
    env.seed(7)
    env.reset()
    observation = env.set_init_state(initial_state)
    np.testing.assert_allclose(env.get_sim_state(), initial_state, rtol=0, atol=1e-10)
    print("Initial state 0 restored: PASS", flush=True)

    cameras = ("agentview_image", "robot0_eye_in_hand_image")
    for name in cameras:
        pixels = observation[name]
        assert pixels.shape == (256, 256, 3) and pixels.dtype == np.uint8
        assert pixels.std() > 0
        print(f"{name}: {pixels.shape}, {pixels.dtype}, std={pixels.std():.2f}", flush=True)
    print("OpenGL vendor:", GL.glGetString(GL.GL_VENDOR), flush=True)
    print("OpenGL renderer:", GL.glGetString(GL.GL_RENDERER), flush=True)

    start = observation["robot0_eef_pos"].copy()
    with imageio.get_writer(video, fps=20, codec="libx264") as writer:
        writer.append_data(np.concatenate([observation[name][::-1, ::-1] for name in cameras], axis=1))
        for step in range(24):
            action = [0.0 if step < 10 else 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
            observation, reward, done, info = env.step(action)
            assert np.isfinite(observation["robot0_eef_pos"]).all()
            writer.append_data(np.concatenate([observation[name][::-1, ::-1] for name in cameras], axis=1))
    print("Executed 24 actions; end-effector displacement:", np.linalg.norm(observation["robot0_eef_pos"] - start), flush=True)

    env.set_init_state(initial_state)
    np.testing.assert_allclose(env.get_sim_state(), initial_state, rtol=0, atol=1e-10)
    print("Initial state restored again after stepping: PASS", flush=True)
finally:
    env.close()

with imageio.get_reader(video) as reader:
    assert reader.count_frames() == 25
    assert reader.get_data(0).shape == (256, 512, 3)
print("Dual-camera MP4 encode/decode: PASS (25 frames, 512x256)", flush=True)
print("LIBERO environment smoke check: PASS", flush=True)
PY
```

检查通过后即确认初态恢复、双相机 `256×256×3 uint8` EGL 渲染、24 步动作执行与 `512×256` MP4 编解码均正常工作。

临时视频位于 `temp/libero-env-check.mp4`，仅用于环境检查，不是模型闭环 episode。Numba 初次编译会增加启动时间；本次运行出现的 robosuite 私有 macro 提示、Gym 维护提示和 `torch.load` FutureWarning 未阻止上述检查。官方子模块及根目录推理环境配置保持原样。

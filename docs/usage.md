# 脚本使用

先按 [环境文档](environment.md) 安装对应的 uv 环境：观测导出与 LIBERO 评测使用 `envs/libero`，baseline 推理使用根目录环境，optimized 推理使用 `envs/optimized`，NVIDIA TensorRT 推理使用 `envs/nvidia`。下面的命令从仓库根目录执行。

## LIBERO 观测导出

- `scripts/libero_utils.py` 提供 `create_env()`、`reset_env()`、`build_observation()`，共用环境创建、初始状态恢复和官方观测转换。`create_env()` 返回环境、任务文本及该任务的初始状态集合；稳定等待由调用方执行。
- `scripts/libero_export.py` 选择固定任务和初始状态，执行稳定等待，保存一份 NPZ 输入。脚本在创建环境时自动配置 EGL、项目内 LIBERO 路径和 `.cache/libero/config.yaml`，无需手工设置环境变量。

执行流程（复用 `libero_utils.py`）：

```text
create_env() 选择任务 → reset_env() 恢复初始状态
→ 执行 settle_steps 次固定动作
→ build_observation() 整理图像、状态及任务文本
→ 保存一份观测 NPZ → 退出
```

这一过程只推进仿真并采集观测，不调用模型推理。

```bash
uv run --locked --project envs/libero python scripts/libero_export.py \
  --suite libero_spatial \
  --task-id 0 \
  --init-state-id 0 \
  --seed 7 \
  --settle-steps 10 \
  --output temp/libero_spatial_task0_init0_seed7.npz
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--output` | 必填 | 输出文件路径；自动创建父目录，不覆盖已有文件 |
| `--suite` | `libero_spatial` | 官方任务套件名称 |
| `--task-id` | `0` | 任务编号，从 0 开始；固定使用官方任务顺序 0 |
| `--init-state-id` | `0` | 该任务的初始状态编号，从 0 开始 |
| `--seed` | `7` | NumPy 与仿真种子 |
| `--settle-steps` | `10` | 采集前执行的稳定等待动作数，使用官方 `[0, 0, 0, 0, 0, 0, -1]` |

下面列出四个常用任务集合的特点及参数范围，已按当前固定的 LIBERO 版本 `8f1084e` 核对。所有编号从 **0** 开始，范围包含两端。

| `--suite` | 任务特点 | `--task-id` 范围 | `--init-state-id` 范围 |
| --- | --- | --- | --- |
| `libero_spatial` | 侧重空间关系，例如找到盘子旁边、柜子上面的物体并操作 | `0～9`（10 个任务） | `0～49`（每个任务 50 个初始状态） |
| `libero_object` | 侧重不同操作对象，例如把牛奶、番茄酱等不同物体放进篮子 | `0～9`（10 个任务） | `0～49`（每个任务 50 个初始状态） |
| `libero_goal` | 侧重不同操作目标，例如打开抽屉、把碗放到炉子上 | `0～9`（10 个任务） | `0～49`（每个任务 50 个初始状态） |
| `libero_10` | 包含更长的组合任务，例如把物体放入抽屉后再关上抽屉 | `0～9`（10 个任务） | `0～49`（每个任务 50 个初始状态） |

`--task-id` 在所选 `--suite` 内编号；不同集合中的任务 0 不是同一个任务。`--init-state-id` 则选择该任务的一份官方初始仿真状态：任务目标不变，起始场景可以不同，例如物体的位置、朝向不同。它不由 `--seed` 决定。

例如，`--suite libero_spatial --task-id 0 --init-state-id 0` 表示：选择“拿起盘子和烤盅之间的黑碗，把它放到盘子上”这个任务，并恢复它的第一个官方初始状态。

查看全部参数：

```bash
uv run --locked --project envs/libero python scripts/libero_export.py --help
```

## 导出数据结构

NPZ 只包含以下四项，直接对应官方 `policy.infer()` 的输入；没有 batch 维度。

| 字段 | 形状 / 类型 | 内容 |
| --- | --- | --- |
| `observation/image` | `(224, 224, 3)` / `uint8` | 主相机 RGB 图像 |
| `observation/wrist_image` | `(224, 224, 3)` / `uint8` | 手腕相机 RGB 图像 |
| `observation/state` | `(8,)` / `float64` | 末端位置 3 维、轴角姿态 3 维、夹爪关节位置 2 维 |
| `prompt` | `()` / Unicode 字符串 | 任务文本 |

图像从 256×256 仿真画面按官方方式旋转 180°、等比例缩放并填充到 224×224。状态尚未归一化，后续由官方 policy 处理。文件不包含模型动作或采样噪声。

读取时把 `prompt` 的零维数组转换为 Python 字符串，即可得到推理输入：

```python
import numpy as np

with np.load("dataset/pi05_libero/libero_spatial/task_00/observation.npz", allow_pickle=False) as data:
    observation = {key: data[key] for key in data.files}
observation["prompt"] = observation["prompt"].item()
```

推理和延迟示例直接读取[仓内固定观测](../dataset/pi05_libero/README.md)。上面的导出命令写到 `temp/`，便于与固定样本逐字段比较。


## π0.5 推理与服务

`scripts/infer.py` 复用 OpenPI 的模型加载、输入预处理、动作后处理和 WebSocket 协议。固定使用 `pi05_libero` 配置与 CUDA；baseline 使用官方 BF16 精度策略（部分参数保留 FP32），关闭 `torch.compile`，以 eager 方式运行；optimized 直接调用 FP8 / FP8+NVFP4 优化 kernel，不区分 eager/compile 模式。先按 [权重文档](weights.md) 准备转换后的 PyTorch 权重及归一化资产。

| 入口 | 功能 | 运行环境 |
| --- | --- | --- |
| `direct` | 加载模型，从 NPZ 读取一份观测，推理一次后退出 | 对应推理环境 |
| `serve` | 加载一次模型，持续接收观测并返回动作；按 Ctrl+C 停止 | 对应推理环境 |
| `client` | 读取 NPZ，向服务请求一次推理，接收动作后退出 | 根目录或 LIBERO 独立 uv 环境 |

三个入口都不执行仿真动作。下面的 `libero_episode.py` 负责执行动作、更新观测和判断任务是否结束。

`direct`、`serve` 默认使用 `--backend baseline`（原 `PI0Pytorch`）；optimized 运行时同时使用 `--project envs/optimized` 和 `--backend optimized`，切换环境及模型实现 `optimized/model.py` 的 `OptimizedPI0Pytorch`。两者复用同一份权重、预处理和后处理。optimized 默认使用 fast-infer，以轻量对象替代 Observation 的 dataclass 类型检查；采样与模型计算不变。TensorRT 使用 `envs/nvidia` 和 `--backend tensorrt --engine PATH`，详见 [NVIDIA TensorRT FP8](#nvidia-tensorrt-fp8)。客户端及 LIBERO 评测脚本的后端由 `serve` 端选择。

默认启动三图 FP8 融合单图服务（`IMAGE_COUNT=3`、`PRECISION=fp8`、`FUSED_GRAPH=1`）；如需启用两图模式（跳过第三路占位图，前缀 712 token）、切换 FP8+NVFP4（`PRECISION=nvfp4`：`encode` 保持 FP8，`prefill` FFN 与 `denoise` 全部线性投影走 W4A4 NVFP4）或切换 PyTorch reference，在同一条启动命令前设置对应环境变量。LIBERO 客户端继续发送主相机和腕部图像：

```bash
# 三图 FP8 服务（默认）
uv run --locked --project envs/optimized python scripts/infer.py serve --backend optimized
# 两图 FP8 服务
IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/infer.py serve --backend optimized
# 两图 FP8+NVFP4 服务（最低延迟）
PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/infer.py serve --backend optimized
```

验证 optimized 服务时，按[固定种子闭环测试](#optimized-固定种子闭环测试)启动服务端和客户端。完整环境变量见 [optimized 阶段测试](#optimized-阶段测试)。

### 直接推理

```text
加载模型 → 读取观测 NPZ → 官方预处理 → 模型推理 → 官方动作后处理
→ 检查结果、可选保存动作 NPY → 退出
```

```bash
uv run --locked python scripts/infer.py direct \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --output data/actions_direct.npy
```

### 通过 WebSocket 推理

```text
serve：加载一次模型 → 等待观测 → 推理并返回动作 → 继续等待下一次请求
client：读取观测 NPZ → 发送给 serve → 接收动作 → 检查、可选保存 NPY → 退出
```

终端 1 启动服务：

```bash
uv run --locked python scripts/infer.py serve --host 127.0.0.1 --port 8000
```

终端 2 使用 LIBERO 独立环境发送观测：

```bash
uv run --locked --project envs/libero python scripts/infer.py client \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --output data/actions_client.npy \
  --host 127.0.0.1 --port 8000
```

客户端只导入 NumPy、命令行及官方客户端依赖，不加载模型。服务的默认地址只接受本机连接；客户端结束后服务继续运行，供下一次请求复用。

### 参数与输出

| 参数 | 适用入口 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--observation` | `direct`、`client` | 必填 | `libero_export.py` 导出的观测 NPZ，含双相机图像、机器人状态和任务文本 |
| `--output` | `direct`、`client` | 不保存文件 | 动作 NPY 的保存路径；自动创建父目录，不覆盖已有文件 |
| `--checkpoint` | `direct`、`serve` | `checkpoints/pi05_libero_pytorch` | 包含模型权重（`*_opt.safetensors` 或 `model.safetensors`）和归一化 `assets/` 的目录 |
| `--backend` | `direct`、`serve` | `baseline` | `baseline`、`optimized` 或 `tensorrt`，选择模型实现 |
| `--engine` | `direct`、`serve` | 不指定 | TensorRT engine 路径；仅 `tensorrt` 后端使用且必填 |
| `--host` | `serve`、`client` | `127.0.0.1` | 服务绑定地址或客户端连接的服务地址 |
| `--port` | `serve`、`client` | `8000` | 服务与客户端使用的同一个 WebSocket 端口 |

`direct`、`client` 检查动作形状为 `(10, 7)` 且全部有限，打印数据类型、数值范围、第一步动作和完整调用耗时。这里的 10 是一次返回的动作步数；模型内部也默认迭代采样 10 次，两者与导出时的 `--settle-steps` 无关。保存的 NPY 仅包含经过官方反归一化的动作数组，可用 `np.load(path, allow_pickle=False)` 读取。再次运行示例时更换输出文件名，或省略 `--output`。

调用耗时包含官方预处理、模型计算和后处理，客户端还包含通信时间；不包含模型加载、文件读取或写入。首次调用包含运行时初始化影响，不能直接作为稳定性能基线。精度沿用官方混合精度策略，最终动作数组的 dtype 不等于模型主体的计算精度。

模型采样使用随机噪声，因此直接推理与服务调用即使读取同一观测，也不保证逐值相同。数值对照需要同时固定观测和采样噪声；正常入口沿用官方随机采样。

查看入口参数，例如：

```bash
uv run --locked python scripts/infer.py direct --help
```

## LIBERO 单 episode 闭环

`scripts/libero_episode.py` 在 LIBERO 独立环境中运行。它复用 `libero_utils.py` 的任务创建、初始状态恢复和观测转换，通过官方 WebSocket 客户端连接模型服务。核心函数 `run_episode(policy, output_dir, ...)` 接收客户端，保存一次运行并返回结果字典。批量评测可通过 `task_env` 传入 `create_env()` 的返回值来复用环境，并由调用方负责关闭环境；单 episode 命令保持原有行为。

先在一个终端启动上文的 `infer.py serve`，再在另一个终端运行：

```bash
uv run --locked --project envs/libero python scripts/libero_episode.py \
  --suite libero_spatial \
  --task-id 0 \
  --init-state-id 0 \
  --seed 7 \
  --output-dir data/episodes/spatial_task0_init0_seed7 \
  --save-observations
```

闭环执行流程：

```text
连接模型服务 → 创建环境、恢复初始状态 → 记录初始帧
  ↓
执行并记录 settle_steps 次固定动作
  ↓
构造当前观测 → 请求模型预测 10 步动作
  ↓
逐步执行前 replan_steps 步，每步更新观测、记录动作和画面、检查成功与步数上限
  ├─ 已成功或达到上限：保存结果并退出
  └─ 尚未结束：用最新观测回到模型请求，开始下一轮
```

默认 `replan_steps=5` 表示每执行 **5 个控制步**后重新请求一次推理，不是请求 5 次推理。每次预测的后 5 步不执行；若提前成功或达到上限，本轮已选动作也会提前停止。

### 参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--output-dir` | 必填 | 本次运行的新目录；拒绝覆盖已有目录 |
| `--suite` | `libero_spatial` | 任务集合，常用集合及编号范围见前文 |
| `--task-id` | `0` | 官方任务顺序 0 中的任务编号 |
| `--init-state-id` | `0` | 该任务的官方初始状态编号 |
| `--seed` | `7` | 仿真随机种子；不控制服务端模型采样噪声 |
| `--settle-steps` | `10` | 模型接管前执行的固定动作数，可设为 0 |
| `--replan-steps` | `5` | 每次预测后执行的动作数，范围为 `1～10` |
| `--max-steps` | 按集合确定 | 最大模型控制步数，至少为 1，不包含稳定等待步数 |
| `--save-observations` | 关闭 | 开启后保存逐步观测，供离线推理回放 |
| `--save-video` / `--no-save-video` | 开启 | 默认录制双相机 `episode.mp4`；传 `--no-save-video` 跳过 H.264 编码，仅保留 `result.json` 与 `actions.npz` |
| `--host` / `--port` | `127.0.0.1` / `8000` | 模型服务地址和端口 |

默认最大控制步数沿用 OpenPI 示例：

| 任务集合 | 最大模型控制步数 |
| --- | --- |
| `libero_spatial` | 220 |
| `libero_object` | 280 |
| `libero_goal` | 300 |
| `libero_10` | 520 |

任务成功时立即结束，成功条件由 LIBERO 判定；达到上限时以 `max_steps` 结束。异常或 Ctrl+C 会保留已完成的记录并释放仿真与视频资源。episode 退出不会停止模型服务。同一仿真种子不保证整条模型轨迹逐值相同，因为正常服务仍使用随机采样。

### 输出结构

| 文件 | 内容 |
| --- | --- |
| `result.json` | 任务、初始状态、种子、参数、任务文本、成功与否、停止原因、步数、请求次数、视频帧数和总耗时 |
| `actions.npz` | `actions` 数组，形状 `(N, 7)`；依次保存实际发送给仿真的动作，包括稳定等待动作 |
| `episode.mp4` | 仅开启 `--save-video`（默认）时保存：完整双相机视频，左侧主相机、右侧手腕相机，分辨率 512×256、20 FPS |
| `observations.npz` | 仅开启 `--save-observations` 时保存，包含逐步模型观测和任务文本 |

`result.json` 中 `stop_reason` 为 `success`、`max_steps`、`error` 或 `interrupted`。`actions.npz` 的 `N` 是实际执行的总动作数：

```text
N = settle_steps_executed + model_steps = total_steps
```

`model_steps` 只统计实际执行的模型动作步数，不是推理次数或预测动作总数。数组前 `settle_steps_executed` 行是固定等待动作，之后是模型动作；未执行的预测动作不保存。例如，等待 10 步后执行了 12 步模型动作，则形状为 `(22, 7)`；在 `replan_steps=5` 时，三次推理分别执行 5、5、2 步，而非保存全部 30 步预测。

动作记录保留实际发送给 `env.step()` 的控制指令，不额外裁剪；仿真内部的控制缩放由 LIBERO/robosuite 处理。

正常完成时，若执行了 `N` 个动作，视频及观测轨迹包含 `N+1` 帧，覆盖初始帧、所有稳定等待帧和每次动作后的画面（包含终止帧）。视频按仿真时间播放，不重复插入模型推理等待期间的画面。

可选观测轨迹的格式为：

| 字段 | 形状 / 类型 |
| --- | --- |
| `observation/image` | `(N+1, 224, 224, 3)` / `uint8` |
| `observation/wrist_image` | `(N+1, 224, 224, 3)` / `uint8` |
| `observation/state` | `(N+1, 8)` / `float64`，尚未归一化 |
| `prompt` | `()` / Unicode 字符串，整条轨迹共用 |

对应关系为 `observation[i] → actions[i] → observation[i+1]`。轨迹用于离线模型输入回放，不包含恢复完整物理仿真所需的状态。抽取其中一帧保存为普通观测 NPZ 后，即可交给 `infer.py direct` 或 `client`：

```python
from pathlib import Path
import numpy as np

trajectory = Path("data/episodes/spatial_task0_init0_seed7/observations.npz")
frame = 10  # 默认稳定等待结束后的第一份模型输入
with np.load(trajectory, allow_pickle=False) as data:
    observation = {key: data[key][frame] for key in (
        "observation/image", "observation/wrist_image", "observation/state",
    )}
    observation["prompt"] = data["prompt"].item()
np.savez_compressed("data/episode_observation.npz", **observation)
```

## LIBERO 成功率评测

`scripts/libero_benchmark.py` 复用 `run_episode()` 批量运行任务，使用一条 `tqdm` 进度条显示已完成 episode 数、当前任务/初始状态、已用时间与预计剩余时间，结束后打印集合成功率。ETA 根据实际耗时动态估算，不同任务提前成功的步数不同，因此只作参考。

```text
单进程默认（--workers 1）：
连接一次模型服务 → 选择任务集合 → 为一个任务创建一次仿真环境
→ 依次恢复指定初始状态、调用 run_episode() → 更新计数和进度条
→ 关闭该任务环境、进入下一个任务 → 打印集合成功率并保存汇总
```

设置 `--workers N`（`N > 1`）时，父进程通过 `spawn` 启动 `N` 个独立仿真 worker 进程并按最长套件优先动态派发 40 个 `(suite, task_id)` 任务，各 worker 共用同一个 WebSocket 模型服务并实时回传每局结果。

默认沿用官方示例的评测设置：每集合 10 个任务、每任务 50 个初始状态，等待 10 步、每次执行 5 步后重新规划；最大控制步数见前文。每个任务设置一次仿真种子并复用环境，初始状态依次为 `0～49`。正常服务仍使用随机采样。

先启动 `infer.py serve`。完整评测 Spatial（500 个 episode）：

```bash
uv run --locked --project envs/libero python scripts/libero_benchmark.py \
  --suites libero_spatial \
  --output-dir data/benchmarks/libero_spatial_seed7
```

小范围检查两个任务，每任务两个初始状态（共 4 个 episode）：

```bash
uv run --locked --project envs/libero python scripts/libero_benchmark.py \
  --suites libero_spatial \
  --task-ids 0 1 \
  --num-trials 2 \
  --output-dir data/benchmarks/smoke
```

省略 `--suites` 则运行四个集合，共 2000 个 episode（默认单进程串行且逐局录视频）：

```bash
uv run --locked --project envs/libero python scripts/libero_benchmark.py \
  --output-dir data/benchmarks/all_suites_seed7
```

全量 2000 局快速成功率评测（跳过 MP4 编码并启用 4 进程并发共享同一推理服务，约可提速 4×；建议启动并发评测前先运行一次 `infer.py client` 预热服务以完成首次 JIT 编译）：

```bash
uv run --locked --project envs/libero python scripts/infer.py client \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz

uv run --locked --project envs/libero python scripts/libero_benchmark.py \
  --output-dir data/benchmarks/all_suites_seed7 \
  --workers 4 --no-save-video
```

### 参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--output-dir` | 必填 | 本次评测的新目录，不覆盖已有目录 |
| `--suites` | 四个集合 | 可选择一个或多个：`libero_spatial`、`libero_object`、`libero_goal`、`libero_10` |
| `--task-ids` | `0～9` 全部 | 每个所选集合中要运行的任务编号，可传多个，不可重复 |
| `--num-trials` | `50` | 每任务的初始状态数，范围 `1～50`；设为 N 时运行初始状态 `0～N-1` |
| `--seed` | `7` | 每个任务的仿真种子，不控制服务端模型采样噪声 |
| `--host` / `--port` | `127.0.0.1` / `8000` | 模型服务地址和端口 |
| `--save-video` / `--no-save-video` | 开启 | 是否逐局录制 `episode.mp4`；传 `--no-save-video` 跳过 H.264 编码，仅保留 `result.json` 与 `actions.npz` |
| `--workers` | `1` | 并行 LIBERO 仿真 worker 进程数，共用同一模型服务；`1` 为单进程串行，多核全量评测推荐 `4`（为推理服务与 EGL 调度留足余量） |

### 结果与统计口径

每个 episode 沿用单次闭环的结果、动作和可选双相机视频（`--no-save-video` 时不生成 `episode.mp4`）；默认不保存完整观测轨迹。目录按任务和初始状态区分：

```text
output_dir/
  summary.json
  libero_spatial/
    task_00/
      init_00/
        result.json
        actions.npz
        episode.mp4      # 仅 --save-video（默认）时生成
      init_01/...
    task_01/...
```

`summary.json` 每完成一个 episode 原子更新一次，记录评测参数（含 `save_video`、`workers`）、计划/完成数量、总计及各任务/集合的成功次数和成功率。`success_rate` 使用百分数（0～100）；成功以 LIBERO 判定为准，达到控制步数上限记为失败。

- 集合成功率 = 该集合成功次数 / 完成次数 × 100%。完整集合应完成 500 次。
- 只选择部分任务或少于 50 个初始状态时，结果标记为 `subset`，不作为完整集合得分。
- 四个集合均完整评测后，才打印 `Average`：四个集合成功率的算术平均。
- 异常立即中止，保留已有产物及汇总；`status` 标记为 `error` 或 `interrupted`，不把未完成评测打印为最终成绩。

成功结束时 `status=complete`。默认单进程串行执行（`--workers 1`）；指定 `--workers N` 时基于 `spawn` 启动独立仿真进程，按最长套件（`libero_10`）优先动态派发 40 个相互独立的 `(suite, task_id)` 任务，共享同一 WebSocket 服务（服务端单线程事件循环串行执行 GPU 推理），不改变仿真器物理、重置或随机种子口径。评测不自动重试失败 episode，不提供断点续跑；再次运行应使用新的输出目录。查看所有参数：

```bash
uv run --locked --project envs/libero python scripts/libero_benchmark.py --help
```

### optimized 固定种子闭环测试

每种图像数、精度或阶段实现使用新服务进程和独立结果目录。通过 `IMAGE_COUNT`、`PRECISION`、`STAGE_IMPL`（及可选单段覆盖变量）指定待测配置；终端 1 加载模型后用 `torch.manual_seed(7)` 固定模型采样种子，再启动 WebSocket 服务（以下以三图 FP8 `opt_implement` 为例，测两图或 NVFP4 时设置 `IMAGE_COUNT=2`、`PRECISION=nvfp4`）。

```bash
IMAGE_COUNT=3 STAGE_IMPL=opt_implement uv run --locked --project envs/optimized python - <<'PYTHON'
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

终端 2 用 `--seed 7` 固定仿真种子，只运行 `libero_spatial/task_00/init_00`。每次使用新的输出目录。

```bash
uv run --locked --project envs/libero python scripts/libero_benchmark.py \
  --suites libero_spatial --task-ids 0 --num-trials 1 --seed 7 \
  --output-dir data/benchmarks/spatial_task0_optimized
```

检查输出目录的 `summary.json`，单次验收应满足 `status=complete`、`completed=1`、`successes=1`。再核对 `libero_spatial/task_00/init_00/result.json` 中的 `model_steps`，应与上一版无明显偏差。

## π0.5 延迟测试

`scripts/infer_latency.py` 测量 `policy.infer()` 的端到端及五阶段延迟。使用对应推理环境、已转换的 PyTorch 权重及仓内固定观测 NPZ；文件读取、模型加载和预热（含首次编译）不计入结果。

`--backend` 选择模型实现。`--mode` 仅适用于 baseline，省略时使用 eager；compile 使用 `max-autotune`，并保留 BF16 中间舍入（`emulate_precision_casts=True`），输出仍可能与 eager 有差异。optimized 和 tensorrt 均不传 `--mode`，显式传入会报错。optimized 日志显示实际阶段实现、图像数、精度与 CUDA Graph 模式：全 FP8 标记为 `FP8_mixed`，启用 NVFP4 时标记为 `FP8+NVFP4`，全 reference 标记为 `selective_BF16/FP32`；三阶段融合单图标记为 `graph=fused`，否则为 `graph=per_stage`。

下面默认测试 baseline，依次运行两种模式，避免并发：

```bash
uv run --locked python scripts/infer_latency.py \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --mode eager --log temp/infer-latency-eager.log

uv run --locked python scripts/infer_latency.py \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --mode compile --log temp/infer-latency-compile.log
```

optimized 使用独立环境，不传 `--mode`（默认 `PRECISION=fp8`、`IMAGE_COUNT=3`、`FUSED_GRAPH=1`）：

```bash
# FP8 三图（默认）
uv run --locked --project envs/optimized python scripts/infer_latency.py \
  --backend optimized \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --log temp/infer-latency-optimized-fp8-img3.log

# FP8+NVFP4 两图
PRECISION=nvfp4 IMAGE_COUNT=2 uv run --locked --project envs/optimized python scripts/infer_latency.py \
  --backend optimized \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --log temp/infer-latency-optimized-nvfp4-img2.log
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--mode` | 不指定 | 仅适用于 baseline：省略时使用 `eager`，也可选 `compile`（`max-autotune`，保留 BF16 中间舍入）；optimized 和 tensorrt 不传此参数 |
| `--backend` | `baseline` | `baseline`、`optimized` 或 `tensorrt`，选择模型实现 |
| `--engine` | 不指定 | TensorRT engine 路径；仅 `tensorrt` 后端使用且必填 |
| `--checkpoint` | `checkpoints/pi05_libero_pytorch` | 权重与归一化资产目录 |
| `--observation` | `dataset/pi05_libero/libero_spatial/task_00/observation.npz` | 默认固定观测；可指定其他 NPZ |
| `--warmup` | `50` | E2E 预热次数，包含首次调用 |
| `--iterations` | `200` | E2E 测量次数 |
| `--breakdown-iterations` | `50` | 分段测量次数，另预热 10 次；设为 `0` 时仅测 E2E |
| `--log` | 不保存 | 同时写入一个新日志文件，不覆盖已有文件 |

输出 `policy_e2e`、五阶段（输入预处理、GPU 输入准备、模型推理、输出转 CPU、输出后处理）及 `breakdown_total` 的 N、mean、P50、P95、std，单位 ms。五阶段之和为 `breakdown_total`；由于分段增加同步，可能与独立测量的 E2E 不同。

查看全部参数：

```bash
uv run --locked python scripts/infer_latency.py --help
```

## π0.5 模型内部分阶段延迟

`scripts/model_latency.py` 每轮调用 `policy.infer()`，仅测量其中 `policy._sample_actions` 的延迟。默认 `--backend baseline`，支持 eager / compile 的总延迟与四阶段拆分；TensorRT 仅支持总延迟，需指定 `--backend tensorrt --engine PATH --breakdown-iterations 0`，保留默认 `--mode eager`。Policy 预处理、输入/输出搬运、后处理、加载和预热均不计时。optimized 模型使用下方的独立入口。

```bash
uv run --locked python scripts/model_latency.py \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --mode eager --log temp/model-latency-eager.log
uv run --locked python scripts/model_latency.py \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --mode compile --log temp/model-latency-compile.log
```

两种模式串行运行，compile 设置与上文相同。参数沿用上文延迟脚本：`--warmup 50`、`--iterations 200`、`--breakdown-iterations 50`（额外预热 10 次；设为 0 只测总延迟），以及 `--checkpoint`、`--observation`、`--log`。日志不覆盖已有文件。

| 阶段 | 内容 |
| --- | --- |
| `prepare` | 噪声生成与模型内部观测整理 |
| `encode` | 图像编码（含占位图）、文本 embedding 与 token 拼接 |
| `prefill` | mask、位置编号及 prefix KV cache 生成 |
| `denoise` | 全部 10 次去噪、Euler 更新和循环控制 |

输出独立测量的 `model_total`、四阶段及 `breakdown_total` 的 N、mean、P50、P95（ms），以及分段总均值相对模型总均值的变化。与 `infer_latency.py` 一致，在计时边界同步 CUDA 后读取 CPU 时钟；阶段之和对应 `breakdown_total`。

阶段同步会增加开销，compile 分段插桩还会改变编译边界，可能影响融合和数值舍入；原始路径的性能以 `model_total` 为准。正式采样期间若发生重编译则报错。

### optimized 模型

`optimized/model.py` 的 encode、prefill、denoise 默认使用三图 FP8 融合单图实现（`IMAGE_COUNT=3`、`PRECISION=fp8`、`FUSED_GRAPH=1`）。可通过 `PRECISION=nvfp4` 启用 FP8+NVFP4，或设置 `export STAGE_IMPL=reference` 运行全 PyTorch reference，再搭配 `IMAGE_COUNT=2` 或 `3` 启动 optimized 服务、`scripts/infer_latency.py --backend optimized` 或 `python -m optimized.model_latency`。省略图像数时使用三图。分段选择与环境变量见 [optimized 阶段测试](#optimized-阶段测试)，固定种子闭环命令见 [optimized 固定种子闭环测试](#optimized-固定种子闭环测试)。

`optimized.model_latency` 按当前选用的阶段实现测量 `policy._sample_actions`，四阶段划分、输出和计时参数同上。此入口没有 `--backend` 和 `--mode` 参数。在默认 `FUSED_GRAPH=1` 下，`model_total` 测量三阶段零拷贝融合单图总耗时，进入四阶段 `breakdown` 时会自动回退为分段钩子同步计时。

```bash
uv run --locked --project envs/optimized python -m optimized.model_latency \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz \
  --log temp/optimized-model-latency.log
```

optimized 当前不适配或测试 `torch.compile`。kernel 首次调用的 JIT 编译属于初始化/预热，不属于 baseline 的 `--mode compile`。

## π0.5 模型阶段数据导出

`scripts/model_dump.py` 固定使用 baseline eager，读取 `dataset/pi05_libero/<suite>/task_XX/observation.npz`，在 case 下的 `images_3/`（默认）或 `images_2/` 保存：

- `model.pt`：模型输入（含 noise、去噪步数）、原始 action 输出及权重路径。
- `stages.pt`：prepare、encode、prefill、denoise 的中间 tensor，包含 prefix KV cache 和每步去噪输入、输出。

tensor 保存在 CPU。重新生成默认三图样本时，在仓库根目录运行以下 Bash 命令。保持 suite/task 两级路径可复用相同 case ID 和采样噪声：

```bash
mkdir -p temp
out=$(mktemp -d "$PWD/temp/model-dump-XXXXXXXX")
case_id=libero_spatial/task_00
mkdir -p "$out/$case_id"
cp "dataset/pi05_libero/$case_id/observation.npz" "$out/$case_id/"
uv run --locked python scripts/model_dump.py --dataset "$out" --case-ids "$case_id" --seed 7 --num-steps 10
```

导出两图样本时在命令前设置 `IMAGE_COUNT=2`（例如为其他 case 导出两图 dump）：

```bash
IMAGE_COUNT=2 uv run --locked python scripts/model_dump.py \
  --dataset "$out" --case-ids libero_spatial/task_00 --seed 7 --num-steps 10
```

`libero_spatial/task_00` 的 `images_3/` 与 `images_2/` 两组回归基准（`model.pt` 与 `stages.pt`，共约 `42 MiB`）托管在 Hugging Face，可通过 `scripts/download_weights.py --pack full` 或 `--pack fixtures` 直接拉取，也可按上方命令在本地生成；所有 `.pt` dump 均由 Git 忽略。全量导出时，将 40 份观测按相同目录结构复制到新目录，省略 `--case-ids`。脚本会在加载模型前检查已有 dump，避免覆盖。其他参数为 `--checkpoint`、`--seed 7`、`--num-steps 10`，noise 按 seed 和 case ID 固定生成。

## 最终动作余弦相似度评测

`scripts/eval_cosine.py` 在 `dataset/pi05_libero` 的 40 份固定观测上，按与 `scripts/model_dump.py` 完全一致的确定性噪声派生规则（基础种子 7 + 样本 ID SHA-256），测量各后端 `policy.infer()` 输出的 `[10, 7]` 最终动作相对 OpenPI PyTorch BF16 eager 的余弦相似度与最大绝对误差。

由于三个后端位于不同的 `uv` 环境，跨环境对比时可直接使用仓内预存的 40 组 baseline 参考动作 `dataset/pi05_libero/baseline_actions.npz`（`--pack fast/nvfp4/all` 均无需 `model.safetensors` 即可直接评测），或在根目录环境自行重新导出后再分别对比：

```bash
# 1. 可选：从零重导 baseline eager 参考动作（快速体验可直接复用 dataset/pi05_libero/baseline_actions.npz）
uv run --locked python scripts/eval_cosine.py \
  --backend baseline --save-actions temp/baseline_actions.npz

# 2. 评测 ThorInfer FP8（三图 / 两图）与 FP8+NVFP4（三图 / 两图）
for prec in fp8 nvfp4; do
  for img in 3 2; do
    PRECISION=$prec IMAGE_COUNT=$img STAGE_IMPL=opt_implement \
      uv run --locked --project envs/optimized python scripts/eval_cosine.py \
      --backend optimized --reference dataset/pi05_libero/baseline_actions.npz \
      --output-json "temp/cosine_optimized_${prec}_img${img}.json"
  done
done

# 3. 评测 NVIDIA TensorRT FP8
uv run --locked --project envs/nvidia python scripts/eval_cosine.py \
  --backend tensorrt \
  --engine checkpoints/nvidia_pi05_libero_fp8/engine/model_fp8_b1.engine \
  --reference dataset/pi05_libero/baseline_actions.npz \
  --output-json temp/cosine_tensorrt.json
```

省略 `--reference` 且 `--backend` 不为 `baseline` 时：若 `model.safetensors` 存在，脚本会在当前环境内同进程运行一次 baseline eager 作为参考；若 `model.safetensors` 不存在且为默认 `seed=7, num_steps=10`，脚本会自动回退使用 `dataset/pi05_libero/baseline_actions.npz`。可通过 `--case-ids` 选择部分样本，通过 `--output-json` 保存逐样本、分套件统计及实际运行的 `IMAGE_COUNT`、`PRECISION` / `<STAGE>_PRECISION` 与 `STAGE_IMPL` 配置。

## optimized 阶段测试

### 运行时环境变量

| 环境变量 | 可选值 | 未设置时 | 生效范围与作用 |
| --- | --- | --- | --- |
| `IMAGE_COUNT` | `2`、`3` | `3` | optimized policy、dump 与阶段测试的输入图数。两图使用主相机和腕部相机（prefix 长度 712），三图追加占位图（968）。离线数据目录分别为 `images_2/` 和 `images_3/`。 |
| `PRECISION` | `fp8`、`nvfp4` | `fp8` | optimized 阶段共用的量化精度模式。`fp8` 下全三阶段走 FP8；`nvfp4` 下 `prefill`（FFN W4A4 + Attn FP8）与 `denoise`（全投影 W4A4）加载 NVFP4 权重，`encode` 自动保持 `fp8`。 |
| `ENCODE_PRECISION` | `fp8` | 继承 `PRECISION` | 仅覆盖 encode 精度（当前 `encode` 仅支持 `fp8`，显式设为 `nvfp4` 会校验报错）。 |
| `PREFILL_PRECISION` | `fp8`、`nvfp4` | 继承 `PRECISION` | 仅覆盖 prefill 精度，优先级高于 `PRECISION`。 |
| `DENOISE_PRECISION` | `fp8`、`nvfp4` | 继承 `PRECISION` | 仅覆盖 denoise 精度，优先级高于 `PRECISION`。 |
| `STAGE_IMPL` | `reference`、`opt_implement` | `opt_implement` | optimized policy 三个阶段共用的实现选择。 |
| `ENCODE_IMPL` | 同上 | 继承 `STAGE_IMPL` | 只覆盖 encode。 |
| `PREFILL_IMPL` | 同上 | 继承 `STAGE_IMPL` | 只覆盖 prefill。 |
| `DENOISE_IMPL` | 同上 | 继承 `STAGE_IMPL` | 只覆盖 denoise。 |
| `FUSED_GRAPH` | `0` 关、`1` 开 | `1`（开） | 控制全三阶段推理编排：当三阶段均用 `opt_implement` 且未插桩阶段钩子时，`1` 启用三阶段零拷贝单 CUDA Graph 融合；`0` 退回三段独立 CUDA Graph。 |
| `GC_FREEZE` | `0` / `false` / `no` / `off` 关，`1` 开 | `1`（开） | 在 `packed-only` 模式且全三阶段使用 `opt_implement` 时（无论 `FUSED_GRAPH=1` 还是 `0`），首次推理完成后执行一次 `gc.collect()` 并调用 `gc.freeze()` 冻结常驻对象，消除推理循环中的 Python GC 长尾抖动。 |
| `PDL` | `0` 关、`1` 开 | `1`（开） | 控制三个阶段的 `opt_implement` 中支持 PDL（Programmatic Dependent Launch）的 kernel。显式设置优先于 `config["pdl"]`。 |
| `L2_PREFETCH` | `0` 关、`1` 开 | `1`（开） | 仅用于 denoise 的 `opt_implement`。统一控制全部跨算子 L2 预取（`LN1 -> QKV`、`QKV -> Joint` 前缀 KV、`Joint -> FC1`、`LN2 -> FC1`）。显式设置优先于 `config["l2_prefetch"]`。 |

### 阶段测试命令

三个阶段的 `test.py` 默认读取 `libero_spatial/task_00` 中与 `IMAGE_COUNT` 对应的回归样本（`images_3/` 或 `images_2/`，可通过 `scripts/download_weights.py --pack full` / `--pack fixtures` 拉取或由 `scripts/model_dump.py` 本地导出）。在仓库根目录按顺序执行以下命令，分别测试三图与两图下 FP8 与 NVFP4 阶段优化实现：

```bash
# 全三阶段 FP8（三图 & 两图）
for img in 3 2; do
  for stage in encode prefill denoise; do
    PRECISION=fp8 IMAGE_COUNT=$img uv run --locked --project envs/optimized python -m "optimized.${stage}.test" \
      --candidate "optimized.${stage}.opt_implement:${stage}" --mode action_cosine
  done
done

# prefill & denoise NVFP4（三图 & 两图；encode 固定 FP8）
for img in 3 2; do
  for stage in prefill denoise; do
    PRECISION=nvfp4 IMAGE_COUNT=$img uv run --locked --project envs/optimized python -m "optimized.${stage}.test" \
      --candidate "optimized.${stage}.opt_implement:${stage}" --mode action_cosine
  done
done
```

- `--candidate module:function` 指定候选实现。省略时使用预存阶段输出，只报告 reference 耗时。
- 默认模式 `action_cosine` 比较最终的 `[10, 7]` 动作。候选动作与同输入 reference、预存 baseline 的两组 cosine 都须达到阈值（默认 `0.9995`，单阶段 FP8 与 NVFP4 在 `task_00` 上均可直接通过；若在更宽样本上放宽 NVFP4 门槛可显式传入 `--min-cosine 0.995`）。
- `--mode elementwise` 和 `--mode l2` 比较阶段输出（仅用于数值差异诊断）。denoise 默认测试完整 10 步循环，只有这两种模式支持用 `--step` 测单步。
- 支持单次权重加载下的多轮重复与多配置对比，省去重复模型冷加载：
  - `--repeat 2 --cooldown 30`：间隔 30 秒连测两轮并输出 `Mean candidate_ms`；
  - `--configs PDL=1,L2_PREFETCH=1 PDL=0,L2_PREFETCH=0`：依次切换环境变量组合评测。
- 检查通过后只计目标阶段的耗时。reference 和 candidate 各自至少预热 10 次，自动读取当前电源模式 `devfreq/max_freq` 目标频率（出厂 MAXN 下为 GPC 1.575 GHz、EMC 4.266 GHz），连续稳定 200 ms 后开始计时，默认测 50 次。20 秒内未达到频率条件则退出。[阶段比较与计时实现](../optimized/utils/benchmark.py)

三个阶段通过后，运行 [optimized 固定种子闭环测试](#optimized-固定种子闭环测试)。

## NVIDIA TensorRT FP8

先按 [NVIDIA 环境安装步骤](environment.md#nvidia-tensorrt-环境) 初始化子模块并运行 `patch_env.py`，再使用 `envs/nvidia` 环境和 `--backend tensorrt --engine PATH`。所需 engine 与共享 checkpoint 见 [权重文档](weights.md#nvidia-tensorrt-fp8-engine)；客户端及 LIBERO 评测沿用前文命令。

当前 engine 固定 batch=1、action horizon=10、去噪 10 步，不支持 `torch.compile`。运行时自动将语言输入补齐到 engine 的 208 个 token。

```bash
NVIDIA_ENGINE=checkpoints/nvidia_pi05_libero_fp8/engine/model_fp8_b1.engine

# 单次直接推理
uv run --locked --project envs/nvidia python scripts/infer.py direct \
  --backend tensorrt --engine "$NVIDIA_ENGINE" --checkpoint checkpoints/pi05_libero_pytorch \
  --observation dataset/pi05_libero/libero_spatial/task_00/observation.npz

# 服务端：原有 client / libero_episode / libero_benchmark 保持原命令
uv run --locked --project envs/nvidia python scripts/infer.py serve \
  --backend tensorrt --engine "$NVIDIA_ENGINE" --checkpoint checkpoints/pi05_libero_pytorch

# E2E 延迟及现有五段拆分；不要传 --mode
uv run --locked --project envs/nvidia python scripts/infer_latency.py \
  --backend tensorrt --engine "$NVIDIA_ENGINE" --checkpoint checkpoints/pi05_libero_pytorch

# 模型调用总耗时：融合后的 engine 不支持原 PyTorch encode/prefill/denoise 拆分
uv run --locked --project envs/nvidia python scripts/model_latency.py \
  --backend tensorrt --engine "$NVIDIA_ENGINE" --checkpoint checkpoints/pi05_libero_pytorch \
  --breakdown-iterations 0
```

默认启用 CUDA Graph、tokenizer cache 和 fast-infer，调试开关见 [NVIDIA 环境说明](../envs/nvidia/README.md#runtime-options)。E2E 计量 `policy.infer()`；模型计时包含适配器的输入拼接、精度转换、补齐、engine 执行和输出复制，不是纯 engine 内核耗时。

### 重新构建 engine

ONNX 中间文件已清理，校准子集由 `scripts/download_calibration_data.py` 按需下载到已忽略的 `dataset/lerobot/`（与 optimized 校准共用）。重建时重新校准并导出 ONNX，再使用 `envs/nvidia/build_engine.py --onnx PATH --engine NEW_PATH` 指定输入和新输出；已有 engine 或 timing cache 不会被覆盖。构建环境与工具见 [NVIDIA 环境说明](../envs/nvidia/README.md#tensorrt-build-tooling)。

为本轮构建准备独立目录。在已安装 NVIDIA 环境的仓库根目录执行以下步骤：

```bash
mkdir -p temp
export RUN=$(mktemp -d "$PWD/temp/trt-build-XXXXXXXX")
export CKPT="$PWD/checkpoints/pi05_libero_pytorch"
export OBS="$PWD/dataset/pi05_libero/libero_spatial/task_00/observation.npz"
mkdir -p "$RUN/trt"
```

NVIDIA 流程使用与 optimized 校准相同的固定 revision LeRobot 校准子集（覆盖 32 个校准帧的 episode，约 735 MiB）。若已下载到 `dataset/lerobot/`，下列命令会直接复用本地文件而不重复下载。本轮产物写入 `$RUN/trt/`。[数据版本](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f) · [NVIDIA 环境](../envs/nvidia/README.md)

```bash
uv run --locked --project envs/nvidia python scripts/download_calibration_data.py
export HF_LEROBOT_HOME="$PWD/dataset/lerobot"
```

以 seed 7 校准并导出 FP8 ONNX，将 ONNX 及外部权重放在同一目录，再构建 engine 并做直接推理。校准日志应显示 `Using 32 real calibration samples from dataset`。[构建工具](../envs/nvidia/README.md#tensorrt-build-tooling)

```bash
export ENGINE="$RUN/trt/model_fp8_b1.engine"
uv run --locked --project envs/nvidia python - \
  --config_name pi05_libero --checkpoint_dir "$CKPT" --output_path "$RUN/trt" \
  --precision fp8 --num_steps 10 --num_calibration_samples 32 <<'PY'
import runpy, torch
torch.manual_seed(7)
runpy.run_module("deployment_scripts.pytorch_to_onnx", run_name="__main__")
PY
uv run --locked --project envs/nvidia python envs/nvidia/build_engine.py \
  --onnx "$RUN/trt/onnx/model_fp8.onnx" --engine "$ENGINE"
(cd "$RUN/trt" && sha256sum model_fp8_b1.engine > build.sha256)
{
  git rev-parse HEAD
  git submodule status
  sha256sum envs/nvidia/{uv.lock,nvidia_pi05.patch,build_engine.py} scripts/patch_env.py
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  envs/nvidia/.venv/bin/python -c 'import torch,tensorrt; print(torch.__version__, torch.version.cuda, tensorrt.__version__)'
} > "$RUN/trt/build-env.txt"
uv run --locked --project envs/nvidia python scripts/infer.py direct \
  --backend tensorrt --checkpoint "$CKPT" --engine "$ENGINE" --observation "$OBS"
```

用 `$ENGINE` 启动本节的 TensorRT 服务（将 `--engine` 指向新文件），再从另一个终端运行[单 episode 闭环](#libero-单-episode-闭环)，固定 `libero_spatial/task_00/init_00` 和仿真 seed 7，确认 `result.json` 的 `success` 为 `true`。有参考 engine 时，用默认样本 `images_3/model.pt` 的 `inputs.noise` 对两份 engine 运行 `policy.infer`，比较后处理动作。独立构建的 engine 可能产生不同摘要；维护者采用新 engine 时，将本轮环境、文件摘要和闭环结果一同登记。当前摘要见[权重说明](weights.md#nvidia-tensorrt-fp8-engine)。

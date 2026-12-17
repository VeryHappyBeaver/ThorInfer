# pi0.5 LIBERO 离线推理数据

## 数据来源

- 共 40 个样本：`libero_spatial`、`libero_object`、`libero_goal`、`libero_10` 各 10 个任务，task ID 为 0～9。
- 原始 observation 由 `scripts/libero_export.py` 导出：`init_state_id=0`、`seed=7`、`settle_steps=10`。每个任务保留一份固定观测。
- 模型配置为 `pi05_libero`，权重为 `checkpoints/pi05_libero_pytorch`；使用 baseline eager、官方混合精度和现有 BF16 attention-mask 修正。
- batch=1、action_horizon=10、action_dim=32、num_steps=10。noise 由基础 seed=7 和 case ID 派生；实际 noise tensor 随每份样本保存，回放直接读取。
- 所有 `.pt` tensor 均保存在 CPU。下表列出三图 dump 的 shape/dtype，40 份三图样本结构一致。

## 文件组织

```text
pi05_libero/
├── README.md
├── manifest.json                # observation 来源参数和样本索引
├── baseline_actions.npz         # 40 组 OpenPI PyTorch BF16 eager 参考动作（seed=7, num_steps=10）
└── <suite>/task_<00..09>/
    ├── observation.npz          # 原始 policy 输入
    ├── images_3/{model.pt,stages.pt}  # 三路输入，第三路为 padding
    └── images_2/{model.pt,stages.pt}  # 两路真实相机
```

仓库跟踪 40 份 observation 与 40 组 BF16 eager 参考动作 `baseline_actions.npz`（约 25 KB），新检出仓库可直接运行 40 组动作余弦评测（无需 BF16 `model.safetensors`）。`libero_spatial/task_00` 的三图（`images_3/`）与两图（`images_2/`）阶段测试回归 dump（共约 `42 MiB`）托管在 Hugging Face，可通过 `scripts/download_weights.py --pack full` 或 `--pack fixtures` 一键拉取，也可按需在本地通过 `scripts/model_dump.py` 重新生成。

`manifest.json` 只描述 observation，不记录 dump 运行日志或旧格式的辅助元数据。

## observation.npz

| 字段 | Shape | NumPy dtype |
| --- | --- | --- |
| `observation/image` | `[224, 224, 3]` | `uint8` |
| `observation/wrist_image` | `[224, 224, 3]` | `uint8` |
| `observation/state` | `[8]` | `float64` |
| `prompt` | `[]`，标量 | Unicode 字符串，长度随任务变化 |

## baseline_actions.npz

保存 40 份固定观测在 OpenPI PyTorch BF16 eager（`seed=7`、`num_steps=10`，与 `scripts/model_dump.py` 同噪声派生规则）下经官方 policy 后处理输出的 `[10, 7]` `float64` 动作数组，键名为 `<suite>/task_<00..09>`。用于快速体验路径（`--pack nvfp4 / fast / all`，无 `model.safetensors`）直接运行 `scripts/eval_cosine.py`：

```bash
IMAGE_COUNT=3 uv run --locked --project envs/optimized python scripts/eval_cosine.py \
  --backend optimized --reference dataset/pi05_libero/baseline_actions.npz
```

如需从零重导该参考文件，在根目录环境执行 `uv run --locked python scripts/eval_cosine.py --backend baseline --save-actions temp/baseline_actions.npz`。

## model.pt 与 prepare

`model.pt` 的顶层字段为 `inputs`、`outputs`、`checkpoint`。仓内权重记录相对于仓库根目录的路径，仓外权重保留绝对路径；`inputs.num_steps` 是整数 10。

下表同时给出 `model.pt` 输入和 `stages.pt` 中 prepare 输出的对应关系：

| model.pt 字段 | stages.pt 对应字段 | Shape | PyTorch dtype |
| --- | --- | --- | --- |
| `inputs.observation.images.<camera>` | `prepare.images[i]` | 每路 `[1, 3, 224, 224]` | `float32` |
| `inputs.observation.image_masks.<camera>` | `prepare.img_masks[i]` | 每路 `[1]` | `bool` |
| `inputs.observation.state` | `prepare.state` | `[1, 32]` | `float64` |
| `inputs.observation.tokenized_prompt` | `prepare.lang_tokens` | `[1, 200]` | `int64` |
| `inputs.observation.tokenized_prompt_mask` | `prepare.lang_masks` | `[1, 200]` | `bool` |

`IMAGE_COUNT=2` 时 prepare 保存主相机 `base_0_rgb` 和腕部相机 `left_wrist_0_rgb`，mask 为 `[True, True]`。默认的 `IMAGE_COUNT=3` 追加占位图 `right_wrist_0_rgb`，mask 为 `[True, True, False]`。图像已转换到模型使用的 float32 表示。当前 `token_ar_mask`、`token_loss_mask` 均为 None。

| model.pt 字段 | Shape | PyTorch dtype |
| --- | --- | --- |
| `inputs.noise` | `[1, 10, 32]` | `float32` |
| `outputs.actions` | `[1, 10, 32]` | `float32` |

`outputs.actions` 是 model 原始输出，尚未经过 policy 输出变换；不是最终的 `[10, 7]` LIBERO 动作。

## stages.pt 的其余阶段

| 字段 | Shape / 数量 | PyTorch dtype |
| --- | --- | --- |
| `encode.prefix_embs` | `[1, 968, 2048]` | `bfloat16` |
| `encode.prefix_pad_masks` | `[1, 968]` | `bool` |
| `encode.prefix_att_masks` | `[1, 968]` | `bool` |
| `prefill.kv[layer].key` | 18 层，每层 `[1, 1, 968, 256]` | `bfloat16` |
| `prefill.kv[layer].value` | 18 层，每层 `[1, 1, 968, 256]` | `bfloat16` |
| `denoise.steps[i].x_t` | 10 步，每步 `[1, 10, 32]` | `float32` |
| `denoise.steps[i].timestep` | 每步 `[1]` | `float32` |
| `denoise.steps[i].v_t` | 每步 `[1, 10, 32]` | `float32` |

两图模式的 images 和 masks 长度均为 2，prefix 和全部 KV 的序列长度均为 `712 = 2 × 256 + 200`。三图 prefix 长度 `968 = 3 × 256 + 200`，实际有效 token 由 mask 决定。KV 的维度为 `[batch, kv_heads, prefix_len, head_dim]`，每份样本只保存一份，供全部 denoise step 复用。

`x_t` 是当前步计算前的动作，`v_t` 是该步模型输出。Euler 更新后的结果对应下一步的 `x_t`，最后一步更新后的结果保存在 `model.outputs.actions`。

mask、position IDs 和 dt 不单独保存：prefill 回放从 encode 输出构造 mask/position IDs；denoise 回放使用 state、prefix pad mask、KV、noise 和 num_steps，执行时间步准备及完整 Euler 循环。时间序列应按原实现的 FP32 累加方式生成。

## 读取与重新生成

在仓库根目录执行，读取与当前 `IMAGE_COUNT` 对应的 dump（先通过 `scripts/download_weights.py --pack fixtures` / `--pack full` 从 Hugging Face 拉取 `task_00` 回归样本，或由 `scripts/model_dump.py` 本地导出）：

```python
from pathlib import Path

import torch
from optimized.policy import dump_dir

case = dump_dir(Path("dataset/pi05_libero/libero_spatial/task_00"))
model = torch.load(case / "model.pt", map_location="cpu", weights_only=True)
stages = torch.load(case / "stages.pt", map_location="cpu", weights_only=True)
noise = model["inputs"]["noise"]
```

重新生成 dump 时，将观测按原有目录结构复制到新的输出目录。命令见[阶段数据导出](../../docs/usage.md#π05-模型阶段数据导出)。

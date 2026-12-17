# Safetensors 离线存储格式

本页定义激活校准及 `encode`、`prefill`、`denoise` 三阶段离线打包权重（含 FP8 与 NVFP4 格式）的张量格式与物理布局。端到端校准与打包步骤见 [Quick Start B.3](quick_start.md#b3-量化校准与三阶段权重生成)，文件摘要校验见 [权重与校验说明](weights.md#校验清单与摘要更新)。

## calibration

一次校准依次生成两个文件。

1. **生成初始噪声**。校准器用 `torch.Generator(device="cpu").manual_seed(7)` 和 `torch.randn` 从标准正态分布采样 10 份 FP32 noise，写入 `calibration_noise.safetensors`。文件已存在时，按相同种子重新采样，逐值核对后复用已有文件。
2. **统计各层 amax**。校准器加载官方 `model.safetensors`，使用 `pyarrow` 直接读取本地 `dataset/lerobot/physical-intelligence/libero` 中固定版本（`physical-intelligence/libero`，revision `a4336d589d589045d1c56423ffdf3b88a0e19b1f`）的 32 帧训练数据（与 NVIDIA TensorRT 校准完全同源，从 273,465 帧中每隔 8,545 帧抽取一帧）。每帧运行一次 encode 和 prefill，encode 处理三路图像。denoise 复用对应的前缀 KV，对同一组 10 份 noise 各运行 10 个 Euler 步，共 320 条轨迹、3,200 步。校准器将每个操作数在所有对应调用中的最大绝对值写入 `calibration_amax.safetensors`，共 482 项，并在写出时自动按键序规范化 metadata。

在仓库根目录先拉取 32 个校准 episode（约 735 MiB，与 NVIDIA TensorRT 流程共用），再运行校准程序。两个输出文件均保存在 `--checkpoint` 指定的目录，默认是 `checkpoints/pi05_libero_pytorch/`。[下载脚本](../scripts/download_calibration_data.py) · [校准程序](../optimized/utils/calibrate_activations.py)

```bash
uv run --locked --project envs/optimized python scripts/download_calibration_data.py
IMAGE_COUNT=3 uv run --locked --project envs/optimized python -m optimized.utils.calibrate_activations \
    --checkpoint checkpoints/pi05_libero_pytorch \
    --dataset dataset/lerobot/physical-intelligence/libero
```

校准器在写出时会自动按键序规范化 safetensors 头部 `__metadata__`，确保同环境复现产生一致的整文件 SHA-256。后续三个阶段的转换器从 [checkpoints/SHA256SUMS](../checkpoints/SHA256SUMS) 核对输入文件摘要。

| 文件 | metadata 中的 `format` | 张量内容 |
| --- | --- | --- |
| `calibration_noise.safetensors` | `pi05_calibration_noise_v1` | 单个 `noise`，FP32 `[10, 1, 10, 32]`，各维依次为噪声份数、batch、动作时间步、模型动作维度。 |
| `calibration_amax.safetensors` | `pi05_calibration_amax_v1` | 482 个 FP32 `[1]` 张量，每个 key 保存一个 `amax`。metadata 记录本次采集使用的模型、数据集版本与帧索引、源 parquet 摘要、noise、脚本和运行环境，供实验追溯。 |

下图按前缀展开 `calibration_amax.safetensors` 的扁平 key。花括号中的名称各对应一个独立张量，例如 `denoise.layers.4.mlp.down_proj.amax` 存的是该投影的输入峰值，转换器据此计算量化 scale。

```text
calibration_amax.safetensors
├── encode                                           109 项
│   ├── layers.{i}                                   i = 0..26
│   │   ├── self_attn.{qkv_proj,out_proj}.amax
│   │   └── mlp.{fc1,fc2}.amax
│   └── multi_modal_projector.linear.amax
├── prefill                                          137 项
│   ├── layers.{i}                                   i = 0..16
│   │   ├── self_attn.{qkv_proj,o_proj,q,k,v,p}.amax
│   │   └── mlp.{gate_up_proj,down_proj}.amax
│   └── layers.17.self_attn.kv_proj.amax
└── denoise                                          236 项
    ├── layers.{i}                                   i = 0..17
    │   ├── self_attn.{qkv_proj,o_proj,q,k,v,p,p_full}.amax
    │   ├── self_attn.{prefix_k,prefix_v,suffix_k,suffix_v}.amax
    │   └── mlp.{gate_up_proj,down_proj}.amax
    └── {action_in_proj,action_out_proj}.amax
```

denoise 的 `prefix_k/v` 来自 prefill 缓存，`suffix_k/v` 来自当前 denoise 步。`k`、`v` 各取对应前缀与后缀峰值中的较大值。`p` 统计联合 softmax 中前缀位置的概率，`p_full` 统计整行概率。

## encode

`checkpoints/pi05_libero_pytorch/encode_opt.safetensors` 使用 `encode_static_v2` 格式。文件中的 659 个张量覆盖 optimized encode 前向所需的全部权重、偏置和量化系数。转换器读取同一目录下的两个输入文件。官方 `model.safetensors` 提供权重和偏置，`calibration_amax.safetensors` 提供 109 个 FP32 输入激活最大值。转换器读取仓库的统一校验清单，按 `pi05_libero_pytorch/model.safetensors` 和 `pi05_libero_pytorch/calibration_amax.safetensors` 两个条目分别核对输入文件的完整 SHA-256，再检查校准格式 `pi05_calibration_amax_v1`。缺项、重复项或摘要不符时，转换终止并保留已有输出。[统一校验清单](../checkpoints/SHA256SUMS)

27 层的四个投影分别使用 `encode.layers.{i}.{projection}.amax`，最后的 projector 使用 `encode.multi_modal_projector.linear.amax`。各投影的输入量化除数按 `FP32(amax × FP32(1/448))` 计算。现有校准来自固定版本的 `physical-intelligence/libero` 训练集等间隔 32 帧（与 NVIDIA TensorRT 校准同源），使用官方未量化 PyTorch policy 采集；每个 encode 投影统计 32 帧的三路图像输入。校准可通过 [calibrate_activations.py](../optimized/utils/calibrate_activations.py) 重建。

单阶段独立转换命令（输出位于输入 checkpoint 同目录）：

```bash
uv run --locked --project envs/optimized python -m optimized.utils.ckpt_trans \
    checkpoints/pi05_libero_pytorch/model.safetensors encode
```

### 文件结构

safetensors 以点分隔的扁平 key 存储张量。下图按共同前缀展开，`FP8Linear` 表示一个投影前缀下的五个必备张量。例如，第 0 层 QKV 投影的累加器反量化系数使用完整 key `vision_tower.vision_model.encoder.layers.0.self_attn.qkv_proj.accum_dequant_scale`。

```text
encode_opt.safetensors
├── vision_tower.vision_model
│   ├── embeddings.patch_embedding
│   │   ├── fp16_weight
│   │   └── bias
│   ├── embeddings.position_embedding.weight
│   ├── encoder.layers.{i}                 i = 0..26
│   │   ├── layer_norm1.{weight,bias}
│   │   ├── self_attn.qkv_proj             FP8Linear
│   │   ├── self_attn.out_proj             FP8Linear
│   │   ├── layer_norm2.{weight,bias}
│   │   ├── mlp.fc1                        FP8Linear
│   │   └── mlp.fc2                        FP8Linear
│   └── post_layernorm.{weight,bias}
├── multi_modal_projector.linear           FP8Linear
└── language_model.embed_tokens.weight
```

### FP8 投影字段

设权重的物理形状为 `[O, I]`，其中 `O` 为输出通道数，`I` 为输入通道数。

| 字段 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `fp8_weight` | FP8 E4M3 | `[O, I]` | 已量化并按算子布局打包的权重 |
| `bf16_bias` | BF16 | `[O]` | 加到投影结果的偏置，与权重输出行对齐 |
| `input_quant_scale` | FP32 | `[1]` | 输入量化除数 `s`，用于计算 `x / s` |
| `input_quant_inv_scale` | FP32 | `[1]` | 预存倒数 `FP32(1 / s)`，用于乘法量化 |
| `accum_dequant_scale` | FP32 | `[O]` | GEMM 累加结果乘回的系数，按输出行展开存储；多行可以共用同一数值 |

### 算子张量表

每个 FP8 投影的 `input_quant_scale` 和 `input_quant_inv_scale` 各为一个形状为 `[1]` 的 FP32 张量。

| 算子 | 实例数 | 权重 dtype | 权重物理形状 | BF16 bias 形状 | FP32 累加器反量化系数形状 | 离线张量数 |
| --- | ---: | --- | --- | --- | --- | ---: |
| `self_attn.qkv_proj` | 27 | FP8 E4M3 | `[3456, 1152]` | `[3456]` | `[3456]` | 135 |
| `self_attn.out_proj` | 27 | FP8 E4M3 | `[1152, 1152]` | `[1152]` | `[1152]` | 135 |
| `mlp.fc1` | 27 | FP8 E4M3 | `[4352, 1152]` | `[4352]` | `[4352]` | 135 |
| `mlp.fc2` | 27 | FP8 E4M3 | `[1152, 4352]` | `[1152]` | `[1152]` | 135 |
| `multi_modal_projector.linear` | 1 | FP8 E4M3 | `[2048, 1152]` | `[2048]` | `[2048]` | 5 |
| **FP8 投影合计** | **109** | | | | | **545** |

其余 114 个张量供 patch 投影、位置编码、归一化和语言 token 查表使用。下表的视觉算子前缀与上方文件树一致。

| 算子 | 实例数 | 权重字段、dtype 与形状 | 偏置字段、dtype 与形状 | 张量数 |
| --- | ---: | --- | --- | ---: |
| `embeddings.patch_embedding` | 1 | `fp16_weight` · FP16 `[1152, 640]` | `bias` · FP32 `[1152]` | 2 |
| `embeddings.position_embedding` | 1 | `weight` · FP32 `[256, 1152]` | — | 1 |
| `encoder.layers.{i}.layer_norm1` | 27 | `weight` · BF16 `[1152]` | `bias` · BF16 `[1152]` | 54 |
| `encoder.layers.{i}.layer_norm2` | 27 | `weight` · BF16 `[1152]` | `bias` · BF16 `[1152]` | 54 |
| `post_layernorm` | 1 | `weight` · BF16 `[1152]` | `bias` · BF16 `[1152]` | 2 |
| `language_model.embed_tokens` | 1 | `weight` · BF16 `[257152, 2048]` | — | 1 |
| **小计** | | | | **114** |

### 物理布局与加载

- **Patch**：原始权重形状为 `[1152, 3, 14, 14]`。每个输出通道按通道、高、宽展平为 588 个有效元素，再在行尾补 52 个零，得到 FP16 矩阵 `[1152, 640]`。
- **QKV**：输出行依次为 Q、K、V 三段，每段 1152 行。权重、bias 和 `accum_dequant_scale` 遵循相同的行顺序。
- **FFN**：逻辑中间宽度为 4304，物理宽度为 4352。FC1 的输出行、bias 和累加器 scale 使用物理宽度，FC2 的输入列与之对齐。

encode 文件的 metadata 仅保存 `format=encode_static_v2`，用于标识上述 key 和布局。正式 encode 产物的完整 SHA-256 单独登记在同一份清单的 `pi05_libero_pytorch/encode_opt.safetensors` 条目中。

## prefill

`checkpoints/pi05_libero_pytorch/prefill_opt.safetensors` 使用 `prefill_static_v1` 格式。449 个张量覆盖 optimized prefill 从前缀 embedding 计算 18 层 BF16 KV 所需的全部权重、量化系数和 RoPE 查找表。[转换器](../optimized/utils/ckpt_trans.py) · [前向入口](../optimized/prefill/opt_implement.py)

单阶段独立转换命令：

```bash
uv run --locked --project envs/optimized python -m optimized.utils.ckpt_trans \
    checkpoints/pi05_libero_pytorch/model.safetensors prefill
```

校准文件的 137 项 prefill amax 中，69 项对应投影输入，51 项对应 attention 的 Q、K、V。转换器用这 120 项按 `s = FP32(amax × FP32(1/448))` 生成输入量化除数。其余 17 项记录概率 P 的峰值，作为诊断保存在校准文件中。当前 attention kernel 对未归一化的指数使用固定的 256 倍缩放。[校准数据与采集方法](#calibration) · [prefill attention 实现](../optimized/prefill/src/attention.py)

### 文件结构

文件使用以 `language_model.` 开头的扁平 key。例如，第 0 层 QKV 投影的累加器系数为 `language_model.layers.0.self_attn.qkv_proj.accum_dequant_scale`。下图中的 `FP8Linear` 表示下表定义的四个投影字段。

```text
prefill_opt.safetensors
└── language_model
    ├── rotary_emb
    │   ├── cos_half_bf16
    │   └── sin_half_bf16
    ├── layers.{i}                        i = 0..16
    │   ├── input_layernorm.fp16_gamma
    │   ├── self_attn
    │   │   ├── qkv_proj                  FP8Linear
    │   │   ├── q.{input_quant_scale,input_quant_inv_scale}
    │   │   ├── k.{input_quant_scale,input_quant_inv_scale}
    │   │   ├── v.{input_quant_scale,input_quant_inv_scale}
    │   │   ├── score_scale_log2
    │   │   ├── context_gain
    │   │   └── o_proj                    FP8Linear
    │   ├── post_attention_layernorm.fp16_gamma
    │   └── mlp
    │       ├── gate_up_proj              FP8Linear
    │       └── down_proj                 FP8Linear
    └── layers.17
        ├── input_layernorm.fp16_gamma
        └── self_attn.kv_proj             FP8Linear
```

### FP8 投影字段

每个投影保存四个张量。Gemma 的这些投影均无偏置。输入量化除数和倒数沿用 encode 的命名，累加器反量化系数按原始投影分支紧凑存储。

| 字段 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `fp8_weight` | FP8 E4M3 | `[O, I]` | 按输出行、输入列排列的权重，融合投影的行布局见下文 |
| `input_quant_scale` | FP32 | `[1]` | 投影输入的量化除数 `s`，用于计算 `x / s` |
| `input_quant_inv_scale` | FP32 | `[1]` | 预存倒数 `FP32(1 / s)`，供乘法量化使用 |
| `accum_dequant_scale` | FP32 | 见算子张量表 | 每个分支一个系数，等于该分支的权重量化除数乘以共用的输入量化除数，用于 GEMM 写回 |

### 算子张量表

前 17 层各有四个 FP8 投影。第 17 层生成最后一组 KV 后结束，仅包含输入 RMSNorm 和 KV 投影。每个投影的两个 FP32 输入 scale 各占一个 `[1]` 张量。

| 算子 | 实例数 | 权重 dtype | 权重物理形状 | FP32 累加器反量化系数形状及顺序 | 离线张量数 |
| --- | ---: | --- | --- | --- | ---: |
| `self_attn.qkv_proj` | 17 | FP8 E4M3 | `[2560, 2048]` | `[3]`，Q、K、V | 68 |
| `self_attn.o_proj` | 17 | FP8 E4M3 | `[2048, 2048]` | `[1]` | 68 |
| `mlp.gate_up_proj` | 17 | FP8 E4M3 | `[32768, 2048]` | `[2]`，Gate、Up | 68 |
| `mlp.down_proj` | 17 | FP8 E4M3 | `[2048, 16384]` | `[1]` | 68 |
| `self_attn.kv_proj`（第 17 层） | 1 | FP8 E4M3 | `[512, 2048]` | `[2]`，K、V | 4 |
| **FP8 投影合计** | **69** | | | | **276** |

其余 173 个张量供 RMSNorm、RoPE 和 attention 使用。下表省略 `language_model.` 前缀，逐层字段另省略 `layers.{i}.`。

| 字段 | 层 | dtype | shape | 说明 | <span style="white-space:nowrap">数&#8288;量</span> |
| --- | --- | --- | --- | --- | ---: |
| `input_layernorm.fp16_gamma` | <span style="white-space:nowrap">0&#8288;–&#8288;17</span> | FP16 | `[2048]` | 输入 RMSNorm 的有效乘数 `FP16(1 + FP32(weight))` | 18 |
| `post_attention_layernorm.fp16_gamma` | <span style="white-space:nowrap">0&#8288;–&#8288;16</span> | FP16 | `[2048]` | attention 残差之后、FFN 之前的 RMSNorm 有效乘数，计算方式同上 | 17 |
| `rotary_emb.{cos,sin}_half_bf16` | <span style="white-space:nowrap">共&#8288;享</span> | BF16 | `[969,128]` | RoPE 半宽查找表，位置范围为 -1 至 967，行号为 `position + 1` | 2 |
| `self_attn.{q,k,v}.input_quant_scale` | <span style="white-space:nowrap">0&#8288;–&#8288;16</span> | FP32 | `[1]` | Q、K、V 进入 attention 时各自的 FP8 量化除数 | 51 |
| `self_attn.{q,k,v}.input_quant_inv_scale` | <span style="white-space:nowrap">0&#8288;–&#8288;16</span> | FP32 | `[1]` | 上述除数的倒数，供 `prepare_qkv` 量化使用 | 51 |
| `self_attn.score_scale_log2` | <span style="white-space:nowrap">0&#8288;–&#8288;16</span> | FP32 | `[1]` | QK 分数进入以 2 为底的 softmax 时的系数 `(s_q × s_k / 16) × log2(e)` | 17 |
| `self_attn.context_gain` | <span style="white-space:nowrap">0&#8288;–&#8288;16</span> | FP32 | `[1]` | 将 PV 结果缩放至 O 投影的输入尺度，系数为 `(s_v / 256) / s_o` | 17 |
| **小计** | | | | | **173** |

### 物理布局与加载

- **QKV 和末层 KV** 的输出行按分支依次拼接。QKV 为 2048 行 Q、256 行 K、256 行 V；末层 KV 为 256 行 K、256 行 V。每段共用一个累加器反量化系数。
- **Gate/Up** 按 8 行 Gate、8 行 Up 交错存储，每个分支各有 16384 行。反量化系数始终按 Gate、Up 的顺序读取。
- **量化位置** 由 key 标明。`qkv_proj.input_quant_scale` 属于投影前的隐藏状态，`q/k/v` 各自的 scale 属于投影后的 attention 操作数。为 17 个 `o_proj` 补齐的 `input_quant_inv_scale` 共占 68 字节。attention 直接读取按既有运算顺序生成的 `context_gain`。
- **RoPE** 的 cos 和 sin 离线计算，各存为一张 BF16 半宽表。

prefill 文件的 metadata 仅保存 `format=prefill_static_v1`，运行时从该文件加载全部 prefill 权重。

### NVFP4 格式（`prefill_static_v3`）

`checkpoints/pi05_libero_pytorch/prefill_nvfp4_opt.safetensors`（`1,074.92 MiB`）使用 `prefill_static_v3` 格式，共 **415 个张量**，供 `PRECISION=nvfp4` 或 `PREFILL_PRECISION=nvfp4` 使用。独立转换命令：

```bash
uv run --locked --project envs/optimized python -m optimized.utils.ckpt_trans \
    checkpoints/pi05_libero_pytorch/model.safetensors prefill_nvfp4
```

与 `prefill_static_v1` 的差异仅在 0–16 层的 FFN 两个投影（Attention 的 `qkv_proj`、`o_proj`、末层 `kv_proj`、`q/k/v` 缩放系数、RMSNorm `fp16_gamma` 与 RoPE 查找表保持与 FP8 完全一致）：

| 算子（0–16 层） | 离线打包字段 | dtype | shape | 说明 |
| --- | --- | --- | --- | --- |
| `mlp.gate_up_proj` | `nvfp4_packed` | `U8` | `[37748736]` | `[SFA (4.0 MiB) \| W_fp4 (32.0 MiB)]`，含 block-16 Hadamard 旋转（RHT-16）与 8 行 Gate / 8 行 Up 交错 |
| `mlp.gate_up_proj` | `weight_global_scale` | `F32` | `[2, 16384]` | Gate 与 Up 各自的逐行 FP32 全局缩放因子 |
| `mlp.down_proj` | `nvfp4_packed` | `U8` | `[18874368]` | `[SFA (2.0 MiB) \| W_fp4 (16.0 MiB)]`（无 RHT-16） |
| `mlp.down_proj` | `weight_global_scale` | `F32` | `[2048]` | 逐行 FP32 全局缩放因子 |
| `mlp.down_proj` | `input_quant_{scale,inv_scale}` | `F32` | `[1]` | 保留给 `FC1NVFP4` 与在线 `QuantFFNNVFP4Kernel` 衔接中间量化尺度 |

> `nvfp4_packed` 为单段连续字节缓冲：前半段存放按 SM110 block-scaled MMA 原子布局重排的 UE4M3 block scale（`SFA`），后半段存放按每字节 2 个 E2M1 元素打包的 `W_fp4`。metadata 仅保存 `format=prefill_static_v3`。

## denoise

`checkpoints/pi05_libero_pytorch/denoise_opt.safetensors` 使用 `denoise_static_v2` 格式。442 个张量覆盖 18 层 action expert 的固定十步 Euler 去噪。[转换器](../optimized/utils/ckpt_trans.py) · [前向入口](../optimized/denoise/opt_implement.py)

单阶段独立转换命令（需 CUDA 重建十步 AdaRMSNorm 调制表）：

```bash
uv run --locked --project envs/optimized python -m optimized.utils.ckpt_trans \
    checkpoints/pi05_libero_pytorch/model.safetensors denoise
```

官方文件提供动作投影、expert 投影、时间 MLP 和各层 AdaRMSNorm 参数。236 项 denoise amax 中，转换使用 72 项投影输入和 54 项 Q/K/V 峰值。校准器对 K、V 分别取对应前缀与后缀峰值的最大值，转换器读取该联合峰值。[校准方法与字段](#calibration)

### 文件结构

文件使用点分隔的扁平 key。`FP8Linear` 表示一个投影的四个张量，18 层均使用相同结构。

```text
denoise_opt.safetensors
├── action_in_proj.{weight,bias}
├── action_out_proj.{weight,bias}
├── schedule.dt
└── gemma_expert
    ├── rotary_emb.{cos_half_bf16,sin_half_bf16}
    ├── adarms.{alpha,shift,gate}
    └── layers.{i}                         i = 0..17
        ├── self_attn
        │   ├── qkv_proj                   FP8Linear
        │   ├── q.{input_quant_scale,input_quant_inv_scale}
        │   ├── k.{input_quant_scale,input_quant_inv_scale}
        │   ├── v.{input_quant_scale,input_quant_inv_scale}
        │   ├── score_scale
        │   ├── pv_dequant_scale
        │   └── o_proj                     FP8Linear
        └── mlp
            ├── gate_up_proj               FP8Linear
            └── down_proj                  FP8Linear
```

### FP8 投影字段

同一个融合投影的各分支共用输入尺度 `s_x`。每个原始权重矩阵 `W_b` 独立计算 `s_w,b = FP32(amax(abs(W_b)) × FP32(1/448))`，以该尺度量化为 E4M3，再按算子行布局打包。`s_x` 使用同一 FP32 计算顺序，amax 取自原有激活校准文件。

| 字段 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `fp8_weight` | FP8&nbsp;E4M3 | `[O,I]` | 每个原始分支权重转 FP32，除以该分支的 `s_w,b` 后转为 E4M3，按下述行布局打包 |
| `input_quant_scale` | FP32 | `[1]` | 投影输入的量化除数 `s_x` |
| `input_quant_inv_scale` | FP32 | `[1]` | 量化除数的倒数 `FP32(1 / s_x)` |
| `accum_dequant_scale` | FP32 | 见下表 | 各原始分支的 GEMM 写回系数 `FP32(s_x × s_w,b)` |

### 算子张量表

四种 FP8 投影均无偏置。下表省略 `gemma_expert.layers.{i}.` 前缀。

| 投影 | <span style="white-space:nowrap">实&#8288;例</span> | E4M3 权重形状 | FP32 累加器系数形状 | <span style="white-space:nowrap">项&#8288;数</span> |
| --- | ---: | --- | --- | ---: |
| `self_attn.qkv_proj` | 18 | `[2560,1024]` | `[3]`，Q、K、V | 72 |
| `self_attn.o_proj` | 18 | `[1024,2048]` | `[1]` | 72 |
| `mlp.gate_up_proj` | 18 | `[8192,1024]` | `[2]`，Gate、Up | 72 |
| `mlp.down_proj` | 18 | `[1024,4096]` | `[1]` | 72 |
| **合计** | **72** | | | **288** |

Joint attention 每层另存 8 个 FP32 标量，形状均为 `[1]`。下表省略 `gemma_expert.layers.{i}.self_attn.` 前缀。

| 字段 | 用途 | <span style="white-space:nowrap">项&#8288;数</span> |
| --- | --- | ---: |
| `{q,k,v}.input_quant_scale` | Q、K、V 各自的量化除数，前后缀共用 K、V 尺度 | 54 |
| `{q,k,v}.input_quant_inv_scale` | QKV 投影写出后缀 Q、K、V 时使用的倒数 | 54 |
| `score_scale` | QK 分数乘以 `(s_q × s_k) / 16` 后以 FP32 进入 softmax | 18 |
| `pv_dequant_scale` | 指数值按 448 倍量化，PV 累加结果乘回 `s_v × FP32(1/448)` | 18 |
| **合计** | | **144** |

其余 10 个张量包括时间调制表、RoPE 半宽表、动作输入输出投影和 Euler 步长 `dt = FP32(-0.1)`。下表的调制字段省略 `gemma_expert.adarms.`，RoPE 字段省略 `gemma_expert.rotary_emb.`，其余均为根字段。

| 字段 | dtype | shape | <span style="white-space:nowrap">项&#8288;数</span> |
| --- | --- | --- | ---: |
| `{alpha,shift}` | FP32 | `[10,37,1024]` | 2 |
| `gate` | BF16 | `[10,36,1024]` | 1 |
| `{cos,sin}_half_bf16` | BF16 | `[978,128]` | 2 |
| `action_in_proj.weight` | FP32 | `[1024,32]` | 1 |
| `action_in_proj.bias` | FP32 | `[1024]` | 1 |
| `action_out_proj.weight` | FP32 | `[32,1024]` | 1 |
| `action_out_proj.bias` | FP32 | `[32]` | 1 |
| `schedule.dt` | FP32 | `[]` | 1 |
| **合计** | | | **10** |

### 物理布局与加载

- **QKV** 按 Q 的 2048 行、K 的 256 行、V 的 256 行排列。每个 Q/K head 的 256 行沿 RoPE 维度分成两个半区，每次从下半区、上半区各取 8 行交错打包。V 的行连续存储。128 行一个 CTA，编号 0–15、16–17、18–19 分别使用 Q、K、V 系数。
- **Gate/Up** 各有 4096 行，每 8 行 Gate 与 8 行 Up 交错存储。全部 10 个 token 的 Gate 和 Up 累加值分别使用系数 0 和 1。
- **AdaRMSNorm** 从 FP32 时间 1.0 开始，每步累加 `schedule.dt`。逐步以 FP64 计算正弦与余弦时间嵌入，再以 FP32 运行官方时间 MLP 和各 Norm 的调制投影。`alpha` 保存有效乘数 `1 + scale`，`shift` 保存偏移，`gate` 用于残差门控。第 `2*i` 和 `2*i+1` 项分别供第 `i` 层的 attention 和 FFN 使用，最终 Norm 读取第 36 项的 `alpha` 和 `shift`。[时间调制与 Euler 参考实现](../optimized/denoise/reference.py)
- **RoPE** 的两张表覆盖位置 0 至 977，按有效前缀长度加后缀 token 下标取行。

metadata 仅保存 `format=denoise_static_v2`，约定 18 层、`head_dim=256`、`rms_norm_eps=1e-6` 和十步调度。运行时从该文件加载全部 denoise 权重，调用时传入 prefill 的 KV、前缀 mask 和 FP32 noise。PyTorch reference 从官方模型读取原始参数。[加载器](../optimized/model.py)

### NVFP4 格式（`denoise_static_v8`）

`checkpoints/pi05_libero_pytorch/denoise_nvfp4_opt.safetensors`（`172.30 MiB`）使用 `denoise_static_v8` 格式，共 **298 个张量**，供 `PRECISION=nvfp4` 或 `DENOISE_PRECISION=nvfp4` 使用。独立转换命令（需 CUDA 重建十步 AdaRMSNorm 调制表）：

```bash
uv run --locked --project envs/optimized python -m optimized.utils.ckpt_trans \
    checkpoints/pi05_libero_pytorch/model.safetensors denoise_nvfp4
```

顶层 10 个共享张量（`action_{in,out}_proj`、`schedule.dt`、RoPE、`adarms.{alpha,shift,gate}`）以及 18 层 Joint Attention 的 144 个 FP32 缩放标量与 `denoise_static_v2` 完全一致；18 层全部 4 个线性投影均改为带 block-16 Hadamard 旋转（RHT-16）的 W4A4 NVFP4 离线打包（每投影 2 个张量，共 144 个）：

| 投影（0–17 层） | `nvfp4_packed` (`U8`) | 缓冲区组成 `[SFA \| W_fp4]` | `weight_global_scale` (`F32`) | 行布局说明 |
| --- | --- | --- | --- | --- |
| `self_attn.qkv_proj` | `[1474560]` | `160 KiB + 1,280 KiB` | `[2560]` | Q/K 保持 8 行 RoPE 半区交错，V 连续 |
| `self_attn.o_proj` | `[1179648]` | `128 KiB + 1,024 KiB` | `[1024]` | 逐行 RHT-16 + 逐行全局缩放 |
| `mlp.gate_up_proj` | `[4718592]` | `0.5 MiB + 4.0 MiB` | `[2, 4096]` | 8 行 Gate / 8 行 Up 交错 |
| `mlp.down_proj` | `[2359296]` | `0.25 MiB + 2.0 MiB` | `[1024]` | 逐行 RHT-16 + 逐行全局缩放 |

metadata 仅保存 `format=denoise_static_v8`，运行时由 `optimized/denoise/opt_implement.py` 按 `PRECISION` / `DENOISE_PRECISION` 懒加载对应后端。

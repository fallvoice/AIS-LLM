# AIS-LLM 快速参考

## 项目结构

```
ais_llm_final/
├── run_final.py        # Encoder 训练/微调/推理 (核心)
├── run_decoder.py      # Decoder 训练/生成简报
├── run_eval.py         # 误差分析
├── evaluation.py       # 评估指标计算 (被 run_eval 调用)
├── models/             # 模型定义
│   ├── time_series_encoder.py   # RevIN + Inverted Embedding + Transformer + Multi-Scale Attn
│   ├── prompt_encoder.py        # PromptBuilder + LLM加载 + Reprogramming
│   ├── semantic_adapter.py      # SemanticAdapter (替代Reprogramming)
│   ├── cross_modal_alignment.py # Cross-Attention 融合
│   ├── task_heads.py            # 三个任务头 + MultiTaskLoss
│   ├── decoder.py               # ExplanationGenerator + LLMDecoder (QLoRA)
│   └── unified_encoder.py       # Stage 3 全链路用的完整 pipeline
└── labels/             # 标签生成
    ├── anomaly_labels.py        # STAD 论文的异常注入
    └── cri_labels.py            # COL 论文的 CRI 计算
```

## 环境安装

```powershell
pip install torch transformers accelerate numpy

# Decoder 训练额外需要
pip install peft bitsandbytes
```

---

## LLM 加载规则

缓存 (.cache/) 存在且样本数匹配时, 自动使用缓存, 不加载 LLM。

| 命令 | 有缓存时 | 无缓存时 |
|------|----------|----------|
| train (Stage 1) | 跳过缓存, 直接 Stage 2 | 加载 LLM 生成缓存 |
| train (Stage 2) | 用缓存, 不加载 LLM | — |
| eval (基础) | 用缓存, 不加载 LLM | 需要 --llm |
| eval --anomaly | 必须加载 LLM (数据被修改) | 必须加载 LLM |
| train_decoder | Encoder用缓存, 只加载Decoder LLM | 加载两个 LLM |
| generate | 必须加载 LLM (Encoder在线 + Decoder在线) | 必须 --llm |
| finetune | 必须加载 LLM | 必须加载 LLM |
| demo (实时) | 必须加载 LLM (Encoder + Decoder 常驻) | 必须 --llm |

---

## 完整流程 (按顺序执行)

### 第 1 步: Encoder 训练

```powershell
python run_final.py train --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/ --epochs 100 --batch 8 --lr 5e-5
```

自动完成 Stage 1 (预缓存 ~30min) + Stage 2 (训练 ~10h)。
缓存已存在时自动跳过 Stage 1, 直接进入 Stage 2。
输出: `best_model.pt` + `./data/piraeus/.cache/`

### 第 1.5 步: 断点续训 (可选, 不加载 LLM)

```powershell
python run_final.py train --csv_dir ./data/piraeus/ --epochs 200 --batch 8 --lr 2e-5 --resume best_model.pt
```

从上次保存的 epoch 继续训练, 恢复 model/optimizer/scheduler 完整状态。
缓存自动复用, 不加载 LLM。适用于: 降低学习率继续训练、增加 epoch 上限、早停后觉得还没收敛。

### 第 2 步: 评估 (不加载 LLM)

```powershell
# 轨迹评估 — MSE/MAE/ADE/FDE
python run_eval.py --csv_dir ./data/piraeus/ --checkpoint best_model.pt
```

输出: 终端打印评估报告 + `eval_results.pt`

### 第 3 步: 异常检测评估 (需要 LLM)

```powershell
python run_eval.py --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/ --checkpoint best_model.pt --anomaly --anomaly_type mixed
```

可选参数: `--anomaly_type shift/heading/speed/mixed`, `--anom_d 1`, `--anom_r 0.1`, `--anom_rho 0.2`

### 第 4 步: Decoder 训练 (可选, Encoder 用缓存)

```powershell
python run_decoder.py train_decoder --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/ --encoder_ckpt best_model.pt --epochs 10 --batch 2
```

输出: `decoder_adapter/` (LoRA 权重, ~10MB)

### 第 5 步: 生成海事简报 (可选, Encoder 用缓存)

```powershell
python run_decoder.py generate --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/ --encoder_ckpt best_model.pt --decoder_ckpt decoder_adapter/
```

输出: `briefings.json`

### 第 6 步: 实时推理演示 (需要 LLM)

```powershell
# 完整演示: Encoder + Decoder (预测 + 简报)
python run_realtime.py demo --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/ --encoder_ckpt best_model.pt --decoder_ckpt decoder_adapter/

# 轻量演示: 只输出数值预测, 不加载 Decoder
python run_realtime.py demo --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/ --encoder_ckpt best_model.pt --no-decoder
```

从已有数据模拟实时 AIS 流, 逐步滑窗推进, 每步输出预测+简报。
输出: 终端实时打印 + `realtime_results.json`

### 第 7 步: 全链路微调 (可选, 需要 LLM)

```powershell
python run_final.py finetune --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/ --checkpoint best_model.pt --epochs 5 --lr 1e-5 --batch 4
```

输出: `best_finetuned.pt`

### 清除缓存

```powershell
python run_final.py clean --csv_dir ./data/piraeus/
```

更换 LLM、修改数据、修改 --max_prompt_len 后需要执行。

### 检查缓存维度一致性

```powershell
python -c "import json; t=json.load(open('./data/piraeus/.cache/train.meta.json'))['shape']; v=json.load(open('./data/piraeus/.cache/val.meta.json'))['shape']; print(f'train: {t}'); print(f'val:   {v}'); print('OK' if t[1]==v[1] else 'L不一致, 需要clean重建')"
```

---

## 各步骤输出文件一览

| 步骤 | 输出文件 | 大小 | 说明 |
|------|----------|------|------|
| 训练 Stage 1 | `.cache/train.npy` | ~30GB | LLM 缓存, memmap 不占内存 |
| 训练 Stage 1 | `.cache/val.npy` | ~7GB | LLM 缓存, memmap 不占内存 |
| 训练 Stage 2 | `best_model.pt` | ~130MB | Encoder 权重 + optimizer/scheduler 状态 (支持续训) |
| 评估 | `eval_results.pt` | ~几MB | 详细评估数据 (含预测+GT) |
| Decoder 训练 | `decoder_adapter/` | ~10MB | LoRA 权重 |
| 简报生成 | `briefings.json` | ~几MB | 自然语言简报 |
| 实时演示 | `realtime_results.json` | ~几MB | 逐步预测+简报 |
| Stage 3 | `best_finetuned.pt` | ~110MB | 微调后权重 |

---

## 关键参数速查

### run_final.py train

| 参数 | 默认 | 说明 |
|------|------|------|
| --csv_dir | 必填 | CSV 数据目录 |
| --llm | Qwen/Qwen2-1.5B | LLM 路径 (首次必填, 缓存后可省) |
| --batch | 8 | 训练 batch (Stage 2 无 LLM, 可开大) |
| --cache_batch | 8 | 缓存 batch (Stage 1 有 LLM, 受显存限制) |
| --epochs | 100 | 最大轮数 |
| --patience | 15 | 早停 |
| --lr | 1e-4 | 学习率 (推荐 5e-5 避免 cosine 重启 nan) |
| --grad_accum | 4 | 梯度累积, 有效 batch = batch × 4 |
| --tasks | trajectory | 可选: trajectory,anomaly,collision |
| --no-amp | | 关闭混合精度 |
| --resume | 空 | 从 checkpoint 恢复训练, 如 best_model.pt |

### run_final.py finetune

| 参数 | 默认 | 说明 |
|------|------|------|
| --checkpoint | 必填 | Stage 2 的 best_model.pt |
| --llm | 必填 | LLM 路径 (Stage 3 需要在线) |
| --epochs | 5 | 微调轮数 |
| --lr | 1e-5 | 学习率 (比 Stage 2 小) |
| --batch | 4 | LLM 在线, 显存紧张 |

### run_eval.py

| 参数 | 默认 | 说明 |
|------|------|------|
| --csv_dir | 必填 | 数据目录 (需要与训练相同) |
| --checkpoint | 必填 | best_model.pt |
| --llm | 空 | 有缓存时不需要, 异常评估时必填 |
| --anomaly | 关 | 启用异常检测评估 |
| --anomaly_type | mixed | shift / heading / speed / mixed |
| --anom_d | 1 | 偏移强度 {1, 2} |
| --anom_r | 0.1 | 异常轨迹占比 {0.05, 0.1} |
| --anom_rho | 0.2 | 轨迹内异常点占比 {0.05, 0.1, 0.2} |
| --grid_size | 0.005 | 经纬度网格大小 (度) |

### run_decoder.py train_decoder

| 参数 | 默认 | 说明 |
|------|------|------|
| --encoder_ckpt | 必填 | Encoder 权重 |
| --llm | 必填 | LLM 路径 (Decoder 需要) |
| --batch | 2 | Decoder LLM 在线, 显存紧张 |
| --lr | 2e-4 | LoRA 学习率 |
| --lora_rank | 16 | LoRA 秩 |
| --lora_alpha | 32 | LoRA alpha |
| --epochs | 10 | 训练轮数 |

### run_decoder.py generate

| 参数 | 默认 | 说明 |
|------|------|------|
| --encoder_ckpt | 必填 | Encoder 权重 |
| --decoder_ckpt | decoder_adapter/ | LoRA 权重目录 |
| --llm | 必填 | LLM 路径 (Decoder 需要) |
| --max_samples | 100 | 最多处理样本数 |
| --max_tokens | 256 | 生成最大 token 数 |
| --temperature | 0.7 | 采样温度 |

### run_realtime.py demo

| 参数 | 默认 | 说明 |
|------|------|------|
| --csv_dir | 必填 | AIS 数据目录 |
| --llm | 必填 | LLM 路径 |
| --encoder_ckpt | 必填 | Encoder 权重 |
| --decoder_ckpt | decoder_adapter/ | Decoder LoRA 权重 |
| --no-decoder | 关 | 不加载 Decoder, 只输出数值预测 |
| --traj_index | 0 | 选择哪条航迹模拟 |
| --max_steps | 20 | 最大推理步数 |
| --interval_sec | 1.0 | 步间等待秒数 (模拟实时) |
| --temperature | 0.7 | 简报采样温度 |

---

## 数据格式

CSV 文件, 必须包含 4 列 (不区分大小写):

| 列名 | 含义 | 单位 |
|------|------|------|
| lat / latitude | 纬度 | 度 |
| lon / longitude | 经度 | 度 |
| speed / sog | 对地速度 | 节 |
| course / cog | 对地航向 | 度 |

支持分隔符: 逗号、竖线、Tab、分号。
所有 CSV 放在同一目录下, 用 --csv_dir 指定。

---

## 常见问题

**缓存 L 维度不一致**: 运行检查命令 (见上方), 如果 train 和 val 的 L 不同, 执行 clean 后重新训练。

**训练出现 nan**: lr=1e-4 在 cosine 重启时可能梯度爆炸, 改用 lr=5e-5。

**CUDA out of memory (Stage 1)**: 降低 --cache_batch 到 4 或 2。

**CUDA out of memory (Stage 2)**: 降低 --batch 到 4, 或关闭 AMP (--no-amp)。

**Windows 多进程报错**: 已自动处理 (Windows 上 num_workers=0)。

**缓存占用磁盘过大**: 缓存文件 ~37GB, 训练完成后可以删除 (.cache 目录), 但再次评估/推理同目录数据时需要重建或指定 --llm。

**断点续训 lr 不生效**: --resume 会恢复 optimizer 内部的 lr 状态。如果想用新的 lr, 不用 --resume, 改用手动加载: 先 train 不带 --resume 但带更低的 --lr, checkpoint 的 model 权重会通过缓存自动对齐。或者用 --resume 时 lr 参数仍会作为 optimizer 的初始 lr 但会被恢复的 scheduler 覆盖。如果需要强制新 lr, 不带 --resume 而是新起训练从头。

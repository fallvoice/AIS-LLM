# AIS-LLM 完整操作手册

## 目录结构

```
ais_llm_final/
├── run_final.py              ← 唯一入口脚本 (4个子命令)
├── models/
│   ├── time_series_encoder.py   # RevIN + Inverted Embedding + Pre-LN Transformer + Multi-Scale Attention
│   ├── prompt_encoder.py        # PromptBuilder + LLM加载/冻结 + ReprogrammingLayer
│   ├── semantic_adapter.py      # SemanticAdapter (替代Reprogramming的领域适配)
│   ├── cross_modal_alignment.py # Cross-Attention融合 (Q=H_ts, K/V=H_llm)
│   ├── task_heads.py            # TrajectoryPredictor + AnomalyDetector + CollisionRiskAssessor + MultiTaskLoss
│   ├── unified_encoder.py       # AISLLMEncoder (Stage 3全链路用的完整pipeline)
│   └── __init__.py
└── data/
    └── __init__.py
```

## 环境要求

```bash
pip install torch transformers accelerate numpy
```

- Python >= 3.9
- PyTorch >= 2.0 (需要CUDA支持)
- GPU: 至少 8GB 显存 (RTX 3070 / 3080 / 4060 以上)
- 磁盘: Stage 1 缓存需要 ~50GB 可用空间 (Piraeus数据集)
- LLM模型: Qwen2-1.5B (约3GB, 首次运行自动下载, 或指定本地路径)

## 数据格式

CSV文件, 每个文件代表一条或多条航迹, 必须包含4列:

| 列名 (不区分大小写) | 含义 | 单位 |
|---|---|---|
| lat / latitude | 纬度 | 度 |
| lon / longitude / lng | 经度 | 度 |
| speed / sog | 对地速度 | 节 |
| course / cog | 对地航向 | 度 |

支持分隔符: 逗号、竖线、Tab、分号 (自动检测)。文件放在同一目录下即可。

---

## 操作 1: 主训练 (Stage 1 + Stage 2)

```bash
python run_final.py train --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/
```

### 完整参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--csv_dir` | (必填) | CSV数据目录 |
| `--llm` | Qwen/Qwen2-1.5B | LLM路径, HuggingFace名或本地路径 |
| `--seq_len` | 18 | 输入序列长度 (论文=18) |
| `--pred_len` | 24 | 预测序列长度 (论文=24) |
| `--batch` | 8 | Stage 2 训练batch size |
| `--cache_batch` | 8 | Stage 1 预缓存batch size (受GPU显存限制) |
| `--epochs` | 100 | 最大训练轮数 |
| `--patience` | 15 | 早停耐心值 (论文=15) |
| `--lr` | 1e-4 | 学习率 (论文=1e-4) |
| `--grad_accum` | 4 | 梯度累积步数, 有效batch=batch×grad_accum |
| `--max_prompt_len` | 512 | prompt最大token长度 |
| `--interval` | "1 minute" | 采样间隔描述 (写入prompt文本) |
| `--tasks` | trajectory | 任务, 逗号分隔: trajectory,anomaly,collision |
| `--amp / --no-amp` | 开启 | 混合精度训练 |

### 内部执行流程

**Stage 1 (自动, 约30分钟):**

1. 读取 `--csv_dir` 下所有CSV, 解析为航迹列表
2. 80/20 按航迹级别划分训练集/验证集 (seed=42)
3. 滑窗切分: 每条航迹按 stride=1 切成 (18+24=42) 点的窗口
4. 加载 Qwen2-1.5B 到 GPU, 冻结全部参数
5. 对每个训练样本: 构建prompt → tokenize → LLM前向 → 得到H_llm (B, L, 1536)
6. 以float16存入 `./data/piraeus/.cache/train.npy`
7. 对验证集重复同样操作, 存入 `val.npy`
8. 释放LLM, 清空GPU显存

**Stage 2 (自动, 约3小时/100 epochs on RTX 3070):**

9. 从磁盘加载缓存的 H_llm
10. 构建 AISLLMModel (TS Encoder + SemanticAdapter + CrossModal + TaskHeads, ~28M参数)
11. 优化器: AdamW (lr=1e-4, weight_decay=1e-4, betas=(0.9, 0.999))
12. 学习率: CosineAnnealingWarmRestarts (T_0=10, eta_min=1e-6)
13. 训练循环: forward → loss → backward → clip_grad(1.0) → step
14. 每个epoch结束后在验证集上评估, 保存最佳模型为 `best_model.pt`
15. 如果连续15个epoch验证loss不下降, 触发早停

### 输出文件

| 文件 | 位置 | 说明 |
|---|---|---|
| `.cache/train.npy` | csv_dir下 | 训练集LLM缓存 (~43GB) |
| `.cache/val.npy` | csv_dir下 | 验证集LLM缓存 (~11GB) |
| `.cache/*.meta.json` | csv_dir下 | 缓存shape元信息 |
| `best_model.pt` | 工作目录 | 最佳模型权重 (~110MB) |

### 再次运行

缓存已存在时会自动跳过 Stage 1, 直接进入 Stage 2:

```bash
# 改了超参, 重新训练 (不需要重新缓存)
python run_final.py train --csv_dir ./data/piraeus/ --llm E:/models/qwen2-1.5b/ \
    --lr 5e-5 --batch 16 --epochs 50
```

---

## 操作 2: 全链路微调 (Stage 3, 可选)

Stage 3 将 Stage 2 训练好的权重加载到论文的完整 pipeline (含 LLM + Reprogramming) 中, 用小学习率微调。这一步是可选的, 目的是让 Reprogramming 参数也参与训练, 使系统与论文描述形式上完全一致。

```bash
python run_final.py finetune \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --checkpoint best_model.pt \
    --epochs 5 \
    --lr 1e-5 \
    --batch 4
```

### 完整参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--checkpoint` | (必填) | Stage 2 的 best_model.pt |
| `--epochs` | 5 | 微调轮数 (不需要太多) |
| `--lr` | 1e-5 | 学习率 (比Stage 2小10倍) |
| `--batch` | 4 | batch size (LLM在GPU上, 显存紧张) |
| `--patience` | 5 | 早停耐心值 |
| 其余参数 | 同train | 必须与Stage 2一致 |

### 内部执行流程

1. 构建完整的 AISLLMEncoder (含 LLM + Reprogramming)
2. 加载LLM到GPU, 冻结LLM参数
3. 从 `best_model.pt` 加载 TS Encoder / CrossModal / TaskHeads 的权重
4. Reprogramming Layer 使用随机初始化 (将从头学习)
5. 每个batch: prompt → Reprogramming偏移 → 冻结LLM → H_llm → CrossModal → TaskHeads
6. 可训练参数: TS Encoder (11.6M) + Reprogramming (0.8M) + CrossModal (1.8M) + TaskHeads (0.3M)
7. 冻结参数: LLM (1544M)
8. 保存最佳模型为 `best_finetuned.pt`

### 为什么Stage 3慢但只需要5个epoch

每个batch都要跑LLM前向推理 (~800ms), 所以每个epoch约1-2小时。但因为 TS Encoder / CrossModal / TaskHeads 已经从 Stage 2 获得了良好的初始化, 只有 Reprogramming 的 0.8M 参数需要从头学习, 所以 5 个 epoch 足够收敛。

### 输出文件

| 文件 | 说明 |
|---|---|
| `best_finetuned.pt` | 微调后的完整模型权重 |

---

## 操作 3: 推理

```bash
python run_final.py predict \
    --csv_dir ./data/new_trajectories/ \
    --llm E:/models/qwen2-1.5b/ \
    --checkpoint best_model.pt
```

### 完整参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--csv_dir` | (必填) | 待预测的CSV数据目录 |
| `--llm` | Qwen/Qwen2-1.5B | LLM路径 (推理时需要在线) |
| `--checkpoint` | (必填) | best_model.pt 或 best_finetuned.pt |
| `--batch` | 16 | 推理batch size (可以开大) |
| `--tasks` | trajectory | 要执行的任务 |

### 内部执行流程

1. 读取CSV, 滑窗切分 (只有输入, 没有目标)
2. 加载LLM + 加载训练好的模型权重
3. 对每个batch: prompt → LLM → SemanticAdapter → TS Encoder → CrossModal → TaskHeads
4. 收集所有预测结果, 保存为 `predictions.pt`

### 输出文件

| 文件 | Shape | 说明 |
|---|---|---|
| `predictions.pt` | (N, 24, 4) | 未来24步的 [lat, lon, SOG, COG] |

如果开启了多任务:

| 任务 | 输出Shape | 含义 |
|---|---|---|
| trajectory | (N, 24, 4) | 未来轨迹 [纬度, 经度, 速度, 航向] |
| anomaly | (N, 2) | [正常分数, 异常分数], softmax后为概率 |
| collision | (N, 1) | CRI碰撞风险指数, 范围[0,1] |

### 使用预测结果

```python
import torch

# 加载预测
preds = torch.load("predictions.pt")  # (N, 24, 4)

# 第 i 个窗口的预测
i = 0
future_lat = preds[i, :, 0]   # 24个未来纬度
future_lon = preds[i, :, 1]   # 24个未来经度
future_sog = preds[i, :, 2]   # 24个未来速度
future_cog = preds[i, :, 3]   # 24个未来航向
```

---

## 操作 4: 清除缓存

```bash
python run_final.py clean --csv_dir ./data/piraeus/
```

删除 `./data/piraeus/.cache/` 目录。以下情况需要清除缓存后重新运行 Stage 1:

- 更换了LLM模型 (如从 Qwen2-1.5B 换成 LLaMA-3-8B)
- 修改了 PromptBuilder 的模板
- 修改了 `--max_prompt_len`
- 更换了数据集或修改了预处理方式
- 修改了 `--seq_len` (影响prompt内容)

---

## 完整流程示例

### 场景1: 首次训练 (推荐)

```bash
# 第一步: 主训练 (自动预缓存 + 训练)
python run_final.py train \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --epochs 100 \
    --batch 8 \
    --tasks trajectory

# 第二步: 推理
python run_final.py predict \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --checkpoint best_model.pt
```

总耗时: ~3.5小时 (30分钟缓存 + 3小时训练)

### 场景2: 追求论文100%一致

```bash
# 第一步: 主训练
python run_final.py train \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --epochs 100

# 第二步: 全链路微调
python run_final.py finetune \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --checkpoint best_model.pt \
    --epochs 5 --lr 1e-5 --batch 4

# 第三步: 用微调后的模型推理
python run_final.py predict \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --checkpoint best_finetuned.pt
```

总耗时: ~13.5小时 (30分钟缓存 + 3小时训练 + 10小时微调)

### 场景3: 多任务训练

```bash
python run_final.py train \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --tasks trajectory,anomaly,collision
```

注意: anomaly 和 collision 任务需要对应的标签数据。当前代码的 DataLoader 只提供了 trajectory 的 target。要支持多任务训练, 需要额外实现:
- 异常标签生成 (按论文 Li et al. 2024 方法合成)
- CRI标签计算 (按论文 Tritsarolis et al. 2023 方法从船舶对中计算)

### 场景4: 调参后重训

```bash
# 不需要重新缓存, 直接改超参训练
python run_final.py train \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --lr 5e-5 --batch 16 --epochs 200 --patience 30
```

### 场景5: 换数据集 (DMA)

```bash
# DMA数据集是10分钟间隔
python run_final.py train \
    --csv_dir ./data/dma/ \
    --llm E:/models/qwen2-1.5b/ \
    --interval "10 minutes"
```

---

## 论文超参对照表

| 参数 | 论文值 | 代码默认值 | 对应位置 |
|---|---|---|---|
| 输入长度 | 18 | 18 | --seq_len |
| 预测长度 | 24 | 24 | --pred_len |
| d_model | 512 | 512 | AISTimeSeriesEncoder |
| Transformer层数 | 2 | 2 | n_encoder_layers |
| 注意力头数 | 8 | 8 | nhead |
| FFN维度 | 2048 | 2048 | dim_feedforward |
| 时间尺度 | [1,4,16,32] | [1,4,16,32] | scales |
| Dropout | 0.1 | 0.1 | dropout |
| 学习率 | 1e-4 | 1e-4 | --lr |
| lr_min | 1e-6 | 1e-6 | eta_min |
| 权重衰减 | 1e-4 | 1e-4 | weight_decay |
| T_0 | 10 | 10 | CosineAnnealingWarmRestarts |
| 梯度裁剪 | 1.0 | 1.0 | clip_grad_norm |
| 早停patience | 15 | 15 | --patience |
| batch_size | 8 | 8 | --batch |
| 梯度累积 | 4 | 4 | --grad_accum |
| 有效batch | 32 | 32 | batch × grad_accum |
| 任务权重λ1 (traj) | 2.0 | 2.0 | MultiTaskLoss |
| 任务权重λ2 (anom) | 1.5 | 1.5 | MultiTaskLoss |
| 任务权重λ3 (coll) | 1.5 | 1.5 | MultiTaskLoss |
| 异常类权重 | [0.3, 0.7] | [0.3, 0.7] | MultiTaskLoss |
| Label smoothing | 0.1 | 0.1 | MultiTaskLoss |
| Huber delta | 0.1 | 0.1 | MultiTaskLoss |
| LLM | Qwen2-1.5B | Qwen2-1.5B | --llm |

---

## 常见问题

**Q: CUDA out of memory**
降低 `--cache_batch` (Stage 1) 或 `--batch` (Stage 2/3)。Stage 2 不占LLM显存, 可以开到16甚至32。Stage 3 LLM在GPU上, batch只能开到4左右。

**Q: 缓存文件太大**
代码在缓存超过30GB时会自动截断token长度。也可以用更短的 `--max_prompt_len` (如128) 减小缓存体积。

**Q: 想用其他LLM**
`--llm` 支持任何HuggingFace AutoModel兼容的模型路径。换模型后必须 `clean` 再重新训练。

**Q: Stage 2 和 Stage 3 的区别**
Stage 2 不需要LLM在场, 用 SemanticAdapter 替代 Reprogramming, 速度快 (~3h)。Stage 3 加回LLM + Reprogramming 做微调, 速度慢 (~10h) 但与论文形式完全一致。两者精度差异很小, 推荐只跑 Stage 2。

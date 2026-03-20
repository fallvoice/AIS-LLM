# AIS-LLM 完整管线技术文档

## Encoder → Decoder → 海事简报

**论文**: *AIS-LLM: A Unified Framework for Maritime Trajectory Prediction, Anomaly Detection, and Collision Risk Assessment with Explainable Forecasting* (Park et al., 2025)

**代码仓库**: `ais_llm_final/`

---

## 一、系统总览

```
AIS CSV 数据
    │
    ▼
┌──────────────────────────────────────────────────────┐
│                    ENCODER 侧                         │
│                                                       │
│  ┌─────────────┐       ┌──────────────────────────┐  │
│  │ 数值路径     │       │ 语言路径                  │  │
│  │             │       │                          │  │
│  │ x (B,18,4) │       │ x → PromptBuilder        │  │
│  │     │       │       │     → PromptEncoder      │  │
│  │     ▼       │       │       (Frozen Qwen2-1.5B)│  │
│  │  RevIN      │       │     → H_llm_raw          │  │
│  │     │       │       │       (B, L, 1536)       │  │
│  │     ▼       │       │     → SemanticAdapter     │  │
│  │  Inverted   │       │     → H_llm_adapted      │  │
│  │  Embedding  │       │       (B, L, 1536)       │  │
│  │     │       │       └────────────┬─────────────┘  │
│  │     ▼       │                    │                 │
│  │  Pre-LN     │                    │                 │
│  │  Transformer│                    │                 │
│  │  (L=2)      │                    │                 │
│  │     │       │                    │                 │
│  │     ▼       │                    │                 │
│  │  Multi-Scale│                    │                 │
│  │  Temporal   │                    │                 │
│  │  Attention  │                    │                 │
│  │     │       │                    │                 │
│  │     ▼       │                    │                 │
│  │  H_ts       │                    │                 │
│  │  (B,4,512)  │                    │                 │
│  └──────┬──────┘                    │                 │
│         │                           │                 │
│         ▼                           ▼                 │
│     CrossModalAlignment                               │
│     Q=H_ts, K/V=H_llm_adapted                        │
│         │                                             │
│         ▼                                             │
│     H_aligned (B, 4, 512)                             │
│         │                                             │
│    ┌────┼─────────┬────────────┐                      │
│    ▼    ▼         ▼            ▼                      │
│  traj  anom     coll    (数值输出)                     │
│(B,24,4)(B,2)   (B,1)                                  │
└────┬────┬─────────┬────────────────────────────────────┘
     │    │         │
     ▼    ▼         ▼
┌──────────────────────────────────────────────────────┐
│                    DECODER 侧                         │
│                                                       │
│  ExplanationGenerator (规则引擎)                       │
│    数值结果 → ground-truth 解释文本 (训练标签)          │
│                                                       │
│  BriefingPromptBuilder                                │
│    数值结果 → 结构化 prompt                            │
│                                                       │
│  LLMDecoder (QLoRA 微调的 Qwen2-1.5B)                │
│    prompt + explanation → teacher forcing → L_exp     │
│    prompt → autoregressive generation → 简报文本       │
└──────────────────────────────────────────────────────┘
     │
     ▼
  briefings.json
  自然语言海事交通简报
```

---

## 二、Encoder 侧各部件详解

### 2.1 数据输入

**文件**: `run_final.py` → `read_csvs()`, `SlideWindowDataset`

**输入格式**: CSV 文件, 必须包含 4 列: `lat/latitude`, `lon/longitude/lng`, `speed/sog`, `course/cog`

**滑窗切分**:
- 输入窗口 `seq_len=18` 步 (18 分钟, 1 分钟间隔)
- 预测窗口 `pred_len=24` 步 (24 分钟)
- 每条航迹按 stride=1 滑窗切分为多个样本
- 80/20 按航迹级别划分 train/val (RandomState(42) 固定种子)

**输出**:
- `inputs`: `(N, 18, 4)` — 4 列为 [lat, lon, speed, course]
- `targets`: `(N, 24, 4)` — 对应未来 24 步的 ground truth

---

### 2.2 数值路径: TS Encoder

**文件**: `models/time_series_encoder.py` → `AISTimeSeriesEncoder`

完整流水线: RevIN → Inverted Embedding → Pre-LN Transformer × 2 → Multi-Scale Temporal Attention

#### 2.2.1 RevIN (Reversible Instance Normalization)

**类**: `RevIN`

**作用**: 对每个变量独立做 instance normalization, 消除 lat/lon/speed/course 之间的量纲差异。预测阶段通过 `denormalize()` 将输出还原到原始尺度。

**维度**: `(B, 18, 4)` → `(B, 18, 4)`, 同时保存均值/方差供反归一化

**参数**: 可学习的 affine 参数 `γ, β`, 每个变量各一组 (共 8 个标量)

#### 2.2.2 Inverted Embedding

**类**: `InvertedEmbedding`

**作用**: 将时序维度作为特征维度, 每个变量独立投影。论文: "treats each AIS variable as an independent channel"

**维度**: `(B, 18, 4)` → 转置为 `(B, 4, 18)` → Linear(18 → 512) → `(B, 4, 512)`

**含义**: 4 个 token 分别代表 lat/lon/speed/course 变量, 每个 token 是该变量 18 步历史的 512 维表示

#### 2.2.3 Pre-LN Transformer Encoder (L=2)

**类**: `PreLNTransformerEncoderLayer`

**结构 (每层)**:
```
x → LayerNorm → MultiHeadAttention(8 heads) → + x (残差)
  → LayerNorm → FFN(512→2048→512, GELU) → + x (残差)
```

**层数**: 2 层

**作用**: 捕获变量间交互 (如 speed 和 course 的关联)

**维度**: `(B, 4, 512)` → `(B, 4, 512)`

#### 2.2.4 Multi-Scale Temporal Attention

**类**: `MultiScaleTemporalAttention`

**尺度**: `[1, 4, 16, 32]`, 每个尺度 2 个注意力头

**每个尺度 s 的计算**:
1. 可学习权重 `α_s` (softmax 归一化后的尺度权重)
2. Scale-specific positional encoding
3. 独立的注意力计算: `(B, 4, 512)` → `(B, 4, 512)`

**跨尺度融合**:
```
4 个尺度输出 concat → (B, 4, 2048) → Linear(2048→512) → + 残差 → LayerNorm → (B, 4, 512)
```

**最终输出**: `H_ts = (B, 4, 512)` — 多尺度时序表示

---

### 2.3 语言路径: Prompt Encoder + Semantic Adapter

#### 2.3.1 PromptBuilder

**文件**: `models/prompt_encoder.py` → `PromptBuilder`

**作用**: 将数值型 AIS 数据转化为结构化自然语言 prompt

**输入**: `x (B, 18, 4)` + 可选 metadata (MMSI, 时间, 周围船舶)

**输出示例**:
```
A maritime vessel with identifier MMSI001 was tracked for 18 consecutive
time steps every 1 minute. The vessel reported positions [37.8300°N,
23.5800°E], [37.8310°N, 23.5810°E], ... with corresponding course [45.0,
46.0, ...], and speed [12.3, 12.5, ...] every 1 minute. The vessel
traveled a total distance of 3.72 km with an average speed of 12.4 knots
and maximum speed of 13.1 knots. The total trend value was 0.0023.
```

**关键参数**:
- `interval`: 采样间隔描述, 默认 "1 minute"
- `max_points`: prompt 中列出的最大点数, 默认 18 (全部列出)
- `decimal_places`: 数值精度, 默认 4 位小数

#### 2.3.2 PromptEncoder (Frozen LLM)

**文件**: `models/prompt_encoder.py` → `PromptEncoder`

**LLM**: Qwen2-1.5B (1.54B 参数, d_llm=1536, 28 层 transformer)

**流程**:
1. Tokenize prompt 文本 → `input_ids (B, L)`, L ≈ 300-512
2. LLM embedding layer → `token_embeddings (B, L, 1536)`
3. (可选) ReprogrammingLayer: `embeddings += learnable_offset`
4. Frozen LLM forward → `H_llm_raw (B, L, 1536)`

**冻结策略**: LLM 全部 1.54B 参数冻结 (`requires_grad=False`), 梯度可通过但不更新权重

**缓存机制**: H_llm_raw 在 Stage 1 预计算并存为 float16 memmap 到磁盘 (`.cache/train.npy`, `.cache/val.npy`), 训练时直接读取, 不需要加载 LLM

**存储**: train 约 30GB, val 约 7GB (30GB 上限, 超出时截断 token 长度 L)

#### 2.3.3 SemanticAdapter

**文件**: `models/semantic_adapter.py` → `SemanticAdapter`

**论文依据**: Appendix B.1.3 — "further refined using a lightweight Transformer layer to enhance maritime domain specificity"

**作用**: 替代 Reprogramming, 在 LLM 输出端做领域适配, 不需要 LLM 在线

**结构**:
```
H_llm_raw (B, L, 1536)
    → LayerNorm → Self-Attention(8 heads) → + scale * Δ (ReZero 残差)
    → LayerNorm → FFN(1536→3072→1536, GELU) → + scale * Δ (ReZero 残差)
→ H_llm_adapted (B, L, 1536)
```

**ReZero 初始化**: `scale` 参数初始为 0, 训练初期 adapter 输出等于原始 H_llm (恒等映射), 逐渐学习领域适配

**参数量**: ~14.2M (全部可训练)

---

### 2.4 CrossModalAlignment

**文件**: `models/cross_modal_alignment.py` → `CrossModalAlignment`

**论文**: Section 3.3 — "selective cross-attention where time-series embeddings serve as queries and LLM embeddings serve as keys and values"

**结构**:
```
H_llm_adapted (B, L, 1536) → Linear(1536→512) → H_llm_proj (B, L, 512)

CrossAttention(Q=H_ts, K=H_llm_proj, V=H_llm_proj)
    Q: (B, 4, 512)   — 4 个变量 token
    K: (B, L, 512)    — L 个语言 token
    V: (B, L, 512)
    → attn_out (B, 4, 512)

H_aligned = LayerNorm(H_ts + Dropout(attn_out))  → (B, 4, 512)
```

**注意力矩阵含义**: (4 × L) 矩阵, 每个变量 token 从 L 个语言 token 中选择性提取相关语义信息

**参数量**: ~1.8M

---

### 2.5 Task Heads (多任务解码头)

**文件**: `models/task_heads.py`

#### 2.5.1 TrajectoryPredictor

**结构**: `Linear(512→512) → GELU → Dropout → Linear(512→24)`, 逐变量独立预测

**输入**: `H_aligned (B, 4, 512)`

**输出**: `(B, 24, 4)` — 未来 24 步的 [lat, lon, speed, course] (经 RevIN 反归一化)

**Loss**: MAE (L1Loss), λ₁=2.0

#### 2.5.2 AnomalyDetector

**结构**: Mean pool → `Linear(512→256) → GELU → Dropout → Linear(256→2)`

**输入**: `H_aligned (B, 4, 512)` → 均值池化 → `(B, 512)`

**输出**: `(B, 2)` — [正常, 异常] logits, 推理时 softmax 得概率

**Loss**: Weighted Cross-Entropy, w=[0.3, 0.7], label_smoothing=0.1, λ₂=1.5

#### 2.5.3 CollisionRiskAssessor

**结构**: Mean pool → `Linear(512→256) → GELU → Dropout → Linear(256→1) → Sigmoid`

**输入**: `H_aligned (B, 4, 512)` → 均值池化 → `(B, 512)`

**输出**: `(B, 1)` — CRI 碰撞风险指数 ∈ [0, 1]

**Loss**: Weighted Huber Loss (δ=0.1), w_i = 1.0 + 2.0 × target_risk, λ₃=1.5

---

### 2.6 MultiTaskLoss

**文件**: `models/task_heads.py` → `MultiTaskLoss`

**公式**: `L_total = λ₁·L_traj + λ₂·L_anom + λ₃·L_coll + λ₄·L_exp`

| 任务 | Loss 函数 | 权重 λ |
|------|-----------|--------|
| 轨迹预测 | MAE (L1Loss) | 2.0 |
| 异常检测 | Weighted CE + Label Smoothing | 1.5 |
| 碰撞风险 | Weighted Huber (δ=0.1) | 1.5 |
| 解释生成 | CE (next-token prediction) | 1.0 |

训练中未启用的任务传入 None 即可跳过。

---

## 三、Decoder 侧各部件详解

### 3.1 ExplanationGenerator (规则引擎)

**文件**: `models/decoder.py` → `ExplanationGenerator`

**论文**: Appendix C.2 — "Explanation texts are automatically generated from AIS data by converting numerical features into natural language using rule-based methods"

**作用**: 从 Encoder 的数值输出自动生成训练标签 (self-supervised, 不需要人工标注)

**输入**:
- `traj_pred (B, 24, 4)` — 反归一化后的轨迹预测
- `input_data (B, 18, 4)` — 原始输入
- `anom_logits (B, 2)` — 异常 logits (可选)
- `coll_risk (B, 1)` — CRI (可选)
- `metadata` — MMSI 等 (可选)

**规则逻辑**:
1. **速度趋势**: 比较 cur_sog 与 end_sog, 生成 "accelerating/decelerating/maintaining"
2. **航向变化**: 比较 cur_cog 与 end_cog (处理 360° 环绕), 生成 "adjusting to starboard/port/maintaining"
3. **异常评估**: softmax(anom_logits) > 0.7 → "abnormal behavior detected"; > 0.4 → "requires monitoring"; 否则 "normal"
4. **碰撞风险**: CRI > 0.7 → "high"; > 0.4 → "moderate"; > 0.2 → "low"; 否则 "minimal"

**输出示例**:
```
The vessel with MMSI 412345678 is currently at position (37.570°N,
126.980°E), accelerating from 12.3 to 14.1 knots. It is adjusting
course 15 degrees to starboard, from 45 to 60 degrees. Based on
current navigation, the vessel is expected to reach (37.590°N,
127.010°E) within the prediction horizon. Anomaly assessment: normal
navigation pattern detected with low anomaly probability (0.12).
Collision risk: CRI of 0.08 indicates minimal collision risk,
supporting standard maritime operations.
```

---

### 3.2 BriefingPromptBuilder

**文件**: `models/decoder.py` → `BriefingPromptBuilder`

**论文**: C.2 — "dynamic prompts are constructed based on task outputs"

**作用**: 将三个任务头的数值输出压缩为结构化 prompt, 作为 LLM Decoder 的条件输入

**输入**: 与 ExplanationGenerator 相同

**输出格式**:
```
MARITIME TRAFFIC ANALYSIS: Vessel 412345678 at (37.570N, 126.980E),
speed 12.3 kn, course 45 deg. Predicted position (37.590N, 127.010E),
speed 14.1 kn. Anomaly prob: 0.12. CRI: 0.08. Analysis:
```

**设计要点**: prompt 以 "MARITIME TRAFFIC ANALYSIS: " 为固定前缀, 以 " Analysis: " 结尾, 后续由 LLM 自回归续写

---

### 3.3 LLMDecoder (QLoRA)

**文件**: `models/decoder.py` → `LLMDecoder`

**论文**: B.1.4 — "Qwen2-1.7B model, fine-tuned using QLoRA. W = W₀ + α·B·A where only low-rank matrices B and A are trained. This approach updates only about 0.1% of the total parameters."

#### 3.3.1 模型配置

| 项目 | 值 |
|------|-----|
| 基座模型 | Qwen2-1.5B (与 Encoder 侧相同) |
| 量化 | 8-bit (bitsandbytes load_in_8bit) |
| LoRA target | q_proj, v_proj |
| LoRA rank | 16 |
| LoRA alpha | 32 (= 2 × rank) |
| LoRA dropout | 0.05 |
| 可训练参数 | ~2.4M (约 0.15% of 1.5B) |
| max_seq_len | 512 tokens |

**依赖**: `pip install peft bitsandbytes transformers accelerate`

#### 3.3.2 训练流程 (Teacher Forcing)

**论文**: C.3.5 — "The LLM decoder is trained using teacher forcing, where the auto-generated explanation serves as the target sequence."

每个训练 batch 的步骤:

```
1. Encoder 推理 (冻结) → traj_pred, anom_logits, coll_risk
2. ExplanationGenerator(数值结果) → ground-truth 解释文本
3. BriefingPromptBuilder(数值结果) → 结构化 prompt
4. full_text = prompt + explanation
5. Tokenize → input_ids (1, L)
6. labels = input_ids.clone()
7. labels[:, :prompt_len] = -100  ← mask prompt 部分
8. LLM(input_ids, labels=labels) → CE loss (只在 explanation 的 token 上计算)
9. 反向传播 → 只更新 LoRA 参数
```

**关键**: labels 中 prompt 部分被设为 -100 (PyTorch CE loss 自动忽略), loss 只计算在 explanation 部分的 token 上

**优化器**: AdamW, lr=2e-4, weight_decay=1e-4

**调度器**: CosineAnnealingWarmRestarts, T_0=5, eta_min=1e-7

#### 3.3.3 推理流程 (Autoregressive Generation)

**论文**: C.2 — "the decoder generates maritime traffic briefings in an autoregressive manner"

```
1. Encoder 推理 → 数值结果
2. BriefingPromptBuilder(数值结果) → prompt
3. Tokenize(prompt) → input_ids
4. LLM.generate(input_ids, max_new_tokens=256, temperature=0.7, top_p=0.9)
5. Decode 新 token → 自然语言简报
```

**采样策略**: nucleus sampling (top_p=0.9), temperature=0.7

#### 3.3.4 权重保存/加载

- **保存**: `decoder.save_adapter("decoder_adapter/")` — 只保存 LoRA adapter (~10MB)
- **加载**: `decoder.load_adapter("decoder_adapter/")` — 加载基座模型 + adapter

---

## 四、训练流程详解

### 4.1 三阶段训练方案

```
Stage 1: 预缓存 (~30 min, 只跑一次)
  └─ 冻结 LLM 前向推理所有样本 → .cache/train.npy + val.npy → 释放 LLM

Stage 2: Encoder 主训练 (~3-10 小时, 无 LLM)
  └─ TS Encoder + SemanticAdapter + CrossModal + TaskHeads 联合训练
  └─ 输出: best_model.pt

Stage 3: 全链路微调 (可选, ~5-10 小时)
  └─ 加载 Stage 2 权重 + 恢复 LLM + Reprogramming
  └─ 小学习率微调 5-10 epochs
  └─ 输出: best_finetuned.pt

Decoder 训练 (Encoder 训练完成后)
  └─ Encoder 冻结, 只训练 Decoder LoRA
  └─ 输出: decoder_adapter/
```

### 4.2 Encoder 训练超参数 (论文配置)

| 参数 | 值 | 来源 |
|------|-----|------|
| optimizer | AdamW | 论文 Appendix C |
| lr | 1e-4 (推荐实际用 5e-5) | 论文 C |
| weight_decay | 1e-4 | 论文 C |
| betas | (0.9, 0.999) | 论文 C |
| scheduler | CosineAnnealingWarmRestarts | 论文 C |
| T_0 | 10 | 论文 C |
| eta_min | 1e-6 | 论文 C |
| gradient clipping | max_norm=1.0 | 论文 C |
| gradient accumulation | 4 步 | 论文 C |
| early stopping patience | 15 epochs | 论文 C |
| batch_size | 8 | 论文 C |
| AMP | 启用 (混合精度) | 工程优化 |

### 4.3 Decoder 训练超参数

| 参数 | 值 |
|------|-----|
| optimizer | AdamW |
| lr | 2e-4 |
| scheduler | CosineAnnealingWarmRestarts, T_0=5 |
| gradient clipping | max_norm=1.0 |
| batch_size | 2 (显存限制) |
| epochs | 10 |
| patience | 5 |

---

## 五、推理管线: 从 CSV 到简报

### 5.1 命令

```powershell
# 生成海事简报
python run_decoder.py generate \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --encoder_ckpt best_model.pt \
    --decoder_ckpt decoder_adapter/ \
    --max_samples 100 \
    --max_tokens 256 \
    --temperature 0.7
```

### 5.2 完整推理数据流

```
CSV 文件
    │ read_csvs()
    ▼
航迹列表 List[ndarray(T,4)]
    │ 滑窗切分 (stride=18 避免重叠)
    ▼
inputs (N, 18, 4)
    │
    ├──→ TS Encoder ────────────→ H_ts (B, 4, 512)
    │                                    │
    │    ┌──── 有缓存 ────┐              │
    ├──→ │ memmap 读取     │              │
    │    │ H_llm_raw      │              │
    │    └────────────────┘              │
    │    ┌──── 无缓存 ────┐              │
    ├──→ │ PromptBuilder  │              │
    │    │ → PromptEncoder│              │
    │    │ → H_llm_raw    │              │
    │    └────────────────┘              │
    │         │                          │
    │         ▼                          │
    │    SemanticAdapter                 │
    │         │                          │
    │         ▼                          │
    │    H_llm_adapted (B,L,1536)       │
    │         │                          │
    │         └──────────┬───────────────┘
    │                    ▼
    │              CrossModalAlignment
    │                    │
    │                    ▼
    │              H_aligned (B, 4, 512)
    │                    │
    │              ┌─────┼─────────┐
    │              ▼     ▼         ▼
    │           traj   anom      coll
    │          (B,24,4)(B,2)    (B,1)
    │              │     │         │
    │              ▼     ▼         ▼
    │         BriefingPromptBuilder
    │              │
    │              ▼
    │         prompt: "MARITIME TRAFFIC ANALYSIS: ..."
    │              │
    │              ▼
    │         LLMDecoder.generate()
    │         (QLoRA Qwen2-1.5B, autoregressive)
    │              │
    │              ▼
    │         简报文本
    │
    ▼
briefings.json
```

### 5.3 输出格式

```json
{
  "index": 0,
  "input_last_pos": {"lat": 37.8300, "lon": 23.5800},
  "predicted_end_pos": {"lat": 37.8520, "lon": 23.6100},
  "briefing": "The vessel is currently maintaining a stable southeastward course, gradually decelerating from 11.8 knots to 10.5 knots. Collision risk analysis indicates a TCPA of 0.83 and a DCPA of 0.80, both exceeding safety thresholds."
}
```

---

## 六、文件清单与参数总量

### 6.1 模型文件

| 文件 | 类 | 功能 | 可训练参数 |
|------|-----|------|-----------|
| `models/time_series_encoder.py` | `RevIN`, `InvertedEmbedding`, `PreLNTransformerEncoderLayer`, `MultiScaleTemporalAttention`, `AISTimeSeriesEncoder` | 数值路径编码 | ~11.6M |
| `models/prompt_encoder.py` | `PromptBuilder`, `ReprogrammingLayer`, `PromptEncoder` | 语言路径编码 | 0 (LLM 冻结) / 0.8M (Reprogramming) |
| `models/semantic_adapter.py` | `SemanticAdapter` | LLM 输出端领域适配 | ~14.2M |
| `models/cross_modal_alignment.py` | `CrossModalAlignment` | 跨模态融合 | ~1.8M |
| `models/task_heads.py` | `TrajectoryPredictor`, `AnomalyDetector`, `CollisionRiskAssessor`, `MultiTaskLoss` | 多任务解码 + 损失 | ~0.3M |
| `models/decoder.py` | `ExplanationGenerator`, `BriefingPromptBuilder`, `LLMDecoder` | 自然语言生成 | ~2.4M (LoRA) |
| `models/unified_encoder.py` | `AISLLMEncoder` | Stage 3 全链路封装 | — |

### 6.2 运行脚本

| 文件 | 功能 |
|------|------|
| `run_final.py` | Encoder 训练 (Stage 1+2), Stage 3 微调, 清缓存 |
| `run_eval.py` | 评估 (MSE/MAE/ADE/FDE, 异常 P/R/F1/AUC, CRI MAE/RMSE) |
| `run_decoder.py` | Decoder 训练 (QLoRA), 简报生成 |
| `run_realtime.py` | 实时推理演示 (伪实时 AIS 流 → 预测 + 简报) |
| `evaluation.py` | 评估指标计算库 |

### 6.3 参数总量

**Encoder (Stage 2, 不含 LLM)**:

| 组件 | 参数量 |
|------|--------|
| TS Encoder | 11,568,140 |
| Semantic Adapter | 14,160,897 |
| Cross-Modal Alignment | 1,838,592 |
| Trajectory Head | 274,968 |
| **总计** | **~27.8M** |

**Decoder (LoRA only)**:

| 组件 | 参数量 |
|------|--------|
| QLoRA adapter (q_proj + v_proj) | ~2.4M |
| LLM 主体 (冻结 + 8bit 量化) | 1,540M (不更新) |

---

## 七、评估指标

**文件**: `evaluation.py` → `Evaluator`

### 7.1 轨迹预测 (论文 Table 2, 3)

| 指标 | 公式 | 空间 |
|------|------|------|
| MSE | mean((pred - target)²) | 归一化空间 |
| MAE | mean(\|pred - target\|) | 归一化空间 |
| ADE | mean(haversine(pred_pos, target_pos)) | 海里 |
| FDE | haversine(pred_pos[-1], target_pos[-1]) | 海里 |

### 7.2 异常检测 (论文 Table 4)

Precision, Recall, F1-Score, ROC-AUC

### 7.3 碰撞风险 (论文 Table 5)

CRI 的 MAE 和 RMSE

---

## 八、完整命令参考

```powershell
# ── Step 1: Encoder 训练 ──
python run_final.py train \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --epochs 100 --batch 8 --lr 5e-5

# ── Step 1.5: 断点续训 (可选) ──
python run_final.py train \
    --csv_dir ./data/piraeus/ \
    --epochs 200 --batch 8 --lr 2e-5 \
    --resume best_model.pt

# ── Step 2: 评估 ──
python run_eval.py \
    --csv_dir ./data/piraeus/ \
    --checkpoint best_model.pt

# ── Step 3: Decoder 训练 ──
python run_decoder.py train_decoder \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --encoder_ckpt best_model.pt \
    --epochs 10 --batch 2 --lr 2e-4

# ── Step 4: 生成海事简报 ──
python run_decoder.py generate \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --encoder_ckpt best_model.pt \
    --decoder_ckpt decoder_adapter/

# ── 可选: Stage 3 全链路微调 ──
python run_final.py finetune \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --checkpoint best_model.pt \
    --epochs 5 --lr 1e-5 --batch 4

# ── 清缓存 ──
python run_final.py clean --csv_dir ./data/piraeus/

# ── 实时推理演示 ──
python run_realtime.py demo \
    --csv_dir ./data/piraeus/ \
    --llm E:/models/qwen2-1.5b/ \
    --encoder_ckpt best_model.pt \
    --decoder_ckpt decoder_adapter/ \
    --traj_index 0 --max_steps 20 --interval_sec 1.0
```

---

## 九、依赖

```
torch >= 2.0
transformers >= 4.36
accelerate
peft          # QLoRA
bitsandbytes  # 8-bit 量化
numpy
```

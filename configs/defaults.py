"""
AIS-LLM 超参数默认值
=====================

项目内所有脚本的默认参数统一在此定义。
修改超参数只需改这一处, 无需逐一修改各 scripts/ 入口。

如需覆盖, 通过命令行参数传入, 例如:
    python scripts/train.py train --batch 16 --epochs 50
"""

# ── 序列 ──────────────────────────────────────────────────────
SEQ_LEN         = 18        # 输入历史步数
PRED_LEN        = 24        # 预测未来步数

# ── Encoder 训练 (Stage 2) ────────────────────────────────────
BATCH_SIZE      = 8         # Stage 2 主训练 batch
CACHE_BATCH     = 8         # Stage 1 LLM 推理 batch
EPOCHS          = 100
PATIENCE        = 15        # 早停轮数
LR              = 1e-4      # AdamW 初始学习率
GRAD_ACCUM      = 4         # 梯度累积步数
TASKS           = "trajectory"

# ── 评估 ──────────────────────────────────────────────────────
EVAL_BATCH      = 16        # run_eval 推理 batch

# ── 异常检测 ──────────────────────────────────────────────────
ANOM_TYPE       = "mixed"   # shift | heading | speed | mixed
ANOM_D          = 1
ANOM_R          = 0.1
ANOM_RHO        = 0.2
GRID_SIZE       = 0.005

# ── Decoder 训练 (QLoRA) ──────────────────────────────────────
DECODER_BATCH   = 2
DECODER_EPOCHS  = 10
DECODER_PATIENCE = 5
DECODER_LR      = 2e-4
LORA_RANK       = 16
LORA_ALPHA      = 32
MAX_SAMPLES     = 2000      # Decoder 训练最大样本数

# ── 生成 (generate / realtime) ────────────────────────────────
GEN_BATCH       = 4
GEN_STRIDE      = 18
GEN_MAX_SAMPLES = 100
GEN_MAX_TOKENS  = 256
GEN_TEMPERATURE = 0.3

# ── LLM ───────────────────────────────────────────────────────
DEFAULT_LLM     = "Qwen/Qwen2-1.5B"
MAX_PROMPT_LEN  = 512
INTERVAL        = "1 minute"

# ── 产物路径 (相对于项目根目录) ──────────────────────────────
ENCODER_CKPT    = "best_model.pt"
DECODER_CKPT    = "decoder_adapter/"

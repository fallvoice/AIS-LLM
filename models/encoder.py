"""
AISEncoder — 海事轨迹分析编码器 (SemanticAdapter 路径)
======================================================

架构:
    x (B, seq_len, 4)
      ├─ AISTimeSeriesEncoder  → H_ts (B, N, d_model)
      │
      └─ H_llm_cached (B, L, d_llm)
           └─ SemanticAdapter  → H_llm_adapted (B, L, d_llm)

    CrossModalAlignment(Q=H_ts, K/V=H_llm_adapted) → H_aligned (B, N, d_model)
    TaskHeads → trajectory (B, pred_len, 4) / anomaly (B, 2) / collision (B, 1)

训练流程:
    Stage 1 (预缓存): 冻结 LLM 推理全量数据 → H_llm 写入磁盘
    Stage 2 (主训练): 从磁盘读取 H_llm_cached → 训练所有可训练参数

H_llm 在训练期间始终来自磁盘缓存, LLM 不在线。
推理期间可通过 PromptEncoder 在线计算 H_llm (见 run_realtime.py)。
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional

from .time_series_encoder import AISTimeSeriesEncoder
from .semantic_adapter import SemanticAdapter
from .cross_modal_alignment import CrossModalAlignment
from .task_heads import (
    TrajectoryPredictor,
    AnomalyDetector,
    CollisionRiskAssessor,
    MultiTaskLoss,
)

# 任务名 → 子模块属性名。唯一定义点, 所有模块查找通过此 dict 进行。
_TASK_HEAD_ATTR: Dict[str, str] = {
    "trajectory": "traj_head",
    "anomaly":    "anom_head",
    "collision":  "coll_head",
}


class AISEncoder(nn.Module):
    """
    AIS-LLM 编码器。

    参数分组:
        [1] TS Encoder    seq_len, num_vars, d_model, n_enc_layers, nhead,
                          ffn_dim, scales, heads_per_scale, dropout
        [2] Adapter       d_llm, adapter_nhead
        [3] Fusion        fusion_nhead
        [4] Task Heads    pred_len, tasks

    可训练参数 (~28M):
        TS Encoder (~11.6M) + SemanticAdapter (~14.2M)
        + CrossModalAlignment (~1.8M) + TaskHeads (~0.3M)
    """

    def __init__(
        self,
        # [1] TS Encoder
        seq_len: int = 18,
        num_vars: int = 4,
        d_model: int = 512,
        n_enc_layers: int = 2,
        nhead: int = 8,
        ffn_dim: int = 2048,
        scales: Optional[List[int]] = None,
        heads_per_scale: int = 2,
        dropout: float = 0.1,
        # [2] SemanticAdapter
        d_llm: int = 1536,
        adapter_nhead: int = 8,
        # [3] CrossModalAlignment
        fusion_nhead: int = 8,
        # [4] Task Heads
        pred_len: int = 24,
        tasks: Optional[List[str]] = None,
    ):
        super().__init__()
        tasks = tasks or ["trajectory"]

        unknown = set(tasks) - set(_TASK_HEAD_ATTR)
        if unknown:
            raise ValueError(f"未知任务: {unknown}. 支持: {list(_TASK_HEAD_ATTR)}")

        self.tasks = tasks

        # ── [1] TS Encoder ──
        self.ts_encoder = AISTimeSeriesEncoder(
            seq_len=seq_len,
            num_variables=num_vars,
            d_model=d_model,
            n_encoder_layers=n_enc_layers,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            scales=scales,
            num_heads_per_scale=heads_per_scale,
            dropout=dropout,
            use_revin=True,
        )

        # ── [2] SemanticAdapter ──
        self.semantic_adapter = SemanticAdapter(
            d_llm=d_llm,
            nhead=adapter_nhead,
            dropout=dropout,
        )

        # ── [3] CrossModalAlignment ──
        self.cross_modal = CrossModalAlignment(
            d_model=d_model,
            d_llm=d_llm,
            nhead=fusion_nhead,
            dropout=dropout,
        )

        # ── [4] Task Heads ──
        head_factories = {
            "trajectory": lambda: TrajectoryPredictor(
                d_model=d_model, num_variables=num_vars,
                pred_len=pred_len, dropout=dropout,
            ),
            "anomaly": lambda: AnomalyDetector(
                d_model=d_model, num_variables=num_vars, dropout=dropout,
            ),
            "collision": lambda: CollisionRiskAssessor(
                d_model=d_model, num_variables=num_vars, dropout=dropout,
            ),
        }
        for task in tasks:
            setattr(self, _TASK_HEAD_ATTR[task], head_factories[task]())

        self.loss_fn = MultiTaskLoss()

    # ══════════════════════════════════════════════════════════
    # 前向传播
    # ══════════════════════════════════════════════════════════

    def forward(
        self,
        x: torch.Tensor,
        h_llm_raw: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x:         (B, seq_len, num_vars) — 归一化后的 AIS 输入
            h_llm_raw: (B, L, d_llm)          — 缓存的 LLM 原始输出

        Returns:
            {
                "h_aligned":  (B, N, d_model),
                "trajectory": (B, pred_len, num_vars),  # 反归一化后的物理量
                "anomaly":    (B, 2),
                "collision":  (B, 1),
            }
            (只包含 tasks 中指定的任务输出)
        """
        h_ts      = self.ts_encoder(x)[0]            # (B, N, d_model)
        h_llm     = self.semantic_adapter(h_llm_raw)  # (B, L, d_llm)
        h_aligned = self.cross_modal(h_ts, h_llm)    # (B, N, d_model)

        out: Dict[str, torch.Tensor] = {"h_aligned": h_aligned}
        for task in self.tasks:
            head = getattr(self, _TASK_HEAD_ATTR[task])
            pred = head(h_aligned)
            if task == "trajectory":
                pred = self.ts_encoder.denormalize(pred)
            out[task] = pred

        return out

    # ══════════════════════════════════════════════════════════
    # 损失
    # ══════════════════════════════════════════════════════════

    def compute_loss(
        self,
        out: Dict[str, torch.Tensor],
        tgt: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """多任务加权损失。"""
        return self.loss_fn(
            traj_pred=out.get("trajectory"),
            traj_target=tgt.get("trajectory"),
            anom_logits=out.get("anomaly"),
            anom_target=tgt.get("anomaly"),
            coll_pred=out.get("collision"),
            coll_target=tgt.get("collision"),
        )

    # ══════════════════════════════════════════════════════════
    # 辅助方法
    # ══════════════════════════════════════════════════════════

    def normalize_target(self, y: torch.Tensor) -> torch.Tensor:
        """用最近一次 forward() 缓存的 RevIN 统计量归一化目标序列。

        必须在同一 batch 的 forward(x, ...) 之后调用。
        用于评估时将 y_target 映射到与预测输出相同的归一化空间以计算 MSE/MAE。

        Args:
            y: (B, T, N) — 与 x 同 batch 的目标序列 (原始物理量)
        Returns:
            y_norm: (B, T, N)
        """
        revin = self.ts_encoder.revin
        y_norm = (y - revin._mean) / revin._stdev
        if revin.affine:
            y_norm = y_norm * revin.affine_weight + revin.affine_bias
        return y_norm

    def print_summary(self):
        """打印各模块参数量。"""
        def _n(m):
            return sum(p.numel() for p in m.parameters())

        print("=" * 55)
        print("  AISEncoder 参数统计")
        print("=" * 55)
        print(f"  TS Encoder:        {_n(self.ts_encoder):>12,}")
        print(f"  Semantic Adapter:  {_n(self.semantic_adapter):>12,}")
        print(f"  Cross-Modal Align: {_n(self.cross_modal):>12,}")
        for task in self.tasks:
            attr = _TASK_HEAD_ATTR[task]
            head = getattr(self, attr, None)
            if head:
                print(f"  {attr:20s} {_n(head):>12,}")
        total = sum(p.numel() for p in self.parameters())
        print(f"  {'─'*40}")
        print(f"  Total (all trainable): {total:>12,}")
        print("=" * 55)

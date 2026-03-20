"""
Cross-Modal Alignment — 论文 Section 3.3
==========================================
论文原文:
    "The alignment mechanism employs selective cross-attention where time-series
    embeddings serve as queries and LLM embeddings serve as keys and values"

    H_aligned = LayerNorm(H_ts + CrossAttention(Q=H_ts, K=H_llm_proj, V=H_llm_proj))

本模块实现论文的两步对齐:
    Step 1: LLM维度投影  — Linear(d_llm → d_model) 将LLM隐藏态对齐到时序空间
    Step 2: 选择性交叉注意力 — 时序侧作为Q去LLM侧查询语义信息
    Step 3: 残差 + LayerNorm — 保留原始时序信息

维度流:
    H_ts:       (B, N=4, d_model=512)     ← Time Series Encoder 输出
    H_llm:      (B, L, d_llm=1536)        ← Frozen LLM 输出
        ↓ Linear(d_llm → d_model)
    H_llm_proj: (B, L, d_model=512)       ← LLM投影到时序空间
        ↓ CrossAttention(Q=H_ts, K=H_llm_proj, V=H_llm_proj)
    attn_out:   (B, 4, 512)               ← 4个变量各自从L个LLM token中提取信息
        ↓ + H_ts (残差) → LayerNorm
    H_aligned:  (B, 4, 512)               ← 融合后的多模态表示
"""

import torch
import torch.nn as nn


class CrossModalAlignment(nn.Module):
    """
    交叉注意力矩阵的含义:

        Q 来自 H_ts:       4 个变量 token (lat, lon, SOG, COG)
        K/V 来自 H_llm:    L 个语言 token ("vessel", "speed", "12.3", "knots", ...)

        注意力矩阵 (4 × L):
        ┌──────┬────────┬────────┬───────┬────────┬───┐
        │      │"vessel"│"speed" │"12.3" │"knots" │...│
        ├──────┼────────┼────────┼───────┼────────┤   │
        │ lat  │  .02   │  .01   │  .03  │  .01   │   │  lat从位置相关token提取信息
        │ lon  │  .03   │  .01   │  .02  │  .01   │   │
        │ SOG  │  .01   │  .25   │  .15  │  .20   │   │  SOG强关注"speed"和"knots"
        │ COG  │  .02   │  .03   │  .01  │  .01   │   │
        └──────┴────────┴────────┴───────┴────────┴───┘

    8个注意力头各自学到不同的跨模态关系模式。
    """

    def __init__(
        self,
        d_model: int = 512,
        d_llm: int = 1536,
        nhead: int = 8,
        dropout: float = 0.1,
    ):
        """
        Args:
            d_model: 时序编码维度 (512), 也是融合后的输出维度
            d_llm:   LLM隐藏维度 (Qwen2-1.5B=1536, Qwen2-0.5B=896, LLaMA-7B=4096)
            nhead:   交叉注意力头数 (8), 必须能整除 d_model
            dropout: dropout率 (0.1)
        """
        super().__init__()
        self.d_model = d_model
        self.d_llm = d_llm

        # Step 1: LLM维度投影 — 将 d_llm 维对齐到 d_model 维
        self.llm_proj = nn.Linear(d_llm, d_model)

        # Step 2: 选择性交叉注意力
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )

        # Step 3: 残差后的LayerNorm
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_ts: torch.Tensor,
        h_llm: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h_ts:  (B, 4, 512)    — Time Series Encoder 输出
            h_llm: (B, L, d_llm)  — LLM hidden states

        Returns:
            h_aligned: (B, 4, 512) — 融合后的多模态表示
        """
        # Step 1: LLM维度投影
        h_llm_proj = self.llm_proj(h_llm)                  # (B, L, 512)

        # Step 2: 交叉注意力 — Q=时序, K=V=LLM
        attn_out, _ = self.cross_attn(
            query=h_ts,                                     # (B, 4, 512)
            key=h_llm_proj,                                 # (B, L, 512)
            value=h_llm_proj,                               # (B, L, 512)
        )                                                   # (B, 4, 512)

        # Step 3: 残差连接 + LayerNorm
        h_aligned = self.norm(h_ts + self.dropout(attn_out))  # (B, 4, 512)

        return h_aligned

"""
Semantic Adapter — LLM 输出端领域适配模块
==========================================

论文中 Reprogramming Layer 的功能等价替代:
  - Reprogramming: 在 LLM 输入端加偏移 → 需要 LLM 在线
  - SemanticAdapter: 在 LLM 输出端做适配 → 不需要 LLM 在线

论文依据 (Appendix B.1.3):
  "The final token embedding from the LLM encoder is used as the
  semantic representation and is further refined using a lightweight
  Transformer layer to enhance maritime domain specificity."

本模块正是论文描述的这个 "lightweight Transformer layer"。
"""

import torch
import torch.nn as nn


class SemanticAdapter(nn.Module):
    """
    对缓存的 LLM 输出做领域适配的轻量 Transformer 层。

    设计原理:
        1. Pre-LN + Self-Attention: 让不同 token 之间交互
           (例如 "speed" 的表示参考 "12.3" 和 "knots" 的上下文)
        2. FFN: 非线性变换, 增加表达能力
        3. 可学习残差缩放 (ReZero): scale 初始为 0
           → 训练初期 adapter 输出 ≈ 原始 H_llm (恒等映射)
           → 随训练进行, scale 逐渐增大, adapter 开始发挥作用
           → 避免随机初始化破坏 LLM 的预训练语义

    与 Reprogramming 的对比:
        ┌─────────────────┬──────────────────┬──────────────────┐
        │                 │ Reprogramming     │ SemanticAdapter   │
        ├─────────────────┼──────────────────┼──────────────────┤
        │ 位置            │ LLM 输入端        │ LLM 输出端        │
        │ 操作方式        │ 逐位置加偏移      │ 自注意力+FFN      │
        │ 参数量          │ L×d (0.8M)       │ ~14M             │
        │ 表达能力        │ 全局偏移 (线性)   │ 上下文感知 (非线性)│
        │ 需要 LLM 在线   │ 是               │ 否               │
        │ token 间交互    │ 无 (各自加偏移)   │ 有 (自注意力)     │
        └─────────────────┴──────────────────┴──────────────────┘

    维度流:
        H_llm_raw (B, L, 1536) ──→ LayerNorm → SelfAttn → + scale*Δ → LayerNorm → FFN → + scale*Δ
                                                                                              │
                                                              H_llm_adapted (B, L, 1536) ←────┘
    """

    def __init__(
        self,
        d_llm: int = 1536,
        nhead: int = 8,
        ffn_ratio: int = 2,
        dropout: float = 0.1,
    ):
        """
        Args:
            d_llm:     LLM 隐藏维度 (Qwen2-1.5B=1536)
            nhead:     自注意力头数 (须整除 d_llm)
            ffn_ratio: FFN 中间层维度 = d_llm * ffn_ratio
            dropout:   dropout 率
        """
        super().__init__()

        self.norm1 = nn.LayerNorm(d_llm)
        self.norm2 = nn.LayerNorm(d_llm)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_llm, num_heads=nhead,
            dropout=dropout, batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(d_llm, d_llm * ffn_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_llm * ffn_ratio, d_llm),
            nn.Dropout(dropout),
        )

        # ReZero 初始化: 训练初期 adapter ≈ 恒等映射
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, h_llm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_llm: (B, L, d_llm) — 缓存的 LLM 原始输出
        Returns:
            (B, L, d_llm) — 领域适配后的输出

        训练初期 (scale ≈ 0):
            output ≈ h_llm  (恒等映射, 不破坏预训练语义)

        训练后期 (scale 逐渐增大):
            output = h_llm + scale * (attn_delta + ffn_delta)
        """
        # Pre-LN Self-Attention + scaled residual
        h_norm = self.norm1(h_llm)
        attn_out, _ = self.self_attn(h_norm, h_norm, h_norm)
        h = h_llm + self.scale * attn_out

        # Pre-LN FFN + scaled residual
        h_norm = self.norm2(h)
        ffn_out = self.ffn(h_norm)
        h = h + self.scale * ffn_out

        return h

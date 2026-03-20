"""
AIS-LLM Time-Series Encoding Module
====================================
Based on: "AIS-LLM: A Unified Framework for Maritime Trajectory Prediction,
Anomaly Detection, and Collision Risk Assessment with Explainable Forecasting"
(Park et al., 2025)

Core components:
1. Inverted Embedding Layer - treats each AIS variable as an independent channel
2. Pre-LN Transformer Encoder - captures inter-variable interactions
3. Multi-Scale Temporal Attention - hierarchical temporal reasoning at scales [1, 4, 16, 32]
4. Reversible Instance Normalization (RevIN) - handles heterogeneous AIS variable scales
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


# ===========================================================================
# 1. Reversible Instance Normalization (RevIN)
# ===========================================================================
class RevIN(nn.Module):
    """
    Reversible Instance Normalization for time-series data.
    Normalizes each AIS variable independently and can restore original scale
    after prediction. Critical for handling variables with different units/ranges
    (lat/lon in degrees, speed in knots, heading in degrees).

    Reference: Kim et al., "Reversible Instance Normalization for Accurate
    Time-Series Forecasting against Distribution Shift" (ICLR 2022)
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        """
        Args:
            num_features: Number of AIS variables (default 4: lat, lon, SOG, COG)
            eps: Small constant for numerical stability
            affine: Whether to use learnable affine parameters
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

        # Cached statistics for denormalization
        self._mean: Optional[torch.Tensor] = None
        self._stdev: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, T, N) where N = num_features
            mode: 'norm' for normalization, 'denorm' for denormalization
        """
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True).detach()
            self._stdev = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
            x = (x - self._mean) / self._stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
        elif mode == "denorm":
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            x = x * self._stdev + self._mean
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'norm' or 'denorm'.")
        return x


# ===========================================================================
# 2. Inverted Embedding Layer
# ===========================================================================
class InvertedEmbedding(nn.Module):
    """
    Inverted Embedding: transposes (B, T, N) -> (B, N, T), then projects
    each variable's full temporal sequence into a d_model-dimensional vector.

    This encodes the *entire* time-series of each feature as a single token,
    capturing long-term dependencies more effectively than per-timestamp encoding.

    From paper Eq (1): H^T = TSEncoder(W_e * X + b_e)
    """

    def __init__(self, seq_len: int, d_model: int = 512, dropout: float = 0.1):
        """
        Args:
            seq_len: Input sequence length T (e.g., 18 time steps)
            d_model: Model embedding dimension (paper uses 512)
            dropout: Dropout rate
        """
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model

        self.projection = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N) — AIS time-series data
        Returns:
            (B, N, d_model) — each variable's temporal pattern compressed into d_model dims
        """
        # Transpose: treat each variable as an independent channel
        x = x.permute(0, 2, 1)  # (B, N, T)
        x = self.projection(x)   # (B, N, d_model)
        x = self.dropout(x)
        x = self.layer_norm(x)
        return x


# ===========================================================================
# 3. Scale-Specific Positional Encoding
# ===========================================================================
class ScaleSpecificPositionalEncoding(nn.Module):
    """
    Positional encoding adjusted by temporal scale factor.
    From paper:
        PE_s(pos, 2i) = sin(pos / 10000^(2i/d_model) * s)

    Different scales shift the frequency of the encoding to match
    each temporal resolution.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

    def forward(self, x: torch.Tensor, scale: int) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
            scale: Temporal scale factor (1, 4, 16, or 32)
        Returns:
            x + positional encoding
        """
        seq_len = x.size(1)
        pe = torch.zeros(seq_len, self.d_model, device=x.device)
        position = torch.arange(0, seq_len, dtype=torch.float, device=x.device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float, device=x.device)
            * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term * scale)
        pe[:, 1::2] = torch.cos(position * div_term * scale)
        pe = pe.unsqueeze(0)  # (1, L, d_model)
        return x + pe


# ===========================================================================
# 4. Multi-Scale Temporal Attention
# ===========================================================================
class MultiScaleTemporalAttention(nn.Module):
    """
    Multi-Scale Temporal Attention mechanism.

    每个尺度分支是一个 **完整的、独立的** 多头注意力:
      - 输入: H^T (B, N, d_model=512)
      - 每个分支用自己的 Q/K/V 投影到完整的 d_model 维度
      - 每个分支输出: F_s (B, N, d_model=512)
      - 拼接: Concat(F_1, F_4, F_16, F_32) → (B, N, d_model × 4 = 2048)
      - 融合: Linear(2048 → 512) + Dropout + Residual + LayerNorm

    这样做的原因:
      - Scale 1 (即时碰撞规避) 需要完整的512维空间来表达变量间的紧急交互
      - Scale 32 (长期航程规划) 同样需要完整的512维空间来表达长程依赖
      - 如果每个尺度只分配128维 (512/4), 每个尺度的表达能力严重不足
      - 论文设计4个尺度作为4个 **独立视角**, 而非将一个注意力切分为4段

    From paper Eq (2):
        H_multi = MultiScaleAttention(H^T, scales=[1, 4, 16, 32])

    维度流:
        H^T (B, 4, 512) ─┬─→ Scale 1:  PE_1 → Q,K,V → Attn(·αs) → F_1  (B, 4, 512)
                          ├─→ Scale 4:  PE_4 → Q,K,V → Attn(·αs) → F_4  (B, 4, 512)
                          ├─→ Scale 16: PE_16→ Q,K,V → Attn(·αs) → F_16 (B, 4, 512)
                          └─→ Scale 32: PE_32→ Q,K,V → Attn(·αs) → F_32 (B, 4, 512)
                                                                         ↓
                                              Concat → (B, 4, 2048) → Linear(2048→512)
                                                                         ↓
                                              Dropout → + H^T (residual) → LayerNorm
                                                                         ↓
                                                          H_multi (B, 4, 512)
    """

    def __init__(
        self,
        d_model: int = 512,
        scales: Optional[List[int]] = None,
        num_heads_per_scale: int = 2,
        dropout: float = 0.1,
    ):
        """
        Args:
            d_model: Model dimension (512)
            scales: List of temporal scales (default [1, 4, 16, 32])
            num_heads_per_scale: Number of attention heads per scale branch (2)
            dropout: Dropout rate
        """
        super().__init__()
        self.scales = scales or [1, 4, 16, 32]
        self.num_scales = len(self.scales)
        self.num_heads_per_scale = num_heads_per_scale
        self.d_model = d_model
        # 每个头的维度: 512 / 2 = 256 (每个尺度分支内部有2个头)
        self.d_k = d_model // num_heads_per_scale

        # Learnable sensitivity parameter α_s for each scale
        self.alpha = nn.ParameterDict({
            f"scale_{s}": nn.Parameter(torch.ones(1) * 1.0)
            for s in self.scales
        })

        # 每个尺度分支: 完整的 d_model → d_model 投影
        # Q, K, V 各自从 d_model(512) 投影到 d_model(512)
        self.q_projs = nn.ModuleDict({
            f"scale_{s}": nn.Linear(d_model, d_model) for s in self.scales
        })
        self.k_projs = nn.ModuleDict({
            f"scale_{s}": nn.Linear(d_model, d_model) for s in self.scales
        })
        self.v_projs = nn.ModuleDict({
            f"scale_{s}": nn.Linear(d_model, d_model) for s in self.scales
        })

        # 每个尺度分支的输出投影 (多头拼接后)
        self.o_projs = nn.ModuleDict({
            f"scale_{s}": nn.Linear(d_model, d_model) for s in self.scales
        })

        # Scale-specific positional encoding
        self.pos_enc = ScaleSpecificPositionalEncoding(d_model)

        # Cross-scale fusion:
        # 4个尺度各输出 d_model=512, 拼接为 4*512=2048, 再线性投影回 512
        self.fusion_linear = nn.Linear(d_model * self.num_scales, d_model)
        self.fusion_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _scale_attention(
        self, x: torch.Tensor, scale: int
    ) -> torch.Tensor:
        """
        单个尺度分支的完整注意力计算。

        输入: (B, N=4, d_model=512)
        输出: (B, N=4, d_model=512) — 该尺度的完整表示

        内部流程:
            1. 加尺度特定位置编码: x + PE_s
            2. Q/K/V 投影: 各 Linear(512→512)
            3. 拆分多头: (B, N, 512) → (B, num_heads, N, d_k)
            4. 注意力: softmax(QK^T / √d_k · α_s) · V
            5. 拼接多头 + 输出投影: → (B, N, 512)
        """
        B, N, D = x.shape
        key = f"scale_{scale}"

        # Step 1: Add scale-specific positional encoding
        x_pos = self.pos_enc(x, scale)

        # Step 2: Q, K, V projections — each (B, N, d_model)
        Q = self.q_projs[key](x_pos)
        K = self.k_projs[key](x_pos)
        V = self.v_projs[key](x_pos)

        # Step 3: Reshape for multi-head attention
        h = self.num_heads_per_scale
        dk = self.d_k  # = d_model / num_heads_per_scale = 256
        Q = Q.view(B, N, h, dk).transpose(1, 2)  # (B, h, N, dk)
        K = K.view(B, N, h, dk).transpose(1, 2)
        V = V.view(B, N, h, dk).transpose(1, 2)

        # Step 4: Scaled dot-product attention with learnable α_s
        alpha_s = self.alpha[key]
        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(dk)
        attn = attn * alpha_s  # Modulate temporal sensitivity
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # (B, h, N, dk)

        # Step 5: Concatenate heads + output projection
        out = out.transpose(1, 2).contiguous().view(B, N, self.d_model)  # (B, N, d_model)
        out = self.o_projs[key](out)  # (B, N, d_model)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, d_model) — Transformer Encoder output, shape (B, 4, 512)
        Returns:
            (B, N, d_model) — multi-scale fused representation, shape (B, 4, 512)

        维度追踪:
            x:              (B, 4, 512)
            F_1:            (B, 4, 512)  ← Scale 1 完整注意力输出
            F_4:            (B, 4, 512)  ← Scale 4
            F_16:           (B, 4, 512)  ← Scale 16
            F_32:           (B, 4, 512)  ← Scale 32
            concat:         (B, 4, 2048) ← 4个尺度在最后维度拼接
            fusion_linear:  (B, 4, 512)  ← Linear(2048 → 512)
            + residual:     (B, 4, 512)  ← + x
            LayerNorm:      (B, 4, 512)  ← 最终输出
        """
        # 每个尺度独立计算, 各自输出 (B, N, d_model=512)
        scale_outputs = []
        for s in self.scales:
            scale_outputs.append(self._scale_attention(x, s))

        # Cross-scale fusion:
        # Concat: (B, N, d_model*4) = (B, 4, 2048)
        fused = torch.cat(scale_outputs, dim=-1)

        # Linear projection: (B, 4, 2048) → (B, 4, 512)
        fused = self.fusion_linear(fused)
        fused = self.dropout(fused)

        # Residual connection + LayerNorm
        fused = self.fusion_norm(fused + x)
        return fused


# ===========================================================================
# 5. Pre-LN Transformer Encoder
# ===========================================================================
class PreLNTransformerEncoderLayer(nn.Module):
    """
    Pre-Layer Normalization Transformer encoder layer.
    Pre-LN ensures stable training — important for AIS data with
    irregular sampling and noise.

    From paper:
        Encoder_l(H) = LayerNorm(H + MHA(H))
        Encoder_{l+1}(H') = LayerNorm(H' + FFN(H'))
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN: normalize before attention
        x_norm = self.norm1(x)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm)
        x = x + attn_out

        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = x + ffn_out
        return x


# ===========================================================================
# 6. Complete Multi-Scale Time-Series Encoder
# ===========================================================================
class AISTimeSeriesEncoder(nn.Module):
    """
    Full AIS Time-Series Encoder pipeline:
        RevIN → Inverted Embedding → Pre-LN Transformer → Multi-Scale Attention

    Input: raw AIS time-series (B, T, N)
    Output: multi-scale encoded representation (B, N, d_model)

    where T = sequence length (18), N = number of variables (4: lat, lon, SOG, COG)
    """

    def __init__(
        self,
        seq_len: int = 18,
        num_variables: int = 4,
        d_model: int = 512,
        n_encoder_layers: int = 2,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        scales: Optional[List[int]] = None,
        num_heads_per_scale: int = 2,
        dropout: float = 0.1,
        use_revin: bool = True,
    ):
        """
        Args:
            seq_len: Length of input AIS sequence (paper uses 18)
            num_variables: Number of AIS features (paper uses 4: lat, lon, SOG, COG)
            d_model: Transformer model dimension (paper uses 512)
            n_encoder_layers: Number of Pre-LN Transformer layers (paper uses 2)
            nhead: Number of attention heads in Transformer encoder
            dim_feedforward: FFN hidden dimension
            scales: Multi-scale temporal attention scales (paper: [1, 4, 16, 32])
            num_heads_per_scale: Attention heads per temporal scale
            dropout: Dropout rate (paper: 0.1)
            use_revin: Whether to apply RevIN
        """
        super().__init__()
        self.seq_len = seq_len
        self.num_variables = num_variables
        self.d_model = d_model
        self.use_revin = use_revin

        # RevIN for per-variable normalization
        if use_revin:
            self.revin = RevIN(num_features=num_variables)

        # Inverted Embedding: (B, T, N) -> transpose -> (B, N, T) -> project -> (B, N, d_model)
        self.inverted_embedding = InvertedEmbedding(
            seq_len=seq_len, d_model=d_model, dropout=dropout
        )

        # Pre-LN Transformer Encoder (L=2 layers)
        self.encoder_layers = nn.ModuleList([
            PreLNTransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(n_encoder_layers)
        ])

        # Multi-Scale Temporal Attention
        self.multi_scale_attn = MultiScaleTemporalAttention(
            d_model=d_model,
            scales=scales or [1, 4, 16, 32],
            num_heads_per_scale=num_heads_per_scale,
            dropout=dropout,
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization for stable training."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self, x: torch.Tensor, return_revin_stats: bool = False
    ) -> Tuple[torch.Tensor, ...]:
        """
        Args:
            x: (B, T, N) — raw AIS time-series
            return_revin_stats: If True, return normalization statistics for decoding
        Returns:
            h_multi: (B, N, d_model) — multi-scale encoded representation
            (optional) revin stats for denormalization in the decoder
        """
        # Step 1: RevIN normalization
        if self.use_revin:
            x = self.revin(x, mode="norm")

        # Step 2: Inverted Embedding
        h = self.inverted_embedding(x)  # (B, N, d_model)

        # Step 3: Pre-LN Transformer Encoder
        for layer in self.encoder_layers:
            h = layer(h)

        # Step 4: Multi-Scale Temporal Attention
        h_multi = self.multi_scale_attn(h)  # (B, N, d_model)

        if return_revin_stats and self.use_revin:
            return h_multi, self.revin._mean, self.revin._stdev
        return (h_multi,)

    def denormalize(self, pred: torch.Tensor) -> torch.Tensor:
        """
        Restore predictions to original scale using cached RevIN statistics.
        Args:
            pred: (B, T_pred, N) — predicted values in normalized space
        Returns:
            (B, T_pred, N) — predictions in original scale
        """
        if self.use_revin:
            return self.revin(pred, mode="denorm")
        return pred

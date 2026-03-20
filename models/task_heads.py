"""
Multi-Task Decoder Heads
========================
Task-specific output heads built on top of the aligned embeddings.

Three tasks:
1. Trajectory Prediction — Linear(d_model -> pred_len * n_vars)
2. Anomaly Detection — Linear(d_model -> 2) + Softmax
3. Collision Risk Assessment — Linear(d_model -> 1) + Sigmoid
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class TrajectoryPredictor(nn.Module):
    """
    Predicts future vessel positions and motion states.
    Output: (B, pred_len, num_variables)
    Loss: MAE (robust to outliers from sudden course changes)
    """

    def __init__(
        self,
        d_model: int = 512,
        num_variables: int = 4,
        pred_len: int = 24,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.num_variables = num_variables

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, pred_len),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, N, d_model) — N = num_variables
        Returns:
            pred: (B, pred_len, N)
        """
        out = self.head(h)        # (B, N, pred_len)
        out = out.permute(0, 2, 1)  # (B, pred_len, N)
        return out


class AnomalyDetector(nn.Module):
    """
    Binary classification: normal vs anomalous behavior.
    Loss: Weighted Cross-Entropy (w0=0.3 normal, w1=0.7 anomaly)
          with label smoothing = 0.1
    """

    def __init__(self, d_model: int = 512, num_variables: int = 4, dropout: float = 0.1):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, N, d_model)
        Returns:
            logits: (B, 2) — class logits [normal, anomaly]
        """
        # Pool over variables
        h_pooled = h.mean(dim=1)  # (B, d_model)
        return self.head(h_pooled)


class CollisionRiskAssessor(nn.Module):
    """
    Regression: predict Collision Risk Index (CRI) in [0, 1].
    Loss: Weighted Huber Loss with adaptive weights:
          w_i = 1.0 + 2.0 * target_risk
    """

    def __init__(self, d_model: int = 512, num_variables: int = 4, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, N, d_model)
        Returns:
            cri: (B, 1) — collision risk index
        """
        h_pooled = h.mean(dim=1)  # (B, d_model)
        return self.head(h_pooled)


# ===========================================================================
# Multi-Task Loss
# ===========================================================================
class MultiTaskLoss(nn.Module):
    """
    Composite loss function:
        L_total = λ1*L_traj + λ2*L_anom + λ3*L_coll + λ4*L_exp

    Paper weights: λ1=2.0, λ2=1.5, λ3=1.5, λ4=1.0
    """

    def __init__(
        self,
        lambda_traj: float = 2.0,
        lambda_anom: float = 1.5,
        lambda_coll: float = 1.5,
        lambda_exp: float = 1.0,
        anomaly_class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.1,
        huber_delta: float = 0.1,
    ):
        super().__init__()
        self.lambda_traj = lambda_traj
        self.lambda_anom = lambda_anom
        self.lambda_coll = lambda_coll
        self.lambda_exp = lambda_exp

        # Trajectory: MAE
        self.traj_loss = nn.L1Loss()

        # Anomaly: Weighted CE with label smoothing
        if anomaly_class_weights is None:
            anomaly_class_weights = torch.tensor([0.3, 0.7])
        self.anom_loss = nn.CrossEntropyLoss(
            weight=anomaly_class_weights,
            label_smoothing=label_smoothing,
        )

        # Collision: Huber loss (adaptive weighting applied in forward)
        self.huber_delta = huber_delta

    def _weighted_huber_loss(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Huber loss with adaptive weights: w_i = 1.0 + 2.0 * target_risk"""
        weights = 1.0 + 2.0 * target
        delta = self.huber_delta
        diff = torch.abs(pred - target)
        huber = torch.where(
            diff <= delta,
            0.5 * diff ** 2,
            delta * (diff - 0.5 * delta),
        )
        return (weights * huber).mean()

    def forward(
        self,
        traj_pred: Optional[torch.Tensor] = None,
        traj_target: Optional[torch.Tensor] = None,
        anom_logits: Optional[torch.Tensor] = None,
        anom_target: Optional[torch.Tensor] = None,
        coll_pred: Optional[torch.Tensor] = None,
        coll_target: Optional[torch.Tensor] = None,
        exp_loss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute weighted multi-task loss.
        Pass None for any task not being trained in current batch.
        """
        total = torch.tensor(0.0, device=self._get_device(traj_pred, anom_logits, coll_pred))
        losses = {}

        if traj_pred is not None and traj_target is not None:
            l_traj = self.traj_loss(traj_pred, traj_target)
            total = total + self.lambda_traj * l_traj
            losses["traj"] = l_traj

        if anom_logits is not None and anom_target is not None:
            l_anom = self.anom_loss(anom_logits, anom_target)
            total = total + self.lambda_anom * l_anom
            losses["anom"] = l_anom

        if coll_pred is not None and coll_target is not None:
            l_coll = self._weighted_huber_loss(coll_pred, coll_target)
            total = total + self.lambda_coll * l_coll
            losses["coll"] = l_coll

        if exp_loss is not None:
            total = total + self.lambda_exp * exp_loss
            losses["exp"] = exp_loss

        losses["total"] = total
        return losses

    @staticmethod
    def _get_device(*tensors):
        for t in tensors:
            if t is not None:
                return t.device
        return torch.device("cpu")

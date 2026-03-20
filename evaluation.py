"""
AIS-LLM 误差分析模块
====================

论文 Table 2-5 中使用的全部评估指标:

1. 轨迹预测 (Table 2, 3):
   - MSE:  均方误差 (归一化空间)
   - MAE:  平均绝对误差 (归一化空间)
   - ADE:  平均位移误差 (海里), 所有预测步的平均欧氏距离
   - FDE:  终点位移误差 (海里), 最后一步的欧氏距离

2. 异常检测 (Table 4):
   - Precision:  精确率
   - Recall:     召回率
   - F1-Score:   F1 分数
   - ROC-AUC:    受试者工作曲线下面积 (STAD 论文的主指标)

3. 碰撞风险 (Table 5):
   - MAE:   CRI 的平均绝对误差
   - RMSE:  CRI 的均方根误差

用法:
    from evaluation import Evaluator

    evaluator = Evaluator()

    # 轨迹评估
    traj_metrics = evaluator.evaluate_trajectory(pred, target)

    # 异常评估
    anom_metrics = evaluator.evaluate_anomaly(logits, labels)

    # CRI 评估
    cri_metrics = evaluator.evaluate_collision(pred_cri, true_cri)

    # 全部打印
    evaluator.print_report(traj_metrics, anom_metrics, cri_metrics)
"""

import math
import numpy as np
import torch
from typing import Dict, Optional


class Evaluator:
    """AIS-LLM 完整评估器"""

    # ══════════════════════════════════════════════
    # 1. 轨迹预测指标
    # ══════════════════════════════════════════════

    @staticmethod
    def _to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    @staticmethod
    def haversine_nm(lat1, lon1, lat2, lon2):
        """向量化的 Haversine 距离 (海里)"""
        R = 3440.065
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = (np.sin(dlat / 2) ** 2 +
             np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) *
             np.sin(dlon / 2) ** 2)
        return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    def evaluate_trajectory(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, float]:
        """
        轨迹预测评估。

        Args:
            pred:   (N, pred_len, 4) 预测值 [lat, lon, sog, cog]
                    必须是反归一化后的真实物理值
            target: (N, pred_len, 4) 真实值, 同上

        Returns:
            dict: {
                "MSE":       float,  归一化前的均方误差 (4个变量平均)
                "MAE":       float,  归一化前的平均绝对误差
                "ADE_nm":    float,  平均位移误差 (海里)
                "FDE_nm":    float,  终点位移误差 (海里)
                "ADE_m":     float,  ADE 换算为米
                "FDE_m":     float,  FDE 换算为米
            }

        论文 Table 2:
          MSE 和 MAE 在归一化空间计算 (值较小)
          ADE 和 FDE 在物理空间计算 (海里或米)

        注意: 论文的 MSE/MAE 是在归一化后的数据上计算的。
        如果你传入的是反归一化后的数据, MSE/MAE 的绝对值会很大,
        但相对比较仍然有效。要完全复现论文数值, 需要传入归一化数据。
        """
        pred_np = self._to_numpy(pred)
        tgt_np = self._to_numpy(target)

        # MSE / MAE (所有变量)
        mse = float(np.mean((pred_np - tgt_np) ** 2))
        mae = float(np.mean(np.abs(pred_np - tgt_np)))

        # ADE: 每个样本每步的经纬度欧氏距离 → 平均
        # 使用 Haversine 距离 (海里)
        lat_p, lon_p = pred_np[:, :, 0], pred_np[:, :, 1]
        lat_t, lon_t = tgt_np[:, :, 0], tgt_np[:, :, 1]

        dist_nm = self.haversine_nm(lat_p, lon_p, lat_t, lon_t)  # (N, pred_len)
        ade_nm = float(np.mean(dist_nm))

        # FDE: 最后一步
        fde_nm = float(np.mean(dist_nm[:, -1]))

        return {
            "MSE": mse,
            "MAE": mae,
            "ADE_nm": ade_nm,
            "FDE_nm": fde_nm,
            "ADE_m": ade_nm * 1852,
            "FDE_m": fde_nm * 1852,
        }

    # ══════════════════════════════════════════════
    # 2. 异常检测指标
    # ══════════════════════════════════════════════

    def evaluate_anomaly(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, float]:
        """
        异常检测评估。

        Args:
            logits: (N, 2) 模型输出的原始 logits [normal_score, anomaly_score]
            labels: (N,) ground-truth 标签, 0=normal, 1=anomaly

        Returns:
            dict: {
                "precision": float,
                "recall":    float,
                "f1":        float,
                "accuracy":  float,
                "roc_auc":   float,  STAD 论文的主指标
            }
        """
        logits_np = self._to_numpy(logits)
        labels_np = self._to_numpy(labels).astype(int)

        # Softmax → 异常概率
        exp_logits = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        anom_prob = probs[:, 1]

        # 二分类: threshold
        preds = (anom_prob >= threshold).astype(int)

        tp = int(np.sum((preds == 1) & (labels_np == 1)))
        fp = int(np.sum((preds == 1) & (labels_np == 0)))
        fn = int(np.sum((preds == 0) & (labels_np == 1)))
        tn = int(np.sum((preds == 0) & (labels_np == 0)))

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)

        # ROC-AUC (手动计算, 不依赖 sklearn)
        roc_auc = self._compute_roc_auc(anom_prob, labels_np)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
            "roc_auc": roc_auc,
        }

    @staticmethod
    def _compute_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
        """
        手动计算 ROC-AUC (不依赖 sklearn)。
        使用梯形法则积分。
        """
        # 按分数降序排列
        order = np.argsort(-scores)
        sorted_labels = labels[order]

        n_pos = int(np.sum(labels == 1))
        n_neg = int(np.sum(labels == 0))

        if n_pos == 0 or n_neg == 0:
            return 0.0

        tp = 0
        fp = 0
        auc = 0.0
        prev_fpr = 0.0

        for i in range(len(sorted_labels)):
            if sorted_labels[i] == 1:
                tp += 1
            else:
                fp += 1
                fpr = fp / n_neg
                tpr = tp / n_pos
                auc += (fpr - prev_fpr) * tpr
                prev_fpr = fpr

        return float(auc)

    # ══════════════════════════════════════════════
    # 3. 碰撞风险指标
    # ══════════════════════════════════════════════

    def evaluate_collision(
        self,
        pred_cri: torch.Tensor,
        true_cri: torch.Tensor,
    ) -> Dict[str, float]:
        """
        碰撞风险评估。

        Args:
            pred_cri: (N, 1) 或 (N,) 模型预测的 CRI ∈ [0, 1]
            true_cri: (N, 1) 或 (N,) ground-truth CRI

        Returns:
            dict: {
                "MAE":   float,
                "RMSE":  float,
                "RMSLE": float,  COL 论文 Table 2 的指标
                "R2":    float,  COL 论文 Table 2 的指标
            }
        """
        pred_np = self._to_numpy(pred_cri).flatten()
        true_np = self._to_numpy(true_cri).flatten()

        mae = float(np.mean(np.abs(pred_np - true_np)))
        rmse = float(np.sqrt(np.mean((pred_np - true_np) ** 2)))

        # RMSLE (Root Mean Squared Log Error)
        # 需要确保值 >= 0
        pred_safe = np.clip(pred_np, 0, None)
        true_safe = np.clip(true_np, 0, None)
        rmsle = float(np.sqrt(np.mean(
            (np.log1p(pred_safe) - np.log1p(true_safe)) ** 2
        )))

        # R² score
        ss_res = np.sum((true_np - pred_np) ** 2)
        ss_tot = np.sum((true_np - true_np.mean()) ** 2)
        r2 = 1 - ss_res / max(ss_tot, 1e-8)

        return {
            "MAE": mae,
            "RMSE": rmse,
            "RMSLE": rmsle,
            "R2": float(r2),
        }

    # ══════════════════════════════════════════════
    # 4. 报告打印
    # ══════════════════════════════════════════════

    def print_report(
        self,
        traj_metrics: Optional[Dict] = None,
        anom_metrics: Optional[Dict] = None,
        coll_metrics: Optional[Dict] = None,
    ):
        """打印论文格式的评估报告"""

        print("=" * 55)
        print("  AIS-LLM Evaluation Report")
        print("=" * 55)

        if traj_metrics:
            print("\n  Trajectory Prediction (Table 2, 3)")
            print("  " + "-" * 40)
            print(f"  MSE:          {traj_metrics['MSE']:.4f}")
            print(f"  MAE:          {traj_metrics['MAE']:.4f}")
            print(f"  ADE:          {traj_metrics['ADE_nm']:.4f} nm "
                  f"({traj_metrics['ADE_m']:.1f} m)")
            print(f"  FDE:          {traj_metrics['FDE_nm']:.4f} nm "
                  f"({traj_metrics['FDE_m']:.1f} m)")

        if anom_metrics:
            print("\n  Anomaly Detection (Table 4)")
            print("  " + "-" * 40)
            print(f"  Precision:    {anom_metrics['precision']:.4f}")
            print(f"  Recall:       {anom_metrics['recall']:.4f}")
            print(f"  F1-Score:     {anom_metrics['f1']:.4f}")
            print(f"  Accuracy:     {anom_metrics['accuracy']:.4f}")
            print(f"  ROC-AUC:      {anom_metrics['roc_auc']:.4f}")

        if coll_metrics:
            print("\n  Collision Risk (Table 5)")
            print("  " + "-" * 40)
            print(f"  MAE:          {coll_metrics['MAE']:.4f}")
            print(f"  RMSE:         {coll_metrics['RMSE']:.4f}")
            print(f"  RMSLE:        {coll_metrics['RMSLE']:.4f}")
            print(f"  R²:           {coll_metrics['R2']:.4f}")

        print("\n" + "=" * 55)

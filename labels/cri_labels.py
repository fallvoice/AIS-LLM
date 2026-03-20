"""
碰撞风险 CRI 标签生成器 — 基于 COL (Tritsarolis et al., 2023)
===============================================================

论文: "Collision Risk Assessment and Forecasting on Maritime Data"
      (SIGSPATIAL '23)

CRI 公式 (论文 Definition 3.2, Eq. 1):
  CRI = W_DCPA * U_DCPA + W_TCPA * U_TCPA + W_D * U_D + W_θ * U_θ + W_K * U_K

五个因素:
  DCPA  — Distance to Closest Point of Approach (海里)
  TCPA  — Time to Closest Point of Approach (分钟)
  D_T_O — 两船当前距离 (海里)
  θ_T_O — 目标船相对于本船的方位 (弧度)
  K     — 速度比 V_T / V_O

权重 W (来自 [12, 29, 43], 论文 Section 3):
  W_DCPA = 0.4, W_TCPA = 0.28, W_D = 0.12, W_θ = 0.08, W_K = 0.12

隶属度函数 U (将原始值映射到 [0, 1]):
  U_DCPA = exp(-DCPA / D_safe)          D_safe = 0.5 nm
  U_TCPA = exp(-TCPA / T_safe)          T_safe = 10 min
  U_D    = exp(-D / D_max)              D_max  = 1.0 nm
  U_θ    = (1 + cos(θ - θ_danger)) / 2  θ_danger = 0 (正前方最危险)
  U_K    = min(K, 1/K)                  速度比越接近 1 越危险

船舶相遇定义 (论文 Definition 3.3):
  两船距离 < D_max 且距离单调递减持续 k >= 2 个时间步

用法:
    from labels.cri_labels import CRICalculator
    calc = CRICalculator()

    # 对两条轨迹计算 CRI
    cri = calc.compute_cri(own_traj, target_traj)
    # cri: float in [0, 1]

    # 对数据集中所有船舶对计算 CRI 标签
    cri_labels = calc.compute_dataset_cri(trajectories_dict)
    # cri_labels: Dict[vessel_pair_key, List[float]]
"""

import math
import numpy as np
from typing import Dict, List, Tuple, Optional


class CRICalculator:
    """
    论文 Eq. 1 的 CRI 计算实现。

    输入: 两条同步的轨迹 (own vessel 和 target vessel)
    输出: CRI 值 ∈ [0, 1], 0=安全, 1=极度危险
    """

    # 论文引用的标准权重 (Gang et al. 2016, Park et al.)
    W_DCPA = 0.40
    W_TCPA = 0.28
    W_D = 0.12
    W_THETA = 0.08
    W_K = 0.12

    def __init__(
        self,
        d_safe: float = 0.5,    # DCPA 安全距离 (海里)
        t_safe: float = 10.0,   # TCPA 安全时间 (分钟)
        d_max: float = 1.0,     # 相遇距离阈值 (海里)
        k_encounters: int = 2,  # 相遇需要的最少连续时间步
    ):
        self.d_safe = d_safe
        self.t_safe = t_safe
        self.d_max = d_max
        self.k_encounters = k_encounters

    @staticmethod
    def haversine_nm(lat1, lon1, lat2, lon2):
        """两点间距离 (海里)"""
        R = 3440.065  # 地球半径 (海里)
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (math.sin(dlat / 2) ** 2 +
             math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
             math.sin(dlon / 2) ** 2)
        return 2 * R * math.asin(math.sqrt(a))

    @staticmethod
    def compute_dcpa_tcpa(
        lat_o, lon_o, sog_o, cog_o,
        lat_t, lon_t, sog_t, cog_t,
    ) -> Tuple[float, float]:
        """
        计算 DCPA 和 TCPA。

        论文 Figure 2: vessel collision geometry
        使用相对速度法计算 CPA。

        Args:
            *_o: own vessel 的 lat, lon, sog (knots), cog (degrees)
            *_t: target vessel 的同上

        Returns:
            dcpa: 最近会遇距离 (海里)
            tcpa: 最近会遇时间 (分钟), 负值表示已过 CPA
        """
        # 将 SOG(knots) + COG(degrees) 转为速度分量 (nm/min)
        cog_o_rad = math.radians(cog_o)
        cog_t_rad = math.radians(cog_t)

        vx_o = sog_o / 60 * math.sin(cog_o_rad)  # nm/min, east component
        vy_o = sog_o / 60 * math.cos(cog_o_rad)  # nm/min, north component
        vx_t = sog_t / 60 * math.sin(cog_t_rad)
        vy_t = sog_t / 60 * math.cos(cog_t_rad)

        # 相对速度
        dvx = vx_t - vx_o
        dvy = vy_t - vy_o

        # 相对位置 (近似: 小范围内经纬度→海里)
        dx = (lon_t - lon_o) * 60 * math.cos(math.radians((lat_o + lat_t) / 2))
        dy = (lat_t - lat_o) * 60  # 1° lat ≈ 60 nm

        # TCPA = -dot(dr, dv) / |dv|^2
        dv_sq = dvx ** 2 + dvy ** 2
        if dv_sq < 1e-10:
            return abs(math.sqrt(dx ** 2 + dy ** 2)), 0.0

        tcpa = -(dx * dvx + dy * dvy) / dv_sq  # 分钟

        # DCPA = |dr + dv * tcpa|
        cx = dx + dvx * tcpa
        cy = dy + dvy * tcpa
        dcpa = math.sqrt(cx ** 2 + cy ** 2)

        return dcpa, tcpa

    @staticmethod
    def relative_bearing(lat_o, lon_o, cog_o, lat_t, lon_t) -> float:
        """
        目标船相对于本船的方位角 (弧度, [0, 2π])

        论文 Figure 2: θ_T_O
        """
        dx = (lon_t - lon_o) * math.cos(math.radians((lat_o + lat_t) / 2))
        dy = lat_t - lat_o
        abs_bearing = math.atan2(dx, dy)  # 绝对方位
        rel = abs_bearing - math.radians(cog_o)  # 相对方位
        return rel % (2 * math.pi)

    def membership_dcpa(self, dcpa: float) -> float:
        """U_DCPA = exp(-DCPA / D_safe)"""
        return math.exp(-dcpa / self.d_safe) if dcpa >= 0 else 1.0

    def membership_tcpa(self, tcpa: float) -> float:
        """U_TCPA = exp(-|TCPA| / T_safe), 负TCPA(已过CPA)也映射"""
        return math.exp(-abs(tcpa) / self.t_safe)

    def membership_distance(self, dist: float) -> float:
        """U_D = exp(-D / D_max)"""
        return math.exp(-dist / self.d_max) if dist >= 0 else 1.0

    def membership_bearing(self, theta: float) -> float:
        """U_θ = (1 + cos(θ)) / 2, 正前方(θ=0)最危险"""
        return (1 + math.cos(theta)) / 2

    def membership_speed_ratio(self, v_o: float, v_t: float) -> float:
        """U_K = min(K, 1/K), 速度比越接近1越危险"""
        if v_o < 0.1 or v_t < 0.1:
            return 0.0
        k = v_t / v_o
        return min(k, 1.0 / k) if k > 0 else 0.0

    def compute_cri_single(
        self,
        lat_o, lon_o, sog_o, cog_o,
        lat_t, lon_t, sog_t, cog_t,
    ) -> float:
        """
        计算单个时刻两船之间的 CRI。

        Args:
            own vessel: lat, lon, sog (knots), cog (degrees)
            target vessel: 同上

        Returns:
            cri: float ∈ [0, 1]
        """
        dcpa, tcpa = self.compute_dcpa_tcpa(
            lat_o, lon_o, sog_o, cog_o,
            lat_t, lon_t, sog_t, cog_t,
        )
        dist = self.haversine_nm(lat_o, lon_o, lat_t, lon_t)
        theta = self.relative_bearing(lat_o, lon_o, cog_o, lat_t, lon_t)

        u_dcpa = self.membership_dcpa(dcpa)
        u_tcpa = self.membership_tcpa(tcpa)
        u_d = self.membership_distance(dist)
        u_theta = self.membership_bearing(theta)
        u_k = self.membership_speed_ratio(sog_o, sog_t)

        cri = (self.W_DCPA * u_dcpa +
               self.W_TCPA * u_tcpa +
               self.W_D * u_d +
               self.W_THETA * u_theta +
               self.W_K * u_k)

        return min(max(cri, 0.0), 1.0)

    def is_encountering(
        self,
        own_traj: np.ndarray,
        target_traj: np.ndarray,
    ) -> Tuple[bool, List[int]]:
        """
        判断两船是否处于相遇过程。

        论文 Definition 3.3:
          距离 < D_max 且单调递减持续 k 个时间步

        Args:
            own_traj:    (T, 4) [lat, lon, sog, cog]
            target_traj: (T, 4) 同上, 必须时间对齐

        Returns:
            is_enc:  bool, 是否在相遇
            enc_idx: List[int], 相遇时间步的索引列表
        """
        T = min(len(own_traj), len(target_traj))
        distances = []
        for t in range(T):
            d = self.haversine_nm(
                own_traj[t, 0], own_traj[t, 1],
                target_traj[t, 0], target_traj[t, 1],
            )
            distances.append(d)

        # 找距离 < D_max 且单调递减的连续段
        enc_idx = []
        decreasing_count = 0

        for t in range(T):
            if distances[t] < self.d_max:
                if t > 0 and distances[t] < distances[t - 1]:
                    decreasing_count += 1
                else:
                    decreasing_count = 1 if distances[t] < self.d_max else 0

                if decreasing_count >= self.k_encounters:
                    # 把整个递减段都标记
                    start = t - decreasing_count + 1
                    for idx in range(start, t + 1):
                        if idx not in enc_idx:
                            enc_idx.append(idx)
            else:
                decreasing_count = 0

        return len(enc_idx) >= self.k_encounters, enc_idx

    def compute_trajectory_cri(
        self,
        own_traj: np.ndarray,
        target_traj: np.ndarray,
    ) -> np.ndarray:
        """
        计算两条对齐轨迹在每个时间步的 CRI。

        Args:
            own_traj:    (T, 4)
            target_traj: (T, 4)

        Returns:
            cri_series: (T,), 每步的 CRI 值
                        非相遇时段为 0
        """
        T = min(len(own_traj), len(target_traj))
        cri = np.zeros(T)

        is_enc, enc_idx = self.is_encountering(own_traj, target_traj)

        if not is_enc:
            return cri

        for t in enc_idx:
            cri[t] = self.compute_cri_single(
                own_traj[t, 0], own_traj[t, 1],
                own_traj[t, 2], own_traj[t, 3],
                target_traj[t, 0], target_traj[t, 1],
                target_traj[t, 2], target_traj[t, 3],
            )

        return cri

    def compute_window_cri(
        self,
        own_window: np.ndarray,
        target_window: np.ndarray,
    ) -> float:
        """
        计算一个滑窗内的平均 CRI (用于训练标签)。

        Args:
            own_window:    (seq_len, 4) 单个训练窗口
            target_window: (seq_len, 4) 对应的目标船窗口

        Returns:
            cri: float, 窗口内的平均 CRI
        """
        series = self.compute_trajectory_cri(own_window, target_window)
        nonzero = series[series > 0]
        return float(nonzero.mean()) if len(nonzero) > 0 else 0.0

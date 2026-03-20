"""
异常标签生成器 — 基于 STAD (Li et al., 2024)
=============================================

论文: "STAD: Ship trajectory anomaly detection in ocean with
       dynamic pattern clustering" (Ocean Engineering, 2024)

三种异常类型 (论文 Figure 1, Figure 4, Table 2):
  1. Shift deviation  — 航点沿垂直于航迹方向偏移
  2. Abnormal heading  — COG 替换为异常值
  3. Abnormal speed    — SOG 替换为异常值

控制参数 (论文 Table 2):
  d   — 偏移格数 (shift/heading), 取 {1, 2}
  r   — 异常轨迹占比, 取 {0.05, 0.1}
  rho — 单条轨迹中异常点占比, 取 {0.05, 0.1, 0.2}

用法:
    from labels.anomaly_labels import AnomalyInjector
    injector = AnomalyInjector(grid_size=0.01)

    # 注入异常并返回标签
    data, labels = injector.inject(
        trajectories,          # List[np.ndarray], 每条 (T, 4)
        anomaly_type="shift",  # "shift" / "heading" / "speed"
        d=1, r=0.1, rho=0.2,
    )
    # labels: np.ndarray (N,), 0=normal, 1=anomaly
"""

import numpy as np
from typing import List, Tuple, Optional


class AnomalyInjector:
    """
    STAD 论文的异常注入实现。

    论文 Section 3.1.3:
      "To validate the effectiveness of STAD model, we inject three
       representative types of trajectory anomalies into the test set."

    论文 Figure 4:
      Shift deviation: 航点沿垂直于航向的方向偏移 d 个 grid
      Abnormal heading: COG 被旋转 d 个 grid 对应的角度偏移

    实现说明:
      - grid_size: 经纬度网格大小 (度), 论文数据集覆盖 4°×4° 区域
        对于 Piraeus 数据集 (约 0.5°×0.5°), 建议 grid_size=0.005
      - 异常注入在轨迹级别操作: 选 r 比例的轨迹, 每条中选 rho 比例的点
      - 注入后返回 (数据, 标签), 标签是轨迹级别的 0/1
    """

    def __init__(self, grid_size: float = 0.01, seed: int = 42):
        """
        Args:
            grid_size: 单个网格的经纬度跨度 (度)
                       STAD 用 4°区域, grid_size ≈ 4/400 = 0.01
                       Piraeus 用 ~0.5°区域, 建议 0.005
            seed: 随机种子
        """
        self.grid_size = grid_size
        self.rng = np.random.RandomState(seed)

    def inject(
        self,
        trajectories: List[np.ndarray],
        anomaly_type: str = "shift",
        d: int = 1,
        r: float = 0.1,
        rho: float = 0.2,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        向轨迹集合中注入异常。

        Args:
            trajectories: List[ndarray], 每条 shape (T, 4) = [lat, lon, sog, cog]
            anomaly_type: "shift" / "heading" / "speed"
            d:   偏移强度 (grid 数), 用于 shift 和 heading
            r:   异常轨迹占总数的比例
            rho: 单条异常轨迹中被扰动的点的比例

        Returns:
            injected: List[ndarray], 注入异常后的轨迹 (异常轨迹被修改, 正常不变)
            labels:   ndarray (N,), 0=normal, 1=anomaly
        """
        N = len(trajectories)
        n_anomaly = max(1, int(N * r))

        # 随机选择哪些轨迹被注入异常
        all_idx = self.rng.permutation(N)
        anom_idx = set(all_idx[:n_anomaly])

        labels = np.zeros(N, dtype=np.int64)
        injected = []

        for i, traj in enumerate(trajectories):
            if i in anom_idx:
                labels[i] = 1
                if anomaly_type == "shift":
                    injected.append(self._inject_shift(traj.copy(), d, rho))
                elif anomaly_type == "heading":
                    injected.append(self._inject_heading(traj.copy(), d, rho))
                elif anomaly_type == "speed":
                    injected.append(self._inject_speed(traj.copy(), rho))
                else:
                    raise ValueError(f"Unknown anomaly_type: {anomaly_type}")
            else:
                injected.append(traj.copy())

        return injected, labels

    def _select_points(self, T: int, rho: float) -> np.ndarray:
        """选择轨迹中 rho 比例的连续点作为异常注入位置"""
        n_pts = max(1, int(T * rho))
        # 选一段连续区间 (论文 Figure 4 中异常是连续的)
        start = self.rng.randint(0, max(1, T - n_pts))
        return np.arange(start, min(start + n_pts, T))

    def _inject_shift(self, traj: np.ndarray, d: int, rho: float) -> np.ndarray:
        """
        Shift deviation: 选中的航点沿垂直于航向方向偏移。

        论文 Figure 4 左:
          偏移方向 = 垂直于当前 COG
          偏移量 = d * grid_size (经纬度)

        实现:
          COG 是以北为 0、顺时针的角度
          垂直方向 = COG + 90° 或 COG - 90° (随机选)
          lat += offset * cos(perpendicular_angle)
          lon += offset * sin(perpendicular_angle)
        """
        T = len(traj)
        idx = self._select_points(T, rho)
        offset = d * self.grid_size

        for i in idx:
            cog_rad = np.radians(traj[i, 3])  # COG in radians
            # 垂直方向 (随机左或右)
            sign = self.rng.choice([-1, 1])
            perp = cog_rad + sign * np.pi / 2

            traj[i, 0] += offset * np.cos(perp)  # lat
            traj[i, 1] += offset * np.sin(perp)  # lon

        return traj

    def _inject_heading(self, traj: np.ndarray, d: int, rho: float) -> np.ndarray:
        """
        Abnormal heading: 选中航点的 COG 被大幅偏转。

        论文 Figure 4 右:
          COG 偏转 = d * 45° (d=1 → 45°, d=2 → 90°)
          同时 lat/lon 按偏转后的 COG 重新计算位置

        实现:
          COG += d * 45 * sign
          然后从上一个正常点出发, 按新 COG 和原 SOG 重新推算位置
        """
        T = len(traj)
        idx = self._select_points(T, rho)
        angle_offset = d * 45.0  # 度

        sign = self.rng.choice([-1, 1])
        for i in idx:
            traj[i, 3] = (traj[i, 3] + sign * angle_offset) % 360

            # 从前一个点出发按新 COG 推算位置 (简化: 用 SOG 和时间步长)
            if i > 0:
                cog_rad = np.radians(traj[i, 3])
                speed = traj[i, 2]
                # 假设 1 分钟间隔, speed 单位节, 转为度/分钟
                # 1 节 ≈ 1.852 km/h, 1° lat ≈ 111 km
                step_deg = speed * 1.852 / 60 / 111.0  # 近似
                traj[i, 0] = traj[i - 1, 0] + step_deg * np.cos(cog_rad)
                traj[i, 1] = traj[i - 1, 1] + step_deg * np.sin(cog_rad)

        return traj

    def _inject_speed(self, traj: np.ndarray, rho: float) -> np.ndarray:
        """
        Abnormal speed: 选中航点的 SOG 被异常放大或缩小。

        论文 Table 2: 异常速度没有 d 参数, 只有 r 和 rho。
        实现: SOG 乘以 2.5~4.0 (加速异常) 或 0.1~0.3 (急停异常)
        """
        T = len(traj)
        idx = self._select_points(T, rho)

        # 随机选加速或减速
        if self.rng.random() > 0.5:
            factor = self.rng.uniform(2.5, 4.0)  # 异常加速
        else:
            factor = self.rng.uniform(0.05, 0.3)  # 异常减速

        for i in idx:
            traj[i, 2] = traj[i, 2] * factor

        return traj

    def inject_mixed(
        self,
        trajectories: List[np.ndarray],
        r: float = 0.1,
        rho: float = 0.2,
        d: int = 1,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        """
        混合注入三种异常, 每种各占 r/3。

        Returns:
            injected: List[ndarray]
            labels:   ndarray (N,), 0=normal, 1=anomaly
            types:    ndarray (N,), 0=normal, 1=shift, 2=heading, 3=speed
        """
        N = len(trajectories)
        n_anom = max(3, int(N * r))
        n_each = n_anom // 3

        all_idx = self.rng.permutation(N)
        shift_idx = set(all_idx[:n_each])
        head_idx = set(all_idx[n_each:2 * n_each])
        speed_idx = set(all_idx[2 * n_each:3 * n_each])

        labels = np.zeros(N, dtype=np.int64)
        types = np.zeros(N, dtype=np.int64)
        injected = []

        for i, traj in enumerate(trajectories):
            if i in shift_idx:
                labels[i] = 1; types[i] = 1
                injected.append(self._inject_shift(traj.copy(), d, rho))
            elif i in head_idx:
                labels[i] = 1; types[i] = 2
                injected.append(self._inject_heading(traj.copy(), d, rho))
            elif i in speed_idx:
                labels[i] = 1; types[i] = 3
                injected.append(self._inject_speed(traj.copy(), rho))
            else:
                injected.append(traj.copy())

        return injected, labels, types

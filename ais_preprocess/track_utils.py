"""
track_utils.py — 航迹拆分、插值、滑动窗口等核心算法
"""

import numpy as np
import pandas as pd
from . import config
from .io_utils import accumulate


# ─────────────────────────────────────────────
# 停靠事件识别与剔除
# ─────────────────────────────────────────────

def _haversine_m(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """
    计算单点 (lat1, lon1) 到一组点 (lat2, lon2) 的 Haversine 距离，单位：米。
    """
    R = 6_371_000.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def remove_stop_events(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    识别并删除航迹中的停靠事件（系泊/抛锚）。

    停靠事件判定条件（滑动窗口扫描）：
      1. 持续时间 dt > STOP_MIN_DURATION_MS（默认 120 分钟）
      2. 窗口内 ≥ 90% 的点 speed < STOP_SOG_KNOTS（默认 0.5 节）
      3. 窗口内所有点到起始点的 Haversine 距离 < STOP_RADIUS_M（默认 500 米）

    满足以上条件的整段数据被删除。
    删除后若剩余数据因此产生新断口，交由上层 split_by_gap 处理。

    返回 (cleaned_df, n_events_removed)。
    """
    if df.empty or len(df) < 2:
        return df, 0

    df = df.sort_values("timestamp").reset_index(drop=True)
    n  = len(df)

    ts     = df["timestamp"].values.astype(np.int64)
    speeds = pd.to_numeric(df["speed"], errors="coerce").fillna(0).values
    lats   = pd.to_numeric(df["lat"],   errors="coerce").values
    lons   = pd.to_numeric(df["lon"],   errors="coerce").values

    stop_mask = np.zeros(n, dtype=bool)   # True = 属于停靠事件，需删除
    n_events  = 0

    i = 0
    while i < n:
        # 向右扩展最小窗口：找到第一个使持续时间 > STOP_MIN_DURATION_MS 的右边界 j
        # 窗口为 [i, j]（闭区间），ts[j] - ts[i] > STOP_MIN_DURATION_MS
        j = i + 1
        while j < n and (ts[j] - ts[i]) <= config.STOP_MIN_DURATION_MS:
            j += 1

        # j == n：从 i 到末尾持续时间仍未超过阈值，i 不可能是停靠起点
        if j >= n:
            i += 1
            continue

        # 此时 ts[j] - ts[i] > STOP_MIN_DURATION_MS，窗口 [i, j] 时间满足条件
        # 检查距离条件：[i, j] 内所有点到起始点距离 < STOP_RADIUS_M
        dists = _haversine_m(lats[i], lons[i], lats[i:j + 1], lons[i:j + 1])
        if np.any(dists >= config.STOP_RADIUS_M):
            i += 1
            continue

        # 检查速度条件：[i, j] 内 >= 90% 的点 speed < STOP_SOG_KNOTS
        slow_ratio = np.mean(speeds[i:j + 1] < config.STOP_SOG_KNOTS)
        if slow_ratio < 0.9:
            i += 1
            continue

        # 三个条件均满足：向右继续扩展，直到船离开停靠区域
        # 扩展条件：仍在半径内 且 速度仍慢
        while j + 1 < n:
            dist_next = _haversine_m(lats[i], lons[i],
                                     np.array([lats[j + 1]]),
                                     np.array([lons[j + 1]]))[0]
            if dist_next < config.STOP_RADIUS_M and speeds[j + 1] < config.STOP_SOG_KNOTS:
                j += 1
            else:
                break

        # 标记停靠段 [i, j]（含 j）
        stop_mask[i:j + 1] = True
        n_events += 1
        i = j + 1   # 跳过已处理的停靠段

    cleaned = df[~stop_mask].reset_index(drop=True)
    return cleaned, n_events


# ─────────────────────────────────────────────
# 拆分
# ─────────────────────────────────────────────

def split_by_gap(df: pd.DataFrame, gap: int = config.GAP_THRESHOLD) -> list[pd.DataFrame]:
    """按时间间距阈值拆分，返回非空子段列表。"""
    if df.empty:
        return []
    df = df.sort_values("timestamp").reset_index(drop=True)
    diffs        = df["timestamp"].diff().fillna(0)
    break_idx    = diffs[diffs > gap].index.tolist()
    segments, prev = [], 0
    for idx in break_idx:
        segments.append(df.iloc[prev:idx].reset_index(drop=True))
        prev = idx
    segments.append(df.iloc[prev:].reset_index(drop=True))
    return [s for s in segments if not s.empty]


def split_by_buffer_breaks(df: pd.DataFrame) -> tuple[bool, list[pd.DataFrame]]:
    """
    利用 _orig_idx 辅助列检测缓冲区过滤造成的断口并拆分。
    断口判定：相邻保留行的原始位置差值 > 1（中间有点被剔除）。
    返回 (was_split, segments)。
    """
    df = df.reset_index(drop=True)

    if config.ORIG_IDX_COL not in df.columns:
        return False, [df.drop(columns=[config.BUFFER_COL], errors="ignore")]

    orig_pos   = df[config.ORIG_IDX_COL].values
    break_locs = np.where(np.diff(orig_pos) > 1)[0] + 1

    df = df.drop(
        columns=[config.ORIG_IDX_COL, config.BUFFER_COL], errors="ignore"
    ).reset_index(drop=True)

    if len(break_locs) == 0:
        return False, [df]

    segments, prev = [], 0
    for loc in break_locs:
        seg = df.iloc[prev:loc].reset_index(drop=True)
        if not seg.empty:
            segments.append(seg)
        prev = loc
    if not df.iloc[prev:].empty:
        segments.append(df.iloc[prev:].reset_index(drop=True))

    return True, segments


# ─────────────────────────────────────────────
# 插值
# ─────────────────────────────────────────────

def _interp_angle(series: pd.Series) -> pd.Series:
    """
    0-360° 角度线性插值（sin/cos 分量法），正确处理跨 0° 情况。
    例：350°→10° 的插值路径经过 360°/0°，而非 180°。
    """
    valid = series.dropna()
    if valid.empty:
        return series
    rad   = np.deg2rad(valid.values.astype(float))
    sin_s = pd.Series(np.sin(rad), index=valid.index).reindex(series.index)
    cos_s = pd.Series(np.cos(rad), index=valid.index).reindex(series.index)
    angle = np.rad2deg(
        np.arctan2(sin_s.interpolate(method="index"), cos_s.interpolate(method="index"))
    ) % 360
    return pd.Series(angle, index=series.index)


def interpolate(df: pd.DataFrame, interval: int = config.INTERP_INTERVAL) -> pd.DataFrame:
    """
    以 interval（ms）为步长对航迹做线性插值：
      - lon / lat / speed：普通线性插值
      - course：角度感知插值（处理跨 0°）
      - 其余列：前向填充
    """
    if df.empty or len(df) < 2:
        return df

    df = df.sort_values("timestamp").reset_index(drop=True)

    # 去重保障（理论上 stage1 已处理，此处为最后防线）
    dup = df["timestamp"].duplicated().sum()
    if dup > 0:
        accumulate("ts_dups", int(dup))
        df = df.drop_duplicates(subset="timestamp", keep="first").reset_index(drop=True)
    if len(df) < 2:
        return df

    ts_min  = int(df["timestamp"].iloc[0])
    ts_max  = int(df["timestamp"].iloc[-1])
    new_ts  = np.arange(ts_min, ts_max + 1, interval)
    all_ts  = np.sort(np.union1d(new_ts, df["timestamp"].values))
    df_idx  = df.set_index("timestamp").reindex(all_ts)

    for col in ["lon", "lat", "speed"]:
        if col in df_idx.columns:
            df_idx[col] = pd.to_numeric(df_idx[col], errors="coerce").interpolate(method="index")

    if "course" in df_idx.columns:
        df_idx["course"] = _interp_angle(pd.to_numeric(df_idx["course"], errors="coerce"))

    other = [c for c in df_idx.columns if c not in ["lon", "lat", "speed", "course"]]
    df_idx[other] = df_idx[other].ffill()

    df_new = df_idx.reset_index().rename(columns={"index": "timestamp"})
    return df_new[np.isin(df_new["timestamp"].values, new_ts)].reset_index(drop=True)


# ─────────────────────────────────────────────
# 滑动窗口
# ─────────────────────────────────────────────

def sliding_window(
    df: pd.DataFrame,
    window: int = config.WINDOW_SIZE,
    step: int   = config.WINDOW_STEP,
) -> list[pd.DataFrame]:
    """将 DataFrame 按滑动窗口切分为重叠子段列表。"""
    segments, n, start = [], len(df), 0
    while start + window <= n:
        segments.append(df.iloc[start : start + window].reset_index(drop=True))
        start += step
    # 末尾不足一个完整窗口但 >= MIN_POINTS 时保留
    if start < n and (n - start) >= config.MIN_POINTS:
        segments.append(df.iloc[start:].reset_index(drop=True))
    return segments

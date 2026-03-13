"""
viz/data_utils.py — 数据处理工具
====================================
· downsample            : 按点数上限均匀降采样
· resample_by_interval  : 按时间间隔稀疏化（保首尾）
· extract_stop_events   : 停靠 / 锚泊事件检测
"""

import numpy as np
import pandas as pd

from .. import config as _cfg
from ..track_utils import _haversine_m


def downsample(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """保留最多 `limit` 个点，均匀抽取，维持时序。"""
    if len(df) > limit:
        step = max(1, len(df) // limit)
        return df.iloc[::step].reset_index(drop=True)
    return df


def resample_by_interval(df: pd.DataFrame, interval_ms: int) -> pd.DataFrame:
    """
    按时间分辨率稀疏化：每隔至少 interval_ms 毫秒保留一个点。
    始终保留首、尾点；不改变航迹形状。
    """
    if interval_ms <= 0 or len(df) < 2:
        return df
    df = df.sort_values("timestamp").reset_index(drop=True)
    ts = df["timestamp"].values
    keep = [0]
    last_kept = ts[0]
    for i in range(1, len(ts) - 1):
        if ts[i] - last_kept >= interval_ms:
            keep.append(i)
            last_kept = ts[i]
    keep.append(len(df) - 1)
    return df.iloc[keep].reset_index(drop=True)


def extract_stop_events(df_raw: pd.DataFrame) -> list[dict]:
    """
    检测停靠（锚泊）事件，返回事件列表，每项包含：
      vessel_id, lat, lon, ts_start, ts_end, dur_min, pts

    判定条件（阈值来自主 config）：
      · 窗口内所有点距起点 < STOP_RADIUS_M
      · 90% 以上点 SOG < STOP_SOG_KNOTS
      · 持续时间 ≥ STOP_MIN_DURATION_MS
    """
    if df_raw.empty:
        return []

    vid  = str(df_raw["vessel_id"].iloc[0]) if "vessel_id" in df_raw.columns else "?"
    df_s = df_raw.sort_values("timestamp").reset_index(drop=True)
    n    = len(df_s)
    ts   = df_s["timestamp"].values.astype(np.int64)
    lats = pd.to_numeric(df_s["lat"],   errors="coerce").values
    lons = pd.to_numeric(df_s["lon"],   errors="coerce").values
    spds = pd.to_numeric(df_s["speed"], errors="coerce").fillna(0).values

    events: list[dict] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and (ts[j] - ts[i]) <= _cfg.STOP_MIN_DURATION_MS:
            j += 1
        if j >= n:
            i += 1
            continue

        dists = _haversine_m(lats[i], lons[i], lats[i:j+1], lons[i:j+1])
        if np.any(dists >= _cfg.STOP_RADIUS_M):
            i += 1
            continue
        if np.mean(spds[i:j+1] < _cfg.STOP_SOG_KNOTS) < 0.9:
            i += 1
            continue

        while j + 1 < n:
            d = _haversine_m(lats[i], lons[i],
                             np.array([lats[j+1]]), np.array([lons[j+1]]))[0]
            if d < _cfg.STOP_RADIUS_M and spds[j+1] < _cfg.STOP_SOG_KNOTS:
                j += 1
            else:
                break

        events.append({
            "vessel_id": vid,
            "lat":       float(lats[i]),
            "lon":       float(lons[i]),
            "ts_start":  int(ts[i]),
            "ts_end":    int(ts[j]),
            "dur_min":   int((ts[j] - ts[i]) / 60_000),
            "pts":       list(zip(lats[i:j+1].tolist(), lons[i:j+1].tolist())),
        })
        i = j + 1

    return events

"""
io_utils.py — 文件读写与计数器工具
"""

import os
import pandas as pd
from . import config

# ─────────────────────────────────────────────
# 保存计数器（跨模块共享，用于阶段末汇总）
# ─────────────────────────────────────────────
_counter: dict = {"count": 0, "rows": 0}


def save_track(df: pd.DataFrame, path: str) -> None:
    """保存航迹 CSV，自动剔除内部辅助列，并累计计数。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = df.drop(columns=[config.ORIG_IDX_COL, config.BUFFER_COL], errors="ignore")
    out.to_csv(path, index=False)
    _counter["count"] += 1
    _counter["rows"]  += len(out)


def flush_summary(label: str = "") -> None:
    """打印当前计数器汇总并重置。"""
    tag = f"[{label}] " if label else ""
    print(f"  {tag}共保存 {_counter['count']} 个文件，合计 {_counter['rows']} 行")
    _counter["count"] = 0
    _counter["rows"]  = 0


def get_and_clear(key: str) -> int:
    """读取并清除计数器中的附加字段（如 ts_dups）。"""
    return _counter.pop(key, 0)


def accumulate(key: str, value: int) -> None:
    """向计数器追加任意附加字段。"""
    _counter[key] = _counter.get(key, 0) + value

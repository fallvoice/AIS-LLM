"""
stages.py — 四个处理阶段的主逻辑
每个 stage 函数职责单一，参数均来自 config，可独立调用或按顺序串联。
"""

import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from . import config
from .io_utils  import save_track, flush_summary, get_and_clear
from .coastline import HAS_GEO, build_buffer, apply_filter
from .track_utils import (
    remove_stop_events,
    split_by_gap,
    split_by_buffer_breaks,
    interpolate,
    sliding_window,
)


# ═════════════════════════════════════════════
# 第一阶段：读取 → 过滤 → 按 vessel_id 导出
# ═════════════════════════════════════════════

def stage1(input_csv: str, output_dir: str) -> list[str]:
    """
    读取原始 CSV，执行点级别过滤：
      1. 经纬度范围过滤
      2. 速度过滤
      3. 按 vessel_id 分组去重
      4. 海岸线缓冲区过滤（保留 _orig_idx 供第二阶段断口检测）
    导出每条船的数据到 output_dir/vessel_id.csv。
    """
    print("=" * 60)
    print("【第一阶段】读取 → 过滤 → 按 vessel_id 导出")
    print("=" * 60)

    df = pd.read_csv(input_csv)
    print(f"  原始行数: {len(df)}")

    df = df[df["lon"].between(config.LON_MIN, config.LON_MAX)
          & df["lat"].between(config.LAT_MIN, config.LAT_MAX)]
    print(f"  经纬度过滤后: {len(df)} 行")

    df = df[df["speed"] <= config.SPEED_MAX]
    print(f"  速度过滤后:   {len(df)} 行")

    df = df.sort_values("timestamp").reset_index(drop=True)
    os.makedirs(output_dir, exist_ok=True)

    # 构建缓冲区（一次构建，所有船共用）
    coast_buffer = _try_build_buffer()

    exported           = []
    total_dup_removed  = 0
    total_coast_removed = 0

    for vid, group in df.groupby("vessel_id"):
        group = group.sort_values("timestamp").reset_index(drop=True)

        # 分组去重：① 全列重复 → 重复写入；② 同 timestamp 不同内容 → 保留首条
        n_before = len(group)
        group = group.drop_duplicates(keep="first")
        group = group.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
        total_dup_removed += n_before - len(group)

        if coast_buffer is not None:
            group, n_removed = apply_filter(group, coast_buffer)
            total_coast_removed += n_removed

        if group.empty:
            continue

        path = os.path.join(output_dir, f"{vid}.csv")
        group.to_csv(path, index=False)
        exported.append(path)

    if total_dup_removed > 0:
        print(f"  分组去重删除:   {total_dup_removed} 条重复行")
    if coast_buffer is not None and total_coast_removed > 0:
        print(f"  缓冲区过滤剔除: {total_coast_removed} 个近岸点")
    print(f"  共导出 {len(exported)} 条 vessel_id 数据\n")
    return exported


# ═════════════════════════════════════════════
# 第二阶段：质量检测 → 断口拆分 → 时间拆分 → 插值
# ═════════════════════════════════════════════

def stage2(track_files: list[str], interp_dir: str) -> list[str]:
    """
    对每条 vessel_id 航迹：
      A. 停靠事件识别与剔除（系泊/抛锚段删除，剩余段交由后续步骤拆分）
      B. 缓冲区断口检测 → 拆分（若有）
      C. 每段再做 30min 时间阈值拆分
      D. 线性插值并导出
    """
    print("=" * 60)
    print("【第二阶段】停靠剔除 → 断口拆分 → 时间拆分 → 插值")
    print("=" * 60)

    os.makedirs(interp_dir, exist_ok=True)
    exported         = []
    total_stops      = 0   # 停靠事件段总数
    tracks_with_stop = 0   # 含停靠事件的航迹条数
    tracks_split_by_stop = 0   # 因停靠剔除导致航迹断裂的条数
    buf_splits    = 0
    time_splits   = 0

    for fpath in track_files:
        df  = pd.read_csv(fpath)
        vid = os.path.splitext(os.path.basename(fpath))[0]

        # Step A：停靠事件识别与剔除
        df, n_stops = remove_stop_events(df)
        if n_stops > 0:
            total_stops      += n_stops
            tracks_with_stop += 1
            # 停靠段删除后，若航迹内部产生时间断口则说明航迹被拆分
            # 此处先检测：若剩余数据的时间间距超过阈值，说明停靠剔除造成了断裂
            if not df.empty:
                gaps = df["timestamp"].diff().fillna(0)
                if (gaps > config.GAP_THRESHOLD).any():
                    tracks_split_by_stop += 1
        if df.empty:
            continue

        # Step B
        has_orig = config.ORIG_IDX_COL in df.columns
        if has_orig:
            was_split, buf_segs = split_by_buffer_breaks(df)
            if was_split:
                buf_splits += 1
        else:
            buf_segs  = [df.drop(columns=[config.BUFFER_COL], errors="ignore")]
            was_split = False

        # Step C
        all_segs = []
        for b_idx, b_seg in enumerate(buf_segs, start=1):
            if b_seg.empty:
                continue
            b_label   = f"{vid}_b{b_idx}" if was_split else vid
            time_segs = split_by_gap(b_seg)
            if len(time_segs) == 1:
                all_segs.append((b_label, time_segs[0]))
            else:
                time_splits += 1
                for t_idx, t_seg in enumerate(time_segs, start=1):
                    all_segs.append((f"{b_label}_{t_idx}", t_seg))

        # Step D
        for seg_name, seg in all_segs:
            if seg.empty:
                continue
            out_path = os.path.join(interp_dir, f"{seg_name}.csv")
            save_track(interpolate(seg), out_path)
            exported.append(out_path)

    flush_summary()
    if total_stops:
        print(f"  停靠事件剔除:   {total_stops} 段"
              f"（涉及 {tracks_with_stop} 条航迹，"
              f"其中 {tracks_split_by_stop} 条因此被拆分）")
    if buf_splits:  print(f"  缓冲区断口拆分: {buf_splits} 条航迹受影响")
    if time_splits: print(f"  30min阈值拆分:  {time_splits} 条航迹受影响")
    ts_dups = get_and_clear("ts_dups")
    if ts_dups:     print(f"  重复timestamp:  {ts_dups} 处已自动去重")
    print("✅ 第二阶段完成\n")
    return exported


# ═════════════════════════════════════════════
# 第三阶段：筛选长度 → 滑动窗口分割
# ═════════════════════════════════════════════

def stage3(interp_files: list[str], track3_dir: str) -> list[str]:
    """
    剔除少于 MIN_POINTS 的短航迹；
    超过 MAX_POINTS 的航迹用滑动窗口分割为重叠子序列。
    """
    print("=" * 60)
    print("【第三阶段】筛选长度 → 滑动窗口分割")
    print("=" * 60)

    os.makedirs(track3_dir, exist_ok=True)
    exported = []
    skipped  = 0
    windowed = 0

    for fpath in interp_files:
        df   = pd.read_csv(fpath)
        base = os.path.splitext(os.path.basename(fpath))[0]
        n    = len(df)

        if n < config.MIN_POINTS:
            skipped += 1
            continue

        if n <= config.MAX_POINTS:
            out_path = os.path.join(track3_dir, f"{base}.csv")
            save_track(df, out_path)
            exported.append(out_path)
        else:
            windowed += 1
            for j, win in enumerate(sliding_window(df), start=1):
                out_path = os.path.join(track3_dir, f"{base}_{j}.csv")
                save_track(win, out_path)
                exported.append(out_path)

    flush_summary()
    print(f"  剔除 {skipped} 条（< {config.MIN_POINTS} 点），"
          f"滑动窗口分割 {windowed} 条")
    print("✅ 第三阶段完成\n")
    return exported


# ═════════════════════════════════════════════
# 第四阶段：MinMaxScaler 归一化
# ═════════════════════════════════════════════

def stage4(track3_files: list[str], track4_dir: str) -> None:
    """
    在所有 track3 文件上全局 fit MinMaxScaler，
    对 NORMALIZE_COLS 列归一化至 [0, 1] 后导出。
    """
    print("=" * 60)
    print("【第四阶段】MinMaxScaler 归一化")
    print("=" * 60)

    os.makedirs(track4_dir, exist_ok=True)
    all_frames, valid_files = [], []

    for fpath in track3_files:
        df           = pd.read_csv(fpath)
        cols_present = [c for c in config.NORMALIZE_COLS if c in df.columns]
        if cols_present:
            all_frames.append(df[cols_present])
            valid_files.append((fpath, cols_present))

    if not all_frames:
        print("  ⚠ 未找到可归一化的列，跳过")
        return

    combined = pd.concat(all_frames, ignore_index=True)
    scaler   = MinMaxScaler()
    scaler.fit(combined)
    print(f"  全局 fit 完成（{len(all_frames)} 个文件）")
    print(f"  归一化列: {list(combined.columns)}")

    for fpath, cols_present in valid_files:
        df = pd.read_csv(fpath)
        df[cols_present] = scaler.transform(df[cols_present])
        save_track(df, os.path.join(track4_dir, os.path.basename(fpath)))

    flush_summary()
    print("✅ 第四阶段完成\n")


# ─────────────────────────────────────────────
# 内部辅助
# ─────────────────────────────────────────────

def _try_build_buffer():
    """尝试构建海岸线缓冲区，失败时返回 None 并打印原因。"""
    if not config.ENABLE_COAST_FILTER:
        return None
    if not HAS_GEO:
        print("  ⚠ 未安装 geopandas，跳过海岸线过滤")
        return None
    if not os.path.isdir(config.COASTLINE_DIR):
        print(f"  ⚠ 未找到海岸线目录，跳过海岸线过滤")
        return None
    print("  正在构建海岸线缓冲区...")
    try:
        return build_buffer(config.COASTLINE_DIR)
    except Exception as e:
        print(f"  ⚠ 缓冲区构建失败（{e}），已跳过")
        return None

"""
viz/stages.py — 各处理阶段可视化入口
======================================
对外公开函数（由 viz/__init__.py 重新导出）：

  visualize_stage1_before(input_csv)    Stage1 前：原始散点 + 时间轴
  visualize_stage1_after(track_dir)     Stage1 后：过滤后航迹（folium，默认停用）
  visualize_stage2_after(interp_dir)    Stage2 后：拆分插值 + 停靠事件（默认停用）
  visualize_stage3_after(track3_dir)    Stage3 后：最终航迹 + 时间轴 + hover
  visualize_all(input_csv)              一键生成全部启用图
"""

import glob
import os

import pandas as pd

from . import config as vc
from .timeline import build as build_timeline
from .anchorage import build as build_anchorage
from .io_utils import save_folium
from .. import config as _cfg

try:
    import folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False


def visualize_stage1_before(input_csv: str) -> None:
    """原始 CSV 散点地图（无 hover，大数据优化）。输出：viz/stage1_before.html"""
    if not vc.ENABLE_STAGE1_BEFORE:
        return
    print("  [可视化] Stage1 前 — 原始数据散点 + 时间轴")
    try:
        df = pd.read_csv(input_csv)
        df = df[df["lon"].between(vc.LON_MIN, vc.LON_MAX) &
                df["lat"].between(vc.LAT_MIN, vc.LAT_MAX)]
        if "timestamp" not in df.columns or "vessel_id" not in df.columns:
            print("  ⚠ 缺少 timestamp / vessel_id 列"); return
        df = df.dropna(subset=["lat", "lon", "timestamp"]).copy()
        build_timeline(
            df,
            out_path     = os.path.join(vc.VIZ_DIR, "stage1_before.html"),
            title        = "Stage 1 前 — 原始数据  拖动时间轴 · 调节点间隔 · 筛选船只",
            mode         = "scatter",
            enable_hover = False,
        )
    except Exception as e:
        print(f"  ⚠ Stage1前可视化失败: {e}")


def visualize_stage1_after(track_dir: str) -> None:
    """Stage1 folium 航迹地图（默认停用）。输出：viz/stage1_after.html"""
    if not HAS_FOLIUM or not vc.ENABLE_STAGE1_AFTER:
        return
    print("  [可视化] Stage1 后 — 过滤后航迹线")
    try:
        from .folium_utils import base_map, add_legend, draw_track
        from .palette import palette
        files = sorted(glob.glob(os.path.join(track_dir, "*.csv")))
        if not files:
            print(f"  ⚠ 未找到 Stage1 输出：{os.path.relpath(track_dir, _cfg.BASE_DIR)}"); return
        m = base_map("Stage 1 后 — 过滤后航迹")
        colors = palette(len(files)); cmap = {}
        for fpath, color in zip(files, colors):
            df = pd.read_csv(fpath)
            if df.empty or "lat" not in df.columns: continue
            if "timestamp" in df.columns:
                df = df.sort_values("timestamp").reset_index(drop=True)
            name = os.path.splitext(os.path.basename(fpath))[0]
            grp  = folium.FeatureGroup(name=f"🚢 {name[:18]}", show=True)
            draw_track(grp, df, color, name)
            grp.add_to(m); cmap[name] = color
        folium.LayerControl(collapsed=True).add_to(m)
        add_legend(m, cmap)
        save_folium(m, os.path.join(vc.VIZ_DIR, "stage1_after.html"))
    except Exception as e:
        print(f"  ⚠ Stage1后可视化失败: {e}")


def visualize_stage2_after(interp_dir: str) -> None:
    """Stage2 folium 航迹 + 停靠事件地图（默认停用）。输出：viz/stage2_after.html"""
    if not HAS_FOLIUM or not vc.ENABLE_STAGE2_AFTER:
        return
    print("  [可视化] Stage2 后 — 航迹线 + 停靠事件标记")
    try:
        from .folium_utils import base_map, add_legend, draw_track, draw_stop_events
        from .palette import palette
        files = sorted(glob.glob(os.path.join(interp_dir, "*.csv")))
        if not files:
            print(f"  ⚠ 未找到 Stage2 输出：{os.path.relpath(interp_dir, _cfg.BASE_DIR)}"); return
        m = base_map("Stage 2 后 — 拆分·插值  ⚓=停靠事件")
        colors = palette(len(files)); cmap = {}; total_stops = 0
        stop_grp = folium.FeatureGroup(name="⚓ 停靠事件", show=True)
        for s1f in sorted(glob.glob(os.path.join(_cfg.OUTPUT_DIR, "*.csv"))):
            try:
                df_raw = pd.read_csv(s1f)
                if "timestamp" in df_raw.columns:
                    df_raw = df_raw.sort_values("timestamp").reset_index(drop=True)
                total_stops += draw_stop_events(stop_grp, df_raw)
            except Exception:
                pass
        stop_grp.add_to(m)
        for fpath, color in zip(files, colors):
            df = pd.read_csv(fpath)
            if df.empty or "lat" not in df.columns: continue
            if "timestamp" in df.columns:
                df = df.sort_values("timestamp").reset_index(drop=True)
            name = os.path.splitext(os.path.basename(fpath))[0]
            grp  = folium.FeatureGroup(name=f"🚢 {name[:18]}", show=True)
            draw_track(grp, df, color, name)
            grp.add_to(m); cmap[name] = color
        if total_stops > 0:
            print(f"    停靠事件标注: {total_stops} 处")
        folium.LayerControl(collapsed=True).add_to(m)
        add_legend(m, cmap); save_folium(m, os.path.join(vc.VIZ_DIR, "stage2_after.html"))
    except Exception as e:
        print(f"  ⚠ Stage2后可视化失败: {e}")


def visualize_stage3_after(track3_dir: str) -> None:
    """最终航迹 Canvas 时间轴地图（hover 高亮 + 数据点开关）。输出：viz/stage3_after.html"""
    if not vc.ENABLE_STAGE3_AFTER:
        return
    print("  [可视化] Stage3 后 — 最终航迹 + 时间轴 + hover高亮 + 数据点切换")
    try:
        files = sorted(glob.glob(os.path.join(track3_dir, "*.csv")))
        if not files:
            print(f"  ⚠ 未找到 Stage3 输出：{os.path.relpath(track3_dir, _cfg.BASE_DIR)}"); return
        frames = []
        for fpath in files:
            df = pd.read_csv(fpath)
            if df.empty or "lat" not in df.columns or "timestamp" not in df.columns: continue
            df = df.sort_values("timestamp").reset_index(drop=True)
            df["track_id"] = os.path.splitext(os.path.basename(fpath))[0]
            frames.append(df)
        if not frames:
            print("  ⚠ 所有 Stage3 文件均无有效数据"); return
        df_all = pd.concat(frames, ignore_index=True)
        build_timeline(
            df_all,
            out_path     = os.path.join(vc.VIZ_DIR, "stage3_after.html"),
            title        = "Stage 3 后 — 最终航迹  拖动时间轴 · 调节点间隔 · 数据点开关 · 悬浮高亮",
            mode         = "track",
            enable_hover = True,
        )
    except Exception as e:
        print(f"  ⚠ Stage3后可视化失败: {e}")


def visualize_all(input_csv: str = None) -> None:
    """按开关配置一键生成所有可视化文件。"""
    if not HAS_FOLIUM:
        print("  ⚠ 未安装 folium，跳过可视化。pip install folium"); return
    print("=" * 60)
    print("【可视化】生成各阶段处理前后地图")
    print("=" * 60)
    src = input_csv or _cfg.INPUT_CSV
    visualize_stage1_before(src)
    visualize_stage1_after(_cfg.OUTPUT_DIR)
    visualize_stage2_after(_cfg.INTERP_DIR)
    visualize_stage3_after(_cfg.TRACK3_DIR)
    visualize_anchorage(_cfg.OUTPUT_DIR)
    print(f"  输出目录: {os.path.relpath(vc.VIZ_DIR, _cfg.BASE_DIR)}/\n")


def visualize_anchorage(stage1_dir: str = None) -> None:
    """anchorage.html: 从 Stage1 输出检测停靠事件，生成气泡锚泊专项地图。"""
    if not vc.ENABLE_ANCHORAGE:
        return
    print("  [可视化] 锚泊专项地图 — 停靠事件汇总")
    src_dir = stage1_dir or _cfg.OUTPUT_DIR
    try:
        all_events = []
        for s1f in sorted(__import__('glob').glob(__import__('os').path.join(src_dir, "*.csv"))):
            try:
                df_raw = __import__('pandas').read_csv(s1f)
                if "timestamp" in df_raw.columns:
                    df_raw = df_raw.sort_values("timestamp").reset_index(drop=True)
                all_events.extend(extract_stop_events(df_raw))
            except Exception:
                pass
        if not all_events:
            print(f"  ⚠ 未检测到锚泊事件（{__import__('os').path.relpath(src_dir, _cfg.BASE_DIR)}）"); return
        build_anchorage(
            all_events,
            out_path = __import__('os').path.join(vc.VIZ_DIR, "anchorage.html"),
            title    = f"锚泊事件专项图  共 {len(all_events)} 处",
        )
        print(f"    共标注 {len(all_events)} 个锚泊事件")
    except Exception as e:
        print(f"  ⚠ 锚泊图生成失败: {e}")

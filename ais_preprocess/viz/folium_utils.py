"""
viz/folium_utils.py — folium 辅助工具
==========================================
· base_map         : 创建基础 folium 地图（含标题）
· add_legend        : 右下角船只颜色图例
· draw_track        : 绘制单条航迹（折线 + 途经点 + 起终点标记）
· draw_stop_events  : 将停靠事件绘制到 folium FeatureGroup
"""

from . import config as vc
from .data_utils import downsample, extract_stop_events

try:
    import folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False


def base_map(title: str = "") -> "folium.Map":
    """创建以研究区域为中心的基础 folium 地图，可附带顶部标题。"""
    if not HAS_FOLIUM:
        raise ImportError("请先安装 folium: pip install folium")
    m = folium.Map(
        location=vc.MAP_CENTER,
        zoom_start=11,
        tiles="CartoDB positron",
        attr="© CartoDB © OpenStreetMap",
    )
    m.fit_bounds([[vc.LAT_MIN, vc.LON_MIN], [vc.LAT_MAX, vc.LON_MAX]])
    if title:
        m.get_root().html.add_child(folium.Element(
            f'<div style="position:fixed;top:12px;left:50%;transform:translateX(-50%);'
            f'z-index:9999;background:rgba(255,255,255,0.93);padding:5px 18px;'
            f'border-radius:4px;font-family:monospace;font-size:13px;'
            f'box-shadow:0 2px 6px rgba(0,0,0,0.16);pointer-events:none;">'
            f'{title}</div>'
        ))
    return m


def add_legend(m, cmap: dict, max_items: int = 20) -> None:
    """在地图右下角插入船只颜色图例。"""
    items   = list(cmap.items())[:max_items]
    entries = "".join(
        f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0;">'
        f'<div style="width:12px;height:12px;border-radius:50%;background:{c};flex-shrink:0;"></div>'
        f'<span style="font-size:11px;color:#334155;overflow:hidden;text-overflow:ellipsis;'
        f'white-space:nowrap;max-width:150px;">{str(k)[:22]}</span></div>'
        for k, c in items
    )
    extra = (
        f'<div style="font-size:11px;color:#94a3b8;margin-top:3px;">'
        f'+ {len(cmap) - max_items} more…</div>'
        if len(cmap) > max_items else ""
    )
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;bottom:100px;right:12px;z-index:9999;'
        f'background:rgba(255,255,255,0.95);padding:8px 12px;border-radius:6px;'
        f'box-shadow:0 2px 8px rgba(0,0,0,0.14);max-height:260px;overflow-y:auto;">'
        f'{entries}{extra}</div>'
    ))


def draw_track(grp, df, color: str, track_name: str) -> None:
    """
    将一条航迹绘制到 folium FeatureGroup：
    · 折线连接所有点（含 tooltip）
    · 途经点小圆（含时间/速度 tooltip）
    · 绿色起点、红色终点标记
    """
    if not HAS_FOLIUM:
        return
    df_plot = downsample(df, vc.MAX_TRACK_POINTS)
    coords  = list(zip(df_plot["lat"], df_plot["lon"]))
    if not coords:
        return

    folium.PolyLine(
        locations=coords, color=color, weight=2,
        opacity=0.82, tooltip=track_name,
    ).add_to(grp)

    for _, row in df_plot.iterrows():
        ts_str  = str(int(row["timestamp"])) if "timestamp" in row else ""
        spd_str = f"{row['speed']:.1f}"      if "speed"     in row else ""
        folium.CircleMarker(
            location=[row["lat"], row["lon"]], radius=2.5,
            color=color, fill=True, fill_color="#ffffff",
            fill_opacity=0.85, weight=1.2,
            tooltip=f"t:{ts_str}<br>spd:{spd_str}",
        ).add_to(grp)

    folium.CircleMarker(
        location=coords[0], radius=5,
        color="#16a34a", fill=True, fill_color="#16a34a",
        fill_opacity=1.0, weight=1.5,
        tooltip=f"▶ START  {track_name}",
    ).add_to(grp)
    folium.CircleMarker(
        location=coords[-1], radius=5,
        color="#dc2626", fill=True, fill_color="#dc2626",
        fill_opacity=1.0, weight=1.5,
        tooltip=f"■ END  {track_name}",
    ).add_to(grp)


def draw_stop_events(grp, df_raw) -> int:
    """
    检测并将停靠事件绘制到 folium FeatureGroup。
    返回检测到的事件数量。
    """
    if not HAS_FOLIUM:
        return 0
    events = extract_stop_events(df_raw)
    for ev in events:
        folium.PolyLine(
            locations=ev["pts"], color="#f97316", weight=6, opacity=0.55,
            tooltip=f"⚓ {ev['vessel_id']}  {ev['dur_min']} 分钟",
        ).add_to(grp)
        folium.CircleMarker(
            location=ev["pts"][0], radius=7,
            color="#f97316", fill=True, fill_color="#f97316",
            fill_opacity=0.9, weight=2,
            tooltip=f"⚓ 停靠开始  {ev['dur_min']} 分钟",
        ).add_to(grp)
    return len(events)

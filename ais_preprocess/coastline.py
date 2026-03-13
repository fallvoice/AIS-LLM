"""
coastline.py — 海岸线缓冲区构建与近岸点过滤
"""

import glob
import os
import numpy as np
import pandas as pd
from . import config

try:
    import geopandas as gpd
    from shapely.geometry import Point, box
    HAS_GEO = True
except ImportError:
    HAS_GEO = False


def _find_shp(coastline_dir: str) -> str:
    """在指定目录下自动找到第一个 .shp 文件。"""
    files = glob.glob(os.path.join(coastline_dir, "*.shp"))
    if not files:
        raise FileNotFoundError(f"在 {coastline_dir} 下未找到 .shp 文件")
    if len(files) > 1:
        print(f"  ⚠ 找到多个shp，使用: {files[0]}")
    return files[0]


def build_buffer(coastline_dir: str):
    """
    读取海岸线 shp → 裁剪研究区域 → 投影 UTM → 生成缓冲区 → 转回 WGS84。
    返回 WGS84 坐标系下的缓冲区几何体（Shapely Polygon）。
    """
    shp_path = _find_shp(coastline_dir)
    print(f"  海岸线文件: {os.path.relpath(shp_path, config.BASE_DIR)}")

    coast = gpd.read_file(shp_path)
    bbox  = box(
        config.LON_MIN - 0.1, config.LAT_MIN - 0.1,
        config.LON_MAX + 0.1, config.LAT_MAX + 0.1,
    )
    coast = coast[coast.intersects(bbox)].copy()
    if coast.empty:
        raise ValueError("裁剪后海岸线为空，请检查 shp 坐标系是否为 WGS84")

    coast        = coast.set_crs("EPSG:4326", allow_override=True)
    coast_proj   = coast.to_crs(config.COAST_CRS)
    buffered     = coast_proj.buffer(config.BUFFER_METERS)
    union        = buffered.union_all() if hasattr(buffered, "union_all") else buffered.unary_union
    buffer_wgs84 = gpd.GeoSeries([union], crs=config.COAST_CRS).to_crs("EPSG:4326").iloc[0]

    print(f"  ✔ 缓冲区构建完成（{config.BUFFER_METERS} m = "
          f"{config.BUFFER_METERS / 1852:.1f} 海里）")
    return buffer_wgs84


def apply_filter(df: pd.DataFrame, buffer_geom) -> tuple[pd.DataFrame, int]:
    """
    剔除落在缓冲区内的近岸点，同时记录原始行号（_orig_idx）供断口检测使用。
    返回 (filtered_df, n_removed)。
    """
    df = df.reset_index(drop=True)
    df[config.ORIG_IDX_COL] = np.arange(len(df))

    points    = gpd.GeoSeries(
        [Point(lon, lat) for lon, lat in zip(df["lon"], df["lat"])],
        crs="EPSG:4326",
    )
    in_buffer = points.within(buffer_geom).values
    n_removed = int(in_buffer.sum())
    df        = df[~in_buffer].reset_index(drop=True)
    return df, n_removed

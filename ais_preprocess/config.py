"""
config.py — 所有路径与参数的统一配置入口
修改参数只需编辑此文件，无需触碰其他模块。
"""

import os

# ─────────────────────────────────────────────
# 根目录（自动定位到项目文件夹）
# ─────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ─────────────────────────────────────────────
# 路径
# ─────────────────────────────────────────────
INPUT_CSV     = os.path.join(BASE_DIR, "input", "unipi_ais_dynamic_jan2018.csv")
COASTLINE_DIR = os.path.join(BASE_DIR, "input", "coastline")
OUTPUT_DIR    = os.path.join(BASE_DIR, "output", "tracks")
INTERP_DIR    = os.path.join(BASE_DIR, "output", "tracks_interp")
TRACK3_DIR    = os.path.join(BASE_DIR, "output", "track3")
TRACK4_DIR    = os.path.join(BASE_DIR, "output", "track4")

# ─────────────────────────────────────────────
# 第一阶段：空间与速度过滤
# ─────────────────────────────────────────────
LON_MIN, LON_MAX  = 23.1, 23.7
LAT_MIN, LAT_MAX  = 37.5, 37.9
SPEED_MAX         = 30

# ─────────────────────────────────────────────
# 海岸线缓冲区
# ─────────────────────────────────────────────
ENABLE_COAST_FILTER = True
BUFFER_METERS       = 1852          # 1 海里 = 1852 米
COAST_CRS           = "EPSG:32634"  # UTM Zone 34N，适用于希腊海域（lon≈23°）

# ─────────────────────────────────────────────
# 第二阶段：航迹质量检测与拆分
# ─────────────────────────────────────────────
GAP_THRESHOLD   = 1_800_000         # 时间间距阈值，ms（30 分钟）
INTERP_INTERVAL = 60_000            # 插值步长，ms（1 分钟）

# 停靠事件识别（系泊/抛锚检测）
STOP_MIN_DURATION_MS = 30 * 60 * 1000   # 最短停靠持续时间，ms（30 分钟）
STOP_SOG_KNOTS       = 0.5               # 停靠判定速度阈值，节
STOP_RADIUS_M        = 500               # 停靠判定半径，米（到起始点的 Haversine 距离）

# ─────────────────────────────────────────────
# 第三阶段：航迹筛选与滑动窗口
# ─────────────────────────────────────────────
MIN_POINTS  = 42                    # 少于此点数的航迹剔除
MAX_POINTS  = 150                   # 超过此点数触发滑动窗口
WINDOW_SIZE = 150                   # 滑动窗口大小（数据点数）
WINDOW_STEP = 75                    # 滑动步长（50% 重叠）

# ─────────────────────────────────────────────
# 第四阶段：归一化
# ─────────────────────────────────────────────
NORMALIZE_COLS = ["lon", "lat", "speed", "course"]

# ─────────────────────────────────────────────
# 内部辅助列（不写入最终输出）
# ─────────────────────────────────────────────
BUFFER_COL = "_in_buffer"
ORIG_IDX_COL = "_orig_idx"

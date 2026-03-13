"""
viz/config.py — 可视化模块配置
================================
所有可调参数集中在此文件，修改后重新运行即可生效，无需改动其他模块。
"""

import os as _os
from .. import config as _cfg  # 主配置（坐标范围等）

# ─────────────────────────────────────────────
# 各图输出开关
# ─────────────────────────────────────────────
ENABLE_STAGE1_BEFORE: bool = True
ENABLE_STAGE1_AFTER:  bool = False   # 已停用（用 stage1_before 替代）
ENABLE_STAGE2_AFTER:  bool = False   # 已停用
ENABLE_STAGE3_AFTER:  bool = True
ENABLE_ANCHORAGE:     bool = True

# ─────────────────────────────────────────────
# 研究区域方框（默认跟随主 config，可在此处覆盖）
# ─────────────────────────────────────────────
BOX_LON_MIN: float = _cfg.LON_MIN
BOX_LON_MAX: float = _cfg.LON_MAX
BOX_LAT_MIN: float = _cfg.LAT_MIN
BOX_LAT_MAX: float = _cfg.LAT_MAX

# ─────────────────────────────────────────────
# 地图视野（自动从方框 + 边距推导）
# ─────────────────────────────────────────────
MAP_PAD: float = 0.2   # 方框四周留白（经纬度度数）

LON_MIN: float = BOX_LON_MIN - MAP_PAD
LON_MAX: float = BOX_LON_MAX + MAP_PAD
LAT_MIN: float = BOX_LAT_MIN - MAP_PAD
LAT_MAX: float = BOX_LAT_MAX + MAP_PAD
MAP_CENTER: list = [(LAT_MIN + LAT_MAX) / 2, (LON_MIN + LON_MAX) / 2]

# ─────────────────────────────────────────────
# 调色板参数（HLS 色彩空间）
# ─────────────────────────────────────────────
PALETTE_LIGHTNESS:  float = 0.48   # 亮度 [0,1]
PALETTE_SATURATION: float = 0.45   # 饱和度 [0,1]

# ─────────────────────────────────────────────
# 性能参数
# ─────────────────────────────────────────────
MAX_TRACK_POINTS: int = 3_000   # 每条航迹前端最大渲染点数（超出则均匀降采样）

# ─────────────────────────────────────────────
# 时间轴分辨率档位（前端滑块）
# 格式：(毫秒间隔, 显示标签)；0 表示全部点
# ─────────────────────────────────────────────
RESOLUTION_LEVELS: list = [
    (0,         "全部点"),
    (10_000,    "10秒"),
    (30_000,    "30秒"),
    (60_000,    "1分钟"),
    (120_000,   "2分钟"),
    (300_000,   "5分钟"),
    (600_000,   "10分钟"),
    (1_800_000, "30分钟"),
    (3_600_000, "1小时"),
]

# ─────────────────────────────────────────────
# 底图图层定义（前端 Leaflet）
# 格式：(id, 显示名, URL 模板, attribution)
# 第一条为默认图层
# ─────────────────────────────────────────────
TILE_LAYERS: list = [
    ("carto-light", "海图亮色",
     "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
     "© CartoDB © OSM"),
    ("carto-dark",  "海图暗色",
     "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
     "© CartoDB © OSM"),
    ("esri-sat",    "ESRI卫星图",
     "https://services.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
     "© Esri"),
]
DEFAULT_TILE_ID: str = "carto-light"   # 默认选中的底图 ID

# ─────────────────────────────────────────────
# 比例尺参数
# ─────────────────────────────────────────────
SCALE_TARGET_PX: int = 80         # 目标比例尺像素宽度
SCALE_COLOR:     str = "#b45309"  # 比例尺颜色（棕色）

# ─────────────────────────────────────────────
# 锚泊气泡参数
# ─────────────────────────────────────────────
BUBBLE_RADIUS_MIN: float = 6.0    # 最小气泡半径（像素）
BUBBLE_RADIUS_MAX: float = 30.0   # 最大气泡半径（像素）
# 时长分段颜色：(分钟上限, 颜色)，最后一段 threshold=None 表示无上限
BUBBLE_COLOR_BREAKS: list = [
    (120,  "#fbbf24"),   # < 2 小时
    (360,  "#f97316"),   # 2–6 小时
    (720,  "#ef4444"),   # 6–12 小时
    (None, "#7c3aed"),   # > 12 小时
]

# ─────────────────────────────────────────────
# 输出目录
# ─────────────────────────────────────────────
VIZ_DIR: str = _os.path.join(_cfg.BASE_DIR, "output", "viz")

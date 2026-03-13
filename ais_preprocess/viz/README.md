# ais_preprocess.viz — 可视化子包

AIS 轨迹数据预处理流程的可视化模块，属于 `ais_preprocess` 包的子包。

---

## 目录结构

```
ais_preprocess/viz/
├── config.py        ★ 所有可配置参数（唯一改动入口）
├── palette.py         调色板生成（HLS 色彩空间）
├── data_utils.py      数据工具（降采样 / 稀疏化 / 停靠事件检测）
├── io_utils.py        文件写出（HTML / folium）
├── js_snippets.py     可复用前端片段（比例尺 / 图层面板 / 拖动）
├── folium_utils.py    folium 静态地图辅助（可选扩展）
├── timeline.py        Canvas 高性能时间轴交互地图生成器
├── anchorage.py       锚泊专项地图生成器
├── stages.py          各阶段入口函数 + visualize_all 聚合
├── __init__.py        包入口，导出公开函数
└── __main__.py        命令行独立运行入口
```

---

## 模块职责

| 模块 | 职责 | 对外接口 |
|------|------|---------|
| **`config.py`** | 所有可调参数的唯一声明位置 | 常量（无函数）|
| `palette.py` | 生成 N 种均匀低饱和度色值 | `palette(n)` |
| `data_utils.py` | 数据降采样、时间稀疏化、停靠事件检测 | `downsample`, `resample_by_interval`, `extract_stop_events` |
| `io_utils.py` | 将 HTML 字符串或 folium 对象写出文件 | `save_html`, `save_folium` |
| `js_snippets.py` | 生成可复用的 CSS/HTML/JS 字符串片段 | `scale_css/html/js`, `tile_panel_css/html`, `tile_layer_js`, `draggable_js` |
| `folium_utils.py` | folium 静态地图辅助（可选） | `base_map`, `add_legend`, `draw_track`, `draw_stop_events` |
| `timeline.py` | Canvas 时间轴交互地图 HTML 生成器 | `build(df, path, title, mode, enable_hover)`, `render(...)` |
| `anchorage.py` | 锚泊专项交互地图 HTML 生成器 | `build(events, path, title)` |
| `stages.py` | 各处理阶段的入口函数和聚合函数 | `visualize_stage1_before`, `visualize_stage3_after`, `visualize_anchorage`, `visualize_all` |

---

## 快速使用

### 在 Python 中调用

```python
from ais_preprocess.viz import visualize_all
visualize_all()                         # 生成全部已启用的地图

# 也可单独调用
from ais_preprocess.viz import visualize_stage3_after
visualize_stage3_after("output/track3")
```

### 命令行独立运行

```bash
python -m ais_preprocess.viz              # 全部
python -m ais_preprocess.viz --stage1     # 仅 stage1_before.html
python -m ais_preprocess.viz --stage3     # 仅 stage3_after.html
python -m ais_preprocess.viz --anchorage  # 仅 anchorage.html
```

---

## 配置说明（`config.py`）

所有参数集中在 `viz/config.py`，分为以下几组：

| 配置组 | 变量示例 | 说明 |
|--------|---------|------|
| 输出开关 | `ENABLE_STAGE1_BEFORE`, `ENABLE_STAGE3_AFTER` | 控制哪些地图被生成 |
| 研究区域 | `BOX_LON_MIN/MAX`, `BOX_LAT_MIN/MAX` | 地图上的研究区域方框 |
| 地图视野 | `MAP_PAD`, `MAP_CENTER` | 视野边距和中心点 |
| 调色板 | `PALETTE_LIGHTNESS`, `PALETTE_SATURATION` | HLS 颜色参数 |
| 性能 | `MAX_TRACK_POINTS` | 每条航迹前端最大点数 |
| 时间轴分辨率 | `RESOLUTION_LEVELS` | 前端滑块的档位列表 |
| 底图图层 | `TILE_LAYERS`, `DEFAULT_TILE_ID` | Leaflet 底图定义 |
| 比例尺 | `SCALE_TARGET_PX`, `SCALE_COLOR` | n mile 比例尺外观 |
| 锚泊气泡 | `BUBBLE_RADIUS_MIN/MAX`, `BUBBLE_COLOR_BREAKS` | 气泡大小和分段颜色 |
| 输出目录 | `VIZ_DIR` | HTML 文件输出路径 |

---

## 生成的地图文件

| 文件 | 内容 | 交互特性 |
|------|------|---------|
| `stage1_before.html` | 原始 AIS 散点 + 研究区域框 | 双端时间轴、分辨率滑块、船只筛选抽屉 |
| `stage3_after.html` | 最终处理后航迹 | 同上 + hover 高亮 + 数据点开关 |
| `anchorage.html` | 锚泊事件专项图（气泡） | 侧边栏事件列表、轨迹点开关、点击跳转 |

所有地图共有特性：底图图层切换（可拖动）、n mile 比例尺（可拖动）。

---

## 依赖

```
folium        # 可选（用于 folium_utils.py）
pandas
numpy
```

核心交互地图（timeline.html / anchorage.html）使用纯 HTML + Leaflet CDN，**不依赖 folium**。

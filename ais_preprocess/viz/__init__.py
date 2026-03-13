"""
ais_preprocess.viz
==================
AIS 轨迹数据可视化子包，属于 ais_preprocess 预处理包。

模块职责
--------
  config.py        ★ 所有可配置参数（唯一改动入口）
  palette.py         调色板生成（HLS 色彩空间）
  data_utils.py      数据工具（降采样 / 稀疏化 / 停靠事件检测）
  io_utils.py        文件写出（HTML / folium）
  js_snippets.py     可复用前端 CSS/HTML/JS 片段（比例尺/图层面板/拖动）
  folium_utils.py    folium 静态地图辅助（可选扩展）
  timeline.py        Canvas 高性能时间轴交互地图 HTML 生成器
  anchorage.py       锚泊专项地图 HTML 生成器
  stages.py          各阶段入口函数 + visualize_all 聚合函数

快速使用
--------
  from ais_preprocess.viz import visualize_all
  visualize_all()

独立命令行
----------
  python -m ais_preprocess.viz              # 生成全部已启用地图
  python -m ais_preprocess.viz --stage1     # 仅 stage1_before
  python -m ais_preprocess.viz --stage3     # 仅 stage3_after
  python -m ais_preprocess.viz --anchorage  # 仅锚泊图

配置
----
  所有参数集中在 viz/config.py，修改后重新运行即可生效。
  详见 viz/README.md。
"""

from .stages import (
    visualize_stage1_before,
    visualize_stage1_after,
    visualize_stage2_after,
    visualize_stage3_after,
    visualize_anchorage,
    visualize_all,
)

__all__ = [
    "visualize_stage1_before",
    "visualize_stage1_after",
    "visualize_stage2_after",
    "visualize_stage3_after",
    "visualize_anchorage",
    "visualize_all",
]

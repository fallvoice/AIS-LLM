"""
ais_preprocess/visualize.py
============================
向后兼容代理模块（保留原接口）。

可视化功能已重构至子包 ais_preprocess.viz。
本文件直接导出子包公开函数，现有调用无需修改。

推荐新代码使用：
  from ais_preprocess.viz import visualize_all
  python -m ais_preprocess.viz [--stage1|--stage3|--anchorage]
"""

from .viz import (           # noqa: F401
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

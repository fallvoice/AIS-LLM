"""
viz/__main__.py
===============
独立运行入口：python -m ais_preprocess.viz [选项]

选项：
  （无）        生成所有已启用的可视化输出
  --stage1      仅生成 stage1_before.html
  --stage3      仅生成 stage3_after.html
  --anchorage   仅生成 anchorage.html
"""

import sys
import glob
import os

from .. import config
from .config import VIZ_DIR
from .folium_utils import HAS_FOLIUM
from .stages import (
    visualize_stage1_before,
    visualize_stage1_after,
    visualize_stage2_after,
    visualize_stage3_after,
    visualize_anchorage,
)

if not HAS_FOLIUM:
    print("❌ 请先安装 folium：pip install folium")
    sys.exit(1)

args     = sys.argv[1:]
only_s1  = "--stage1"    in args
only_s3  = "--stage3"    in args
only_anc = "--anchorage" in args
run_all  = not (only_s1 or only_s3 or only_anc)

print(f"\n可视化子包独立运行  (ais_preprocess.viz)")
print(f"项目根目录 : {config.BASE_DIR}")
print(f"输出目录   : {os.path.relpath(VIZ_DIR, config.BASE_DIR)}/")
print()

for label, d in [
    ("Stage1 tracks",        config.OUTPUT_DIR),
    ("Stage2 tracks_interp", config.INTERP_DIR),
    ("Stage3 track3",        config.TRACK3_DIR),
]:
    exists = bool(glob.glob(os.path.join(d, "*.csv")))
    mark   = "✔" if exists else "✘ 空"
    print(f"  {mark}  {label}: {os.path.relpath(d, config.BASE_DIR)}")
print()

if run_all or only_s1:
    visualize_stage1_before(config.INPUT_CSV)
    visualize_stage1_after(config.OUTPUT_DIR)
if run_all or only_s3:
    visualize_stage2_after(config.INTERP_DIR)
    visualize_stage3_after(config.TRACK3_DIR)
if run_all or only_anc:
    visualize_anchorage(config.OUTPUT_DIR)

print("\n✅ 可视化完成")

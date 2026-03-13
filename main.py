"""
main.py — 程序入口，串联四个处理阶段 + 可视化

用法：
  python main.py                  # 使用 config.py 中的默认输入文件
  python main.py input/my.csv     # 指定输入文件路径
  python main.py input/my.csv --no-viz   # 跳过可视化
"""

import sys
import os
from ais_preprocess import config
from ais_preprocess.stages    import stage1, stage2, stage3, stage4
from ais_preprocess.visualize import (
    visualize_stage1_before,
    visualize_stage1_after,
    visualize_stage2_after,
    visualize_stage3_after,
)


def main():
    args       = sys.argv[1:]
    no_viz     = "--no-viz" in args
    pos_args   = [a for a in args if not a.startswith("--")]
    input_file = pos_args[0] if pos_args else config.INPUT_CSV

    if not os.path.exists(input_file):
        print(f"❌ 找不到输入文件: {input_file}")
        sys.exit(1)

    print(f"\n项目根目录: {config.BASE_DIR}")
    print(f"输入文件:   {os.path.relpath(input_file, config.BASE_DIR)}")
    print(f"海岸线目录: {os.path.relpath(config.COASTLINE_DIR, config.BASE_DIR)}")
    print(f"可视化:     {'关闭 (--no-viz)' if no_viz else '开启'}\n")

    # ── Stage 1 ──────────────────────────────
    if not no_viz:
        visualize_stage1_before(input_file)

    track_files = stage1(input_file, config.OUTPUT_DIR)

    if not no_viz:
        visualize_stage1_after(config.OUTPUT_DIR)

    # ── Stage 2 ──────────────────────────────
    interp_files = stage2(track_files, config.INTERP_DIR)

    if not no_viz:
        visualize_stage2_after(config.INTERP_DIR)

    # ── Stage 3 ──────────────────────────────
    track3_files = stage3(interp_files, config.TRACK3_DIR)

    if not no_viz:
        visualize_stage3_after(config.TRACK3_DIR)

    # ── Stage 4 ──────────────────────────────
    stage4(track3_files, config.TRACK4_DIR)


if __name__ == "__main__":
    main()

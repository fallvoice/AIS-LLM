"""
从原始 CSV 数据计算 min-max 归一化参数, 保存为 scaler.json。

用法:
    python compute_scaler.py --raw_dir ./data/piraeus_raw/ --output scaler.json

输出示例:
    {
        "lat":    {"min": 37.800, "max": 37.980},
        "lon":    {"min": 23.550, "max": 23.720},
        "speed":  {"min": 0.0,    "max": 25.0},
        "course": {"min": 0.0,    "max": 360.0}
    }

后续在 generate / realtime 中通过 --scaler scaler.json 参数自动反归一化。
"""

import os, glob, json, argparse
import numpy as np


def read_raw_csvs(csv_dir):
    """与 run_final.py 的 read_csvs 完全一致"""
    ALIASES = {
        "lat": ["lat", "latitude"], "lon": ["lon", "longitude", "lng"],
        "speed": ["speed", "sog"], "course": ["course", "cog"],
    }
    ORDER = ["lat", "lon", "speed", "course"]
    all_rows = []
    for fp in sorted(glob.glob(os.path.join(csv_dir, "*.csv"))):
        with open(fp, encoding="utf-8-sig") as f:
            lines = f.read().strip().split("\n")
        sep = next((s for s in ["|", ",", "\t", ";"] if s in lines[0]), ",")
        header = [h.strip().lower() for h in lines[0].split(sep)]
        idx = {}
        for col, aliases in ALIASES.items():
            for a in aliases:
                if a in header:
                    idx[col] = header.index(a)
                    break
        if len(idx) < 4:
            continue
        for line in lines[1:]:
            if not line.strip():
                continue
            fields = line.split(sep)
            try:
                all_rows.append([float(fields[idx[c]].strip()) for c in ORDER])
            except (ValueError, IndexError):
                continue
    return np.array(all_rows, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description="计算 min-max 归一化参数")
    ap.add_argument("--raw_dir", required=True, help="原始 (未归一化) CSV 数据目录")
    ap.add_argument("--output", default="scaler.json", help="输出文件")
    args = ap.parse_args()

    data = read_raw_csvs(args.raw_dir)
    print(f"读取 {len(data)} 行数据")

    cols = ["lat", "lon", "speed", "course"]
    scaler = {}
    for i, col in enumerate(cols):
        col_min = float(data[:, i].min())
        col_max = float(data[:, i].max())
        scaler[col] = {"min": col_min, "max": col_max}
        print(f"  {col:8s}: min={col_min:.6f}, max={col_max:.6f}, range={col_max-col_min:.6f}")

    with open(args.output, "w") as f:
        json.dump(scaler, f, indent=2)
    print(f"\n保存至: {args.output}")


if __name__ == "__main__":
    main()

"""
AIS 数据加载工具
================
统一的数据读取、切窗口、缓存管理工具。

所有 run_*.py 脚本共用此模块, 不再各自维护副本。

API:
    read_csvs(csv_dir)            → list[np.ndarray]
    train_val_split(trajs)        → train_trajs, val_trajs
    SlideWindowDataset            → (x, y) 或 (x, y, idx)
    CachedDataset                 → (x, y, h_llm)
    precompute_cache(...)         → shape
    load_cache(cache_path, meta)  → np.memmap
"""

import os
import sys
import glob
import json
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# ──────────────────────────────────────────────────────────────
# CSV 读取
# ──────────────────────────────────────────────────────────────

_ALIASES = {
    "lat":    ["lat", "latitude"],
    "lon":    ["lon", "longitude", "lng"],
    "speed":  ["speed", "sog"],
    "course": ["course", "cog"],
}
_COL_ORDER = ["lat", "lon", "speed", "course"]


def read_csvs(csv_dir: str) -> List[np.ndarray]:
    """读取目录下所有 CSV, 返回 list[np.ndarray], 每条 shape (T, 4)。

    支持 | , \\t ; 分隔符, 自动检测。
    列名大小写不敏感, 支持别名 (sog→speed, cog→course 等)。
    """
    result = []
    for fp in sorted(glob.glob(os.path.join(csv_dir, "*.csv"))):
        with open(fp, encoding="utf-8-sig") as fh:
            lines = fh.read().strip().split("\n")
        if len(lines) < 2:
            continue
        sep = next((s for s in ["|", ",", "\t", ";"] if s in lines[0]), ",")
        header = [h.strip().lower() for h in lines[0].split(sep)]

        col_idx = {}
        for col, aliases in _ALIASES.items():
            for alias in aliases:
                if alias in header:
                    col_idx[col] = header.index(alias)
                    break

        if len(col_idx) < 4:
            continue

        rows = []
        for line in lines[1:]:
            if not line.strip():
                continue
            fields = line.split(sep)
            try:
                rows.append([float(fields[col_idx[c]].strip()) for c in _COL_ORDER])
            except (ValueError, IndexError):
                continue

        if rows:
            result.append(np.array(rows, dtype=np.float32))

    return result


def train_val_split(
    trajs: List[np.ndarray],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """按轨迹粒度随机分割训练/验证集, 保证可复现。"""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(trajs))
    n_train = int(len(trajs) * train_ratio)
    return [trajs[i] for i in idx[:n_train]], [trajs[i] for i in idx[n_train:]]


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────

class SlideWindowDataset(Dataset):
    """滑窗切分数据集。

    Args:
        trajs:        list[np.ndarray], 每条 shape (T, 4)
        seq_len:      输入窗口长度
        pred_len:     预测长度
        stride:       滑窗步长
        return_index: 若为 True, __getitem__ 返回 (x, y, sample_idx)
                      用于 Decoder 训练时通过索引查找 H_llm 缓存
    """

    def __init__(
        self,
        trajs: List[np.ndarray],
        seq_len: int = 18,
        pred_len: int = 24,
        stride: int = 1,
        return_index: bool = False,
    ):
        window = seq_len + pred_len
        inp, tgt = [], []
        for t in trajs:
            for i in range(0, len(t) - window + 1, stride):
                inp.append(t[i : i + seq_len])
                tgt.append(t[i + seq_len : i + window])

        if len(inp) == 0:
            raise ValueError(
                f"无法切出任何窗口: 需要至少 {window} 个点的轨迹 "
                f"(seq_len={seq_len} + pred_len={pred_len}), "
                f"但 {len(trajs)} 条轨迹中没有一条够长"
            )

        self.inputs = torch.from_numpy(np.stack(inp)).float()
        self.targets = torch.from_numpy(np.stack(tgt)).float()
        self.return_index = return_index

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int):
        if self.return_index:
            return self.inputs[idx], self.targets[idx], idx
        return self.inputs[idx], self.targets[idx]


class CachedDataset(Dataset):
    """带 H_llm 磁盘缓存的数据集。

    H_llm 以 float16 memmap 存储, 按需读取, 不占主存。
    每个 worker 进程首次访问时独立打开 memmap 句柄, 兼容 Windows 多进程。

    __getitem__ 返回: (x, y, h_llm_float32)
    """

    def __init__(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        cache_path: str,
        meta_path: str,
    ):
        self.inputs = inputs
        self.targets = targets
        self.cache_path = cache_path

        with open(meta_path) as f:
            self.shape = tuple(json.load(f)["shape"])

        self._mmap = None  # 延迟打开: 每个进程自己打开一个句柄

        if self.shape[0] != len(inputs):
            raise ValueError(
                f"缓存样本数 ({self.shape[0]}) != 数据集样本数 ({len(inputs)}). "
                f"数据可能已更改, 请重建缓存: python run_final.py clean --csv_dir <dir>"
            )

    def _get_mmap(self) -> np.memmap:
        if self._mmap is None:
            self._mmap = np.memmap(
                self.cache_path, dtype=np.float16, mode="r", shape=self.shape
            )
        return self._mmap

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int):
        h = torch.from_numpy(self._get_mmap()[idx].astype(np.float32))
        return self.inputs[idx], self.targets[idx], h


# ──────────────────────────────────────────────────────────────
# LLM 嵌入预缓存
# ──────────────────────────────────────────────────────────────

def precompute_cache(
    inputs,
    prompt_encoder,
    prompt_builder,
    cache_path: str,
    meta_path: str,
    batch_size: int = 8,
    device: str = "cuda",
    fixed_L: Optional[int] = None,
) -> list:
    """用冻结 LLM 前向推理, 将 H_llm 缓存到磁盘 (float16 memmap)。

    Args:
        inputs:         (N, seq_len, 4) tensor
        prompt_encoder: PromptEncoder 实例 (LLM 已加载)
        prompt_builder: PromptBuilder 实例
        cache_path:     .npy 缓存文件路径
        meta_path:      .meta.json 元信息文件路径
        batch_size:     每批推理样本数
        device:         推理设备
        fixed_L:        指定 token 长度 (val 复用 train 的 L 时传入)

    Returns:
        shape: [N, L, D]
    """
    if os.path.exists(cache_path) and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"    缓存已存在: {os.path.basename(cache_path)} {meta['shape']}")
        return meta["shape"]

    N = len(inputs)
    D = prompt_encoder.d_llm

    if fixed_L is not None:
        L = fixed_L
    else:
        # 取分布代表性的 5 个样本确定最大 token 长度
        probe_indices = list(
            set(min(i, N - 1) for i in [0, N // 4, N // 2, 3 * N // 4, N - 1])
        )
        max_L = 0
        for si in probe_indices:
            tok = prompt_encoder.tokenize(prompt_builder.build(inputs[si : si + 1]))
            max_L = max(max_L, tok["input_ids"].shape[1])
        L = max_L

    # 容量保护: 超过 30 GB 时截断 token 长度
    gb = N * L * D * 2 / 1e9
    if gb > 30:
        L = max(1, int(30e9 / (N * D * 2)))
        gb = N * L * D * 2 / 1e9
        print(f"    ⚠ 缓存截断至 L={L} ({gb:.1f}GB)")

    shape = [N, L, D]
    print(f"    {N} 样本, L={L}, d_llm={D}, 预计 {gb:.2f} GB")

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    fp = np.memmap(cache_path, dtype=np.float16, mode="w+", shape=tuple(shape))

    t0 = time.time()
    prompt_encoder.eval()
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            h = prompt_encoder.encode(prompt_builder.build(inputs[i:j]))
            B, Lh, _ = h.shape
            if Lh < L:
                h = torch.cat([h, torch.zeros(B, L - Lh, D, device=h.device)], dim=1)
            elif Lh > L:
                h = h[:, :L, :]
            fp[i:j] = h.cpu().half().numpy()

            if (i // batch_size) % 200 == 0:
                pct = j / N
                eta = (time.time() - t0) / max(pct, 1e-6) * (1 - pct)
                sys.stdout.write(f"\r    [{j}/{N}] {pct*100:.0f}%  ETA {int(eta)}s  ")
                sys.stdout.flush()

    fp.flush()
    with open(meta_path, "w") as f:
        json.dump({"shape": shape, "dtype": "float16"}, f)
    print(f"\r    完成: {time.time()-t0:.0f}s, {gb:.2f} GB                   ")
    return shape


def load_cache(cache_path: str, meta_path: str) -> np.memmap:
    """以 memmap 模式加载缓存 (不占内存, 按需读取)。"""
    with open(meta_path) as f:
        shape = json.load(f)["shape"]
    return np.memmap(cache_path, dtype=np.float16, mode="r", shape=tuple(shape))

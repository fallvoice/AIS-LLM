"""
AIS-LLM 评估脚本
=================

优先使用已有的 .cache/ 中的 H_llm 缓存, 不加载 LLM。
只有在缓存不存在或使用异常注入 (数据被修改) 时才加载 LLM。

用法:
    # 基础评估 (使用缓存, 不加载 LLM)
    python scripts/evaluate.py --csv_dir ./data/piraeus/ --checkpoint best_model.pt

    # 异常检测评估 (注入异常后数据变化, 必须在线推理)
    python scripts/evaluate.py --csv_dir ./data/piraeus/ --llm Qwen/Qwen2-1.5B \\
        --checkpoint best_model.pt --anomaly
"""

import os
import sys
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import configs.defaults as cfg
from dataset import read_csvs, train_val_split, SlideWindowDataset, CachedDataset
from models import AISEncoder
from evaluation import Evaluator
from labels.anomaly_labels import AnomalyInjector


def cmd_evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ═══════════════════════════════════════════
    # 1. 数据 (与训练完全相同的 split)
    # ═══════════════════════════════════════════
    trajs_raw = read_csvs(args.csv_dir)
    print(f"航迹: {len(trajs_raw)} 条")

    _, val_trajs = train_val_split(trajs_raw)

    # 异常注入 (可选)
    anom_traj_labels = None
    need_llm_online = False

    if args.anomaly:
        print(
            f"\n  注入异常: type={args.anomaly_type}, d={args.anom_d}, "
            f"r={args.anom_r}, rho={args.anom_rho}"
        )
        injector = AnomalyInjector(grid_size=args.grid_size, seed=42)
        if args.anomaly_type == "mixed":
            val_trajs, anom_traj_labels, _ = injector.inject_mixed(
                val_trajs, r=args.anom_r, rho=args.anom_rho, d=args.anom_d
            )
        else:
            val_trajs, anom_traj_labels = injector.inject(
                val_trajs, anomaly_type=args.anomaly_type,
                d=args.anom_d, r=args.anom_r, rho=args.anom_rho,
            )
        print(f"  异常轨迹: {int(anom_traj_labels.sum())}/{len(anom_traj_labels)}")
        need_llm_online = True

    # 切窗口 (手动, 需要追踪轨迹索引用于展开异常标签)
    window = args.seq_len + args.pred_len
    val_inputs, val_targets, val_traj_idx = [], [], []
    for ti, t in enumerate(val_trajs):
        for i in range(0, len(t) - window + 1):
            val_inputs.append(t[i : i + args.seq_len])
            val_targets.append(t[i + args.seq_len : i + window])
            val_traj_idx.append(ti)

    if len(val_inputs) == 0:
        print("  错误: 没有足够长的轨迹")
        return

    val_inputs  = torch.from_numpy(np.stack(val_inputs)).float()
    val_targets = torch.from_numpy(np.stack(val_targets)).float()
    val_traj_idx = np.array(val_traj_idx)

    # 展开异常标签到窗口级别
    anom_labels = None
    if anom_traj_labels is not None:
        anom_labels = torch.from_numpy(anom_traj_labels[val_traj_idx]).long()
        print(f"  窗口级异常标签: {int(anom_labels.sum())}/{len(anom_labels)}")

    print(f"  验证窗口: {len(val_inputs)}")

    # ═══════════════════════════════════════════
    # 2. H_llm 来源: 缓存 or LLM 在线
    # ═══════════════════════════════════════════
    cache_dir = os.path.join(args.csv_dir, ".cache")
    vc = os.path.join(cache_dir, "val.npy")
    vm = os.path.join(cache_dir, "val.meta.json")

    use_cache = os.path.exists(vc) and os.path.exists(vm) and not need_llm_online
    d_llm = None

    if use_cache:
        with open(vm) as f:
            cache_shape = json.load(f)["shape"]
        if cache_shape[0] != len(val_inputs):
            print(
                f"  ⚠ 缓存样本数 ({cache_shape[0]}) != 验证集 ({len(val_inputs)}), 改用 LLM 在线"
            )
            use_cache = False
        else:
            d_llm = cache_shape[2]
            print(f"  使用缓存: {vc}, shape={cache_shape} (不加载 LLM)")

    pe = pb = None
    if not use_cache:
        if not args.llm:
            print("  错误: 无缓存可用, 需要指定 --llm 路径")
            return
        from models.prompt_encoder import PromptBuilder, PromptEncoder
        pb = PromptBuilder(interval=args.interval, max_points=args.seq_len)
        pe = PromptEncoder(
            model_name=args.llm, max_seq_len=args.max_prompt_len,
            use_reprogramming=False, device=device,
        )
        pe.load_model()
        d_llm = pe.d_llm

    # ═══════════════════════════════════════════
    # 3. 加载模型
    # ═══════════════════════════════════════════
    tasks = ["trajectory"]
    if args.anomaly:
        tasks.append("anomaly")

    model = AISEncoder(
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        d_llm=d_llm,
        tasks=tasks,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    print(f"  模型: epoch {ckpt['epoch']}, val_loss {ckpt['val_loss']:.4f}")

    # ═══════════════════════════════════════════
    # 4. 推理
    # ═══════════════════════════════════════════
    val_mmap = None
    if use_cache:
        val_mmap = np.memmap(vc, dtype=np.float16, mode="r", shape=tuple(cache_shape))

    all_pred_raw  = []
    all_pred_norm = []
    all_tgt_norm  = []
    all_anom_logits = []

    with torch.no_grad():
        for i in range(0, len(val_inputs), args.batch):
            j = min(i + args.batch, len(val_inputs))
            x = val_inputs[i:j].to(device)
            y = val_targets[i:j].to(device)

            # H_llm: 缓存 or LLM 在线
            if use_cache:
                h_llm = torch.from_numpy(
                    val_mmap[i:j].astype(np.float32)
                ).to(device)
            else:
                h_llm = pe.encode(pb.build(x))

            out = model(x, h_llm)

            # 归一化空间预测 (反归一化前的 traj_head 输出)
            # model.forward 已对 trajectory 做了 denormalize, 需要重新在归一化空间评估
            # 因此重新跑 head 取归一化输出
            h_aligned = out["h_aligned"]
            traj_norm = model.traj_head(h_aligned)   # (B, pred_len, N), 归一化空间
            traj_raw  = out["trajectory"]             # (B, pred_len, N), 物理空间

            # 目标序列归一化 — 使用 normalize_target() 而非直接访问 RevIN 私有属性
            y_norm = model.normalize_target(y)

            all_pred_norm.append(traj_norm.cpu())
            all_pred_raw.append(traj_raw.cpu())
            all_tgt_norm.append(y_norm.cpu())

            if "anomaly" in tasks:
                all_anom_logits.append(out["anomaly"].cpu())

    # ═══════════════════════════════════════════
    # 5. 计算指标
    # ═══════════════════════════════════════════
    pred_raw  = torch.cat(all_pred_raw)
    pred_norm = torch.cat(all_pred_norm)
    tgt_norm  = torch.cat(all_tgt_norm)

    evaluator = Evaluator()

    mse_norm = float(torch.mean((pred_norm - tgt_norm) ** 2))
    mae_norm = float(torch.mean(torch.abs(pred_norm - tgt_norm)))

    traj_phys = evaluator.evaluate_trajectory(pred_raw, val_targets)

    traj_metrics = {
        "MSE":    mse_norm,
        "MAE":    mae_norm,
        "ADE_nm": traj_phys["ADE_nm"],
        "FDE_nm": traj_phys["FDE_nm"],
        "ADE_m":  traj_phys["ADE_m"],
        "FDE_m":  traj_phys["FDE_m"],
    }

    anom_metrics = None
    if args.anomaly and all_anom_logits and anom_labels is not None:
        anom_metrics = evaluator.evaluate_anomaly(
            torch.cat(all_anom_logits), anom_labels
        )

    # ═══════════════════════════════════════════
    # 6. 输出
    # ═══════════════════════════════════════════
    evaluator.print_report(traj_metrics, anom_metrics, None)

    torch.save(
        {
            "trajectory":       traj_metrics,
            "predictions_raw":  pred_raw,
            "targets_raw":      val_targets,
            **({"anomaly": anom_metrics} if anom_metrics else {}),
        },
        "eval_results.pt",
    )
    print(f"\n  详细结果: eval_results.pt")


def main():
    ap = argparse.ArgumentParser(description="AIS-LLM 评估")
    ap.add_argument("--csv_dir",        required=True)
    ap.add_argument("--llm",            default="",   help="有缓存时不需要")
    ap.add_argument("--checkpoint",     required=True)
    ap.add_argument("--seq_len",        type=int,   default=cfg.SEQ_LEN)
    ap.add_argument("--pred_len",       type=int,   default=cfg.PRED_LEN)
    ap.add_argument("--batch",          type=int,   default=cfg.EVAL_BATCH)
    ap.add_argument("--max_prompt_len", type=int,   default=cfg.MAX_PROMPT_LEN)
    ap.add_argument("--interval",       default=cfg.INTERVAL)

    ap.add_argument("--anomaly",      action="store_true")
    ap.add_argument("--anomaly_type", default=cfg.ANOM_TYPE,
                    choices=["shift", "heading", "speed", "mixed"])
    ap.add_argument("--anom_d",   type=int,   default=cfg.ANOM_D)
    ap.add_argument("--anom_r",   type=float, default=cfg.ANOM_R)
    ap.add_argument("--anom_rho", type=float, default=cfg.ANOM_RHO)
    ap.add_argument("--grid_size",type=float, default=cfg.GRID_SIZE)

    args = ap.parse_args()
    cmd_evaluate(args)


if __name__ == "__main__":
    main()

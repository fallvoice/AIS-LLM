"""
AIS-LLM 训练入口
================

两阶段训练流水线:

  Stage 1 (预缓存)
    冻结 LLM 对全量训练/验证数据推理一次, 将 H_llm 写入磁盘 (float16 memmap)。
    耗时约 30 分钟, 只需跑一次。LLM 在此之后不再需要在线。

  Stage 2 (主训练)
    从磁盘读取缓存的 H_llm, 训练 AISEncoder (TS Encoder + SemanticAdapter +
    CrossModalAlignment + TaskHeads)。无 LLM 显存占用, 可开大 batch。
    耗时约 3 小时 (100 epochs, RTX 3070)。

用法:
    # 完整训练 (Stage 1 + 2, 推荐)
    python scripts/train.py train --csv_dir ./data/piraeus/

    # 从断点恢复
    python scripts/train.py train --csv_dir ./data/piraeus/ --resume best_model.pt

    # 清除 LLM 嵌入缓存 (更换 LLM 或数据后)
    python scripts/train.py clean --csv_dir ./data/piraeus/
"""

import os
import sys
import argparse
import gc
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import configs.defaults as cfg
from dataset import read_csvs, train_val_split, SlideWindowDataset, CachedDataset, precompute_cache
from models import AISEncoder
from models.prompt_encoder import PromptBuilder, PromptEncoder


# ══════════════════════════════════════════════════════════════
# 训练循环
# ══════════════════════════════════════════════════════════════

def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer,
    scheduler,
    epochs: int,
    patience: int,
    grad_accum: int,
    device: str,
    save_path: str,
    use_amp: bool = True,
    start_epoch: int = 1,
    best_val: float = float("inf"),
) -> float:
    """Stage 2 训练循环。支持 AMP、梯度累积、早停、断点续训。

    DataLoader 必须返回 (x, y, h_llm) 三元组 (CachedDataset 格式)。
    """
    amp_scaler = torch.amp.GradScaler("cuda") if use_amp and device == "cuda" else None
    pat_cnt = 0
    n_batches = len(train_loader)

    for epoch in range(start_epoch, epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        t0 = time.time()

        for i, (x, y, h_llm) in enumerate(train_loader):
            x, y, h_llm = (
                x.to(device, non_blocking=True),
                y.to(device, non_blocking=True),
                h_llm.to(device, non_blocking=True),
            )

            if amp_scaler:
                with torch.amp.autocast("cuda"):
                    out = model(x, h_llm)
                    losses = model.compute_loss(out, {"trajectory": y})
                amp_scaler.scale(losses["total"] / grad_accum).backward()
                if (i + 1) % grad_accum == 0:
                    amp_scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                    optimizer.zero_grad()
            else:
                out = model(x, h_llm)
                losses = model.compute_loss(out, {"trajectory": y})
                (losses["total"] / grad_accum).backward()
                if (i + 1) % grad_accum == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

            train_loss += losses["total"].item()

            if (i + 1) % max(n_batches // 10, 1) == 0 or i == n_batches - 1:
                pct = (i + 1) / n_batches
                bar = "█" * int(20 * pct) + "░" * (20 - int(20 * pct))
                ela = time.time() - t0
                eta = ela / max(pct, 1e-6) * (1 - pct)
                sys.stdout.write(
                    f"\r  E{epoch:03d} [{bar}] {pct*100:5.1f}%  "
                    f"loss={train_loss/(i+1):.4f}  ETA {int(eta)}s   "
                )
                sys.stdout.flush()

        # 末尾 batch 梯度刷新 (n_batches 不整除 grad_accum 时)
        if n_batches % grad_accum != 0:
            if amp_scaler:
                amp_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                amp_scaler.step(optimizer)
                amp_scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()

        scheduler.step(epoch)
        train_loss /= max(n_batches, 1)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, h_llm in val_loader:
                x, y, h_llm = (
                    x.to(device, non_blocking=True),
                    y.to(device, non_blocking=True),
                    h_llm.to(device, non_blocking=True),
                )
                if amp_scaler:
                    with torch.amp.autocast("cuda"):
                        out = model(x, h_llm)
                        losses = model.compute_loss(out, {"trajectory": y})
                else:
                    out = model(x, h_llm)
                    losses = model.compute_loss(out, {"trajectory": y})
                val_loss += losses["total"].item()
        val_loss /= max(len(val_loader), 1)

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        improved = val_loss < best_val
        star = " ★" if improved else ""
        remain_h = elapsed * (epochs - epoch) / 3600
        sys.stdout.write(
            f"\r  E{epoch:03d} │ train {train_loss:.4f} │ val {val_loss:.4f}{star} "
            f"│ lr {lr:.1e} │ {elapsed:.1f}s │ ~{remain_h:.2f}h left\n"
        )

        if improved:
            best_val = val_loss
            pat_cnt = 0
            ckpt = {
                "model":     model.state_dict(),
                "epoch":     epoch,
                "val_loss":  val_loss,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            if amp_scaler is not None:
                ckpt["amp_scaler"] = amp_scaler.state_dict()
            torch.save(ckpt, save_path)
        else:
            pat_cnt += 1
            if pat_cnt >= patience:
                print(f"\n  早停: {patience} 轮无改善")
                break

    print(f"\n  best val_loss = {best_val:.4f}, 保存至 {save_path}")
    return best_val


# ══════════════════════════════════════════════════════════════
# Stage 1 + 2: 预缓存 + 主训练
# ══════════════════════════════════════════════════════════════

def cmd_train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── 数据 ──
    trajs = read_csvs(args.csv_dir)
    print(f"航迹: {len(trajs)} 条")
    train_trajs, val_trajs = train_val_split(trajs)
    train_ds = SlideWindowDataset(train_trajs, args.seq_len, args.pred_len)
    val_ds   = SlideWindowDataset(val_trajs,   args.seq_len, args.pred_len)
    print(f"样本: train {len(train_ds)}, val {len(val_ds)}")

    # ── Stage 1: 预缓存 ──
    print(f"\n{'═'*55}")
    print("  Stage 1: 预缓存 LLM 嵌入")
    print(f"{'═'*55}")

    cache_dir = os.path.join(args.csv_dir, ".cache")
    os.makedirs(cache_dir, exist_ok=True)

    pb = PromptBuilder(interval=args.interval, max_points=args.seq_len)
    pe = PromptEncoder(
        model_name=args.llm,
        max_seq_len=args.max_prompt_len,
        use_reprogramming=False,
        device=device,
    )
    pe.load_model()

    tc = os.path.join(cache_dir, "train.npy")
    tm = os.path.join(cache_dir, "train.meta.json")
    vc = os.path.join(cache_dir, "val.npy")
    vm = os.path.join(cache_dir, "val.meta.json")

    train_shape = precompute_cache(train_ds.inputs, pe, pb, tc, tm, args.cache_batch, device)
    fixed_L = train_shape[1]
    precompute_cache(val_ds.inputs, pe, pb, vc, vm, args.cache_batch, device, fixed_L=fixed_L)

    d_llm = pe.d_llm
    del pe
    torch.cuda.empty_cache()
    gc.collect()
    print("  LLM 已释放")

    # ── Stage 2: 主训练 ──
    print(f"\n{'═'*55}")
    print("  Stage 2: 主训练 (SemanticAdapter)")
    print(f"{'═'*55}")

    with open(tm) as f:
        d_llm = json.load(f)["shape"][2]
    print(f"  缓存 d_llm={d_llm} (memmap, 不占内存)")

    tasks = [t.strip() for t in args.tasks.split(",")]
    nw = 0 if sys.platform == "win32" else min(4, os.cpu_count() or 1)

    train_ld = DataLoader(
        CachedDataset(train_ds.inputs, train_ds.targets, tc, tm),
        batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=nw, pin_memory=(device == "cuda"),
    )
    val_ld = DataLoader(
        CachedDataset(val_ds.inputs, val_ds.targets, vc, vm),
        batch_size=args.batch * 4, shuffle=False,
        num_workers=nw, pin_memory=(device == "cuda"),
    )

    model = AISEncoder(
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        d_llm=d_llm,
        tasks=tasks,
    ).to(device)
    model.print_summary()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, eta_min=1e-6
    )

    # 断点续训
    start_epoch = 1
    best_val = float("inf")
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val    = ckpt.get("val_loss", float("inf"))
        print(
            f"  从 {args.resume} 恢复: epoch {ckpt.get('epoch')}, "
            f"val_loss {best_val:.4f}, 从 epoch {start_epoch} 继续"
        )

    print(
        f"\n  epochs={args.epochs}, batch={args.batch}, "
        f"grad_accum={args.grad_accum}, device={device}"
    )
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    train_loop(
        model, train_ld, val_ld, optimizer, scheduler,
        args.epochs, args.patience, args.grad_accum, device,
        cfg.ENCODER_CKPT, use_amp=args.amp,
        start_epoch=start_epoch, best_val=best_val,
    )

    print(f"\n{'═'*55}")
    print("  训练完成")
    print(f"  输出: {cfg.ENCODER_CKPT}")
    print("  下一步 (可选): python scripts/decode.py train_decoder ...")
    print(f"{'═'*55}")


# ══════════════════════════════════════════════════════════════
# 清除缓存
# ══════════════════════════════════════════════════════════════

def cmd_clean(args):
    cache_dir = os.path.join(args.csv_dir, ".cache")
    if os.path.exists(cache_dir):
        import shutil
        shutil.rmtree(cache_dir)
        print(f"已删除: {cache_dir}")
    else:
        print("无缓存")


# ══════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="AIS-LLM 训练 (Stage 1 + 2)")
    sub = ap.add_subparsers(dest="cmd")

    # train
    p_train = sub.add_parser("train", help="Stage 1 (预缓存) + Stage 2 (主训练)")
    p_train.add_argument("--csv_dir",        required=True)
    p_train.add_argument("--llm",            default=cfg.DEFAULT_LLM)
    p_train.add_argument("--seq_len",        type=int,   default=cfg.SEQ_LEN)
    p_train.add_argument("--pred_len",       type=int,   default=cfg.PRED_LEN)
    p_train.add_argument("--batch",          type=int,   default=cfg.BATCH_SIZE)
    p_train.add_argument("--cache_batch",    type=int,   default=cfg.CACHE_BATCH)
    p_train.add_argument("--epochs",         type=int,   default=cfg.EPOCHS)
    p_train.add_argument("--patience",       type=int,   default=cfg.PATIENCE)
    p_train.add_argument("--lr",             type=float, default=cfg.LR)
    p_train.add_argument("--grad_accum",     type=int,   default=cfg.GRAD_ACCUM)
    p_train.add_argument("--max_prompt_len", type=int,   default=cfg.MAX_PROMPT_LEN)
    p_train.add_argument("--interval",       default=cfg.INTERVAL)
    p_train.add_argument("--tasks",          default=cfg.TASKS)
    p_train.add_argument("--amp",            action="store_true", default=True)
    p_train.add_argument("--no-amp",         dest="amp", action="store_false")
    p_train.add_argument("--resume",         default="", help="从 checkpoint 恢复, 如 best_model.pt")

    # clean
    p_clean = sub.add_parser("clean", help="清除 LLM 嵌入缓存")
    p_clean.add_argument("--csv_dir", required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "clean":
        cmd_clean(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

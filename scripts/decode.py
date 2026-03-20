"""
Decoder 训练与推理脚本
=======================

前置条件: Encoder 已训练完成 (best_model.pt 存在)

用法:
    # 训练 Decoder
    python scripts/decode.py train_decoder \\
        --csv_dir ./data/piraeus/ \\
        --llm Qwen/Qwen2-1.5B \\
        --encoder_ckpt best_model.pt \\
        --epochs 10

    # 生成海事简报
    python scripts/decode.py generate \\
        --csv_dir ./data/piraeus/ \\
        --llm Qwen/Qwen2-1.5B \\
        --encoder_ckpt best_model.pt \\
        --decoder_ckpt decoder_adapter/
"""

import os
import sys
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import configs.defaults as cfg
from dataset import read_csvs, train_val_split, SlideWindowDataset
from models import AISEncoder
from models.prompt_encoder import PromptBuilder, PromptEncoder
from models.decoder import ExplanationGenerator, BriefingPromptBuilder, LLMDecoder


# ══════════════════════════════════════════════════════════════
# 加载训练好的 Encoder (冻结, 只推理)
# ══════════════════════════════════════════════════════════════

def load_encoder(ckpt_path: str, seq_len: int, pred_len: int, d_llm: int, device: str) -> AISEncoder:
    """加载 Stage 2 训练好的 Encoder, 设为 eval 并冻结所有参数。"""
    model = AISEncoder(
        seq_len=seq_len, pred_len=pred_len,
        d_llm=d_llm, tasks=["trajectory"],
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"  Encoder 加载完成: epoch {ckpt['epoch']}, val_loss {ckpt['val_loss']:.4f}")
    return model


# ══════════════════════════════════════════════════════════════
# 训练 Decoder
# ══════════════════════════════════════════════════════════════

def cmd_train_decoder(args):
    """
    Decoder 训练流程 (每 batch):
      1. Encoder 推理 (冻结) → traj_pred
      2. ExplanationGenerator 生成规则标签
      3. BriefingPromptBuilder 构造 prompt
      4. LLMDecoder.compute_loss → L_exp
      5. 反向传播, 只更新 LoRA 参数
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Scaler (可选) ──
    scaler = None
    if args.scaler and os.path.exists(args.scaler):
        from models.decoder import AISMinMaxScaler
        scaler = AISMinMaxScaler(args.scaler)
        print(f"  Scaler 加载: {scaler}")

    # ── 数据 ──
    trajs = read_csvs(args.csv_dir)
    train_trajs, val_trajs = train_val_split(trajs)

    # return_index=True: DataLoader 返回 (x, y, sample_idx), 用于缓存查找
    train_ds = SlideWindowDataset(train_trajs, args.seq_len, args.pred_len, return_index=True)
    val_ds   = SlideWindowDataset(val_trajs,   args.seq_len, args.pred_len, return_index=True)

    # Decoder 训练样本上限 (规则文本模式有限, 2000 足够)
    if args.max_samples > 0 and len(train_ds) > args.max_samples:
        perm = np.random.RandomState(0).permutation(len(train_ds))[: args.max_samples]
        train_ds = torch.utils.data.Subset(train_ds, perm)
    val_cap = max(args.max_samples // 4, 200)
    if args.max_samples > 0 and len(val_ds) > val_cap:
        perm_v = np.random.RandomState(1).permutation(len(val_ds))[:val_cap]
        val_ds = torch.utils.data.Subset(val_ds, perm_v)

    print(f"样本: train {len(train_ds)}, val {len(val_ds)}")

    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)
    val_ld   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False)

    # ── H_llm: 缓存 or LLM 在线 ──
    cache_dir = os.path.join(args.csv_dir, ".cache")
    tc, tm = os.path.join(cache_dir, "train.npy"), os.path.join(cache_dir, "train.meta.json")
    vc, vm = os.path.join(cache_dir, "val.npy"),   os.path.join(cache_dir, "val.meta.json")

    use_cache = all(os.path.exists(p) for p in [tc, tm, vc, vm])

    prompt_encoder = prompt_builder = None
    train_mmap = val_mmap = None

    if use_cache:
        with open(tm) as f: train_shape = json.load(f)["shape"]
        with open(vm) as f: val_shape   = json.load(f)["shape"]
        d_llm = train_shape[2]
        train_mmap = np.memmap(tc, dtype=np.float16, mode="r", shape=tuple(train_shape))
        val_mmap   = np.memmap(vc, dtype=np.float16, mode="r", shape=tuple(val_shape))
        print("  Encoder 使用缓存 (不加载 Prompt LLM)")
    else:
        prompt_builder = PromptBuilder(interval=args.interval, max_points=args.seq_len)
        prompt_encoder = PromptEncoder(
            model_name=args.llm, max_seq_len=args.max_prompt_len,
            use_reprogramming=False, device=device,
        )
        prompt_encoder.load_model()
        d_llm = prompt_encoder.d_llm

    # ── 加载 Encoder ──
    encoder = load_encoder(args.encoder_ckpt, args.seq_len, args.pred_len, d_llm, device)

    # ── 初始化 Decoder ──
    decoder = LLMDecoder(
        model_name=args.llm,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        max_seq_len=args.max_prompt_len,
        device=device,
    )
    decoder.load_model()

    exp_gen    = ExplanationGenerator()
    prompt_gen = BriefingPromptBuilder()

    # ── Encoder 推理辅助 ──
    def encoder_forward(x_batch, indices, split_mmap):
        if split_mmap is not None:
            h_llm = torch.from_numpy(
                split_mmap[indices.cpu().numpy()].astype(np.float32)
            ).to(device)
        else:
            h_llm = prompt_encoder.encode(prompt_builder.build(x_batch))
        out = encoder(x_batch, h_llm)
        return out["trajectory"]

    # ── 优化器 (只优化 LoRA) ──
    lora_params = [p for p in decoder.llm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, eta_min=1e-7
    )

    n_batches = len(train_ld)
    print(f"\n{'═'*55}")
    print(f"  Decoder 训练")
    print(f"  epochs={args.epochs}, batch={args.batch}, lr={args.lr}")
    print(f"  LoRA rank={args.lora_rank}, alpha={args.lora_alpha}")
    print(f"  Encoder H_llm: {'缓存' if use_cache else 'LLM 在线'}")
    print(f"{'═'*55}\n")

    best_val  = float("inf")
    pat_cnt   = 0

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        decoder.llm.train()
        train_loss = 0.0
        t0 = time.time()

        for i, (x, y, indices) in enumerate(train_ld):
            x = x.to(device)
            with torch.no_grad():
                traj_pred = encoder_forward(x, indices, train_mmap)

            x_real    = scaler.inverse(x)         if scaler else x
            traj_real = scaler.inverse(traj_pred) if scaler else traj_pred

            explanations    = exp_gen.generate(traj_pred=traj_real, input_data=x_real)
            briefing_prompts = prompt_gen.build(traj_pred=traj_real, input_data=x_real)
            loss = decoder.compute_loss(briefing_prompts, explanations)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(lora_params, 1.0)
            optimizer.step()

            train_loss += loss.item()

            if (i + 1) % 10 == 0 or i == n_batches - 1:
                pct = (i + 1) / n_batches
                bar = "█" * int(20 * pct) + "░" * (20 - int(20 * pct))
                ela = time.time() - t0
                eta = ela / max(pct, 1e-6) * (1 - pct)
                sys.stdout.write(
                    f"\r  E{epoch:03d} [{bar}] {pct*100:5.1f}%  "
                    f"loss={train_loss/(i+1):.4f}  {ela:.0f}s/{int(eta)}s   "
                )
                sys.stdout.flush()

        scheduler.step(epoch)
        train_loss /= max(n_batches, 1)

        # ── Validate ──
        decoder.llm.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, indices in val_ld:
                x = x.to(device)
                traj_pred = encoder_forward(x, indices, val_mmap)

                x_real    = scaler.inverse(x)         if scaler else x
                traj_real = scaler.inverse(traj_pred) if scaler else traj_pred

                explanations    = exp_gen.generate(traj_pred=traj_real, input_data=x_real)
                briefing_prompts = prompt_gen.build(traj_pred=traj_real, input_data=x_real)
                val_loss += decoder.compute_loss(briefing_prompts, explanations).item()

        val_loss /= max(len(val_ld), 1)
        elapsed = time.time() - t0
        improved = val_loss < best_val
        star = " ★" if improved else ""

        sys.stdout.write(
            f"\r  E{epoch:03d} │ train {train_loss:.4f} │ val {val_loss:.4f}{star} "
            f"│ {elapsed:.0f}s\n"
        )

        if improved:
            best_val = val_loss
            pat_cnt  = 0
            decoder.save_adapter(cfg.DECODER_CKPT.rstrip("/"))
        else:
            pat_cnt += 1
            if pat_cnt >= args.patience:
                print(f"  早停: {args.patience} 轮无改善")
                break

    print(f"\n{'═'*55}")
    print(f"  Decoder 训练完成, best val_loss = {best_val:.4f}")
    print(f"  Adapter 保存在: {cfg.DECODER_CKPT}")
    print(f"{'═'*55}")


# ══════════════════════════════════════════════════════════════
# 生成海事简报
# ══════════════════════════════════════════════════════════════

def cmd_generate(args):
    """完整推理管线: AIS CSV → Encoder → Decoder → 自然语言简报"""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.llm:
        print("  错误: generate 需要指定 --llm 参数")
        return

    scaler = None
    if args.scaler and os.path.exists(args.scaler):
        from models.decoder import AISMinMaxScaler
        scaler = AISMinMaxScaler(args.scaler)
        print(f"  Scaler 加载: {scaler}")

    trajs = read_csvs(args.csv_dir)
    print(f"航迹: {len(trajs)} 条")

    pieces = []
    for t in trajs:
        for i in range(0, len(t) - args.seq_len + 1, args.stride):
            pieces.append(t[i : i + args.seq_len])
    if not pieces:
        print("  错误: 没有足够长的轨迹")
        return
    inputs = torch.from_numpy(np.stack(pieces[: args.max_samples])).float()
    print(f"窗口: {len(inputs)} 个")

    # ── Encoder 侧 LLM (在线推理, generate 不复用训练缓存) ──
    prompt_builder = PromptBuilder(interval=args.interval, max_points=args.seq_len)
    prompt_encoder = PromptEncoder(
        model_name=args.llm, max_seq_len=args.max_prompt_len,
        use_reprogramming=False, device=device,
    )
    prompt_encoder.load_model()
    d_llm = prompt_encoder.d_llm

    encoder = load_encoder(args.encoder_ckpt, args.seq_len, args.pred_len, d_llm, device)

    # ── Decoder ──
    decoder = LLMDecoder(model_name=args.llm, device=device)
    if args.decoder_ckpt and os.path.exists(args.decoder_ckpt):
        decoder.load_adapter(args.decoder_ckpt)
        print("  使用训练好的 Decoder adapter")
    else:
        decoder.load_model()
        print("  使用未微调的 Decoder (zero-shot)")

    prompt_gen = BriefingPromptBuilder()

    results = []
    decoder.llm.eval()

    with torch.no_grad():
        for i in range(0, len(inputs), args.batch):
            x = inputs[i : i + args.batch].to(device)

            h_llm = prompt_encoder.encode(prompt_builder.build(x))
            out   = encoder(x, h_llm)
            traj_pred = out["trajectory"]

            x_real    = scaler.inverse(x)         if scaler else x
            traj_real = scaler.inverse(traj_pred) if scaler else traj_pred

            briefing_prompts = prompt_gen.build(traj_pred=traj_real, input_data=x_real)
            briefings = decoder.generate(
                briefing_prompts,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
            )

            for j, briefing in enumerate(briefings):
                results.append({
                    "index": i + j,
                    "input_last_pos": {
                        "lat": x_real[j, -1, 0].item(),
                        "lon": x_real[j, -1, 1].item(),
                    },
                    "predicted_end_pos": {
                        "lat": traj_real[j, -1, 0].item(),
                        "lon": traj_real[j, -1, 1].item(),
                    },
                    "briefing": briefing,
                })

            sys.stdout.write(f"\r  [{min(i+args.batch, len(inputs))}/{len(inputs)}]")
            sys.stdout.flush()

    with open("briefings.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n\n  生成完成: {len(results)} 条简报, 保存至 briefings.json")

    print(f"\n{'─'*60}")
    for r in results[:3]:
        print(f"  样本 #{r['index']}:")
        print(f"  当前: ({r['input_last_pos']['lat']:.4f}°N, {r['input_last_pos']['lon']:.4f}°E)")
        print(f"  预测: ({r['predicted_end_pos']['lat']:.4f}°N, {r['predicted_end_pos']['lon']:.4f}°E)")
        print(f"  简报: {r['briefing'][:200]}...")
        print(f"{'─'*60}")


# ══════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="AIS-LLM Decoder")
    sub = ap.add_subparsers(dest="cmd")

    p1 = sub.add_parser("train_decoder", help="训练 Decoder (QLoRA)")
    p1.add_argument("--csv_dir",        required=True)
    p1.add_argument("--llm",            default=cfg.DEFAULT_LLM)
    p1.add_argument("--encoder_ckpt",   required=True)
    p1.add_argument("--seq_len",        type=int,   default=cfg.SEQ_LEN)
    p1.add_argument("--pred_len",       type=int,   default=cfg.PRED_LEN)
    p1.add_argument("--batch",          type=int,   default=cfg.DECODER_BATCH)
    p1.add_argument("--epochs",         type=int,   default=cfg.DECODER_EPOCHS)
    p1.add_argument("--patience",       type=int,   default=cfg.DECODER_PATIENCE)
    p1.add_argument("--lr",             type=float, default=cfg.DECODER_LR)
    p1.add_argument("--lora_rank",      type=int,   default=cfg.LORA_RANK)
    p1.add_argument("--lora_alpha",     type=int,   default=cfg.LORA_ALPHA)
    p1.add_argument("--max_prompt_len", type=int,   default=cfg.MAX_PROMPT_LEN)
    p1.add_argument("--interval",       default=cfg.INTERVAL)
    p1.add_argument("--max_samples",    type=int,   default=cfg.MAX_SAMPLES)
    p1.add_argument("--scaler",         default="")

    p2 = sub.add_parser("generate", help="生成海事简报")
    p2.add_argument("--csv_dir",        required=True)
    p2.add_argument("--llm",            default="")
    p2.add_argument("--encoder_ckpt",   required=True)
    p2.add_argument("--decoder_ckpt",   default=cfg.DECODER_CKPT)
    p2.add_argument("--seq_len",        type=int,   default=cfg.SEQ_LEN)
    p2.add_argument("--pred_len",       type=int,   default=cfg.PRED_LEN)
    p2.add_argument("--batch",          type=int,   default=cfg.GEN_BATCH)
    p2.add_argument("--stride",         type=int,   default=cfg.GEN_STRIDE)
    p2.add_argument("--max_samples",    type=int,   default=cfg.GEN_MAX_SAMPLES)
    p2.add_argument("--max_tokens",     type=int,   default=cfg.GEN_MAX_TOKENS)
    p2.add_argument("--temperature",    type=float, default=cfg.GEN_TEMPERATURE)
    p2.add_argument("--max_prompt_len", type=int,   default=cfg.MAX_PROMPT_LEN)
    p2.add_argument("--interval",       default=cfg.INTERVAL)
    p2.add_argument("--scaler",         default="")

    args = ap.parse_args()
    if args.cmd == "train_decoder":
        cmd_train_decoder(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

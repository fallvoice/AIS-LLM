"""
AIS-LLM 实时推理系统
=====================

功能:
  1. AISRealtimePredictor — 一次加载所有模型, 反复调用 predict() 做单条推理
  2. AISStreamSimulator  — 从已有 CSV 数据模拟实时 AIS 数据流
  3. CLI demo            — 伪实时演示: 逐条航迹, 滑窗推进, 实时输出预测+简报

使用:
    # 伪实时演示 (从 Piraeus 数据模拟)
    python scripts/realtime.py demo \\
        --csv_dir ./data/piraeus/ \\
        --llm E:/models/qwen2-1.5b/ \\
        --encoder_ckpt best_model.pt \\
        --decoder_ckpt decoder_adapter/

    # 无 Decoder 的轻量演示 (只输出数值预测)
    python scripts/realtime.py demo \\
        --csv_dir ./data/piraeus/ \\
        --llm E:/models/qwen2-1.5b/ \\
        --encoder_ckpt best_model.pt \\
        --no-decoder

显存参考 (Qwen2-1.5B):
    Encoder LLM (fp32): ~6GB
    Decoder LLM (8bit + LoRA): ~3GB
    AISEncoder (~28M): ~0.1GB
    合计: ~9GB; 无 Decoder 时: ~6GB
"""

import os
import sys
import argparse
import json
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import configs.defaults as cfg
from dataset import read_csvs
from models import AISEncoder
from models.prompt_encoder import PromptBuilder, PromptEncoder
from models.decoder import BriefingPromptBuilder, LLMDecoder


# ══════════════════════════════════════════════════════════════
# 1. 核心推理引擎
# ══════════════════════════════════════════════════════════════

class AISRealtimePredictor:
    """
    一次加载, 反复推理。

    加载流程 (约 1-2 分钟):
        1. Encoder LLM (Qwen2-1.5B, 冻结, 用于在线计算 H_llm)
        2. AISEncoder (TS Encoder + SemanticAdapter + CrossModal + TrajectoryHead)
        3. Decoder LLM (Qwen2-1.5B, 8bit + LoRA, 用于生成自然语言简报)

    推理流程 (每条约 0.5-1 秒):
        x (1, 18, 4) → PromptBuilder → PromptEncoder → H_llm
                     → AISEncoder(x, H_llm) → traj_pred (1, 24, 4)
                     → BriefingPromptBuilder → LLMDecoder.generate → 简报文本
    """

    def __init__(
        self,
        llm_path: str,
        encoder_ckpt: str,
        decoder_ckpt: str = "",
        scaler_path: str = "",
        seq_len: int = cfg.SEQ_LEN,
        pred_len: int = cfg.PRED_LEN,
        max_prompt_len: int = cfg.MAX_PROMPT_LEN,
        interval: str = cfg.INTERVAL,
        device: str = "auto",
    ):
        self.seq_len   = seq_len
        self.pred_len  = pred_len
        self.interval  = interval
        self.device    = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self._llm_path      = llm_path
        self._encoder_ckpt  = encoder_ckpt
        self._decoder_ckpt  = decoder_ckpt
        self._scaler_path   = scaler_path
        self._max_prompt_len = max_prompt_len

        self.prompt_builder  = None
        self.prompt_encoder  = None
        self.encoder         = None
        self.briefing_builder = None
        self.decoder         = None
        self.scaler          = None
        self._loaded         = False

    def load(self):
        """一次性加载所有模型。约 1-2 分钟。"""
        t0 = time.time()
        print(f"{'═'*60}")
        print("  AIS-LLM 实时推理系统 — 加载模型")
        print(f"{'═'*60}")

        # ── [1] Encoder LLM ──
        print("\n[1/3] Encoder LLM ...")
        self.prompt_builder = PromptBuilder(
            interval=self.interval, max_points=self.seq_len
        )
        self.prompt_encoder = PromptEncoder(
            model_name=self._llm_path,
            max_seq_len=self._max_prompt_len,
            use_reprogramming=False,
            device=self.device,
        )
        self.prompt_encoder.load_model()
        d_llm = self.prompt_encoder.d_llm

        # ── [2] AISEncoder ──
        print("\n[2/3] AISEncoder ...")
        self.encoder = AISEncoder(
            seq_len=self.seq_len, pred_len=self.pred_len,
            d_llm=d_llm, tasks=["trajectory"],
        ).to(self.device)

        ckpt = torch.load(self._encoder_ckpt, map_location=self.device, weights_only=False)
        self.encoder.load_state_dict(ckpt["model"])
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False
        print(f"  AISEncoder: epoch {ckpt['epoch']}, val_loss {ckpt['val_loss']:.4f}")

        # ── [3] Decoder ──
        self.briefing_builder = BriefingPromptBuilder()

        if self._decoder_ckpt:
            print("\n[3/3] Decoder LLM (QLoRA) ...")
            self.decoder = LLMDecoder(model_name=self._llm_path, device=self.device)
            if os.path.exists(self._decoder_ckpt):
                self.decoder.load_adapter(self._decoder_ckpt)
            else:
                print(f"  ⚠ decoder_ckpt 不存在: {self._decoder_ckpt}, 使用 zero-shot")
                self.decoder.load_model()
            self.decoder.llm.eval()
        else:
            print("\n[3/3] Decoder 已跳过 (--no-decoder)")

        # ── Scaler (可选) ──
        if self._scaler_path and os.path.exists(self._scaler_path):
            from models.decoder import AISMinMaxScaler
            self.scaler = AISMinMaxScaler(self._scaler_path)
            print(f"  Scaler: {self.scaler}")

        self._loaded = True
        print(f"\n{'═'*60}")
        print(f"  加载完成, 耗时 {time.time()-t0:.0f}s")
        print(f"  设备: {self.device}")
        print(f"{'═'*60}\n")

    @torch.no_grad()
    def predict(
        self,
        ais_window: np.ndarray,
        metadata: dict = None,
        generate_briefing: bool = True,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> dict:
        """
        对单条 AIS 历史窗口做预测。

        Args:
            ais_window: (seq_len, 4) ndarray, 列顺序 [lat, lon, speed, course]
            metadata:   可选, {"vessel_id": str, ...}
            generate_briefing: 是否生成自然语言简报 (需要 Decoder)
            temperature: 简报生成温度
            max_tokens:  简报最大 token 数

        Returns:
            {
                "input":      {"last_position": {"lat", "lon"}, "last_speed", "last_course", "vessel_id"},
                "prediction": {"trajectory": list, "end_position": {"lat", "lon"}, "end_speed", "end_course"},
                "briefing":   str or None,
                "latency_ms": float,
            }
        """
        assert self._loaded, "先调用 load()"
        t0 = time.time()

        x = torch.from_numpy(ais_window).float().unsqueeze(0).to(self.device)  # (1, T, 4)
        meta_list = [metadata] if metadata else None

        prompts = self.prompt_builder.build(x, metadata=meta_list)
        h_llm   = self.prompt_encoder.encode(prompts)
        out     = self.encoder(x, h_llm)
        traj_pred = out["trajectory"]  # (1, pred_len, 4), 物理空间

        x_real    = self.scaler.inverse(x)         if self.scaler else x
        traj_real = self.scaler.inverse(traj_pred) if self.scaler else traj_pred

        pred_np = traj_real[0].cpu().numpy()  # (pred_len, 4)
        inp_np  = x_real[0].cpu().numpy()     # (seq_len, 4)

        result = {
            "input": {
                "last_position": {"lat": float(inp_np[-1, 0]), "lon": float(inp_np[-1, 1])},
                "last_speed":    float(inp_np[-1, 2]),
                "last_course":   float(inp_np[-1, 3]),
                "vessel_id":     (metadata or {}).get("vessel_id", "unknown"),
            },
            "prediction": {
                "trajectory":  pred_np.tolist(),
                "end_position": {"lat": float(pred_np[-1, 0]), "lon": float(pred_np[-1, 1])},
                "end_speed":   float(pred_np[-1, 2]),
                "end_course":  float(pred_np[-1, 3]),
            },
            "briefing":    None,
            "latency_ms":  0,
        }

        if generate_briefing and self.decoder is not None:
            briefing_prompts = self.briefing_builder.build(
                traj_pred=traj_real, input_data=x_real, metadata=meta_list
            )
            briefings = self.decoder.generate(
                briefing_prompts, max_new_tokens=max_tokens, temperature=temperature
            )
            result["briefing"] = briefings[0]

        result["latency_ms"] = (time.time() - t0) * 1000
        return result


# ══════════════════════════════════════════════════════════════
# 2. 伪实时数据流模拟器
# ══════════════════════════════════════════════════════════════

class AISStreamSimulator:
    """
    从已有 CSV 数据模拟实时 AIS 数据流。

    select_trajectory(index) 选一条航迹, 之后每次 next() 返回滑窗推进一步的窗口,
    模拟"每分钟收到一条新 AIS 报文"的实时场景。
    """

    def __init__(self, csv_dir: str, seq_len: int = cfg.SEQ_LEN):
        self.seq_len = seq_len
        self.trajectories = self._load(csv_dir)
        self.current_traj = None
        self.current_idx  = 0
        print(f"  模拟器: 加载了 {len(self.trajectories)} 条航迹")

    def _load(self, csv_dir: str):
        trajs_raw = read_csvs(csv_dir)
        result = []
        for i, arr in enumerate(trajs_raw):
            if len(arr) >= self.seq_len + 1:
                result.append({"data": arr, "id": i})
        return result

    def select_trajectory(self, index: int = 0):
        index = index % len(self.trajectories)
        self.current_traj = self.trajectories[index]
        self.current_idx  = 0
        n_windows = len(self.current_traj["data"]) - self.seq_len + 1
        print(
            f"  选择航迹 #{index}: id={self.current_traj['id']}, "
            f"{len(self.current_traj['data'])} 步, {n_windows} 个可用窗口"
        )

    def has_next(self) -> bool:
        if self.current_traj is None:
            return False
        return self.current_idx + self.seq_len <= len(self.current_traj["data"])

    def next(self):
        """返回 (window: ndarray (seq_len, 4), metadata: dict)"""
        data   = self.current_traj["data"]
        window = data[self.current_idx : self.current_idx + self.seq_len]
        meta   = {"vessel_id": str(self.current_traj["id"]), "step": self.current_idx}
        self.current_idx += 1
        return window, meta

    def reset(self):
        self.current_idx = 0

    def summary(self):
        print(f"\n  数据集摘要: {len(self.trajectories)} 条航迹")
        for t in self.trajectories[:10]:
            n_win = len(t["data"]) - self.seq_len + 1
            print(f"    id={t['id']:4d}  {len(t['data']):5d} 步  {n_win:5d} 窗口")
        if len(self.trajectories) > 10:
            print(f"    ... 还有 {len(self.trajectories) - 10} 条")


# ══════════════════════════════════════════════════════════════
# 3. 伪实时演示
# ══════════════════════════════════════════════════════════════

def cmd_demo(args):
    predictor = AISRealtimePredictor(
        llm_path=args.llm,
        encoder_ckpt=args.encoder_ckpt,
        decoder_ckpt="" if args.no_decoder else args.decoder_ckpt,
        scaler_path=args.scaler,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        device="auto",
    )
    predictor.load()

    sim = AISStreamSimulator(args.csv_dir, seq_len=args.seq_len)
    if not sim.trajectories:
        print("  错误: 没有可用航迹")
        return

    sim.select_trajectory(args.traj_index)

    print(f"\n{'═'*60}")
    print("  开始伪实时推理")
    print(f"  最大步数: {args.max_steps}")
    print(f"{'═'*60}\n")

    results = []
    step    = 0

    while sim.has_next() and step < args.max_steps:
        window, meta = sim.next()
        result = predictor.predict(
            ais_window=window,
            metadata=meta,
            generate_briefing=not args.no_decoder,
            temperature=args.temperature,
        )
        results.append(result)
        step += 1

        inp  = result["input"]
        pred = result["prediction"]
        print(f"  ┌─ Step {step} ─ vessel {meta['vessel_id']} ─ {result['latency_ms']:.0f}ms ─")
        print(
            f"  │ 当前: ({inp['last_position']['lat']:.4f}°N, "
            f"{inp['last_position']['lon']:.4f}°E)  "
            f"SOG={inp['last_speed']:.1f}kn  COG={inp['last_course']:.0f}°"
        )
        print(
            f"  │ 预测: ({pred['end_position']['lat']:.4f}°N, "
            f"{pred['end_position']['lon']:.4f}°E)  "
            f"SOG={pred['end_speed']:.1f}kn  COG={pred['end_course']:.0f}°"
        )
        if result["briefing"]:
            briefing = result["briefing"]
            if len(briefing) > 200:
                briefing = briefing[:200] + "..."
            print(f"  │ 简报: {briefing}")
        print(f"  └{'─'*55}")

        if args.interval_sec > 0 and sim.has_next() and step < args.max_steps:
            time.sleep(args.interval_sec)

    output_path = "realtime_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'═'*60}")
    print(f"  演示完成: {len(results)} 步")
    print(f"  平均延迟: {np.mean([r['latency_ms'] for r in results]):.0f}ms / 步")
    print(f"  结果保存: {output_path}")
    print(f"{'═'*60}")


# ══════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="AIS-LLM 实时推理系统")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("demo", help="伪实时演示")
    p.add_argument("--csv_dir",       required=True)
    p.add_argument("--llm",           required=True)
    p.add_argument("--encoder_ckpt",  required=True)
    p.add_argument("--decoder_ckpt",  default=cfg.DECODER_CKPT)
    p.add_argument("--no-decoder",    dest="no_decoder", action="store_true")
    p.add_argument("--seq_len",       type=int,   default=cfg.SEQ_LEN)
    p.add_argument("--pred_len",      type=int,   default=cfg.PRED_LEN)
    p.add_argument("--traj_index",    type=int,   default=0)
    p.add_argument("--max_steps",     type=int,   default=20)
    p.add_argument("--interval_sec",  type=float, default=1.0)
    p.add_argument("--temperature",   type=float, default=cfg.GEN_TEMPERATURE)
    p.add_argument("--max_prompt_len",type=int,   default=cfg.MAX_PROMPT_LEN)
    p.add_argument("--scaler",        default="")

    args = ap.parse_args()
    if args.cmd == "demo":
        cmd_demo(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

"""
AIS-LLM Decoder: 自然语言解释生成模块
======================================

论文位置: Section 3 (Multi-Task LLM Decoder), Appendix B.1.4, C.2, C.3.5, D.4

在论文的完整系统中, Decoder 接收 Encoder 三个任务头的数值输出,
将它们转化为人类可读的海事交通简报。

┌─────────────────────────────────────────────────────────────────┐
│ Encoder (已实现)                                                  │
│   AIS data → TS Encoder → Cross-Modal → Task Heads               │
│   输出: traj (B,24,4), anomaly (B,2), collision (B,1)            │
└────────────────────────┬────────────────────────────────────────┘
                         │ 数值结果
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ Decoder (本文件实现)                                              │
│                                                                   │
│   部件 A: ExplanationGenerator (规则引擎)                         │
│     数值结果 → 反归一化 → 规则模板 → 训练用文本标签                  │
│     论文 C.2: "auto-generated from AIS data by converting         │
│     numerical features into natural language using rule-based      │
│     methods"                                                      │
│                                                                   │
│   部件 B: BriefingPromptBuilder (推理时的动态prompt构造)           │
│     数值结果 → 结构化prompt                                        │
│     论文 C.2: "dynamic prompts are constructed based on task       │
│     outputs"                                                      │
│                                                                   │
│   部件 C: LLMDecoder (QLoRA微调的Qwen2-1.5B)                     │
│     prompt + explanation → teacher forcing → next-token prediction │
│     论文 B.1.4: "Qwen2-1.7B model, fine-tuned using QLoRA"       │
│                                                                   │
│   输出: 自然语言海事简报 (Figure 4, 6, 7, 8 的文字)               │
└─────────────────────────────────────────────────────────────────┘

依赖:
    pip install peft bitsandbytes transformers accelerate
"""

import math
import json
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════
# Min-Max 反归一化工具
# ══════════════════════════════════════════════════════════════

class AISMinMaxScaler:
    """
    加载 scaler.json, 将 0-1 归一化数据还原为真实物理值。

    用法:
        scaler = AISMinMaxScaler("scaler.json")
        real_data = scaler.inverse(normalized_tensor)  # (B, T, 4) → (B, T, 4)
        real_data = scaler.inverse_numpy(normalized_np) # ndarray 版

    公式: real = normalized * (max - min) + min

    scaler.json 格式:
        {"lat": {"min": 37.8, "max": 37.98}, "lon": {...}, "speed": {...}, "course": {...}}
    """

    COLS = ["lat", "lon", "speed", "course"]

    def __init__(self, path: str):
        with open(path) as f:
            cfg = json.load(f)
        self.mins = torch.tensor([cfg[c]["min"] for c in self.COLS], dtype=torch.float32)
        self.maxs = torch.tensor([cfg[c]["max"] for c in self.COLS], dtype=torch.float32)
        self.ranges = self.maxs - self.mins
        self.path = path

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, 4) 归一化值 → 真实物理值"""
        mins = self.mins.to(x.device)
        ranges = self.ranges.to(x.device)
        return x * ranges + mins

    def inverse_numpy(self, x):
        """ndarray 版"""
        import numpy as np
        mins = self.mins.numpy()
        ranges = self.ranges.numpy()
        return x * ranges + mins

    def __repr__(self):
        parts = [f"{c}: [{self.mins[i]:.4f}, {self.maxs[i]:.4f}]"
                 for i, c in enumerate(self.COLS)]
        return f"AISMinMaxScaler({', '.join(parts)})"


# ══════════════════════════════════════════════════════════════
# 部件 A: ExplanationGenerator — 规则引擎, 自动生成训练标签
# ══════════════════════════════════════════════════════════════

class ExplanationGenerator:
    """
    从 Encoder 的数值输出自动生成自然语言解释文本。

    论文 Appendix C.2:
      "Explanation texts are automatically generated from AIS data by
       converting numerical features, such as position, speed, heading,
       anomaly status, and collision risk, into natural language using
       rule-based methods."

    作用:
      - 训练阶段: 为每个样本生成 ground-truth 解释, 作为 LLM Decoder
        的训练标签 (self-supervised, 不需要人工标注)
      - 评估阶段: 生成参考文本, 用于计算 BLEU-4 / ROUGE-L / BERTScore

    输入:
      - traj_pred:    (B, 24, 4)  反归一化后的轨迹预测 [lat, lon, sog, cog]
      - anom_logits:  (B, 2)      异常检测 logits
      - coll_risk:    (B, 1)      碰撞风险指数 CRI [0,1]
      - input_data:   (B, 18, 4)  原始输入数据 (反归一化后)
      - metadata:     List[Dict]  可选, 包含 MMSI, 时间等

    输出:
      - List[str]: 每个样本的解释文本, 长度 B

    论文 D.4 的三个子模板:
      轨迹: "will proceed to coordinates [lat, lon] at [speed] knots"
      异常: "unusual [behavior type] detected at [timestamp]"
      碰撞: "CRI of [value] indicates [risk category] with vessel [MMSI]"
    """

    def __init__(self, decimal_places: int = 3):
        self.dp = decimal_places

    def generate(
        self,
        traj_pred: torch.Tensor,
        input_data: torch.Tensor,
        anom_logits: Optional[torch.Tensor] = None,
        coll_risk: Optional[torch.Tensor] = None,
        metadata: Optional[List[Dict]] = None,
    ) -> List[str]:
        """
        为 batch 中每个样本生成解释文本。

        Returns:
            List[str], 每条是一段完整的海事分析简报, 例如:
            "Vessel shows normal navigation pattern proceeding from
             current position (37.57°N, 126.98°E) at 15.2 knots toward
             predicted position (37.57°N, 126.98°E) with course adjustment
             from 45.0° to 48.0°. Safety assessment reveals low anomaly
             probability and minimal collision risk."
        """
        B = input_data.shape[0]
        texts = []

        for i in range(B):
            inp = input_data[i].detach().cpu()   # (18, 4)
            pred = traj_pred[i].detach().cpu()    # (24, 4)
            meta = metadata[i] if metadata else {}

            mmsi = meta.get("vessel_id", "unknown")
            dp = self.dp

            # ── 当前状态分析 ──
            cur_lat, cur_lon = inp[-1, 0].item(), inp[-1, 1].item()
            cur_sog, cur_cog = inp[-1, 2].item(), inp[-1, 3].item()
            start_sog = inp[0, 2].item()
            start_cog = inp[0, 3].item()

            # ── 预测位置 ──
            end_lat, end_lon = pred[-1, 0].item(), pred[-1, 1].item()
            end_sog = max(pred[-1, 2].item(), 0.0)  # 速度不能为负
            end_cog = pred[-1, 3].item() % 360       # 航向归到 [0, 360)
            cur_sog = max(cur_sog, 0.0)
            cur_cog = cur_cog % 360

            # ── 速度趋势 ──
            if end_sog > cur_sog + 0.5:
                speed_desc = f"accelerating from {cur_sog:.1f} to {end_sog:.1f} knots"
            elif end_sog < cur_sog - 0.5:
                speed_desc = f"decelerating from {cur_sog:.1f} to {end_sog:.1f} knots"
            else:
                speed_desc = f"maintaining speed at approximately {cur_sog:.1f} knots"

            # ── 航向变化 ──
            cog_diff = end_cog - cur_cog
            # 处理 360° 环绕
            if cog_diff > 180:
                cog_diff -= 360
            elif cog_diff < -180:
                cog_diff += 360

            if abs(cog_diff) < 5:
                course_desc = f"maintaining course at {cur_cog:.0f} degrees"
            elif cog_diff > 0:
                course_desc = (f"adjusting course {abs(cog_diff):.0f} degrees to starboard, "
                               f"from {cur_cog:.0f} to {end_cog:.0f} degrees")
            else:
                course_desc = (f"adjusting course {abs(cog_diff):.0f} degrees to port, "
                               f"from {cur_cog:.0f} to {end_cog:.0f} degrees")

            # ── 组装轨迹部分 ──
            traj_text = (
                f"The vessel with MMSI {mmsi} is currently at position "
                f"({cur_lat:.{dp}f}°N, {cur_lon:.{dp}f}°E), {speed_desc}. "
                f"It is {course_desc}. "
                f"Based on the 24-minute prediction horizon, the vessel is expected to reach "
                f"({end_lat:.{dp}f}°N, {end_lon:.{dp}f}°E) at {end_sog:.1f} knots."
            )

            # ── 异常检测部分 ──
            anom_text = ""
            if anom_logits is not None:
                probs = torch.softmax(anom_logits[i].detach().cpu(), dim=0)
                anom_prob = probs[1].item()
                if anom_prob > 0.7:
                    anom_text = (
                        f" Anomaly assessment: abnormal behavior detected with "
                        f"probability {anom_prob:.2f}, indicating potential "
                        f"route deviation or unusual maneuvering pattern."
                    )
                elif anom_prob > 0.4:
                    anom_text = (
                        f" Anomaly assessment: moderate anomaly probability "
                        f"({anom_prob:.2f}), the vessel behavior requires monitoring."
                    )
                else:
                    anom_text = (
                        f" Anomaly assessment: normal navigation pattern detected "
                        f"with low anomaly probability ({anom_prob:.2f})."
                    )

            # ── 碰撞风险部分 ──
            coll_text = ""
            if coll_risk is not None:
                cri = coll_risk[i].item()
                if cri > 0.7:
                    risk_cat = "high collision risk"
                elif cri > 0.4:
                    risk_cat = "moderate collision risk"
                elif cri > 0.2:
                    risk_cat = "low collision risk"
                else:
                    risk_cat = "minimal collision risk"
                coll_text = (
                    f" Collision risk: CRI of {cri:.2f} indicates {risk_cat}, "
                    f"supporting {'immediate attention' if cri > 0.7 else 'standard maritime operations'}."
                )

            texts.append(traj_text + anom_text + coll_text)

        return texts


# ══════════════════════════════════════════════════════════════
# 部件 B: BriefingPromptBuilder — 推理时的动态 prompt
# ══════════════════════════════════════════════════════════════

class BriefingPromptBuilder:
    """
    论文 C.2: "During inference, dynamic prompts are constructed based on
    task outputs — trajectory prediction, anomaly detection, and collision
    risk — enabling the generation of situationally appropriate explanations."

    训练时: prompt = "MARITIME TRAFFIC ANALYSIS" + 数值摘要 + ground-truth explanation
            整体作为 input_ids, 对 explanation 部分计算 CE loss

    推理时: prompt = "MARITIME TRAFFIC ANALYSIS" + 数值摘要
            LLM 自回归生成 explanation

    作用:
      将三个任务头的数值输出压缩为一段结构化文字,
      作为 LLM Decoder 的条件输入。

    输入:
      - traj_pred:    (B, 24, 4) 轨迹预测
      - anom_logits:  (B, 2) 异常 logits
      - coll_risk:    (B, 1) CRI
      - input_data:   (B, 18, 4) 原始输入

    输出:
      - List[str]: 结构化 prompt, 每条以 "MARITIME TRAFFIC ANALYSIS" 开头
    """

    PREFIX = "MARITIME TRAFFIC ANALYSIS: "

    def build(
        self,
        traj_pred: torch.Tensor,
        input_data: torch.Tensor,
        anom_logits: Optional[torch.Tensor] = None,
        coll_risk: Optional[torch.Tensor] = None,
        metadata: Optional[List[Dict]] = None,
    ) -> List[str]:
        B = input_data.shape[0]
        prompts = []

        for i in range(B):
            inp = input_data[i].detach().cpu()
            pred = traj_pred[i].detach().cpu()
            meta = metadata[i] if metadata else {}

            mmsi = meta.get("vessel_id", "unknown")

            cur_lat, cur_lon = inp[-1, 0].item(), inp[-1, 1].item()
            cur_sog = max(inp[-1, 2].item(), 0.0)
            cur_cog = inp[-1, 3].item() % 360
            end_lat, end_lon = pred[-1, 0].item(), pred[-1, 1].item()
            end_sog = max(pred[-1, 2].item(), 0.0)

            parts = [
                self.PREFIX,
                f"Vessel {mmsi} at ({cur_lat:.3f}N, {cur_lon:.3f}E), "
                f"speed {cur_sog:.1f} kn, course {cur_cog:.0f} deg. "
                f"24-minute prediction: position ({end_lat:.3f}N, {end_lon:.3f}E), "
                f"speed {end_sog:.1f} kn.",
            ]

            if anom_logits is not None:
                probs = torch.softmax(anom_logits[i].detach().cpu(), dim=0)
                parts.append(f" Anomaly prob: {probs[1].item():.2f}.")

            if coll_risk is not None:
                parts.append(f" CRI: {coll_risk[i].item():.2f}.")

            parts.append(" Analysis: ")
            prompts.append("".join(parts))

        return prompts


# ══════════════════════════════════════════════════════════════
# 部件 C: LLMDecoder — QLoRA 微调的文本生成器
# ══════════════════════════════════════════════════════════════

class LLMDecoder(nn.Module):
    """
    论文 B.1.4:
      "We construct a language model decoder based on the Qwen2-1.7B model.
       We adopt QLoRA (Quantized Low-Rank Adaptation) to enable efficient
       and lightweight adaptation. The weight update is defined as:
       W = W0 + alpha * B * A
       where W0 denotes the frozen pretrained weights, and only the low-rank
       matrices B and A are trained. This approach updates only about 0.1%
       of the total parameters."

    论文还说: "8-bit quantization was applied"

    实现细节:
      - LLM: Qwen2-1.5B (与 Encoder 侧的 Prompt Encoder 用同一个模型)
      - 量化: 8-bit (通过 bitsandbytes 的 load_in_8bit)
      - LoRA: 应用在 q_proj, v_proj 上 (标准做法)
      - rank: 16 (论文未明确, 16 是 QLoRA 原论文的推荐值)
      - alpha: 32 (= 2 * rank, 标准做法)

    训练流程 (论文 C.2):
      1. 构造输入: prompt + explanation (拼接为单个序列)
      2. input_ids = tokenize(prompt + explanation)
      3. labels = input_ids.clone()
      4. labels[:prompt_len] = -100  (mask 掉 prompt 部分, 只在 explanation 上计算 loss)
      5. LLM(input_ids) → logits → CE loss (只计算 labels != -100 的位置)

    推理流程 (论文 C.2):
      1. 构造 prompt (不含 explanation)
      2. input_ids = tokenize(prompt)
      3. LLM.generate(input_ids, max_new_tokens=256) → explanation tokens
      4. decode → 自然语言简报

    输出含义:
      训练时: 返回 L_explanation (标量 loss, 传入 MultiTaskLoss 的 exp_loss)
      推理时: 返回 List[str] (生成的自然语言简报)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-1.5B",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        max_seq_len: int = 512,
        device: str = "cuda",
    ):
        super().__init__()
        self.model_name = model_name
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.max_seq_len = max_seq_len
        self.device = device

        self.llm = None
        self.tokenizer = None
        self._loaded = False

    def load_model(self):
        """
        加载 LLM + 应用 QLoRA + 8-bit 量化。

        加载后的状态:
          - LLM 主体权重: 8-bit 量化, 冻结
          - LoRA adapter (q_proj, v_proj): float16, 可训练
          - 可训练参数: ~2.4M (约 0.15% of 1.5B)
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, TaskType

        print(f"  加载 Decoder LLM: {self.model_name}")

        # 8-bit 量化配置
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )

        # 加载模型 (8-bit 量化)
        self.llm = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        # 加载 tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 应用 LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=["q_proj", "v_proj"],  # 标准 QLoRA 目标
            bias="none",
        )
        self.llm = get_peft_model(self.llm, lora_config)

        self._loaded = True
        trainable = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.llm.parameters())
        print(f"  Decoder 加载完成: {total/1e6:.0f}M 总参数, "
              f"{trainable/1e6:.1f}M 可训练 ({trainable/total*100:.2f}%)")

    def compute_loss(
        self,
        prompts: List[str],
        explanations: List[str],
    ) -> torch.Tensor:
        """
        Teacher forcing 训练: 计算 explanation 部分的语言模型 loss。
        批量处理, 使用 padding 对齐序列长度。
        """
        assert self._loaded, "先调用 load_model()"

        # 逐样本构建 full_text 和 prompt 长度
        full_texts = []
        prompt_lens = []
        for prompt, explanation in zip(prompts, explanations):
            full_texts.append(prompt + explanation)
            pt = self.tokenizer(prompt, add_special_tokens=True)
            prompt_lens.append(len(pt["input_ids"]))

        # 批量 tokenize
        batch_tokens = self.tokenizer(
            full_texts, return_tensors="pt", padding=True,
            max_length=self.max_seq_len, truncation=True,
            add_special_tokens=True,
        )
        input_ids = batch_tokens["input_ids"].to(self.llm.device)
        attention_mask = batch_tokens["attention_mask"].to(self.llm.device)

        # 构造 labels: mask prompt 部分 + padding 部分
        labels = input_ids.clone()
        for i, plen in enumerate(prompt_lens):
            labels[i, :plen] = -100
        labels[attention_mask == 0] = -100  # padding 也不计算 loss

        outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return outputs.loss

    @torch.no_grad()
    def generate(
        self,
        prompts: List[str],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> List[str]:
        """
        自回归推理: 根据 prompt 生成海事简报。

        论文 C.2:
          "During inference, the decoder generates maritime traffic briefings
           in an autoregressive manner based solely on the numerical
           prediction results."

        Args:
            prompts:         List[str], 以 "MARITIME TRAFFIC ANALYSIS" 开头
            max_new_tokens:  生成的最大 token 数
            temperature:     采样温度 (越低越确定性)
            top_p:           nucleus sampling 阈值

        Returns:
            List[str]: 生成的自然语言简报 (不含 prompt 前缀)

        输出示例 (对应论文 Figure 4):
            "The vessel with MMSI 835360011 is currently maintaining a
             stable southeastward course, gradually decelerating from
             11.8 knots to 10.5 knots. Collision risk analysis indicates
             a TCPA of 0.83 and a DCPA of 0.80, both exceeding safety
             thresholds."
        """
        assert self._loaded, "先调用 load_model()"

        results = []
        for prompt in prompts:
            tokens = self.tokenizer(
                prompt, return_tensors="pt", add_special_tokens=True
            )
            input_ids = tokens["input_ids"].to(self.llm.device)
            attention_mask = tokens["attention_mask"].to(self.llm.device)

            output_ids = self.llm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                repetition_penalty=1.5,
                no_repeat_ngram_size=6,
            )

            # 只取新生成的部分
            new_tokens = output_ids[0, input_ids.shape[1]:]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

            # 后处理: 清理 LLM 生成中的常见问题
            text = self._clean_briefing(text)

            results.append(text.strip())

        return results

    @staticmethod
    def _clean_briefing(text: str) -> str:
        """清理 LLM 生成的简报文本"""
        # 1. 截断重复的 MARITIME TRAFFIC ANALYSIS 块
        marker = "MARITIME TRAFFIC ANALYSIS"
        if marker in text:
            text = text[:text.index(marker)]

        # 2. 截断常见的脱轨标记
        stop_markers = [
            "\nVoyage data", "\nVoyage information",
            "\nMaritime traffic analysis model",
            "\nThe information contained",
            "\nWhat is", "\nIn order to",
            "\nPlease write", "\nTask:",
            "\nStep 1:", "\nTranslation",
        ]
        for m in stop_markers:
            if m in text:
                text = text[:text.index(m)]

        # 3. 只保留前两段 (两个换行之前的内容), 避免无限展开
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        if len(paragraphs) > 3:
            paragraphs = paragraphs[:3]
        text = " ".join(paragraphs)

        return text.strip()

        return results

    def save_adapter(self, path: str):
        """只保存 LoRA adapter 权重 (几 MB)"""
        assert self._loaded
        self.llm.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"  Adapter 已保存: {path}")

    def load_adapter(self, path: str):
        """加载已训练的 LoRA adapter"""
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name, quantization_config=bnb_config,
            device_map="auto", trust_remote_code=True,
        )
        self.llm = PeftModel.from_pretrained(base_model, path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._loaded = True
        print(f"  Adapter 已加载: {path}")

"""
LLM-based Prompt Encoder
=========================
论文方法: 用预训练LLM对航行上下文prompt进行编码, 产生语义丰富的 H_llm,
         然后通过 CrossModalityAlignment 与时序编码 H_ts 融合。

论文使用 Qwen2-1.5B, LLM 参数完全冻结, 只训练:
  1. Prompt Reprogramming Layer (输入侧适配)
  2. CrossModalityAlignment (融合侧)
  3. Task Heads (输出侧)

流程:
  prompt文本 → Tokenizer → token_ids (B, L)
            → [可选] Reprogramming Layer 修改输入嵌入
            → Frozen LLM → last_hidden_state (B, L, d_llm)
            → 这就是 H_llm, 送入 CrossModalityAlignment 与 H_ts 融合

本模块包含:
  - PromptBuilder:     根据航行上下文构造prompt文本
  - PromptEncoder:     加载LLM, 编码prompt, 输出H_llm
  - ReprogrammingLayer: 可选的输入嵌入适配层
  - AISLLMPipeline:    串联 TS Encoder + Prompt Encoder + Fusion + Task Heads 的完整流水线
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════
# 1. Prompt Builder — 按论文原文模板构造prompt
# ══════════════════════════════════════════════════════════════

class PromptBuilder:
    """
    按论文原文构造prompt:

    "From <start_time> to <end_time>, vessel <vessel_id> navigated at positions
    [<pos_1>, <pos_2>, ...] with heading [<hdg_1>, <hdg_2>, ...], course
    [<cog_1>, <cog_2>, ...], and speed [<sog_1>, <sog_2>, ...] every <interval>.
    The vessel traveled a total distance of <total_distance> km with an average
    speed of <avg_speed> knots and maximum speed of <max_speed> knots.
    <surrounding_vessels_info> The total trend value was <trend_value>."

    占位符数据来源:
      - <pos>, <hdg>, <cog>, <sog>    → 直接从输入tensor x 中逐步读取
      - <start_time>, <end_time>       → 从metadata中传入, 或自动生成序号
      - <vessel_id>                    → 从metadata中传入
      - <interval>                     → 你的采样间隔, 构造时指定
      - <total_distance>               → 从lat/lon序列计算 (Haversine)
      - <avg_speed>, <max_speed>       → 从speed列计算
      - <surrounding_vessels_info>     → 从metadata中传入, 没有就留空
      - <trend_value>                  → 从speed序列计算线性趋势斜率

    使用方式:
      builder = PromptBuilder(interval="1 minute")
      prompts = builder.build(x)                          # 最简: 只用tensor数据
      prompts = builder.build(x, metadata=batch_meta)     # 完整: 传入元数据
    """

    def __init__(
        self,
        interval: str = "1 minute",
        max_points: int = 18,
        decimal_places: int = 4,
    ):
        """
        Args:
            interval: 采样间隔的文字描述, 如 "1 minute", "10 minutes"
            max_points: prompt中列出的最大点数, 18=全部列出, 6=每3步取1个
            decimal_places: 数值保留小数位数, 影响prompt长度
        """
        self.interval = interval
        self.max_points = max_points
        self.dp = decimal_places

    def build(
        self,
        x: torch.Tensor,
        metadata: Optional[List[Dict]] = None,
    ) -> List[str]:
        """
        为batch中每个样本生成论文格式的prompt。

        Args:
            x: (B, T, 4) — [lat, lon, speed, course], 你的归一化数据

            metadata: 可选, 长度B的列表, 每个元素是字典, 可包含:
                {
                    "vessel_id":    "MMSI412345678",       # 船舶ID
                    "start_time":   "2024-01-15 08:00:00", # 起始时间
                    "end_time":     "2024-01-15 08:17:00", # 结束时间
                    "surrounding":  "3 vessels within 5nm", # 周围船舶信息
                }
                没有的字段会用默认值填充。
                如果整个metadata不传, 所有字段用默认值。

        Returns:
            List[str] 长度B
        """
        B, T, N = x.shape
        prompts = []

        for i in range(B):
            sample = x[i].detach().cpu()  # (T, 4)
            meta = (metadata[i] if metadata else {}) if metadata else {}

            # 提取各列
            lat = sample[:, 0]
            lon = sample[:, 1]
            sog = sample[:, 2]
            cog = sample[:, 3]

            # 如果需要降采样 (减少prompt长度)
            if self.max_points < T:
                step = T // self.max_points
                indices = list(range(0, T, step))[:self.max_points]
            else:
                indices = list(range(T))

            # 格式化数值序列
            dp = self.dp
            pos_str = ", ".join(
                f"({lat[j]:.{dp}f}, {lon[j]:.{dp}f})" for j in indices
            )
            # heading: 如果你的数据有heading列(第5列), 在此处理
            # 论文模板中有heading, 但你的4列数据没有单独的heading
            # 这里用COG近似heading, 或者如果你有5列数据可以修改
            hdg_str = ", ".join(f"{cog[j]:.{dp}f}" for j in indices)
            cog_str = ", ".join(f"{cog[j]:.{dp}f}" for j in indices)
            sog_str = ", ".join(f"{sog[j]:.{dp}f}" for j in indices)

            # 计算统计量
            avg_speed = sog.mean().item()
            max_speed = sog.max().item()

            # 总距离 (简化: 欧氏距离累加, 归一化空间中的近似)
            dlat = lat[1:] - lat[:-1]
            dlon = lon[1:] - lon[:-1]
            total_dist = (dlat**2 + dlon**2).sqrt().sum().item()

            # 趋势值 (speed的线性回归斜率)
            t_axis = torch.arange(T, dtype=torch.float)
            t_mean = t_axis.mean()
            s_mean = sog.mean()
            trend = ((t_axis - t_mean) * (sog - s_mean)).sum() / ((t_axis - t_mean)**2).sum()
            trend_val = trend.item()

            # 元数据字段
            vessel_id = meta.get("vessel_id", "unknown")
            start_time = meta.get("start_time", "T+0")
            end_time = meta.get("end_time", f"T+{T-1}")
            surrounding = meta.get("surrounding", "")

            # 组装prompt
            prompt = (
                f"From {start_time} to {end_time}, vessel {vessel_id} "
                f"navigated at positions [{pos_str}] "
                f"with heading [{hdg_str}], "
                f"course [{cog_str}], "
                f"and speed [{sog_str}] "
                f"every {self.interval}. "
                f"The vessel traveled a total distance of {total_dist:.2f} km "
                f"with an average speed of {avg_speed:.2f} knots "
                f"and maximum speed of {max_speed:.2f} knots. "
            )
            if surrounding:
                prompt += f"{surrounding} "
            prompt += f"The total trend value was {trend_val:.4f}."

            prompts.append(prompt)

        return prompts

    def build_compact(
        self,
        x: torch.Tensor,
        metadata: Optional[List[Dict]] = None,
    ) -> List[str]:
        """
        精简版: 只保留统计量, 不列出逐步数值。
        token数约 60~80, 比完整版 (300~500 tokens) 轻很多。
        适合显存紧张或prompt长度敏感的场景。
        """
        B, T, N = x.shape
        prompts = []
        for i in range(B):
            sample = x[i].detach().cpu()
            sog = sample[:, 2]
            cog = sample[:, 3]
            meta = (metadata[i] if metadata else {}) if metadata else {}

            vessel_id = meta.get("vessel_id", "unknown")
            surrounding = meta.get("surrounding", "")

            avg_speed = sog.mean().item()
            max_speed = sog.max().item()
            avg_cog = cog.mean().item()
            cog_var = cog.var().item()

            prompt = (
                f"Vessel {vessel_id} tracked for {T} steps every {self.interval}. "
                f"Average speed {avg_speed:.2f} knots, max {max_speed:.2f} knots, "
                f"mean course {avg_cog:.2f}, course variance {cog_var:.4f}. "
            )
            if surrounding:
                prompt += f"{surrounding} "
            prompts.append(prompt)
        return prompts


# ══════════════════════════════════════════════════════════════
# 2. Reprogramming Layer — 输入嵌入适配 (可选)
# ══════════════════════════════════════════════════════════════

class ReprogrammingLayer(nn.Module):
    """
    论文提到的 Prompt Reprogramming: 在LLM的token嵌入之上叠加一个可学习的偏移,
    让冻结LLM的输入空间适配AIS领域。

    做法: LLM先把token_ids转成嵌入 (B, L, d_llm), 然后加上一个可学习的矩阵。
    这个矩阵在训练中更新, LLM本身不更新。

    如果你觉得这步没必要, 可以在 PromptEncoder 中设置 use_reprogramming=False 跳过。
    """

    def __init__(self, d_llm: int, max_seq_len: int = 256):
        """
        Args:
            d_llm: LLM嵌入维度 (Qwen2-1.5B=1536)
            max_seq_len: prompt最大token长度
        """
        super().__init__()
        # 可学习的嵌入偏移, 截取到实际长度使用
        self.reprogram_embeddings = nn.Parameter(
            torch.zeros(1, max_seq_len, d_llm)
        )
        nn.init.normal_(self.reprogram_embeddings, std=0.02)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_embeddings: (B, L, d_llm) — LLM的原始token嵌入
        Returns:
            (B, L, d_llm) — 加上可学习偏移后的嵌入
        """
        L = token_embeddings.size(1)
        return token_embeddings + self.reprogram_embeddings[:, :L, :]


# ══════════════════════════════════════════════════════════════
# 3. Prompt Encoder — 加载LLM, 编码prompt, 输出H_llm
# ══════════════════════════════════════════════════════════════

class PromptEncoder(nn.Module):
    """
    封装LLM的加载、冻结、推理。

    论文配置:
      - LLM: Qwen2-1.5B (d_llm=1536)
      - 完全冻结, 不更新任何LLM参数
      - 只有 ReprogrammingLayer 的参数参与训练

    输出: H_llm (B, L, d_llm), 送入 CrossModalityAlignment

    支持的LLM (通过 model_name 指定):
      - "Qwen/Qwen2-1.5B"       d_llm=1536  (论文默认)
      - "Qwen/Qwen2-0.5B"       d_llm=896   (更轻量)
      - "meta-llama/Llama-2-7b"  d_llm=4096  (更强但更大)
      - "bert-base-uncased"      d_llm=768   (最轻量, 仅编码器)
      - 或任何 HuggingFace AutoModel 支持的模型名

    使用方式:
      1. 先调 load_model() 加载LLM (需要网络, 首次会下载模型)
      2. 然后在训练/推理中调 forward() 或 encode()
    """

    # 常见LLM的隐藏维度查询表
    KNOWN_DIMS = {
        "Qwen/Qwen2-1.5B": 1536,
        "Qwen/Qwen2-0.5B": 896,
        "meta-llama/Llama-2-7b-hf": 4096,
        "meta-llama/Llama-3-8B": 4096,
        "bert-base-uncased": 768,
        "bert-large-uncased": 1024,
    }

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-1.5B",
        d_llm: Optional[int] = None,
        max_seq_len: int = 128,
        use_reprogramming: bool = True,
        device: str = "cuda",
    ):
        """
        Args:
            model_name: HuggingFace 模型名
            d_llm: LLM隐藏维度, 不填则从 KNOWN_DIMS 自动查找
            max_seq_len: prompt最大token长度, tokenizer会截断到此长度
            use_reprogramming: 是否使用 ReprogrammingLayer
            device: "cuda" 或 "cpu"
        """
        super().__init__()
        self.model_name = model_name
        self.d_llm = d_llm or self.KNOWN_DIMS.get(model_name)
        self.max_seq_len = max_seq_len
        self.use_reprogramming = use_reprogramming
        self.device = device

        # 如果查表失败, 尝试从本地 config.json 读取
        if self.d_llm is None:
            import os, json
            config_path = os.path.join(model_name, "config.json")
            if os.path.isfile(config_path):
                with open(config_path, "r") as f:
                    cfg = json.load(f)
                self.d_llm = cfg.get("hidden_size")

        if self.d_llm is None:
            raise ValueError(
                f"无法自动确定 {model_name} 的隐藏维度, "
                f"请手动传入 d_llm 参数。已知模型: {list(self.KNOWN_DIMS.keys())}"
            )

        # Reprogramming layer (可训练)
        if use_reprogramming:
            self.reprogramming = ReprogrammingLayer(self.d_llm, max_seq_len)

        # LLM 和 tokenizer 在 load_model() 中加载
        self.llm = None
        self.tokenizer = None
        self._loaded = False

    def load_model(self):
        """
        加载LLM和tokenizer, 冻结LLM全部参数。

        需要安装: pip install transformers accelerate

        首次调用会从 HuggingFace 下载模型权重。
        Qwen2-1.5B 约 3GB, Llama-2-7B 约 13GB。
        """
        from transformers import AutoModel, AutoTokenizer

        print(f"加载 {self.model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.llm = AutoModel.from_pretrained(
            self.model_name, trust_remote_code=True
        ).to(self.device)

        # 确保有 pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 冻结LLM全部参数
        for param in self.llm.parameters():
            param.requires_grad = False
        self.llm.eval()

        # 自动检测 d_llm
        if self.d_llm is None:
            self.d_llm = self.llm.config.hidden_size

        self._loaded = True
        n_params = sum(p.numel() for p in self.llm.parameters())
        print(f"  模型加载完成: {n_params / 1e6:.0f}M 参数, d_llm={self.d_llm}, 已冻结")

    def load_external(self, llm, tokenizer):
        """
        接入外部已加载的LLM和tokenizer, 不自己加载。
        用于: 你已经在别处加载了模型, 不想重复加载。

        Args:
            llm: HuggingFace AutoModel 实例
            tokenizer: HuggingFace tokenizer 实例
        """
        self.llm = llm
        self.tokenizer = tokenizer
        self.d_llm = llm.config.hidden_size

        for param in self.llm.parameters():
            param.requires_grad = False
        self.llm.eval()

        self._loaded = True

    def tokenize(self, prompts: List[str]) -> Dict[str, torch.Tensor]:
        """
        将文本列表转为 token_ids 和 attention_mask。

        Args:
            prompts: List[str], 长度 B
        Returns:
            {"input_ids": (B, L), "attention_mask": (B, L)}
        """
        assert self._loaded, "先调用 load_model() 或 load_external()"
        encoded = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in encoded.items()}

    def encode(self, prompts: List[str]) -> torch.Tensor:
        """
        文本 → H_llm。一步到位的接口。

        Args:
            prompts: List[str], 长度 B
        Returns:
            H_llm: (B, L, d_llm)
        """
        tokens = self.tokenize(prompts)
        return self.forward(tokens["input_ids"], tokens["attention_mask"])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        token_ids → LLM → H_llm

        Args:
            input_ids: (B, L)
            attention_mask: (B, L)
        Returns:
            H_llm: (B, L, d_llm)

        内部流程:
            input_ids → LLM.embed_tokens → token_embeddings (B, L, d_llm)
                      → [可选] + ReprogrammingLayer
                      → LLM transformer layers (全部冻结)
                      → last_hidden_state (B, L, d_llm)
        """
        assert self._loaded, "先调用 load_model() 或 load_external()"

        with torch.no_grad():
            if self.use_reprogramming and hasattr(self.llm, "get_input_embeddings"):
                # 取出原始token嵌入
                embed_layer = self.llm.get_input_embeddings()
                token_embeddings = embed_layer(input_ids)  # (B, L, d_llm), 可能是bfloat16

                # 加上可学习的 reprogramming 偏移
                # reprogramming 参数是 float32, 需要对齐到 LLM 的 dtype
                token_embeddings = token_embeddings + self.reprogramming.reprogram_embeddings[:, :token_embeddings.size(1), :].to(token_embeddings.dtype)

                # 用修改后的嵌入替代原始嵌入跑LLM
                outputs = self.llm(
                    inputs_embeds=token_embeddings,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                )
            else:
                # 不用reprogramming, 直接跑
                outputs = self.llm(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                )

        return outputs.last_hidden_state.float()  # (B, L, d_llm), 确保float32




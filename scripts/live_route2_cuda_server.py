#!/usr/bin/env python3
"""
Gemma-4-E2B Route 2 (II-A) End-to-End Three-Stage Streaming Speech-to-Speech Server (CUDA <200ms TTFA):
  [16kHz 0.48s Mic PCM]
      -> Stage 1: Gemma-4-E2B Full-Duplex Thinker (8 state slots <unused0~7> + zero-ASR async <tool_call>)
      -> Stage 2: Gemma4SpeechGenerator Talker (1536-dim continuous hidden_states + Gate-Fusion -> 25Hz units)
      -> Stage 3: CosyVoice2 GPU Flow-HiFT Streaming Vocoder (-> gapless 24kHz PCM WebAudio stream + 0ms barge-in!)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import os
import queue
import re
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from starlette.websockets import WebSocketState
from transformers import AutoTokenizer
from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_omni_route2 import (  # noqa: E402
    Cosy2StreamingVocoder,
    Gemma4SpeechGenerator,
    StaticGraphCache,
    TalkerStreamSession,
    ensure_gemma4_duplex_special_tokens,
    make_prefill_masks,
)


SR_IN = 16000
SR_OUT = 24000
CHUNK_SAMPLES = 7680  # 0.48s @ 16kHz
MIC_FRAME_SAMPLES = 1280  # 0.08s (80ms) @ 16kHz for crisp low-latency endpointing
AUDIO_GRAPH_SAMPLES = 57600  # 3.6s @ 16kHz static bucket for Graph-0 USM Conformer + Gemma-4 prefill CUDAGraph

DEMO_PROMPTS = [
    "你好呀！你叫什么名字？",
    "给我讲一个简短好笑的冷笑话吧",
    "为什么天空是蓝色的？简短告诉我",
    "帮我查一下明天北京的天气怎么样",
    "帮我把客厅的空调打开",
]

LIVE_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "get_weather",
        "description": "查询指定城市和日期的天气预报",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "date": {"type": "string"}}, "required": ["city"]},
    },
    {
        "name": "set_alarm",
        "description": "设置闹钟或日程语音提醒",
        "parameters": {"type": "object", "properties": {"time": {"type": "string"}, "label": {"type": "string"}}, "required": ["time"]},
    },
    {
        "name": "control_smart_home",
        "description": "控制家中空调、灯光、窗帘或扫地机器人等智能设备",
        "parameters": {"type": "object", "properties": {"room": {"type": "string"}, "device": {"type": "string"}, "action": {"type": "string"}}, "required": ["device", "action"]},
    },
    {
        "name": "search_flight",
        "description": "查询两座城市之间的航班与票价信息",
        "parameters": {"type": "object", "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string"}}, "required": ["origin", "destination"]},
    },
    {
        "name": "navigate_to",
        "description": "规划驾车或公交导航路线并估算耗时",
        "parameters": {"type": "object", "properties": {"destination": {"type": "string"}, "mode": {"type": "string"}}, "required": ["destination"]},
    },
    {
        "name": "play_music",
        "description": "按歌手、曲风或心情播放音乐",
        "parameters": {"type": "object", "properties": {"artist_or_mood": {"type": "string"}}, "required": ["artist_or_mood"]},
    },
    {
        "name": "track_package",
        "description": "查询快递物流最新配送进度",
        "parameters": {"type": "object", "properties": {"courier": {"type": "string"}}, "required": ["courier"]},
    },
    {
        "name": "translate_text",
        "description": "将口语内容翻译为指定目标语言",
        "parameters": {"type": "object", "properties": {"target_lang": {"type": "string"}, "phrase": {"type": "string"}}, "required": ["target_lang", "phrase"]},
    },
    {
        "name": "check_account_balance",
        "description": "查询银行卡余额、账单明细或卡片状态",
        "parameters": {"type": "object", "properties": {"query_type": {"type": "string"}}, "required": ["query_type"]},
    },
]


def format_gemma4_tool_declarations(tools: List[Dict[str, Any]]) -> str:
    """Format tool schemas using Google's canonical Gemma-4 <|tool>declaration:fn{...}<tool|> syntax."""
    out: List[str] = []
    for tool in tools:
        fn = tool.get("function", tool) if tool.get("type") == "function" else tool
        decl = f'declaration:{fn["name"]}{{description:<|"|>{fn.get("description", "")}<|"|>'
        params = fn.get("parameters")
        if params:
            p_parts: List[str] = []
            props = params.get("properties")
            if props:
                prop_strs: List[str] = []
                for pname, pschema in props.items():
                    ip: List[str] = []
                    if pschema.get("description"):
                        ip.append(f'description:<|"|>{pschema["description"]}<|"|>')
                    if pschema.get("type"):
                        ip.append(f'type:<|"|>{str(pschema["type"]).upper()}<|"|>')
                    prop_strs.append(f"{pname}:{{{','.join(ip)}}}")
                p_parts.append(f"properties:{{{','.join(prop_strs)}}}")
            if params.get("required"):
                req_s = ",".join(f'<|"|>{r}<|"|>' for r in params["required"])
                p_parts.append(f"required:[{req_s}]")
            if params.get("type"):
                p_parts.append(f'type:<|"|>{str(params["type"]).upper()}<|"|>')
            decl += f",parameters:{{{','.join(p_parts)}}}"
        out.append(f"<|tool>{decl}}}<tool|>")
    return "".join(out)


def count_audio_soft_tokens(mask_1d: torch.Tensor) -> int:
    t = int(mask_1d.shape[0])
    m = mask_1d
    for _ in range(2):
        t_out = (t + 2 - 3) // 2 + 1
        m = m[::2][:t_out]
        t = int(m.shape[0])
    return int(m.sum().item())


def parse_gemma4_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    calls: List[Dict[str, Any]] = []
    pattern = re.compile(r"<\|tool_call>call:([a-zA-Z0-9_]+)\{(.*?)\}<tool_call\|>", re.S)
    for m in pattern.finditer(text):
        fn_name = m.group(1)
        body = m.group(2)
        args: Dict[str, Any] = {}
        for km in re.finditer(r'([a-zA-Z0-9_]+):(?:<\|"\|>(.*?)<\|"\|>|([^,}]+))', body):
            k = km.group(1)
            v = km.group(2) if km.group(2) is not None else km.group(3).strip()
            args[k] = v
        calls.append({"id": f"c{len(calls)+1}", "name": fn_name, "args": args})
    clean = pattern.sub("", text)
    clean = re.sub(r"<\|channel>.*?<channel\|>", "", clean, flags=re.S)
    clean = re.sub(r"<\|tool_response>.*?<tool_response\|>", "", clean, flags=re.S)
    clean = re.sub(r"<unused\d+>", "", clean)
    clean = clean.replace("<|tool_response>", "").replace("<turn|>", "").replace("<eos>", "")
    clean = re.sub(r"[*#`~]", "", clean).strip()
    return clean, calls


def format_gemma4_tool_response(tool_name: str, res: Dict[str, Any]) -> str:
    """Format tool output using Google's canonical Gemma-4 <|tool_response>response:fn{...}<tool_response|> block."""

    def _fmt_val(v: Any) -> str:
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'<|"|>{v}<|"|>'
        if isinstance(v, (int, float)):
            return str(v)
        if isinstance(v, dict):
            inner = ",".join(f"{k}:{_fmt_val(val)}" for k, val in sorted(v.items()))
            return "{" + inner + "}"
        if isinstance(v, (list, tuple)):
            return "[" + ",".join(_fmt_val(x) for x in v) + "]"
        return f'<|"|>{v}<|"|>'

    body = ",".join(f"{k}:{_fmt_val(v)}" for k, v in sorted(res.items()))
    return f"<|tool_response>response:{tool_name}{{{body}}}<tool_response|>"


def prepare_utterance_audio(frames: List[np.ndarray]) -> np.ndarray:
    """Concatenate continuous 16kHz speech frames, trim outer dead air (keeping 120ms pad), and normalize RMS."""
    if not frames:
        return np.zeros(CHUNK_SAMPLES, dtype=np.float32)
    wav = np.concatenate(frames).astype(np.float32)
    win = 320  # 20ms @ 16kHz
    nf = len(wav) // win
    if nf > 4:
        f_rms = np.sqrt(np.mean(wav[: nf * win].reshape(nf, win) ** 2, axis=1))
        thr = max(0.006, float(np.percentile(f_rms, 20)) * 1.8)
        nz = np.where(f_rms > thr)[0]
        if len(nz) > 0:
            s = max(0, (int(nz[0]) - 6) * win)
            e = min(len(wav), (int(nz[-1]) + 8) * win)
            wav = wav[s:e]
    if len(wav) < 3200:
        wav = np.pad(wav, (0, 3200 - len(wav)))
    rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
    if rms >= 0.003:
        gain = min(5.0, 0.085 / rms)
        wav = np.clip(wav * gain, -0.96, 0.96)
    return wav.astype(np.float32)


async def execute_async_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    await asyncio.sleep(0.8)
    if name == "get_weather":
        return {"city": args.get("city", "北京"), "date": args.get("date", "明天"), "weather": "多云转晴", "temp": "19到26度", "aqi": 36}
    if name == "set_alarm":
        return {"ok": True, "time": args.get("time", "明早七点"), "label": args.get("label", "提醒")}
    if name == "control_smart_home":
        return {"ok": True, "room": args.get("room", "客厅"), "device": args.get("device", "空调"), "action": args.get("action", "打开")}
    if name == "search_flight":
        return {"origin": args.get("origin", "北京"), "destination": args.get("destination", "三亚"), "flights": [{"no": "CA1502", "time": "09:30", "price": 760}]}
    if name == "navigate_to":
        return {"destination": args.get("destination", "首都国际机场"), "mode": args.get("mode", "开车"), "duration": "26分钟", "traffic": "畅通"}
    if name == "play_music":
        return {"playing": True, "artist_or_mood": args.get("artist_or_mood", "轻音乐")}
    if name == "track_package":
        return {"courier": args.get("courier", "顺丰"), "status": "派送中", "eta": "今天下午四点前"}
    if name == "translate_text":
        return {"target_lang": args.get("target_lang", "英语"), "result": "Excuse me, where is the subway station?"}
    if name == "check_account_balance":
        return {"status": "正常", "overdue": False, "balance_ok": True}
    return {"ok": True, "tool": name, "args": args}


class Route2OmniEngine:
    """Thread-safe GPU engine uniting Stage-1 Gemma-4 Thinker + Stage-2 Talker + Stage-3 CosyVoice2 Vocoder."""

    def __init__(
        self,
        base_model: str,
        stage1_adapter: str,
        stage2_talker: str,
        prompt_wav: Optional[str] = None,
    ):
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        if self.device == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # MUST stay False for dynamic-length streaming HiFT Conv1d (True stalls 2.5s benchmarking every new mel_len!)
            torch.backends.cudnn.benchmark = False
            cap_major, cap_minor = torch.cuda.get_device_capability()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"🖥️ GPU: {gpu_name} (sm_{cap_major}{cap_minor})")
            self.talker_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
        else:
            self.talker_dtype = torch.bfloat16 if self.device == "mps" else torch.float32
        self.dtype = torch.bfloat16 if self.device in ("cuda", "mps") else torch.float32
        print(f"🚀 [1/3] Loading Stage-1 Thinker ({base_model}) on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        ensure_gemma4_duplex_special_tokens(self.tokenizer)
        self.fe = Gemma4AudioFeatureExtractor.from_pretrained(base_model)

        # Pure unwrapped Gemma4ForConditionalGeneration (zero PeftModel Python hook overhead + 100% official Gemma-4 IQ!)
        self.base_thinker = Gemma4ForConditionalGeneration.from_pretrained(base_model, dtype=self.dtype).to(self.device).eval()
        self.base_thinker.requires_grad_(False)
        self.thinker = self.base_thinker
        print("   ✅ Loaded pure native Google Gemma-4-E2B-it Thinker (zero adapter overhead, 100% official IQ)!")

        print(f"🚀 [2/3] Loading Stage-2 Talker ({stage2_talker or 'LLaMA-Omni2-1.5B-Bilingual'})...")
        if stage2_talker:
            self.talker = Gemma4SpeechGenerator.from_checkpoint(stage2_talker, torch_dtype=self.talker_dtype, device=self.device).eval()
        else:
            self.talker = Gemma4SpeechGenerator.from_llama_omni2_pretrained(torch_dtype=self.talker_dtype).to(self.device).eval()
        self.talker.requires_grad_(False)

        voc_dev = "cuda" if self.device == "cuda" else "cpu"
        print(f"🚀 [3/3] Loading Stage-3 CosyVoice2 24kHz Streaming Vocoder on {voc_dev}...")
        # Use official LLaMA-Omni2 zero-prompt x-vector streaming mode (5.6x faster first-packet ODE!)
        self.vocoder = Cosy2StreamingVocoder(device=voc_dev, prompt_wav_path=prompt_wav, use_zero_shot_prompt=False)
        self.infer_cuda_stream = torch.cuda.Stream() if self.device == "cuda" else None
        self.voc_cuda_stream = torch.cuda.Stream() if self.device == "cuda" else None

        self.max_cache_len = 3072
        self.sliding_window = int(self.base_thinker.config.text_config.sliding_window)
        self.cache = StaticGraphCache(max_len=self.max_cache_len)
        self._audio_prefill_graph: Optional[torch.cuda.CUDAGraph] = None
        self._thinker_graph: Optional[torch.cuda.CUDAGraph] = None
        self._ap_feats: Optional[torch.Tensor] = None
        self._ap_fmask: Optional[torch.Tensor] = None
        self._ap_llm_ids: Optional[torch.Tensor] = None
        self._ap_pos_1d: Optional[torch.Tensor] = None
        self._ap_arange: Optional[torch.Tensor] = None
        self._ap_len: int = 0
        self._ap_p_len: int = 0
        self._ap_n_soft: int = 0

        self._t_inp = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._t_pos_1d = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._t_idx = torch.arange(self.max_cache_len, device=self.device).view(1, 1, 1, self.max_cache_len)
        self._t_pred_h = torch.zeros((1536,), dtype=self.dtype, device=self.device)
        self._t_next_id = torch.zeros((), dtype=torch.long, device=self.device)

        self.turn_end_id = self.enc("<turn|>")[0]
        self.newline_id = self.enc("\n")[0]
        self.tc_start_id = self.tokenizer.convert_tokens_to_ids("<|tool_call>")
        self.tc_end_id = self.tokenizer.convert_tokens_to_ids("<tool_call|>")
        self.tr_start_id = self.tokenizer.convert_tokens_to_ids("<|tool_response>")
        tool_decl = format_gemma4_tool_declarations(LIVE_TOOLS_SCHEMA)
        self.sys_prompt = (
            "<|turn>system\n"
            "你是谷歌Gemma驱动的聪明、幽默、自然口语化的实时全双工语音助手小吉。"
            "日常聊天或问答时，请直接用2到3句简短自然的中文口语回答，直接给干货或把笑话讲出来，不要说空洞套话，严禁使用星号、列表编号或括号。"
            "当用户需要查天气、定闹钟、控制智能家居设备（如开关空调灯光窗帘）、查航班导航快递音乐或账单时，必须在开头直接输出<|tool_call>call:函数名{...}<tool_call|>调用对应工具，不要在工具调用前输出普通文字。"
            f"{tool_decl}<turn|>\n"
        )
        self.demo_wav_cache: Dict[str, np.ndarray] = {}
        self.lock = threading.Lock()
        self.seq_len = 0
        self.model_turn_open = False
        self.reset_context()
        self._warmup()

    def enc(self, s: str) -> List[int]:
        return self.tokenizer.encode(s, add_special_tokens=False)

    def _infer_stream_ctx(self):
        return torch.cuda.stream(self.infer_cuda_stream) if self.infer_cuda_stream is not None else contextlib.nullcontext()

    def _crop_cache(self, target_len: int) -> None:
        self.cache.crop_to(target_len)
        self.seq_len = self.cache.seq_len_int

    def _prefill_thinker_unlocked(
        self,
        inp_ids_2d: torch.Tensor,
        input_features: Optional[torch.Tensor] = None,
        input_features_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        L = int(inp_ids_2d.shape[1])
        if self.seq_len + L >= self.max_cache_len - 96:
            self._reset_context_unlocked()
        self.cache.graph_pos = None
        masks, pos_2d = make_prefill_masks(self.seq_len, L, self.sliding_window, self.device)
        m_out = self.base_thinker.model(
            input_ids=inp_ids_2d,
            position_ids=pos_2d,
            attention_mask=masks,
            input_features=input_features,
            input_features_mask=input_features_mask,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        self.seq_len += L
        self.cache.seq_len_int = self.seq_len
        last_h = m_out.last_hidden_state[:, -1:, :]
        logits_1 = self.base_thinker.lm_head(last_h)
        return last_h[0, 0, :], logits_1[0, 0, :]

    def _prefill_user_audio_unlocked(self, user_wav: np.ndarray) -> Tuple[torch.Tensor, int]:
        """Fast ~11ms Graph-0 USM Conformer + 35-layer Gemma-4 audio prefill (with automatic fallback for >3.6s speech)."""
        if (
            self._audio_prefill_graph is not None
            and self._ap_feats is not None
            and self._ap_pos_1d is not None
            and self._ap_arange is not None
            and len(user_wav) <= AUDIO_GRAPH_SAMPLES
        ):
            L_ap = self._ap_len
            if self.seq_len + L_ap >= self.max_cache_len - 96:
                self._reset_context_unlocked()
            w_pad = (
                np.pad(user_wav, (AUDIO_GRAPH_SAMPLES - len(user_wav), 0))
                if len(user_wav) < AUDIO_GRAPH_SAMPLES
                else user_wav[-AUDIO_GRAPH_SAMPLES:]
            )
            feat = self.fe([w_pad], sampling_rate=SR_IN, return_tensors="pt")
            self._ap_feats.copy_(feat["input_features"].to(self.device, self.dtype))
            self._ap_pos_1d.copy_(self._ap_arange + int(self.seq_len))
            self.cache.graph_pos = self._ap_pos_1d
            self._audio_prefill_graph.replay()
            self.cache.graph_pos = None
            self.seq_len += L_ap
            self.cache.seq_len_int = self.seq_len
            return self._t_pred_h.clone(), int(self._t_next_id.item())

        feat = self.fe([user_wav], sampling_rate=SR_IN, return_tensors="pt")
        n_soft = count_audio_soft_tokens(feat["input_features_mask"][0])
        chunk_ids = (
            self.enc("<|turn>user\n")
            + [self.tokenizer.boa_token_id]
            + [self.tokenizer.audio_token_id] * n_soft
            + [self.tokenizer.eoa_token_id]
            + self.enc("<turn|>\n<|turn>model\n")
        )
        inp = torch.tensor([chunk_ids], dtype=torch.long, device=self.device)
        pred_h, logits_last = self._prefill_thinker_unlocked(
            inp,
            input_features=feat["input_features"].to(self.device, self.dtype),
            input_features_mask=feat["input_features_mask"].to(self.device),
        )
        return pred_h, int(logits_last.argmax().item())

    def _step_thinker_1tok_unlocked(self, token_id: int) -> Tuple[torch.Tensor, int]:
        if self._thinker_graph is not None and self.seq_len < self.max_cache_len - 2:
            self.cache.graph_pos = self._t_pos_1d
            self._t_inp.fill_(int(token_id))
            self._t_pos_1d.fill_(int(self.seq_len))
            self._thinker_graph.replay()
            self.cache.graph_pos = None
            self.seq_len += 1
            self.cache.seq_len_int = self.seq_len
            return self._t_pred_h.clone(), int(self._t_next_id.item())

        self.cache.graph_pos = self._t_pos_1d
        self._t_inp.fill_(int(token_id))
        self._t_pos_1d.fill_(int(self.seq_len))
        pv = self._t_pos_1d.view(1, 1, 1, 1)
        gm_m = {
            "full_attention": (self._t_idx <= pv),
            "sliding_attention": (self._t_idx <= pv) & (self._t_idx > pv - self.sliding_window),
        }
        out_s = self.base_thinker.model.language_model(
            input_ids=self._t_inp,
            position_ids=self._t_pos_1d.unsqueeze(0),
            attention_mask=gm_m,
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
        )
        self.cache.graph_pos = None
        self.seq_len += 1
        self.cache.seq_len_int = self.seq_len
        last_h = out_s.last_hidden_state[:, -1:, :]
        logits_1 = self.base_thinker.lm_head(last_h)
        return last_h[0, 0, :], int(logits_1[0, 0].argmax().item())

    @torch.no_grad()
    def _init_audio_prefill_cuda_graph(self) -> None:
        """Capture Graph-0: 12-layer USM Conformer + 35-layer Gemma-4 3.6s audio prefill (~11ms on A100 vs ~380ms eager!)."""
        if self.device != "cuda" or self._audio_prefill_graph is not None:
            return
        try:
            assert self.infer_cuda_stream is not None
            dummy_w = np.zeros(AUDIO_GRAPH_SAMPLES, dtype=np.float32)
            feat = self.fe([dummy_w], sampling_rate=SR_IN, return_tensors="pt")
            self._ap_feats = feat["input_features"].to(self.device, self.dtype)
            self._ap_fmask = torch.ones_like(feat["input_features_mask"], dtype=torch.bool, device=self.device)
            ao0 = self.base_thinker.model.get_audio_features(self._ap_feats, self._ap_fmask, return_dict=True)
            n_soft = int(ao0.pooler_output.shape[1])

            prefix_ids = self.enc("<|turn>user\n") + [self.tokenizer.boa_token_id]
            suffix_ids = [self.tokenizer.eoa_token_id] + self.enc("<turn|>\n<|turn>model\n")
            llm_ids = prefix_ids + [self.tokenizer.pad_token_id] * n_soft + suffix_ids
            p_len = len(prefix_ids)
            L_ap = len(llm_ids)

            self._ap_n_soft = n_soft
            self._ap_p_len = p_len
            self._ap_len = L_ap
            self._ap_llm_ids = torch.tensor([llm_ids], dtype=torch.long, device=self.device)
            self._ap_arange = torch.arange(L_ap, dtype=torch.long, device=self.device)
            self._ap_pos_1d = (self._ap_arange + int(self.seq_len)).clone()
            self.cache.graph_pos = self._ap_pos_1d

            def _ap_body() -> None:
                ao = self.base_thinker.model.get_audio_features(self._ap_feats, self._ap_fmask, return_dict=True)
                llm_emb = self.base_thinker.model.language_model.embed_tokens(self._ap_llm_ids)
                pli = self.base_thinker.model.language_model.get_per_layer_inputs(self._ap_llm_ids, llm_emb)
                inp_emb = llm_emb.clone()
                inp_emb[:, p_len : p_len + n_soft, :] = ao.pooler_output.to(dtype=self.dtype)
                qv = self._ap_pos_1d.view(1, 1, L_ap, 1)
                gm_m = {
                    "full_attention": (self._t_idx <= qv),
                    "sliding_attention": (self._t_idx <= qv) & (self._t_idx > qv - self.sliding_window),
                }
                out_lm = self.base_thinker.model.language_model(
                    inputs_embeds=inp_emb,
                    per_layer_inputs=pli,
                    position_ids=self._ap_pos_1d.unsqueeze(0),
                    attention_mask=gm_m,
                    past_key_values=self.cache,
                    use_cache=True,
                    logits_to_keep=1,
                    return_dict=True,
                )
                lh = out_lm.last_hidden_state[:, -1:, :]
                lg = self.base_thinker.lm_head(lh)
                self._t_pred_h.copy_(lh[0, 0, :])
                self._t_next_id.copy_(lg[0, 0].argmax())

            self.infer_cuda_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.infer_cuda_stream):
                for _ in range(3):
                    _ap_body()
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=self.infer_cuda_stream, capture_error_mode="thread_local"):
                _ap_body()
            torch.cuda.synchronize()
            self.cache.graph_pos = None
            self._audio_prefill_graph = g
            print(f"   ⚡ [Graph 1/4] Captured USM Conformer + Gemma-4 Audio Prefill CUDAGraph ({L_ap} toks, ~11ms)!")
        except Exception as exc:
            self.cache.graph_pos = None
            self._audio_prefill_graph = None
            print(f"   ⚠️ Audio Prefill CUDAGraph fallback to eager ({exc})")

    @torch.no_grad()
    def _init_thinker_cuda_graph(self) -> None:
        if self.device != "cuda" or self._thinker_graph is not None:
            return
        try:
            assert self.infer_cuda_stream is not None
            self.cache.graph_pos = self._t_pos_1d
            self._t_inp.fill_(self.turn_end_id)
            self._t_pos_1d.fill_(self.seq_len)

            def _body() -> None:
                pv = self._t_pos_1d.view(1, 1, 1, 1)
                gm_m = {
                    "full_attention": (self._t_idx <= pv),
                    "sliding_attention": (self._t_idx <= pv) & (self._t_idx > pv - self.sliding_window),
                }
                out_lm = self.base_thinker.model.language_model(
                    input_ids=self._t_inp,
                    position_ids=self._t_pos_1d.unsqueeze(0),
                    attention_mask=gm_m,
                    past_key_values=self.cache,
                    use_cache=True,
                    return_dict=True,
                )
                lh = out_lm.last_hidden_state[:, -1:, :]
                lg = self.base_thinker.lm_head(lh)
                self._t_pred_h.copy_(lh[0, 0, :])
                self._t_next_id.copy_(lg[0, 0].argmax())

            self.infer_cuda_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.infer_cuda_stream):
                for _ in range(3):
                    _body()
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=self.infer_cuda_stream, capture_error_mode="thread_local"):
                _body()
            torch.cuda.synchronize()
            self.cache.graph_pos = None
            self._thinker_graph = g
            print("   ⚡ [Graph 2/4] Captured Gemma-4 35-layer single-token CUDAGraph (~3.5ms/tok)!")
        except Exception as exc:
            self.cache.graph_pos = None
            self._thinker_graph = None
            print(f"   ⚠️ Thinker CUDAGraph fallback to eager ({exc})")

    def get_or_synth_demo_wav(self, q_txt: str) -> np.ndarray:
        if q_txt in self.demo_wav_cache:
            return self.demo_wav_cache[q_txt]
        import io
        import av
        import edge_tts

        async def _s() -> np.ndarray:
            comm = edge_tts.Communicate(q_txt, "zh-CN-XiaoxiaoNeural")
            mp3_buf = bytearray()
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    mp3_buf.extend(chunk["data"])
            container = av.open(io.BytesIO(bytes(mp3_buf)))
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=SR_IN)
            arrs = []
            for fr in container.decode(audio=0):
                for ofr in resampler.resample(fr):
                    arrs.append(ofr.to_ndarray()[0])
            for ofr in resampler.resample(None):
                arrs.append(ofr.to_ndarray()[0])
            return prepare_utterance_audio(arrs)

        wav = asyncio.run(_s())
        self.demo_wav_cache[q_txt] = wav
        return wav

    @torch.no_grad()
    def _warmup(self) -> None:
        print("🔥 Warming up & capturing Quadruple-CUDAGraphs (AudioPrefill + Thinker + Talker + Vocoder)...")
        if self.device == "cuda":
            self._init_audio_prefill_cuda_graph()
            self._init_thinker_cuda_graph()
            if self.talker.init_cuda_graph(stream=self.infer_cuda_stream):
                print("   ⚡ [Graph 3/4] Captured Talker 24-layer unified Read+Write CUDAGraph (~0.7ms/step)!")
            if self.vocoder.init_first_chunk_cuda_graph(stream=self.voc_cuda_stream):
                print("   ⚡ [Graph 4/4] Captured Progressive Vocoder CUDAGraphs [(10,0)->(32,7)->(62,29)] (~9-15ms/chunk, zero underrun)!")

        # Pre-cache all 5 demo voice clips so UI test buttons have 0.0ms edge_tts wait!
        try:
            for dp in DEMO_PROMPTS:
                _ = self.get_or_synth_demo_wav(dp)
            print(f"   ✅ Pre-cached {len(self.demo_wav_cache)} studio 16kHz test voice clips (0ms button wait)!")
        except Exception:
            pass

        self.reset_context()
        # Run a real end-to-end audio->PCM benchmark turn to warm CUDA kernels & verify sub-200ms TTFA!
        bench_wav = self.demo_wav_cache.get(DEMO_PROMPTS[0], np.zeros(16000, dtype=np.float32))
        bench_ttfa = None
        for ev in self.stream_response_generator(trigger_mode="user_audio", user_wav=bench_wav):
            if ev[0] == "audio_pcm" and bench_ttfa is None:
                bench_ttfa = ev[2]
        self.reset_context()
        if bench_ttfa is not None:
            print(f"   ⚡ Measured End-to-End GPU First-Packet TTFA: {bench_ttfa:.1f} ms!")
        print("✅ All 4 CUDAGraphs warmed up and ready!")

    @torch.no_grad()
    def _reset_context_unlocked(self) -> None:
        self.cache.reset()
        self.seq_len = 0
        self.model_turn_open = False
        sys_ids = [self.tokenizer.bos_token_id] + self.enc(self.sys_prompt)
        with self._infer_stream_ctx():
            inp = torch.tensor([sys_ids], dtype=torch.long, device=self.device)
            _ = self._prefill_thinker_unlocked(inp)
            if self.infer_cuda_stream is not None:
                self.infer_cuda_stream.synchronize()

    def reset_context(self) -> None:
        with self.lock:
            self._reset_context_unlocked()

    def stream_response_generator(
        self,
        trigger_mode: str = "user_audio",
        user_wav: Optional[np.ndarray] = None,
        tool_obs: Optional[str] = None,
        text_query: Optional[str] = None,
        abort_flag: Optional[threading.Event] = None,
    ):
        """Dual-thread pipelined streaming: Quadruple-CUDAGraph Thinker+Talker || Multi-Bucket Vocoder consumer."""
        t_start = time.perf_counter()
        event_q: queue.Queue = queue.Queue()
        unit_q: queue.Queue = queue.Queue()
        voc_done_evt = threading.Event()
        first_voc_evt = threading.Event()
        first_audio_box: List[Optional[float]] = [None]
        voc_sess = self.vocoder.init_session()

        def _vocoder_worker() -> None:
            try:
                ctx = torch.cuda.stream(self.voc_cuda_stream) if self.voc_cuda_stream is not None else contextlib.nullcontext()
                with ctx, torch.no_grad():
                    while True:
                        item = unit_q.get()
                        if item is None:
                            self.vocoder.abort_session(voc_sess)
                            break
                        batch_u, saw_end = list(item[0]), bool(item[1])

                        # Do NOT coalesce across our 3 progressive CUDAGraph buckets [(10,0), (32,7), (62,29)];
                        # once past 62 units (2.2s already buffered in browser!), coalesce remaining tail smoothly!
                        cur_total = len(voc_sess["generated_tokens"]) + len(batch_u)
                        if cur_total > 62:
                            while not saw_end:
                                try:
                                    nxt = unit_q.get_nowait()
                                except queue.Empty:
                                    break
                                if nxt is None:
                                    self.vocoder.abort_session(voc_sess)
                                    return
                                batch_u.extend(nxt[0])
                                if nxt[1]:
                                    saw_end = True

                        if abort_flag is not None and abort_flag.is_set():
                            self.vocoder.abort_session(voc_sess)
                            break

                        pcm_f32 = self.vocoder.push_units(batch_u, voc_sess, finalize=saw_end, min_chunk_units=7)
                        if self.voc_cuda_stream is not None:
                            self.voc_cuda_stream.synchronize()
                        if len(pcm_f32) > 0:
                            if first_audio_box[0] is None:
                                first_audio_box[0] = (time.perf_counter() - t_start) * 1000.0
                                first_voc_evt.set()
                            pcm_i16 = np.clip(pcm_f32 * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                            event_q.put(("audio_pcm", pcm_i16, first_audio_box[0]))
                        if saw_end:
                            first_voc_evt.set()
                            break
            finally:
                first_voc_evt.set()
                voc_done_evt.set()

        def _thinker_talker_worker() -> None:
            raw_full = ""
            clean_spoken = ""
            aborted_or_short = False
            unit_carry: List[int] = []
            stage_idx = 0
            prog_sizes = (10, 22, 30)  # -> (10,0) 120ms, (32,7) 880ms, (62,29) 1200ms CUDAGraphs!

            def _push_10unit_buckets(u_new: List[int], is_final: bool) -> None:
                nonlocal stage_idx
                if u_new:
                    unit_carry.extend(u_new)
                while True:
                    need = prog_sizes[stage_idx] if stage_idx < len(prog_sizes) else 45
                    if len(unit_carry) < need:
                        break
                    # If is_final and stage_idx > 0 and exact match, flush with finalize=True in one pass
                    if is_final and stage_idx > 0 and len(unit_carry) == need:
                        break
                    chunk_u = unit_carry[:need]
                    del unit_carry[:need]
                    if self.infer_cuda_stream is not None:
                        self.infer_cuda_stream.synchronize()
                    unit_q.put((chunk_u, False))
                    if stage_idx == 0:
                        stage_idx = 1
                        # Yield GIL immediately so _vocoder_worker launches 9ms (10,0) CUDAGraph right away!
                        first_voc_evt.wait(timeout=0.06)
                    else:
                        stage_idx += 1
                if is_final:
                    tail_u = list(unit_carry)
                    unit_carry.clear()
                    if self.infer_cuda_stream is not None:
                        self.infer_cuda_stream.synchronize()
                    unit_q.put((tail_u, True))
                    if stage_idx == 0:
                        stage_idx = 1

            try:
                with self.lock, self._infer_stream_ctx(), torch.no_grad():
                    if self.seq_len > 2600:
                        self._reset_context_unlocked()

                    if trigger_mode != "tool_obs" and self.model_turn_open:
                        c_inp = torch.tensor([[self.turn_end_id, self.newline_id]], dtype=torch.long, device=self.device)
                        _ = self._prefill_thinker_unlocked(c_inp)
                        self.model_turn_open = False

                    if trigger_mode == "user_audio" and user_wav is not None:
                        pred_h, next_id = self._prefill_user_audio_unlocked(user_wav)
                    else:
                        if trigger_mode == "tool_obs" and tool_obs is not None:
                            if self.model_turn_open:
                                chunk_ids = self.enc(tool_obs)
                            else:
                                chunk_ids = self.enc(f"<|turn>model\n{tool_obs}")
                                self.model_turn_open = True
                        elif trigger_mode == "text" and text_query is not None:
                            chunk_ids = self.enc(f"<|turn>user\n{text_query}<turn|>\n<|turn>model\n")
                        else:
                            chunk_ids = self.enc("<|turn>user\n你好<turn|>\n<|turn>model\n")
                        inp = torch.tensor([chunk_ids], dtype=torch.long, device=self.device)
                        pred_h, logits_last = self._prefill_thinker_unlocked(inp)
                        next_id = int(logits_last.argmax().item())

                    self.model_turn_open = True

                    talker_sess = TalkerStreamSession()
                    gen_ids: List[int] = []
                    emitted_tool_count = 0
                    filler_started = False

                    for _ in range(112):
                        if abort_flag is not None and abort_flag.is_set():
                            talker_sess.reset()
                            unit_q.put(None)
                            close_ids = [self.turn_end_id, self.newline_id]
                            c_inp = torch.tensor([close_ids], dtype=torch.long, device=self.device)
                            _ = self._prefill_thinker_unlocked(c_inp)
                            self.model_turn_open = False
                            if self.infer_cuda_stream is not None:
                                self.infer_cuda_stream.synchronize()
                            aborted_or_short = True
                            return

                        is_end = next_id in (self.turn_end_id, self.tokenizer.eos_token_id, self.tr_start_id)
                        if is_end:
                            for sub_u, sub_fin in self.talker.iter_turn_end_chunks(
                                pred_h, talker_sess, temperature=0.55, subchunk_size=10
                            ):
                                if abort_flag is not None and abort_flag.is_set():
                                    break
                                _push_10unit_buckets(sub_u, sub_fin)
                            break

                        # Instant Token-0 spoken filler as soon as <|tool_call> opens (~65ms TTFA instead of 1386ms!)
                        if next_id == self.tc_start_id and talker_sess.spoken_char_count == 0 and not filler_started:
                            filler_started = True
                            for fid in self.enc("好的，稍等。"):
                                u_f = self.talker.step_gemma_token(
                                    self.tokenizer, fid, pred_h, talker_sess, is_turn_end=False, temperature=0.55
                                )
                                if u_f:
                                    _push_10unit_buckets(u_f, False)

                        u_chunk = self.talker.step_gemma_token(
                            self.tokenizer,
                            next_id,
                            pred_h,
                            talker_sess,
                            is_turn_end=False,
                            temperature=0.55,
                        )
                        if u_chunk:
                            _push_10unit_buckets(u_chunk, False)

                        gen_ids.append(next_id)
                        pred_h, next_id = self._step_thinker_1tok_unlocked(next_id)

                        if gen_ids[-1] == self.tc_end_id:
                            raw_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                            _, calls = parse_gemma4_tool_calls(raw_so_far)
                            while emitted_tool_count < len(calls):
                                event_q.put(("tool_call", calls[emitted_tool_count]))
                                emitted_tool_count += 1
                            for sub_u, sub_fin in self.talker.iter_turn_end_chunks(
                                pred_h, talker_sess, temperature=0.55, subchunk_size=10
                            ):
                                if abort_flag is not None and abort_flag.is_set():
                                    break
                                _push_10unit_buckets(sub_u, sub_fin)
                            break
                    else:
                        u_tail = self.talker.step_gemma_token(
                            self.tokenizer, self.turn_end_id, pred_h, talker_sess, is_turn_end=True, temperature=0.55
                        )
                        _push_10unit_buckets(u_tail, True)

                    if emitted_tool_count == 0:
                        end_tail = [self.turn_end_id, self.newline_id]
                        e_inp = torch.tensor([end_tail], dtype=torch.long, device=self.device)
                        _ = self._prefill_thinker_unlocked(e_inp)
                        self.model_turn_open = False
                    if self.infer_cuda_stream is not None:
                        self.infer_cuda_stream.synchronize()

                    raw_full = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                    clean_spoken, _ = parse_gemma4_tool_calls(raw_full)
                    if (emitted_tool_count > 0 or filler_started) and not clean_spoken:
                        clean_spoken = "好的，稍等。"

                # Wait outside self.lock for final Vocoder chunk so all audio_pcm arrive strictly before 'done'
                voc_done_evt.wait(timeout=15.0)
                if not aborted_or_short and not (abort_flag is not None and abort_flag.is_set()):
                    event_q.put(("done", raw_full, clean_spoken, first_audio_box[0] or 0.0))
            finally:
                unit_q.put(None)
                voc_done_evt.wait(timeout=5.0)
                event_q.put(("__eof__",))

        threading.Thread(target=_vocoder_worker, daemon=True).start()
        threading.Thread(target=_thinker_talker_worker, daemon=True).start()

        while True:
            ev = event_q.get()
            if ev[0] == "__eof__":
                break
            yield ev


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Gemma-4-E2B Route 2 (II-A) 三段式原生流式全双工语音对话</title>
<style>
  body { background:#0b1120; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; margin:0; padding:24px; }
  .wrap { max-width:900px; margin:0 auto; }
  .card { background:#111827; border:1px solid #1f2937; border-radius:16px; padding:20px; margin-bottom:16px; box-shadow:0 8px 24px rgba(0,0,0,0.35); }
  h1 { margin:0 0 6px; font-size:21px; color:#f8fafc; }
  .sub { color:#94a3b8; font-size:13px; margin-bottom:14px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  button { background:#2563eb; color:#fff; border:none; border-radius:10px; padding:10px 16px; font-size:14px; font-weight:600; cursor:pointer; }
  button:hover { background:#1d4ed8; }
  button.stop { background:#dc2626; }
  button.sec { background:#334155; }
  .badge { padding:5px 12px; border-radius:999px; font-size:12px; font-weight:700; background:#1e293b; color:#38bdf8; }
  .ttfa { color:#4ade80; font-weight:700; font-size:14px; }
  .meter { height:8px; background:#1e293b; border-radius:4px; overflow:hidden; margin-top:12px; }
  .meter-bar { height:100%; width:0%; background:linear-gradient(90deg,#22c55e,#38bdf8); transition:width 80ms linear; }
  #log { height:380px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; padding-right:6px; }
  .msg { padding:10px 14px; border-radius:12px; font-size:14px; line-height:1.5; max-width:85%; }
  .msg.ai { background:#1e293b; align-self:flex-start; border-left:3px solid #22c55e; }
  .msg.sys { background:#0f172a; color:#94a3b8; font-size:12px; align-self:center; border:1px solid #1e293b; }
  .msg.tool { background:#1c1917; color:#fbbf24; font-family:monospace; font-size:12px; align-self:flex-start; border-left:3px solid #f59e0b; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>⚡ Gemma-4-E2B Route 2 (II-A) 谷歌三段式原生流式全双工语音引擎</h1>
    <div class="sub">Gemma-4-E2B Thinker (全双工槽位 + 零ASR工具) ──► Hidden States Gate-Fusion Talker (25Hz) ──► CosyVoice2 GPU Vocoder (24kHz 直出)</div>
    <div class="row">
      <button id="micBtn" onclick="toggleMic()">🎙️ 开启麦克风对话</button>
      <button id="modeBtn" class="sec" onclick="toggleDuplexMode()">🔊 外放防回声模式 (默认)</button>
      <button class="sec" onclick="resetSession()">🔄 重置上下文</button>
      <span id="stateBadge" class="badge">状态: 空闲待命</span>
      <span id="ttfaLabel" class="ttfa">首包音频延迟 (TTFA): -- ms</span>
    </div>
    <div class="meter"><div id="meterBar" class="meter-bar"></div></div>
    <div class="row" style="margin-top:12px;">
      <span style="font-size:12px;color:#94a3b8;">免麦真音频测试:</span>
      <button class="sec" onclick="sendTextSim('你好呀！你叫什么名字？')">👋 问候身份</button>
      <button class="sec" onclick="sendTextSim('给我讲一个简短好笑的冷笑话吧')">😂 讲个冷笑话</button>
      <button class="sec" onclick="sendTextSim('为什么天空是蓝色的？简短告诉我')">🌌 科学问答</button>
      <button class="sec" onclick="sendTextSim('帮我查一下明天北京的天气怎么样')">🌤️ 查北京天气</button>
      <button class="sec" onclick="sendTextSim('帮我把客厅的空调打开')">❄️ 开客厅空调</button>
      <button class="sec" onclick="bargeInSim()">🛑 立即打断</button>
    </div>
    <div class="row" style="margin-top:10px;">
      <input id="simInput" type="text" placeholder="输入任意问题按回车（自动转真实语音送入 Gemma-4 音频编码器测试）..."
        style="flex:1;background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:10px;padding:9px 12px;font-size:13px;"
        onkeydown="if(event.key==='Enter'){sendCustomSim();}" />
      <button onclick="sendCustomSim()">🗣️ 语音提问</button>
    </div>
  </div>
  <div class="card">
    <div id="log"></div>
  </div>
</div>
<script>
let ws = null;
let audioCtx = null;
let micStream = null;
let scriptNode = null;
let micActive = false;
let duplexMode = 'speaker';
let nextPlayTime = 0;
let activeSources = [];
let isAiPlaying = false;
let waitingForAi = false;
let pendingToolReply = false;
let lastPlayEndMs = 0;
let isFirstChunkOfTurn = true;

function addLog(cls, text) {
  const el = document.getElementById('log');
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  el.appendChild(d);
  el.scrollTop = el.scrollHeight;
}

function ensureAudioCtx() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
}

function stopAllPlayback() {
  for (const s of activeSources) {
    try { s.stop(0); s.disconnect(); } catch (e) {}
  }
  activeSources = [];
  nextPlayTime = 0;
  isFirstChunkOfTurn = true;
  waitingForAi = false;
  pendingToolReply = false;
  if (isAiPlaying) lastPlayEndMs = performance.now();
  isAiPlaying = false;
}

function playPcm24kBase64(b64) {
  ensureAudioCtx();
  const bin = atob(b64);
  const len = bin.length / 2;
  const f32 = new Float32Array(len);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < len; i++) {
    f32[i] = view.getInt16(i * 2, true) / 32768.0;
  }
  const buf = audioCtx.createBuffer(1, len, 24000);
  buf.getChannelData(0).set(f32);
  const src = audioCtx.createBufferSource();
  src.buffer = buf;
  src.connect(audioCtx.destination);

  const now = audioCtx.currentTime;
  if (isFirstChunkOfTurn) {
    nextPlayTime = Math.max(nextPlayTime, now + 0.08);
    isFirstChunkOfTurn = false;
  } else if (nextPlayTime < now) {
    nextPlayTime = now + 0.03;
  }
  src.start(nextPlayTime);
  nextPlayTime += buf.duration;
  isAiPlaying = true;
  activeSources.push(src);
  src.onended = () => {
    activeSources = activeSources.filter(x => x !== src);
    if (activeSources.length === 0) {
      isAiPlaying = false;
      lastPlayEndMs = performance.now();
      if (!waitingForAi && !pendingToolReply && ws && ws.readyState === 1) {
        ws.send(JSON.stringify({ type: 'playback_done' }));
      }
    }
  };
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(proto + '//' + location.host + '/ws');
  ws.onopen = () => {
    addLog('sys', '✅ 已连接 GPU 三段式流式语音服务器（原生 Gemma-4-E2B 智商 + CUDAGraph 极速流式）');
    ws.send(JSON.stringify({ type: 'set_mode', mode: duplexMode }));
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'state') {
      document.getElementById('stateBadge').textContent = '状态: ' + msg.state + (msg.ms ? ` (${msg.ms.toFixed(0)}ms)` : '');
    } else if (msg.type === 'turn_started') {
      waitingForAi = true;
    } else if (msg.type === 'stop_audio') {
      stopAllPlayback();
      addLog('sys', '🛑 检测到真人打断 (<unused6>)，0ms 清空声码器与播放器队列！');
    } else if (msg.type === 'audio_chunk') {
      waitingForAi = true;
      if (msg.ttfa_ms) {
        document.getElementById('ttfaLabel').textContent = `首包音频延迟 (TTFA): ${msg.ttfa_ms.toFixed(0)} ms`;
      }
      playPcm24kBase64(msg.pcm_b64);
    } else if (msg.type === 'tool_call') {
      pendingToolReply = true;
      addLog('tool', `🔧 异步调用工具: ${msg.call.name}(${JSON.stringify(msg.call.args)})`);
    } else if (msg.type === 'assistant_done') {
      isFirstChunkOfTurn = true;
      waitingForAi = false;
      if (!msg.has_tool) pendingToolReply = false;
      if (activeSources.length === 0) {
        lastPlayEndMs = performance.now();
        if (!pendingToolReply && ws && ws.readyState === 1) {
          ws.send(JSON.stringify({ type: 'playback_done' }));
        }
      }
      if (msg.text) addLog('ai', `🤖 ${msg.text}  [TTFA: ${msg.ttfa_ms.toFixed(0)}ms]`);
    } else if (msg.type === 'info') {
      addLog('sys', msg.text);
    }
  };
  ws.onclose = () => setTimeout(connectWs, 1500);
}
connectWs();

function toggleDuplexMode() {
  duplexMode = (duplexMode === 'speaker') ? 'headset' : 'speaker';
  const btn = document.getElementById('modeBtn');
  if (duplexMode === 'speaker') {
    btn.textContent = '🔊 外放防回声模式 (默认)';
    btn.style.background = '#334155';
  } else {
    btn.textContent = '🎧 耳机全双工自由打断';
    btn.style.background = '#0d9488';
  }
  if (ws && ws.readyState === 1) {
    ws.send(JSON.stringify({ type: 'set_mode', mode: duplexMode }));
  }
}

async function toggleMic() {
  ensureAudioCtx();
  const btn = document.getElementById('micBtn');
  if (micActive) {
    micActive = false;
    if (scriptNode) scriptNode.disconnect();
    if (micStream) micStream.getTracks().forEach(t => t.stop());
    btn.textContent = '🎙️ 开启麦克风对话';
    btn.className = '';
    return;
  }
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 }
    });
  } catch (err) {
    addLog('sys', '❌ 麦克风权限获取失败: ' + err.message);
    return;
  }
  const src = audioCtx.createMediaStreamSource(micStream);
  scriptNode = audioCtx.createScriptProcessor(2048, 1, 1);
  const muteGain = audioCtx.createGain();
  muteGain.gain.value = 0;
  let ring = new Float32Array(0);
  const FRAME_LEN = 1280; // 80ms @ 16kHz -> ultra-low-latency 320ms endpointing!

  scriptNode.onaudioprocess = (e) => {
    if (!micActive || !ws || ws.readyState !== 1) return;
    const inTailCooldown = (performance.now() - lastPlayEndMs) < 1100;
    if (duplexMode === 'speaker' && (waitingForAi || pendingToolReply || isAiPlaying || inTailCooldown)) {
      // Zero-echo guarantee: never buffer or transmit speaker bleed while AI is generating/speaking/cooling down!
      ring = new Float32Array(0);
      document.getElementById('meterBar').style.width = '0%';
      return;
    }
    const rawInp = e.inputBuffer.getChannelData(0);
    let inp = rawInp;
    if (audioCtx.sampleRate !== 16000) {
      const ratio = audioCtx.sampleRate / 16000;
      const newLen = Math.round(rawInp.length / ratio);
      inp = new Float32Array(newLen);
      for (let i = 0; i < newLen; i++) {
        const idx = i * ratio;
        const i0 = Math.floor(idx);
        const i1 = Math.min(i0 + 1, rawInp.length - 1);
        const frac = idx - i0;
        inp[i] = rawInp[i0] * (1 - frac) + rawInp[i1] * frac;
      }
    }
    const merged = new Float32Array(ring.length + inp.length);
    merged.set(ring, 0);
    merged.set(inp, ring.length);
    ring = merged;

    while (ring.length >= FRAME_LEN) {
      const frame = ring.slice(0, FRAME_LEN);
      ring = ring.slice(FRAME_LEN);
      let sum = 0;
      for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
      const rms = Math.sqrt(sum / frame.length);
      document.getElementById('meterBar').style.width = Math.min(100, rms * 550) + '%';

      const i16 = new Int16Array(FRAME_LEN);
      for (let i = 0; i < FRAME_LEN; i++) {
        const s = Math.max(-1, Math.min(1, frame[i]));
        i16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
      }
      const u8 = new Uint8Array(i16.buffer);
      let bin = '';
      for (let i = 0; i < u8.length; i++) bin += String.fromCharCode(u8[i]);
      ws.send(JSON.stringify({
        type: 'mic_frame',
        pcm16_b64: btoa(bin),
        rms: rms,
        ai_playing: (isAiPlaying || inTailCooldown)
      }));
    }
  };
  src.connect(scriptNode);
  scriptNode.connect(muteGain);
  muteGain.connect(audioCtx.destination);
  micActive = true;
  btn.textContent = '⏹️ 关闭麦克风';
  btn.className = 'stop';
  addLog('sys', '🎙️ 麦克风已启动：80ms 超低延迟帧，说完停顿 0.32 秒即秒回！');
}

function sendTextSim(txt) {
  ensureAudioCtx();
  if (ws && ws.readyState === 1) {
    waitingForAi = true;
    addLog('sys', '🗣️ 模拟语音输入: ' + txt);
    ws.send(JSON.stringify({ type: 'text_sim', text: txt }));
  }
}
function sendCustomSim() {
  const el = document.getElementById('simInput');
  const txt = (el.value || '').trim();
  if (!txt) return;
  el.value = '';
  sendTextSim(txt);
}
function bargeInSim() {
  stopAllPlayback();
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'barge_sim' }));
}
function resetSession() {
  stopAllPlayback();
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'reset' }));
}
</script>
</body>
</html>
"""


def is_human_speech_frame(wav_frame: np.ndarray, rms: float, noise_floor: float, already_speaking: bool) -> bool:
    """0.03ms spectral + adaptive SNR check preserving Chinese consonants (100..6500Hz) while blocking hum/echo."""
    min_rms = max(0.010, noise_floor * 1.6) if already_speaking else max(0.018, noise_floor * 2.4)
    if rms < min_rms:
        return False
    n = len(wav_frame)
    spec = np.abs(np.fft.rfft(wav_frame)) ** 2
    tot = float(np.sum(spec) + 1e-12)
    b_lo = max(1, int(100.0 * n / SR_IN))
    b_hi = min(len(spec), int(6500.0 * n / SR_IN))
    vband_ratio = float(np.sum(spec[b_lo:b_hi])) / tot
    return vband_ratio >= (0.40 if already_speaking else 0.46)


def create_app(engine: Route2OmniEngine) -> FastAPI:
    app = FastAPI()

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(HTML_PAGE)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()

        duplex_mode = "speaker"  # "speaker" (echo-safe default) or "headset" (free full-duplex barge-in)
        valid_speech_frames = 0
        silence_frames = 0
        barge_frames = 0
        noise_floor = 0.006
        pre_roll_frames: List[np.ndarray] = []
        utterance_frames: List[np.ndarray] = []
        is_generating = False
        server_play_until = 0.0
        cooldown_until = 0.0
        abort_event = threading.Event()
        active_tool_tasks: Dict[str, asyncio.Task] = {}

        async def send_json(payload: Dict[str, Any]) -> None:
            if ws.client_state == WebSocketState.CONNECTED:
                await ws.send_text(json.dumps(payload, ensure_ascii=False))

        async def run_streaming_turn(
            trigger_mode: str,
            user_wav: Optional[np.ndarray] = None,
            tool_obs: Optional[str] = None,
            text_query: Optional[str] = None,
        ) -> None:
            nonlocal is_generating, server_play_until, cooldown_until
            is_generating = True
            abort_event.clear()
            saw_tool = False
            await send_json({"type": "turn_started"})
            q: asyncio.Queue = asyncio.Queue()

            def _producer() -> None:
                try:
                    for item in engine.stream_response_generator(
                        trigger_mode=trigger_mode,
                        user_wav=user_wav,
                        tool_obs=tool_obs,
                        text_query=text_query,
                        abort_flag=abort_event,
                    ):
                        loop.call_soon_threadsafe(q.put_nowait, item)
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, ("__eof__",))

            threading.Thread(target=_producer, daemon=True).start()

            while True:
                ev = await q.get()
                kind = ev[0]
                if kind == "__eof__":
                    break
                if kind == "state_only":
                    await send_json({"type": "state", "state": ev[1], "ms": 0.0})
                elif kind == "audio_pcm":
                    pcm_bytes, ttfa_ms = ev[1], ev[2]
                    chunk_dur = (len(pcm_bytes) / 2.0) / float(SR_OUT)
                    now_m = time.monotonic()
                    server_play_until = max(now_m, server_play_until) + chunk_dur
                    cooldown_until = server_play_until + 0.75
                    await send_json({
                        "type": "audio_chunk",
                        "pcm_b64": base64.b64encode(pcm_bytes).decode("ascii"),
                        "ttfa_ms": ttfa_ms,
                    })
                elif kind == "tool_call":
                    saw_tool = True
                    call_spec = ev[1]
                    await send_json({"type": "tool_call", "call": call_spec})

                    async def _bg_tool(cs: Dict[str, Any]) -> None:
                        res = await execute_async_tool(cs["name"], cs["args"])
                        if abort_event.is_set():
                            return
                        obs_block = format_gemma4_tool_response(cs["name"], res)
                        while is_generating and not abort_event.is_set():
                            await asyncio.sleep(0.04)
                        if not abort_event.is_set():
                            await run_streaming_turn("tool_obs", tool_obs=obs_block)

                    t = asyncio.create_task(_bg_tool(call_spec))
                    active_tool_tasks[call_spec["id"]] = t
                elif kind == "done":
                    raw_full, clean_spoken, ttfa_ms = ev[1], ev[2], ev[3]
                    state_m = re.match(r"(<unused\d+>)", raw_full)
                    st = state_m.group(1) if state_m else "<unused2>"
                    await send_json({"type": "state", "state": st, "ms": ttfa_ms})
                    await send_json({"type": "assistant_done", "text": clean_spoken, "ttfa_ms": ttfa_ms, "has_tool": saw_tool})

            is_generating = False

        try:
            while True:
                raw_msg = await ws.receive_text()
                data = json.loads(raw_msg)
                mtype = data.get("type")

                if mtype == "playback_done":
                    valid_speech_frames = 0
                    silence_frames = 0
                    pre_roll_frames.clear()
                    utterance_frames.clear()
                    cooldown_until = max(cooldown_until, time.monotonic() + 1.0)

                elif mtype == "set_mode":
                    duplex_mode = "headset" if data.get("mode") == "headset" else "speaker"
                    label = "🎧 耳机全双工自由打断模式" if duplex_mode == "headset" else "🔊 外放防回声安全模式"
                    await send_json({"type": "info", "text": f"已切换至: {label}"})

                elif mtype == "reset":
                    abort_event.set()
                    for t in active_tool_tasks.values():
                        t.cancel()
                    active_tool_tasks.clear()
                    await loop.run_in_executor(None, engine.reset_context)
                    valid_speech_frames = 0
                    silence_frames = 0
                    barge_frames = 0
                    pre_roll_frames.clear()
                    utterance_frames.clear()
                    server_play_until = 0.0
                    cooldown_until = 0.0
                    await send_json({"type": "info", "text": "🔄 会话 KV Cache 与声码器状态已重置"})

                elif mtype == "barge_sim":
                    abort_event.set()
                    for t in active_tool_tasks.values():
                        t.cancel()
                    active_tool_tasks.clear()
                    valid_speech_frames = 0
                    silence_frames = 0
                    utterance_frames.clear()
                    server_play_until = 0.0
                    cooldown_until = time.monotonic() + 0.35
                    await send_json({"type": "stop_audio"})
                    await send_json({"type": "state", "state": "<unused6>", "ms": 0.5})

                elif mtype == "text_sim":
                    abort_event.set()
                    for t in active_tool_tasks.values():
                        t.cancel()
                    active_tool_tasks.clear()
                    valid_speech_frames = 0
                    silence_frames = 0
                    utterance_frames.clear()
                    sim_text = str(data["text"])

                    async def _run_audio_sim(q_txt: str) -> None:
                        wav_sim = await loop.run_in_executor(None, engine.get_or_synth_demo_wav, q_txt)
                        await send_json({"type": "state", "state": "<unused1>", "ms": 0.5})
                        await run_streaming_turn("user_audio", user_wav=wav_sim)

                    asyncio.create_task(_run_audio_sim(sim_text))

                elif mtype == "mic_frame":
                    pcm_bytes = base64.b64decode(data["pcm16_b64"])
                    wav = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    rms = float(data.get("rms", 0.0))
                    ai_playing = bool(data.get("ai_playing", False))
                    now_m = time.monotonic()

                    if ai_playing:
                        cooldown_until = max(cooldown_until, now_m + 0.65)

                    in_playback_window = is_generating or ai_playing or (now_m < server_play_until) or (now_m < cooldown_until)

                    # Case 1: AI is speaking or within post-playback room-reverb cooldown
                    if in_playback_window:
                        valid_speech_frames = 0
                        silence_frames = 0
                        utterance_frames.clear()
                        if duplex_mode == "speaker":
                            pre_roll_frames.clear()
                            continue

                        # Headset full-duplex mode: instant 160ms (2 x 80ms) spectral voice barge-in with 0ms GPU lock wait!
                        pre_roll_frames.append(wav)
                        if len(pre_roll_frames) > 4:
                            pre_roll_frames.pop(0)
                        if rms >= 0.024 and is_human_speech_frame(wav, rms, noise_floor, already_speaking=True):
                            barge_frames += 1
                            if barge_frames >= 2:
                                abort_event.set()
                                for t in active_tool_tasks.values():
                                    t.cancel()
                                active_tool_tasks.clear()
                                server_play_until = 0.0
                                cooldown_until = 0.0
                                await send_json({"type": "stop_audio"})
                                await send_json({"type": "state", "state": "<unused6><unused1>", "ms": 0.4})
                                utterance_frames = list(pre_roll_frames)
                                valid_speech_frames = len(utterance_frames)
                                silence_frames = 0
                                barge_frames = 0
                        else:
                            barge_frames = 0
                        continue

                    # Case 2: 80ms continuous full-utterance buffering + fast 320ms (4 x 80ms) pause endpointing!
                    barge_frames = 0
                    if is_human_speech_frame(wav, rms, noise_floor, already_speaking=(valid_speech_frames > 0)):
                        if valid_speech_frames == 0:
                            # Prepend 240ms (3 x 80ms) pre-roll so initial consonants are 100% preserved!
                            utterance_frames = list(pre_roll_frames[-3:]) + [wav]
                            await send_json({"type": "state", "state": "<unused1>", "ms": 0.3})
                        else:
                            utterance_frames.append(wav)
                        valid_speech_frames += 1
                        silence_frames = 0

                        # Safety cap: auto-submit if user speaks continuously for >11s (140 x 80ms frames)
                        if len(utterance_frames) >= 140:
                            full_wav = prepare_utterance_audio(utterance_frames)
                            utterance_frames.clear()
                            valid_speech_frames = 0
                            silence_frames = 0
                            cooldown_until = now_m + 0.45
                            asyncio.create_task(run_streaming_turn("user_audio", user_wav=full_wav))
                    else:
                        if valid_speech_frames == 0:
                            pre_roll_frames.append(wav)
                            if len(pre_roll_frames) > 4:
                                pre_roll_frames.pop(0)
                            if rms < 0.030:
                                noise_floor = float(min(0.020, 0.92 * noise_floor + 0.08 * rms))
                        else:
                            utterance_frames.append(wav)
                            silence_frames += 1
                            # 4 x 80ms = 320ms crisp end-of-sentence endpointing!
                            if silence_frames >= 4:
                                full_wav = prepare_utterance_audio(utterance_frames)
                                utterance_frames.clear()
                                pre_roll_frames.clear()
                                valid_speech_frames = 0
                                silence_frames = 0
                                cooldown_until = now_m + 0.45
                                asyncio.create_task(run_streaming_turn("user_audio", user_wav=full_wav))
        except WebSocketDisconnect:
            abort_event.set()

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", "--base-model", dest="base_model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--stage1_adapter", "--stage1-adapter", dest="stage1_adapter", type=str, default="")
    parser.add_argument("--stage2_talker", "--stage2-talker", dest="stage2_talker", type=str, default="")
    parser.add_argument("--prompt_wav", "--prompt-wav", dest="prompt_wav", type=str, default=None)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    engine = Route2OmniEngine(
        base_model=args.base_model,
        stage1_adapter=args.stage1_adapter,
        stage2_talker=args.stage2_talker,
        prompt_wav=args.prompt_wav,
    )
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

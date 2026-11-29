"""Zero-ASR Gemma-4 native tool declarations, call parser, argument normalizer, and spoken text sanitizer.

RRSI component tags: `output_plumbing`, `client_tool`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

LIVE_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "get_weather",
        "description": "查询指定城市和日期的天气预报",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "date": {"type": "string"}},
            "required": ["city"],
        },
    },
    {
        "name": "set_alarm",
        "description": "设置闹钟或日程语音提醒",
        "parameters": {
            "type": "object",
            "properties": {"time": {"type": "string"}, "label": {"type": "string"}},
            "required": ["time"],
        },
    },
    {
        "name": "control_smart_home",
        "description": "控制家中空调、灯光、窗帘或扫地机器人等智能设备",
        "parameters": {
            "type": "object",
            "properties": {
                "room": {"type": "string"},
                "device": {"type": "string"},
                "action": {"type": "string"},
            },
            "required": ["device", "action"],
        },
    },
    {
        "name": "search_flight",
        "description": "查询两座城市之间的航班与票价信息",
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {"type": "string"},
                "destination": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["origin", "destination"],
        },
    },
    {
        "name": "navigate_to",
        "description": "规划驾车或公交导航路线并估算耗时",
        "parameters": {
            "type": "object",
            "properties": {"destination": {"type": "string"}, "mode": {"type": "string"}},
            "required": ["destination"],
        },
    },
    {
        "name": "play_music",
        "description": "按歌手、曲风或心情播放音乐",
        "parameters": {
            "type": "object",
            "properties": {"artist_or_mood": {"type": "string"}},
            "required": ["artist_or_mood"],
        },
    },
    {
        "name": "track_package",
        "description": "查询快递物流最新配送进度",
        "parameters": {
            "type": "object",
            "properties": {"courier": {"type": "string"}},
            "required": ["courier"],
        },
    },
    {
        "name": "translate_text",
        "description": "将口语内容翻译为指定目标语言",
        "parameters": {
            "type": "object",
            "properties": {"target_lang": {"type": "string"}, "phrase": {"type": "string"}},
            "required": ["target_lang", "phrase"],
        },
    },
    {
        "name": "check_account_balance",
        "description": "查询银行卡余额、账单明细或卡片状态",
        "parameters": {
            "type": "object",
            "properties": {"query_type": {"type": "string"}},
            "required": ["query_type"],
        },
    },
]


class ToolRegistry:
    """Client-side schema registry & argument sanitizer (`client_tool` component)."""

    def __init__(self, schemas: Optional[List[Dict[str, Any]]] = None) -> None:
        self.schemas: List[Dict[str, Any]] = list(schemas or LIVE_TOOLS_SCHEMA)
        self._by_name: Dict[str, Dict[str, Any]] = {s["name"]: s for s in self.schemas}

    def register_tool(self, spec: Dict[str, Any]) -> None:
        self.schemas.append(spec)
        self._by_name[spec["name"]] = spec

    def validate_and_normalize(self, fn_name: str, raw_args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        spec = self._by_name.get(fn_name)
        if spec is None:
            return None
        props = (spec.get("parameters") or {}).get("properties") or {}
        cleaned: Dict[str, Any] = {}
        for k, v in raw_args.items():
            if k in props and v is not None:
                sv = str(v).strip().strip('"').strip("'")
                if sv:
                    cleaned[k] = sv
        return cleaned


def format_gemma4_tool_declarations(tools: Optional[List[Dict[str, Any]]] = None) -> str:
    """Format tool schemas using Google's canonical Gemma-4 `<|tool>declaration:fn{...}<tool|>` syntax."""
    schemas = tools if tools is not None else LIVE_TOOLS_SCHEMA
    out: List[str] = []
    for tool in schemas:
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


def sanitize_spoken_text(text: str) -> str:
    """Strip non-spoken tags, markdown bullets, and symbols before TTS/UI (`output_plumbing` component)."""
    clean = re.sub(r"<\|tool_call>.*?<tool_call\|>", "", text, flags=re.S)
    clean = re.sub(r"<\|channel>.*?<channel\|>", "", clean, flags=re.S)
    clean = re.sub(r"<\|tool_response>.*?<tool_response\|>", "", clean, flags=re.S)
    clean = re.sub(r"<unused\d+>", "", clean)
    for tok in ("<|tool_response>", "<tool_response|>", "<|tool_call>", "<tool_call|>", "<turn|>", "<eos>"):
        clean = clean.replace(tok, "")
    # Remove markdown formatting characters that cause unnatural pauses or literal readout in Talker
    clean = re.sub(r"[*#`~_>]", "", clean)
    clean = re.sub(r"^\s*[-•]\s+", "", clean, flags=re.M)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def parse_gemma4_tool_calls(
    text: str,
    registry: Optional[ToolRegistry] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract canonical Gemma-4 tool calls and cleaned spoken response."""
    reg = registry or ToolRegistry()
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
        norm_args = reg.validate_and_normalize(fn_name, args)
        if norm_args is not None:
            calls.append({"id": f"c{len(calls) + 1}", "name": fn_name, "args": norm_args})
    clean = sanitize_spoken_text(pattern.sub("", text))
    return clean, calls


def format_gemma4_tool_response(tool_name: str, res: Dict[str, Any]) -> str:
    """Format tool output using Google's canonical Gemma-4 `<|tool_response>response:fn{...}<tool_response|>`."""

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


def select_tool_filler(default_filler: str = "好的，稍等。") -> str:
    """Short low-TTFA spoken acknowledgement emitted immediately when `<|tool_call>` opens."""
    return default_filler

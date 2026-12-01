"""Duopra 1.0-second Full-Duplex Agency Protocol on Gemma-4-E2B.

Maps Duopra's 8 unit/duplex/private control tokens directly onto Gemma-4's 8 built-in
atomic reserved token IDs (`<unused0>..<unused7>`, IDs 6..13) with ZERO vocab resize:

  <unused0> (id=6)  -> UNIT_START     (`<unit>`)
  <unused1> (id=7)  -> UNIT_END       (`</unit>`)
  <unused2> (id=8)  -> LISTEN         (`<|listen|>`)
  <unused3> (id=9)  -> SPEAK          (`<|speak|>`)
  <unused4> (id=10) -> CHUNK_EOS      (`<|chunk_eos|>`)
  <unused5> (id=11) -> TURN_EOS       (`<|turn_eos|>`)
  <unused6> (id=12) -> DELEGATE_OPEN  (`<delegate>`)
  <unused7> (id=13) -> DELEGATE_CLOSE (`</delegate>`)

Private JSON action contract inside `<unused6>...</unused7>`:
  - Dynamic tool discovery:
      {"op":"call","call_id":"d1","tool":"tools.discover","arguments":{"query":"..."}}
      (or shorthand: {"op":"select","call_id":"d1","query":"..."})
  - Business tool execution (only for tools currently in visible hotbar/discovered pool):
      {"op":"call","call_id":"c1","tool":"weather.day","arguments":{"city":"杭州","date":"2026-11-30"}}
  - Background complex-task delegation:
      {"op":"call","call_id":"q1","tool":"assistant.query","arguments":{"task":"..."}}

Host-to-Thinker causal observation injection at the START of the next 1.0s `<unit>`:
  <backend>{canonical_json_with_angle_brackets_escaped}</backend>

Acoustic clock alignment on Gemma-4-E2B USM Conformer:
  - Active unit duration: 1.00s (16,000 samples @ 16kHz) -> 25 soft tokens (exact 25Hz lock!)
  - Left lookback window: 0.48s (7,680 samples) -> 1.48s total (23,680 samples) -> 37 soft tokens,
    slicing the rightmost 25 tokens (`[-25:]`) so syllable boundaries never get clipped!
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

SR_16K = 16000
UNIT_SAMPLES = 16000          # 1.00s -> 25 Gemma-4 USM soft tokens = 25 CosyVoice2 25Hz units
LOOKBACK_SAMPLES = 7680       # 0.48s left lookback -> 12 USM tokens
WINDOW_SAMPLES = 23680        # 1.48s (0.48s + 1.00s) -> 37 USM tokens -> slice [-25:]
UNIT_AUDIO_TOKENS = 25        # Exact 25Hz integer lock

DUOPRA_TOKENS = {
    "unit_start": "<unused0>",
    "unit_end": "<unused1>",
    "listen": "<unused2>",
    "speak": "<unused3>",
    "chunk_eos": "<unused4>",
    "turn_eos": "<unused5>",
    "delegate_open": "<unused6>",
    "delegate_close": "<unused7>",
}

BACKEND_OPEN = "<backend>"
BACKEND_CLOSE = "</backend>"

DUOPRA_SYSTEM_PROMPT_TEMPLATE = (
    "你是基于Gemma-4的全双工语音行动助手（Duopra 1秒定频协议）。\n"
    "会话日期：{session_date}；个人工具授权：{auth_text}。\n"
    "系统每1秒向你输入1个音频单元（并在单元开头通过 <backend>...</backend> 异步注入工具Schema、执行结果、错误或授权变更）。\n"
    "你在每个单元内按如下规则输出：\n"
    "- 静默倾听：仅输出 <unused2><unused1>。\n"
    "- 开口说话：以 <unused3> 起头，随后直接输出简短自然的中文日常口语（严禁Markdown符号、星号、编号列表或念出JSON；本秒未说完以 <unused4><unused1> 结束，整轮说完以 <unused5><unused1> 结束）。\n"
    "- 静默行动通道：用 <unused6> 与 <unused7> 包裹单个完整合法JSON对象（从不出声，保留在上下文记忆中）。\n"
    "行动协议：\n"
    "- 发现工具：可见工具无法满足需求时，先调用 tools.discover（op=call, tool=\"tools.discover\", arguments={{\"query\":\"能力关键词\"}}）或 op=select，待下一秒 <backend> 返回Schema后再调用业务工具；\n"
    "- 调用工具：所有业务工具一律使用 {{\"op\":\"call\",\"call_id\":\"...\",\"tool\":\"工具名\",\"arguments\":{{...}}}}，严格遵守Schema字段与类型，不编造未知字段；\n"
    "- 复杂后台任务：无匹配专用工具但需多步规划、算账或深度分析时，调用 assistant.query（arguments={{\"task\":\"完整任务\"}}）；\n"
    "- 全双工纪律：用户句中停顿思考、附和（嗯/对/好）或环境噪声时不抢话；用户打断改口或取消时立刻切回倾听并只执行最新意图；"
    "缺必填参数先简短追问，绝不瞎猜；超出工具excluded范围或个人工具未授权时如实说明且不瞎调用；<backend>结果到达前绝不编造具体数值或宣称成功。\n"
    "当前初始可见工具：\n{tools_json}"
)

DUOPRA_DUPLEX_BASE_PROMPT_TEMPLATE = (
    "你是基于Gemma-4的全双工自然语音对话助手（1秒定频双工协议）。\n"
    "会话日期：{session_date}。\n"
    "系统每1秒向你输入1个连续音频单元，你在每个单元内实时输出话轮控制与自然回应：\n"
    "- 静默倾听：当用户正在说话、句中犹豫停顿或仅有环境底噪与杂音时，仅输出 <unused2><unused1>。\n"
    "- 开口说话：当用户说完且轮到你回应时，以 <unused3> 起头，随后直接输出简短自然的中文日常口语（严禁Markdown符号、星号或编号列表；本秒未说完以 <unused4><unused1> 结束，整轮说完以 <unused5><unused1> 结束）。\n"
    "- 全双工纪律：你说话期间若用户仅发出简短附和（如嗯、对、好），继续自然说完当前内容；若用户开口打断、插话或改口，立刻停止说话并输出 <unused2><unused1> 转为倾听，待用户说完后再回应最新意图。"
)


@dataclass(frozen=True)
class DuopraTokenIds:
    unit_start: int
    unit_end: int
    listen: int
    speak: int
    chunk_eos: int
    turn_eos: int
    delegate_open: int
    delegate_close: int

    @property
    def control_ids(self) -> set[int]:
        return {
            self.unit_start,
            self.unit_end,
            self.listen,
            self.speak,
            self.chunk_eos,
            self.turn_eos,
            self.delegate_open,
            self.delegate_close,
        }


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


_LEADING_PUNCT_RE = re.compile(r"^[，。；：！？、,.!?;:\s]+")
_TRAILING_CLAUSE_PUNCT_RE = re.compile(r"[，；、,;:：\s]+$")
_DANGLING_PARTICLES_RE = re.compile(
    r"(?:的|了|和|跟|与|或|但|但是|如果|因为|所以|虽然|而且|然后|以及|或者|并且|不过|比如|例如)$"
)
_UNUSED_CONTROL_RE = re.compile(r"<unused[0-7]>")
_SAFE_AFTER_UNUSED_RE = re.compile(r"^(?:<unused\d+>|<turn\|>|[，。；：！？、（）()\s])")
_TRAP_AFTER_UNUSED_RE = re.compile(r"^([\u4e00-\u9fff]|[A-Za-z0-9\"{\[`'])")


def _strip_dangling_tail(fragment: str) -> str:
    cur = _TRAILING_CLAUSE_PUNCT_RE.sub("", fragment.strip())
    while len(cur) > 1:
        nxt = _DANGLING_PARTICLES_RE.sub("", cur)
        nxt = _TRAILING_CLAUSE_PUNCT_RE.sub("", nxt)
        if nxt == cur or not nxt:
            break
        cur = nxt
    return cur


def truncate_clean_spoken_sentences(text: str, max_chars: int = 58) -> str:
    """Clean spoken text and truncate strictly on sentence/clause boundaries without mid-word cuts."""
    if max_chars <= 1:
        return ""
    clean = _LEADING_PUNCT_RE.sub("", sanitize_spoken_text(text))
    if not clean:
        return ""

    spans = [s.strip() for s in re.findall(r"[^。！？!?]+[。！？!?]*", clean) if s.strip()]
    if not spans:
        return ""

    kept: List[str] = []
    used = 0
    for sp in spans:
        if sp[-1] in "。！？!?":
            if used + len(sp) <= max_chars:
                kept.append(sp)
                used += len(sp)
            else:
                break
        else:
            break

    if kept:
        return "".join(kept)

    body = re.sub(r"[。！？!?]+$", "", spans[0]).strip()
    limit = max_chars - 1
    if len(body) <= limit:
        prefix = _strip_dangling_tail(body)
        return f"{prefix}。" if prefix else ""

    window = body[: max_chars]
    clause_hits = [m.start() for m in re.finditer(r"[，；、,]", window) if 2 <= m.start() <= limit]
    if clause_hits:
        prefix = body[: clause_hits[-1]]
    else:
        cut = limit
        if cut < len(body) and body[cut - 1].isascii() and body[cut - 1].isalnum() and body[cut].isascii() and body[cut].isalnum():
            while cut > 0 and body[cut - 1].isascii() and body[cut - 1].isalnum():
                cut -= 1
        prefix = body[:cut] if cut > 0 else body[:limit]

    prefix = _strip_dangling_tail(prefix)
    if not prefix:
        prefix = body[:limit].strip()
    return f"{prefix}。" if prefix else ""


def check_prompt_placeholder_trap(prompt_text: str) -> List[str]:
    """Detect literal CJK/ASCII/JSON placeholders glued directly after `<unused0>..<unused7>`."""
    if not prompt_text:
        return []
    errors: List[str] = []
    for m in _UNUSED_CONTROL_RE.finditer(prompt_text):
        tok = m.group(0)
        rest = prompt_text[m.end() :]
        if not rest or _SAFE_AFTER_UNUSED_RE.match(rest):
            continue
        snippet = rest[:16]
        if _TRAP_AFTER_UNUSED_RE.match(rest):
            errors.append(f"placeholder_trap_after_{tok}:{snippet!r}@pos{m.start()}")
        else:
            errors.append(f"unsafe_char_after_{tok}:{snippet!r}@pos{m.start()}")
    return errors


def sanitize_spoken_text(text: str) -> str:
    """Strip non-spoken control/thought tags and Markdown symbols before speech synthesis."""
    clean = re.sub(r"<\|channel>.*?<channel\|>", "", text or "", flags=re.S)
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.S)
    clean = re.sub(r"<\|tool_call>.*?<tool_call\|>", "", clean, flags=re.S)
    clean = re.sub(r"<\|tool_response>.*?<tool_response\|>", "", clean, flags=re.S)
    clean = re.sub(r"<backend>.*?</backend>", "", clean, flags=re.S)
    clean = re.sub(r"<delegate>.*?</delegate>", "", clean, flags=re.S)
    clean = re.sub(r"<unused\d+>", "", clean)
    for tok in ("<|tool_response>", "<tool_response|>", "<|tool_call>", "<tool_call|>", "<turn|>", "<eos>"):
        clean = clean.replace(tok, "")
    clean = re.sub(r"[*#`~_>]", "", clean)
    clean = re.sub(r"^\s*[-•]\s+", "", clean, flags=re.M)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly rejecting duplicate keys and NaN/Infinity."""

    def _no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_json_key:{k}")
            out[k] = v
        return out

    def _no_const(val: str) -> Any:
        raise ValueError(f"non_finite_json:{val}")

    return json.loads(raw, object_pairs_hook=_no_dups, parse_constant=_no_const)


_DUOPRA_SPLIT_RE = re.compile("(" + "|".join(re.escape(v) for v in DUOPRA_TOKENS.values()) + ")")


def resolve_duopra_token_ids(tokenizer) -> DuopraTokenIds:
    """Resolve exact atomic single-token IDs (`6..13`) for all 8 Duopra control tokens on Gemma-4."""
    unk_id = getattr(tokenizer, "unk_token_id", None)

    def _id(name: str) -> int:
        tok_s = DUOPRA_TOKENS[name]
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            return int(tid)
        ids = tokenizer.encode(tok_s, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
        raise ValueError(f"Expected single atomic token ID for {name}={tok_s!r}, got tid={tid}, ids={ids}")

    return DuopraTokenIds(
        unit_start=_id("unit_start"),
        unit_end=_id("unit_end"),
        listen=_id("listen"),
        speak=_id("speak"),
        chunk_eos=_id("chunk_eos"),
        turn_eos=_id("turn_eos"),
        delegate_open=_id("delegate_open"),
        delegate_close=_id("delegate_close"),
    )


def encode_duopra_text(tokenizer, text: str, tids: DuopraTokenIds) -> List[int]:
    """Encode text mapping `<unused0>..<unused7>` strictly to atomic IDs 6..13 (never BPE-split!).

    In Gemma-4's tokenizer, `<unused0>..<unused7>` exist in vocab at IDs 6..13 but are NOT in
    `added_tokens`, so plain `tokenizer.encode("<unused2><unused1>")` would split them into 7
    ASCII subwords `['<','unused','2','><','unused','1','>']`. This helper guarantees exact 1-token
    atomic IDs everywhere (system prompts, targets, observations) with ZERO vocab resize!
    """
    if not text:
        return []
    tok_to_id = {
        DUOPRA_TOKENS["unit_start"]: tids.unit_start,
        DUOPRA_TOKENS["unit_end"]: tids.unit_end,
        DUOPRA_TOKENS["listen"]: tids.listen,
        DUOPRA_TOKENS["speak"]: tids.speak,
        DUOPRA_TOKENS["chunk_eos"]: tids.chunk_eos,
        DUOPRA_TOKENS["turn_eos"]: tids.turn_eos,
        DUOPRA_TOKENS["delegate_open"]: tids.delegate_open,
        DUOPRA_TOKENS["delegate_close"]: tids.delegate_close,
    }
    out: List[int] = []
    for part in _DUOPRA_SPLIT_RE.split(text):
        if not part:
            continue
        tid = tok_to_id.get(part)
        if tid is not None:
            out.append(tid)
        else:
            out.extend(tokenizer.encode(part, add_special_tokens=False))
    return out


def build_duopra_system_prompt(
    tools_json: str,
    *,
    session_date: str = "2026-11-30",
    personal_authorized: bool = False,
) -> str:
    auth_text = "已开启" if personal_authorized else "未开启（调用个人工具前需提示用户开启授权）"
    body = DUOPRA_SYSTEM_PROMPT_TEMPLATE.format(
        session_date=session_date,
        auth_text=auth_text,
        tools_json=tools_json,
    )
    return f"<|turn>system\n{body}<turn|>\n"


def build_duplex_base_system_prompt(*, session_date: str = "2026-11-30") -> str:
    """Build pure Stage-0.5 conversational full-duplex system prompt (0 tool/delegate schemas)."""
    body = DUOPRA_DUPLEX_BASE_PROMPT_TEMPLATE.format(session_date=session_date)
    return f"<|turn>system\n{body}<turn|>\n"


def format_backend_envelope(payload: Dict[str, Any]) -> str:
    """Wrap one causal host observation in `<backend>...</backend>` with angle brackets escaped."""
    safe = canonical_json(payload).replace("<", "\\u003c").replace(">", "\\u003e")
    return f"{BACKEND_OPEN}{safe}{BACKEND_CLOSE}"


def format_unit_observations(observations: List[Dict[str, Any]]) -> str:
    """Format one or more causal `<backend>...</backend>` observations for a 1.0s unit."""
    if not observations:
        return ""
    return "".join(format_backend_envelope(obs) for obs in observations)


def format_delegate_call(
    tool: str,
    arguments: Dict[str, Any],
    call_id: str = "c1",
) -> str:
    """Serialize an exact `op=call` private action inside `<unused6>...<unused7>`."""
    action = {"op": "call", "call_id": call_id, "tool": tool, "arguments": arguments}
    return f"{DUOPRA_TOKENS['delegate_open']}{canonical_json(action)}{DUOPRA_TOKENS['delegate_close']}"


def format_delegate_select(query: str, call_id: str = "d1") -> str:
    """Serialize an exact `op=select` discovery action inside `<unused6>...<unused7>`."""
    action = {"op": "select", "call_id": call_id, "query": query}
    return f"{DUOPRA_TOKENS['delegate_open']}{canonical_json(action)}{DUOPRA_TOKENS['delegate_close']}"


def parse_backend_envelopes(obs_text: str) -> List[Dict[str, Any]]:
    """Parse all `<backend>...</backend>` JSON envelopes in a unit's observation string."""
    if not obs_text:
        return []
    pat = re.compile(re.escape(BACKEND_OPEN) + r"(.*?)" + re.escape(BACKEND_CLOSE), re.S)
    out: List[Dict[str, Any]] = []
    for m in pat.finditer(obs_text):
        obj = strict_json_loads(m.group(1))
        if isinstance(obj, dict):
            out.append(obj)
    return out


def extract_delegate_actions(raw_unit_text: str, *, strict: bool = False) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Extract all `<unused6>{...}<unused7>` private actions and clean public speech.

    Returns `(public_text, parsed_actions, errors)`.
    Supports both canonical Duopra `op="call"|"select"` objects and checks balanced spans.
    """
    open_t = DUOPRA_TOKENS["delegate_open"]
    close_t = DUOPRA_TOKENS["delegate_close"]

    actions: List[Dict[str, Any]] = []
    errors: List[str] = []
    public_parts: List[str] = []

    idx = 0
    inside = False
    buf_start = 0
    n = len(raw_unit_text)
    while idx < n:
        if not inside:
            pos_open = raw_unit_text.find(open_t, idx)
            pos_close = raw_unit_text.find(close_t, idx)
            if pos_close != -1 and (pos_open == -1 or pos_close < pos_open):
                errors.append("unmatched_delegate_close")
                public_parts.append(raw_unit_text[idx:pos_close])
                idx = pos_close + len(close_t)
                continue
            if pos_open == -1:
                public_parts.append(raw_unit_text[idx:])
                break
            public_parts.append(raw_unit_text[idx:pos_open])
            inside = True
            idx = pos_open + len(open_t)
            buf_start = idx
        else:
            pos_open = raw_unit_text.find(open_t, idx)
            pos_close = raw_unit_text.find(close_t, idx)
            if pos_open != -1 and (pos_close == -1 or pos_open < pos_close):
                errors.append("nested_private_span")
                # Quarantine rest of unit text on nested open
                inside = True
                break
            if pos_close == -1:
                errors.append("delegate_close_missing")
                break
            body = raw_unit_text[buf_start:pos_close].strip()
            try:
                obj = strict_json_loads(body)
                if type(obj) is not dict:
                    errors.append("private_json_not_object")
                else:
                    actions.append(obj)
            except Exception:
                errors.append("private_json_invalid")
            inside = False
            idx = pos_close + len(close_t)

    public = "".join(public_parts)
    for tok_s in DUOPRA_TOKENS.values():
        public = public.replace(tok_s, "")
    public = re.sub(r"<\|channel>.*?<channel\|>", "", public, flags=re.S)
    if not strict:
        public = re.sub(r"\s+", " ", public).strip()
    return public, actions, errors


class PrivateSpeechMasker:
    """Chronological private-channel speech gate ensuring 0 private tokens/hiddens reach Talker.

    Every private token stays inside Gemma-4's Thinker KV context, while Talker conditioning
    strictly drops:
      - all tokens inside `<unused6>...<unused7>` (including cross-unit spans & marker at j=0),
      - malformed / non-JSON / nested `<unused6>` spans (quarantined until `<unused5>` turn_eos).
    """

    def __init__(self, tids: DuopraTokenIds, tokenizer: Any = None) -> None:
        self.tids = tids
        self.tokenizer = tokenizer
        self.inside: bool = False
        self.quarantined: bool = False
        self.private_turn: bool = False
        self.private_buf_ids: List[int] = []

    def reset(self) -> None:
        self.inside = False
        self.quarantined = False
        self.private_turn = False
        self.private_buf_ids = []

    def filter_unit(
        self,
        items: List[Tuple[int, Any, bool]],
        unit_first_token: Optional[int] = None,
    ) -> Tuple[List[Tuple[int, Any, bool]], Dict[str, Any]]:
        """Filter a 1-second unit's `(token_id, hidden_state, is_turn_eos)` stream."""
        controls = self.tids.control_ids
        if unit_first_token == self.tids.delegate_open:
            if self.inside:
                self.quarantined = True
            self.inside = True
            self.private_turn = True
            self.private_buf_ids = []
        elif unit_first_token == self.tids.delegate_close:
            if self.inside and self.tokenizer is not None and not self.quarantined:
                self._validate_closed_private_json()
            if not self.quarantined:
                self.inside = False
            self.private_buf_ids = []

        kept: List[Tuple[int, Any, bool]] = []
        dropped_private = 0
        public_words = 0
        saw_turn_eos = False
        eos_then_new_private = False

        for tok_id, hid, ended in items:
            if ended or tok_id == self.tids.turn_eos:
                saw_turn_eos = True
                self.quarantined = False
                self.inside = False
                self.private_buf_ids = []
                continue

            if tok_id == self.tids.delegate_open:
                if saw_turn_eos:
                    eos_then_new_private = True
                if self.inside:
                    self.quarantined = True
                self.inside = True
                self.private_turn = True
                self.private_buf_ids = []
                dropped_private += 1
                continue

            if tok_id == self.tids.delegate_close:
                dropped_private += 1
                if self.inside and self.tokenizer is not None and not self.quarantined:
                    self._validate_closed_private_json()
                if not self.quarantined:
                    self.inside = False
                self.private_buf_ids = []
                continue

            if self.inside or self.quarantined:
                dropped_private += 1
                if self.inside and tok_id not in controls:
                    self.private_buf_ids.append(tok_id)
                    if len(self.private_buf_ids) > 4096:
                        self.quarantined = True
                        self.private_buf_ids = []
                continue

            if tok_id in controls:
                continue

            public_words += 1
            kept.append((tok_id, hid, False))

        mute_only = (self.private_turn or dropped_private > 0 or self.quarantined) and (public_words == 0)
        if saw_turn_eos and not eos_then_new_private:
            self.inside = False
            self.quarantined = False
            self.private_turn = False
            self.private_buf_ids = []

        diag = {
            "public_count": len(kept),
            "dropped_private_rows": dropped_private,
            "mute_only": mute_only,
            "saw_turn_eos": saw_turn_eos,
            "inside_after": self.inside,
            "quarantined_after": self.quarantined,
            "eos_then_new_private": eos_then_new_private,
        }
        return kept, diag

    def _validate_closed_private_json(self) -> None:
        try:
            raw = self.tokenizer.decode(self.private_buf_ids, skip_special_tokens=True)
            obj = strict_json_loads(raw)
            if type(obj) is not dict:
                self.quarantined = True
        except Exception:
            self.quarantined = True


def run_private_boundary_self_test() -> Dict[str, Any]:
    """Verify 0 private leakage across all 3 hard Duopra speech-gate boundary cases."""
    tids = DuopraTokenIds(
        unit_start=6, unit_end=7, listen=8, speak=9,
        chunk_eos=10, turn_eos=11, delegate_open=12, delegate_close=13,
    )
    masker = PrivateSpeechMasker(tids)

    # Case 1: eos_then_open across 2 units
    masker.reset()
    u0 = [
        (100, "h100", False), (101, "h101", False), (tids.turn_eos, "heos", True),
        (tids.delegate_open, "hopen", False), (200, "h_priv1", False),
    ]
    pub0, d0 = masker.filter_unit(u0)
    assert [x[0] for x in pub0] == [100, 101] and d0["inside_after"] and d0["eos_then_new_private"]
    u1 = [(201, "h_priv2", False), (tids.delegate_close, "hclose", False), (102, "h102", False), (tids.turn_eos, "heos2", True)]
    pub1, d1 = masker.filter_unit(u1)
    assert [x[0] for x in pub1] == [102] and not d1["inside_after"]

    # Case 2: marker_at_j0 across 3 units
    masker.reset()
    p0, _ = masker.filter_unit([(200, "hp0", False)], unit_first_token=tids.delegate_open)
    p1, _ = masker.filter_unit([(201, "hp1", False)])
    p2, _ = masker.filter_unit([(105, "hpub", False), (tids.turn_eos, "he", True)], unit_first_token=tids.delegate_close)
    assert p0 == [] and p1 == [] and [x[0] for x in p2] == [105]

    # Case 3: nested_quarantine (malformed nested <delegate> MUST emit ZERO speech!)
    masker.reset()
    q0, dq0 = masker.filter_unit([
        (tids.delegate_open, "ho1", False),
        (200, "hp", False),
        (tids.delegate_open, "ho2", False),
        (999, "hnever", False),
        (tids.delegate_close, "hc1", False),
    ])
    q1, dq1 = masker.filter_unit([(998, "hstill_priv", False), (tids.turn_eos, "he", True)])
    assert q0 == [] and q1 == [] and dq0["quarantined_after"] and dq1["mute_only"]

    return {"passed": True, "cases": 3, "private_conditioning_violations": 0}

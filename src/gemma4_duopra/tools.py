"""Clean Apache-2.0 68-Tool Registry Loader, Strict Validator, Lexical Retriever & Stateful Sandbox.

Reads Duopra's 68-tool `registry.json` from an external clone path (never vendoring restricted
application files), enforces hard OOD split isolation (`train`/`runtime`/`runtime_only` vs
`valid` vs `test`), and powers:
  - Stage 0 dataset generation & deterministic programmatic validation,
  - Stage 2 interactive 1.0s-clock Dr. GRPO sandbox rollouts,
  - Stage 4 blind OOD evaluation on the 8 unseen `test` tools,
  - Live 1.0s-clock WebSocket serving with `tools.discover` + `assistant.query`.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .protocol import canonical_json, format_backend_envelope

DISCOVERY_TOOL_NAME = "tools.discover"
HARNESS_TOOL_NAME = "assistant.query"

TRAIN_SPLITS = frozenset({"train", "runtime", "runtime_only"})
VALID_SPLITS = frozenset({"valid"})
TEST_SPLITS = frozenset({"test"})

DISCOVERY_META_SCHEMA: Dict[str, Any] = {
    "name": DISCOVERY_TOOL_NAME,
    "version": "2",
    "read_only": True,
    "runtime_role": "meta",
    "description": (
        "当前可见业务工具无法满足请求时，按能力关键词检索Top-K相关工具Schema。"
        "仅返回Schema，不直接返回业务结果；收到Schema后再按字段要求调用具体工具。"
    ),
    "excluded": "不直接执行业务查询，不授予个人工具权限。",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "description": "所需查询或操作的能力关键词（不要只填日期）"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 8, "description": "最多返回的业务工具Schema数"},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "returns": {
        "type": "object",
        "properties": {
            "tools": {"type": "array", "items": {"type": "object"}},
            "error": {"type": "object"},
        },
        "required": ["tools"],
    },
}

HARNESS_META_SCHEMA: Dict[str, Any] = {
    "name": HARNESS_TOOL_NAME,
    "version": "1",
    "read_only": True,
    "runtime_role": "meta",
    "description": (
        "当专用工具无法覆盖复杂多步规划、深度算账、对比分析或长文本整理时，"
        "将完整用户需求静默委派给后台强推理助手，等待简洁结论返回后口语播报。"
    ),
    "excluded": "不替代已有专用实时工具，不执行未授权外部写操作。",
    "parameters": {
        "type": "object",
        "properties": {
            "task": {"type": "string", "minLength": 4, "maxLength": 1600, "description": "交给后台推理的完整清晰任务描述"},
        },
        "required": ["task"],
        "additionalProperties": False,
    },
    "returns": {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "source": {"type": "string"},
        },
        "required": ["answer"],
    },
}

# Stopwords excluded from lexical capability overlap so dates/fillers never hijack discovery.
_STOP_TERMS = frozenset(
    """
    the a an and or is are am be to for of in on at it this that me my please
    what when where how can could would will do does i you your get find check
    日的 月的 年的 天的 某日 指定 查询 一下 查一 帮我 我想 想查 想要 请问 请帮
    帮忙 一查 情况 这个 那个 这次 那次 能否 可以 能不 不能 有没有 多少 怎么
    """.split()
)

# Domain-neutral bilingual synonyms keyed strictly by generic capability nouns (no eval leakage).
_CAPABILITY_SYNONYMS: Dict[str, str] = {
    "weather": "天气 气温 下雨 降雨 温度 预报",
    "sun": "日出 日落 白昼 天亮 天黑",
    "rail": "高铁 火车 列车 动车 铁路 发车",
    "bus": "公交 巴士 公共汽车 到站 站台",
    "flight": "航班 飞机 起飞 延误 机场",
    "parking": "停车 车位 空位 停车场",
    "charging": "充电 充电桩 枪 接口 电动车",
    "road": "封路 道路 施工 交通管制 路况",
    "store": "商店 超市 门店 营业时间 关门",
    "stock": "库存 现货 商品 股票 股价 行情",
    "parcel": "快递 包裹 物流 单号",
    "locker": "快递柜 自提柜 柜子",
    "waste": "垃圾 清运 回收 收集",
    "water": "停水 供水 自来水",
    "power": "停电 供电 电力 电网",
    "laundry": "洗衣 烘干 洗衣机 洗衣房",
    "library": "图书 借书 图书馆 馆藏",
    "museum": "博物馆 展览 展馆",
    "cinema": "电影院 电影 场次 影院",
    "theatre": "剧院 演出 剧场 话剧",
    "sports": "球队 比赛 赛程 球赛",
    "park": "公园 入口 开放",
    "trail": "步道 登山 徒步 山道",
    "pool": "泳池 泳道 游泳 游泳馆",
    "calendar": "日历 日程 会议 安排 预约 添加 修改 删除 恢复",
    "task": "待办 清单 任务 事项 完成 添加 删除 恢复",
    "meeting": "会议室 空闲 房间",
    "leave": "年假 假期 休假 剩余",
    "expense": "报销 审批 费用",
    "order": "订单 配送 发货",
    "warranty": "保修 质保 售后",
    "subscription": "订阅 续费 会员",
    "utility": "水电 账单 缴费 煤气",
    "currency": "汇率 外汇 换汇 美元 人民币 欧元 走势 趋势",
    "market": "大盘 指数 上证 深证 纳斯达克 恒生 股市",
    "postcode": "邮编 邮政编码 地址",
    "timezone": "时区 时差 当地时间",
    "holiday": "节假日 放假 调休",
    "word": "单词 词义 意思 词典",
    "pronunciation": "发音 读音 音标 人名",
    "allergen": "过敏 成分 过敏原 食品",
    "device": "设备 接口 端口 电脑 型号",
    "air": "空气 空气质量 污染 pm25 aqi",
    "pollen": "花粉 过敏 浓度",
    "uv": "紫外线 防晒 指数",
    "river": "河流 水位 水文站",
    "beach": "海滩 潮汐 涨潮 退潮",
    "noise": "噪声 噪音 分贝",
    "recycling": "垃圾分类 回收 分类",
    "alert": "预警 灾害 警报 公告",
    "accessibility": "无障碍 轮椅 电梯 坡道",
    "wifi": "无线 网络 无线网 wifi",
    "lostfound": "失物 招领 遗失",
    "restroom": "厕所 卫生间 洗手间",
    "luggage": "行李 寄存 寄存柜",
    "ferry": "轮渡 渡轮 码头 船班",
    "bike": "单车 自行车 车桩 共享单车",
    "canteen": "食堂 菜单 午餐 饭菜",
}


class ToolValidationError(ValueError):
    """Structured tool validation or protocol error matching Duopra's error codes."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def tokenize_capability_terms(text: str) -> Set[str]:
    """Extract lowercase ASCII tokens + Chinese character bigrams minus stop terms."""
    low = (text or "").lower()
    out: List[str] = re.findall(r"[a-z0-9_]+", low)
    for zh in re.findall(r"[\u3400-\u9fff]+", low):
        if len(zh) == 1:
            out.append(zh)
        else:
            out.extend(zh[i : i + 2] for i in range(len(zh) - 1))
    return set(out) - _STOP_TERMS


def validate_schema(value: Any, schema: Dict[str, Any], path: str = "arguments") -> None:
    """Strict JSON-Schema validator (type, required, additionalProperties, enum, range, length)."""
    kind = schema.get("type")
    type_ok = {
        "object": type(value) is dict,
        "string": type(value) is str,
        "integer": type(value) is int,
        "number": type(value) in (int, float),
        "boolean": type(value) is bool,
        "array": type(value) is list,
        "null": value is None,
    }.get(kind, False)
    if not type_ok:
        raise ToolValidationError("schema_type", f"{path} must have type {kind}, got {type(value).__name__}")

    if kind == "number" and not math.isfinite(value):
        raise ToolValidationError("non_finite_json", f"{path} must be finite")

    if "enum" in schema:
        if not any(type(value) is type(item) and value == item for item in schema["enum"]):
            raise ToolValidationError("schema_enum", f"{path}={value!r} not in {schema['enum']}")

    if kind in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolValidationError("schema_range", f"{path}={value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolValidationError("schema_range", f"{path}={value} > maximum {schema['maximum']}")

    if kind == "string":
        max_len = int(schema.get("maxLength", 1600 if schema.get("x-duplex-complete-task") else 1000))
        min_len = int(schema.get("minLength", 0))
        if len(value) < min_len or len(value) > max_len:
            raise ToolValidationError("schema_string", f"{path} length {len(value)} outside [{min_len}, {max_len}]")
        if any(ord(c) < 32 and not (schema.get("multiline") and c in "\r\n") for c in value):
            raise ToolValidationError("schema_string", f"{path} contains control characters")

    if kind == "object":
        props = schema.get("properties", {})
        req = set(schema.get("required", []))
        missing = sorted(req - set(value.keys()))
        if missing:
            raise ToolValidationError("missing_argument", f"{path} missing required fields: {missing}")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(value.keys()) - set(props.keys()))
            if extra:
                raise ToolValidationError("unknown_argument", f"{path} contains unknown fields: {extra}")
        for k, v in value.items():
            if k in props:
                validate_schema(v, props[k], f"{path}.{k}")

    if kind == "array" and "items" in schema:
        for i, item in enumerate(value):
            validate_schema(item, schema["items"], f"{path}[{i}]")


def default_registry_path() -> Path:
    """Locate Duopra's external `registry.json` cleanly via env var or sibling clone."""
    env_p = os.environ.get("DUOPRA_REGISTRY_PATH")
    if env_p and Path(env_p).is_file():
        return Path(env_p).resolve()
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        repo_root.parent / "duopra" / "backend" / "tools" / "registry.json",
    ]
    git_marker = repo_root / ".git"
    if git_marker.is_file():
        txt = git_marker.read_text(encoding="utf-8", errors="ignore").strip()
        if txt.startswith("gitdir:"):
            wt_git = Path(txt.split(":", 1)[1].strip())
            if not wt_git.is_absolute():
                wt_git = (repo_root / wt_git).resolve()
            if wt_git.parent.name == "worktrees" and wt_git.parent.parent.name == ".git":
                main_repo = wt_git.parent.parent.parent
                candidates.append(main_repo.parent / "duopra" / "backend" / "tools" / "registry.json")
    candidates.extend([
        Path("/content/duopra/backend/tools/registry.json"),
        Path("/workspace/duopra/backend/tools/registry.json"),
        Path.home() / "duopra" / "backend" / "tools" / "registry.json",
    ])
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        "Cannot locate Duopra `registry.json`. Clone https://github.com/cyChen2003/duopra.git "
        "next to LlamaFactory or pass `--duopra-registry /path/to/duopra/backend/tools/registry.json`."
    )


def compact_tool_schema(tool: Dict[str, Any]) -> Dict[str, Any]:
    """Return the exact concise tool schema delivered to Gemma-4 in prompt / `<backend>`."""
    out: Dict[str, Any] = {
        "name": tool["name"],
        "version": str(tool.get("version", "1")),
        "description": tool.get("description", ""),
        "excluded": tool.get("excluded", ""),
        "read_only": bool(tool.get("read_only", True)),
        "parameters": copy.deepcopy(tool["parameters"]),
    }
    if tool.get("requires_session_authorization"):
        out["requires_session_authorization"] = True
    return out


class DuopraCatalog:
    """Full 68-tool Duopra registry with strict train/valid/test split isolation & lexical retrieval."""

    def __init__(self, registry_path: Optional[Path | str] = None) -> None:
        self.path = Path(registry_path).resolve() if registry_path else default_registry_path()
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.version = raw.get("version", "unknown")
        self.sha256 = raw.get("sha256", "")
        self.tools: Dict[str, Dict[str, Any]] = {t["name"]: t for t in raw["tools"]}
        self.meta_tools: Dict[str, Dict[str, Any]] = {
            DISCOVERY_TOOL_NAME: copy.deepcopy(DISCOVERY_META_SCHEMA),
            HARNESS_TOOL_NAME: copy.deepcopy(HARNESS_META_SCHEMA),
        }
        self._index: Dict[str, Set[str]] = {}
        for name, tool in self.tools.items():
            parts = [
                name.replace(".", " "),
                tool.get("domain", ""),
                tool.get("description", ""),
                " ".join((tool.get("parameters") or {}).get("properties", {}).keys()),
            ]
            for seg in re.split(r"[._]", name.lower()):
                if seg in _CAPABILITY_SYNONYMS:
                    parts.append(_CAPABILITY_SYNONYMS[seg])
            self._index[name] = tokenize_capability_terms(" ".join(parts))

    def tools_for_splits(self, splits: Iterable[str]) -> List[Dict[str, Any]]:
        allowed = set(splits)
        return [t for t in self.tools.values() if t.get("split") in allowed]

    @property
    def train_tools(self) -> List[Dict[str, Any]]:
        return self.tools_for_splits(TRAIN_SPLITS)

    @property
    def valid_tools(self) -> List[Dict[str, Any]]:
        return self.tools_for_splits(VALID_SPLITS)

    @property
    def test_tools(self) -> List[Dict[str, Any]]:
        return self.tools_for_splits(TEST_SPLITS)

    def get_tool(self, name: str) -> Optional[Dict[str, Any]]:
        if name in self.meta_tools:
            return self.meta_tools[name]
        return self.tools.get(name)

    def schema(self, name: str) -> Dict[str, Any]:
        tool = self.get_tool(name)
        if tool is None:
            raise ToolValidationError("unknown_tool", f"Unknown tool: {name}")
        return compact_tool_schema(tool)

    def discover(
        self,
        query: str,
        top_k: int = 3,
        *,
        allowed_splits: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Rank tools strictly by query/capability lexical overlap (zero eval leakage)."""
        q_terms = tokenize_capability_terms(query)
        if not q_terms:
            return []
        allowed_set = set(allowed_splits) if allowed_splits is not None else None
        scored: List[Tuple[float, str]] = []
        q_low = query.lower().strip()
        for name, t_terms in self._index.items():
            tool = self.tools[name]
            if allowed_set is not None and tool.get("split") not in allowed_set:
                continue
            overlap = q_terms & t_terms
            exact_bonus = 5.0 if name.lower() in q_low else 0.0
            score = float(len(overlap)) + exact_bonus
            if score > 0:
                scored.append((score, name))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [compact_tool_schema(self.tools[name]) for _, name in scored[: max(1, int(top_k))]]

    def format_initial_tools_json(
        self,
        hot_tool_names: Sequence[str],
        *,
        include_discover: bool = True,
        include_harness: bool = True,
    ) -> str:
        items = [self.schema(n) for n in dict.fromkeys(hot_tool_names)]
        if include_discover:
            items.append(compact_tool_schema(DISCOVERY_META_SCHEMA))
        if include_harness:
            items.append(compact_tool_schema(HARNESS_META_SCHEMA))
        return canonical_json(items)


class DuopraSandboxSession:
    """Stateful causal 1.0s-unit tool authority for validation, Dr. GRPO rollouts & serving."""

    def __init__(
        self,
        catalog: DuopraCatalog,
        *,
        hot_tools: Sequence[str] = (),
        allowed_splits: Optional[Iterable[str]] = None,
        personal_authorized: bool = False,
        top_k: int = 3,
        include_discover: bool = True,
        include_harness: bool = True,
        fixture_overrides: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> None:
        self.catalog = catalog
        self.allowed_splits = set(allowed_splits) if allowed_splits is not None else None
        self.personal_authorized = bool(personal_authorized)
        self.top_k = int(top_k)
        self.hot_tools: Set[str] = set(hot_tools)
        self.discovered_tools: Set[str] = set()
        self.fixed_meta: Set[str] = set()
        if include_discover:
            self.fixed_meta.add(DISCOVERY_TOOL_NAME)
        if include_harness:
            self.fixed_meta.add(HARNESS_TOOL_NAME)
        self.fixture_overrides: Dict[str, List[Dict[str, Any]]] = {
            k: list(v) for k, v in (fixture_overrides or {}).items()
        }
        self.generation: int = 0
        self.unit_index: int = -1
        self.outbox: List[Dict[str, Any]] = []
        self.accepted_calls: List[Dict[str, Any]] = []
        self.rejected_calls: List[Dict[str, Any]] = []

    @property
    def visible_tools(self) -> Set[str]:
        return self.hot_tools | self.discovered_tools | self.fixed_meta

    def authorize_personal(self, allowed: bool) -> None:
        self.personal_authorized = bool(allowed)
        self.outbox.append({
            "deliver_at": self.unit_index + 1,
            "generation": self.generation,
            "kind": "authorization",
            "value": {
                "personal_authorized": self.personal_authorized,
                "authorization_source": "explicit_session_setting",
            },
        })

    def cancel(self, reason: str = "user_interrupt") -> None:
        """Increment generation so stale in-flight tool results are dropped."""
        self.generation += 1
        self.outbox = [x for x in self.outbox if x["kind"] == "authorization"]

    def before_unit(self, unit_index: int) -> List[Dict[str, Any]]:
        """Advance monotonically to `unit_index` and deliver all causally ready observations."""
        if unit_index <= self.unit_index:
            raise ToolValidationError("unit_sequence", f"unit_index {unit_index} <= {self.unit_index}")
        self.unit_index = unit_index
        ready: List[Dict[str, Any]] = []
        pending: List[Dict[str, Any]] = []
        for item in self.outbox:
            if item["generation"] != self.generation and item["kind"] != "authorization":
                continue
            if item["deliver_at"] <= unit_index:
                if item["kind"] == "select" and item.get("discovered"):
                    self.discovered_tools = set(item["discovered"])
                ready.append(item["value"])
            else:
                pending.append(item)
        self.outbox = pending
        return ready

    def before_unit_text(self, unit_index: int) -> str:
        return "".join(format_backend_envelope(v) for v in self.before_unit(unit_index))

    def validate_and_submit(
        self,
        action: Dict[str, Any],
        *,
        latency_units: int = 1,
        mock_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Validate one parsed private action dict and enqueue causal result delivery."""
        if type(action) is not dict:
            raise ToolValidationError("invalid_action", "Private action must be a JSON object")

        op = action.get("op")
        if op not in ("select", "call"):
            raise ToolValidationError("action_fields", "op must be 'select' or 'call'")

        required = {"op", "call_id", "query"} if op == "select" else {"op", "call_id", "tool", "arguments"}
        optional = {"schema_version"} if op == "call" else set()
        keys = set(action.keys())
        if not required.issubset(keys) or (keys - (required | optional)):
            raise ToolValidationError(
                "action_fields",
                f"Invalid fields for op={op}: got {sorted(keys)}, required={sorted(required)}",
            )

        call_id = action["call_id"]
        if type(call_id) is not str or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", call_id):
            raise ToolValidationError("invalid_call_id", f"Invalid call_id: {call_id!r}")

        deliver_at = self.unit_index + max(1, int(latency_units))

        # Normalize tools.discover call -> select
        if op == "call" and action["tool"] == DISCOVERY_TOOL_NAME:
            if DISCOVERY_TOOL_NAME not in self.visible_tools:
                raise ToolValidationError("schema_not_visible", "tools.discover is not enabled")
            validate_schema(action["arguments"], DISCOVERY_META_SCHEMA["parameters"])
            query = action["arguments"]["query"]
            top_k = int(action["arguments"].get("top_k", self.top_k))
            op = "select"
        elif op == "select":
            query = action["query"]
            if type(query) is not str or not query.strip():
                raise ToolValidationError("schema_string", "select.query must be a non-empty string")
            top_k = self.top_k
        else:
            query = ""
            top_k = self.top_k

        if op == "select":
            hits = self.catalog.discover(query, top_k=top_k, allowed_splits=self.allowed_splits)
            val: Dict[str, Any] = {"call_id": call_id, "tools": hits}
            if not hits:
                val["error"] = {
                    "code": "no_matching_tool",
                    "message": "未找到匹配的业务工具。若可直接回答则无需工具；若是复杂任务可调用 assistant.query。",
                }
            self.outbox.append({
                "deliver_at": self.unit_index + 1,
                "generation": self.generation,
                "kind": "select",
                "discovered": [h["name"] for h in hits],
                "value": val,
            })
            rec = {"unit": self.unit_index, "op": "select", "call_id": call_id, "query": query, "hits": [h["name"] for h in hits]}
            self.accepted_calls.append(rec)
            return rec

        # Business or assistant.query execution
        tool_name = action["tool"]
        if type(tool_name) is not str:
            raise ToolValidationError("action_fields", "tool must be a string")

        if tool_name == HARNESS_TOOL_NAME:
            if HARNESS_TOOL_NAME not in self.visible_tools:
                raise ToolValidationError("schema_not_visible", "assistant.query is not visible")
            validate_schema(action["arguments"], HARNESS_META_SCHEMA["parameters"])
            res_obj = mock_result if mock_result is not None else {
                "answer": f"后台已完成分析：{action['arguments']['task'][:40]}。",
                "source": "sandbox_harness",
            }
            validate_schema(res_obj, HARNESS_META_SCHEMA["returns"], "result")
            self.outbox.append({
                "deliver_at": deliver_at,
                "generation": self.generation,
                "kind": "call",
                "value": {"call_id": call_id, "payload": {"result": res_obj, "source": "background_harness"}},
            })
            rec = {"unit": self.unit_index, "op": "call", "call_id": call_id, "tool": tool_name, "arguments": copy.deepcopy(action["arguments"])}
            self.accepted_calls.append(rec)
            return rec

        tool = self.catalog.tools.get(tool_name)
        if tool is None:
            raise ToolValidationError("unknown_tool", f"Tool {tool_name!r} does not exist in catalog")
        if self.allowed_splits is not None and tool.get("split") not in self.allowed_splits:
            raise ToolValidationError("split_violation", f"Tool {tool_name!r} belongs to forbidden split {tool.get('split')!r}")
        if tool_name not in self.visible_tools:
            raise ToolValidationError("schema_not_visible", f"Tool {tool_name!r} not visible yet; call tools.discover first")

        validate_schema(action["arguments"], tool["parameters"])

        if tool.get("requires_session_authorization") and not self.personal_authorized:
            raise ToolValidationError(
                "authorization_required",
                "个人工具未获授权，请先请用户开启个人工具授权后再调用。",
            )

        if mock_result is not None:
            result_val = copy.deepcopy(mock_result)
        elif self.fixture_overrides.get(tool_name):
            result_val = copy.deepcopy(self.fixture_overrides[tool_name].pop(0))
        else:
            result_val = copy.deepcopy(tool["example"]["result"])

        validate_schema(result_val, tool["returns"], "result")
        self.outbox.append({
            "deliver_at": deliver_at,
            "generation": self.generation,
            "kind": "call",
            "value": {
                "call_id": call_id,
                "payload": {"result": result_val, "source": "duopra_sandbox"},
            },
        })
        rec = {
            "unit": self.unit_index,
            "op": "call",
            "call_id": call_id,
            "tool": tool_name,
            "arguments": copy.deepcopy(action["arguments"]),
            "result": result_val,
        }
        self.accepted_calls.append(rec)
        return rec

    def enqueue_error(self, err: ToolValidationError, call_id: Optional[str] = None) -> None:
        val: Dict[str, Any] = {"error": {"code": err.code, "message": str(err)[:280]}}
        if call_id:
            val["call_id"] = call_id
        self.rejected_calls.append({"unit": self.unit_index, "code": err.code, "call_id": call_id})
        self.outbox.append({
            "deliver_at": self.unit_index + 1,
            "generation": self.generation,
            "kind": "error",
            "value": val,
        })


def assert_no_split_leakage(
    sessions: Sequence[Dict[str, Any]],
    catalog: DuopraCatalog,
    forbidden_splits: Iterable[str] = ("valid", "test"),
) -> Dict[str, Any]:
    """Hard assertion verifying ZERO forbidden OOD tools appear anywhere in training sessions."""
    forbidden = {t["name"] for t in catalog.tools_for_splits(forbidden_splits)}
    leaks: List[Tuple[str, str]] = []
    for s in sessions:
        sid = str(s.get("id", "unknown"))
        blob = s.get("system_prompt", "") + "\n" + "\n".join(
            u.get("obs", "") + "\n" + u.get("target", "") for u in s.get("units", [])
        )
        for name in forbidden:
            if name in blob:
                leaks.append((sid, name))
    if leaks:
        raise AssertionError(f"OOD split leakage detected ({len(leaks)} hits), sample={leaks[:5]}")
    return {"checked_sessions": len(sessions), "forbidden_tools": len(forbidden), "leaks": 0}

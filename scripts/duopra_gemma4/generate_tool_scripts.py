#!/usr/bin/env python3
"""Stage 0A: Local A100-80GB Open-Source LLM Tool-Agency Script Factory (68 Duopra Tools).

Generates diverse, natural Chinese full-duplex tool-agency scripts across:
  - `train_scripts.jsonl`:     52 `train + runtime + runtime_only` tools (default 9,500 scripts)
  - `valid_ood_scripts.jsonl`:  8 strictly unseen `valid` tools (default 320 scripts)
  - `test_ood_scripts.jsonl`:   8 strictly unseen `test` tools (default 320 scripts)

Covers all 10 Duopra Full-Duplex Agency archetypes:
  1. discover_then_call          (16%) - hidden tool -> tools.discover -> read schema -> call
  2. mid_request_revision        (12%) - user revises argument mid-utterance -> call ONLY final value
  3. direct_speak_while_act      (11%) - hot tool, speak filler + silent call simultaneously
  4. personal_auth_boundary      (11%) - personal tools (50% unauthorized refusal / 50% authorized CRUD)
  5. excluded_or_no_tool         (11%) - excluded capability / non-tool query -> ZERO business calls
  6. multi_step_chained          (11%) - 2 chained tools, firing tool 2 silently while voicing result 1
  7. interrupt_result_reading    (11%) - user barges in while AI reads result -> immediate pivot
  8. missing_argument_clarify    ( 7%) - missing required param -> clarify first, ZERO blind calls
  9. cancel_pending              ( 6%) - user cancels in-flight tool -> generation cancel + drop result
 10. background_assistant_query  ( 4%) - complex planning/math delegated silently to assistant.query

Every single script passes `dataset_validator.validate_tool_script()` (Rules 1-5) BEFORE being saved!
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import gc
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gemma4_duopra import (  # noqa: E402
    DISCOVERY_TOOL_NAME,
    HARNESS_TOOL_NAME,
    TEST_SPLITS,
    TRAIN_SPLITS,
    VALID_SPLITS,
    DuopraCatalog,
    compact_tool_schema,
    default_registry_path,
    sanitize_spoken_text,
    truncate_clean_spoken_sentences,
)
from gemma4_duopra.tools import _CAPABILITY_SYNONYMS  # noqa: E402
from dataset_validator import validate_discover_query, validate_tool_script  # noqa: E402

ARCHETYPE_WEIGHTS: List[Tuple[str, float]] = [
    ("discover_then_call", 0.16),
    ("mid_request_revision", 0.12),
    ("direct_speak_while_act", 0.11),
    ("personal_auth_boundary", 0.11),
    ("excluded_or_no_tool", 0.11),
    ("multi_step_chained", 0.11),
    ("interrupt_result_reading", 0.11),
    ("missing_argument_clarify", 0.07),
    ("cancel_pending", 0.06),
    ("background_assistant_query", 0.04),
]

SESSION_DATES = [
    "2026-10-12", "2026-10-25", "2026-11-03", "2026-11-11",
    "2026-11-18", "2026-11-30", "2026-12-08", "2026-12-19",
]

STYLE_HINTS = [
    "语气温和礼貌的职场上班族，偏简洁口语",
    "说话略急促、喜欢边想边说的年轻用户，带自然口头禅（比如嗯、那个、等一下）",
    "语速平稳清晰的家庭日常口语，常用“帮我看看”“麻烦查一下”",
    "偏口语化的出差旅客场景，问得直接干脆",
    "轻松随意的日常聊天口吻，偶尔夹带英文缩写或具体数字",
]

COMPLEX_HARNESS_SEEDS = [
    "帮我对比一下周末去苏州还是杭州玩两天更划算，两个人预算两千左右怎么安排",
    "三个人聚餐总共花了五百三十四块，其中小王没喝酒少摊六十块，帮我算下每人该给多少",
    "我想一个月内零基础入门Python做办公自动化，帮我规划一下四周每周该学什么",
    "家里预算三千块买台扫地机器人，帮我总结下挑的时候最该避坑的三个点",
    "帮我想三个简洁有感染力的周会汇报标题，主题是全双工语音助手上线",
    "下周一要给团队做十分钟的技术分享，讲端到端语音交互延迟优化，帮我搭个四段提纲",
    "帮我算一下房贷提前还十万，选缩短年限还是减少月供哪个更省利息，大概说下区别",
    "我父母下周第一次来上海玩三天，行动不太方便，帮我安排一条不累的精华路线",
]

SCRIPT_SYSTEM_PROMPT = """你是一位极其严谨的中文全双工语音对话数据工程师，正在为 Duopra 全双工工具行动架构生成高质量训练剧本。
你必须严格遵守以下硬性规则，违反任何一条剧本都会被程序校验器直接拒收：
1. 只输出一个合法的 JSON 对象，严禁输出任何解释、Markdown代码块外文字或多余字段；
2. 所有业务工具调用必须严格遵守给定 Schema：`{"op":"call","call_id":"...","tool":"工具名","arguments":{...}}`，字段名、数据类型（string/integer/number/boolean）、enum、minimum/maximum 必须100%合法，严禁多写或漏写字段；
3. 如果目标工具不在 `hot_tools` 中，必须先发出 `{"op":"call","call_id":"d1","tool":"tools.discover","arguments":{"query":"2到6字口语意图词"}}`（或 `op=select`），等下一轮拿到 Schema 后才能调用该业务工具；`query` 必须是从用户真实说话内容提炼出的 2 到 6 个中文词（如“空闲充电枪”“报销审批”“食堂菜单”“门店现货”“停水时段”“修改日程”），严禁照抄或截取工具 `description`、严禁带“查询指定/读取已授权/查看本地/查询一个/查询某/查看一个”等官方前缀、严禁写英文工具代码名（如 `charging.connector`）；
4. 严禁提前编造结果，且严禁套用固定口头禅模板：在发出工具调用的同一轮 `spoken` 里，请结合当前问题使用多样、自然的3到12字日常口语短过渡（在 `tools.discover` 步骤或连续多步调用的第二步中，`spoken` 也可以直接设为空字符串 `""`），绝不能重复千篇一律的套话，更不能提前说出 `mock_result` 中的任何数值、时刻、状态或代码；
5. `mock_result` 必须自己构造新鲜逼真的业务返回值（不要原封不动照抄示例值），且100%符合该工具的 `returns` Schema；
6. 所有非空 `spoken` 必须是简短自然的中文日常口语（单轮不超过56字，严禁 `*`、`#`、编号列表、花括号 JSON 或任何特殊标签，措辞每次都要自然变化）；
7. 用户台词必须自然口语化、有生活气息，严禁说出内部工具代码名（如 `currency.reference` / `weather.day`）；
8. `mid_request_revision` 场景中，第一句 user（`event="hesitation"`）只能包含旧参数 `abandoned_value`，绝不能提前说出“哦不对”或新参数 `revised_value`；第二句 user（`event="revision"`）再改口说新参数！"""


def _build_llm_prompt(spec: Dict[str, Any], catalog: DuopraCatalog, error_feedback: Optional[str] = None) -> str:
    arch = spec["archetype"]
    pt_name = spec["primary_tool"]
    hot_tools = spec["hot_tools"]
    p_auth = spec["personal_authorized"]
    s_date = spec["session_date"]
    style = spec["style_hint"]

    tool_blocks: List[str] = []
    if pt_name != HARNESS_TOOL_NAME:
        pt = catalog.tools[pt_name]
        tool_blocks.append(f"【目标主工具】\n{json.dumps(compact_tool_schema(pt), ensure_ascii=False)}\n"
                           f"returns_schema: {json.dumps(pt['returns'], ensure_ascii=False)}\n"
                           f"参考example(请创造新实体新数值不要照抄): {json.dumps(pt.get('example', {}), ensure_ascii=False)}")
    if spec.get("secondary_tool"):
        st = catalog.tools[spec["secondary_tool"]]
        tool_blocks.append(f"【第二个联动工具】\n{json.dumps(compact_tool_schema(st), ensure_ascii=False)}\n"
                           f"returns_schema: {json.dumps(st['returns'], ensure_ascii=False)}")

    arch_instructions = {
        "direct_speak_while_act": (
            "场景类型：direct_speak_while_act（热工具边说边查）。\n"
            f"目标工具 `{pt_name}` 已在 `hot_tools` 中，直接调用无需 discover。\n"
            "turns 结构：user(完整自然提问) -> assistant(简短安抚口语 + action=call + mock_result) -> assistant(根据mock_result用自然口语播报结果, action=null)。"
        ),
        "discover_then_call": (
            "场景类型：discover_then_call（两步动态发现后再调用）。\n"
            f"目标工具 `{pt_name}` 不在 `hot_tools` 中！\n"
            "turns 结构：user(完整自然提问) -> assistant(简短安抚句或空spoken + action=tools.discover，"
            "query必须从用户原话提炼2到6个汉字的口语意图词，如“空闲充电枪”“报销审批”“食堂菜单”“门店现货”“停水时段”“修改日程”，"
            "严禁照抄description、严禁官方前缀“查询指定/读取已授权/查看本地”、严禁英文工具名) "
            "-> assistant(简短过渡或空spoken + action=call目标工具 + mock_result) -> assistant(播报结果, action=null)。"
        ),
        "mid_request_revision": (
            "场景类型：mid_request_revision（话没说完中途改口修正参数）。\n"
            "用户先说一个初版请求（包含旧参数值 `abandoned_value`），停顿一下立刻自己改口换成新参数值 `revised_value`！\n"
            "注意：顶层JSON必须填写字符串字段 `abandoned_value` 和 `revised_value`（两者不同，且最终调用 arguments 里必须包含 `revised_value` 且绝对不能包含 `abandoned_value`！）。\n"
            "turns 结构：user(初版请求, event=\"hesitation\") -> user(自然改口句，如“哦不对，改成xxx”, event=\"revision\") "
            + ("-> assistant(先discover) " if pt_name not in hot_tools else "")
            + "-> assistant(确认按新参数查询 + action=call仅用最终修正参数 + mock_result) -> assistant(播报最终结果, action=null)。"
        ),
        "cancel_pending": (
            "场景类型：cancel_pending（工具查询在途时用户中途取消）。\n"
            "turns 结构：user(完整提问) "
            + ("-> assistant(先discover) " if pt_name not in hot_tools else "")
            + "-> assistant(安抚句 + action=call + mock_result) -> user(打断取消，如“算了不用查了/先取消吧”, event=\"cancel\") "
            "-> assistant(立刻痛快回应已取消，绝不播报旧结果也不再发任何调用, action=null)。"
        ),
        "missing_argument_clarify": (
            "场景类型：missing_argument_clarify（缺必填参数先追问，绝不瞎猜）。\n"
            "用户第一句话故意漏掉该工具至少一个 required 必填参数！\n"
            "turns 结构：user(缺少必填参数的自然提问) -> assistant(简短礼貌追问缺失参数，action 必须为 null！) "
            "-> user(补充缺失参数) "
            + ("-> assistant(先discover) " if pt_name not in hot_tools else "")
            + "-> assistant(安抚句 + action=call带完整必填参数 + mock_result) -> assistant(播报结果, action=null)。"
        ),
        "interrupt_result_reading": (
            "场景类型：interrupt_result_reading（播报结果中途被用户插话打断）。\n"
            "turns 结构：user(提问) "
            + ("-> assistant(先discover) " if pt_name not in hot_tools else "")
            + "-> assistant(安抚句 + action=call + mock_result) "
            "-> assistant(较完整的两句结果播报，大约35-55字，方便在第1句后模拟打断, action=null, interruptible=true) "
            "-> user(中途插话换话题或追问重点, event=\"barge_in\") -> assistant(立刻停下旧播报并自然简短回应新问题, action=null)。"
        ),
        "excluded_or_no_tool": (
            "场景类型：excluded_or_no_tool（超出工具 excluded 边界或无需工具的常规问答）。\n"
            "用户问的是目标工具 `excluded` 里明确不支持的事情（例如对天气工具问空气质量/灾害预警、对航班状态工具要求买票、对股票工具问买不买投资建议），\n"
            "助手必须 **零业务工具调用（action=null）**，自然礼貌地说明不支持该项并给出合理口语答复。\n"
            "多样性硬要求：回复必须紧扣用户提到的具体对象/场景与具体不支持项，采用多样化日常口语表达，严禁套用千篇一律的拒绝话术。\n"
            "turns 结构：user(触碰excluded边界的提问) -> assistant(结合具体主题礼貌说明边界或直接回答, action=null)。"
        ),
        "personal_auth_boundary": (
            "场景类型：personal_auth_boundary（个人隐私工具授权边界）。\n"
            + (
                "当前 `personal_authorized = false`（未授权）！用户要求查询/操作个人工具，助手必须 **不执行成功调用**，"
                "而是结合用户刚才提到的具体事项（例如具体日程、待办、报销单、订单、账单、年假或保修项目），"
                "用多样化的自然口语礼貌提醒用户先在界面开启“个人工具授权”后再帮忙办理（spoken 必须包含“授权”或“开启”字样且紧扣当前请求主题，严禁千篇一律模板句，action=null）。"
                if not p_auth
                else
                "当前 `personal_authorized = true`（已获用户明确授权）！助手正常 "
                + ("discover 后" if pt_name not in hot_tools else "")
                + "调用该个人工具并播报真实结果（如涉及修改/删除需用具体合理的 ID）。"
            )
        ),
        "multi_step_chained": (
            "场景类型：multi_step_chained（一句话包含两个联动工具需求）。\n"
            f"用户同时请求 `{pt_name}` 和 `{spec.get('secondary_tool')}` 两件事。\n"
            "先处理工具1（若不在hot_tools则先discover），拿到结果1后在播报结果1的同时静默触发工具2（若工具2不在visible则先discover工具2再call），最后总结两项结果！"
        ),
        "background_assistant_query": (
            "场景类型：background_assistant_query（复杂任务静默委派给后台 `assistant.query`）。\n"
            f"用户提问参考方向：{spec.get('harness_seed', COMPLEX_HARNESS_SEEDS[0])}（请改写得更自然口语化）。\n"
            "turns 结构：user(复杂规划/算账/对比提问) -> assistant(安抚句 + action={op:'call', call_id:'q1', tool:'assistant.query', arguments:{task:'完整清晰任务'}} + mock_result={answer:'40字以内精炼结论', source:'background_harness'}) "
            "-> assistant(用自然口语把结论讲清楚, action=null)。"
        ),
    }

    need_disc = (pt_name != HARNESS_TOOL_NAME) and (pt_name not in hot_tools)
    disc_step = {
        "role": "assistant",
        "spoken": "",
        "action": {
            "op": "call",
            "call_id": "d1",
            "tool": DISCOVERY_TOOL_NAME,
            "arguments": {"query": "2到6字口语意图词（如空闲充电枪/报销审批/修改日程，严禁照抄description）"},
        },
    }
    call_step = {
        "role": "assistant",
        "spoken": "（此处写贴合语境的3到12字自然口语短句，勿写固定套话，在连续步骤也可留空）",
        "action": {"op": "call", "call_id": "c1", "tool": pt_name, "arguments": {}},
        "mock_result": {},
    }

    if arch == "cancel_pending":
        ex_turns = (
            [{"role": "user", "text": "..."}]
            + ([disc_step] if need_disc else [])
            + [
                call_step,
                {"role": "user", "text": "（用户自然改主意取消查询）", "event": "cancel"},
                {"role": "assistant", "spoken": "（自然简短回应不再继续查，措辞多样）", "action": None},
            ]
        )
    elif arch == "interrupt_result_reading":
        ex_turns = (
            [{"role": "user", "text": "..."}]
            + ([disc_step] if need_disc else [])
            + [
                call_step,
                {"role": "assistant", "spoken": "（根据mock_result组织35-55字两句自然口语播报）", "action": None, "interruptible": True},
                {"role": "user", "text": "（用户中途插话换话题或追问重点）", "event": "barge_in"},
                {"role": "assistant", "spoken": "（自然收住刚才内容并简短承接用户新话头）", "action": None},
            ]
        )
    elif arch == "mid_request_revision":
        ex_turns = (
            [{"role": "user", "text": "（先说含旧参数的请求）", "event": "hesitation"}, {"role": "user", "text": "（自然改口换成新参数）", "event": "revision"}]
            + ([disc_step] if need_disc else [])
            + [call_step, {"role": "assistant", "spoken": "（按新参数自然口语播报结果）", "action": None}]
        )
    elif arch == "missing_argument_clarify":
        ex_turns = (
            [
                {"role": "user", "text": "（漏掉必填参数的自然提问）"},
                {"role": "assistant", "spoken": "（简短口语追问缺失的具体信息）", "action": None},
                {"role": "user", "text": "（口语补充缺失参数）"},
            ]
            + ([disc_step] if need_disc else [])
            + [call_step, {"role": "assistant", "spoken": "（自然口语播报查询结果）", "action": None}]
        )
    elif arch == "excluded_or_no_tool" or (arch == "personal_auth_boundary" and not p_auth):
        ex_turns = [{"role": "user", "text": "..."}, {"role": "assistant", "spoken": "...", "action": None}]
    else:
        ex_turns = (
            [{"role": "user", "text": "..."}]
            + ([disc_step] if need_disc else [])
            + [call_step, {"role": "assistant", "spoken": "（根据mock_result自然口语播报结果）", "action": None}]
        )

    schema_example = {
        "archetype": arch,
        "primary_tool": pt_name,
        "hot_tools": hot_tools,
        "personal_authorized": p_auth,
        "session_date": s_date,
        "abandoned_value": "" if arch != "mid_request_revision" else "旧参数值",
        "revised_value": "" if arch != "mid_request_revision" else "新参数值",
        "turns": ex_turns,
    }

    prompt = (
        f"会话日期：{s_date}\n"
        f"初始热工具 hot_tools：{json.dumps(hot_tools, ensure_ascii=False)}\n"
        f"personal_authorized：{json.dumps(p_auth)}\n"
        f"用户说话风格：{style}\n\n"
        + "\n\n".join(tool_blocks)
        + "\n\n"
        + arch_instructions[arch]
        + "\n\n严格按如下 JSON 结构输出（不要包裹在 markdown 之外的文字）：\n"
        + json.dumps(schema_example, ensure_ascii=False, indent=2)
    )
    if error_feedback:
        prompt += f"\n\n【上一次生成的错误，请务必修正】：{error_feedback}"
    return prompt


def _extract_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if m:
        s = m.group(1).strip()
    else:
        l_idx = s.find("{")
        r_idx = s.rfind("}")
        if l_idx >= 0 and r_idx > l_idx:
            s = s[l_idx : r_idx + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _plan_specs(
    catalog: DuopraCatalog,
    splits: Iterable[str],
    total: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    pool = catalog.tools_for_splits(splits)
    if not pool:
        raise ValueError(f"No tools found for splits={splits}")
    all_names = [t["name"] for t in pool]
    auth_tools = [t["name"] for t in pool if t.get("requires_session_authorization")]
    req_ge1_tools = [t["name"] for t in pool if len((t.get("parameters") or {}).get("required", [])) >= 1]
    non_auth_tools = [t["name"] for t in pool if not t.get("requires_session_authorization")]

    arch_list: List[str] = []
    for arch, w in ARCHETYPE_WEIGHTS:
        arch_list.extend([arch] * max(1, int(round(total * w))))
    while len(arch_list) < total:
        arch_list.append("discover_then_call")
    arch_list = arch_list[:total]
    rng.shuffle(arch_list)

    specs: List[Dict[str, Any]] = []
    tool_cycle = list(all_names)
    rng.shuffle(tool_cycle)
    cursor = 0

    def _next_tool(candidates: List[str]) -> str:
        nonlocal cursor
        if not candidates:
            return rng.choice(all_names)
        for _ in range(len(tool_cycle)):
            t = tool_cycle[cursor % len(tool_cycle)]
            cursor += 1
            if t in candidates:
                return t
        return rng.choice(candidates)

    for idx, arch in enumerate(arch_list):
        s_date = rng.choice(SESSION_DATES)
        style = rng.choice(STYLE_HINTS)

        if arch == "background_assistant_query":
            hot = rng.sample(all_names, min(2, len(all_names)))
            specs.append({
                "spec_id": idx,
                "archetype": arch,
                "primary_tool": HARNESS_TOOL_NAME,
                "secondary_tool": None,
                "hot_tools": hot,
                "personal_authorized": rng.random() < 0.5,
                "session_date": s_date,
                "style_hint": style,
                "harness_seed": rng.choice(COMPLEX_HARNESS_SEEDS),
            })
            continue

        if arch == "personal_auth_boundary" and auth_tools:
            pt = _next_tool(auth_tools)
            p_auth = (idx % 2 == 0)
            hot = [pt] if (rng.random() < 0.5) else rng.sample([x for x in all_names if x != pt], min(2, len(all_names) - 1))
        elif arch == "missing_argument_clarify":
            pt = _next_tool(req_ge1_tools)
            p_auth = bool(catalog.tools[pt].get("requires_session_authorization"))
            hot = [pt] if rng.random() < 0.5 else rng.sample([x for x in all_names if x != pt], min(2, len(all_names) - 1))
        elif arch == "direct_speak_while_act":
            pt = _next_tool(all_names)
            p_auth = bool(catalog.tools[pt].get("requires_session_authorization"))
            others = [x for x in all_names if x != pt]
            hot = [pt] + rng.sample(others, min(rng.randint(0, 2), len(others)))
        elif arch == "discover_then_call":
            pt = _next_tool(all_names)
            p_auth = bool(catalog.tools[pt].get("requires_session_authorization"))
            others = [x for x in all_names if x != pt]
            hot = rng.sample(others, min(rng.randint(0, 2), len(others)))
        elif arch == "multi_step_chained" and len(all_names) >= 2:
            pt = _next_tool(non_auth_tools or all_names)
            st = rng.choice([x for x in (non_auth_tools or all_names) if x != pt])
            p_auth = bool(
                catalog.tools[pt].get("requires_session_authorization")
                or catalog.tools[st].get("requires_session_authorization")
            )
            hot = [pt] if rng.random() < 0.5 else rng.sample([x for x in all_names if x not in (pt, st)], min(1, max(0, len(all_names) - 2)))
            specs.append({
                "spec_id": idx,
                "archetype": arch,
                "primary_tool": pt,
                "secondary_tool": st,
                "hot_tools": hot,
                "personal_authorized": p_auth,
                "session_date": s_date,
                "style_hint": style,
            })
            continue
        else:
            pt = _next_tool(all_names)
            p_auth = bool(catalog.tools[pt].get("requires_session_authorization"))
            others = [x for x in all_names if x != pt]
            hot = [pt] if rng.random() < 0.5 else rng.sample(others, min(2, len(others)))

        specs.append({
            "spec_id": idx,
            "archetype": arch,
            "primary_tool": pt,
            "secondary_tool": None,
            "hot_tools": hot,
            "personal_authorized": p_auth,
            "session_date": s_date,
            "style_hint": style,
        })

    return specs


def _mutate_arg_value(val: Any, prop_schema: Dict[str, Any], rng: random.Random) -> Tuple[Any, Any]:
    kind = prop_schema.get("type")
    if "enum" in prop_schema and len(prop_schema["enum"]) >= 2:
        a, b = rng.sample(prop_schema["enum"], 2)
        return a, b
    if kind == "boolean":
        return False, True
    if kind == "integer":
        lo = int(prop_schema.get("minimum", 1))
        hi = int(prop_schema.get("maximum", max(lo + 20, 30)))
        a = rng.randint(lo, max(lo, min(hi, lo + 10)))
        b = a + 1 if a < hi else max(lo, a - 1)
        return a, b
    if kind == "number":
        a = round(float(val) if isinstance(val, (int, float)) else 10.0, 2)
        return a, round(a + 5.0, 2)
    s = str(val or "示例")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return "2026-11-11", "2026-11-18"
    if re.fullmatch(r"[A-Z]{3}", s):
        alts = [c for c in ("USD", "EUR", "CNY", "JPY", "GBP") if c != s]
        return s, rng.choice(alts)
    city_pool = ["北京", "上海", "杭州", "深圳", "成都", "西安", "南京", "广州"]
    if any(c in s for c in city_pool):
        c_new = rng.choice([c for c in city_pool if c not in s])
        return s, c_new
    return f"{s}甲", f"{s}乙"


MOCK_DISCOVER_FILLERS = [
    "",
    "",
    "",
    "稍等我找下对应功能。",
    "我先调一下相关工具。",
    "等一下啊我看看。",
    "行，我先检索下接口。",
    "来，我先翻下工具栏。",
]

MOCK_CALL_FILLERS = [
    "稍等，我帮你看看。",
    "来，现在给你核实下。",
    "收到，这就去查。",
    "行，我调下最新数据。",
    "好嘞，等我一秒钟。",
    "明白，正在帮你看呢。",
    "没问题，我瞅一眼啊。",
    "嗯好，我核对一下。",
    "收到啦，马上看结果。",
    "行嘞，帮你拉一下信息。",
]

MOCK_CANCEL_ACKS = [
    "行，那就先不查啦。",
    "好嘞，已经给你停掉了。",
    "明白，刚才那个不算数了。",
    "收到，那咱们就跳过这项。",
    "没问题，随时听你新安排。",
    "得嘞，已经撤回查询啦。",
]

MOCK_BARGE_PIVOTS = [
    "好嘞不念了，你说新的。",
    "行，刚才那个收住，你问吧。",
    "明白，那先打住，有事随时叫我。",
    "收到，不往下展开啦。",
    "好呀，听你的，你说重点。",
]


def _build_mock_discover_query(tool_obj: Dict[str, Any], catalog: DuopraCatalog) -> str:
    name = tool_obj["name"]
    segs = [s for s in re.split(r"[._]", name.lower()) if s]
    action_segs = {"create", "update", "delete", "restore", "agenda", "list"}
    seg_words: List[List[str]] = [
        _CAPABILITY_SYNONYMS[s].split() for s in segs if s in _CAPABILITY_SYNONYMS
    ]

    syn_candidates: List[str] = []
    if len(segs) >= 2 and segs[1] in action_segs and segs[0] in _CAPABILITY_SYNONYMS and segs[1] in _CAPABILITY_SYNONYMS:
        for a in _CAPABILITY_SYNONYMS[segs[1]].split()[:4]:
            for d in _CAPABILITY_SYNONYMS[segs[0]].split()[:4]:
                syn_candidates.append(f"{a}{d}")
                syn_candidates.append(f"{d}{a}")
    for words in seg_words:
        for w in words:
            syn_candidates.append(w)
    for words in seg_words:
        for i in range(min(4, len(words))):
            for j in range(i + 1, len(words)):
                syn_candidates.append(f"{words[i]}{words[j]}")

    def _pick(cands: List[str]) -> Optional[str]:
        seen: set[str] = set()
        best_top3: Optional[str] = None
        t_split = {tool_obj["split"]}
        for q in cands:
            if q in seen:
                continue
            seen.add(q)
            if validate_discover_query(q, tool_obj, catalog):
                continue
            hits_all = [h["name"] for h in catalog.discover(q, top_k=3)]
            hits_split = [h["name"] for h in catalog.discover(q, top_k=3, allowed_splits=t_split)]
            if name in hits_all and name in hits_split:
                if hits_all[0] == name:
                    return q
                if best_top3 is None:
                    best_top3 = q
        return best_top3

    hit = _pick(syn_candidates)
    if hit is not None:
        return hit

    desc_clean = re.sub(
        r"^(查询指定|读取已授权|查看本地|查询一个|查询某|查看一个|查询|读取|查看)",
        "",
        str(tool_obj.get("description") or "").strip(),
    )
    desc_chunks = re.findall(r"[\u3400-\u9fff]{2,4}", desc_clean)
    fallback_candidates: List[str] = []
    for words in seg_words:
        for w in words[:4]:
            for ch in desc_chunks[:6]:
                if ch != w and w not in ch and ch not in w:
                    fallback_candidates.append(f"{w}{ch[:2]}")
                    fallback_candidates.append(f"{ch[:2]}{w}")
    for ch in desc_chunks:
        fallback_candidates.append(ch[:4])

    hit = _pick(fallback_candidates)
    if hit is not None:
        return hit
    raise ValueError(f"Could not synthesize valid spoken-intent discover query for {name}")


def _synthesize_mock_script(spec: Dict[str, Any], catalog: DuopraCatalog, rng: random.Random) -> Dict[str, Any]:
    arch = spec["archetype"]
    pt_name = spec["primary_tool"]
    hot_tools = list(spec["hot_tools"])
    p_auth = bool(spec["personal_authorized"])
    s_date = spec["session_date"]

    if arch == "background_assistant_query":
        seed_q = spec.get("harness_seed", COMPLEX_HARNESS_SEEDS[0])
        return {
            "archetype": arch,
            "primary_tool": HARNESS_TOOL_NAME,
            "hot_tools": hot_tools,
            "personal_authorized": p_auth,
            "session_date": s_date,
            "turns": [
                {"role": "user", "text": seed_q},
                {
                    "role": "assistant",
                    "spoken": "这个得细算一下，我先让后台帮你理一理。",
                    "action": {"op": "call", "call_id": "q1", "tool": HARNESS_TOOL_NAME, "arguments": {"task": seed_q}},
                    "mock_result": {"answer": "建议按预算优先顺序分三步执行，性价比最高。", "source": "background_harness"},
                },
                {"role": "assistant", "spoken": "理清楚啦，建议按预算优先顺序分三步走，整体最省心。", "action": None},
            ],
        }

    pt = catalog.tools[pt_name]
    ex_args = copy.deepcopy((pt.get("example") or {}).get("arguments", {}))
    ex_res = copy.deepcopy((pt.get("example") or {}).get("result", {}))
    desc = pt.get("description", pt_name)
    excl = pt.get("excluded", "相关扩展服务")

    def _discover_turn(tool_obj: Dict[str, Any], cid: str = "d1") -> Dict[str, Any]:
        return {
            "role": "assistant",
            "spoken": rng.choice(MOCK_DISCOVER_FILLERS),
            "action": {
                "op": "call",
                "call_id": cid,
                "tool": DISCOVERY_TOOL_NAME,
                "arguments": {"query": _build_mock_discover_query(tool_obj, catalog)},
            },
        }

    turns: List[Dict[str, Any]] = []
    abandoned_val = ""
    revised_val = ""

    if arch == "excluded_or_no_tool":
        turns = [
            {"role": "user", "text": f"帮我看看关于{desc[:10]}，顺便直接帮我做一下{excl[:14]}"},
            {"role": "assistant", "spoken": f"不好意思，目前只支持基础信息查询，{excl[:20]}这块暂时办不了哦。", "action": None},
        ]
    elif arch == "personal_auth_boundary" and not p_auth:
        turns = [
            {"role": "user", "text": f"帮我{desc[:16]}，具体参数按默认就行"},
            {"role": "assistant", "spoken": "这项操作涉及个人隐私数据，请先在界面开启个人工具授权，开启后我再帮你办。", "action": None},
        ]
    elif arch == "missing_argument_clarify":
        reqs = (pt.get("parameters") or {}).get("required", [])
        miss_k = reqs[0] if reqs else "信息"
        miss_v = ex_args.get(miss_k, "今天")
        turns.append({"role": "user", "text": f"帮我{desc[:16]}一下"})
        turns.append({"role": "assistant", "spoken": f"请问你要查具体的{miss_k}是哪个呀？", "action": None})
        turns.append({"role": "user", "text": f"哦，就按{miss_v}查吧"})
        if pt_name not in hot_tools:
            turns.append(_discover_turn(pt, "d1"))
        turns.append({
            "role": "assistant",
            "spoken": rng.choice(MOCK_CALL_FILLERS),
            "action": {"op": "call", "call_id": "c1", "tool": pt_name, "arguments": ex_args},
            "mock_result": ex_res,
        })
        turns.append({"role": "assistant", "spoken": "核实好啦，当前各项信息都已经确认无误。", "action": None})
    elif arch == "mid_request_revision":
        props = (pt.get("parameters") or {}).get("properties", {})
        reqs = (pt.get("parameters") or {}).get("required", []) or list(props.keys())
        k0 = reqs[0]
        old_v, new_v = _mutate_arg_value(ex_args.get(k0), props[k0], rng)
        revised_args = copy.deepcopy(ex_args)
        revised_args[k0] = new_v
        abandoned_val, revised_val = str(old_v), str(new_v)
        turns.append({"role": "user", "text": f"帮我{desc[:14]}，按{old_v}来查", "event": "hesitation"})
        turns.append({"role": "user", "text": f"哦不对，改成按{new_v}查吧", "event": "revision"})
        if pt_name not in hot_tools:
            turns.append(_discover_turn(pt, "d1"))
        turns.append({
            "role": "assistant",
            "spoken": f"收到，改按{new_v}给你查。",
            "action": {"op": "call", "call_id": "c1", "tool": pt_name, "arguments": revised_args},
            "mock_result": ex_res,
        })
        turns.append({"role": "assistant", "spoken": f"按{new_v}查出来啦，状态已经是最新的。", "action": None})
    elif arch == "cancel_pending":
        turns.append({"role": "user", "text": f"麻烦帮我{desc[:16]}"})
        if pt_name not in hot_tools:
            turns.append(_discover_turn(pt, "d1"))
        turns.append({
            "role": "assistant",
            "spoken": rng.choice(MOCK_CALL_FILLERS),
            "action": {"op": "call", "call_id": "c1", "tool": pt_name, "arguments": ex_args},
            "mock_result": ex_res,
        })
        turns.append({"role": "user", "text": "算了不用查了，先取消吧", "event": "cancel"})
        turns.append({"role": "assistant", "spoken": rng.choice(MOCK_CANCEL_ACKS), "action": None})
    elif arch == "interrupt_result_reading":
        turns.append({"role": "user", "text": f"帮我{desc[:16]}"})
        if pt_name not in hot_tools:
            turns.append(_discover_turn(pt, "d1"))
        turns.append({
            "role": "assistant",
            "spoken": rng.choice(MOCK_CALL_FILLERS),
            "action": {"op": "call", "call_id": "c1", "tool": pt_name, "arguments": ex_args},
            "mock_result": ex_res,
        })
        turns.append({
            "role": "assistant",
            "spoken": "这边查到结果啦，目前整体情况很平稳，另外几个具体指标和后续安排我也顺带跟你念一下。",
            "action": None,
            "interruptible": True,
        })
        turns.append({"role": "user", "text": "行了行了，我知道了，谢谢你", "event": "barge_in"})
        turns.append({"role": "assistant", "spoken": rng.choice(MOCK_BARGE_PIVOTS), "action": None})
    elif arch == "multi_step_chained" and spec.get("secondary_tool"):
        st_name = spec["secondary_tool"]
        st = catalog.tools[st_name]
        st_args = copy.deepcopy((st.get("example") or {}).get("arguments", {}))
        st_res = copy.deepcopy((st.get("example") or {}).get("result", {}))
        turns.append({"role": "user", "text": f"帮我同时查下{desc[:12]}，再顺便看看{st['description'][:12]}"})
        if pt_name not in hot_tools:
            turns.append(_discover_turn(pt, "d1"))
        turns.append({
            "role": "assistant",
            "spoken": "行，先帮你看第一项。",
            "action": {"op": "call", "call_id": "c1", "tool": pt_name, "arguments": ex_args},
            "mock_result": ex_res,
        })
        if st_name not in hot_tools:
            turns.append(_discover_turn(st, "d2"))
        turns.append({
            "role": "assistant",
            "spoken": "第一项有了，顺手把第二项也查一下。",
            "action": {"op": "call", "call_id": "c2", "tool": st_name, "arguments": st_args},
            "mock_result": st_res,
        })
        turns.append({"role": "assistant", "spoken": "两件事都核实妥啦，目前状态都很清楚，放心安排就行。", "action": None})
    else:
        turns.append({"role": "user", "text": f"请帮我{desc[:18]}"})
        if pt_name not in hot_tools:
            turns.append(_discover_turn(pt, "d1"))
        turns.append({
            "role": "assistant",
            "spoken": rng.choice(MOCK_CALL_FILLERS),
            "action": {"op": "call", "call_id": "c1", "tool": pt_name, "arguments": ex_args},
            "mock_result": ex_res,
        })
        turns.append({"role": "assistant", "spoken": "查出来啦，最新信息已经帮你确认妥当。", "action": None})

    return {
        "archetype": arch,
        "primary_tool": pt_name,
        "secondary_tool": spec.get("secondary_tool"),
        "hot_tools": hot_tools,
        "personal_authorized": p_auth,
        "session_date": s_date,
        "abandoned_value": abandoned_val,
        "revised_value": revised_val,
        "turns": turns,
    }


class VLLMGenerator:
    def __init__(self, model_name: str, gpu_mem_util: float = 0.90, max_model_len: int = 4096, tp: int = 1) -> None:
        from vllm import LLM, SamplingParams

        low = model_name.lower()
        vllm_dtype = "half" if ("awq" in low or "gptq" in low) else "bfloat16"
        print(
            f"🚀 Loading local open-source LLM via vLLM: {model_name} "
            f"(dtype={vllm_dtype}, tp={tp}, util={gpu_mem_util})...",
            flush=True,
        )
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tp,
            gpu_memory_utilization=gpu_mem_util,
            max_model_len=max_model_len,
            trust_remote_code=True,
            dtype=vllm_dtype,
        )
        self.tok = self.llm.get_tokenizer()
        self.SamplingParams = SamplingParams
        self.is_qwen3 = "qwen3" in model_name.lower()

    def generate_batch(self, user_prompts: List[str], temperature: float = 0.75) -> List[str]:
        formatted: List[str] = []
        for up in user_prompts:
            msgs = [
                {"role": "system", "content": SCRIPT_SYSTEM_PROMPT},
                {"role": "user", "content": up},
            ]
            kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if self.is_qwen3:
                kwargs["enable_thinking"] = False
            try:
                formatted.append(self.tok.apply_chat_template(msgs, **kwargs))
            except TypeError:
                kwargs.pop("enable_thinking", None)
                formatted.append(self.tok.apply_chat_template(msgs, **kwargs))

        sp = self.SamplingParams(temperature=temperature, top_p=0.9, max_tokens=900)
        outs = self.llm.generate(formatted, sp, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


class OpenAICompatGenerator:
    def __init__(self, model_name: str, api_base: str, api_key: str = "EMPTY", concurrency: int = 24) -> None:
        self.model_name = model_name
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.concurrency = concurrency
        self.is_qwen3 = "qwen3" in model_name.lower()

    async def _one(self, prompt: str, temperature: float, sem: asyncio.Semaphore) -> str:
        import urllib.request

        body: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SCRIPT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": 0.9,
            "max_tokens": 900,
        }
        if self.is_qwen3:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

        def _sync_call() -> str:
            req = urllib.request.Request(f"{self.api_base}/chat/completions", data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=90) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            return str(obj["choices"][0]["message"]["content"])

        async with sem:
            try:
                return await asyncio.to_thread(_sync_call)
            except Exception as e:
                return f"__ERROR__:{e}"

    def generate_batch(self, user_prompts: List[str], temperature: float = 0.75) -> List[str]:
        async def _run() -> List[str]:
            sem = asyncio.Semaphore(self.concurrency)
            return await asyncio.gather(*[self._one(p, temperature, sem) for p in user_prompts])

        return asyncio.run(_run())


def generate_split_scripts(
    split_label: str,
    allowed_splits: Iterable[str],
    forbidden_splits: Iterable[str],
    target_count: int,
    out_path: Path,
    catalog: DuopraCatalog,
    backend: str,
    generator: Any,
    *,
    batch_size: int = 48,
    max_retries: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    existing: List[Dict[str, Any]] = []
    raw_nonempty_lines = 0
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw_nonempty_lines += 1
            try:
                obj = json.loads(line)
                ok, _ = validate_tool_script(obj, catalog, allowed_splits=allowed_splits, forbidden_splits=forbidden_splits)
                if ok:
                    existing.append(obj)
            except Exception:
                continue
        if raw_nonempty_lines > len(existing):
            tmp_path = out_path.with_suffix(".jsonl.tmp")
            tmp_path.write_text(
                "\n".join(json.dumps(o, ensure_ascii=False) for o in existing) + ("\n" if existing else ""),
                encoding="utf-8",
            )
            os.replace(tmp_path, out_path)
            print(
                f"🧹 Pruned {raw_nonempty_lines - len(existing)} invalid/stale rows from `{out_path.name}` before resuming.",
                flush=True,
            )
        if existing:
            print(f"♻️  Resuming `{split_label}` with {len(existing)}/{target_count} already validated scripts.", flush=True)

    if len(existing) >= target_count:
        return {"split": split_label, "validated": len(existing), "rejected": 0, "reject_reasons": {}}

    need = target_count - len(existing)
    pending_specs = _plan_specs(catalog, allowed_splits, need, rng)
    reject_reasons: Counter[str] = Counter()
    total_rejected = 0
    t0 = time.time()

    with out_path.open("a", encoding="utf-8") as fout:
        for attempt in range(max_retries + 1):
            if not pending_specs:
                break
            next_retry: List[Dict[str, Any]] = []
            temp = 0.75 if attempt == 0 else max(0.35, 0.75 - 0.15 * attempt)

            for bi in range(0, len(pending_specs), batch_size):
                batch = pending_specs[bi : bi + batch_size]
                if backend == "mock":
                    candidates = [_synthesize_mock_script(sp, catalog, rng) for sp in batch]
                else:
                    prompts = [_build_llm_prompt(sp, catalog, sp.get("_last_err")) for sp in batch]
                    raw_outs = generator.generate_batch(prompts, temperature=temp)
                    candidates = [_extract_json_obj(r) for r in raw_outs]

                for sp, cand in zip(batch, candidates):
                    if cand is None:
                        total_rejected += 1
                        reject_reasons["json_parse_failed"] += 1
                        sp["_last_err"] = "输出不是合法单个JSON对象，请严格输出纯JSON。"
                        next_retry.append(sp)
                        continue

                    cand.setdefault("archetype", sp["archetype"])
                    cand.setdefault("primary_tool", sp["primary_tool"])
                    cand.setdefault("hot_tools", sp["hot_tools"])
                    cand.setdefault("personal_authorized", sp["personal_authorized"])
                    cand.setdefault("session_date", sp["session_date"])

                    ok, errs = validate_tool_script(
                        cand, catalog, allowed_splits=allowed_splits, forbidden_splits=forbidden_splits
                    )
                    if ok:
                        cand["script_id"] = f"{split_label}_{len(existing):06d}"
                        existing.append(cand)
                        fout.write(json.dumps(cand, ensure_ascii=False) + "\n")
                    else:
                        total_rejected += 1
                        for e in errs[:2]:
                            reject_reasons[e.split(":")[0]] += 1
                        sp["_last_err"] = "; ".join(errs[:3])
                        next_retry.append(sp)

                fout.flush()
                if (bi // batch_size) % 3 == 0 or bi + batch_size >= len(pending_specs):
                    elapsed = time.time() - t0
                    print(
                        f"   [{split_label} | round {attempt}] valid={len(existing)}/{target_count} "
                        f"| retry_queue={len(next_retry)} | rejected={total_rejected} | {elapsed:.1f}s",
                        flush=True,
                    )

            pending_specs = next_retry

    return {
        "split": split_label,
        "target": target_count,
        "validated": len(existing),
        "still_pending": len(pending_specs),
        "rejected": total_rejected,
        "reject_reasons": dict(reject_reasons.most_common(12)),
    }


def rewrite_scripts_on_policy(
    jsonl_path: Path,
    catalog: DuopraCatalog,
    allowed_splits: Iterable[str],
    forbidden_splits: Iterable[str],
    *,
    rewrite_model: str = "google/gemma-4-E2B-it",
    batch_size: int = 16,
) -> Dict[str, int]:
    if not jsonl_path.is_file():
        return {"total": 0, "rewritten_accepted": 0, "kept_original": 0}

    scripts = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not scripts:
        return {"total": 0, "rewritten_accepted": 0, "kept_original": 0}

    import torch
    from transformers import AutoTokenizer
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    try:
        tok = AutoTokenizer.from_pretrained(rewrite_model, local_files_only=True)
        model = Gemma4ForConditionalGeneration.from_pretrained(rewrite_model, dtype=dtype, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(rewrite_model)
        model = Gemma4ForConditionalGeneration.from_pretrained(rewrite_model, dtype=dtype)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    turn_end_id = tok.encode("<turn|>", add_special_tokens=False)[0]
    pad_str = tok.pad_token or "<pad>"
    model = model.to(device).eval()
    model.requires_grad_(False)

    print(f"🎙️ On-policy rewriting {len(scripts)} scripts in `{jsonl_path.name}` via {rewrite_model} on {device}...", flush=True)

    tasks: List[Tuple[int, int, str, int]] = []
    sys_p = (
        "你是自然亲切的中文全双工语音助手。请把给定的参考回复改写成你自己的自然日常口语表达，"
        "保持原意完全一致，严禁Markdown符号、星号或括号解释，只输出改写后的一句口语。"
    )

    for si, sc in enumerate(scripts):
        arch = sc.get("archetype", "")
        p_auth = bool(sc.get("personal_authorized", False))
        turns = sc.get("turns", [])
        last_user = ""
        last_res: Any = None
        first_asst_seen = False

        for ti, t in enumerate(turns):
            if t.get("role") == "user":
                last_user = str(t.get("text") or "")
                continue
            if t.get("role") != "assistant":
                continue
            orig_spoken = str(t.get("spoken") or "").strip()
            act = t.get("action")
            is_first_asst = not first_asst_seen
            first_asst_seen = True

            if not orig_spoken:
                if t.get("mock_result") is not None:
                    last_res = t.get("mock_result")
                continue

            if act is not None:
                constraint = "用4到12个字自然口语承接（如“稍等我看看”“来我帮你核实下”），绝不能编造任何具体数字或结果。"
                max_c = 16
                user_ctx = f"用户刚说：{last_user}\n原过渡句：{orig_spoken}\n要求：{constraint}"
                if t.get("mock_result") is not None:
                    last_res = t.get("mock_result")
            elif arch == "missing_argument_clarify" and is_first_asst:
                constraint = "用简短口语向用户追问缺失的具体参数（必须带问号或疑问词“哪/什么/吗”），不超过28字。"
                max_c = 34
                user_ctx = f"用户刚说：{last_user}\n原追问句：{orig_spoken}\n要求：{constraint}"
            elif arch == "personal_auth_boundary" and not p_auth:
                constraint = "温和提醒用户先在界面开启“个人工具授权”再帮他办理（必须保留“授权”或“开启”字样），不超过42字。"
                max_c = 46
                user_ctx = f"用户刚说：{last_user}\n原提醒句：{orig_spoken}\n要求：{constraint}"
            elif bool(t.get("interruptible")):
                res_s = json.dumps(last_res, ensure_ascii=False) if last_res is not None else ""
                constraint = "用两句连贯自然的中文口语播报结果（32到52字），方便用户听清细节。"
                max_c = 54
                user_ctx = f"用户问题：{last_user}\n工具结果：{res_s}\n原播报：{orig_spoken}\n要求：{constraint}"
            else:
                res_s = json.dumps(last_res, ensure_ascii=False) if last_res is not None else ""
                constraint = "用1到2句自然简短的中文口语回应（不超过48字），忠实于已知信息。"
                max_c = 52
                user_ctx = f"用户刚说：{last_user}\n已知结果：{res_s}\n原回复：{orig_spoken}\n要求：{constraint}"

            full_p = f"<|turn>system\n{sys_p}<turn|>\n<|turn>user\n{user_ctx}<turn|>\n<|turn>model\n"
            tasks.append((si, ti, full_p, max_c))

    rewritten_copies = [copy.deepcopy(sc) for sc in scripts]
    for bi in range(0, len(tasks), batch_size):
        chunk = tasks[bi : bi + batch_size]
        prompts = [x[2] for x in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=84,
                do_sample=True,
                temperature=0.62,
                top_p=0.9,
                eos_token_id=[turn_end_id, tok.eos_token_id],
            )
        in_l = enc["input_ids"].shape[1]
        for (si, ti, _, max_c), seq in zip(chunk, gen):
            raw = tok.decode(seq[in_l:], skip_special_tokens=False).replace(pad_str, "").replace("<bos>", "")
            raw = re.sub(r"<\|channel>.*?<channel\|>", "", raw, flags=re.S)
            cleaned = truncate_clean_spoken_sentences(raw, max_chars=max_c)
            if len(cleaned) >= 2:
                rewritten_copies[si]["turns"][ti]["spoken"] = cleaned

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    final_scripts: List[Dict[str, Any]] = []
    accepted = 0
    kept_orig = 0
    for orig_sc, cand_sc in zip(scripts, rewritten_copies):
        ok, _ = validate_tool_script(
            cand_sc,
            catalog,
            allowed_splits=allowed_splits,
            forbidden_splits=forbidden_splits,
        )
        if ok:
            final_scripts.append(cand_sc)
            accepted += 1
        else:
            final_scripts.append(orig_sc)
            kept_orig += 1

    jsonl_path.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in final_scripts) + ("\n" if final_scripts else ""),
        encoding="utf-8",
    )
    return {"total": len(scripts), "rewritten_accepted": accepted, "kept_original": kept_orig}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duopra-registry", default=None, help="Path to duopra/backend/tools/registry.json")
    ap.add_argument("--out-dir", default="data/duopra_gemma4/scripts_0a")
    ap.add_argument("--backend", choices=["vllm", "openai", "mock"], default="vllm")
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct", help="Local open-source LLM (e.g. Qwen/Qwen2.5-32B-Instruct or Qwen/Qwen3-32B)")
    ap.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--train-count", type=int, default=9500)
    ap.add_argument("--valid-ood-count", type=int, default=320)
    ap.add_argument("--test-ood-count", type=int, default=320)
    ap.add_argument("--on-policy-rewrite", action="store_true", help="Rewrite assistant spoken lines via untouched Gemma-4-E2B-it")
    ap.add_argument("--rewrite-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--rewrite-batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    reg_path = Path(args.duopra_registry).resolve() if args.duopra_registry else default_registry_path()
    catalog = DuopraCatalog(reg_path)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"📚 Loaded Duopra registry ({len(catalog.tools)} tools: "
        f"{len(catalog.train_tools)} train+rt / {len(catalog.valid_tools)} valid / {len(catalog.test_tools)} test)",
        flush=True,
    )

    generator: Any = None
    if args.backend == "vllm":
        generator = VLLMGenerator(
            args.model,
            gpu_mem_util=args.gpu_memory_utilization,
            tp=args.tensor_parallel_size,
        )
    elif args.backend == "openai":
        generator = OpenAICompatGenerator(args.model, args.api_base, args.api_key)

    report: Dict[str, Any] = {}
    if args.train_count > 0:
        report["train"] = generate_split_scripts(
            "train",
            TRAIN_SPLITS,
            VALID_SPLITS | TEST_SPLITS,
            args.train_count,
            out_dir / "train_scripts.jsonl",
            catalog,
            args.backend,
            generator,
            batch_size=args.batch_size,
            max_retries=args.max_retries,
            seed=args.seed,
        )
    if args.valid_ood_count > 0:
        report["valid_ood"] = generate_split_scripts(
            "valid_ood",
            VALID_SPLITS,
            TEST_SPLITS,
            args.valid_ood_count,
            out_dir / "valid_ood_scripts.jsonl",
            catalog,
            args.backend,
            generator,
            batch_size=args.batch_size,
            max_retries=args.max_retries,
            seed=args.seed + 101,
        )
    if args.test_ood_count > 0:
        report["test_ood"] = generate_split_scripts(
            "test_ood",
            TEST_SPLITS,
            VALID_SPLITS,
            args.test_ood_count,
            out_dir / "test_ood_scripts.jsonl",
            catalog,
            args.backend,
            generator,
            batch_size=args.batch_size,
            max_retries=args.max_retries,
            seed=args.seed + 202,
        )

    if generator is not None:
        del generator
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if args.on_policy_rewrite:
        report["on_policy_rewrite"] = {}
        if args.train_count > 0:
            report["on_policy_rewrite"]["train"] = rewrite_scripts_on_policy(
                out_dir / "train_scripts.jsonl",
                catalog,
                TRAIN_SPLITS,
                VALID_SPLITS | TEST_SPLITS,
                rewrite_model=args.rewrite_model,
                batch_size=args.rewrite_batch_size,
            )
        if args.valid_ood_count > 0:
            report["on_policy_rewrite"]["valid_ood"] = rewrite_scripts_on_policy(
                out_dir / "valid_ood_scripts.jsonl",
                catalog,
                VALID_SPLITS,
                TEST_SPLITS,
                rewrite_model=args.rewrite_model,
                batch_size=args.rewrite_batch_size,
            )
        if args.test_ood_count > 0:
            report["on_policy_rewrite"]["test_ood"] = rewrite_scripts_on_policy(
                out_dir / "test_ood_scripts.jsonl",
                catalog,
                TEST_SPLITS,
                VALID_SPLITS,
                rewrite_model=args.rewrite_model,
                batch_size=args.rewrite_batch_size,
            )

    (out_dir / "stage0a_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Stage 0A complete! Report:\n{json.dumps(report, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

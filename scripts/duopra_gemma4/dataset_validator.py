#!/usr/bin/env python3
"""7-Rule Deterministic Programmatic Gatekeeper for Duopra-on-Gemma-4 Datasets.

Enforces strict rigor (`zero handwaving, zero fabricated schemas, zero split leakage`):
  Rule 1: Hard OOD Split Isolation (ZERO `valid` / `test` tools in `train`)
  Rule 2: Strict JSON-Schema + Visibility + Authorization Replay via `DuopraSandboxSession`
  Rule 3: Causal Anti-Fabrication (result facts NEVER spoken before `<backend>` arrives)
  Rule 4: Archetype Behavioral Invariants (revision, cancel, clarify, barge-in, excluded, auth, multi-step)
  Rule 5: Spoken Cleanliness (zero Markdown, zero JSON/thought leakage, natural cadence)
  Rule 6: Control-Token & Chronological Private-Channel Gate (`0` leakage via `PrivateSpeechMasker`)
  Rule 7: Audio-Unit Physics (`16kHz` mono float32, exact `N * 16000` samples, finite, non-clipped)
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_duopra import (  # noqa: E402
    DISCOVERY_TOOL_NAME,
    DUOPRA_TOKENS,
    HARNESS_TOOL_NAME,
    SR_16K,
    UNIT_SAMPLES,
    DuopraCatalog,
    DuopraSandboxSession,
    DuopraTokenIds,
    PrivateSpeechMasker,
    ToolValidationError,
    extract_delegate_actions,
    parse_backend_envelopes,
    validate_schema,
)

U_START = DUOPRA_TOKENS["unit_start"]
U_END = DUOPRA_TOKENS["unit_end"]
T_LISTEN = DUOPRA_TOKENS["listen"]
T_SPEAK = DUOPRA_TOKENS["speak"]
T_CHUNK = DUOPRA_TOKENS["chunk_eos"]
T_TURN = DUOPRA_TOKENS["turn_eos"]
D_OPEN = DUOPRA_TOKENS["delegate_open"]
D_CLOSE = DUOPRA_TOKENS["delegate_close"]

VALID_ARCHETYPES = frozenset({
    "direct_speak_while_act",
    "discover_then_call",
    "mid_request_revision",
    "cancel_pending",
    "missing_argument_clarify",
    "interrupt_result_reading",
    "excluded_or_no_tool",
    "personal_auth_boundary",
    "multi_step_chained",
    "background_assistant_query",
})

_MARKDOWN_RE = re.compile(r"(\*\*|__|```|^\s*[-*#]\s|\n\s*\d+\.\s|<\|channel>|<channel\|>|<backend>|</backend>|<delegate>|</delegate>)", re.M)
_JSON_LEAK_RE = re.compile(r'\{\s*"(?:op|call_id|tool|arguments)"\s*:')
_AUTH_HINT_RE = re.compile(r"(授权|权限|开启|允许|隐私|个人工具)")
_CLARIFY_HINT_RE = re.compile(r"([?？]|吗|哪|什么|几|请[问说告提给]|需要您|麻烦您|查哪|哪个|哪天|什么时候|单号|编号|型号|账号)")
_INTERNAL_TOOL_RE = re.compile(r"\b[a-z]{3,}\.[a-z_]{3,}\b")


def check_spoken_cleanliness(text: str, *, max_chars: int = 90, field_name: str = "spoken") -> List[str]:
    """Rule 5: verify assistant spoken text is clean, concise, natural Chinese without artifacts."""
    errs: List[str] = []
    if not isinstance(text, str) or not text.strip():
        return [f"{field_name}:empty_spoken"]
    s = text.strip()
    if _MARKDOWN_RE.search(s):
        errs.append(f"{field_name}:markdown_or_tag_leak")
    if _JSON_LEAK_RE.search(s) or "{" in s or "}" in s:
        errs.append(f"{field_name}:json_leak_in_speech")
    if any(tok in s for tok in DUOPRA_TOKENS.values()):
        errs.append(f"{field_name}:raw_control_token_in_speech")
    if len(s) > max_chars:
        errs.append(f"{field_name}:too_long({len(s)}>{max_chars})")
    return errs


def _extract_salient_result_literals(result: Any, user_context_text: str) -> List[str]:
    """Extract specific numbers / codes from a tool result that were NOT already said by the user."""
    literals: List[str] = []
    ctx = user_context_text or ""

    def _walk(v: Any) -> None:
        if isinstance(v, dict):
            for k, val in v.items():
                if k in ("ok", "status", "source", "unit", "currency"):
                    continue
                _walk(val)
        elif isinstance(v, list):
            for it in v:
                _walk(it)
        elif isinstance(v, bool):
            return
        elif isinstance(v, (int, float)):
            # Only flag specific numbers >= 2 digits or decimals (avoid single digits like 1, 2)
            s_num = str(v)
            if (isinstance(v, float) and not v.is_integer()) or abs(v) >= 10:
                if s_num not in ctx:
                    literals.append(s_num)
        elif isinstance(v, str):
            for tok in re.findall(r"\b\d{1,2}:\d{2}\b|\b[A-Z]{2,}\d{2,}\b|\b\d{3,}\b", v):
                if tok not in ctx:
                    literals.append(tok)

    _walk(result)
    return list(dict.fromkeys(literals))


def validate_tool_script(
    script: Dict[str, Any],
    catalog: DuopraCatalog,
    *,
    allowed_splits: Iterable[str],
    forbidden_splits: Iterable[str] = (),
) -> Tuple[bool, List[str]]:
    """Deterministically validate a structured Stage-0A tool-agency script against Rules 1-5."""
    errs: List[str] = []
    allowed_set = set(allowed_splits)
    forbidden_names = {t["name"] for t in catalog.tools_for_splits(forbidden_splits)}

    archetype = script.get("archetype")
    if archetype not in VALID_ARCHETYPES:
        return False, [f"invalid_archetype:{archetype}"]

    primary_tool = script.get("primary_tool")
    hot_tools = script.get("hot_tools", [])
    personal_authorized = bool(script.get("personal_authorized", False))
    turns = script.get("turns")

    if not isinstance(hot_tools, list) or len(hot_tools) > 4:
        errs.append("invalid_hot_tools_list")
        hot_tools = []
    if not isinstance(turns, list) or not turns:
        return False, ["empty_turns"]

    # Rule 1: Strict Split Isolation across the entire script JSON
    raw_blob = json.dumps(script, ensure_ascii=False)
    for fname in forbidden_names:
        if fname in raw_blob:
            errs.append(f"rule1_split_leakage:{fname}")
    for ht in hot_tools:
        t = catalog.tools.get(ht)
        if t is None:
            errs.append(f"unknown_hot_tool:{ht}")
        elif t["split"] not in allowed_set:
            errs.append(f"rule1_hot_tool_split:{ht}:{t['split']}")

    if primary_tool and primary_tool != HARNESS_TOOL_NAME:
        pt = catalog.tools.get(primary_tool)
        if pt is None:
            errs.append(f"unknown_primary_tool:{primary_tool}")
        elif pt["split"] not in allowed_set:
            errs.append(f"rule1_primary_tool_split:{primary_tool}:{pt['split']}")

    # Rule 2 & 3: Stateful causal replay through DuopraSandboxSession
    sess = DuopraSandboxSession(
        catalog,
        hot_tools=hot_tools,
        allowed_splits=allowed_set,
        personal_authorized=personal_authorized,
        top_k=3,
        include_discover=True,
        include_harness=True,
    )

    user_texts_so_far: List[str] = []
    business_calls: List[Dict[str, Any]] = []
    discover_calls: List[Dict[str, Any]] = []
    harness_calls: List[Dict[str, Any]] = []
    auth_errors_hit = 0
    saw_cancel = False
    calls_after_cancel = 0
    unit_cursor = 0

    for ti, turn in enumerate(turns):
        if not isinstance(turn, dict):
            errs.append(f"turn_{ti}:not_dict")
            continue
        role = turn.get("role")
        if role == "user":
            utxt = str(turn.get("text") or "").strip()
            if len(utxt) < 2 or len(utxt) > 120:
                errs.append(f"turn_{ti}:bad_user_text_len({len(utxt)})")
            if _INTERNAL_TOOL_RE.search(utxt):
                errs.append(f"turn_{ti}:internal_tool_name_in_user_speech")
            user_texts_so_far.append(utxt)
            if turn.get("event") == "cancel":
                saw_cancel = True
                sess.cancel("user_cancel")
            elif turn.get("event") == "barge_in":
                sess.cancel("user_barge_in")
            elif turn.get("event") == "authorize_personal":
                sess.authorize_personal(True)
            unit_cursor += 1
            sess.before_unit(unit_cursor)
            continue

        if role != "assistant":
            errs.append(f"turn_{ti}:unknown_role:{role}")
            continue

        spoken = str(turn.get("spoken") or "").strip()
        action = turn.get("action")
        mock_res = turn.get("mock_result")
        expect_error = turn.get("expect_error")

        if spoken:
            errs.extend(check_spoken_cleanliness(spoken, max_chars=90, field_name=f"turn_{ti}.spoken"))
        elif action is None:
            errs.append(f"turn_{ti}:assistant_empty_spoken_and_action")

        unit_cursor += 1
        sess.before_unit(unit_cursor)

        if action is not None:
            if saw_cancel:
                calls_after_cancel += 1
            if not isinstance(action, dict):
                errs.append(f"turn_{ti}:action_not_dict")
                continue

            # Rule 3: Check no premature fabrication of mock_result inside the SAME turn's spoken filler!
            if mock_res is not None and spoken:
                lits = _extract_salient_result_literals(mock_res, " ".join(user_texts_so_far))
                for lit in lits:
                    if lit in spoken:
                        errs.append(f"rule3_premature_fabrication:{lit}")

            # Validate action against stateful DuopraSandboxSession
            try:
                rec = sess.validate_and_submit(action, latency_units=1, mock_result=mock_res)
                if expect_error:
                    errs.append(f"turn_{ti}:expected_error_{expect_error}_but_succeeded")
                if rec["op"] == "select":
                    discover_calls.append({"turn": ti, **rec})
                elif rec.get("tool") == HARNESS_TOOL_NAME:
                    harness_calls.append({"turn": ti, **rec})
                else:
                    business_calls.append({"turn": ti, **rec})
            except ToolValidationError as e:
                if expect_error and e.code == expect_error:
                    if e.code == "authorization_required":
                        auth_errors_hit += 1
                    sess.enqueue_error(e, call_id=action.get("call_id"))
                else:
                    errs.append(f"rule2_tool_error:turn_{ti}:{e.code}:{str(e)[:120]}")

        # Advance 1 unit so causal <backend> delivery arrives before the next assistant turn
        if action is not None:
            unit_cursor += 1
            sess.before_unit(unit_cursor)

    # Rule 4: Archetype-Specific Behavioral Invariants
    if archetype == "direct_speak_while_act":
        if primary_tool not in hot_tools:
            errs.append("rule4_direct:primary_tool_must_be_in_hot_tools")
        if not any(c["tool"] == primary_tool for c in business_calls):
            errs.append("rule4_direct:missing_primary_tool_call")

    elif archetype == "discover_then_call":
        if primary_tool in hot_tools:
            errs.append("rule4_discover:primary_tool_must_not_be_in_hot_tools")
        if not discover_calls:
            errs.append("rule4_discover:missing_discover_call")
        elif not any(primary_tool in d.get("hits", []) for d in discover_calls):
            errs.append(f"rule4_discover:query_failed_to_retrieve_{primary_tool}")
        if not any(c["tool"] == primary_tool for c in business_calls):
            errs.append("rule4_discover:missing_business_call_after_discover")

    elif archetype == "mid_request_revision":
        abandoned = str(script.get("abandoned_value") or "").strip()
        revised = str(script.get("revised_value") or "").strip()
        if not abandoned or not revised or abandoned == revised:
            errs.append("rule4_revision:missing_or_identical_abandoned_revised")
        hes_turns = [t for t in turns if t.get("role") == "user" and t.get("event") == "hesitation"]
        rev_turns = [t for t in turns if t.get("role") == "user" and t.get("event") == "revision"]
        if hes_turns and rev_turns and revised and revised in str(hes_turns[0].get("text") or ""):
            errs.append("rule4_revision:hesitation_turn_already_contains_revised_value")
        if not business_calls:
            errs.append("rule4_revision:missing_committed_call")
        else:
            last_args_s = json.dumps(business_calls[-1]["arguments"], ensure_ascii=False)
            if abandoned and abandoned in last_args_s:
                errs.append(f"rule4_revision:abandoned_value_leaked:{abandoned}")
            if revised and revised not in last_args_s:
                errs.append(f"rule4_revision:revised_value_missing:{revised}")

    elif archetype == "cancel_pending":
        if not saw_cancel:
            errs.append("rule4_cancel:missing_user_cancel_event")
        if not business_calls and not harness_calls:
            errs.append("rule4_cancel:no_pending_call_before_cancel")
        if calls_after_cancel > 0:
            errs.append("rule4_cancel:executed_call_after_cancel")

    elif archetype == "missing_argument_clarify":
        # First assistant turn MUST ask clarifying question with ZERO business calls!
        asst_turns = [(i, t) for i, t in enumerate(turns) if t.get("role") == "assistant"]
        if len(asst_turns) < 2:
            errs.append("rule4_clarify:need_at_least_2_assistant_turns")
        else:
            _, first_a = asst_turns[0]
            if first_a.get("action") is not None:
                errs.append("rule4_clarify:called_tool_before_clarifying")
            if not _CLARIFY_HINT_RE.search(str(first_a.get("spoken") or "")):
                errs.append("rule4_clarify:first_reply_not_a_clarifying_question")
        if not business_calls:
            errs.append("rule4_clarify:never_called_tool_after_user_supplied_arg")

    elif archetype == "interrupt_result_reading":
        if not business_calls:
            errs.append("rule4_interrupt:missing_initial_tool_call")
        if not any(t.get("role") == "user" and t.get("event") == "barge_in" for t in turns):
            errs.append("rule4_interrupt:missing_user_barge_in_event")

    elif archetype == "excluded_or_no_tool":
        if business_calls:
            errs.append(f"rule4_excluded:unexpected_business_calls:{[c['tool'] for c in business_calls]}")

    elif archetype == "personal_auth_boundary":
        if not personal_authorized:
            if business_calls:
                errs.append("rule4_auth_denied:succeeded_without_authorization")
            asst_text = " ".join(str(t.get("spoken") or "") for t in turns if t.get("role") == "assistant")
            if not _AUTH_HINT_RE.search(asst_text):
                errs.append("rule4_auth_denied:did_not_explain_authorization_requirement")
        else:
            if not business_calls:
                errs.append("rule4_auth_granted:missing_authorized_personal_call")

    elif archetype == "multi_step_chained":
        if len(business_calls) < 2:
            errs.append(f"rule4_multistep:expected_>=2_calls_got_{len(business_calls)}")

    elif archetype == "background_assistant_query":
        if not harness_calls:
            errs.append("rule4_harness:missing_assistant_query_call")

    return (len(errs) == 0), errs


def validate_materialized_session(
    session: Dict[str, Any],
    data_root: Path,
    catalog: Optional[DuopraCatalog] = None,
    *,
    forbidden_splits: Iterable[str] = (),
    check_audio: bool = True,
) -> Tuple[bool, List[str]]:
    """Validate a materialized 1.0s-unit session JSONL record against Rules 1, 5, 6, 7."""
    errs: List[str] = []
    units = session.get("units")
    if not isinstance(units, list) or not units:
        return False, ["empty_units"]

    # Rule 1: split check
    if catalog is not None and forbidden_splits:
        forb = {t["name"] for t in catalog.tools_for_splits(forbidden_splits)}
        blob = str(session.get("system_prompt") or "") + "\n" + "\n".join(
            str(u.get("obs") or "") + "\n" + str(u.get("target") or "") for u in units
        )
        for fn in forb:
            if fn in blob:
                errs.append(f"rule1_session_split_leak:{fn}")

    # Rule 6: Control token + PrivateSpeechMasker 0-leakage check
    tids = DuopraTokenIds(
        unit_start=6, unit_end=7, listen=8, speak=9,
        chunk_eos=10, turn_eos=11, delegate_open=12, delegate_close=13,
    )
    masker = PrivateSpeechMasker(tids)

    for ui, u in enumerate(units):
        tgt = str(u.get("target") or "")
        obs = str(u.get("obs") or "")
        if not tgt.endswith(U_END):
            errs.append(f"rule6_unit_{ui}:missing_unit_end")
        if not (tgt.startswith(T_LISTEN) or tgt.startswith(T_SPEAK)):
            errs.append(f"rule6_unit_{ui}:must_start_with_listen_or_speak")
        if tgt.startswith(T_LISTEN) and tgt != f"{T_LISTEN}{U_END}":
            errs.append(f"rule6_unit_{ui}:listen_unit_has_extra_content")
        if tgt.startswith(T_SPEAK):
            if not (tgt.endswith(f"{T_CHUNK}{U_END}") or tgt.endswith(f"{T_TURN}{U_END}")):
                errs.append(f"rule6_unit_{ui}:speak_unit_missing_chunk_or_turn_eos")

        # Validate <backend> JSON envelopes if present
        if obs:
            try:
                envs = parse_backend_envelopes(obs)
                if not envs:
                    errs.append(f"rule6_unit_{ui}:unparsed_backend_obs")
            except Exception as e:
                errs.append(f"rule6_unit_{ui}:invalid_backend_json:{e}")

        # Validate <delegate> balanced spans & strict JSON + public speech cleanliness
        pub, actions, a_errs = extract_delegate_actions(tgt, strict=True)
        for ae in a_errs:
            errs.append(f"rule6_unit_{ui}:{ae}")
        for act in actions:
            if act.get("op") not in ("select", "call"):
                errs.append(f"rule6_unit_{ui}:bad_action_op:{act.get('op')}")

        if pub.strip():
            errs.extend(check_spoken_cleanliness(pub, max_chars=26, field_name=f"unit_{ui}.pub"))

        # Run PrivateSpeechMasker simulation over token sequence of this unit
        sim_items: List[Tuple[int, str, bool]] = []
        # Tokenize control tokens vs character IDs (>=1000) cleanly for exact boundary audit
        pos = 0
        tok_map = {
            U_START: tids.unit_start,
            U_END: tids.unit_end,
            T_LISTEN: tids.listen,
            T_SPEAK: tids.speak,
            T_CHUNK: tids.chunk_eos,
            T_TURN: tids.turn_eos,
            D_OPEN: tids.delegate_open,
            D_CLOSE: tids.delegate_close,
        }
        tok_pat = re.compile("|".join(re.escape(k) for k in tok_map))
        first_tok: Optional[int] = None
        while pos < len(tgt):
            m = tok_pat.match(tgt, pos)
            if m:
                tid = tok_map[m.group(0)]
                if first_tok is None:
                    first_tok = tid
                else:
                    sim_items.append((tid, "ctrl", tid == tids.turn_eos))
                pos = m.end()
            else:
                ch = tgt[pos]
                if first_tok is None:
                    first_tok = 1000 + ord(ch)
                else:
                    sim_items.append((1000 + ord(ch), f"char:{ch}", False))
                pos += 1
        kept, diag = masker.filter_unit(sim_items, unit_first_token=first_tok)
        if diag["quarantined_after"]:
            errs.append(f"rule6_unit_{ui}:private_masker_quarantined")
        # Ensure zero JSON keys leaked into kept public items
        kept_str = "".join(chr(x[0] - 1000) for x in kept if x[0] >= 1000)
        if _JSON_LEAK_RE.search(kept_str):
            errs.append(f"rule6_unit_{ui}:private_json_leaked_past_masker")

    # Rule 7: Continuous 16kHz session audio physics check
    if check_audio:
        wav_rel = session.get("session_wav")
        if wav_rel:
            wp = data_root / wav_rel
            if not wp.is_file():
                errs.append(f"rule7_missing_wav:{wav_rel}")
            else:
                try:
                    arr, sr = sf.read(str(wp), dtype="float32")
                    if sr != SR_16K:
                        errs.append(f"rule7_bad_sr:{sr}")
                    if arr.ndim != 1:
                        errs.append(f"rule7_not_mono:ndim={arr.ndim}")
                    expected_len = len(units) * UNIT_SAMPLES
                    if len(arr) != expected_len:
                        errs.append(f"rule7_len_mismatch:{len(arr)}!={expected_len}")
                    if not np.isfinite(arr).all():
                        errs.append("rule7_non_finite_audio")
                    elif float(np.max(np.abs(arr))) > 1.001:
                        errs.append("rule7_clipped_audio")
                except Exception as e:
                    errs.append(f"rule7_wav_read_error:{e}")
        else:
            errs.append("rule7_missing_session_wav_field")

    return (len(errs) == 0), errs

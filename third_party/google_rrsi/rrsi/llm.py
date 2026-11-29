# Copyright 2026 The rrsi Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-backend LLM client for the three RRSI search roles (proposer, analyst, critic).

Supports (in priority order, or selectable via `RRSI_LLM_BACKEND`):
  1. `gemini`       : Google Gemini API (`GEMINI_API_KEYS`, `GEMINI_API_KEY`, or `GOOGLE_API_KEY`)
                      via pure stdlib HTTPS (zero extra dependencies; default `gemini-2.5-flash`).
  2. `vertex`       : Upstream Google Research `AnthropicVertex` (`RRSI_VERTEX_PROJECTS`).
  3. `openai`       : Any OpenAI-compatible `/v1/chat/completions` (`OPENAI_API_KEY`, `OPENAI_BASE_URL`).
  4. `local_gemma4` : Self-contained local GPU `google/gemma-4-E2B-it` Model Gateway
                      (`RRSI_LOCAL_GATEWAY_URL`, default `http://127.0.0.1:8997/llm_generate`),
                      allowing zero-API-key recursive self-improvement on Colab GPUs!
"""

from __future__ import annotations

import itertools
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

MODEL = os.environ.get("RRSI_SEARCH_MODEL", "")
_PROJECTS = [
    {"project_id": p.strip(), "region": os.environ.get("RRSI_VERTEX_REGION", "global")}
    for p in os.environ.get("RRSI_VERTEX_PROJECTS", "").split(",")
    if p.strip()
]
MAX_TOKENS = 20_000

_clients: dict = {}
_clients_lock = threading.Lock()
_rr = itertools.count()
_JSON_SUFFIX = (
    "\n\nOutput ONLY a single valid JSON object. No prose before or "
    "after, no markdown fences."
)


def _gemini_keys() -> list[str]:
    multi = [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]
    if multi:
        return multi
    single = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    return [single] if single else []


def _detect_backend() -> str:
    explicit = os.environ.get("RRSI_LLM_BACKEND", "").strip().lower()
    if explicit in ("gemini", "vertex", "openai", "local_gemma4"):
        return explicit
    if _gemini_keys():
        return "gemini"
    if _PROJECTS:
        return "vertex"
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return "openai"
    return "local_gemma4"


def _client_for(idx: int):
    from anthropic import AnthropicVertex
    if not _PROJECTS:
        raise RuntimeError(
            "set GEMINI_API_KEY, OPENAI_API_KEY, RRSI_VERTEX_PROJECTS, "
            "or start the local Gemma-4 GPU gateway"
        )
    with _clients_lock:
        c = _clients.get(idx)
        if c is None:
            c = AnthropicVertex(**_PROJECTS[idx])
            _clients[idx] = c
        return c


def extract_json(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    if not t.startswith("{") and not t.startswith("["):
        start = min([i for i in (t.find("{"), t.find("[")) if i != -1], default=-1)
        if start != -1:
            t = t[start:]
    if t and t[0] == "{" and not t.endswith("}"):
        end = t.rfind("}")
        if end != -1:
            t = t[: end + 1]
    if t and t[0] == "[" and not t.endswith("]"):
        end = t.rfind("]")
        if end != -1:
            t = t[: end + 1]
    return t


def _resolve_model(backend: str, requested: str | None) -> str:
    cand = (requested or MODEL or "").strip()
    if backend == "gemini":
        if not cand or cand.startswith("claude-"):
            return os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        return cand
    if backend == "openai":
        if not cand or cand.startswith("claude-"):
            return os.environ.get("OPENAI_MODEL", "gpt-4.1")
        return cand
    if backend == "local_gemma4":
        return "google/gemma-4-E2B-it"
    return cand or "claude-opus-4-8"


def _generate_gemini(
    full_user: str,
    sys_prompt: str,
    mdl: str,
    json_only: bool,
    max_tokens: int,
    max_retries: int,
) -> str:
    keys = _gemini_keys()
    if not keys:
        raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY not set")
    start = next(_rr)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        key = keys[(start + attempt) % len(keys)]
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{mdl}:generateContent?key={key}"
        )
        gen_cfg: dict = {"maxOutputTokens": min(max_tokens, 16384), "temperature": 0.2}
        if json_only:
            gen_cfg["responseMimeType"] = "application/json"
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": full_user}]}],
            "generationConfig": gen_cfg,
        }
        if sys_prompt:
            body["systemInstruction"] = {"parts": [{"text": sys_prompt}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cands = data.get("candidates") or []
            if cands:
                parts = (cands[0].get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts if "text" in p)
                if text.strip():
                    return extract_json(text) if json_only else text
            last_err = RuntimeError(f"empty Gemini response: {str(data)[:240]}")
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Gemini generate failed after {max_retries} tries: {last_err}")


def _generate_openai(
    full_user: str,
    sys_prompt: str,
    mdl: str,
    json_only: bool,
    max_tokens: int,
    max_retries: int,
) -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    msgs = []
    if sys_prompt:
        msgs.append({"role": "system", "content": sys_prompt})
    msgs.append({"role": "user", "content": full_user})
    body: dict = {"model": mdl, "messages": msgs, "max_tokens": min(max_tokens, 16384), "temperature": 0.2}
    if json_only:
        body["response_format"] = {"type": "json_object"}
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            if text.strip():
                return extract_json(text) if json_only else text
            last_err = RuntimeError("empty OpenAI response")
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"OpenAI generate failed after {max_retries} tries: {last_err}")


def _generate_local_gemma4(
    full_user: str,
    sys_prompt: str,
    json_only: bool,
    max_tokens: int,
    max_retries: int,
) -> str:
    gw_port = os.environ.get("GATEWAY_PORT", "8997")
    url = os.environ.get(
        "RRSI_LOCAL_GATEWAY_URL", f"http://127.0.0.1:{gw_port}/llm_generate"
    )
    payload = {
        "system": sys_prompt,
        "prompt": full_user,
        "json_only": bool(json_only),
        "max_tokens": min(max_tokens, 2048),
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = str(data.get("text") or "")
            if text.strip():
                return extract_json(text) if json_only else text
            last_err = RuntimeError("empty local_gemma4 gateway response")
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(
        f"local_gemma4 generate failed ({url}): {last_err}. "
        f"Either set GEMINI_API_KEY / OPENAI_API_KEY or ensure model_gateway.py is running."
    )


def generate(
    prompt: str,
    system: str | None = None,
    max_retries: int = 6,
    json_only: bool = False,
    model: str | None = None,
    max_tokens: int = MAX_TOKENS,
    cache_prefix: str | None = None,
) -> str:
    backend = _detect_backend()
    mdl = _resolve_model(backend, model)
    sys_prompt = (system or "") + (_JSON_SUFFIX if json_only else "")
    full_user = f"{cache_prefix}\n\n{prompt}" if cache_prefix else prompt

    if backend == "gemini":
        return _generate_gemini(full_user, sys_prompt, mdl, json_only, max_tokens, max_retries)
    if backend == "openai":
        return _generate_openai(full_user, sys_prompt, mdl, json_only, max_tokens, max_retries)
    if backend == "local_gemma4":
        return _generate_local_gemma4(full_user, sys_prompt, json_only, max_tokens, max_retries)

    content = (
        [
            {"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": prompt},
        ]
        if cache_prefix
        else prompt
    )
    n = max(1, len(_PROJECTS))
    start = next(_rr)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        idx = (start + attempt) % n
        try:
            client = _client_for(idx)
            kwargs = {
                "model": mdl,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": content}],
            }
            if sys_prompt:
                kwargs["system"] = sys_prompt
            resp = client.messages.create(**kwargs)
            text = "".join(
                b.text for b in resp.content if getattr(b, "type", "") == "text"
            )
            if text:
                return extract_json(text) if json_only else text
            last_err = RuntimeError("empty response")
        except Exception as e:  # noqa: BLE001 - rotate to the other project
            last_err = e
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"generate failed after {max_retries} tries: {last_err}")


if __name__ == "__main__":
    print(generate("Reply with exactly: OK", max_tokens=16))

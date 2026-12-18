"""Anthropic Messages API compatible online server for Zipage.

This lets Claude Code (and other Anthropic API clients) talk to Zipage via
``ANTHROPIC_BASE_URL``.  It implements ``POST /v1/messages`` including
streaming SSE events, tool use (``<tool_call>`` XML emitted by Qwen3.5-style
chat templates) and persistent Zipage session reuse across turns.

Requires: pip install fastapi uvicorn
Run: zipage-serve Qwen3.5-9B --port 8000
(or: python examples/anthropic_server.py --model Qwen3.5-9B --port 8000)

Then:
    export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
    export ANTHROPIC_AUTH_TOKEN=sk-zipage
    export ANTHROPIC_MODEL=Qwen3.5-9B
    claude
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from zipage import SamplingParams, ZipLLM
from zipage.cli import get_chat_stop_token_ids, resolve_model_path
from zipage.engine.detokenizer import IncrementalDetokenizer


_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_DUMMY_SUFFIX_USER = "__ZIPAGE_SUFFIX_DUMMY_USER__"


# ---------------------------------------------------------------------------
# Anthropic <-> chat-template message conversion
# ---------------------------------------------------------------------------


def normalize_system(system) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for block in system:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n\n".join(parts)
    return str(system)


def _tool_result_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "text" or "text" in item:
                    parts.append(str(item.get("text", "")))
                elif item_type in ("image", "audio"):
                    parts.append("[image omitted]")
                elif item_type == "document":
                    parts.append(_tool_result_text(item.get("source", item)))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False)


def _convert_user_message(content) -> list[dict]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if content is None:
        return [{"role": "user", "content": ""}]
    if not isinstance(content, list):
        return [{"role": "user", "content": str(content)}]
    tool_messages: list[dict] = []
    text_parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, dict):
            text_parts.append(str(block))
            continue
        block_type = block.get("type")
        if block_type == "text" or (block_type is None and "text" in block):
            text_parts.append(str(block.get("text", "")))
        elif block_type == "tool_result":
            text = _tool_result_text(block.get("content"))
            if block.get("is_error"):
                text = "[tool error]\n" + text
            tool_messages.append({"role": "tool", "content": text})
        elif block_type in ("image", "audio"):
            text_parts.append("[image omitted]")
        elif block_type == "document":
            text_parts.append(_tool_result_text(block.get("source", block)))
        elif block_type in ("thinking", "redacted_thinking"):
            continue
        elif "text" in block:
            text_parts.append(str(block["text"]))
        elif "content" in block:
            text_parts.append(_tool_result_text(block["content"]))
    result = list(tool_messages)
    if text_parts or not tool_messages:
        result.append({"role": "user", "content": "\n".join(text_parts)})
    return result


def _convert_assistant_message(content) -> dict:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    if content is None:
        return {"role": "assistant", "content": ""}
    if not isinstance(content, list):
        return {"role": "assistant", "content": str(content)}
    text_parts: list[str] = []
    tool_calls: list[dict] = []
    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, dict):
            text_parts.append(str(block))
            continue
        block_type = block.get("type")
        if block_type == "text" or (block_type is None and "text" in block):
            text_parts.append(str(block.get("text", "")))
        elif block_type == "tool_use":
            arguments = block.get("input", {})
            if not isinstance(arguments, dict):
                arguments = {}
            tool_calls.append(
                {
                    "id": block.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": arguments,
                    },
                }
            )
        elif block_type in ("thinking", "redacted_thinking"):
            continue
        elif "text" in block:
            text_parts.append(str(block["text"]))
    message = {"role": "assistant", "content": "\n".join(text_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def anthropic_to_chat_messages(
    anthropic_messages: list[dict], system=None
) -> list[dict]:
    chat: list[dict] = []
    system_text = normalize_system(system)
    if system_text:
        chat.append({"role": "system", "content": system_text})
    for message in anthropic_messages or []:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            text = normalize_system(content)
            if chat and chat[0]["role"] == "system":
                chat[0]["content"] = (
                    chat[0]["content"] + "\n\n" + text if chat[0]["content"] else text
                )
            else:
                chat.insert(0, {"role": "system", "content": text})
        elif role == "user":
            chat.extend(_convert_user_message(content))
        elif role == "assistant":
            chat.append(_convert_assistant_message(content))
        else:
            raise ValueError(f"unsupported message role: {role!r}")
    return chat


def anthropic_tools_to_chat(tools) -> list[dict]:
    """Convert Anthropic tool definitions to OpenAI-style function tools.

    Qwen3 / Qwen3.5 chat templates expect OpenAI ``{type: function, function:
    {name, description, parameters}}`` entries when rendering tools.
    """
    result: list[dict] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if not name:
            continue
        function = {
            "name": name,
            "description": tool.get("description", ""),
            "parameters": tool.get("input_schema")
            or {"type": "object", "properties": {}},
        }
        result.append({"type": "function", "function": function})
    return result


def build_tool_schemas(tools) -> dict[str, dict]:
    schemas: dict[str, dict] = {}
    for tool in tools or []:
        if isinstance(tool, dict) and tool.get("name"):
            schema = tool.get("input_schema")
            schemas[tool["name"]] = schema if isinstance(schema, dict) else {}
    return schemas


def _strip_cache_control(value):
    """Ignore Anthropic prompt-cache markers when hashing conversation state.

    Claude Code may add/move ``cache_control`` breakpoints between turns; the
    semantic prompt is unchanged, so these must not invalidate session reuse.
    """
    if isinstance(value, dict):
        return {
            key: _strip_cache_control(item)
            for key, item in value.items()
            if key != "cache_control"
        }
    if isinstance(value, list):
        return [_strip_cache_control(item) for item in value]
    return value


def _hash_obj(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _message_fingerprint(message) -> dict:
    canonical = _strip_cache_control(message)
    try:
        preview = json.dumps(canonical, ensure_ascii=False)[:240]
    except Exception:
        preview = str(canonical)[:240]
    return {
        "role": canonical.get("role") if isinstance(canonical, dict) else None,
        "canonical": _hash_obj(canonical),
        "raw": _hash_obj(message),
        "preview": preview,
    }


def _compare_message_prefix(prev: list[dict], current: list[dict]) -> dict:
    """Compare stored message fingerprints with the new request prefix."""
    matched = 0
    first_diff = None
    for idx, (old, new) in enumerate(zip(prev, current)):
        if old.get("canonical") == new.get("canonical"):
            matched += 1
            continue
        first_diff = {
            "index": idx,
            "old_role": old.get("role"),
            "new_role": new.get("role"),
            "old_canonical": old.get("canonical", "")[:8],
            "new_canonical": new.get("canonical", "")[:8],
            "old_raw": old.get("raw", "")[:8],
            "new_raw": new.get("raw", "")[:8],
            "cache_control_only": old.get("canonical") == new.get("canonical"),
            "old_preview": old.get("preview", ""),
            "new_preview": new.get("preview", ""),
        }
        break
    return {
        "prev_count": len(prev),
        "new_count": len(current),
        "matched_prefix": matched,
        "first_diff": first_diff,
    }


def make_conversation_key_parts(
    system: str, tools, anthropic_messages: list[dict]
) -> dict:
    first_user = None
    for message in anthropic_messages or []:
        if isinstance(message, dict) and message.get("role") == "user":
            first_user = message
            break
    canonical_first = None
    if first_user is not None:
        canonical_first = _convert_user_message(first_user.get("content"))
    canonical_tools = anthropic_tools_to_chat(tools)
    return {
        "system": _hash_obj(system)[:8],
        "tools": _hash_obj(canonical_tools)[:8],
        "first": _hash_obj(canonical_first)[:8],
    }


def make_conversation_key(system: str, tools, anthropic_messages: list[dict]) -> str:
    return _hash_obj(make_conversation_key_parts(system, tools, anthropic_messages))


def _plain_prompt(tokenizer, chat_messages: list[dict], chat_tools) -> str:
    parts: list[str] = []
    if chat_tools:
        parts.append(
            "# Tools\n\n" + json.dumps(chat_tools, ensure_ascii=False)
        )
    for message in chat_messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                fn = call.get("function", {})
                calls.append(
                    f"<tool_call>\n<function={fn.get('name', '')}>\n"
                    + "".join(
                        f"<parameter={key}>\n{value}\n</parameter>\n"
                        for key, value in (fn.get("arguments") or {}).items()
                    )
                    + "</function>\n</tool_call>"
                )
            content = (content + "\n" + "\n".join(calls)).strip()
        parts.append(f"<|{role}|>\n{content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def _rendered_opens_thinking(rendered: str) -> bool:
    """Whether the generation prompt leaves an open ``<think>`` block.

    Different Qwen3.5 template revisions default differently: some emit
    ``<think>\n`` (model generates reasoning until ``</think>``), others emit
    ``<think>\n\n</think>\n\n`` (no reasoning). Detect from the final
    assistant generation prompt.
    """
    marker = "<|im_start|>assistant"
    idx = rendered.rfind(marker)
    tail = rendered[idx:] if idx != -1 else rendered
    return "<think>" in tail and "</think>" not in tail


def render_full_prompt_ex(
    tokenizer,
    chat_messages: list[dict],
    chat_tools,
    enable_thinking: bool | None = None,
) -> tuple[list[int], bool]:
    if getattr(tokenizer, "chat_template", None):
        try:
            kwargs = {"tokenize": False, "add_generation_prompt": True}
            if chat_tools:
                kwargs["tools"] = chat_tools
            if enable_thinking is not None:
                kwargs["enable_thinking"] = bool(enable_thinking)
            rendered = tokenizer.apply_chat_template(chat_messages, **kwargs)
            ids = tokenizer.encode(rendered, add_special_tokens=False)
            if ids:
                return ids, _rendered_opens_thinking(rendered)
        except Exception:
            pass
    ids = tokenizer.encode(
        _plain_prompt(tokenizer, chat_messages, chat_tools),
        add_special_tokens=False,
    )
    if not ids:
        raise ValueError("empty prompt after tokenization")
    return ids, False


def render_full_prompt(tokenizer, chat_messages: list[dict], chat_tools) -> list[int]:
    return render_full_prompt_ex(tokenizer, chat_messages, chat_tools)[0]


def render_suffix_delta_ex(
    tokenizer,
    suffix_chat_messages: list[dict],
    previous_last_token_id: int | None = None,
    stop_token_ids: list[int] | None = None,
    enable_thinking: bool | None = None,
) -> tuple[list[int], bool]:
    """Render only the new-turn suffix in the tokenizer's chat template.

    Uses a throw-away leading user message to anchor the template (so grouped
    ``tool`` messages are rendered with their ``<|im_start|>user`` wrapper),
    then strips that dummy block and returns the tokens for the new turn plus
    the assistant generation prompt.

    The previous engine turn's sequence already contains the generated text,
    including the chat-end token when the model stopped on it.  The template
    separator after a message (typically ``"\n"`` after ``<|im_end|>``) is
    restored here; if the previous turn ended without a stop token (e.g. hit
    ``max_tokens``), the full message terminator is emitted before the new
    turn.
    """
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("tokenizer has no chat template")
    base = [{"role": "user", "content": _DUMMY_SUFFIX_USER}]
    template_kwargs = {}
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = bool(enable_thinking)
    prefix = tokenizer.apply_chat_template(
        base, tokenize=False, add_generation_prompt=False, **template_kwargs
    )
    full = tokenizer.apply_chat_template(
        base + suffix_chat_messages,
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
    if not full.startswith(prefix):
        raise ValueError("chat template suffix prefix mismatch")

    # Message terminator emitted by the template after the previous message.
    dummy_pos = prefix.rfind(_DUMMY_SUFFIX_USER)
    tail = prefix[dummy_pos + len(_DUMMY_SUFFIX_USER) :] if dummy_pos != -1 else ""
    separator = tail
    stop_ids = set(stop_token_ids or [])
    if previous_last_token_id is not None and previous_last_token_id in stop_ids:
        stop_text = tokenizer.decode(
            [previous_last_token_id], skip_special_tokens=False
        )
        if stop_text and tail.startswith(stop_text):
            separator = tail[len(stop_text) :]
        elif tail:
            # The generated sequence already closed the message with a token
            # that differs from the template terminator; avoid duplicating a
            # closing token and just keep the separator newline if any.
            separator = ""

    delta_text = separator + full[len(prefix) :]
    if not delta_text:
        raise ValueError("empty chat template suffix")
    ids = tokenizer.encode(delta_text, add_special_tokens=False)
    if not ids:
        raise ValueError("empty suffix after tokenization")
    return ids, _rendered_opens_thinking(full)


def render_suffix_delta(
    tokenizer,
    suffix_chat_messages: list[dict],
    previous_last_token_id: int | None = None,
    stop_token_ids: list[int] | None = None,
) -> list[int]:
    return render_suffix_delta_ex(
        tokenizer,
        suffix_chat_messages,
        previous_last_token_id=previous_last_token_id,
        stop_token_ids=stop_token_ids,
    )[0]


# ---------------------------------------------------------------------------
# Thinking + tool call parsing (Qwen3.5 <think> and <tool_call> XML format)
# ---------------------------------------------------------------------------


_THINK_CLOSE = "</think>"


class ThinkStreamParser:
    """Split generated text into ``thinking`` and ``text`` events.

    When the chat template opens a ``<think>`` block in the generation prompt,
    the generated reasoning ends at ``</think>`` and the following text is the
    assistant answer. Everything before ``</think>`` is routed to an Anthropic
    ``thinking`` content block instead of leaking into text.
    """

    def __init__(self, start_in_thinking: bool = False):
        self.in_thinking = start_in_thinking
        self._after_think = False
        self._buf = ""

    @staticmethod
    def _close_suffix_len(buffer: str) -> int:
        max_k = min(len(_THINK_CLOSE) - 1, len(buffer))
        for k in range(max_k, 0, -1):
            if _THINK_CLOSE.startswith(buffer[-k:]):
                return k
        return 0

    def feed(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        self._buf += text
        events: list[tuple[str, str]] = []
        if self.in_thinking:
            index = self._buf.find(_THINK_CLOSE)
            if index != -1:
                think = self._buf[:index]
                if think:
                    events.append(("thinking", think))
                self._buf = self._buf[index + len(_THINK_CLOSE) :]
                self.in_thinking = False
                # Qwen emits "\n\n" between </think> and the answer; strip it
                # even when the newlines arrive in later tokens.
                self._after_think = True
                while self._buf.startswith("\r\n") or self._buf.startswith("\n"):
                    self._buf = self._buf[2:] if self._buf.startswith("\r\n") else self._buf[1:]
                if self._buf:
                    self._after_think = False
                    events.append(("text", self._buf))
                    self._buf = ""
            else:
                hold = self._close_suffix_len(self._buf)
                if hold:
                    emit = self._buf[:-hold]
                    self._buf = self._buf[-hold:]
                else:
                    emit = self._buf
                    self._buf = ""
                if emit:
                    events.append(("thinking", emit))
        else:
            if self._after_think:
                while self._buf.startswith("\r\n") or self._buf.startswith("\n"):
                    self._buf = self._buf[2:] if self._buf.startswith("\r\n") else self._buf[1:]
                if self._buf:
                    self._after_think = False
            if self._buf:
                events.append(("text", self._buf))
                self._buf = ""
        return events

    def finish(self) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        if self._buf:
            events.append(("thinking" if self.in_thinking else "text", self._buf))
            self._buf = ""
        return events
# ---------------------------------------------------------------------------


def _schema_type(schema: dict | None) -> str | None:
    if not isinstance(schema, dict):
        return None
    value_type = schema.get("type")
    if isinstance(value_type, list):
        for item in value_type:
            if item and item != "null":
                return item
        return None
    if isinstance(value_type, str):
        return value_type
    for key in ("anyOf", "oneOf", "allOf"):
        options = schema.get(key)
        if isinstance(options, list):
            for option in options:
                resolved = _schema_type(option)
                if resolved and resolved != "null":
                    return resolved
    return None


def _coerce_value(value: str, schema: dict | None) -> object:
    value_type = _schema_type(schema)
    if value_type is None or value_type == "string":
        return value
    if value_type == "boolean":
        lowered = value.strip().lower()
        if lowered in ("true", "false"):
            return lowered == "true"
        try:
            return bool(json.loads(value.strip()))
        except Exception:
            return value
    if value_type in ("integer", "number", "object", "array", "null"):
        try:
            parsed = json.loads(value.strip())
        except Exception:
            try:
                if value_type == "integer":
                    return int(value.strip())
                if value_type == "number":
                    return float(value.strip())
            except Exception:
                pass
            return value
        if value_type == "integer" and isinstance(parsed, float) and parsed.is_integer():
            return int(parsed)
        return parsed
    return value


def _strip_parameter_wrapper_newlines(value: str) -> str:
    if value.startswith("\r\n"):
        value = value[2:]
    elif value.startswith("\n"):
        value = value[1:]
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    return value


def parse_tool_call_body(
    body: str, tool_schemas: dict[str, dict] | None = None
) -> dict | None:
    """Parse the body of a ``<tool_call>...</tool_call>`` block.

    Returns ``{"id", "name", "input"}`` or ``None`` if no function name is
    found.
    """
    tool_schemas = tool_schemas or {}
    body = body.strip()
    match = re.search(r"<function\s*=\s*([^>\s]+)\s*>", body)
    if match is None:
        # Some models occasionally emit a JSON object instead of the XML form.
        if body.startswith("{"):
            try:
                payload = json.loads(body)
                name = payload.get("name")
                arguments = payload.get("arguments", payload.get("input", {}))
                if name and isinstance(arguments, dict):
                    return {
                        "id": f"toolu_{uuid.uuid4().hex[:24]}",
                        "name": str(name),
                        "input": arguments,
                    }
            except Exception:
                pass
        return None

    name = match.group(1).strip()
    rest = body[match.end() :]
    function_end = rest.find("</function>")
    if function_end != -1:
        rest = rest[:function_end]
    schema = tool_schemas.get(name, {})
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    if not isinstance(properties, dict):
        properties = {}
    arguments: dict = {}
    position = 0
    while True:
        param_match = re.search(r"<parameter\s*=\s*([^>\s]+)\s*>", rest[position:])
        if param_match is None:
            break
        param_name = param_match.group(1).strip()
        value_start = position + param_match.end()
        value_end = rest.find("</parameter>", value_start)
        if value_end == -1:
            raw_value = rest[value_start:]
            position = len(rest)
        else:
            raw_value = rest[value_start:value_end]
            position = value_end + len("</parameter>")
        raw_value = _strip_parameter_wrapper_newlines(raw_value)
        arguments[param_name] = _coerce_value(raw_value, properties.get(param_name))
    return {
        "id": f"toolu_{uuid.uuid4().hex[:24]}",
        "name": name,
        "input": arguments,
    }


class ToolCallStreamParser:
    """Incrementally split text into ``text`` and ``tool`` events.

    Handles tags split across tokens and multiple tool calls in one reply.
    Events are tuples: ``("text", str)`` and ``("tool", dict)``.
    """

    def __init__(self, tool_schemas: dict[str, dict] | None = None, enabled: bool = True):
        self.tool_schemas = tool_schemas or {}
        self.enabled = enabled
        self._buf = ""
        self._in_tool = False

    @staticmethod
    def _open_tag_suffix_len(buffer: str) -> int:
        max_k = min(len(_TOOL_OPEN) - 1, len(buffer))
        for k in range(max_k, 0, -1):
            if _TOOL_OPEN.startswith(buffer[-k:]):
                return k
        return 0

    def feed(self, text: str) -> list[tuple[str, object]]:
        if not text:
            return []
        if not self.enabled:
            return [("text", text)]
        self._buf += text
        events: list[tuple[str, object]] = []
        while True:
            if not self._in_tool:
                index = self._buf.find(_TOOL_OPEN)
                if index != -1:
                    if index > 0:
                        events.append(("text", self._buf[:index]))
                    self._buf = self._buf[index + len(_TOOL_OPEN) :]
                    self._in_tool = True
                    continue
                hold = self._open_tag_suffix_len(self._buf)
                if hold:
                    emit = self._buf[:-hold]
                    self._buf = self._buf[-hold:]
                else:
                    emit = self._buf
                    self._buf = ""
                if emit:
                    events.append(("text", emit))
                break
            index = self._buf.find(_TOOL_CLOSE)
            if index != -1:
                body = self._buf[:index]
                self._buf = self._buf[index + len(_TOOL_CLOSE) :]
                self._in_tool = False
                tool = parse_tool_call_body(body, self.tool_schemas)
                if tool is not None:
                    events.append(("tool", tool))
                else:
                    events.append(("text", _TOOL_OPEN + body + _TOOL_CLOSE))
                continue
            break
        return events

    def finish(self) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        if not self.enabled:
            if self._buf:
                events.append(("text", self._buf))
            self._buf = ""
            return events
        if self._in_tool:
            tool = parse_tool_call_body(self._buf, self.tool_schemas)
            if tool is not None:
                events.append(("tool", tool))
            else:
                events.append(("text", _TOOL_OPEN + self._buf))
        elif self._buf:
            events.append(("text", self._buf))
        self._buf = ""
        self._in_tool = False
        return events


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------


def _stop_reason(finish_reason: str | None, tool_count: int) -> str:
    if finish_reason == "length":
        return "max_tokens"
    if tool_count > 0:
        return "tool_use"
    return "end_turn"


def _anthropic_error(
    message: str, error_type: str = "invalid_request_error", status_code: int = 400
) -> JSONResponse:
    return JSONResponse(
        {
            "type": "error",
            "error": {"type": error_type, "message": message},
        },
        status_code=status_code,
    )


def _sse_event(event_type: str, payload: dict, include_event_line: bool = True) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    if include_event_line:
        return f"event: {event_type}\ndata: {data}\n\n"
    return f"data: {data}\n\n"


def _content_block_start_text(index: int) -> str:
    return _sse_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""},
        },
    )


def _content_block_delta_text(index: int, text: str) -> str:
    return _sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        },
    )


def _content_block_start_thinking(index: int) -> str:
    return _sse_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "thinking", "thinking": ""},
        },
    )


def _content_block_delta_thinking(index: int, text: str) -> str:
    return _sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "thinking_delta", "thinking": text},
        },
    )


def _content_block_delta_signature(index: int, signature: str) -> str:
    return _sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "signature_delta", "signature": signature},
        },
    )


def _content_block_start_tool(index: int, tool_id: str, name: str) -> str:
    return _sse_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "input": {},
            },
        },
    )


def _content_block_delta_json(index: int, partial_json: str) -> str:
    return _sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
    )


def _content_block_stop(index: int) -> str:
    return _sse_event(
        "content_block_stop",
        {"type": "content_block_stop", "index": index},
    )


class _StreamBlocks:
    """Track Anthropic content-block lifecycle while streaming events."""

    def __init__(self):
        self.next_index = 0
        self.open_index: int | None = None
        self.open_kind: str | None = None
        self.tool_count = 0

    def _close_open(self) -> list[str]:
        if self.open_index is not None:
            index = self.open_index
            kind = self.open_kind
            self.open_index = None
            self.open_kind = None
            if kind == "thinking":
                return [
                    _content_block_delta_signature(index, "zipage"),
                    _content_block_stop(index),
                ]
            return [_content_block_stop(index)]
        return []

    def event_strings(self, events: list[tuple[str, object]]) -> list[str]:
        out: list[str] = []
        for kind, value in events:
            if kind == "thinking":
                text = value
                if not text:
                    continue
                if self.open_kind != "thinking":
                    out.extend(self._close_open())
                    self.open_index = self.next_index
                    self.next_index += 1
                    self.open_kind = "thinking"
                    out.append(_content_block_start_thinking(self.open_index))
                out.append(_content_block_delta_thinking(self.open_index, text))
            elif kind == "text":
                text = value
                if not text:
                    continue
                if self.open_kind != "text":
                    out.extend(self._close_open())
                    self.open_index = self.next_index
                    self.next_index += 1
                    self.open_kind = "text"
                    out.append(_content_block_start_text(self.open_index))
                out.append(_content_block_delta_text(self.open_index, text))
            else:
                tool = value
                out.extend(self._close_open())
                index = self.next_index
                self.next_index += 1
                out.append(
                    _content_block_start_tool(index, tool["id"], tool["name"])
                )
                out.append(
                    _content_block_delta_json(
                        index, json.dumps(tool["input"], ensure_ascii=False)
                    )
                )
                out.append(_content_block_stop(index))
                self.tool_count += 1
        return out

    def close_strings(self) -> list[str]:
        return self._close_open()


def _append_blocks(blocks: list[dict], events: list[tuple[str, object]]) -> None:
    for kind, value in events:
        if kind == "thinking":
            if not value:
                continue
            if blocks and blocks[-1]["type"] == "thinking":
                blocks[-1]["thinking"] += value
            else:
                blocks.append(
                    {
                        "type": "thinking",
                        "thinking": value,
                        "signature": "zipage",
                    }
                )
        elif kind == "text":
            if not value:
                continue
            if blocks and blocks[-1]["type"] == "text":
                blocks[-1]["text"] += value
            else:
                blocks.append({"type": "text", "text": value})
        else:
            tool = value
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tool["id"],
                    "name": tool["name"],
                    "input": tool["input"],
                }
            )


# ---------------------------------------------------------------------------
# Request preparation and conversation session state
# ---------------------------------------------------------------------------


@dataclass
class PreparedRequest:
    message_id: str
    model: str
    raw_messages: list[dict]
    chat_messages: list[dict]
    chat_tools: list[dict]
    tool_schemas: dict[str, dict]
    stop_strings: list[str]
    stop_token_ids: list[int]
    sampling_params: SamplingParams
    stream: bool
    max_tokens: int
    conversation_key: str
    last_message_digest: str | None
    enable_thinking: bool = False
    key_parts: dict = field(default_factory=dict)
    ignored_system_messages: list = field(default_factory=list)


@dataclass
class Conversation:
    key: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    session_id: str | None = None
    prev_message_count: int | None = None
    prev_last_digest: str | None = None
    last_input_tokens: int = 0
    last_output_tokens: int = 0
    prev_last_token_id: int | None = None
    prev_message_fingerprints: list[dict] | None = None
    prev_last_message: dict | None = None
    last_used: float = field(default_factory=time.time)


def prepare_request(
    body: dict,
    tokenizer,
    server_model_name: str,
    default_temperature: float,
    default_max_tokens: int,
    stop_token_ids: list[int],
    thinking_mode: str = "auto",
) -> PreparedRequest:
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages is required and must be a non-empty list")
    max_tokens = body.get("max_tokens", body.get("max_completion_tokens", None))
    if max_tokens is None:
        max_tokens = default_max_tokens
    try:
        max_tokens = int(max_tokens)
    except Exception as exc:
        raise ValueError("max_tokens must be an integer") from exc
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    temperature = body.get("temperature", default_temperature)
    if temperature is None:
        temperature = default_temperature
    try:
        temperature = float(temperature)
    except Exception as exc:
        raise ValueError("temperature must be a number") from exc
    if temperature <= 1e-10:
        temperature = 1e-9
    stream = bool(body.get("stream", False))
    try:
        priority = int(body.get("priority", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("priority must be an integer") from exc

    system = normalize_system(body.get("system"))
    raw_tools = body.get("tools") or []
    if not isinstance(raw_tools, list):
        raise ValueError("tools must be a list")
    tool_choice = body.get("tool_choice")
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "none":
        chat_tools: list[dict] = []
    else:
        chat_tools = anthropic_tools_to_chat(raw_tools)
    tool_schemas = build_tool_schemas(raw_tools)

    # Some clients/harnesses append role="system" reminder messages (e.g.
    # "<total_tokens>... tokens left</total_tokens>") to the message list.
    # They are not conversational turns and change every request, so exclude
    # them from session prefix/reuse tracking while still rendering them into
    # the system prompt for full prompts.
    ignored_system_messages = [
        message
        for message in raw_messages
        if isinstance(message, dict) and message.get("role") == "system"
    ]
    conversation_messages = [
        message
        for message in raw_messages
        if not (isinstance(message, dict) and message.get("role") == "system")
    ]
    if not conversation_messages:
        raise ValueError("messages is required and must contain user/assistant turns")
    # Do not feed these client-side meta reminders to the model either.
    chat_messages = anthropic_to_chat_messages(
        conversation_messages, system=system
    )
    if not chat_messages:
        raise ValueError("no messages to render")

    stop_sequences = body.get("stop_sequences") or body.get("stop") or []
    if isinstance(stop_sequences, str):
        stop_sequences = [stop_sequences]
    stop_strings = [s for s in stop_sequences if isinstance(s, str) and s]

    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        ignore_eos=False,
        stop_token_ids=list(stop_token_ids),
        priority=priority,
    )
    thinking_cfg = body.get("thinking")
    requested_thinking = (
        isinstance(thinking_cfg, dict)
        and thinking_cfg.get("type") in ("enabled", "adaptive")
    )
    if thinking_mode == "on":
        enable_thinking = True
    elif thinking_mode == "off":
        enable_thinking = False
    else:
        enable_thinking = requested_thinking
    message_id = f"msg_{uuid.uuid4().hex}"
    last_message = conversation_messages[-1] if conversation_messages else None
    last_digest = (
        _hash_obj(_strip_cache_control(last_message))
        if last_message is not None
        else None
    )
    key_parts = make_conversation_key_parts(system, raw_tools, conversation_messages)
    return PreparedRequest(
        message_id=message_id,
        model=str(body.get("model") or server_model_name),
        raw_messages=conversation_messages,
        chat_messages=chat_messages,
        chat_tools=chat_tools,
        tool_schemas=tool_schemas,
        stop_strings=stop_strings,
        stop_token_ids=list(stop_token_ids),
        sampling_params=sampling_params,
        stream=stream,
        max_tokens=max_tokens,
        conversation_key=_hash_obj(key_parts),
        last_message_digest=last_digest,
        enable_thinking=enable_thinking,
        key_parts=key_parts,
        ignored_system_messages=ignored_system_messages,
    )


def _appended_last_user_delta(
    prev_message, current_message
) -> list[dict] | None:
    """Return the appended chat suffix when the last user message was extended.

    Claude Code can re-send the same request after appending a retry reminder
    (for example "[Your previous response had no visible output...]") to the
    last user message.  The message count does not grow, but everything before
    that appended text is unchanged.  Treat the appended part as a new user
    suffix so the persistent session's KV/recurrent prefix can still be reused.
    """
    if not isinstance(prev_message, dict) or not isinstance(current_message, dict):
        return None
    if prev_message.get("role") != "user" or current_message.get("role") != "user":
        return None
    old_chat = _convert_user_message(prev_message.get("content"))
    new_chat = _convert_user_message(current_message.get("content"))
    if not old_chat or not new_chat or len(new_chat) < len(old_chat):
        return None
    if old_chat[:-1] != new_chat[: len(old_chat) - 1]:
        return None
    old_last = old_chat[-1]
    if len(new_chat) == len(old_chat):
        new_last = new_chat[-1]
        if old_last.get("role") != "user" or new_last.get("role") != "user":
            return None
        old_text = str(old_last.get("content", ""))
        new_text = str(new_last.get("content", ""))
        if new_text == old_text:
            return None
        if new_text.startswith(old_text):
            delta_text = new_text[len(old_text) :]
        else:
            old_stripped = old_text.rstrip()
            if not old_stripped or not new_text.startswith(old_stripped):
                return None
            delta_text = new_text[len(old_stripped) :]
        delta_text = delta_text.strip()
        if not delta_text:
            return None
        return [{"role": "user", "content": delta_text}]
    # A tool-result-only user message can become [tool, user(reminder)] when
    # an extra text block is appended to it.
    if new_chat[len(old_chat) - 1] != old_last:
        return None
    extra = new_chat[len(old_chat) :]
    if not extra or any(item.get("role") != "user" for item in extra):
        return None
    if not any(str(item.get("content", "")).strip() for item in extra):
        return None
    return extra


def plan_session_turn(
    llm: ZipLLM, prep: PreparedRequest, conv: Conversation
) -> tuple[list[int], str, int, bool, bool, str]:
    """Decide whether to reuse the conversation's ZIPage session.

    Returns ``(engine_prompt_ids, session_id, input_tokens, reused_session,
    thinking_open, reason)``.
    """
    raw_messages = prep.raw_messages
    reason = "new_session"
    can_reuse = False
    reuse_suffix_chat: list[dict] | None = None
    appended_last_message = False
    current_fingerprints = [
        _message_fingerprint(message) for message in raw_messages
    ]
    prefix_compare = None
    if conv.session_id is not None and conv.prev_message_count is not None:
        prev_count = conv.prev_message_count
        if conv.prev_message_fingerprints is not None:
            prefix_compare = _compare_message_prefix(
                conv.prev_message_fingerprints, current_fingerprints
            )
        if len(raw_messages) > prev_count and prev_count > 0:
            previous_last = raw_messages[prev_count - 1]
            if (
                conv.prev_last_digest is not None
                and _hash_obj(_strip_cache_control(previous_last))
                == conv.prev_last_digest
            ):
                new_entries = raw_messages[prev_count:]
                # Anthropic appends the assistant reply from the previous turn,
                # followed by one or more user/tool-result messages.
                if (
                    new_entries
                    and isinstance(new_entries[0], dict)
                    and new_entries[0].get("role") == "assistant"
                    and all(
                        isinstance(entry, dict) and entry.get("role") == "user"
                        for entry in new_entries[1:]
                    )
                    and len(new_entries) >= 2
                ):
                    can_reuse = True
                    reuse_suffix_chat = []
                    for entry in raw_messages[prev_count + 1 :]:
                        reuse_suffix_chat.extend(
                            _convert_user_message(entry.get("content"))
                        )
                else:
                    reason = "unexpected_suffix"
            else:
                reason = "previous_message_changed"
        elif prev_count > 0 and conv.prev_last_message is not None:
            # Clients such as Claude Code may append a retry reminder to the
            # last user message in place (message count unchanged).  Keep the
            # session prefix and treat the appended text as a new user suffix.
            prev_prefixes_ok = (
                conv.prev_message_fingerprints is not None
                and len(conv.prev_message_fingerprints) >= prev_count
                and all(
                    conv.prev_message_fingerprints[i].get("canonical")
                    == current_fingerprints[i].get("canonical")
                    for i in range(prev_count - 1)
                )
            )
            if prev_prefixes_ok:
                delta_chat = _appended_last_user_delta(
                    conv.prev_last_message, raw_messages[-1]
                )
                if delta_chat:
                    reuse_suffix_chat = delta_chat
                    appended_last_message = True
                    can_reuse = True
                else:
                    reason = "message_count_not_increased"
            else:
                reason = "message_count_not_increased"
        else:
            reason = "message_count_not_increased"
    else:
        reason = "no_existing_session"
    last_prefix_compare = prefix_compare

    if can_reuse:
        prev_count = conv.prev_message_count
        suffix_chat = reuse_suffix_chat or []
        try:
            delta_ids, thinking_open = render_suffix_delta_ex(
                llm.tokenizer,
                suffix_chat,
                previous_last_token_id=conv.prev_last_token_id,
                stop_token_ids=prep.stop_token_ids,
                enable_thinking=prep.enable_thinking,
            )
        except Exception as exc:
            delta_ids = None
            thinking_open = False
            reason = f"suffix_render_failed:{type(exc).__name__}"
        if delta_ids:
            input_tokens = (
                conv.last_input_tokens
                + conv.last_output_tokens
                + len(delta_ids)
            )
            try:
                prep._session_diag = {
                    "prefix_compare": last_prefix_compare,
                    "new_roles": (
                        [m.get("role") for m in raw_messages[prev_count:]]
                        if not appended_last_message
                        else ["user"]
                    ),
                    "last_message_appended": appended_last_message,
                }
            except Exception:
                pass
            return (
                delta_ids,
                conv.session_id,
                input_tokens,
                True,
                thinking_open,
                "prefix_reuse",
            )
        if reason == "new_session":
            reason = "suffix_empty"

    # Full prompt for a new session (or when the conversation history changed
    # in a way that cannot be appended as a suffix).
    prompt_ids, thinking_open = render_full_prompt_ex(
        llm.tokenizer,
        prep.chat_messages,
        prep.chat_tools or None,
        enable_thinking=prep.enable_thinking,
    )
    try:
        prep._session_diag = {
            "prefix_compare": last_prefix_compare,
            "new_roles": (
                [m.get("role") for m in raw_messages[prev_count:]]
                if conv.prev_message_count is not None
                and len(raw_messages) > conv.prev_message_count
                else []
            ),
        }
    except Exception:
        pass
    if conv.session_id is not None:
        llm.close_session(conv.session_id)
    session_id = f"anthropic-{uuid.uuid4().hex}"
    conv.session_id = session_id
    conv.prev_message_count = None
    conv.prev_last_digest = None
    conv.prev_message_fingerprints = None
    conv.prev_last_message = None
    return prompt_ids, session_id, len(prompt_ids), False, thinking_open, reason


def _invalidate_conversation(
    llm: ZipLLM, conv: Conversation, close_session: bool = True
) -> None:
    session_id = conv.session_id
    conv.session_id = None
    conv.prev_message_count = None
    conv.prev_last_digest = None
    conv.prev_message_fingerprints = None
    conv.prev_last_message = None
    conv.last_input_tokens = 0
    conv.last_output_tokens = 0
    conv.prev_last_token_id = None
    if close_session and session_id is not None:
        try:
            llm.close_session(session_id)
        except Exception:
            pass


def _commit_turn(
    conv: Conversation,
    prep: PreparedRequest,
    input_tokens: int,
    output_tokens: int,
    last_token_id: int | None = None,
) -> None:
    conv.prev_message_count = len(prep.raw_messages)
    conv.prev_last_digest = prep.last_message_digest
    conv.prev_message_fingerprints = [
        _message_fingerprint(message) for message in prep.raw_messages
    ]
    conv.prev_last_message = (
        prep.raw_messages[-1] if prep.raw_messages else None
    )
    conv.last_input_tokens = input_tokens
    conv.last_output_tokens = output_tokens
    conv.prev_last_token_id = last_token_id
    conv.last_used = time.time()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


def build_app(
    llm: ZipLLM,
    model_name: str,
    default_temperature: float = 0.7,
    default_max_tokens: int = 4096,
    max_conversations: int = 256,
    session_idle_timeout: float = 3600.0,
    log_requests: bool = False,
    thinking_mode: str = "auto",
    request_log_path: str | None = None,
) -> FastAPI:
    engine_session_cap = getattr(llm, "max_sessions", None)
    if engine_session_cap:
        max_conversations = max(
            1, min(int(max_conversations), int(engine_session_cap))
        )
    app = FastAPI(title="Zipage Anthropic Messages API")
    from zipage.servers.monitoring import engine_health, register_monitoring_routes

    register_monitoring_routes(app, llm, model_name)
    stop_token_ids, _ = get_chat_stop_token_ids(llm.tokenizer)
    conversations: dict[str, Conversation] = {}
    recent_requests: deque = deque(maxlen=50)
    if request_log_path:
        try:
            llm._recent_request_log = recent_requests
        except Exception:
            pass
    request_log_lock = threading.Lock()

    def reset_local_state() -> None:
        conversations.clear()
        recent_requests.clear()
        if request_log_path:
            try:
                with request_log_lock:
                    with open(request_log_path, "w", encoding="utf-8"):
                        pass
            except Exception:
                pass

    add_reset_callback = getattr(llm, "add_reset_callback", None)
    if add_reset_callback is not None:
        add_reset_callback(reset_local_state)

    def on_session_evicted(session_id: str) -> None:
        for key, conv in list(conversations.items()):
            try:
                if conv.session_id == session_id and not conv.lock.locked():
                    conversations.pop(key, None)
            except Exception:
                pass

    add_evict_callback = getattr(llm, "add_session_evict_callback", None)
    if add_evict_callback is not None:
        add_evict_callback(on_session_evicted)

    def write_request_event(event: dict) -> None:
        if not request_log_path:
            return
        try:
            os.makedirs(os.path.dirname(request_log_path), exist_ok=True)
            line = json.dumps(event, ensure_ascii=False, default=str)
            with request_log_lock:
                with open(request_log_path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except Exception:
            pass

    def log(message: str) -> None:
        if log_requests:
            print(f"[anthropic] {message}", flush=True)

    def cleanup_conversations(
        active_key: str, enforce_limit: bool = False
    ) -> None:
        now = time.time()
        for key, conv in list(conversations.items()):
            if key == active_key or conv.lock.locked():
                continue
            if now - conv.last_used > session_idle_timeout:
                if conv.session_id:
                    llm.close_session(conv.session_id)
                conversations.pop(key, None)
        if enforce_limit and len(conversations) >= max_conversations:
            candidates = [
                (conv.last_used, key)
                for key, conv in conversations.items()
                if key != active_key and not conv.lock.locked()
            ]
            for _, key in sorted(candidates)[
                : max(1, len(conversations) - max_conversations + 1)
            ]:
                conv = conversations.pop(key, None)
                if conv is not None and conv.session_id:
                    llm.close_session(conv.session_id)

    def get_conversation(key: str) -> Conversation:
        conv = conversations.get(key)
        if conv is None:
            cleanup_conversations(key, enforce_limit=True)
            conv = Conversation(key=key)
            conversations[key] = conv
        else:
            # Reclaim idle sessions even when an existing conversation is
            # reused (otherwise idle sessions hold query/KV slots forever).
            cleanup_conversations(key, enforce_limit=False)
        conv.last_used = time.time()
        return conv

    @app.get("/health")
    async def health():
        snapshot = engine_health(llm)
        status_code = 200 if snapshot["status"] == "ok" else 503
        return JSONResponse(snapshot, status_code=status_code)

    @app.get("/v1/models")
    async def list_models():
        return {
            "data": [
                {
                    "id": model_name,
                    "type": "model",
                    "display_name": model_name,
                    "created_at": "2025-01-01T00:00:00Z",
                }
            ],
            "has_more": False,
            "first_id": model_name,
            "last_id": model_name,
        }

    @app.get("/v1/models/{model_id}")
    async def get_model(model_id: str):
        if model_id != model_name:
            return _anthropic_error(
                f"model not found: {model_id}", "not_found_error", 404
            )
        return {
            "id": model_name,
            "type": "model",
            "display_name": model_name,
            "created_at": "2025-01-01T00:00:00Z",
        }

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        try:
            body = await request.json()
            prep = prepare_request(
                body,
                llm.tokenizer,
                model_name,
                default_temperature,
                default_max_tokens,
                stop_token_ids,
                thinking_mode=thinking_mode,
            )
            prompt_ids, _ = render_full_prompt_ex(
                llm.tokenizer,
                prep.chat_messages,
                prep.chat_tools or None,
                enable_thinking=prep.enable_thinking,
            )
            return {"input_tokens": len(prompt_ids)}
        except Exception as exc:
            return _anthropic_error(str(exc))

    async def _stream_response(
        handle,
        prep: PreparedRequest,
        conv: Conversation,
        input_tokens: int,
        session_id: str,
        thinking_open: bool = False,
    ):
        request_id = handle.request_id
        detokenizer = IncrementalDetokenizer(
            llm.tokenizer,
            skip_special_tokens=True,
            stop_strings=prep.stop_strings,
        )
        think_parser = ThinkStreamParser(start_in_thinking=thinking_open)
        parser = ToolCallStreamParser(
            prep.tool_schemas, enabled=bool(prep.chat_tools)
        )
        blocks = _StreamBlocks()

        def feed_text(chunk: str) -> list[str]:
            out: list[str] = []
            for ev_kind, ev_val in think_parser.feed(chunk):
                if ev_kind == "thinking":
                    out.extend(blocks.event_strings([("thinking", ev_val)]))
                else:
                    out.extend(blocks.event_strings(parser.feed(ev_val)))
            return out

        def finish_text() -> list[str]:
            out: list[str] = []
            for ev_kind, ev_val in think_parser.finish():
                if ev_kind == "thinking":
                    out.extend(blocks.event_strings([("thinking", ev_val)]))
                else:
                    out.extend(blocks.event_strings(parser.feed(ev_val)))
            out.extend(blocks.event_strings(parser.finish()))
            return out
        output_tokens = 0
        last_token_id: int | None = None
        handled = False  # True once normal finish / stop / error state is settled

        def abort_request(reason: str) -> None:
            try:
                llm.abort(request_id, reason=reason)
            except Exception:
                pass

        yield _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": prep.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": prep.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                },
            },
        )
        try:
            while True:
                event = await asyncio.to_thread(handle.get)
                if event.error:
                    raise RuntimeError(event.error)
                stopped_by_string = False
                for token_id in event.token_ids:
                    output_tokens += 1
                    last_token_id = token_id
                    delta, stop_hit = detokenizer.add_token(token_id)
                    if delta:
                        for chunk in feed_text(delta):
                            yield chunk
                    if stop_hit:
                        stopped_by_string = True
                        for chunk in finish_text():
                            yield chunk
                        for chunk in blocks.close_strings():
                            yield chunk
                        abort_request("stop")
                        _invalidate_conversation(llm, conv, close_session=False)
                        handled = True
                        matched_stop = detokenizer.matched_stop
                        stop_reason = (
                            "stop_sequence"
                            if matched_stop is not None
                            else _stop_reason("stop", blocks.tool_count)
                        )
                        yield _sse_event(
                            "message_delta",
                            {
                                "type": "message_delta",
                                "delta": {
                                    "stop_reason": stop_reason,
                                    "stop_sequence": matched_stop,
                                },
                                "usage": {"output_tokens": output_tokens},
                            },
                        )
                        yield _sse_event("message_stop", {"type": "message_stop"})
                        log(
                            f"{prep.message_id} done stop_string session={'reused' if session_id else 'none'} "
                            f"in={input_tokens} out={output_tokens}"
                        )
                        return
                if event.finished:
                    finish_reason = event.finish_reason or "stop"
                    if finish_reason == "abort":
                        raise RuntimeError("generation aborted")
                    tail = detokenizer.finish()
                    if tail:
                        for chunk in feed_text(tail):
                            yield chunk
                    for chunk in finish_text():
                        yield chunk
                    for chunk in blocks.close_strings():
                        yield chunk
                    stop_reason = _stop_reason(finish_reason, blocks.tool_count)
                    _commit_turn(
                        conv, prep, input_tokens, output_tokens, last_token_id
                    )
                    handled = True
                    yield _sse_event(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": stop_reason,
                                "stop_sequence": None,
                            },
                            "usage": {"output_tokens": output_tokens},
                        },
                    )
                    yield _sse_event("message_stop", {"type": "message_stop"})
                    log(
                        f"{prep.message_id} done stop_reason={stop_reason} "
                        f"in={input_tokens} out={output_tokens} tools={blocks.tool_count}"
                    )
                    monitor_entry = getattr(prep, "_monitor_entry", None)
                    if monitor_entry is not None:
                        monitor_entry.update(
                            finished=True,
                            output_tokens=output_tokens,
                            stop_reason=stop_reason,
                            tools=blocks.tool_count,
                        )
                    return
        except Exception as exc:
            abort_request("error" if not handled else "abort")
            _invalidate_conversation(llm, conv, close_session=False)
            handled = True
            yield _sse_event(
                "error",
                {
                    "type": "error",
                    "error": {"type": "api_error", "message": str(exc)},
                },
            )
        finally:
            if not handled:
                abort_request("abort")
                _invalidate_conversation(llm, conv, close_session=False)
            conv.lock.release()

    async def _collect_response(
        handle,
        prep: PreparedRequest,
        conv: Conversation,
        input_tokens: int,
        session_id: str,
        thinking_open: bool = False,
    ) -> dict:
        request_id = handle.request_id
        detokenizer = IncrementalDetokenizer(
            llm.tokenizer,
            skip_special_tokens=True,
            stop_strings=prep.stop_strings,
        )
        think_parser = ThinkStreamParser(start_in_thinking=thinking_open)
        parser = ToolCallStreamParser(
            prep.tool_schemas, enabled=bool(prep.chat_tools)
        )
        blocks: list[dict] = []

        def feed_text(chunk: str) -> None:
            for ev_kind, ev_val in think_parser.feed(chunk):
                if ev_kind == "thinking":
                    _append_blocks(blocks, [("thinking", ev_val)])
                else:
                    _append_blocks(blocks, parser.feed(ev_val))

        def finish_text() -> None:
            for ev_kind, ev_val in think_parser.finish():
                if ev_kind == "thinking":
                    _append_blocks(blocks, [("thinking", ev_val)])
                else:
                    _append_blocks(blocks, parser.feed(ev_val))
            _append_blocks(blocks, parser.finish())
        output_tokens = 0
        last_token_id: int | None = None
        finish_reason = "stop"
        stopped_by_string = False
        matched_stop: str | None = None
        completed = False
        try:
            while True:
                event = await asyncio.to_thread(handle.get)
                if event.error:
                    raise RuntimeError(event.error)
                for token_id in event.token_ids:
                    output_tokens += 1
                    last_token_id = token_id
                    delta, stop_hit = detokenizer.add_token(token_id)
                    if delta:
                        feed_text(delta)
                    if stop_hit:
                        stopped_by_string = True
                        matched_stop = detokenizer.matched_stop
                        finish_text()
                        llm.abort(request_id, reason="stop")
                        _invalidate_conversation(llm, conv, close_session=False)
                        completed = True
                        finish_reason = "stop"
                        break
                if completed:
                    break
                if event.finished:
                    finish_reason = event.finish_reason or "stop"
                    if finish_reason == "abort":
                        raise RuntimeError("generation aborted")
                    tail = detokenizer.finish()
                    if tail:
                        feed_text(tail)
                    finish_text()
                    tool_count = sum(
                        1 for block in blocks if block["type"] == "tool_use"
                    )
                    _commit_turn(
                        conv, prep, input_tokens, output_tokens, last_token_id
                    )
                    completed = True
                    if stopped_by_string and matched_stop is not None:
                        stop_reason = "stop_sequence"
                    else:
                        stop_reason = _stop_reason(finish_reason, tool_count)
                    log(
                        f"{prep.message_id} done stop_reason={stop_reason} "
                        f"in={input_tokens} out={output_tokens} tools={tool_count}"
                    )
                    monitor_entry = getattr(prep, "_monitor_entry", None)
                    if monitor_entry is not None:
                        monitor_entry.update(
                            finished=True,
                            output_tokens=output_tokens,
                            stop_reason=stop_reason,
                            tools=tool_count,
                        )
                    return {
                        "id": prep.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": prep.model,
                        "content": blocks,
                        "stop_reason": stop_reason,
                        "stop_sequence": (
                            matched_stop
                            if stopped_by_string and matched_stop is not None
                            else None
                        ),
                        "usage": {
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                        },
                    }
            # Stopped by a stop string before an engine finished event.
            tool_count = sum(1 for block in blocks if block["type"] == "tool_use")
            stop_reason = (
                "stop_sequence"
                if matched_stop is not None
                else _stop_reason("stop", tool_count)
            )
            log(
                f"{prep.message_id} done stop_reason={stop_reason} "
                f"in={input_tokens} out={output_tokens} tools={tool_count}"
            )
            return {
                "id": prep.message_id,
                "type": "message",
                "role": "assistant",
                "model": prep.model,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": matched_stop,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
            }
        except Exception:
            if not completed:
                try:
                    llm.abort(request_id, reason="error")
                except Exception:
                    pass
                _invalidate_conversation(llm, conv, close_session=False)
            raise

    @app.post("/v1/messages")
    async def messages(request: Request):
        try:
            body = await request.json()
            prep = prepare_request(
                body,
                llm.tokenizer,
                model_name,
                default_temperature,
                default_max_tokens,
                stop_token_ids,
                thinking_mode=thinking_mode,
            )
        except Exception as exc:
            return _anthropic_error(str(exc))

        conv = get_conversation(prep.conversation_key)
        await conv.lock.acquire()
        try:
            (
                prompt_ids,
                session_id,
                input_tokens,
                reused,
                thinking_open,
                session_reason,
            ) = plan_session_turn(llm, prep, conv)
            request_id = prep.message_id
            entry = {
                "time": time.strftime("%H:%M:%S"),
                "request_id": request_id,
                "messages": len(prep.raw_messages),
                "tools": len(prep.chat_tools),
                "stream": prep.stream,
                "session": "reuse" if reused else "new",
                "reason": session_reason,
                "key": prep.conversation_key[:8],
                "key_parts": dict(prep.key_parts),
                "thinking": prep.enable_thinking,
                "prompt_tokens": len(prompt_ids),
                "input_tokens": input_tokens,
                "session_id": session_id,
                "session_diag": getattr(prep, "_session_diag", None),
                "ignored_system_messages": [
                    _message_fingerprint(m) for m in prep.ignored_system_messages
                ],
                "finished": False,
                "output_tokens": None,
                "stop_reason": None,
            }
            if request_log_path:
                recent_requests.append(entry)
                prep._monitor_entry = entry
                write_request_event({"event": "start", **entry})
            if log_requests:
                log(
                    f"{request_id} start messages={len(prep.raw_messages)} "
                    f"tools={len(prep.chat_tools)} stream={prep.stream} "
                    f"session={'reuse' if reused else 'new'} "
                    f"reason={session_reason} key={prep.conversation_key[:8]} "
                    f"parts={prep.key_parts} "
                    f"thinking={prep.enable_thinking} "
                    f"prompt_tokens={len(prompt_ids)} input_tokens={input_tokens}"
                )
            handle = llm.add_request(
                prompt_ids,
                prep.sampling_params,
                request_id=request_id,
                stream=True,
                session_id=session_id,
            )
        except Exception as exc:
            _invalidate_conversation(llm, conv, close_session=True)
            conv.lock.release()
            status_code = int(getattr(exc, "status_code", 500) or 500)
            error_type = (
                "rate_limit_error" if status_code == 429 else "api_error"
            )
            return _anthropic_error(str(exc), error_type, status_code)

        if prep.stream:
            return StreamingResponse(
                _stream_response(
                    handle, prep, conv, input_tokens, session_id, thinking_open
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        try:
            result = await _collect_response(
                handle, prep, conv, input_tokens, session_id, thinking_open
            )
            return JSONResponse(result)
        except Exception as exc:
            return _anthropic_error(str(exc), "api_error", 500)
        finally:
            conv.lock.release()

    return app


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anthropic_server.py",
        description="Anthropic Messages API server for Zipage (Claude Code compatible).",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name (searched in ./models, /mnt/e/models, ZIPAGE_MODEL_DIR) or path",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--kv-budget", type=int, default=4864)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--max-cache-blocks-per-seq", type=int, default=None)
    parser.add_argument("--kv-ratio", type=float, default=0.2)
    parser.add_argument("--min-pages", type=int, default=None)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum sequence length (default: model max_position_embeddings)",
    )
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--enable-async-compress", action="store_true")
    parser.add_argument("--enable-hybrid-engine", action="store_true")
    parser.add_argument("--enable-prefix-cache", action="store_true")
    parser.add_argument("--use-global-score", action="store_true")
    parser.add_argument("--decay-factor", type=float, default=0.8)
    parser.add_argument("--max-norm", action="store_true")
    parser.add_argument(
        "--use-redundancy",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--lightning-redundancy",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--redundancy-lambda", type=float, default=0.2)
    parser.add_argument("--redundancy-temperature", type=float, default=0.4)
    parser.add_argument("--enable-pooling", action="store_true")
    parser.add_argument("--continues-pooling", action="store_true")
    parser.add_argument("--use-attention-sink", action="store_true")
    parser.add_argument("--sink-len", type=int, default=4)
    parser.add_argument("--query-cache-len", type=int, default=16)
    parser.add_argument("--layer-stride", type=int, default=8)
    parser.add_argument("--max-compress-blocks", type=int, default=600)
    parser.add_argument("--max-conversations", type=int, default=256)
    parser.add_argument("--session-idle-timeout", type=float, default=3600.0)
    parser.add_argument(
        "--log-requests",
        action="store_true",
        help="Print per-request session/token summaries to stdout",
    )
    return parser


def main():
    args = build_parser().parse_args()
    if args.kv_budget <= 0 or args.block_size <= 0:
        raise SystemExit("--kv-budget and --block-size must be positive")
    if args.block_size % 256 != 0:
        raise SystemExit("--block-size must be a multiple of 256")
    if not (0.0 <= args.kv_ratio <= 1.0):
        raise SystemExit("--kv-ratio must be between 0 and 1")
    if args.max_cache_blocks_per_seq is not None:
        max_cache_blocks = args.max_cache_blocks_per_seq
    else:
        max_cache_blocks = max(1, args.kv_budget // args.block_size)
    min_pages = (
        args.min_pages
        if args.min_pages is not None
        else max(2, max_cache_blocks + 1)
    )
    if min_pages < 2:
        raise SystemExit("--min-pages must be >= 2")

    model_path = resolve_model_path(args.model)

    import uvicorn

    llm = ZipLLM(
        model_path,
        max_cache_blocks_per_seq=max_cache_blocks,
        dynamic_cache_ratio=args.kv_ratio,
        min_cache_pages=min_pages,
        kvcache_block_size=args.block_size,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        repetition_penalty=args.repetition_penalty,
        enable_async_compress=args.enable_async_compress,
        enable_hybrid_engine=args.enable_hybrid_engine,
        enable_prefix_cache=args.enable_prefix_cache,
        use_global_score=args.use_global_score,
        decay_factor=args.decay_factor,
        max_norm=args.max_norm,
        use_redudancy=args.use_redundancy,
        lightning_redudancy=args.lightning_redundancy,
        redudancy_lambda=args.redundancy_lambda,
        redudancy_temperature=args.redundancy_temperature,
        enable_pooling=args.enable_pooling,
        continues_pooling=args.continues_pooling,
        use_attention_sink=args.use_attention_sink,
        sink_len=args.sink_len,
        query_cache_len=args.query_cache_len,
        layer_stride=args.layer_stride,
        max_compress_blocks=args.max_compress_blocks,
    )
    llm.start()
    app = build_app(
        llm,
        args.model,
        default_temperature=args.temperature,
        default_max_tokens=args.max_tokens,
        max_conversations=args.max_conversations,
        session_idle_timeout=args.session_idle_timeout,
        log_requests=args.log_requests,
    )
    print(
        f"Zipage Anthropic Messages server ready: model={args.model} "
        f"http://{args.host}:{args.port}",
        flush=True,
    )
    print(
        "Claude Code:\n"
        f"  export ANTHROPIC_BASE_URL=http://127.0.0.1:{args.port}\n"
        "  export ANTHROPIC_AUTH_TOKEN=sk-zipage\n"
        f"  export ANTHROPIC_MODEL={args.model}\n"
        "  claude",
        flush=True,
    )
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        llm.stop()
        llm.exit()


if __name__ == "__main__":
    main()

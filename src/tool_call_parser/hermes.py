"""Hermes and Qwen 2.5/3: ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``."""

import re

from ._core import Call, Parsed, Quoted, cut, read_json, split_thinking

MARKER = "<tool_call>"
_CLOSE = re.compile(r"\s*</tool_call>")


def parse(text: str) -> Parsed:
    reasoning, body = split_thinking(text)
    result = Parsed("", reasoning=reasoning)
    if MARKER in reasoning:
        result.warnings.append("ignored a tool call inside the reasoning")
    quoted = Quoted(body)
    position = body.find(MARKER)
    while position >= 0:
        end = position + len(MARKER)
        if position not in quoted:
            found = read_json(body, end)
            value = found[0] if found else None
            if isinstance(value, dict) and isinstance(value.get("name"), str):
                end = found[1]
                if close := _CLOSE.match(body, end):
                    end = close.end()
                result.calls.append(Call(value["name"], value.get("arguments", {}), position, end))
            else:
                result.warnings.append(f"unreadable tool call at character {position}")
        position = body.find(MARKER, end)
    result.content = cut(body, ((call.start, call.end) for call in result.calls))
    return result

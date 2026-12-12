"""Gemma 4: ``<|tool_call>call:name{key:<|"|>text<|"|>,n:2}<tool_call|>``."""

import re
from typing import Any

from ._core import Call, Parsed, Quoted, cut

MARKER = "<|tool_call>"
_OPEN = re.compile(r"<\|tool_call>\s*call:([\w.-]+)\s*(?=\{)")
_CLOSE = re.compile(r"\s*<tool_call\|>")
_THOUGHT = re.compile(r"<\|channel>(?:thought)?\s*(.*?)<channel\|>", re.S)
_KEY = re.compile(r"\s*([^\s:,{}\[\]]+)\s*:")
_LITERAL = re.compile(r"[^,\]}]+")
_QUOTE = '<|"|>'


class _Bad(ValueError):
    pass


def _skip(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _value(text: str, position: int, depth: int = 0) -> tuple[Any, int]:
    """Read one value: a delimited string, object, array or bare literal."""
    if depth > 50:
        raise _Bad("nested too deeply")
    position = _skip(text, position)
    if text.startswith(_QUOTE, position):
        start = position + len(_QUOTE)
        end = text.find(_QUOTE, start)
        if end < 0:
            raise _Bad("unclosed string")
        return text[start:end], end + len(_QUOTE)
    if text[position : position + 1] in ("{", "["):
        is_object = text[position] == "{"
        closing = "}" if is_object else "]"
        items: dict[str, Any] = {}
        values: list[Any] = []
        position = _skip(text, position + 1)
        while text[position : position + 1] != closing:
            if is_object:
                key = _KEY.match(text, position)
                if not key:
                    raise _Bad("expected a key")
                items[key[1].replace(_QUOTE, "")], position = _value(text, key.end(), depth + 1)
            else:
                value, position = _value(text, position, depth + 1)
                values.append(value)
            position = _skip(text, position)
            if text[position : position + 1] == ",":
                position = _skip(text, position + 1)
            elif text[position : position + 1] != closing:
                raise _Bad("unclosed value")
        return (items if is_object else values), position + 1
    literal = _LITERAL.match(text, position)
    if not literal:
        raise _Bad("missing value")
    raw = literal[0].strip()
    for convert in (int, float):
        try:
            return convert(raw), literal.end()
        except ValueError:
            pass
    return {"true": True, "false": False, "null": None, "None": None}.get(raw, raw), literal.end()


def parse(text: str) -> Parsed:
    thoughts = _THOUGHT.findall(text)
    body = _THOUGHT.sub("", text)
    result = Parsed("", reasoning="\n".join(thought.strip() for thought in thoughts))
    if any(MARKER in thought for thought in thoughts):
        result.warnings.append("ignored a tool call inside the reasoning")
    quoted = Quoted(body)
    position = body.find(MARKER)
    while position >= 0:
        end = position + len(MARKER)
        if position not in quoted:
            try:
                opened = _OPEN.match(body, position)
                if not opened:
                    raise _Bad("expected call:name{")
                arguments, end = _value(body, opened.end())
                if close := _CLOSE.match(body, end):
                    end = close.end()
                result.calls.append(Call(opened[1], arguments, position, end))
            except _Bad as error:
                result.warnings.append(f"unreadable tool call at character {position}: {error}")
        position = body.find(MARKER, end)
    result.content = cut(body, ((call.start, call.end) for call in result.calls))
    return result

"""Types and text helpers shared by every model family."""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

_FENCE = re.compile(r"^(```|~~~).*?(?:^\1[ \t]*$|\Z)", re.S | re.M)
_INLINE = re.compile(r"`[^`\n]+`")


@dataclass
class Call:
    name: str
    arguments: Any
    start: int = 0
    end: int = 0


@dataclass
class Parsed:
    """What a family parser found in the raw text."""

    content: str
    calls: list[Call] = field(default_factory=list)
    reasoning: str = ""
    warnings: list[str] = field(default_factory=list)


class Quoted:
    """Positions inside code blocks and inline code."""

    def __init__(self, text: str) -> None:
        self._spans = [match.span() for match in _FENCE.finditer(text)]
        self._spans += [m.span() for m in _INLINE.finditer(text) if m.start() not in self]

    def __contains__(self, position: int) -> bool:
        return any(start <= position < end for start, end in self._spans)


def read_json(text: str, position: int) -> tuple[Any, int] | None:
    """Decode one JSON value. Closing markers inside strings are safe."""
    while position < len(text) and text[position].isspace():
        position += 1
    try:
        return json.JSONDecoder(strict=False).raw_decode(text, position)
    except json.JSONDecodeError:
        return None


def split_thinking(text: str) -> tuple[str, str]:
    """Return (reasoning, rest). The opening tag may be missing."""
    head, tag, rest = text.partition("</think>")
    if tag:
        return head.replace("<think>", "", 1).strip(), rest
    before, tag, thought = text.partition("<think>")
    return (thought.strip(), before) if tag else ("", text)


def cut(text: str, spans: Iterable[tuple[int, int]]) -> str:
    """Remove the spans that became calls."""
    out, last = [], 0
    for start, end in sorted(spans):
        out.append(text[last:start])
        last = max(last, end)
    return "".join([*out, text[last:]]).strip()

"""Mistral: ``[TOOL_CALLS]name[ARGS]{...}``, or the older ``[TOOL_CALLS][{...}]``."""

import re

from ._core import Call, Parsed, Quoted, cut, read_json

MARKER = "[TOOL_CALLS]"
_NAMED = re.compile(r"(?:\[TOOL_CALLS\])?\s*([\w.-]+)(?:\[CALL_ID\][\w-]+)?\[ARGS\]")


def parse(text: str) -> Parsed:
    result = Parsed("")
    quoted = Quoted(text)
    spans = []
    position = text.find(MARKER)
    while position >= 0:
        end = position + len(MARKER)
        if position not in quoted:
            found = read_json(text, end)
            if found and isinstance(found[0], list):
                for item in found[0]:
                    if isinstance(item, dict) and isinstance(item.get("name"), str):
                        result.calls.append(Call(item["name"], item.get("arguments", {})))
                end = found[1]
                spans.append((position, end))
            else:
                start = end = position
                # later calls may repeat the marker or leave it out
                while (named := _NAMED.match(text, end)) and (found := read_json(text, named.end())):
                    result.calls.append(Call(named[1], found[0]))
                    end = found[1]
                if end == start:
                    result.warnings.append(f"unreadable tool call at character {position}")
                    end += len(MARKER)
                else:
                    spans.append((start, end))
        position = text.find(MARKER, end)
    result.content = cut(text, spans).removesuffix("</s>").strip()
    return result

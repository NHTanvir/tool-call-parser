"""Qwen3-Coder and Qwen3.5: ``<function=name><parameter=key>value</parameter></function>``."""

import re

from ._core import Call, Parsed, Quoted, cut, split_thinking

MARKER = "<function="
# The model sometimes drops <tool_call>, </parameter> or </function>.
_CALL = re.compile(
    r"(?:<tool_call>\s*)?<function=(?P<name>[^>\s]+)>(?P<body>.*?)"
    r"(?:</function>(?:\s*</tool_call>)?|</tool_call>)",
    re.S,
)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.S)


def _value(raw: str) -> str:
    """Values sit on their own lines; drop only that one newline on each side."""
    return raw.removeprefix("\n").removesuffix("\n")


def parse(text: str) -> Parsed:
    reasoning, body = split_thinking(text)
    result = Parsed("", reasoning=reasoning)
    if MARKER in reasoning:
        result.warnings.append("ignored a tool call inside the reasoning")
    quoted = Quoted(body)
    for match in _CALL.finditer(body):
        if match.start() in quoted:
            continue
        arguments = {key: _value(raw) for key, raw in _PARAMETER.findall(match["body"])}
        result.calls.append(Call(match["name"], arguments, *match.span()))
    result.content = cut(body, ((call.start, call.end) for call in result.calls))
    left = result.content.rfind(MARKER)
    if left >= 0 and left not in Quoted(result.content):
        result.warnings.append("the last tool call is cut off")
    return result

"""gpt-oss Harmony: messages on the analysis, commentary and final channels."""

import re

from ._core import Call, Parsed, read_json

MARKER = "<|channel|>"
_MESSAGE = re.compile(
    r"(?:<\|start\|>(?P<role>[^<]*))?<\|channel\|>(?P<header>.*?)<\|message\|>"
    r"(?P<body>.*?)(?:<\|end\|>|<\|call\|>|<\|return\|>|(?=<\|start\|>)|\Z)",
    re.S,
)
_RECIPIENT = re.compile(r"to=(?:functions\.)?([\w.-]+)")


def parse(text: str) -> Parsed:
    content, reasoning, calls, warnings = [], [], [], []
    for match in _MESSAGE.finditer(text):
        header = match["header"]
        body = match["body"]
        # the recipient can sit on either side of the channel marker
        recipient = _RECIPIENT.search(f"{match['role'] or ''} {header}")
        if recipient:
            found = read_json(body, 0)
            if found and isinstance(found[0], dict) and not body[found[1] :].strip():
                calls.append(Call(recipient[1], found[0]))
            else:
                warnings.append(f"unreadable arguments for {recipient[1]!r}")
        elif header.strip().startswith("analysis"):
            reasoning.append(body.strip())
        else:
            content.append(body.strip())
    if not (content or reasoning or calls or warnings):
        return Parsed(text.strip(), warnings=["no complete Harmony message found"])
    return Parsed("\n".join(content), calls, "\n".join(reasoning), warnings)

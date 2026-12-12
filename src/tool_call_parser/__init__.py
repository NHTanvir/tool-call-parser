"""Turn raw local-model text into OpenAI tool_calls."""

import json
from dataclasses import dataclass
from typing import Any

from . import gemma4, harmony, hermes, llama3_json, mistral, qwen3_coder

__version__ = "0.1.0"
__all__ = ["FAMILIES", "ParseResult", "detect", "parse"]

# Checked in this order by detect(): the most specific marker comes first.
FAMILIES = {
    "harmony": harmony,
    "gemma4": gemma4,
    "llama3_json": llama3_json,
    "mistral": mistral,
    "qwen3_coder": qwen3_coder,
    "hermes": hermes,
}


@dataclass(frozen=True)
class ParseResult:
    content: str
    reasoning_content: str
    tool_calls: list[dict[str, Any]]
    family: str | None
    warnings: list[str]

    def message(self) -> dict[str, Any]:
        """Return an OpenAI assistant message."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.reasoning_content:
            message["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            message["tool_calls"] = self.tool_calls
        return message


def detect(text: str) -> str | None:
    """Guess the model family from the markers in the text.

    Llama 3 without ``<|python_tag|>`` looks like any JSON answer, so it is
    never guessed. Pass ``family="llama3_json"`` for it.
    """
    return next((name for name, family in FAMILIES.items() if family.MARKER in text), None)


def parse(text: str, family: str = "auto") -> ParseResult:
    """Parse one complete model output."""
    if family != "auto" and family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}, expected auto or one of: {', '.join(FAMILIES)}")
    chosen = detect(text) if family == "auto" else family
    parsed = FAMILIES[chosen or "hermes"].parse(text)
    calls = []
    for number, call in enumerate(parsed.calls):
        arguments = call.arguments
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        function = {"name": call.name, "arguments": arguments}
        calls.append({"id": f"call_{number}", "type": "function", "function": function})
    return ParseResult(parsed.content, parsed.reasoning, calls, chosen, parsed.warnings)

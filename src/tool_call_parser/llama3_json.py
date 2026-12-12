"""Llama 3: the whole answer is ``{"name": ..., "parameters": ...}``."""

from ._core import Call, Parsed, read_json

MARKER = "<|python_tag|>"


def _calls(text: str) -> list[Call] | None:
    """Calls may be separated by ``;``. Any other text means this is an answer."""
    calls, position = [], 0
    while position < len(text):
        found = read_json(text, position)
        if not found or not isinstance(found[0], dict) or not isinstance(found[0].get("name"), str):
            return None
        value, position = found
        arguments = value.get("parameters", value.get("arguments"))
        if not isinstance(arguments, dict):
            return None
        calls.append(Call(value["name"], arguments))
        while position < len(text) and text[position] in "; \n\t":
            position += 1
    return calls


def parse(text: str) -> Parsed:
    before, tag, after = text.partition(MARKER)
    body = after if tag else before
    for ending in ("<|eom_id|>", "<|eot_id|>"):
        body = body.strip().removesuffix(ending)
    calls = _calls(body.strip())
    if calls:
        return Parsed(before.strip() if tag else "", calls)
    return Parsed(text.strip(), warnings=["unreadable tool call after <|python_tag|>"] if tag else [])

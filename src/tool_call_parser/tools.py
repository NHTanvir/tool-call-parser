"""Use your tool definitions to filter calls and convert argument types."""

import json
from typing import Any

from ._core import Call


def schemas(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map tool name to parameter schema. Accepts both OpenAI tool shapes."""
    found = {}
    for tool in tools:
        function = tool.get("function", tool)
        found[function["name"]] = function.get("parameters") or {}
    return found


def _convert(value: Any, schema: dict[str, Any]) -> Any:
    """Turn text into the type the schema asks for, or return it unchanged."""
    kinds = schema.get("type")
    kinds = kinds if isinstance(kinds, list) else [kinds]
    if not isinstance(value, str) or "string" in kinds or kinds == [None]:
        return value
    try:
        decoded = json.loads(value.strip().lower() if "boolean" in kinds else value)
    except json.JSONDecodeError:
        return value
    if isinstance(decoded, bool):
        matches = "boolean" in kinds
    elif isinstance(decoded, int):
        matches = "integer" in kinds or "number" in kinds
    else:
        names = {float: "number", dict: "object", list: "array", type(None): "null"}
        matches = names.get(type(decoded)) in kinds
    return decoded if matches else value


def apply(calls: list[Call], tools: list[dict[str, Any]]) -> tuple[list[Call], list[str]]:
    """Return the allowed calls with converted arguments, and warnings."""
    known = schemas(tools)
    allowed, warnings = [], []
    for call in calls:
        if call.name not in known:
            warnings.append(f"ignored a call to unknown tool {call.name!r}")
            continue
        properties = known[call.name].get("properties") or {}
        if isinstance(call.arguments, dict):
            call.arguments = {key: _convert(v, properties.get(key) or {}) for key, v in call.arguments.items()}
            missing = [key for key in known[call.name].get("required", []) if key not in call.arguments]
            if missing:
                warnings.append(f"{call.name!r} is missing {', '.join(missing)}")
        allowed.append(call)
    return allowed, warnings

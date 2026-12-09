"""Build JSON tool schemas from the Python tool functions (single source of truth).

Used by the AgentCore Gateway Lambda target, whose tools must be declared with a
name, description and JSON input schema. Deriving them from `app.tools` means the
schema can never drift from the real function signatures (a test enforces it).
"""
from __future__ import annotations

import inspect
import types
from collections.abc import Callable
from typing import Any, Union, get_args, get_origin, get_type_hints

_JSON_TYPES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _json_type(tp: Any) -> str:
    if get_origin(tp) in (Union, types.UnionType):  # Optional[X] -> X
        args = [a for a in get_args(tp) if a is not type(None)]
        return _json_type(args[0]) if args else "string"
    return _JSON_TYPES.get(tp, "string")


def tool_spec(fn: Callable) -> dict:
    hints = get_type_hints(fn)
    properties: dict[str, dict] = {}
    required: list[str] = []
    for name, param in inspect.signature(fn).parameters.items():
        properties[name] = {"type": _json_type(hints.get(name, str)), "description": name.replace("_", " ")}
        if param.default is inspect.Parameter.empty:
            required.append(name)
    doc = inspect.getdoc(fn) or fn.__name__
    return {
        "name": fn.__name__,
        "description": doc.splitlines()[0],
        "inputSchema": {"type": "object", "properties": properties, "required": required},
    }


def tool_specs(funcs: list[Callable]) -> list[dict]:
    return [tool_spec(f) for f in funcs]

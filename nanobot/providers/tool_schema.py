"""Outbound tool-schema adaptations for models that mishandle array-form types."""

from __future__ import annotations

from typing import Any

# mimo-v2.6-flash drops structured tool arguments at array-form parameter types
# (e.g. ``["integer", "null"]``) and emits a textual ``<tool_call>`` instead.
_NO_NULLABLE_UNION_MODELS: frozenset[str] = frozenset({
    "mimo-v2.6-flash",
    "mimo-v2.6-flash[1m]",
})


def rejects_nullable_type_unions(model_name: str) -> bool:
    return model_name.lower().rsplit("/", 1)[-1] in _NO_NULLABLE_UNION_MODELS


def _flatten(node: Any) -> Any:
    if isinstance(node, list):
        return [_flatten(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {key: _flatten(value) for key, value in node.items()}
    type_ = out.get("type")
    if isinstance(type_, list) and len(type_) == 2 and "null" in type_ and type_ != ["null", "null"]:
        out["type"] = next(t for t in type_ if t != "null")
    return out


def flatten_nullable_types(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Return a copy of ``tools`` with ``["x", "null"]`` types reduced to ``"x"``.

    Multi-type unions are left untouched. The input is never mutated.
    """
    return _flatten(tools) if tools else tools

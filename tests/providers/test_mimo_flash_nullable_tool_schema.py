"""mimo-v2.6-flash drops structured arguments at array-form parameter types."""

from __future__ import annotations

import copy
from typing import Any
from unittest.mock import patch

import pytest

from nanobot.providers.anthropic_provider import AnthropicProvider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.registry import PROVIDERS


def _tools() -> list[dict[str, Any]]:
    return [{
        "type": "function",
        "function": {
            "name": "exec_session",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "timeout_ms": {"type": ["integer", "null"], "minimum": 1},
                    "tags": {"type": "array", "items": {"type": ["string", "null"]}},
                    "multi": {"type": ["integer", "string"]},
                },
                "required": ["session_id"],
            },
        },
    }]


def _openai_props(model: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
    spec = {s.name: s for s in PROVIDERS}["xiaomi_mimo"]
    provider = OpenAICompatProvider(api_key="k", default_model=model, spec=spec)
    kwargs = provider._build_kwargs(
        messages=[{"role": "user", "content": "hi"}], tools=tools, model=None,
        max_tokens=100, temperature=0.1, reasoning_effort=None, tool_choice=None,
    )
    return kwargs["tools"][0]["function"]["parameters"]["properties"]


def _anthropic_props(model: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
    with patch("anthropic.AsyncAnthropic"):
        provider = AnthropicProvider(api_key="k", default_model=model)
    kwargs = provider._build_kwargs(
        messages=[{"role": "user", "content": "hi"}], tools=tools, model=None,
        max_tokens=100, temperature=0.1, reasoning_effort=None, tool_choice=None,
        supports_caching=False,
    )
    return kwargs["tools"][0]["input_schema"]["properties"]


@pytest.mark.parametrize("build", [_openai_props, _anthropic_props])
@pytest.mark.parametrize("model", ["mimo-v2.6-flash", "mimo-v2.6-flash[1m]"])
def test_flash_flattens_nullable_types_without_mutating_input(build, model) -> None:
    tools = _tools()
    original = copy.deepcopy(tools)
    props = build(model, tools)
    assert props["timeout_ms"] == {"type": "integer", "minimum": 1}
    assert props["tags"]["items"] == {"type": "string"}
    assert props["multi"] == {"type": ["integer", "string"]}
    assert tools == original


@pytest.mark.parametrize("build", [_openai_props, _anthropic_props])
@pytest.mark.parametrize("model", ["mimo-v2.6-pro", "mimo-v2.6-pro-ultraspeed"])
def test_other_models_keep_nullable_types(build, model) -> None:
    assert build(model, _tools())["timeout_ms"]["type"] == ["integer", "null"]

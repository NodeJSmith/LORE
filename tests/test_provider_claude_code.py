"""The claude_code provider: Claude via the Agent SDK on a Claude Code login.

The SDK's `query` is replaced by a script of messages, so nothing here starts
the CLI.
"""
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock
from pydantic import BaseModel

from lore.config import LoreConfig
from lore.inference.providers import factory
from lore.inference.providers.base import (
    CLAUDE_CODE,
    ProviderKeyError,
    ProviderOutputError,
    ProviderQuotaError,
    ProviderRefusal,
)
from lore.inference.providers.claude_code_model import ClaudeCodeTextModel


class Answer(BaseModel):
    name: str
    count: int


def _result(*, text="", structured=None, is_error=False, usage=None):
    return ResultMessage(
        subtype="error_during_execution" if is_error else "success",
        duration_ms=1, duration_api_ms=1, is_error=is_error, num_turns=1,
        session_id="s", total_cost_usd=0.0,
        usage=usage or {"input_tokens": 10, "cache_read_input_tokens": 5,
                        "output_tokens": 3},
        result=text, structured_output=structured)


def _scripted(*messages):
    seen = {}

    async def query(*, prompt, options):
        seen["prompt"], seen["options"] = prompt, options
        for message in messages:
            yield message
    return query, seen


async def test_generate_returns_text_and_counts_usage():
    query, seen = _scripted(
        AssistantMessage(content=[TextBlock(text="hello")], model="claude-haiku-5-5"),
        _result(text="hello"))
    model = ClaudeCodeTextModel(model="claude-haiku-5-5", effort="low", query=query)
    assert await model.generate("hi") == "hello"
    assert (model.input_tokens, model.output_tokens, model.requests_made) == (15, 3, 1)
    options = seen["options"]
    assert options.tools == [] and options.setting_sources == []
    assert options.strict_mcp_config and options.model == "claude-haiku-5-5"
    assert options.env == {"ANTHROPIC_API_KEY": ""}
    assert options.output_format is None
    await model.aclose()


async def test_generate_json_reads_structured_output():
    query, seen = _scripted(_result(structured={"name": "Donut", "count": 4}))
    model = ClaudeCodeTextModel(model="claude-haiku-5-5", query=query)
    answer = await model.generate_json("who?", Answer)
    assert answer == Answer(name="Donut", count=4)
    assert seen["options"].output_format["type"] == "json_schema"
    await model.aclose()


async def test_generate_json_off_schema_is_an_output_error():
    query, _ = _scripted(_result(text="not json"))
    model = ClaudeCodeTextModel(query=query)
    with pytest.raises(ProviderOutputError):
        await model.generate_json("who?", Answer)
    await model.aclose()


@pytest.mark.parametrize("message, error", [
    ("You've hit your weekly limit · resets Mon 9am", ProviderQuotaError),
    ("Failed to authenticate: invalid credentials", ProviderKeyError),
])
async def test_error_results_map_to_lore_errors(message, error):
    query, _ = _scripted(_result(text=message, is_error=True))
    model = ClaudeCodeTextModel(query=query)
    with pytest.raises(error) as raised:
        await model.generate("hi")
    if error is ProviderQuotaError:
        assert raised.value.daily
    await model.aclose()


REFUSAL = ("API Error: Haiku 5.5 can't help with this. Start a new session to continue."
           "\n\nLearn more: https://www.anthropic.com/legal/aup\n\nDetails: `[bio]`")


async def test_a_refused_result_is_a_refusal_not_a_transport_error():
    # A refusal is an unusable answer: extraction skips the passage. Read as a
    # transport error, the job would wait and resend the same passage forever.
    query, _ = _scripted(_result(text=REFUSAL, is_error=True))
    model = ClaudeCodeTextModel(query=query, model="claude-haiku-5-5")
    with pytest.raises(ProviderRefusal) as raised:
        await model.generate_json("who?", Answer)
    assert raised.value.category == "bio"
    assert raised.value.model == "claude-haiku-5-5"
    await model.aclose()


async def test_a_refusal_raised_by_the_sdk_is_a_refusal():
    async def query(*, prompt, options):
        raise RuntimeError(f"Claude Code returned an error result: {REFUSAL}")
        yield  # pragma: no cover - makes this an async generator

    model = ClaudeCodeTextModel(query=query)
    with pytest.raises(ProviderRefusal):
        await model.generate("hi")
    await model.aclose()


def test_factory_builds_claude_code_without_a_key():
    config = LoreConfig.model_validate({"llm": {
        "provider": "claude_code", "fast_model": "claude-haiku-5-5"}})
    creds = factory.credentials(config)
    assert creds.provider == CLAUDE_CODE
    built = factory.build(creds, config, "extract", gemini_models=())
    assert isinstance(built, ClaudeCodeTextModel)
    assert built.model == "claude-haiku-5-5"
    writer = factory.build(creds, config, "write", gemini_models=())
    assert writer.model == "claude-sonnet-5-5"

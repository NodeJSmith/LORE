"""Claude through the Claude Agent SDK, on the machine's Claude Code login.

For someone with a Claude subscription and no API key: every request runs
the local `claude` CLI as a one-turn completion, so usage counts against the
subscription instead of an API bill. Local mode only (`[lore.llm] provider =
"claude_code"`); the multi-user modes never offer it, because the login
belongs to whoever runs the process.

- Isolation: `tools=[]` (no tool definitions), `setting_sources=[]` (no user
  or project settings, CLAUDE.md, skills or plugins), `strict_mcp_config`
  (no MCP servers) and an empty working directory, so only LORE's prompt
  reaches the model.
- Auth: the CLI prefers ANTHROPIC_API_KEY when it is set and would bill the
  API, so the key is blanked in the CLI's environment.
- Structured output: the SDK's `output_format` json_schema, with the schema
  made strict in providers/schema.py exactly as for the API provider; the
  result's `structured_output` is validated against the pydantic model.
- Errors: a usage-limit result is ProviderQuotaError with `daily` True (a
  subscription window resets in hours, so processing stops and resumes later
  instead of waiting it out); a login failure is ProviderKeyError; a CLI that
  cannot start is ProviderTransportError; anything else unusable is
  ProviderOutputError, which extraction retries then dead-letters.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from lore.inference.providers import roles
from lore.inference.providers.base import (
    CLAUDE_CODE,
    Model,
    ProviderKeyError,
    ProviderOutputError,
    ProviderQuotaError,
    ProviderRefusal,
    ProviderTransportError,
)
from lore.inference.providers.schema import decode, strict_schema

SYSTEM_PROMPT = "Follow the user's instructions exactly. Reply with only what they ask for."
# Structured output is delivered through a tool call the CLI adds, which takes
# a second turn.
MAX_TURNS = 3
_LIMIT = re.compile(r"(usage|rate|session|weekly)\s*limit|hit your .*limit", re.IGNORECASE)
_AUTH = re.compile(r"authenticat|log ?in|credential|401|403", re.IGNORECASE)
# The CLI reports a usage-policy refusal as an error result, not a stop reason:
# "API Error: <model> can't help with this. ... anthropic.com/legal/aup ...
# Details: `[bio]`".
_REFUSAL = re.compile(r"anthropic\.com/legal/aup|can.t help with this", re.IGNORECASE)
_REFUSAL_CATEGORY = re.compile(r"Details:\s*`\[(\w+)\]`")

Usage = Callable[[str, str, int, int], None]


class ClaudeCodeTextModel:
    """One Claude model, via the local Claude Code CLI, behind LORE's TextModel."""

    provider = CLAUDE_CODE

    def __init__(self, *, model: str = roles.ANTHROPIC_DEFAULT, effort: str = "medium",
                 cli_path: str | None = None, query: Any = None,
                 on_usage: Usage | None = None) -> None:
        self.model = model
        self.models = (model,)
        self.effort = effort
        self._cli_path = cli_path or shutil.which("claude")
        self._query = query
        self._on_usage = on_usage
        self._cwd = Path(tempfile.mkdtemp(prefix="lore-claude-code-"))
        self.last_model: str | None = None
        self.requests_made = 0
        self.attempts: dict[str, int] = {}
        self.input_tokens = 0
        self.output_tokens = 0

    def __repr__(self) -> str:
        return f"ClaudeCodeTextModel({self.model!r}, effort={self.effort!r})"

    def _options(self, schema: dict | None):
        from claude_agent_sdk import ClaudeAgentOptions

        extra: dict[str, Any] = {}
        if schema is not None:
            extra["output_format"] = {"type": "json_schema", "schema": schema}
        return ClaudeAgentOptions(
            cli_path=self._cli_path,
            tools=[],
            setting_sources=[],
            strict_mcp_config=True,
            cwd=str(self._cwd),
            system_prompt=SYSTEM_PROMPT,
            model=self.model,
            max_turns=MAX_TURNS,
            effort=self.effort,
            env={"ANTHROPIC_API_KEY": ""},
            **extra,
        )

    async def _run(self, prompt: str, schema: dict | None) -> tuple[str, Any]:
        """(text, structured_output) of one completion."""
        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock
        from claude_agent_sdk import query as sdk_query

        query = self._query or sdk_query
        self.requests_made += 1
        self.attempts[self.model] = self.attempts.get(self.model, 0) + 1
        key_scope.note_request(self.model)
        started = time.monotonic()
        texts: list[str] = []
        result = None
        try:
            async for message in query(prompt=prompt, options=self._options(schema)):
                if isinstance(message, AssistantMessage):
                    texts.extend(b.text for b in message.content if isinstance(b, TextBlock))
                elif isinstance(message, ResultMessage):
                    result = message
        except Exception as exc:  # noqa: BLE001 - every CLI failure maps to a LORE error
            mapped = _map_error(str(exc), self.model)
            tracing.note_attempt(self.model, ok=False, latency_s=time.monotonic() - started,
                                 error=mapped)
            raise mapped from None
        self.last_model = self.model
        if result is None:
            error = ProviderTransportError(
                f"the Claude Code CLI ended without a result ({self.model}).",
                provider=CLAUDE_CODE)
            tracing.note_attempt(self.model, ok=False,
                                 latency_s=time.monotonic() - started, error=error)
            raise error
        self._count(result)
        text = (result.result or "".join(texts)).strip()
        if result.is_error:
            mapped = _map_error(text or str(result.subtype), self.model)
            tracing.note_attempt(self.model, ok=False, latency_s=time.monotonic() - started,
                                 error=mapped)
            raise mapped
        tracing.note_attempt(self.model, ok=True, latency_s=time.monotonic() - started)
        return text, getattr(result, "structured_output", None)

    def _count(self, result: Any) -> None:
        usage = getattr(result, "usage", None) or {}
        tokens_in = int(usage.get("input_tokens", 0) or 0) \
            + int(usage.get("cache_creation_input_tokens", 0) or 0) \
            + int(usage.get("cache_read_input_tokens", 0) or 0)
        tokens_out = int(usage.get("output_tokens", 0) or 0)
        self.input_tokens += tokens_in
        self.output_tokens += tokens_out
        key_scope.note_usage(CLAUDE_CODE, self.model, tokens_in, tokens_out)
        if self._on_usage is not None:
            self._on_usage(CLAUDE_CODE, self.model, tokens_in, tokens_out)

    async def generate(self, prompt: str, *, exhausted_hint: str | None = None) -> str:
        text, _ = await self._run(prompt, None)
        if not text:
            raise ProviderOutputError(f"{self.model} returned an empty answer", text,
                                      self.model, provider=CLAUDE_CODE)
        return text

    async def generate_json(self, prompt: str, schema: type[Model], *,
                            exhausted_hint: str | None = None,
                            avoid: str | None = None) -> Model:
        text, structured = await self._run(prompt, strict_schema(schema))
        raw = json.dumps(structured) if structured is not None else text
        return _decoded(raw, schema, self.model)

    async def aclose(self) -> None:
        shutil.rmtree(self._cwd, ignore_errors=True)


def _map_error(message: str, model: str) -> BaseException:
    if _REFUSAL.search(message):
        found = _REFUSAL_CATEGORY.search(message)
        category = found.group(1) if found else None
        return ProviderRefusal(
            f"{model} declined this request"
            + (f" (category: {category})" if category else "") + ".",
            provider=CLAUDE_CODE, model=model, category=category)
    if _LIMIT.search(message):
        return ProviderQuotaError(
            f"{model}: the Claude subscription's usage limit was reached ({message[:200]}).",
            provider=CLAUDE_CODE, daily=True)
    if _AUTH.search(message):
        return ProviderKeyError(
            f"the Claude Code CLI is not logged in or was refused ({message[:200]}). Run"
            " `claude` once and log in.", provider=CLAUDE_CODE)
    return ProviderTransportError(
        f"the Claude Code CLI failed for {model} ({message[:300]}).", provider=CLAUDE_CODE)


def _decoded(text: str, schema: type[BaseModel], model: str):
    try:
        return decode(text, schema)
    except (ValidationError, json.JSONDecodeError) as exc:
        count = exc.error_count() if isinstance(exc, ValidationError) else 1
        raise ProviderOutputError(
            f"{model} returned output that is not a valid {schema.__name__} JSON"
            f" object ({count} error(s)). Raw start: {text[:200]!r}",
            text, model, provider=CLAUDE_CODE) from exc


from lore import tracing  # noqa: E402
from lore.inference import key_scope  # noqa: E402

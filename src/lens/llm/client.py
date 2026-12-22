"""LLM client — litellm (optional) or openai SDK fallback.

Uses litellm if installed (supports any provider via model routing).
Falls back to the openai SDK with a configurable api_base (works with
any OpenAI-compatible endpoint such as a litellm gateway, vLLM, Ollama).

Includes automatic retry with exponential backoff for rate limit (429) errors.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any, TypeVar, cast

import openai
from pydantic import BaseModel, ValidationError

from lens._install import install_hint
from lens.llm.structured import _NO_SCHEMA_SUPPORT, StructuredOutputError
from lens.llm.structured import is_schema_unsupported as _is_schema_unsupported
from lens.llm.structured import response_format as _response_format
from lens.llm.structured import validate as _validate
from lens.llm.structured import with_schema_prompt as _with_schema_prompt

try:
    import litellm  # ty: ignore[import-not-found, unused-ignore-comment]

    litellm.suppress_debug_info = True  # type: ignore[assignment]
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)
    HAS_LITELLM = True
except ImportError:
    HAS_LITELLM = False

logger = logging.getLogger(__name__)

_ModelT = TypeVar("_ModelT", bound=BaseModel)

DEFAULT_MODEL = "openrouter/anthropic/claude-sonnet-4-6"

# Retry config for rate limits
MAX_RETRIES = 5
INITIAL_BACKOFF = 10  # seconds
MAX_BACKOFF = 120  # seconds


class LLMClient:
    """Async LLM client with litellm (optional) or openai SDK fallback."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        api_base: str | None = None,
        api_key: str | None = None,
        provider_routing: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base or None  # normalize "" to None
        self.api_key = api_key or None
        # OpenRouter provider preferences (sort / max_price / quantizations ...),
        # sent as the request's ``provider`` object. Only the openai path talks to
        # OpenRouter, so litellm's bare provider routing ignores it.
        self.provider_routing = provider_routing or None
        self._openai_client: openai.AsyncOpenAI | None = None
        # Billable completions issued. complete_structured can spend up to three
        # per request (enforced probe, prompt fallback, corrective retry), so
        # callers budgeting a metered API must count these rather than the
        # number of items they attempted. Rate-limit retries are not counted.
        self.calls_made = 0

    def _get_openai_client(self) -> openai.AsyncOpenAI:
        """Get or create cached async openai client."""
        if self._openai_client is None:
            kwargs: dict[str, Any] = {}
            if self.api_base:
                kwargs["base_url"] = self.api_base
            if self.api_key:
                kwargs["api_key"] = self.api_key
            self._openai_client = openai.AsyncOpenAI(**kwargs)
        return self._openai_client

    def _use_litellm(self) -> bool:
        """Whether to route this call through litellm rather than the openai SDK.

        litellm is used only for *bare provider routing* — when no OpenAI-compatible
        endpoint is configured. Whenever an ``api_base`` is set (OpenRouter, a
        litellm gateway, vLLM, Ollama), prefer the openai SDK: it passes the model
        id through verbatim, so a provider-prefixed id like ``google/gemini-...``
        reaches OpenRouter intact. litellm would re-interpret that prefix as its own
        routing scheme and misroute the request.
        """
        return HAS_LITELLM and not self.api_base

    def _extra_body_kwargs(self, reasoning: bool | None = None) -> dict[str, Any]:
        """``extra_body`` carrying OpenRouter-only fields, or nothing when unset.

        ``reasoning`` is an OpenRouter extension, so it is dropped for any other
        ``api_base``: strict OpenAI-compatible endpoints reject unknown fields.
        """
        body: dict[str, Any] = {}
        if self.provider_routing:
            body["provider"] = self.provider_routing
        if reasoning is not None and "openrouter.ai" in (self.api_base or ""):
            body["reasoning"] = {"enabled": reasoning}
        return {"extra_body": body} if body else {}

    def _require_backend(self) -> None:
        """Raise if neither litellm nor api_base is available."""
        if HAS_LITELLM:
            return
        if self.api_base:
            return
        raise RuntimeError(
            "No LLM backend available. Either:\n"
            f"  1. Add litellm. {install_hint('litellm')}\n"
            "  2. Set llm.api_base in ~/.lens/config.yaml to an OpenAI-compatible endpoint"
        )

    @staticmethod
    def _is_rate_limit(error: Exception) -> bool:
        """Check if an error is a rate limit (429) that should be retried."""
        error_str = str(error)
        error_type = type(error).__name__
        return "429" in error_str or "RateLimitError" in error_type

    async def complete(
        self,
        messages: list[dict[str, str]],
        reasoning: bool | None = None,
        **kwargs: Any,
    ) -> str:
        """Send a completion request and return the response text.

        ``reasoning=False`` turns hidden reasoning off on OpenRouter models that
        enable it by default. Those tokens count against ``max_tokens``, so a
        long think can leave no budget for the answer. ``None`` keeps the
        model's default.

        Automatically retries with exponential backoff on rate limit (429) errors.
        """
        self._require_backend()
        # Counted here rather than in _call_llm so a 429 backoff loop registers as
        # one call: a throttled request is not a billed one, and callers use this
        # to budget spend.
        self.calls_made += 1

        last_error: Exception | None = None
        backoff = INITIAL_BACKOFF

        for attempt in range(MAX_RETRIES + 1):
            try:
                return await self._call_llm(messages, reasoning=reasoning, **kwargs)
            except Exception as e:
                if self._is_rate_limit(e) and attempt < MAX_RETRIES:
                    last_error = e
                    logger.info(
                        "Rate limited (attempt %d/%d), waiting %ds...",
                        attempt + 1,
                        MAX_RETRIES,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, MAX_BACKOFF)
                    continue
                raise

        # Should not reach here, but just in case
        assert last_error is not None  # noqa: S101
        raise last_error

    async def _call_llm(
        self,
        messages: list[dict[str, str]],
        reasoning: bool | None = None,
        **kwargs: Any,
    ) -> str:
        """Execute a single LLM call (no retry logic)."""
        if self._use_litellm():
            llm_kwargs: dict[str, Any] = {}
            if self.api_base:
                llm_kwargs["api_base"] = self.api_base
            if self.api_key:
                llm_kwargs["api_key"] = self.api_key
            response = await litellm.acompletion(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **llm_kwargs,
                **kwargs,
            )
            response = cast("litellm.ModelResponse", response)
            content = response.choices[0].message.content
        else:
            from openai.types.chat import ChatCompletionMessageParam

            client = self._get_openai_client()
            typed_messages = cast(list[ChatCompletionMessageParam], messages)
            response = await client.chat.completions.create(
                model=self.model,
                messages=typed_messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **self._extra_body_kwargs(reasoning),
                **kwargs,
            )
            content = response.choices[0].message.content

        if content is None:
            raise ValueError(
                f"LLM returned null content (model={self.model}). "
                "This may indicate content filtering or an unsupported response type."
            )
        return content

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema: type[_ModelT],
        **kwargs: Any,
    ) -> _ModelT:
        """Return a response validated against ``schema``.

        Prefers provider-enforced ``json_schema`` decoding, which makes a
        non-conforming response impossible rather than merely repairable. Support
        is per-endpoint and OpenRouter rejects unsupported endpoints outright, so
        a rejection degrades to a prompt-described schema. Both routes end at the
        same Pydantic gate, so the guarantee is "conforms", not "parses".
        """
        self._require_backend()
        # Keyed by schema as well as endpoint: a 400 can be specific to one
        # schema (an oversized enum, say) and must not disable enforced decoding
        # for every other schema on the same endpoint.
        cache_key = f"{self.api_base or ''}|{self.model}|{schema.__name__}"

        if cache_key not in _NO_SCHEMA_SUPPORT:
            try:
                text = await self.complete(
                    messages, response_format=_response_format(schema), **kwargs
                )
            except Exception as e:
                # Only the *call* can tell us the endpoint lacks support.
                # Validation failures are content problems and must never land
                # here: Pydantic embeds the offending input in its message, and a
                # corpus about LLM engineering readily produces text containing
                # "json_schema", which would masquerade as a capability failure
                # and silently downgrade the rest of the process.
                if not _is_schema_unsupported(e):
                    raise
                logger.info(
                    "Endpoint lacks json_schema support (%s/%s); using prompt schema",
                    self.model,
                    schema.__name__,
                )
                _NO_SCHEMA_SUPPORT.add(cache_key)
            else:
                return await self._validate_or_retry(
                    messages, schema, text, enforce=True, **kwargs
                )

        prompt_messages = _with_schema_prompt(messages, schema)
        text = await self.complete(prompt_messages, **kwargs)
        return await self._validate_or_retry(prompt_messages, schema, text, **kwargs)

    async def _validate_or_retry(
        self,
        messages: list[dict[str, str]],
        schema: type[_ModelT],
        text: str,
        *,
        enforce: bool = False,
        **kwargs: Any,
    ) -> _ModelT:
        """Validate ``text``, spending one corrective retry before giving up.

        Repair runs before validation on both routes. It is text cleanup, not the
        correctness guarantee — Pydantic remains the gate — but it recovers a
        response truncated at ``max_tokens``, which would otherwise fail a whole
        paper over a formatting artefact.
        """
        try:
            return _validate(schema, text)
        except ValidationError as e:
            # Hand back the actual violation rather than re-asking for "valid
            # JSON": the JSON was already valid, it just did not conform.
            logger.info("Response violated %s; retrying with the error", schema.__name__)
            repair_messages = messages + [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": (
                        "Your response did not match the required schema:\n"
                        f"{e}\n\n"
                        "Return ONLY a corrected JSON object matching the schema."
                    ),
                },
            ]
            # Keep the schema on the retry when the first call was enforced —
            # dropping it would trade the provider's guarantee for a plain ask.
            if enforce:
                kwargs = {**kwargs, "response_format": _response_format(schema)}
            retry_text = await self.complete(repair_messages, **kwargs)
            try:
                return _validate(schema, retry_text)
            except ValidationError as final:
                # Carries the text so callers that degrade gracefully (ideation
                # keeps an unusable card as a free-text hypothesis) still have
                # something to work with — on the enforced path too, which is
                # where this corpus actually runs.
                raise StructuredOutputError(
                    f"Response did not match {schema.__name__}: {final}", raw_text=retry_text
                ) from final

    async def stream(
        self,
        messages: list[dict[str, str]],
        reasoning: bool | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Yield completion content deltas as the model produces them.

        ``reasoning`` works as in :meth:`complete`. A model that exhausts
        ``max_tokens`` while reasoning ends the stream normally without yielding
        anything, so callers must treat an empty stream as a failure.

        429s during the *open-stream* phase get the same exponential
        backoff as :meth:`complete`. Once the stream has started yielding
        bytes a mid-iteration error is surfaced to the caller — retrying
        from scratch would emit duplicate tokens.
        """
        self._require_backend()

        last_error: Exception | None = None
        backoff = INITIAL_BACKOFF

        for attempt in range(MAX_RETRIES + 1):
            yielded = False
            try:
                async for delta in self._stream_llm(messages, reasoning=reasoning, **kwargs):
                    yielded = True
                    yield delta
                return
            except Exception as e:
                if not yielded and self._is_rate_limit(e) and attempt < MAX_RETRIES:
                    last_error = e
                    logger.info(
                        "Rate limited (attempt %d/%d), waiting %ds...",
                        attempt + 1,
                        MAX_RETRIES,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, MAX_BACKOFF)
                    continue
                raise

        assert last_error is not None  # noqa: S101
        raise last_error

    async def _stream_llm(
        self,
        messages: list[dict[str, str]],
        reasoning: bool | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """One streaming attempt, no retries. Yields content deltas only;
        empty deltas (role-only chunks, finish_reason chunks) are skipped.
        """
        if self._use_litellm():
            llm_kwargs: dict[str, Any] = {}
            if self.api_base:
                llm_kwargs["api_base"] = self.api_base
            if self.api_key:
                llm_kwargs["api_key"] = self.api_key
            response = await litellm.acompletion(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
                **llm_kwargs,
                **kwargs,
            )
            response = cast("litellm.CustomStreamWrapper", response)
            async for chunk in response:
                delta = getattr(chunk.choices[0].delta, "content", None)
                if delta:
                    yield delta
        else:
            from openai.types.chat import ChatCompletionMessageParam

            client = self._get_openai_client()
            typed_messages = cast(list[ChatCompletionMessageParam], messages)
            stream = await client.chat.completions.create(
                model=self.model,
                messages=typed_messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
                **self._extra_body_kwargs(reasoning),
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

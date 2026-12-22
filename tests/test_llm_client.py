"""Tests for LLM client wrapper."""

from unittest.mock import AsyncMock, patch

import pytest


def test_llm_client_init():
    from lens.llm.client import LLMClient

    client = LLMClient(model="test/model")
    assert client.model == "test/model"


def test_llm_client_default_model():
    from lens.llm.client import LLMClient

    client = LLMClient()
    assert client.model == "openrouter/anthropic/claude-sonnet-4-6"


def test_llm_client_init_with_api_base():
    from lens.llm.client import LLMClient

    client = LLMClient(model="gpt-4", api_base="http://localhost:4000/v1", api_key="sk-test")
    assert client.api_base == "http://localhost:4000/v1"
    assert client.api_key == "sk-test"


def test_llm_client_normalizes_empty_strings():
    from lens.llm.client import LLMClient

    client = LLMClient(api_base="", api_key="")
    assert client.api_base is None
    assert client.api_key is None


@pytest.mark.asyncio
async def test_llm_client_complete_with_litellm():
    from lens.llm.client import HAS_LITELLM, LLMClient

    if not HAS_LITELLM:
        pytest.skip("litellm not installed")

    client = LLMClient(model="test/model")
    mock_response = AsyncMock()
    mock_response.choices = [AsyncMock()]
    mock_response.choices[0].message.content = '{"result": "test"}'

    with patch("litellm.acompletion", return_value=mock_response):
        result = await client.complete(messages=[{"role": "user", "content": "test"}])
        assert result == '{"result": "test"}'


@pytest.mark.asyncio
async def test_llm_client_complete_openai_fallback():
    """Test the openai SDK fallback path (when litellm is unavailable)."""
    from lens.llm.client import LLMClient

    client = LLMClient(model="gpt-4", api_base="http://localhost:4000/v1", api_key="sk-test")

    mock_response = AsyncMock()
    mock_response.choices = [AsyncMock()]
    mock_response.choices[0].message.content = "hello from gateway"

    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    # Force the openai path by temporarily pretending litellm is not available
    with patch("lens.llm.client.HAS_LITELLM", False):
        client._openai_client = mock_client
        result = await client.complete(messages=[{"role": "user", "content": "test"}])
        assert result == "hello from gateway"
        mock_client.chat.completions.create.assert_called_once()


@pytest.mark.asyncio
async def test_llm_client_null_content_raises():
    from lens.llm.client import HAS_LITELLM, LLMClient

    if not HAS_LITELLM:
        pytest.skip("litellm not installed")

    client = LLMClient(model="test/model")
    mock_response = AsyncMock()
    mock_response.choices = [AsyncMock()]
    mock_response.choices[0].message.content = None

    with (
        patch("litellm.acompletion", return_value=mock_response),
        pytest.raises(ValueError, match="null content"),
    ):
        await client.complete(messages=[{"role": "user", "content": "test"}])


def test_require_backend_raises_without_litellm_or_api_base():
    from lens.llm.client import LLMClient

    client = LLMClient(model="test/model")
    with (
        patch("lens.llm.client.HAS_LITELLM", False),
        pytest.raises(RuntimeError, match="No LLM backend available") as err,
    ):
        client._require_backend()
    # ``lens`` on PyPI is an unrelated project; ours is ``lens-research``.
    assert 'pip install "lens-research[litellm]"' in str(err.value)


def test_use_litellm_prefers_openai_when_api_base_set():
    """With an OpenAI-compatible api_base (OpenRouter/gateway/vLLM), prefer the
    openai path even if litellm is installed — litellm re-interprets a
    provider-prefixed id like 'google/gemini-...' and misroutes it, whereas the
    openai SDK passes the id through verbatim."""
    from lens.llm.client import LLMClient

    with patch("lens.llm.client.HAS_LITELLM", True):
        with_base = LLMClient(
            model="google/gemini-3.1-flash-lite-preview",
            api_base="https://openrouter.ai/api/v1",
        )
        assert with_base._use_litellm() is False
        # No endpoint configured: litellm handles pure provider routing.
        no_base = LLMClient(model="openrouter/anthropic/claude-sonnet-4-6")
        assert no_base._use_litellm() is True

    with patch("lens.llm.client.HAS_LITELLM", False):
        no_litellm = LLMClient(model="google/gemini", api_base="https://openrouter.ai/api/v1")
        assert no_litellm._use_litellm() is False


@pytest.mark.asyncio
async def test_complete_with_api_base_uses_openai_even_with_litellm():
    """The regression: a bare provider-prefixed model on OpenRouter must go
    through the openai path, not litellm, when both are available."""
    from lens.llm.client import LLMClient

    client = LLMClient(
        model="google/gemini-3.1-flash-lite-preview",
        api_base="https://openrouter.ai/api/v1",
        api_key="sk-test",
    )
    mock_response = AsyncMock()
    mock_response.choices = [AsyncMock()]
    mock_response.choices[0].message.content = "routed via openai"

    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    with (
        patch("lens.llm.client.HAS_LITELLM", True),
        patch("litellm.acompletion") as mock_litellm,
    ):
        client._openai_client = mock_client
        result = await client.complete(messages=[{"role": "user", "content": "test"}])
        assert result == "routed via openai"
        mock_client.chat.completions.create.assert_called_once()
        mock_litellm.assert_not_called()


@pytest.mark.asyncio
async def test_provider_routing_sent_as_extra_body():
    """OpenRouter provider preferences ride in ``extra_body["provider"]`` on the
    openai path, so price caps / quantization filters reach the router."""
    from lens.llm.client import LLMClient

    routing = {"sort": "price", "max_price": {"prompt": 0.2, "completion": 0.6}}
    client = LLMClient(
        model="deepseek/deepseek-v4.1-flash",
        api_base="https://openrouter.ai/api/v1",
        api_key="sk-test",
        provider_routing=routing,
    )
    mock_response = AsyncMock()
    mock_response.choices = [AsyncMock()]
    mock_response.choices[0].message.content = "ok"
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
    client._openai_client = mock_client

    await client.complete(messages=[{"role": "user", "content": "test"}])

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {"provider": routing}


@pytest.mark.asyncio
async def test_no_provider_routing_sends_no_extra_body():
    from lens.llm.client import LLMClient

    client = LLMClient(model="gpt-4", api_base="http://localhost:4000/v1", api_key="sk-test")
    mock_response = AsyncMock()
    mock_response.choices = [AsyncMock()]
    mock_response.choices[0].message.content = "ok"
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
    client._openai_client = mock_client

    await client.complete(messages=[{"role": "user", "content": "test"}])

    assert "extra_body" not in mock_client.chat.completions.create.call_args.kwargs


@pytest.mark.asyncio
async def test_provider_routing_sent_when_streaming():
    from lens.llm.client import LLMClient

    routing = {"sort": "price"}
    client = LLMClient(
        model="deepseek/deepseek-v4.1-flash",
        api_base="https://openrouter.ai/api/v1",
        api_key="sk-test",
        provider_routing=routing,
    )

    async def _empty_stream():
        return
        yield

    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_empty_stream())
    client._openai_client = mock_client

    async for _ in client.stream(messages=[{"role": "user", "content": "test"}]):
        pass

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {"provider": routing}


def _streaming_client(api_base: str, routing: dict | None = None):
    """An LLMClient whose openai transport returns an empty stream."""
    from lens.llm.client import LLMClient

    client = LLMClient(
        model="deepseek/deepseek-v4.1-flash",
        api_base=api_base,
        api_key="sk-test",
        provider_routing=routing,
    )

    async def _empty_stream():
        return
        yield

    transport = AsyncMock()
    transport.chat.completions.create = AsyncMock(return_value=_empty_stream())
    client._openai_client = transport
    return client, transport.chat.completions.create


@pytest.mark.asyncio
async def test_stream_reasoning_off_is_sent_alongside_routing():
    """Turning reasoning off must not displace the price cap in extra_body."""
    routing = {"sort": "price"}
    client, create = _streaming_client("https://openrouter.ai/api/v1", routing)

    async for _ in client.stream([{"role": "user", "content": "x"}], reasoning=False):
        pass

    assert create.call_args.kwargs["extra_body"] == {
        "provider": routing,
        "reasoning": {"enabled": False},
    }


@pytest.mark.asyncio
async def test_complete_reasoning_off_is_sent():
    client, create = _streaming_client("https://openrouter.ai/api/v1")
    response = AsyncMock()
    response.choices = [AsyncMock()]
    response.choices[0].message.content = "ok"
    create.return_value = response

    await client.complete([{"role": "user", "content": "x"}], reasoning=False)

    kwargs = create.call_args.kwargs
    assert kwargs["extra_body"] == {"reasoning": {"enabled": False}}
    assert "reasoning" not in kwargs


@pytest.mark.asyncio
async def test_reasoning_flag_is_not_sent_to_other_endpoints():
    """``reasoning`` is an OpenRouter field; strict endpoints reject unknown ones."""
    client, create = _streaming_client("http://localhost:4000/v1")

    async for _ in client.stream([{"role": "user", "content": "x"}], reasoning=False):
        pass

    assert "extra_body" not in create.call_args.kwargs

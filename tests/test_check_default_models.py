"""Tests for the weekly check that the default models still exist."""

import httpx
import pytest
from scripts import check_default_models as check

from lens.config import default_config


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(check.time, "sleep", lambda _: None)


def _client(*replies):
    """A client that gives each reply in turn, repeating the last one."""
    seen = []

    def handle(request):
        reply = replies[min(len(seen), len(replies) - 1)]
        seen.append(str(request.url))
        if isinstance(reply, Exception):
            raise reply
        status, expires = reply if isinstance(reply, tuple) else (reply, None)
        return httpx.Response(status, json={"data": {"expiration_date": expires}})

    return httpx.Client(transport=httpx.MockTransport(handle)), seen


LLM = ("llm.extract_model", "openrouter/google/gemini-2.5-flash")
EMBED = ("embeddings.model", "specter2")


def test_covers_every_default_model():
    models = check.default_models(default_config())
    assert set(models) == {
        "llm.default_model",
        "llm.extract_model",
        "llm.label_model",
        "embeddings.model",
    }
    assert all(v.startswith("openrouter/") for k, v in models.items() if k.startswith("llm."))


@pytest.mark.parametrize(
    ("default", "status", "expected"),
    [
        (LLM, 200, None),
        (LLM, 404, "no longer exists"),
        (EMBED, 200, None),
        (EMBED, 401, "no longer exists"),  # how Hugging Face reports an unknown name
        (EMBED, 404, "no longer exists"),
        # No answer is not a pass, and not proof that the model is gone either.
        (LLM, 401, "could not be checked: HTTP 401"),
        (LLM, 503, "could not be checked: HTTP 503"),
        (LLM, httpx.ConnectError("down"), "could not be checked: ConnectError"),
        (("llm.extract_model", "gpt-4"), 200, "not an OpenRouter model"),
    ],
)
def test_problems(default, status, expected):
    client, _ = _client(status)
    problem, warning = check.check_model(client, *default)
    assert warning is None
    if expected is None:
        assert problem is None
    else:
        assert expected in (problem or "")


def test_looks_up_the_name_the_provider_uses():
    client, seen = _client(200)
    check.check_model(client, *LLM)
    check.check_model(client, *EMBED)
    check.check_model(client, "embeddings.model", "allenai/specter2_base")
    assert seen == [
        "https://openrouter.ai/api/v1/model/google/gemini-2.5-flash",
        "https://huggingface.co/api/models/sentence-transformers/specter2",
        "https://huggingface.co/api/models/allenai/specter2_base",
    ]


@pytest.mark.parametrize("hiccup", [429, 503, httpx.ReadTimeout("slow")])
def test_retries_a_temporary_failure(hiccup):
    client, seen = _client(hiccup, 200)
    assert check.check_model(client, *LLM) == (None, None)
    assert len(seen) == 2


def test_announced_retirement_is_a_warning():
    client, _ = _client((200, "2027-01-28"))
    problem, warning = check.check_model(client, *LLM)
    assert problem is None
    assert "2027-01-28" in (warning or "")


@pytest.mark.parametrize(("status", "code"), [(200, 0), (404, 1)])
def test_exit_code(monkeypatch, capsys, status, code):
    client, _ = _client(status)
    monkeypatch.setattr(check.httpx, "Client", lambda **_: client)
    assert check.main() == code
    assert ("::error::" in capsys.readouterr().out) == bool(code)

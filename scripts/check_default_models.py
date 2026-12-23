"""Fail the weekly run when a default model can no longer be used.

The site, the cron and the maintainer's CLI all override the defaults in
``lens.config``, so only new installs use them and nothing else notices when one
breaks. Until 0.15.2, ``extract_model`` named a model OpenRouter had retired and
``embeddings.model`` one that never existed.

This looks the names up in the OpenRouter and Hugging Face catalogues, which is
free and needs no API key. A model that cannot be looked up fails the check too:
otherwise a changed API would turn it into one that always passes.

Usage::

    uv run python -m scripts.check_default_models
"""

from __future__ import annotations

import sys
import time
from typing import Any

import httpx

from lens.config import default_config

OPENROUTER_PREFIX = "openrouter/"
ATTEMPTS = 3


def default_models(config: dict[str, Any]) -> dict[str, str]:
    """Map each default model's setting to its name."""
    models = {f"llm.{k}": v for k, v in config["llm"].items() if k.endswith("_model")}
    models["embeddings.model"] = config["embeddings"]["model"]
    return models


def _get(client: httpx.Client, url: str) -> httpx.Response:
    """GET *url*, retrying dropped connections, rate limits and server errors."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = client.get(url)
            if response.status_code != 429 and response.status_code < 500:
                return response
        except httpx.TransportError:
            if attempt == ATTEMPTS:
                raise
        if attempt < ATTEMPTS:
            time.sleep(5 * attempt)
    return response


def check_model(client: httpx.Client, setting: str, name: str) -> tuple[str | None, str | None]:
    """Return ``(problem, warning)`` for one default; both None when it is fine."""
    if setting == "embeddings.model":
        # A bare name is one of sentence-transformers' own models. Hugging Face
        # answers 401, not 404, for a repository that does not exist.
        repo = name if "/" in name else f"sentence-transformers/{name}"
        url, missing = f"https://huggingface.co/api/models/{repo}", {401, 404}
    elif name.startswith(OPENROUTER_PREFIX):
        slug = name.removeprefix(OPENROUTER_PREFIX)
        url, missing = f"https://openrouter.ai/api/v1/model/{slug}", {404}
    else:
        return f"{setting} ({name}) is not an OpenRouter model, so it was not checked.", None

    try:
        response = _get(client, url)
    except httpx.TransportError as exc:
        return f"{setting} ({name}) could not be checked: {type(exc).__name__}.", None
    if response.status_code in missing:
        return (
            f"{setting} ({name}) no longer exists, so new installs fail. Change the "
            "default in src/lens/config.py and release."
        ), None
    if response.status_code != 200:
        return f"{setting} ({name}) could not be checked: HTTP {response.status_code}.", None

    if name.startswith(OPENROUTER_PREFIX):
        expires = response.json()["data"].get("expiration_date")
        if expires:
            return None, f"{setting} ({name}) is due to be retired on {expires}."
    return None, None


def main() -> int:
    failed = False
    with httpx.Client(timeout=20, follow_redirects=True) as client:
        for setting, name in default_models(default_config()).items():
            problem, warning = check_model(client, setting, name)
            if problem:
                failed = True
                print(f"::error::{problem}")
            elif warning:
                print(f"::warning::{warning}")
            else:
                print(f"OK: {setting} ({name})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

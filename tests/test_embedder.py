"""Tests for local embedding model selection."""

import sys
from types import SimpleNamespace

import pytest

from lens.config import default_config
from lens.taxonomy import embedder


@pytest.fixture
def loaded(monkeypatch):
    """Record which models are loaded instead of downloading them."""
    names: list[str] = []

    def load(name):
        if name == "missing/model":
            raise OSError("Repository Not Found")
        names.append(name)
        return object()

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load)
    )
    monkeypatch.setattr(embedder, "_model_cache", {})
    return names


@pytest.mark.parametrize("name", [None, "", "specter2", default_config()["embeddings"]["model"]])
def test_default_and_old_config_load_a_real_model(loaded, name):
    """``specter2`` was the default until 0.15.2 and never loaded."""
    embedder._get_local_model(name)
    assert loaded == ["all-MiniLM-L6-v2"]


def test_explicit_model_is_used_and_failure_says_why(loaded):
    embedder._get_local_model("allenai/specter2_base")
    assert loaded == ["allenai/specter2_base"]
    with pytest.raises(RuntimeError, match="missing/model.*Repository Not Found"):
        embedder._get_local_model("missing/model")

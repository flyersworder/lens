"""Tests for DeepXiv acquire module and schema extensions."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from lens.cli import app
from lens.store.models import EMBEDDING_DIM, Paper
from lens.store.store import LensStore


def test_paper_model_accepts_keywords_and_github_url():
    """Paper model should accept optional keywords and github_url fields."""
    p = Paper(
        paper_id="2507.01701",
        title="Test Paper",
        abstract="An abstract.",
        authors=["Alice"],
        date="2025-07-02",
        arxiv_id="2507.01701",
        keywords=["blackboard architecture", "multi-agent"],
        github_url="https://github.com/bc200/LbMAS",
    )
    assert p.keywords == ["blackboard architecture", "multi-agent"]
    assert p.github_url == "https://github.com/bc200/LbMAS"


def test_paper_model_defaults_keywords_and_github_url():
    """keywords and github_url should default to empty list and None."""
    p = Paper(
        paper_id="2507.01701",
        title="Test Paper",
        abstract="An abstract.",
        authors=["Alice"],
        date="2025-07-02",
        arxiv_id="2507.01701",
    )
    assert p.keywords == []
    assert p.github_url is None


def test_schema_migration_adds_keywords_and_github_url(tmp_path):
    """init_tables() should add keywords and github_url columns to papers."""
    store = LensStore(str(tmp_path / "test.db"))
    store.init_tables()

    # Insert a paper with the new fields
    store.add_papers(
        [
            {
                "paper_id": "test-001",
                "title": "Test",
                "abstract": "Abstract",
                "authors": ["Alice"],
                "date": "2025-01-01",
                "arxiv_id": "test-001",
                "keywords": ["attention", "transformer"],
                "github_url": "https://github.com/test/repo",
                "embedding": [0.0] * EMBEDDING_DIM,
            }
        ]
    )

    rows = store.query("papers", "paper_id = ?", ("test-001",))
    assert len(rows) == 1
    assert rows[0]["keywords"] == ["attention", "transformer"]
    assert rows[0]["github_url"] == "https://github.com/test/repo"


def test_search_deepxiv_maps_results_to_paper_dicts():
    """search_deepxiv should map DeepXiv search results to LENS Paper dicts."""
    mock_reader = MagicMock()
    mock_reader.search.return_value = {
        "status": "success",
        "total_count": 1,
        "result": [
            {
                "arxiv_id": "2507.01701",
                "title": "Blackboard Multi-Agent Systems",
                "abstract": "We propose bMAS...",
                "authors": [
                    {"name": "Bochen Han"},
                    {"name": "Songmao Zhang"},
                ],
                "categories": ["cs.MA", "cs.AI"],
                "citation_count": 3,
                "score": 33.8,
                "publish_at": "2025-07-02T00:00:00",
            }
        ],
    }

    with (
        patch("lens.acquire.deepxiv.Reader", return_value=mock_reader),
        patch("lens.acquire.deepxiv.HAS_DEEPXIV", True),
    ):
        from lens.acquire.deepxiv import search_deepxiv

        papers = search_deepxiv(query="multi-agent", max_results=5)

    assert len(papers) == 1
    p = papers[0]
    assert p["paper_id"] == "2507.01701"
    assert p["arxiv_id"] == "2507.01701"
    assert p["title"] == "Blackboard Multi-Agent Systems"
    assert p["authors"] == ["Bochen Han", "Songmao Zhang"]
    assert p["citations"] == 3
    assert p["date"] == "2025-07-02"
    assert p["extraction_status"] == "pending"
    assert isinstance(p["quality_score"], float)


def test_search_deepxiv_empty_results():
    """search_deepxiv should return empty list when no results."""
    mock_reader = MagicMock()
    mock_reader.search.return_value = {"status": "success", "total_count": 0, "result": []}

    with (
        patch("lens.acquire.deepxiv.Reader", return_value=mock_reader),
        patch("lens.acquire.deepxiv.HAS_DEEPXIV", True),
    ):
        from lens.acquire.deepxiv import search_deepxiv

        papers = search_deepxiv(query="nonexistent topic xyz")

    assert papers == []


def test_fetch_deepxiv_paper_returns_rich_metadata():
    """fetch_deepxiv_paper should return keywords and github_url."""
    mock_reader = MagicMock()
    mock_reader.brief.return_value = {
        "arxiv_id": "2507.01701",
        "title": "Blackboard Multi-Agent Systems",
        "abstract": "We propose bMAS...",
        "authors": [{"name": "Bochen Han"}],
        "publish_at": "2025-07-02T00:00:00",
        "citations": 3,
        "keywords": ["blackboard architecture", "multi-agent"],
        "github_url": "https://github.com/bc200/LbMAS",
    }

    with (
        patch("lens.acquire.deepxiv.Reader", return_value=mock_reader),
        patch("lens.acquire.deepxiv.HAS_DEEPXIV", True),
    ):
        from lens.acquire.deepxiv import fetch_deepxiv_paper

        paper = fetch_deepxiv_paper("2507.01701")

    assert paper["keywords"] == ["blackboard architecture", "multi-agent"]
    assert paper["github_url"] == "https://github.com/bc200/LbMAS"
    assert paper["paper_id"] == "2507.01701"
    assert paper["authors"] == ["Bochen Han"]


def test_fetch_deepxiv_paper_handles_missing_optional_fields():
    """fetch_deepxiv_paper should handle missing keywords and github_url."""
    mock_reader = MagicMock()
    mock_reader.brief.return_value = {
        "arxiv_id": "2507.01701",
        "title": "A Paper",
        "abstract": "Abstract",
        "publish_at": "2025-07-02T00:00:00",
        "citations": 0,
    }

    with (
        patch("lens.acquire.deepxiv.Reader", return_value=mock_reader),
        patch("lens.acquire.deepxiv.HAS_DEEPXIV", True),
    ):
        from lens.acquire.deepxiv import fetch_deepxiv_paper

        paper = fetch_deepxiv_paper("2507.01701")

    assert paper["keywords"] == []
    assert paper["github_url"] is None


def _search_with_dates(publish_dates, arxiv_dates):
    """Run search_deepxiv over {arxiv_id: publish_at}, stubbing arXiv's answer."""
    mock_reader = MagicMock()
    mock_reader.search.return_value = {
        "result": [
            {"arxiv_id": pid, "title": pid, "publish_at": published}
            for pid, published in publish_dates.items()
        ]
    }
    lookup = AsyncMock(**arxiv_dates)
    with (
        patch("lens.acquire.deepxiv.Reader", return_value=mock_reader),
        patch("lens.acquire.deepxiv.HAS_DEEPXIV", True),
        patch("lens.acquire.deepxiv.fetch_arxiv_dates", lookup),
    ):
        from lens.acquire.deepxiv import search_deepxiv

        papers = search_deepxiv(query="attention")
    return {p["paper_id"]: p for p in papers}, lookup


def test_search_deepxiv_backfills_missing_dates_from_arxiv():
    """Missing or unreadable dates are looked up on arXiv in one request."""
    papers, lookup = _search_with_dates(
        {"1908.06954": None, "1502.03044": "Feb 2015", "2507.01701": "2025-07-02T00:00:00"},
        {"return_value": {"1908.06954": "2019-08-19", "1502.03044": "2015-02-10"}},
    )
    assert papers["1908.06954"]["date"] == "2019-08-19"
    assert papers["1502.03044"]["date"] == "2015-02-10"
    assert papers["2507.01701"]["date"] == "2025-07-02"
    lookup.assert_awaited_once_with(["1908.06954", "1502.03044"])


def test_search_deepxiv_skips_arxiv_when_all_dates_present():
    _, lookup = _search_with_dates({"2507.01701": "2025-07-02"}, {"return_value": {}})
    lookup.assert_not_awaited()


@pytest.mark.parametrize(
    "arxiv_dates", [{"return_value": {}}, {"side_effect": RuntimeError("arXiv down")}]
)
def test_search_deepxiv_leaves_unknown_date_blank(arxiv_dates):
    """An unknown date stays blank: a made-up one sorts and filters as real."""
    papers, _ = _search_with_dates({"1908.06954": None}, arxiv_dates)
    assert papers["1908.06954"]["date"] == ""


def test_fetch_deepxiv_paper_backfills_missing_date_from_arxiv():
    from lens.acquire.quality import quality_score

    mock_reader = MagicMock()
    mock_reader.brief.return_value = {"title": "AoA", "citations": 977}
    with (
        patch("lens.acquire.deepxiv.Reader", return_value=mock_reader),
        patch("lens.acquire.deepxiv.HAS_DEEPXIV", True),
        patch(
            "lens.acquire.deepxiv.fetch_arxiv_dates",
            AsyncMock(return_value={"1908.06954": "2019-08-19"}),
        ),
    ):
        from lens.acquire.deepxiv import fetch_deepxiv_paper

        paper = fetch_deepxiv_paper("1908.06954")
    assert paper["date"] == "2019-08-19"
    assert paper["quality_score"] == quality_score(977, None, "2019-08-19")


# ---------------------------------------------------------------------------
# CLI integration tests
# ---------------------------------------------------------------------------

runner = CliRunner()


def test_cli_deepxiv_search(tmp_path, monkeypatch):
    """lens acquire deepxiv should search and store papers."""
    mock_reader = MagicMock()
    mock_reader.search.return_value = {
        "status": "success",
        "total_count": 1,
        "result": [
            {
                "arxiv_id": "2507.01701",
                "title": "Test Paper",
                "abstract": "Abstract",
                "authors": [{"name": "Alice"}],
                "publish_at": "2025-07-02T00:00:00",
                "citation_count": 1,
            }
        ],
    }

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "storage:\n  data_dir: " + str(tmp_path) + "\nacquire:\n  arxiv_categories: [cs.AI]\n"
    )
    monkeypatch.setenv("LENS_CONFIG_PATH", str(config_path))

    with (
        patch("lens.acquire.deepxiv.Reader", return_value=mock_reader),
        patch("lens.acquire.deepxiv.HAS_DEEPXIV", True),
    ):
        result = runner.invoke(app, ["acquire", "deepxiv", "multi-agent"])

    assert result.exit_code == 0
    assert "1" in result.output


def test_cli_deepxiv_not_installed(tmp_path, monkeypatch):
    """lens acquire deepxiv should print helpful error when not installed."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "storage:\n  data_dir: " + str(tmp_path) + "\nacquire:\n  arxiv_categories: [cs.AI]\n"
    )
    monkeypatch.setenv("LENS_CONFIG_PATH", str(config_path))

    with patch("lens.acquire.deepxiv.HAS_DEEPXIV", False):
        result = runner.invoke(app, ["acquire", "deepxiv", "multi-agent"])

    assert result.exit_code == 1
    assert "not installed" in result.output
    # Rich drops an unescaped "[deepxiv]", which would leave the wrong command.
    assert "lens-research[deepxiv]" in result.output


# ---------------------------------------------------------------------------
# Live integration tests (require deepxiv-sdk and network access)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_deepxiv_search_live():
    """Integration test: search DeepXiv for real papers."""
    from lens.acquire.deepxiv import HAS_DEEPXIV, search_deepxiv

    if not HAS_DEEPXIV:
        pytest.skip("deepxiv-sdk not installed")

    from deepxiv_sdk.reader import RateLimitError, ServerError

    try:
        papers = search_deepxiv(query="transformer attention", max_results=3)
    except (ServerError, RateLimitError) as e:
        pytest.skip(f"DeepXiv upstream unavailable: {e}")
    except Exception as e:
        if "token" in str(e).lower() or "auth" in str(e).lower() or "401" in str(e):
            pytest.skip(f"DeepXiv API token not configured: {e}")
        raise

    if not papers:
        pytest.skip("DeepXiv upstream returned no results (likely degraded)")

    p = papers[0]
    assert p["paper_id"]
    assert p["title"]
    assert p["date"]
    assert isinstance(p["quality_score"], float)


@pytest.mark.integration
def test_deepxiv_fetch_paper_live():
    """Integration test: fetch a known paper via DeepXiv."""
    from lens.acquire.deepxiv import HAS_DEEPXIV, fetch_deepxiv_paper

    if not HAS_DEEPXIV:
        pytest.skip("deepxiv-sdk not installed")

    from deepxiv_sdk.reader import RateLimitError, ServerError

    try:
        paper = fetch_deepxiv_paper("2507.01701")
    except (ServerError, RateLimitError) as e:
        pytest.skip(f"DeepXiv upstream unavailable: {e}")
    except Exception as e:
        if "token" in str(e).lower() or "auth" in str(e).lower() or "401" in str(e):
            pytest.skip(f"DeepXiv API token not configured: {e}")
        raise

    if not paper.get("title"):
        pytest.skip("DeepXiv upstream returned stub response (likely degraded)")

    assert paper["paper_id"] == "2507.01701"
    assert isinstance(paper["keywords"], list)


@pytest.mark.parametrize("args", [["attention"], ["--paper", "1908.06954"]])
def test_cli_deepxiv_reacquire_fills_blank_date(tmp_path, monkeypatch, args):
    """If arXiv was down the first time, running the command again repairs the row."""
    from lens.acquire.quality import quality_score

    result = {"arxiv_id": "1908.06954", "title": "AoA", "abstract": "A"}
    mock_reader = MagicMock()
    mock_reader.search.return_value = {"result": [result]}
    mock_reader.brief.return_value = result
    config_path = tmp_path / "config.yaml"
    config_path.write_text("storage:\n  data_dir: " + str(tmp_path) + "\n")
    monkeypatch.setenv("LENS_CONFIG_PATH", str(config_path))
    lookup = AsyncMock(
        side_effect=[
            RuntimeError("arXiv down"),
            {"1908.06954": "2019-08-19"},
            {"1908.06954": "2001-01-01"},
        ]
    )

    def acquire():
        out = runner.invoke(app, ["acquire", "deepxiv", *args])
        assert out.exit_code == 0, out.output
        return store.query("papers")[0]

    store = LensStore(str(tmp_path / "lens.db"))
    with (
        patch("lens.acquire.deepxiv.Reader", return_value=mock_reader),
        patch("lens.acquire.deepxiv.HAS_DEEPXIV", True),
        patch("lens.acquire.deepxiv.fetch_arxiv_dates", lookup),
    ):
        assert acquire()["date"] == ""
        # Enrichment since then must survive, and count toward the new score.
        store.update("papers", "citations = ?", "paper_id = ?", (977, "1908.06954"))
        row = acquire()
        assert row["date"] == "2019-08-19"
        assert row["citations"] == 977
        assert row["quality_score"] == pytest.approx(quality_score(977, None, "2019-08-19"))
        # A known date is never overwritten.
        assert acquire()["date"] == "2019-08-19"
    events = store.query("event_log", "action = ?", ("paper.date_filled",))
    assert [e["target_id"] for e in events] == ["1908.06954"]

"""Tests for the weekly run's health check."""

import sqlite3
import sys

import pytest

from lens.knowledge.events import log_event

GOOD = {
    "papers_fetched": 50,
    "papers_acquired": 50,
    "papers_extracted": 50,
    "papers_failed": 0,
    "retries_failed": 0,
}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, None),
        ({"papers_extracted": 45, "papers_failed": 5}, None),  # exactly 10% is allowed
        ({"papers_extracted": 44, "papers_failed": 6}, "6 of 50"),
        # 2026-12-21: judged on that week's new papers, not on the 58 retries.
        ({"papers_extracted": 46, "papers_failed": 20, "retries_failed": 42}, "20 of 50"),
        # A stuck backlog must not keep the run red while new papers succeed.
        ({"papers_extracted": 50, "retries_failed": 42}, None),
        # One or two failures are ordinary noise, however small the run.
        ({"papers_acquired": 3, "papers_extracted": 1, "papers_failed": 2}, None),
        ({"papers_acquired": 3, "papers_extracted": 0, "papers_failed": 3}, "3 of 3"),
        ({"papers_extracted": 0, "papers_failed": 50}, "50 of 50"),
        # arXiv answered but everything is already stored: a same-day rerun.
        ({"papers_acquired": 0, "papers_extracted": 0}, None),
        # arXiv gave nothing: 2026-09-28 and 2026-11-02.
        ({"papers_fetched": 0, "papers_acquired": 0, "papers_extracted": 0}, "arXiv"),
    ],
)
def test_find_problems(change, expected):
    from scripts.check_monitor_health import find_problems

    problems = find_problems({**GOOD, **change})
    if expected is None:
        assert problems == []
    else:
        assert len(problems) == 1
        assert expected in problems[0]


def _run(monkeypatch, db_path):
    from scripts.check_monitor_health import main

    monkeypatch.setattr(sys, "argv", ["check_monitor_health", "--local", str(db_path)])
    return main()


def test_check_judges_the_latest_cycle_only(store, tmp_path, monkeypatch, capsys):
    bad = {**GOOD, "papers_extracted": 20, "papers_failed": 30}
    log_event(store, "monitor", "monitor.completed", detail=bad)
    assert _run(monkeypatch, tmp_path / "test.db") == 1
    assert "::error::" in capsys.readouterr().out

    log_event(store, "monitor", "monitor.completed", detail=GOOD)
    assert _run(monkeypatch, tmp_path / "test.db") == 0
    assert "::error::" not in capsys.readouterr().out


def test_check_fails_when_no_cycle_was_recorded(store, tmp_path, monkeypatch, capsys):
    """A check that finds nothing to read must not report a healthy run."""
    assert _run(monkeypatch, tmp_path / "test.db") == 1
    assert "::error::" in capsys.readouterr().out


def test_check_does_not_create_a_missing_db(tmp_path, monkeypatch):
    with pytest.raises(sqlite3.OperationalError):
        _run(monkeypatch, tmp_path / "absent.db")
    assert not (tmp_path / "absent.db").exists()

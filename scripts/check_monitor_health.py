"""Fail the weekly run when the last monitor cycle quietly went wrong.

``lens monitor`` is fail-soft: a failed arXiv fetch or LLM extraction only logs
a warning, so the cron stays green. From 2026-11-16 to 2026-12-21 every run lost
36-58% of its extractions that way before anyone noticed. This reads the counts
the cycle recorded in ``event_log`` and exits 1 when they look wrong.

It is the workflow's last step, so the good part of the week's work is already
published by the time it fails the run.

Usage::

    uv run python -m scripts.check_monitor_health --local ~/.lens/data/lens.db
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

# Share of the week's new papers. Healthy runs sat at 0-2% from April to November
# 2026; the bad ones after that were at 36-54%.
MAX_FAILURE_RATE = 0.10
# Below this, failures are ordinary noise: in a run of 3 papers, one is 33%.
MIN_FAILURES = 3


def find_problems(counts: dict[str, int], max_failure_rate: float = MAX_FAILURE_RATE) -> list[str]:
    """Describe what went wrong in a cycle; empty when it looks healthy."""
    problems = []
    # Fetched, not acquired: a same-day rerun fetches papers that are all stored.
    if counts["papers_fetched"] == 0:
        problems.append(
            "arXiv returned no papers, so nothing new was added and earlier failed "
            "extractions were not retried. See the monitor step's log for the error."
        )
    # New papers only. Retries of earlier failures are printed but not judged, or a
    # few papers that never extract would keep every run red.
    failed, acquired = counts["papers_failed"], counts["papers_acquired"]
    if failed >= MIN_FAILURES and failed > max_failure_rate * acquired:
        problems.append(
            f"{failed} of {acquired} new papers failed extraction ({failed / acquired:.0%}; "
            f"the limit is {max_failure_rate:.0%}). They are retried on the next run that "
            "finds new papers."
        )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the last monitor cycle's counts.")
    parser.add_argument(
        "--local",
        default=str(Path.home() / ".lens" / "data" / "lens.db"),
        help="Path to the local LENS DB (default: ~/.lens/data/lens.db)",
    )
    args = parser.parse_args()

    db = sqlite3.connect(f"file:{Path(args.local).expanduser()}?mode=ro", uri=True)
    try:
        row = db.execute(
            "SELECT detail FROM event_log WHERE action = 'monitor.completed' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        db.close()

    if row is None:
        problems = ["No monitor.completed event found, so the run cannot be checked."]
    else:
        counts = json.loads(row[0])
        print("Last monitor cycle:", ", ".join(f"{k}={v}" for k, v in counts.items()))
        problems = find_problems(counts)

    for problem in problems:
        print(f"::error::{problem}")
    if not problems:
        print("Healthy.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

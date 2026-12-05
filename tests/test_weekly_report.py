"""Unit tests for scripts/weekly_report.py and posting slot scheduling."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from core.buffer_client import next_posting_slot
from scripts.weekly_report import analyze_performance, enrich_with_state, load_analytics_csv


def test_next_posting_slot_picks_next_utc_window() -> None:
    now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    slot = next_posting_slot(["07:00", "14:00", "20:00"], now=now)
    assert slot == "2026-12-05T14:00:00.000Z"

    late = datetime(2026, 12, 5, 22, 0, tzinfo=timezone.utc)
    next_day_slot = next_posting_slot(["07:00", "14:00", "20:00"], now=late)
    assert next_day_slot == "2026-12-06T07:00:00.000Z"


def test_weekly_report_csv_and_analysis(tmp_path: Path) -> None:
    csv_file = tmp_path / "yt_analytics.csv"
    csv_file.write_text(
        "Video title,Average view duration,Stayed to watch (%)\n"
        "Total,0:25,50%\n"
        "Story A,0:38,72.5%\n"
        "Story B,0:19,41.0%\n",
        encoding="utf-8",
    )
    rows = load_analytics_csv(csv_file)
    assert len(rows) == 2
    assert rows[0]["avg_view_duration_sec"] == 38.0
    assert rows[0]["viewed_rate_pct"] == 72.5

    published = [
        {"title": "Story A", "format": "explainer", "published_at": "2026-12-05T14:00:00+00:00"},
        {"title": "Story B", "format": "timeline", "published_at": "2026-12-05T07:00:00+00:00"},
    ]
    enriched = enrich_with_state(rows, published)
    report = analyze_performance(enriched)
    assert report["best_format"] == "explainer"
    assert report["best_hour"] == "14:00"
    assert len(report["suggestions"]) == 3

"""Free weekly analytics report from exported YouTube Studio & Facebook Insights CSVs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from core.storage import read_state, write_state

YT_PUBLISHED_PATH = Path("state/youtube_news_published.json")
FB_STATE_PATH = Path("state/facebook_reels.json")
WEIGHTS_PATH = Path("state/performance_weights.json")


def _parse_float(val: Any) -> float:
    if val is None:
        return 0.0
    s = str(val).strip().rstrip("%")
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                return float(parts[0]) * 60 + float(parts[1])
            if len(parts) == 3:
                return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def load_analytics_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Parse a YouTube Studio or Facebook Insights CSV export into normalized rows."""
    path = Path(csv_path)
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            norm = {k.strip().lower(): v for k, v in raw.items() if k}
            title = (
                norm.get("video title")
                or norm.get("title")
                or norm.get("content title")
                or ""
            ).strip()
            if not title or title.lower() == "total":
                continue

            avg_dur = _parse_float(
                norm.get("average view duration")
                or norm.get("avg_view_duration")
                or norm.get("average watch time")
                or 0
            )
            viewed_rate = _parse_float(
                norm.get("stayed to watch (%)")
                or norm.get("viewed vs swiped away (%)")
                or norm.get("viewed_rate")
                or norm.get("3-second view rate (%)")
                or 0
            )
            rows.append(
                {
                    "title": title,
                    "avg_view_duration_sec": avg_dur,
                    "viewed_rate_pct": viewed_rate,
                }
            )
    return rows


def enrich_with_state(
    rows: list[dict[str, Any]],
    published_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach format and posting hour (UTC) from published state by matching title."""
    by_title = {
        str(e.get("title", "")).strip().lower(): e
        for e in published_entries
        if isinstance(e, dict)
    }
    enriched: list[dict[str, Any]] = []
    for row in rows:
        meta = by_title.get(row["title"].lower(), {})
        pub_at = str(meta.get("published_at", ""))
        hour = pub_at[11:13] + ":00" if len(pub_at) >= 13 else "unknown"
        enriched.append(
            {
                **row,
                "format": meta.get("format", "unknown"),
                "posting_hour_utc": hour,
            }
        )
    return enriched


def analyze_performance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute top/bottom 5 videos, best format, best posting hour, and 3 suggestions."""
    if not rows:
        return {
            "top_5": [],
            "bottom_5": [],
            "best_format": "unknown",
            "best_hour": "unknown",
            "format_scores": {},
            "suggestions": [
                "Export at least 5 videos from YouTube Studio or Facebook Insights to see trends.",
                "Keep rotating all 4 script formats so viewers do not see repetitive templates.",
                "Test posting across all 3 UTC slots (07:00, 14:00, 20:00) for US/UK/Gulf coverage.",
            ],
        }

    ranked = sorted(
        rows,
        key=lambda r: (r["viewed_rate_pct"], r["avg_view_duration_sec"]),
        reverse=True,
    )
    top_5 = ranked[:5]
    bottom_5 = list(reversed(ranked[-5:]))

    fmt_totals: dict[str, list[float]] = defaultdict(list)
    hour_totals: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        score = r["viewed_rate_pct"] + r["avg_view_duration_sec"]
        if r.get("format") and r["format"] != "unknown":
            fmt_totals[r["format"]].append(score)
        if r.get("posting_hour_utc") and r["posting_hour_utc"] != "unknown":
            hour_totals[r["posting_hour_utc"]].append(score)

    format_scores = {
        fmt: round(sum(vals) / len(vals), 2)
        for fmt, vals in fmt_totals.items()
    }
    hour_scores = {
        hr: round(sum(vals) / len(vals), 2)
        for hr, vals in hour_totals.items()
    }

    best_format = max(format_scores, key=format_scores.get) if format_scores else "unknown"
    best_hour = max(hour_scores, key=hour_scores.get) if hour_scores else "unknown"

    suggestions = [
        f"Favor '{best_format}' slightly more while keeping 4-format rotation active."
        if best_format != "unknown"
        else "Log more published videos so formats can be matched to analytics.",
        f"Prioritize the {best_hour} UTC slot for your highest-confidence stories."
        if best_hour != "unknown"
        else "Spread posts across 07:00, 14:00, and 20:00 UTC to compare audience retention.",
        "Review your bottom 5 hooks: tighten Scene 1 to under 2 seconds with a clear curiosity gap.",
    ]

    return {
        "top_5": top_5,
        "bottom_5": bottom_5,
        "best_format": best_format,
        "best_hour": best_hour,
        "format_scores": format_scores,
        "suggestions": suggestions,
    }


def generate_weekly_report(
    yt_csv: str | Path | None = None,
    fb_csv: str | Path | None = None,
    *,
    save_weights: bool = True,
) -> dict[str, Any]:
    """Generate report for YouTube and Facebook CSV exports and update format weights."""
    yt_pub = read_state(YT_PUBLISHED_PATH, default=[])
    fb_state = read_state(FB_STATE_PATH, default={})
    fb_pub = fb_state.get("published", []) if isinstance(fb_state, dict) else []

    yt_rows = enrich_with_state(load_analytics_csv(yt_csv), yt_pub) if yt_csv else []
    fb_rows = enrich_with_state(load_analytics_csv(fb_csv), fb_pub) if fb_csv else []

    yt_report = analyze_performance(yt_rows)
    fb_report = analyze_performance(fb_rows)

    if save_weights:
        write_state(
            WEIGHTS_PATH,
            {
                "youtube_format_scores": yt_report["format_scores"],
                "facebook_format_scores": fb_report["format_scores"],
            },
        )

    return {"youtube": yt_report, "facebook": fb_report}


def _print_section(name: str, report: dict[str, Any]) -> None:
    print(f"\n=== {name} ===")
    print("Top 5:")
    for r in report["top_5"]:
        print(f"  + {r['title']} | viewed={r['viewed_rate_pct']}% | avg_dur={r['avg_view_duration_sec']}s | fmt={r['format']}")
    print("Bottom 5:")
    for r in report["bottom_5"]:
        print(f"  - {r['title']} | viewed={r['viewed_rate_pct']}% | avg_dur={r['avg_view_duration_sec']}s | fmt={r['format']}")
    print(f"Best format: {report['best_format']}")
    print(f"Best posting hour (UTC): {report['best_hour']}")
    print("Suggestions:")
    for idx, s in enumerate(report["suggestions"], start=1):
        print(f"  {idx}. {s}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Weekly YouTube & Facebook analytics report.")
    parser.add_argument("--yt-csv", type=str, default=None, help="Path to YouTube Studio CSV export.")
    parser.add_argument("--fb-csv", type=str, default=None, help="Path to Facebook Insights CSV export.")
    args = parser.parse_args()

    result = generate_weekly_report(yt_csv=args.yt_csv, fb_csv=args.fb_csv)
    _print_section("YouTube Shorts", result["youtube"])
    _print_section("Facebook Reels", result["facebook"])


if __name__ == "__main__":
    main()

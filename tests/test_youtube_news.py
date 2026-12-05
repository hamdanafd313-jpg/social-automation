"""Unit tests for channels/youtube_news."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from channels.youtube_news.channel import (
    cluster_stories,
    generate_news_script,
    load_news_sources,
    matches_blocklist,
    rank_clusters,
    run,
)


def test_load_news_sources_has_five_outlets() -> None:
    sources = load_news_sources()
    names = {s["name"] for s in sources}
    assert {"BBC News", "Al Jazeera", "Reuters", "Dawn", "Geo News"}.issubset(names)
    assert all("category" in s and "url" in s for s in sources)


def test_cluster_and_rank_stories() -> None:
    items = [
        {
            "id": "1",
            "source": "BBC News",
            "title": "Global climate summit reaches agreement on clean energy funding",
            "summary": "Delegates agreed on new clean energy targets.",
            "published_ts": 1000.0,
        },
        {
            "id": "2",
            "source": "Al Jazeera",
            "title": "Climate summit reaches agreement on clean energy funding targets",
            "summary": "World delegates backed clean energy targets at the summit.",
            "published_ts": 1100.0,
        },
        {
            "id": "3",
            "source": "Reuters",
            "title": "Semiconductor makers expand factory capacity in Asia",
            "summary": "Chip demand drives new fabrication plants.",
            "published_ts": 1200.0,
        },
    ]
    clusters = cluster_stories(items, similarity_threshold=0.35)
    assert len(clusters) == 2

    ranked = rank_clusters(clusters, max_stories=5)
    # Cluster with 2 outlets ranks ahead of single-outlet story
    assert len(ranked[0]) == 2


def test_blocklist_detection() -> None:
    assert matches_blocklist("Officials report unconfirmed deaths after blast") == "unconfirmed deaths"
    assert matches_blocklist("New open-source AI model released today") is None


def test_generate_news_script_formats_title_and_source() -> None:
    cluster = [
        {
            "id": "a1",
            "source": "BBC News",
            "link": "https://bbc.example/story",
            "title": "Breakthrough battery",
            "summary": "Researchers built a safer battery.",
        }
    ]
    fake_llm = {
        "title": "A" * 85,
        "headline": "Battery Breakthrough",
        "tags": ["Science", "Tech"],
        "scenes": [{"narration": "Scientists unveiled a new battery.", "image_prompt": "glowing battery"}],
    }
    with patch("channels.youtube_news.channel.ask", return_value=fake_llm):
        script = generate_news_script(cluster, "Full article text.")
        assert len(script["title"]) < 70
        assert "Source: BBC News (https://bbc.example/story)" in script["description"]


def test_run_dry_run_and_review_queue(tmp_path: Path, monkeypatch) -> None:
    seen_path = tmp_path / "youtube_news.json"
    review_path = tmp_path / "review_queue.json"
    out_dir = tmp_path / "out"

    monkeypatch.setattr("channels.youtube_news.channel.SEEN_STATE_PATH", seen_path)
    monkeypatch.setattr("channels.youtube_news.channel.REVIEW_QUEUE_PATH", review_path)
    monkeypatch.setattr("channels.youtube_news.channel.OUTPUT_DIR", out_dir)

    fake_items = [
        {
            "id": "bad1",
            "source": "BBC News",
            "category": "world",
            "title": "Report mentions graphic violence in region",
            "link": "https://bbc.example/bad",
            "summary": "Details of graphic violence.",
            "published_ts": 2000.0,
        },
        {
            "id": "good1",
            "source": "Reuters",
            "category": "world",
            "title": "Central banks test digital settlement network",
            "link": "https://reuters.example/good",
            "summary": "Banks tested cross-border settlement.",
            "published_ts": 1900.0,
        },
    ]

    fake_script = {
        "title": "Digital Settlement Test",
        "headline": "Bank Tech Update",
        "description": "Digital Settlement Test\n\nSource: Reuters (https://reuters.example/good)",
        "tags": ["Finance", "Tech"],
        "scenes": [{"narration": "Central banks tested a new network.", "image_prompt": "digital network"}],
    }

    with (
        patch("channels.youtube_news.channel.load_channel_config", return_value={"enabled": True, "daily_limit": 5}),
        patch("channels.youtube_news.channel.load_news_sources", return_value=[{"name": "Reuters", "url": "https://x"}]),
        patch("channels.youtube_news.channel.poll_feeds", return_value=fake_items),
        patch("channels.youtube_news.channel.fetch_article_text", return_value="Article body."),
        patch("channels.youtube_news.channel.generate_news_script", return_value=fake_script),
        patch("channels.youtube_news.channel.synthesize", return_value=(tmp_path / "a.mp3", [])),
        patch("channels.youtube_news.channel.generate_image", return_value=tmp_path / "i.png"),
        patch("channels.youtube_news.channel.build_video", return_value=out_dir / "video.mp4"),
    ):
        results = run(dry_run=True)

    assert len(results) == 1
    assert results[0]["title"] == "Digital Settlement Test"
    assert results[0]["video_path"].endswith("video.mp4")
    assert review_path.exists()

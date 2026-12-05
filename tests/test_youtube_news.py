"""Unit tests for channels/youtube_news and its 2-source verification gate."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from channels.youtube_news.channel import (
    SCRIPT_FORMATS,
    VISUAL_LAYOUTS,
    check_for_story_update,
    choose_next_format,
    choose_next_layout,
    cluster_stories,
    generate_news_script,
    load_news_sources,
    matches_blocklist,
    rank_clusters,
    resolve_conflicting_numbers,
    run,
    verify_cluster,
)


def test_load_news_sources_has_established_outlets() -> None:
    sources = load_news_sources()
    names = {s["name"] for s in sources}
    expected = {
        "Reuters",
        "AP News",
        "BBC News",
        "Al Jazeera English",
        "DW",
        "France 24",
        "CNN",
        "NPR",
        "The Guardian",
        "Dawn",
        "Geo News",
    }
    assert expected.issubset(names)
    assert all("trust_level" in s and "url" in s for s in sources)


def test_verification_gate_single_vs_two_source() -> None:
    single = [{"id": "1", "source": "BBC News", "title": "Trade deal signed", "summary": "Two nations signed."}]
    ok_single, reason_single = verify_cluster(single)
    assert ok_single is False
    assert reason_single == "single_source"

    two = [
        {"id": "1", "source": "BBC News", "title": "Trade deal signed", "summary": "Two nations signed."},
        {"id": "2", "source": "Reuters", "title": "Trade deal signed", "summary": "Officials confirmed."},
    ]
    ok_two, reason_two = verify_cluster(two)
    assert ok_two is True
    assert reason_two == "verified"


def test_conflicting_numbers_uses_lowest() -> None:
    texts = [
        "Officials said 14 people killed in the storm.",
        "Local authorities reported 9 killed and others missing.",
    ]
    assert resolve_conflicting_numbers(texts) == 9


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
            "source": "Al Jazeera English",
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
    clusters = cluster_stories(items, similarity_threshold=0.30)
    assert len(clusters) == 2

    ranked = rank_clusters(clusters, max_stories=5, trending_terms={"climate", "summit"})
    assert len(ranked[0]) == 2


def test_blocklist_detection() -> None:
    assert matches_blocklist("Officials report unconfirmed deaths after blast") == "unconfirmed deaths"
    assert matches_blocklist("Report mentions child victims in the flood") == "child victims"
    assert matches_blocklist("New open-source AI model released today") is None


def test_generate_news_script_formats_title_source_and_disclosures() -> None:
    cluster = [
        {
            "id": "a1",
            "source": "BBC News",
            "link": "https://bbc.example/story",
            "title": "Breakthrough battery",
            "summary": "Researchers built a safer battery.",
        },
        {
            "id": "a2",
            "source": "Reuters",
            "link": "https://reuters.example/story",
            "title": "Safer battery unveiled",
            "summary": "Scientists tested a new battery.",
        },
    ]
    fake_llm = {
        "title": "A" * 85,
        "headline": "Battery Breakthrough",
        "tags": ["Science", "UK", "USA"],
        "scenes": [{"narration": "Scientists unveiled a new battery.", "image_prompt": "flat battery diagram"}],
    }
    with patch("channels.youtube_news.channel.ask", return_value=fake_llm):
        script = generate_news_script(cluster, ["Full article text 1.", "Full article text 2."])
        assert len(script["title"]) < 70
        assert "BBC News (https://bbc.example/story)" in script["description"]
        assert "Summary written by AI." in script["description"]
        assert "We update if facts change." in script["description"]
        assert "Altered or synthetic content" in script["description"]
        assert script["playlist"]
        assert script["pinned_comment"]


def test_format_and_layout_rotation_never_repeats() -> None:
    fmt1 = choose_next_format(None)
    fmt2 = choose_next_format(fmt1)
    assert fmt1 != fmt2
    assert fmt1 in SCRIPT_FORMATS and fmt2 in SCRIPT_FORMATS

    # Even with strong performance weights, never repeat the last format
    scores = {fmt1: 99.0, fmt2: 50.0}
    fmt3 = choose_next_format(fmt1, format_scores=scores)
    assert fmt3 != fmt1
    assert fmt3 == fmt2

    lay1 = choose_next_layout(None)
    lay2 = choose_next_layout(lay1)
    assert lay1 != lay2
    assert lay1 in VISUAL_LAYOUTS


def test_load_news_sources_filters_by_category() -> None:
    sec_only = load_news_sources(allowed_categories=["world_security"])
    assert len(sec_only) >= 3
    assert all(s["category"] == "world_security" for s in sec_only)


def test_story_update_detection() -> None:
    published = [{"title": "Central banks test digital settlement network"}]
    cluster = [{"title": "Central banks expand digital settlement network trial", "source": "Reuters"}]
    assert check_for_story_update(cluster, published) is not None


def test_run_dry_run_verification_and_review_queue(tmp_path: Path, monkeypatch) -> None:
    seen_path = tmp_path / "youtube_news.json"
    pub_path = tmp_path / "youtube_news_published.json"
    review_path = tmp_path / "review_queue.json"
    out_dir = tmp_path / "out"

    monkeypatch.setattr("channels.youtube_news.channel.SEEN_STATE_PATH", seen_path)
    monkeypatch.setattr("channels.youtube_news.channel.PUBLISHED_STATE_PATH", pub_path)
    monkeypatch.setattr("channels.youtube_news.channel.REVIEW_QUEUE_PATH", review_path)
    monkeypatch.setattr("channels.youtube_news.channel.OUTPUT_DIR", out_dir)

    fake_items = [
        # 2-source graphic content -> goes to review_queue
        {
            "id": "bad1",
            "source": "BBC News",
            "category": "international",
            "title": "Report mentions graphic violence in region",
            "link": "https://bbc.example/bad",
            "summary": "Details of graphic violence.",
            "published_ts": 2000.0,
        },
        {
            "id": "bad2",
            "source": "Reuters",
            "category": "international",
            "title": "Graphic violence reported in region today",
            "link": "https://reuters.example/bad",
            "summary": "More details of graphic violence.",
            "published_ts": 2001.0,
        },
        # Single-source story -> rejected
        {
            "id": "single1",
            "source": "CNN",
            "category": "international",
            "title": "Exclusive rumour about tech merger",
            "link": "https://cnn.example/single",
            "summary": "Unconfirmed single outlet story.",
            "published_ts": 1950.0,
        },
        # 2-source verified story -> passes
        {
            "id": "good1",
            "source": "Reuters",
            "category": "international",
            "title": "Central banks test digital settlement network",
            "link": "https://reuters.example/good",
            "summary": "Banks tested cross-border settlement.",
            "published_ts": 1900.0,
        },
        {
            "id": "good2",
            "source": "AP News",
            "category": "international",
            "title": "Central banks test digital settlement network globally",
            "link": "https://ap.example/good",
            "summary": "Cross-border settlement network tested by central banks.",
            "published_ts": 1905.0,
        },
    ]

    fake_script = {
        "title": "Digital Settlement Test",
        "headline": "Bank Tech Update",
        "description": "Digital Settlement Test\n\nSource: Reuters (https://reuters.example/good). Summary written by AI.\nWe update if facts change.\nAltered or synthetic content: AI-generated voiceover and flat illustrative visuals.",
        "tags": ["Finance", "USA", "Europe"],
        "scenes": [{"narration": "Central banks tested a new network.", "image_prompt": "flat map"}],
        "sources": fake_items[3:],
    }

    with (
        patch("channels.youtube_news.channel.load_channel_config", return_value={"enabled": True, "daily_limit": 5, "max_posts_per_day": 12}),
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
    assert review_path.exists()

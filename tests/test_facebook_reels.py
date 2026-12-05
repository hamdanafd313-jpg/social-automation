"""Unit tests for channels/facebook_reels."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from channels.facebook_reels.channel import (
    META_AI_DISCLOSURE,
    REEL_FORMATS,
    choose_next_format,
    generate_reel_script,
    is_topic_on_cooldown,
    load_new_topics,
    run,
    topic_id,
)


def test_14_day_topic_cooldown() -> None:
    now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    recent = (now - timedelta(days=5)).isoformat()
    old = (now - timedelta(days=20)).isoformat()
    history = {"t_recent": recent, "t_old": old}

    assert is_topic_on_cooldown("t_recent", history, cooldown_days=14, now=now) is True
    assert is_topic_on_cooldown("t_old", history, cooldown_days=14, now=now) is False


def test_facebook_format_rotation() -> None:
    f1 = choose_next_format(None)
    f2 = choose_next_format(f1)
    assert f1 != f2
    assert f1 in REEL_FORMATS


def test_load_new_topics_skips_comments_and_seen(tmp_path: Path) -> None:
    topics_file = tmp_path / "topics.txt"
    topics_file.write_text(
        "# comment\n\n5 habits of successful people\nWhy mornings matter\n",
        encoding="utf-8",
    )
    seen = {topic_id("5 habits of successful people")}
    topics = load_new_topics(topics_file, seen_ids=seen)
    assert topics == ["Why mornings matter"]


def test_generate_reel_script() -> None:
    fake_llm = {
        "title": "5 Habits of Successful People",
        "headline": "5 Daily Habits",
        "caption": "Which habit do you practice daily? What would you add? #Habits #Success #Mindset",
        "scenes": [
            {"narration": "Stop scrolling—your morning sets your whole day.", "image_prompt": "sunrise desk"},
            {"narration": "Follow for one daily habit tip!", "image_prompt": "glowing notebook"},
        ],
    }
    with patch("channels.facebook_reels.channel.ask", return_value=fake_llm):
        script = generate_reel_script("5 habits of successful people")
        assert script["title"] == "5 Habits of Successful People"
        assert "?" in script["caption"]
        assert script["caption"].count("#") == 3
        assert META_AI_DISCLOSURE in script["caption"]


def test_facebook_reels_run_dry_run(tmp_path: Path, monkeypatch) -> None:
    topics_file = tmp_path / "facebook_topics.txt"
    topics_file.write_text("Deep focus tips\n", encoding="utf-8")
    state_file = tmp_path / "facebook_reels.json"
    out_dir = tmp_path / "out"

    monkeypatch.setattr("channels.facebook_reels.channel.TOPICS_PATH", topics_file)
    monkeypatch.setattr("channels.facebook_reels.channel.STATE_PATH", state_file)
    monkeypatch.setattr("channels.facebook_reels.channel.OUTPUT_DIR", out_dir)

    fake_script = {
        "title": "Deep Focus Tips",
        "headline": "Deep Focus",
        "caption": "What distracts you most? Ready to try this today? #Focus #Productivity #Reels",
        "scenes": [
            {"narration": "Your attention is your superpower.", "image_prompt": "minimalist workspace"},
        ],
    }

    with (
        patch("channels.facebook_reels.channel.load_channel_config", return_value={"enabled": True, "daily_limit": 2}),
        patch("channels.facebook_reels.channel.generate_reel_script", return_value=fake_script),
        patch("channels.facebook_reels.channel.synthesize", return_value=(tmp_path / "a.mp3", [])),
        patch("channels.facebook_reels.channel.generate_image", return_value=tmp_path / "i.png"),
        patch("channels.facebook_reels.channel.build_video", return_value=out_dir / "reel.mp4"),
    ):
        results = run(dry_run=True)

    assert len(results) == 1
    assert results[0]["title"] == "Deep Focus Tips"
    assert results[0]["video_path"].endswith("reel.mp4")
    # Running again skips already-processed topic
    assert run(dry_run=True) == []

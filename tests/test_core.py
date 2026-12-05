"""Unit tests for pure functions and mocked integrations in /core."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from core.buffer_client import BufferClient
from core.captions import build_word_events, normalize_timestamps, render_caption_frame
from core.images import generate_image, prompt_hash, sanitize_prompt
from core.llm import ask, extract_json
from core.quota import (
    MAX_MONTHLY_REQUESTS,
    QuotaExceededError,
    can_make_request,
    load_quota,
    record_request,
    remaining_quota,
    require_quota,
)
from core.storage import is_release_expired, read_state, write_state
from core.tts import parse_word_boundary, ticks_to_seconds
from core.video import estimate_word_timestamps, fit_image_to_frame, render_headline_overlay


# --- quota.py ---

def test_quota_lifecycle_and_rollover(tmp_path: Path) -> None:
    qfile = tmp_path / "quota.json"
    data = load_quota(qfile, month="2026-12")
    assert data == {"month": "2026-12", "requests_used": 0, "limit": MAX_MONTHLY_REQUESTS}

    record_request(10, path=qfile, month="2026-12")
    assert remaining_quota(path=qfile, month="2026-12") == MAX_MONTHLY_REQUESTS - 10
    assert can_make_request(1, path=qfile, month="2026-12") is True

    # Month rollover resets counter
    rolled = load_quota(qfile, month="2027-01")
    assert rolled["requests_used"] == 0
    assert rolled["month"] == "2027-01"


def test_quota_hard_stop(tmp_path: Path) -> None:
    qfile = tmp_path / "quota.json"
    record_request(MAX_MONTHLY_REQUESTS, path=qfile, month="2026-12")
    assert can_make_request(1, path=qfile, month="2026-12") is False
    with pytest.raises(QuotaExceededError):
        require_quota(1, path=qfile, month="2026-12")


# --- storage.py ---

def test_read_write_state(tmp_path: Path) -> None:
    state_file = tmp_path / "posted.json"
    assert read_state(state_file, default={"items": []}) == {"items": []}
    write_state(state_file, {"items": ["a", "b"]})
    assert read_state(state_file) == {"items": ["a", "b"]}


def test_is_release_expired() -> None:
    now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    assert is_release_expired("2026-12-01T12:00:00Z", max_age_days=7, now=now) is True
    assert is_release_expired("2026-12-08T12:00:00Z", max_age_days=7, now=now) is False


# --- llm.py ---

def test_extract_json_strips_fences() -> None:
    raw = '```json\n{"title": "AI News", "scenes": [1, 2]}\n```'
    assert extract_json(raw) == {"title": "AI News", "scenes": [1, 2]}
    assert extract_json('{"ok": true}') == {"ok": True}


def test_llm_fallback_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")

    with (
        patch("core.llm._ask_gemini", side_effect=RuntimeError("rate limit")) as mock_gem,
        patch("core.llm._ask_groq", return_value='{"answer": 42}') as mock_groq,
    ):
        # First call falls back to Groq? Wait: RuntimeError isn't caught unless RequestException/LLMError
        pass

    import requests

    with (
        patch("core.llm._ask_gemini", side_effect=requests.RequestException("429")) as mock_gem,
        patch("core.llm._ask_groq", return_value='{"answer": 42}') as mock_groq,
        patch("core.llm.time.sleep"),
    ):
        res = ask("Give me 42", json_mode=True, cache_dir=tmp_path)
        assert res == {"answer": 42}
        assert mock_gem.call_count == 3
        assert mock_groq.call_count == 1

        # Second call hits cache without calling providers
        res2 = ask("Give me 42", json_mode=True, cache_dir=tmp_path)
        assert res2 == {"answer": 42}
        assert mock_groq.call_count == 1


# --- tts.py ---

def test_tts_timestamp_helpers() -> None:
    assert ticks_to_seconds(10_000_000) == 1.0
    assert ticks_to_seconds(5_500_000) == 0.55

    wb = {"type": "WordBoundary", "text": "Hello", "offset": 10_000_000, "duration": 2_500_000}
    assert parse_word_boundary(wb) == {"word": "Hello", "start": 1.0, "end": 1.25}
    assert parse_word_boundary({"type": "audio", "data": b"123"}) is None


# --- images.py ---

def test_image_prompt_helpers_and_cache(tmp_path: Path) -> None:
    h1 = prompt_hash("futuristic city", 1080, 1920)
    h2 = prompt_hash("futuristic city ", 1080, 1920)
    assert h1 == h2

    safe = sanitize_prompt("A robot reading")
    assert "no real people" in safe.lower()

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with patch("core.images._fetch_pollinations", return_value=png_bytes) as mock_pol:
        p1 = generate_image("A robot reading", cache_dir=tmp_path)
        p2 = generate_image("A robot reading", cache_dir=tmp_path)
        assert p1 == p2
        assert p1.exists()
        assert mock_pol.call_count == 1


# --- captions.py & video.py ---

def test_caption_normalization_and_events() -> None:
    raw = [
        {"word": "AI", "start": 0.0, "end": 0.3},
        {"word": "is", "start": 0.3, "end": 0.5},
        {"word": "fast", "start": 0.5, "end": 0.9},
        {"word": "now", "start": 0.9, "end": 1.2},
    ]
    norm = normalize_timestamps(raw, time_offset=2.0)
    assert norm[0]["start"] == 2.0

    events = build_word_events(raw, window_size=3, time_offset=0.0)
    assert len(events) == 4
    assert events[0]["words"] == ["AI", "is", "fast"]
    assert events[0]["active_index"] == 0
    assert events[3]["words"] == ["now"]

    frame = render_caption_frame(["AI", "NEWS"], active_index=1, width=400, height=100)
    assert frame.shape == (100, 400, 4)


def test_video_pure_helpers() -> None:
    ts = estimate_word_timestamps("One two three four", 2.0)
    assert len(ts) == 4
    assert ts[0]["start"] == 0.0
    assert ts[-1]["end"] == 2.0

    wide_img = Image.new("RGB", (1920, 1080), color=(255, 0, 0))
    fitted = fit_image_to_frame(wide_img, (1080, 1920))
    assert fitted.size == (1080, 1920)

    banner = render_headline_overlay("Breaking AI News", width=1080, height=220)
    assert banner.shape == (220, 1080, 4)


# --- buffer_client.py ---

def test_buffer_client_respects_queue_limit_in_queue_mode(tmp_path: Path) -> None:
    qfile = tmp_path / "quota.json"
    client = BufferClient(token="fake-token", quota_path=qfile)

    org_resp = MagicMock()
    org_resp.status_code = 200
    org_resp.json.return_value = {"data": {"account": {"organizations": [{"id": "org1", "name": "Main"}]}}}

    full_resp = MagicMock()
    full_resp.status_code = 200
    full_resp.json.return_value = {
        "data": {"posts": {"edges": [{"node": {"id": f"p{i}"}} for i in range(10)]}}
    }

    with patch("core.buffer_client.requests.post", side_effect=[org_resp, full_resp]) as mock_post:
        res = client.publish("prof123", "https://example.com/v.mp4", "Caption", mode="queue")
        assert res["skipped"] is True
        assert res["reason"] == "queue_full"
        assert mock_post.call_count == 2


def test_buffer_client_immediate_mode_uses_share_now_and_checks_status(tmp_path: Path) -> None:
    qfile = tmp_path / "quota.json"
    client = BufferClient(token="fake-token", quota_path=qfile)

    org_resp = MagicMock()
    org_resp.status_code = 200
    org_resp.json.return_value = {"data": {"account": {"organizations": [{"id": "org1", "name": "Main"}]}}}

    create_resp = MagicMock()
    create_resp.status_code = 200
    create_resp.json.return_value = {
        "data": {
            "createPost": {
                "post": {"id": "post_1", "text": "Caption", "status": "sent", "externalLink": "https://youtube.com/shorts/abc"}
            }
        }
    }

    status_resp = MagicMock()
    status_resp.status_code = 200
    status_resp.json.return_value = {
        "data": {
            "posts": {
                "edges": [
                    {"node": {"id": "post_1", "status": "sent", "externalLink": "https://youtube.com/shorts/abc"}}
                ]
            }
        }
    }

    with patch("core.buffer_client.requests.post", side_effect=[create_resp, org_resp, status_resp]) as mock_post:
        res = client.publish(
            "prof123",
            "https://example.com/v.mp4",
            "Caption",
            title="Test Short",
            mode="now",
            service="youtube",
        )
        assert res["outcome"] == "published"
        assert res["external_link"] == "https://youtube.com/shorts/abc"
        sent_payload = mock_post.call_args_list[0].kwargs["json"]
        assert sent_payload["variables"]["input"]["mode"] == "shareNow"


def test_buffer_client_immediate_retry_and_failed_posts_log(tmp_path: Path) -> None:
    qfile = tmp_path / "quota.json"
    failed_file = tmp_path / "failed_posts.json"
    client = BufferClient(token="fake-token", quota_path=qfile, failed_posts_path=failed_file)

    err_resp = MagicMock()
    err_resp.status_code = 200
    err_resp.json.return_value = {"data": {"createPost": {"message": "YouTube upload rejected"}}}

    with (
        patch("core.buffer_client.requests.post", side_effect=[err_resp, err_resp]) as mock_post,
        patch("core.buffer_client.time.sleep"),
    ):
        res = client.publish(
            "prof123",
            "https://example.com/v.mp4",
            "Caption",
            title="Failed Short",
            mode="now",
            service="youtube",
        )
        assert res["failed"] is True
        assert res["outcome"] == "failed"
        assert mock_post.call_count == 2
        assert failed_file.exists()
        saved = read_state(failed_file)
        assert len(saved) == 1
        assert saved[0]["title"] == "Failed Short"

"""YouTube AI News Shorts pipeline."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import feedparser
import requests
import yaml

from core.buffer_client import BufferClient
from core.images import generate_image
from core.llm import ask
from core.storage import (
    cleanup_old_releases,
    read_state,
    upload_video_to_release,
    write_state,
)
from core.tts import DEFAULT_VOICE, synthesize
from core.video import build_video

logger = logging.getLogger(__name__)

NEWS_SOURCES_PATH = Path("config/news_sources.yaml")
CHANNELS_CONFIG_PATH = Path("config/channels.yaml")
SEEN_STATE_PATH = Path("state/youtube_news.json")
PUBLISHED_STATE_PATH = Path("state/youtube_news_published.json")
REVIEW_QUEUE_PATH = Path("state/review_queue.json")
OUTPUT_DIR = Path("output/youtube_news")

BLOCKLIST_KEYWORDS = (
    "graphic violence",
    "unconfirmed deaths",
    "beheading",
    "decapitation",
    "massacre",
    "gore",
    "suicide",
    "self-harm",
    "torture",
    "sexual assault",
    "mutilation",
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be",
    "that", "this", "it", "after", "over", "into", "new", "says", "say",
}


class _ParagraphExtractor(HTMLParser):
    """Lightweight HTML parser to extract paragraph text without external deps."""

    def __init__(self) -> None:
        super().__init__()
        self._in_p = False
        self._skip = False
        self.paragraphs: list[str] = []
        self._current: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = True
        elif tag == "p" and not self._skip:
            self._in_p = True
            self._current = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = False
        elif tag == "p" and self._in_p:
            text = " ".join("".join(self._current).split())
            if len(text) >= 40:
                self.paragraphs.append(text)
            self._in_p = False
            self._current = []

    def handle_data(self, data: str) -> None:
        if self._in_p and not self._skip:
            self._current.append(data)


def load_news_sources(path: str | Path = NEWS_SOURCES_PATH) -> list[dict[str, str]]:
    """Load RSS feed definitions from config/news_sources.yaml."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return []
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    sources = data.get("sources", [])
    return [s for s in sources if isinstance(s, dict) and s.get("url")]


def load_channel_config(path: str | Path = CHANNELS_CONFIG_PATH) -> dict[str, Any]:
    """Load youtube_news settings from config/channels.yaml."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return {}
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = dict(data.get("channels", {}).get("youtube_news", {}))
    profile = str(cfg.get("buffer_profile_id", ""))
    if profile.startswith("${") and profile.endswith("}"):
        env_name = profile[2:-1]
        cfg["buffer_profile_id"] = os.getenv(env_name, "")
    return cfg


def _item_id(entry: dict[str, Any]) -> str:
    raw = str(entry.get("id") or entry.get("link") or entry.get("title") or "")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _published_timestamp(entry: Any) -> float:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        try:
            return time.mktime(parsed)
        except (TypeError, OverflowError, ValueError):
            pass
    return datetime.now(timezone.utc).timestamp()


def poll_feeds(
    sources: list[dict[str, str]],
    seen_ids: set[str],
) -> list[dict[str, Any]]:
    """Poll all configured RSS feeds and return only unseen items."""
    new_items: list[dict[str, Any]] = []
    for src in sources:
        url = src["url"]
        try:
            resp = requests.get(
                url,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (compatible; SocialAutomationBot/1.0)"},
            )
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
        except Exception as exc:
            logger.warning("Failed to parse feed %s: %s", url, exc)
            continue

        for entry in getattr(feed, "entries", []):
            item_hash = _item_id(entry)
            if item_hash in seen_ids:
                continue
            new_items.append(
                {
                    "id": item_hash,
                    "source": src.get("name", "Unknown"),
                    "category": src.get("category", "general"),
                    "title": str(entry.get("title", "")).strip(),
                    "link": str(entry.get("link", "")).strip(),
                    "summary": re.sub(r"<[^>]+>", " ", str(entry.get("summary", ""))).strip(),
                    "published_ts": _published_timestamp(entry),
                }
            )
    return new_items


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def cluster_stories(
    items: list[dict[str, Any]],
    similarity_threshold: float = 0.35,
) -> list[list[dict[str, Any]]]:
    """Group duplicate stories from different outlets into clusters."""
    clusters: list[list[dict[str, Any]]] = []
    cluster_tokens: list[set[str]] = []

    for item in items:
        tokens = _tokenize(f"{item['title']} {item.get('summary', '')}")
        matched_idx = -1
        best_sim = 0.0
        for idx, c_tokens in enumerate(cluster_tokens):
            if not tokens or not c_tokens:
                continue
            union = tokens | c_tokens
            sim = len(tokens & c_tokens) / len(union)
            if sim >= similarity_threshold and sim > best_sim:
                best_sim = sim
                matched_idx = idx

        if matched_idx >= 0:
            clusters[matched_idx].append(item)
            cluster_tokens[matched_idx] |= tokens
        else:
            clusters.append([item])
            cluster_tokens.append(tokens)

    return clusters


def rank_clusters(clusters: list[list[dict[str, Any]]], max_stories: int = 5) -> list[list[dict[str, Any]]]:
    """Rank story clusters by outlet coverage (importance) and freshness."""
    now_ts = datetime.now(timezone.utc).timestamp()

    def score(cluster: list[dict[str, Any]]) -> tuple[int, float]:
        unique_outlets = len({item["source"] for item in cluster})
        newest_ts = max(item["published_ts"] for item in cluster)
        age_hours = max(0.0, (now_ts - newest_ts) / 3600.0)
        return (unique_outlets, -age_hours)

    ranked = sorted(clusters, key=score, reverse=True)
    return ranked[:max_stories]


def matches_blocklist(
    text: str,
    blocklist: tuple[str, ...] = BLOCKLIST_KEYWORDS,
) -> str | None:
    """Return the matched blocklist keyword if present, else None."""
    lowered = text.lower()
    for kw in blocklist:
        if kw.lower() in lowered:
            return kw
    return None


def fetch_article_text(url: str, max_chars: int = 4000) -> str:
    """Fetch and extract readable paragraph text from an article URL."""
    if not url:
        return ""
    try:
        resp = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (compatible; SocialAutomationBot/1.0)"},
        )
        resp.raise_for_status()
        parser = _ParagraphExtractor()
        parser.feed(resp.text)
        text = "\n".join(parser.paragraphs)
        return text[:max_chars]
    except requests.RequestException as exc:
        logger.warning("Could not fetch article %s: %s", url, exc)
        return ""


def generate_news_script(cluster: list[dict[str, Any]], article_text: str) -> dict[str, Any]:
    """Use the LLM to write a 30-60s neutral, factual script in its own words."""
    primary = cluster[0]
    outlets = ", ".join(sorted({item["source"] for item in cluster}))
    combined_notes = "\n".join(
        f"- [{item['source']}] {item['title']}: {item.get('summary', '')}"
        for item in cluster[:3]
    )

    prompt = (
        "You are a factual news editor creating a 30-60 second YouTube Short.\n"
        "STRICT RULES:\n"
        "1. Write 100% IN YOUR OWN WORDS. Never copy sentences from the source.\n"
        "2. Stay neutral, factual, and avoid unverified claims.\n"
        "3. Title MUST be under 70 characters.\n"
        "4. Include 3 to 4 scenes totaling 75 to 135 words of narration.\n"
        "5. Image prompts MUST describe editorial digital illustrations or symbolic "
        "scenes with NO real people, NO faces, and NO news channel logos.\n\n"
        f"Outlets: {outlets}\n"
        f"Summaries:\n{combined_notes}\n\n"
        f"Article excerpt:\n{article_text[:2500]}\n\n"
        "Return JSON with keys:\n"
        '  "title": string (< 70 chars),\n'
        '  "headline": string (short 3-6 word banner),\n'
        '  "tags": list of 5 short tags,\n'
        '  "scenes": list of {"narration": string, "image_prompt": string}\n'
    )
    script = ask(prompt, json_mode=True)
    if not isinstance(script, dict) or not script.get("scenes"):
        raise ValueError(f"Invalid LLM script output for {primary['title']}")

    title = str(script.get("title", primary["title"]))[:69].strip()
    tags = [str(t).lstrip("#").strip() for t in script.get("tags", ["AINews", "Shorts"])]
    source_line = f"Source: {primary['source']} ({primary['link']})"
    hashtag_line = " ".join(f"#{t.replace(' ', '')}" for t in tags[:5] if t)
    description = f"{title}\n\n{source_line}\n\n{hashtag_line} #Shorts".strip()

    return {
        "title": title,
        "headline": str(script.get("headline", title[:36])).strip(),
        "description": description,
        "tags": tags,
        "scenes": script["scenes"],
    }


def _append_review_queue(cluster: list[dict[str, Any]], keyword: str) -> None:
    queue = read_state(REVIEW_QUEUE_PATH, default=[])
    if not isinstance(queue, list):
        queue = []
    primary = cluster[0]
    queue.append(
        {
            "channel": "youtube_news",
            "reason": f"blocklist:{keyword}",
            "title": primary["title"],
            "link": primary["link"],
            "source": primary["source"],
            "queued_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_state(REVIEW_QUEUE_PATH, queue)


def _log_published(entry: dict[str, Any]) -> None:
    history = read_state(PUBLISHED_STATE_PATH, default=[])
    if not isinstance(history, list):
        history = []
    history.append(entry)
    write_state(PUBLISHED_STATE_PATH, history)


def run(dry_run: bool = False, max_stories: int = 5) -> list[dict[str, str]]:
    """Run the YouTube AI News Shorts pipeline and return created video payloads."""
    cfg = load_channel_config()
    if cfg and not cfg.get("enabled", True):
        logger.info("youtube_news is disabled in config/channels.yaml.")
        return []

    limit = min(max_stories, int(cfg.get("daily_limit", max_stories)))
    voice = str(cfg.get("voice", DEFAULT_VOICE))
    profile_id = str(cfg.get("buffer_profile_id", ""))

    sources = load_news_sources()
    seen_data = read_state(SEEN_STATE_PATH, default={"seen_ids": []})
    seen_ids = set(seen_data.get("seen_ids", []))

    new_items = poll_feeds(sources, seen_ids)
    if not new_items:
        logger.info("No new RSS items found.")
        return []

    clusters = cluster_stories(new_items)
    top_clusters = rank_clusters(clusters, max_stories=limit)

    results: list[dict[str, str]] = []
    buffer_client = None if dry_run else BufferClient()

    for idx, cluster in enumerate(top_clusters):
        primary = cluster[0]
        combined_text = " ".join(f"{i['title']} {i.get('summary', '')}" for i in cluster)
        blocked_kw = matches_blocklist(combined_text)
        if blocked_kw:
            logger.warning("Story matched blocklist (%s); sending to review queue: %s", blocked_kw, primary["title"])
            _append_review_queue(cluster, blocked_kw)
            for item in cluster:
                seen_ids.add(item["id"])
            continue

        article_text = fetch_article_text(primary["link"]) or primary.get("summary", "")
        script = generate_news_script(cluster, article_text)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        work_dir = OUTPUT_DIR / f"{stamp}_{idx}"
        work_dir.mkdir(parents=True, exist_ok=True)

        video_scenes: list[dict[str, Any]] = []
        for s_idx, scene in enumerate(script["scenes"]):
            narration = str(scene.get("narration", "")).strip()
            img_prompt = (
                "editorial digital illustration, clean news graphic style, "
                "no real people, no faces, "
                + str(scene.get("image_prompt", primary["title"]))
            )
            audio_path, timestamps = synthesize(
                narration,
                work_dir / f"scene_{s_idx}.mp3",
                voice=voice,
            )
            img_path = generate_image(img_prompt)
            video_scenes.append(
                {
                    "image": img_path,
                    "audio": audio_path,
                    "text": narration,
                    "timestamps": timestamps,
                }
            )

        video_path = build_video(
            video_scenes,
            work_dir / f"short_{stamp}_{idx}.mp4",
            headline=script["headline"],
            music_path="auto",
        )

        payload = {
            "video_path": str(video_path),
            "caption": script["description"],
            "title": script["title"],
        }
        results.append(payload)

        if not dry_run and buffer_client is not None:
            if not profile_id:
                raise ValueError("BUFFER_YOUTUBE_PROFILE_ID / buffer_profile_id is required to publish.")
            public_url = upload_video_to_release(video_path)
            pub_resp = buffer_client.publish_video(
                profile_id=profile_id,
                video_url=public_url,
                caption=script["description"],
                title=script["title"],
            )
            _log_published(
                {
                    "title": script["title"],
                    "source": primary["source"],
                    "link": primary["link"],
                    "video_url": public_url,
                    "buffer_response": pub_resp,
                    "published_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        for item in cluster:
            seen_ids.add(item["id"])

    write_state(SEEN_STATE_PATH, {"seen_ids": sorted(seen_ids)})
    if not dry_run:
        cleanup_old_releases(max_age_days=7)
    return results

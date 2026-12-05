"""YouTube International & Pakistan News Shorts pipeline with 2-source verification gate."""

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
    "child victims",
    "child victim",
    "children killed",
    "children injured",
    "minor killed",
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

OPINION_OR_RUMOUR_PATTERNS = (
    r"\bopinion\b",
    r"\beditorial\b",
    r"\bcommentary\b",
    r"\bsatire\b",
    r"\bparody\b",
    r"\brumou?r\b",
    r"\bop-ed\b",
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
                    "category": src.get("category", "international"),
                    "trust_level": src.get("trust_level", "high"),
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
    similarity_threshold: float = 0.30,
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


def is_opinion_or_rumour(text: str) -> bool:
    """Return True if the text looks like opinion, editorial, satire, or rumour."""
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in OPINION_OR_RUMOUR_PATTERNS)


def resolve_conflicting_numbers(texts: list[str]) -> int | None:
    """Extract casualty/incident counts across sources and return the lowest if they differ."""
    counts: list[int] = []
    pattern = re.compile(r"\b(\d{1,5})\s+(?:people\s+)?(?:killed|dead|deaths|injured|wounded)\b", re.I)
    for t in texts:
        for match in pattern.findall(t):
            try:
                counts.append(int(match))
            except ValueError:
                continue
    if len(set(counts)) > 1:
        return min(counts)
    return None


def verify_cluster(cluster: list[dict[str, Any]]) -> tuple[bool, str]:
    """Enforce the 2-source verification gate, rumour filter, and blocklist check."""
    unique_outlets = {item["source"] for item in cluster}
    if len(unique_outlets) < 2:
        return False, "single_source"

    combined_text = " ".join(f"{i['title']} {i.get('summary', '')}" for i in cluster)
    blocked_kw = matches_blocklist(combined_text)
    if blocked_kw:
        return False, f"blocklist:{blocked_kw}"

    if is_opinion_or_rumour(combined_text):
        return False, "opinion_or_rumour"

    return True, "verified"


def check_for_story_update(
    cluster: list[dict[str, Any]],
    published_history: list[dict[str, Any]],
    similarity_threshold: float = 0.45,
) -> dict[str, Any] | None:
    """Detect if a cluster is an update to an already-published story."""
    cluster_tokens = _tokenize(" ".join(i["title"] for i in cluster))
    if not cluster_tokens:
        return None

    for prev in published_history:
        prev_tokens = _tokenize(str(prev.get("title", "")))
        if not prev_tokens:
            continue
        sim = len(cluster_tokens & prev_tokens) / len(cluster_tokens | prev_tokens)
        if sim >= similarity_threshold:
            return prev
    return None


def count_posts_today(published_history: list[dict[str, Any]], now: datetime | None = None) -> int:
    """Count how many videos were published today (UTC)."""
    today = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    return sum(
        1
        for entry in published_history
        if str(entry.get("published_at", "")).startswith(today)
    )


def fetch_article_text(url: str, max_chars: int = 3500) -> str:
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


def generate_news_script(
    cluster: list[dict[str, Any]],
    article_texts: list[str],
) -> dict[str, Any]:
    """Use the LLM to write a 30-45s neutral script from facts verified in 2+ sources."""
    unique_sources: list[dict[str, Any]] = []
    seen_outlets: set[str] = set()
    for item in cluster:
        if item["source"] not in seen_outlets:
            seen_outlets.add(item["source"])
            unique_sources.append(item)

    source_texts = [f"{i['title']} {i.get('summary', '')}" for i in cluster] + article_texts
    lowest_count = resolve_conflicting_numbers(source_texts)
    number_rule = (
        f"4. Sources report differing casualty numbers; say 'at least {lowest_count} were reported' "
        "or omit numbers.\n"
        if lowest_count is not None
        else "4. Include numbers ONLY if confirmed by 2+ sources; otherwise use 'at least' or omit.\n"
    )

    combined_notes = "\n".join(
        f"- [{item['source']}] {item['title']}: {item.get('summary', '')}"
        for item in unique_sources[:4]
    )
    excerpt_block = "\n---\n".join(t[:1200] for t in article_texts[:2] if t)

    prompt = (
        "You are a neutral international news editor creating a 30-45 second English YouTube Short "
        "for viewers in the USA, UK, Canada, Europe, and the Gulf.\n"
        "STRICT RULES:\n"
        "1. Write 100% IN YOUR OWN WORDS. Never copy sentences from any outlet.\n"
        "2. Include ONLY facts that appear in at least 2 independent sources.\n"
        "3. Use careful attribution ('reported', 'according to officials'). Never name a suspect, "
        "cause, or group as responsible unless 2+ sources say officials confirmed it.\n"
        + number_rule
        + "5. Title MUST be under 70 characters, in English, and never misleading.\n"
        "6. Write 3 to 4 scenes totaling 70 to 105 words (30-45 seconds spoken).\n"
        "7. Visuals MUST be simple flat vector illustrations, a clean map of the region/country, "
        "or a headline card—NEVER realistic photos, NEVER real people, NEVER faces, NEVER disaster realism.\n"
        "8. Tags must be in English and include relevant country/region tags (e.g. USA, UK, Europe, Gulf, WorldNews).\n\n"
        f"Independent Sources:\n{combined_notes}\n\n"
        f"Article Excerpts:\n{excerpt_block}\n\n"
        "Return JSON with keys:\n"
        '  "title": string (< 70 chars),\n'
        '  "headline": string (short 3-6 word banner),\n'
        '  "tags": list of 6 English tags including country/region,\n'
        '  "scenes": list of {"narration": string, "image_prompt": string}\n'
    )
    script = ask(prompt, json_mode=True)
    if not isinstance(script, dict) or not script.get("scenes"):
        raise ValueError(f"Invalid LLM script output for {unique_sources[0]['title']}")

    title = str(script.get("title", unique_sources[0]["title"]))[:69].strip()
    tags = [str(t).lstrip("#").strip() for t in script.get("tags", ["WorldNews", "Shorts"])]
    sources_str = ", ".join(f"{s['source']} ({s['link']})" for s in unique_sources[:3])
    hashtag_line = " ".join(f"#{t.replace(' ', '')}" for t in tags[:6] if t)

    description = (
        f"{title}\n\n"
        f"Source: {sources_str}. Summary written by AI.\n"
        "We update if facts change.\n"
        "Altered or synthetic content: AI-generated voiceover and flat illustrative visuals.\n\n"
        f"{hashtag_line} #Shorts"
    ).strip()

    return {
        "title": title,
        "headline": str(script.get("headline", title[:36])).strip(),
        "description": description,
        "tags": tags,
        "scenes": script["scenes"],
        "sources": unique_sources,
    }


def _append_review_queue(
    cluster: list[dict[str, Any]],
    reason: str,
    item_type: str = "review",
) -> None:
    queue = read_state(REVIEW_QUEUE_PATH, default=[])
    if not isinstance(queue, list):
        queue = []
    primary = cluster[0]
    queue.append(
        {
            "channel": "youtube_news",
            "type": item_type,
            "reason": reason,
            "title": primary["title"],
            "link": primary["link"],
            "sources": [i["source"] for i in cluster],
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
    """Run the YouTube International News Shorts pipeline."""
    cfg = load_channel_config()
    if cfg and not cfg.get("enabled", True):
        logger.info("youtube_news is disabled in config/channels.yaml.")
        return []

    published_history = read_state(PUBLISHED_STATE_PATH, default=[])
    if not isinstance(published_history, list):
        published_history = []

    max_per_day = int(cfg.get("max_posts_per_day", 12))
    posted_today = count_posts_today(published_history)
    if not dry_run and posted_today >= max_per_day:
        logger.info("Daily post cap reached (%d/%d); exiting.", posted_today, max_per_day)
        return []

    limit = min(max_stories, int(cfg.get("daily_limit", max_stories)))
    if not dry_run:
        limit = min(limit, max_per_day - posted_today)

    voice = str(cfg.get("voice", DEFAULT_VOICE))
    profile_id = str(cfg.get("buffer_profile_id", ""))

    sources = load_news_sources()
    seen_data = read_state(SEEN_STATE_PATH, default={"seen_ids": []})
    seen_ids = set(seen_data.get("seen_ids", []))

    new_items = poll_feeds(sources, seen_ids)
    if not new_items:
        logger.info("No new RSS items found; exiting quickly.")
        return []

    clusters = cluster_stories(new_items)
    ranked_clusters = rank_clusters(clusters, max_stories=len(clusters))

    results: list[dict[str, str]] = []
    buffer_client = None if dry_run else BufferClient()

    for idx, cluster in enumerate(ranked_clusters):
        if len(results) >= limit:
            break

        primary = cluster[0]
        passed, reason = verify_cluster(cluster)
        if not passed:
            if reason.startswith("blocklist:"):
                logger.warning("Story matched %s; routing to review queue: %s", reason, primary["title"])
                _append_review_queue(cluster, reason, item_type="review")
                for item in cluster:
                    seen_ids.add(item["id"])
            elif reason == "opinion_or_rumour":
                logger.info("Skipping opinion/rumour story: %s", primary["title"])
                for item in cluster:
                    seen_ids.add(item["id"])
            else:
                logger.info("Skipping unverified single-source story: %s", primary["title"])
            continue

        prev_post = check_for_story_update(cluster, published_history)
        if prev_post is not None:
            logger.info("Detected update to published story '%s'; adding to review queue.", prev_post.get("title"))
            _append_review_queue(cluster, f"update_to:{prev_post.get('title', '')}", item_type="update")
            for item in cluster:
                seen_ids.add(item["id"])
            continue

        article_texts = [
            fetch_article_text(item["link"]) or item.get("summary", "")
            for item in cluster[:2]
        ]
        script = generate_news_script(cluster, article_texts)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        work_dir = OUTPUT_DIR / f"{stamp}_{idx}"
        work_dir.mkdir(parents=True, exist_ok=True)

        video_scenes: list[dict[str, Any]] = []
        for s_idx, scene in enumerate(script["scenes"]):
            narration = str(scene.get("narration", "")).strip()
            img_prompt = (
                "minimalist flat vector map or news headline card illustration, "
                "clean geometric shapes, no realistic photos, no real people, no faces, "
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
                service="youtube",
                category_id="25",
                is_ai_generated=True,
            )
            entry = {
                "title": script["title"],
                "caption": script["description"],
                "sources": [s["source"] for s in script["sources"]],
                "link": primary["link"],
                "video_url": public_url,
                "buffer_response": pub_resp,
                "published_at": datetime.now(timezone.utc).isoformat(),
            }
            _log_published(entry)
            published_history.append(entry)

        for item in cluster:
            seen_ids.add(item["id"])

    write_state(SEEN_STATE_PATH, {"seen_ids": sorted(seen_ids)})
    if not dry_run:
        cleanup_old_releases(max_age_days=7)
    return results

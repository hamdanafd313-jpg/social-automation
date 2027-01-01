"""YouTube International & Pakistan News Shorts pipeline with 2-source gate, format rotation, and retention structure."""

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

from core.buffer_client import BufferClient, next_posting_slot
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
WEIGHTS_STATE_PATH = Path("state/performance_weights.json")
OUTPUT_DIR = Path("output/youtube_news")

SCRIPT_FORMATS = (
    "breaking_update",
    "explainer",
    "timeline",
    "three_things",
)

VISUAL_LAYOUTS = (
    "map_focus",
    "headline_card",
    "split_timeline",
    "minimal_diagram",
)

FORMAT_INSTRUCTIONS = {
    "breaking_update": "Deliver a tight, verified breaking-news update comparing how 2+ outlets frame the event.",
    "explainer": "Explain what happened and include a clear, plain-English definition of one key geopolitical or security term.",
    "timeline": "Present a short 3-step chronological timeline of the verified events leading to today.",
    "three_things": "Structure the middle as 3 crisp verified takeaways, noting any difference in emphasis across outlets.",
}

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
    "violence",
    "deaths",
    "killed",
    "casualties",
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


def load_news_sources(
    path: str | Path = NEWS_SOURCES_PATH,
    allowed_categories: list[str] | set[str] | None = None,
) -> list[dict[str, str]]:
    """Load RSS feed definitions filtered by `allowed_categories` if provided."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return []
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    sources = data.get("sources", [])
    allowed = {c.lower() for c in allowed_categories} if allowed_categories else None
    result = []
    for s in sources:
        if not isinstance(s, dict) or not s.get("url"):
            continue
        if allowed and str(s.get("category", "")).lower() not in allowed:
            continue
        result.append(s)
    return result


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


def choose_next_format(
    last_format: str | None = None,
    format_scores: dict[str, float] | None = None,
) -> str:
    """Rotate across 4 script formats, preferring top performers without repeating."""
    candidates = [f for f in SCRIPT_FORMATS if f != last_format]
    if format_scores:
        candidates.sort(key=lambda f: float(format_scores.get(f, 0.0)), reverse=True)
        return candidates[0]
    if last_format in SCRIPT_FORMATS:
        idx = (SCRIPT_FORMATS.index(last_format) + 1) % len(SCRIPT_FORMATS)
        return SCRIPT_FORMATS[idx]
    return SCRIPT_FORMATS[0]


def choose_next_layout(last_layout: str | None = None) -> str:
    """Rotate across 4 visual layouts, never repeating the same layout twice."""
    if last_layout in VISUAL_LAYOUTS:
        idx = (VISUAL_LAYOUTS.index(last_layout) + 1) % len(VISUAL_LAYOUTS)
        return VISUAL_LAYOUTS[idx]
    return VISUAL_LAYOUTS[0]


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


TREND_RSS_URLS = (
    "https://trends.google.com/trending/rss?geo=US",
    "https://trends.google.com/trending/rss?geo=GB",
    "https://trends.google.com/trending/rss?geo=PK",
    "https://trends.google.com/trending/rss?geo=AE",
)


def fetch_trending_terms(urls: tuple[str, ...] = TREND_RSS_URLS) -> set[str]:
    """Fetch current trending topic keywords from Google Trends RSS (best-effort, free)."""
    terms: set[str] = set()
    for url in urls:
        try:
            resp = requests.get(
                url,
                timeout=5,
                headers={"User-Agent": "Mozilla/5.0 (compatible; SocialAutomationBot/1.0)"},
            )
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            for entry in getattr(feed, "entries", [])[:15]:
                terms |= _tokenize(str(entry.get("title", "")))
        except Exception:
            continue
    return terms


def rank_clusters(
    clusters: list[list[dict[str, Any]]],
    max_stories: int = 4,
    trending_terms: set[str] | None = None,
) -> list[list[dict[str, Any]]]:
    """Autonomously rank story clusters by outlet coverage, trending-topic match, and freshness."""
    now_ts = datetime.now(timezone.utc).timestamp()
    trends = trending_terms or set()

    def score(cluster: list[dict[str, Any]]) -> tuple[int, int, float]:
        unique_outlets = len({item["source"] for item in cluster})
        cluster_words = _tokenize(" ".join(i["title"] for i in cluster))
        trend_hits = len(cluster_words & trends) if trends else 0
        newest_ts = max(item["published_ts"] for item in cluster)
        age_hours = max(0.0, (now_ts - newest_ts) / 3600.0)
        # Multi-outlet velocity + trending keyword hits + freshness
        return (unique_outlets, trend_hits, -age_hours)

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
    """Enforce the 2-source verification gate, rumour filter, and sensitive review queue."""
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


def _normalize_scene(scene: Any, fallback_title: str = "News update") -> dict[str, str] | None:
    """Normalize LLM scene output so downstream code always receives a dictionary."""
    if isinstance(scene, str):
        narration = scene.strip()
        image_prompt = fallback_title
    elif isinstance(scene, dict):
        narration = str(scene.get("narration", "") or "").strip()
        image_prompt = str(
            scene.get("image_prompt", "") or scene.get("visual_prompt", "") or fallback_title
        ).strip()
    else:
        return None

    if not narration:
        return None
    return {
        "narration": narration,
        "image_prompt": image_prompt or fallback_title,
    }


def generate_news_script(
    cluster: list[dict[str, Any]],
    article_texts: list[str],
    *,
    script_format: str = "breaking_update",
    visual_layout: str = "headline_card",
    niche: str = "world conflict and security explained",
) -> dict[str, Any]:
    """Use the LLM to write a 25-45s retention-focused, 2-source verified script."""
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
    format_guide = FORMAT_INSTRUCTIONS.get(script_format, FORMAT_INSTRUCTIONS["breaking_update"])

    prompt = (
        f"You are a neutral international news editor for a channel focused on: {niche}.\n"
        "Create a 25-45 second English YouTube Short (65-100 words total) for viewers in the "
        "USA, UK, Canada, Europe, and the Gulf.\n"
        f"FORMAT ({script_format}): {format_guide}\n"
        "REQUIRED SCRIPT STRUCTURE (in your own words, short punchy sentences, NO copied text):\n"
        "  Scene 1 (0-3s): Immediate hook—NO greeting, NO logo intro.\n"
        "  Scene 2: What happened (ONLY facts in 2+ sources) + original value (timeline, outlet comparison, or term explanation).\n"
        "  Scene 3: 'Why it matters' (clear context/background).\n"
        "  Scene 4: 'What we know and don't know yet' + what to watch next.\n"
        "  Scene 5: Closing question that loops back to Scene 1's opening idea.\n"
        "STRICT RULES:\n"
        "1. Write 100% IN YOUR OWN WORDS.\n"
        "2. Careful attribution ('reported', 'according to officials'). Never name a suspect, cause, "
        "or group unless 2+ sources say officials confirmed it.\n"
        "3. Honest, non-clickbait title under 70 characters.\n"
        + number_rule
        + "5. Visual prompts MUST specify flat vector maps, headline cards, or simple diagrams—"
        "NEVER realistic photos, real people, faces, or disaster realism.\n"
        "6. No engagement-bait ('like or share...').\n\n"
        f"Independent Sources:\n{combined_notes}\n\n"
        f"Article Excerpts:\n{excerpt_block}\n\n"
        "Return JSON with keys:\n"
        '  "title": string (< 70 chars),\n'
        '  "headline": string (short 3-5 word banner),\n'
        '  "keywords_line": string (1-sentence summary with core keywords for description line 1-2),\n'
        '  "playlist": string (one of: Middle East & Gulf Explained, South Asia & Pakistan Briefs, Europe & NATO Security, US Foreign Policy & Diplomacy, Global Flashpoints: Timelines),\n'
        '  "pinned_comment": string (1 thoughtful question inviting viewer perspective),\n'
        '  "tags": list of 4-5 English tags including country/region,\n'
        '  "scenes": list of 4-5 {"narration": string, "image_prompt": string}\n'
    )
    script = ask(prompt, json_mode=True)
    if not isinstance(script, dict) or not script.get("scenes"):
        raise ValueError(f"Invalid LLM script output for {unique_sources[0]['title']}")

    raw_scenes = script.get("scenes", [])
    if isinstance(raw_scenes, (str, dict)):
        raw_scenes = [raw_scenes]
    normalized_scenes = [
        scene
        for raw_scene in raw_scenes
        if (scene := _normalize_scene(raw_scene, str(script.get("title", unique_sources[0]["title"]))))
        is not None
    ]
    if not normalized_scenes:
        raise ValueError(f"LLM returned no usable scenes for {unique_sources[0]['title']}")

    title = str(script.get("title", unique_sources[0]["title"]))[:69].strip()
    keywords_line = str(script.get("keywords_line", title)).strip()
    tags = [str(t).lstrip("#").strip() for t in script.get("tags", ["WorldNews", "Security", "Explained"])][:5]
    sources_str = ", ".join(f"{s['source']} ({s['link']})" for s in unique_sources[:3])
    hashtag_line = " ".join(f"#{t.replace(' ', '')}" for t in tags[:4] if t)
    playlist = str(script.get("playlist", "Global Flashpoints: Timelines")).strip()
    pinned_comment = str(
        script.get("pinned_comment", "Which detail of this story do you think will matter most next week?")
    ).strip()

    description = (
        f"{title}\n"
        f"{keywords_line}\n\n"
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
        "playlist": playlist,
        "pinned_comment": pinned_comment,
        "format": script_format,
        "layout": visual_layout,
        "scenes": normalized_scenes,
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


def run(dry_run: bool = False, max_stories: int = 4) -> list[dict[str, str]]:
    """Run the YouTube International News Shorts pipeline."""
    cfg = load_channel_config()
    if cfg and not cfg.get("enabled", True):
        logger.info("youtube_news is disabled in config/channels.yaml.")
        return []

    published_history = read_state(PUBLISHED_STATE_PATH, default=[])
    if not isinstance(published_history, list):
        published_history = []

    max_per_day = int(cfg.get("max_posts_per_day", 4))
    posted_today = count_posts_today(published_history)
    if not dry_run and posted_today >= max_per_day:
        logger.info("Daily post cap reached (%d/%d); exiting.", posted_today, max_per_day)
        return []

    limit = min(max_stories, int(cfg.get("daily_limit", max_stories)), max_per_day)
    if not dry_run:
        limit = min(limit, max_per_day - posted_today)

    voice = str(cfg.get("voice", DEFAULT_VOICE))
    profile_id = str(cfg.get("buffer_profile_id", ""))
    publish_mode = str(cfg.get("publish_mode", "now")).lower()
    niche = str(cfg.get("niche", "autonomous trending international and Pakistan news"))
    allowed_categories = cfg.get("allowed_categories")
    posting_slots = cfg.get("posting_slots_utc", ["07:00", "14:00", "20:00"])

    sources = load_news_sources(allowed_categories=allowed_categories)
    seen_data = read_state(SEEN_STATE_PATH, default={"seen_ids": [], "last_format": None, "last_layout": None})
    seen_ids = set(seen_data.get("seen_ids", []))
    last_format = seen_data.get("last_format")
    last_layout = seen_data.get("last_layout")

    weights_data = read_state(WEIGHTS_STATE_PATH, default={})
    format_scores = weights_data.get("youtube_format_scores", {}) if isinstance(weights_data, dict) else {}

    new_items = poll_feeds(sources, seen_ids)
    if not new_items:
        logger.info("No new RSS items found; exiting quickly.")
        return []

    clusters = cluster_stories(new_items)
    trending_terms = fetch_trending_terms()
    ranked_clusters = rank_clusters(
        clusters,
        max_stories=len(clusters),
        trending_terms=trending_terms,
    )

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

        chosen_format = choose_next_format(last_format, format_scores=format_scores)
        chosen_layout = choose_next_layout(last_layout)

        article_texts = [
            fetch_article_text(item["link"]) or item.get("summary", "")
            for item in cluster[:2]
        ]
        script = generate_news_script(
            cluster,
            article_texts,
            script_format=chosen_format,
            visual_layout=chosen_layout,
            niche=niche,
        )

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        work_dir = OUTPUT_DIR / f"{stamp}_{idx}"
        work_dir.mkdir(parents=True, exist_ok=True)

        video_scenes: list[dict[str, Any]] = []
        for s_idx, raw_scene in enumerate(script["scenes"]):
            scene = _normalize_scene(raw_scene, primary["title"])
            if scene is None:
                logger.warning("Skipping invalid scene %d for story: %s", s_idx, primary["title"])
                continue
            narration = scene["narration"]
            img_prompt = (
                f"minimalist flat vector {chosen_layout.replace('_', ' ')}, "
                "clean geometric shapes, no realistic photos, no real people, no faces, "
                + scene["image_prompt"]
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
            layout=chosen_layout,
            music_path="auto",
        )

        payload = {
            "video_path": str(video_path),
            "caption": script["description"],
            "title": script["title"],
            "format": chosen_format,
            "layout": chosen_layout,
            "playlist": script.get("playlist", ""),
            "pinned_comment": script.get("pinned_comment", ""),
        }
        results.append(payload)

        last_format = chosen_format
        last_layout = chosen_layout

        if not dry_run and buffer_client is not None:
            if not profile_id:
                raise ValueError("BUFFER_YOUTUBE_PROFILE_ID / buffer_profile_id is required to publish.")
            public_url = upload_video_to_release(video_path)
            due_at = next_posting_slot(posting_slots) if publish_mode == "queue" else None
            pub_resp = buffer_client.publish(
                profile_id=profile_id,
                video_url=public_url,
                caption=script["description"],
                title=script["title"],
                mode=publish_mode,
                due_at=due_at,
                service="youtube",
                category_id="25",
                is_ai_generated=True,
            )
            payload["publish_status"] = pub_resp.get("outcome", "unknown")
            payload["post_link"] = pub_resp.get("external_link") or ""
            if not pub_resp.get("failed") and not pub_resp.get("skipped"):
                entry = {
                    "title": script["title"],
                    "caption": script["description"],
                    "format": chosen_format,
                    "layout": chosen_layout,
                    "playlist": script.get("playlist", ""),
                    "pinned_comment": script.get("pinned_comment", ""),
                    "sources": [s["source"] for s in script["sources"]],
                    "link": primary["link"],
                    "video_url": public_url,
                    "publish_status": payload["publish_status"],
                    "post_link": payload["post_link"],
                    "buffer_response": pub_resp,
                    "published_at": datetime.now(timezone.utc).isoformat(),
                }
                _log_published(entry)
                published_history.append(entry)

        for item in cluster:
            seen_ids.add(item["id"])

    write_state(
        SEEN_STATE_PATH,
        {
            "seen_ids": sorted(seen_ids),
            "last_format": last_format,
            "last_layout": last_layout,
        },
    )
    if not dry_run:
        cleanup_old_releases(max_age_days=7)
    return results

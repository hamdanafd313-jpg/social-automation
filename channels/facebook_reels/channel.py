"""Facebook Reels pipeline driven by inputs/facebook_topics.txt with 14-day cooldown and variety."""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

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

TOPICS_PATH = Path("inputs/facebook_topics.txt")
CHANNELS_CONFIG_PATH = Path("config/channels.yaml")
STATE_PATH = Path("state/facebook_reels.json")
WEIGHTS_STATE_PATH = Path("state/performance_weights.json")
OUTPUT_DIR = Path("output/facebook_reels")

REEL_FORMATS = (
    "habit_breakdown",
    "myth_vs_fact",
    "two_minute_challenge",
    "surprising_science",
)

VISUAL_LAYOUTS = (
    "headline_card",
    "minimal_diagram",
    "split_timeline",
    "map_focus",
)

META_AI_DISCLOSURE = "Note: Voiceover and visuals were created with AI assistance."


def load_channel_config(path: str | Path = CHANNELS_CONFIG_PATH) -> dict[str, Any]:
    """Load facebook_reels settings from config/channels.yaml."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return {}
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = dict(data.get("channels", {}).get("facebook_reels", {}))
    profile = str(cfg.get("buffer_profile_id", ""))
    if profile.startswith("${") and profile.endswith("}"):
        env_name = profile[2:-1]
        cfg["buffer_profile_id"] = os.getenv(env_name, "")
    return cfg


def topic_id(topic: str) -> str:
    """Return a deterministic short ID for a topic string."""
    normalized = " ".join(topic.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def is_topic_on_cooldown(
    tid: str,
    topic_history: dict[str, str],
    cooldown_days: int = 14,
    now: datetime | None = None,
) -> bool:
    """Return True if `tid` was posted within the last `cooldown_days`."""
    ts_str = topic_history.get(tid)
    if not ts_str:
        return False
    try:
        prev_dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        return True
    ref = now or datetime.now(timezone.utc)
    return (ref - prev_dt) < timedelta(days=cooldown_days)


def load_new_topics(
    topics_path: str | Path = TOPICS_PATH,
    seen_ids: set[str] | None = None,
    topic_history: dict[str, str] | None = None,
    cooldown_days: int = 14,
) -> list[str]:
    """Read topics from `topics_path`, skipping comments, seen IDs, and 14-day cooldown topics."""
    path = Path(topics_path)
    if not path.exists():
        return []

    seen = seen_ids or set()
    history = topic_history or {}
    new_topics: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tid = topic_id(line)
        if tid in seen or is_topic_on_cooldown(tid, history, cooldown_days=cooldown_days):
            continue
        new_topics.append(line)
    return new_topics


def choose_next_format(
    last_format: str | None = None,
    format_scores: dict[str, float] | None = None,
) -> str:
    """Rotate across Reel formats, preferring top performers without repeating."""
    candidates = [f for f in REEL_FORMATS if f != last_format]
    if format_scores:
        candidates.sort(key=lambda f: float(format_scores.get(f, 0.0)), reverse=True)
        return candidates[0]
    if last_format in REEL_FORMATS:
        idx = (REEL_FORMATS.index(last_format) + 1) % len(REEL_FORMATS)
        return REEL_FORMATS[idx]
    return REEL_FORMATS[0]


def choose_next_layout(last_layout: str | None = None) -> str:
    """Rotate across 4 visual layouts."""
    if last_layout in VISUAL_LAYOUTS:
        idx = (VISUAL_LAYOUTS.index(last_layout) + 1) % len(VISUAL_LAYOUTS)
        return VISUAL_LAYOUTS[idx]
    return VISUAL_LAYOUTS[0]


def count_posts_today(published_history: list[dict[str, Any]], now: datetime | None = None) -> int:
    """Count Facebook Reels published today (UTC)."""
    today = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    return sum(
        1
        for entry in published_history
        if str(entry.get("published_at", "")).startswith(today)
    )


def generate_reel_script(
    topic: str,
    *,
    reel_format: str = "habit_breakdown",
    visual_layout: str = "headline_card",
    niche: str = "practical daily productivity and life mindset",
) -> dict[str, Any]:
    """Use the LLM to generate a 25-45s retention-focused Facebook Reel script and caption."""
    prompt = (
        f"You are a short-form writer for a Facebook page in the niche: {niche}.\n"
        f"Create a 25-45 second Facebook Reel (65-100 words total) in format: {reel_format}.\n"
        "STRICT RULES:\n"
        "1. Scene 1 MUST be an immediate 2-second hook—NO greeting, NO logo intro.\n"
        "2. Focus on ONE clear, practical idea with short, punchy sentences.\n"
        "3. Final scene MUST connect back to Scene 1's opening line so viewers replay.\n"
        "4. Image prompts MUST describe flat stylized illustrations with NO real people or faces.\n"
        "5. Caption: 1 conversational question to invite real discussion (NO engagement-bait like "
        "'like or share or else'), NO income promises, and 3-4 hashtags.\n\n"
        f"Topic: {topic}\n\n"
        "Return JSON with keys:\n"
        '  "title": string (< 70 chars),\n'
        '  "headline": string (short 3-5 word top banner),\n'
        '  "caption": string (conversational question + 3-4 hashtags),\n'
        '  "scenes": list of 4-5 {"narration": string, "image_prompt": string}\n'
    )
    script = ask(prompt, json_mode=True)
    if not isinstance(script, dict) or not script.get("scenes"):
        raise ValueError(f"Invalid LLM script output for topic: {topic}")

    title = str(script.get("title", topic))[:69].strip()
    headline = str(script.get("headline", title[:32])).strip()
    raw_caption = str(script.get("caption", "")).strip()
    if not raw_caption:
        raw_caption = f"{topic} — which part would you try first? #Productivity #DailyHabits #Mindset"
    caption = f"{raw_caption}\n\n{META_AI_DISCLOSURE}"

    return {
        "title": title,
        "headline": headline,
        "caption": caption,
        "format": reel_format,
        "layout": visual_layout,
        "scenes": script["scenes"],
    }


def run(dry_run: bool = False, max_topics: int | None = None) -> list[dict[str, str]]:
    """Run the Facebook Reels pipeline and return created video payloads."""
    cfg = load_channel_config()
    if cfg and not cfg.get("enabled", True):
        logger.info("facebook_reels is disabled in config/channels.yaml.")
        return []

    state = read_state(
        STATE_PATH,
        default={"processed_ids": [], "topic_history": {}, "published": [], "last_format": None, "last_layout": None},
    )
    processed_ids = set(state.get("processed_ids", []))
    topic_history = dict(state.get("topic_history", {}))
    published_log = list(state.get("published", []))
    last_format = state.get("last_format")
    last_layout = state.get("last_layout")

    max_per_day = int(cfg.get("max_posts_per_day", 2))
    posted_today = count_posts_today(published_log)
    if not dry_run and posted_today >= max_per_day:
        logger.info("Facebook daily post cap reached (%d/%d); exiting.", posted_today, max_per_day)
        return []

    daily_limit = int(cfg.get("daily_limit", 1))
    limit = min(max_topics, daily_limit, max_per_day) if max_topics is not None else min(daily_limit, max_per_day)
    if not dry_run:
        limit = min(limit, max_per_day - posted_today)

    cooldown_days = int(cfg.get("topic_cooldown_days", 14))
    voice = str(cfg.get("voice", DEFAULT_VOICE))
    profile_id = str(cfg.get("buffer_profile_id", ""))
    publish_mode = str(cfg.get("publish_mode", "now")).lower()
    niche = str(cfg.get("niche", "practical daily productivity and life mindset"))
    posting_slots = cfg.get("posting_slots_utc", ["07:00", "14:00", "20:00"])

    weights_data = read_state(WEIGHTS_STATE_PATH, default={})
    format_scores = weights_data.get("facebook_format_scores", {}) if isinstance(weights_data, dict) else {}

    topics = load_new_topics(
        TOPICS_PATH,
        seen_ids=processed_ids,
        topic_history=topic_history,
        cooldown_days=cooldown_days,
    )[:limit]
    if not topics:
        logger.info("No eligible topics found in %s.", TOPICS_PATH)
        return []

    results: list[dict[str, str]] = []
    buffer_client = None if dry_run else BufferClient()

    for idx, topic in enumerate(topics):
        chosen_format = choose_next_format(last_format, format_scores=format_scores)
        chosen_layout = choose_next_layout(last_layout)
        script = generate_reel_script(
            topic,
            reel_format=chosen_format,
            visual_layout=chosen_layout,
            niche=niche,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        work_dir = OUTPUT_DIR / f"{stamp}_{idx}"
        work_dir.mkdir(parents=True, exist_ok=True)

        video_scenes: list[dict[str, Any]] = []
        for s_idx, scene in enumerate(script["scenes"]):
            narration = str(scene.get("narration", "")).strip()
            img_prompt = (
                f"vibrant flat stylized {chosen_layout.replace('_', ' ')}, "
                "modern minimal aesthetic, no real people, no faces, "
                + str(scene.get("image_prompt", topic))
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
            work_dir / f"reel_{stamp}_{idx}.mp4",
            headline=script["headline"],
            layout=chosen_layout,
            music_path="auto",
        )

        payload = {
            "video_path": str(video_path),
            "caption": script["caption"],
            "title": script["title"],
            "format": chosen_format,
            "layout": chosen_layout,
        }
        results.append(payload)

        last_format = chosen_format
        last_layout = chosen_layout
        tid = topic_id(topic)
        now_iso = datetime.now(timezone.utc).isoformat()

        if not dry_run and buffer_client is not None:
            if not profile_id:
                raise ValueError("BUFFER_FACEBOOK_PROFILE_ID / buffer_profile_id is required to publish.")
            public_url = upload_video_to_release(video_path)
            due_at = next_posting_slot(posting_slots) if publish_mode == "queue" else None
            pub_resp = buffer_client.publish(
                profile_id=profile_id,
                video_url=public_url,
                caption=script["caption"],
                title=script["title"],
                mode=publish_mode,
                due_at=due_at,
                service="facebook",
            )
            payload["publish_status"] = pub_resp.get("outcome", "unknown")
            payload["post_link"] = pub_resp.get("external_link") or ""
            if not pub_resp.get("failed") and not pub_resp.get("skipped"):
                published_log.append(
                    {
                        "topic": topic,
                        "title": script["title"],
                        "format": chosen_format,
                        "layout": chosen_layout,
                        "video_url": public_url,
                        "publish_status": payload["publish_status"],
                        "post_link": payload["post_link"],
                        "buffer_response": pub_resp,
                        "published_at": now_iso,
                    }
                )

        processed_ids.add(tid)
        topic_history[tid] = now_iso

    write_state(
        STATE_PATH,
        {
            "processed_ids": sorted(processed_ids),
            "topic_history": topic_history,
            "published": published_log,
            "last_format": last_format,
            "last_layout": last_layout,
        },
    )
    if not dry_run:
        cleanup_old_releases(max_age_days=7)
    return results

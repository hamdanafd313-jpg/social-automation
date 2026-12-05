"""Facebook Reels pipeline driven by inputs/facebook_topics.txt."""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

TOPICS_PATH = Path("inputs/facebook_topics.txt")
CHANNELS_CONFIG_PATH = Path("config/channels.yaml")
STATE_PATH = Path("state/facebook_reels.json")
OUTPUT_DIR = Path("output/facebook_reels")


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


def load_new_topics(
    topics_path: str | Path = TOPICS_PATH,
    seen_ids: set[str] | None = None,
) -> list[str]:
    """Read topics from `topics_path` (one per line), skipping blanks, comments, and seen topics."""
    path = Path(topics_path)
    if not path.exists():
        return []

    seen = seen_ids or set()
    new_topics: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if topic_id(line) in seen:
            continue
        new_topics.append(line)
    return new_topics


def generate_reel_script(topic: str) -> dict[str, Any]:
    """Use the LLM to generate a 30-60s Facebook Reel script and conversational caption."""
    prompt = (
        "You are a viral short-form video writer creating a 30-60 second Facebook Reel.\n"
        "STRICT RULES:\n"
        "1. Scene 1 MUST be a strong hook in the first 3 seconds.\n"
        "2. Focus on ONE clear, memorable idea.\n"
        "3. The final scene MUST end with a clear call to action.\n"
        "4. Total narration across 3-5 scenes should be 75-135 words.\n"
        "5. Image prompts MUST describe stylized digital illustrations with NO real people or faces.\n"
        "6. Caption MUST be conversational, include 1-2 engaging questions to drive comments, "
        "and end with EXACTLY 3 hashtags.\n\n"
        f"Topic: {topic}\n\n"
        "Return JSON with keys:\n"
        '  "title": string (< 70 chars),\n'
        '  "headline": string (short 3-5 word top banner),\n'
        '  "caption": string (conversational + 1-2 questions + 3 hashtags),\n'
        '  "scenes": list of {"narration": string, "image_prompt": string}\n'
    )
    script = ask(prompt, json_mode=True)
    if not isinstance(script, dict) or not script.get("scenes"):
        raise ValueError(f"Invalid LLM script output for topic: {topic}")

    title = str(script.get("title", topic))[:69].strip()
    headline = str(script.get("headline", title[:32])).strip()
    caption = str(script.get("caption", "")).strip()
    if not caption:
        caption = f"{topic} — what do you think? Drop your thoughts below! #Mindset #Growth #Reels"

    return {
        "title": title,
        "headline": headline,
        "caption": caption,
        "scenes": script["scenes"],
    }


def run(dry_run: bool = False, max_topics: int | None = None) -> list[dict[str, str]]:
    """Run the Facebook Reels pipeline and return created video payloads."""
    cfg = load_channel_config()
    if cfg and not cfg.get("enabled", True):
        logger.info("facebook_reels is disabled in config/channels.yaml.")
        return []

    daily_limit = int(cfg.get("daily_limit", 2))
    limit = min(max_topics, daily_limit) if max_topics is not None else daily_limit
    voice = str(cfg.get("voice", DEFAULT_VOICE))
    profile_id = str(cfg.get("buffer_profile_id", ""))

    state = read_state(STATE_PATH, default={"processed_ids": [], "published": []})
    processed_ids = set(state.get("processed_ids", []))
    published_log = list(state.get("published", []))

    topics = load_new_topics(TOPICS_PATH, seen_ids=processed_ids)[:limit]
    if not topics:
        logger.info("No new topics found in %s.", TOPICS_PATH)
        return []

    results: list[dict[str, str]] = []
    buffer_client = None if dry_run else BufferClient()

    for idx, topic in enumerate(topics):
        script = generate_reel_script(topic)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        work_dir = OUTPUT_DIR / f"{stamp}_{idx}"
        work_dir.mkdir(parents=True, exist_ok=True)

        video_scenes: list[dict[str, Any]] = []
        for s_idx, scene in enumerate(script["scenes"]):
            narration = str(scene.get("narration", "")).strip()
            img_prompt = (
                "vibrant stylized digital illustration, modern minimal aesthetic, "
                "no real people, no faces, "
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
            music_path="auto",
        )

        payload = {
            "video_path": str(video_path),
            "caption": script["caption"],
            "title": script["title"],
        }
        results.append(payload)

        if not dry_run and buffer_client is not None:
            if not profile_id:
                raise ValueError("BUFFER_FACEBOOK_PROFILE_ID / buffer_profile_id is required to publish.")
            public_url = upload_video_to_release(video_path)
            pub_resp = buffer_client.publish_video(
                profile_id=profile_id,
                video_url=public_url,
                caption=script["caption"],
                title=script["title"],
            )
            published_log.append(
                {
                    "topic": topic,
                    "title": script["title"],
                    "video_url": public_url,
                    "buffer_response": pub_resp,
                    "published_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        processed_ids.add(topic_id(topic))

    write_state(
        STATE_PATH,
        {
            "processed_ids": sorted(processed_ids),
            "published": published_log,
        },
    )
    if not dry_run:
        cleanup_old_releases(max_age_days=7)
    return results

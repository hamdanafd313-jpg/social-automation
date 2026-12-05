"""Word-by-word burned-in caption generation using Pillow + MoviePy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)


def _load_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def normalize_timestamps(
    word_timestamps: list[dict[str, Any]],
    time_offset: float = 0.0,
    min_duration: float = 0.08,
) -> list[dict[str, Any]]:
    """Shift timestamps by `time_offset` and ensure valid positive durations."""
    normalized: list[dict[str, Any]] = []
    for item in word_timestamps:
        word = str(item.get("word", "")).strip()
        if not word:
            continue
        start = max(0.0, float(item.get("start", 0.0)) + time_offset)
        end = float(item.get("end", start + min_duration)) + time_offset
        if end <= start:
            end = start + min_duration
        normalized.append({"word": word, "start": round(start, 4), "end": round(end, 4)})
    normalized.sort(key=lambda x: x["start"])
    return normalized


def build_word_events(
    word_timestamps: list[dict[str, Any]],
    window_size: int = 3,
    time_offset: float = 0.0,
) -> list[dict[str, Any]]:
    """Build word-by-word display events with a rolling context window."""
    items = normalize_timestamps(word_timestamps, time_offset=time_offset)
    if not items:
        return []

    events: list[dict[str, Any]] = []
    step = max(1, window_size)
    for idx, current in enumerate(items):
        block_start = (idx // step) * step
        block = items[block_start : block_start + step]
        active_in_block = idx - block_start

        # Prevent overlap with the next word's start
        end_time = current["end"]
        if idx + 1 < len(items):
            end_time = min(end_time, items[idx + 1]["start"])
        if end_time <= current["start"]:
            end_time = current["start"] + 0.08

        events.append(
            {
                "words": [w["word"] for w in block],
                "active_index": active_in_block,
                "start": current["start"],
                "end": round(end_time, 4),
            }
        )
    return events


def render_caption_frame(
    words: list[str],
    active_index: int = 0,
    *,
    width: int = 1080,
    height: int = 240,
    font_size: int = 68,
) -> np.ndarray:
    """Render a transparent RGBA caption frame with the active word highlighted."""
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(font_size)

    display_words = [w.upper() for w in words]
    space_w = draw.textlength(" ", font=font)
    word_widths = [draw.textlength(w, font=font) for w in display_words]
    total_w = sum(word_widths) + space_w * max(0, len(display_words) - 1)

    x = (width - total_w) / 2
    y = (height - font_size) / 2

    for i, word in enumerate(display_words):
        fill = (255, 225, 53, 255) if i == active_index else (255, 255, 255, 255)
        draw.text(
            (x, y),
            word,
            font=font,
            fill=fill,
            stroke_width=5,
            stroke_fill=(0, 0, 0, 255),
        )
        x += word_widths[i] + space_w

    return np.array(canvas)


def build_caption_clips(
    word_timestamps: list[dict[str, Any]],
    *,
    video_size: tuple[int, int] = (1080, 1920),
    time_offset: float = 0.0,
    window_size: int = 3,
) -> list[Any]:
    """Create MoviePy ImageClips for word-by-word burned-in captions."""
    from moviepy.editor import ImageClip

    events = build_word_events(
        word_timestamps,
        window_size=window_size,
        time_offset=time_offset,
    )
    vw, vh = video_size
    y_pos = int(vh * 0.72)
    clips = []

    for event in events:
        duration = max(0.08, event["end"] - event["start"])
        frame = render_caption_frame(
            event["words"],
            active_index=event["active_index"],
            width=vw,
            height=240,
        )
        clip = (
            ImageClip(frame, transparent=True)
            .set_start(event["start"])
            .set_duration(duration)
            .set_position(("center", y_pos))
        )
        clips.append(clip)

    return clips

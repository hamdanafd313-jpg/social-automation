"""Text-to-speech using edge-tts with word-level timestamp extraction."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import edge_tts

logger = logging.getLogger(__name__)

DEFAULT_VOICE = "en-US-AndrewNeural"
TICKS_PER_SECOND = 10_000_000


def ticks_to_seconds(ticks: int | float) -> float:
    """Convert edge-tts 100-nanosecond ticks to seconds."""
    return round(float(ticks) / TICKS_PER_SECOND, 4)


def parse_word_boundary(chunk: dict[str, Any]) -> dict[str, Any] | None:
    """Convert an edge-tts WordBoundary event into {word, start, end} in seconds."""
    if chunk.get("type") != "WordBoundary":
        return None
    word = str(chunk.get("text", "")).strip()
    if not word:
        return None
    start = ticks_to_seconds(chunk.get("offset", 0))
    duration = ticks_to_seconds(chunk.get("duration", 0))
    return {
        "word": word,
        "start": start,
        "end": round(start + duration, 4),
    }


async def synthesize_async(
    text: str,
    output_path: str | Path,
    *,
    voice: str = DEFAULT_VOICE,
    rate: str = "+0%",
    max_retries: int = 3,
    backoff_base: float = 2.0,
) -> tuple[Path, list[dict[str, Any]]]:
    """Generate an MP3 file and word-level timestamps asynchronously with retries."""
    if not text.strip():
        raise ValueError("TTS input text must not be empty.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        timestamps: list[dict[str, Any]] = []
        try:
            communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
            with out.open("wb") as audio_file:
                async for chunk in communicate.stream():
                    chunk_type = chunk.get("type")
                    if chunk_type == "audio":
                        audio_file.write(chunk["data"])
                    elif chunk_type == "WordBoundary":
                        entry = parse_word_boundary(chunk)
                        if entry is not None:
                            timestamps.append(entry)
            return out, timestamps
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                wait_s = backoff_base ** attempt
                logger.warning("edge-tts attempt %d failed (%s); retrying in %.1fs", attempt + 1, exc, wait_s)
                await asyncio.sleep(wait_s)
            else:
                raise
    raise RuntimeError(f"edge-tts failed: {last_exc}")


def synthesize(
    text: str,
    output_path: str | Path,
    *,
    voice: str = DEFAULT_VOICE,
    rate: str = "+0%",
) -> tuple[Path, list[dict[str, Any]]]:
    """Synchronous wrapper for edge-tts synthesis returning (mp3_path, word_timestamps)."""
    return asyncio.run(
        synthesize_async(text, output_path, voice=voice, rate=rate)
    )

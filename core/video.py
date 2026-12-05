"""1080x1920 vertical video builder using ffmpeg and MoviePy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.captions import _load_font, build_caption_clips

DEFAULT_SIZE = (1080, 1920)
DEFAULT_MUSIC_DIR = Path("assets/music")


def estimate_word_timestamps(text: str, duration: float) -> list[dict[str, Any]]:
    """Evenly distribute words across `duration` when explicit timestamps are absent."""
    words = [w for w in text.strip().split() if w]
    if not words or duration <= 0:
        return []
    step = duration / len(words)
    return [
        {
            "word": word,
            "start": round(i * step, 4),
            "end": round((i + 1) * step, 4),
        }
        for i, word in enumerate(words)
    ]


def fit_image_to_frame(image: Image.Image, target_size: tuple[int, int] = DEFAULT_SIZE) -> Image.Image:
    """Resize and center-crop an image to completely cover `target_size`."""
    tw, th = target_size
    iw, ih = image.size
    scale = max(tw / iw, th / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = image.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - tw) // 2
    top = (nh - th) // 2
    return resized.crop((left, top, left + tw, top + th)).convert("RGB")


def make_ken_burns_clip(
    image_path: str | Path,
    duration: float,
    *,
    size: tuple[int, int] = DEFAULT_SIZE,
    zoom_ratio: float = 0.08,
    pan_x: float = 0.02,
) -> Any:
    """Create a MoviePy VideoClip with slow zoom and subtle horizontal pan."""
    from moviepy.editor import VideoClip

    tw, th = size
    # Oversample slightly so zoom/pan stays crisp
    base_w = int(tw * (1.0 + zoom_ratio + abs(pan_x)))
    base_h = int(th * (1.0 + zoom_ratio + abs(pan_x)))
    with Image.open(image_path) as img:
        base_img = fit_image_to_frame(img, (base_w, base_h))

    def make_frame(t: float) -> np.ndarray:
        progress = min(1.0, max(0.0, t / max(duration, 0.001)))
        zoom = 1.0 + zoom_ratio * progress
        crop_w = int(tw / zoom * (base_w / tw))
        crop_h = int(th / zoom * (base_h / th))
        crop_w = min(base_w, max(tw, crop_w))
        crop_h = min(base_h, max(th, crop_h))

        max_dx = base_w - crop_w
        cx = int((max_dx / 2) + (max_dx * 0.4 * (progress - 0.5) * (1 if pan_x >= 0 else -1)))
        cx = max(0, min(max_dx, cx))
        cy = (base_h - crop_h) // 2

        cropped = base_img.crop((cx, cy, cx + crop_w, cy + crop_h))
        frame_img = cropped.resize((tw, th), Image.Resampling.BILINEAR)
        return np.array(frame_img)

    return VideoClip(make_frame, duration=duration)


LAYOUT_STYLES = {
    "map_focus": {"bg": (15, 23, 42, 210), "y": 80, "accent": (20, 184, 166, 255)},
    "headline_card": {"bg": (30, 41, 59, 225), "y": 110, "accent": (245, 158, 11, 255)},
    "split_timeline": {"bg": (17, 24, 39, 215), "y": 70, "accent": (56, 189, 248, 255)},
    "minimal_diagram": {"bg": (24, 24, 27, 210), "y": 95, "accent": (168, 85, 247, 255)},
}


def render_headline_overlay(
    headline: str,
    *,
    width: int = 1080,
    height: int = 220,
    font_size: int = 54,
    layout: str = "headline_card",
) -> np.ndarray:
    """Render a top headline banner on a semi-transparent pill styled by layout."""
    style = LAYOUT_STYLES.get(layout, LAYOUT_STYLES["headline_card"])
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(font_size)

    box_margin = 60
    draw.rounded_rectangle(
        [(box_margin, 30), (width - box_margin, height - 30)],
        radius=28,
        fill=style["bg"],
        outline=style["accent"],
        width=4,
    )

    text = headline.strip()
    text_w = draw.textlength(text, font=font)
    tx = max(box_margin + 24, (width - text_w) / 2)
    ty = (height - font_size) / 2
    draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))
    return np.array(canvas)


def find_cc0_music(music_dir: str | Path = DEFAULT_MUSIC_DIR) -> Path | None:
    """Return the first CC0 audio track found in `assets/music/`."""
    directory = Path(music_dir)
    if not directory.exists():
        return None
    for ext in ("*.mp3", "*.wav", "*.ogg", "*.m4a"):
        matches = sorted(directory.glob(ext))
        if matches:
            return matches[0]
    return None


def build_video(
    scenes: list[dict[str, Any]],
    output_path: str | Path,
    *,
    music_path: str | Path | None = "auto",
    music_volume: float = 0.12,
    headline: str | None = None,
    layout: str = "headline_card",
    fps: int = 30,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> Path:
    """Assemble a 1080x1920 MP4 from scenes [{image, audio, text, timestamps?}]."""
    if not scenes:
        raise ValueError("At least one scene is required to build a video.")

    from moviepy.editor import (
        AudioFileClip,
        CompositeAudioClip,
        CompositeVideoClip,
        ImageClip,
        concatenate_audioclips,
        concatenate_videoclips,
    )
    from moviepy.audio.fx.all import audio_loop

    scene_clips = []
    audio_clips = []
    caption_clips = []
    current_offset = 0.0

    for idx, scene in enumerate(scenes):
        audio_clip = AudioFileClip(str(scene["audio"]))
        duration = float(audio_clip.duration)
        audio_clips.append(audio_clip)

        pan_dir = 0.02 if idx % 2 == 0 else -0.02
        visual_clip = make_ken_burns_clip(
            scene["image"],
            duration,
            size=size,
            pan_x=pan_dir,
        )
        scene_clips.append(visual_clip)

        ts = scene.get("timestamps")
        if not ts:
            ts = estimate_word_timestamps(scene.get("text", ""), duration)
        caption_clips.extend(
            build_caption_clips(ts, video_size=size, time_offset=current_offset)
        )
        current_offset += duration

    base_video = concatenate_videoclips(scene_clips, method="compose")
    voice_audio = concatenate_audioclips(audio_clips)

    layers = [base_video, *caption_clips]
    if headline:
        style = LAYOUT_STYLES.get(layout, LAYOUT_STYLES["headline_card"])
        banner = render_headline_overlay(headline, width=size[0], layout=layout)
        headline_clip = (
            ImageClip(banner, transparent=True)
            .set_duration(base_video.duration)
            .set_position(("center", style["y"]))
        )
        layers.append(headline_clip)

    final_video = CompositeVideoClip(layers, size=size)

    resolved_music: Path | None = None
    if music_path == "auto":
        resolved_music = find_cc0_music()
    elif music_path is not None:
        resolved_music = Path(music_path)

    bg_music = None
    if resolved_music and resolved_music.exists():
        bg_music = AudioFileClip(str(resolved_music))
        if bg_music.duration < base_video.duration:
            bg_music = audio_loop(bg_music, duration=base_video.duration)
        else:
            bg_music = bg_music.subclip(0, base_video.duration)
        bg_music = bg_music.volumex(music_volume)
        final_audio = CompositeAudioClip([voice_audio, bg_music])
    else:
        final_audio = voice_audio

    final_video = final_video.set_audio(final_audio)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    final_video.write_videofile(
        str(out),
        fps=fps,
        codec="libx264",
        audio_codec="aac",
        preset="ultrafast",
        threads=2,
        logger=None,
    )

    for clip in [*scene_clips, *audio_clips, final_video]:
        try:
            clip.close()
        except Exception:
            pass
    if bg_music is not None:
        try:
            bg_music.close()
        except Exception:
            pass

    return out

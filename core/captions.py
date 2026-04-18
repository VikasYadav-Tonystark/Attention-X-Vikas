"""
Karaoke-style caption overlay.

• Groups words into short phrases (≤ ~4 words each).
• Highlights the CURRENTLY-spoken word in an accent colour while keeping
  the rest of the phrase visible in white, all on a translucent black pill.
• Also burns the clip's "hook title" in the top third for the first 2 s.
"""
from __future__ import annotations
import os
import subprocess
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import (
    VideoFileClip, AudioFileClip, ImageClip, CompositeVideoClip
)

from .transcribe import Segment, Word


# --------------------------------------------------------------------------
# Font discovery — tries a few common bundled fonts, else uses PIL default.
# --------------------------------------------------------------------------
def _find_font(bold: bool = True) -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "C:\\Windows\\Fonts\\arialbd.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _make_caption_frame(
    size: Tuple[int, int],
    phrase_words: List[str],
    highlight_idx: int,
    font_path: str | None,
    font_size: int,
    accent: Tuple[int, int, int] = (255, 214, 10),  # gold
) -> Image.Image:
    """Render one RGBA frame with the phrase, highlighting word[highlight_idx]."""
    W, H = size
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font = (ImageFont.truetype(font_path, font_size)
            if font_path else ImageFont.load_default())

    # measure each word
    gaps = font_size // 3
    word_sizes = [draw.textbbox((0, 0), w, font=font) for w in phrase_words]
    widths = [b[2] - b[0] for b in word_sizes]
    heights = [b[3] - b[1] for b in word_sizes]
    total_w = sum(widths) + gaps * (len(phrase_words) - 1)
    line_h = max(heights) + font_size // 2

    # pill background
    pad_x, pad_y = font_size // 2, font_size // 3
    pill_w = total_w + pad_x * 2
    pill_h = line_h + pad_y * 2
    pill_x = (W - pill_w) // 2
    pill_y = int(H * 0.72)
    draw.rounded_rectangle(
        [pill_x, pill_y, pill_x + pill_w, pill_y + pill_h],
        radius=pill_h // 3,
        fill=(0, 0, 0, 170),
    )

    # draw words
    x = pill_x + pad_x
    y = pill_y + pad_y
    for i, w in enumerate(phrase_words):
        colour = accent if i == highlight_idx else (255, 255, 255)
        # subtle stroke for legibility
        draw.text((x, y), w, font=font, fill=colour,
                  stroke_width=2, stroke_fill=(0, 0, 0))
        x += widths[i] + gaps
    return img


def _group_words_into_phrases(words: List[Word], max_words: int = 4,
                              max_gap: float = 0.7) -> List[List[Word]]:
    """Chunk words into short phrases split on pauses."""
    phrases: List[List[Word]] = []
    current: List[Word] = []
    for w in words:
        if not current:
            current.append(w)
            continue
        gap = w.start - current[-1].end
        if len(current) >= max_words or gap > max_gap:
            phrases.append(current)
            current = [w]
        else:
            current.append(w)
    if current:
        phrases.append(current)
    return phrases


def _collect_words_in_range(segments: List[Segment],
                            start: float, end: float) -> List[Word]:
    out: List[Word] = []
    for seg in segments:
        if seg.end < start or seg.start > end:
            continue
        for w in seg.words:
            if w.start >= start and w.end <= end:
                out.append(Word(start=w.start - start,
                                end=w.end - start,
                                text=w.text))
    return out


def _make_title_frame(size, text, font_path, font_size,
                      accent=(255, 214, 10)) -> Image.Image:
    W, H = size
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = (ImageFont.truetype(font_path, font_size)
            if font_path else ImageFont.load_default())

    # word-wrap to fit
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = (cur + " " + w).strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] > W * 0.85 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = test
    if cur:
        lines.append(cur)

    line_h = font_size + font_size // 3
    total_h = line_h * len(lines)
    y0 = int(H * 0.08)

    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        lw = bbox[2] - bbox[0]
        x = (W - lw) // 2
        y = y0 + i * line_h
        # background band
        draw.rounded_rectangle(
            [x - 20, y - 8, x + lw + 20, y + line_h - 4],
            radius=18, fill=(0, 0, 0, 180),
        )
        draw.text((x, y), line, font=font, fill=accent,
                  stroke_width=3, stroke_fill=(0, 0, 0))
    return img


def add_karaoke_captions(
    silent_vertical_path: str,
    original_video_path: str,
    segments: List[Segment],
    clip_start: float,
    clip_end: float,
    hook_title: str,
    output_path: str,
    title_duration: float = 2.2,
) -> str:
    """
    Overlay karaoke captions + hook title + original audio, write final MP4.
    `silent_vertical_path` comes from smart_crop_to_vertical (no audio yet).
    """
    video = VideoFileClip(silent_vertical_path)
    W, H = video.size
    font_path = _find_font(bold=True)
    caption_font_size = max(40, int(H * 0.045))
    title_font_size = max(56, int(H * 0.065))

    overlays = []

    # 1. Hook title (top)
    title_img = _make_title_frame((W, H), hook_title, font_path, title_font_size)
    title_clip = (ImageClip(np.array(title_img))
                  .set_duration(min(title_duration, video.duration))
                  .set_start(0))
    overlays.append(title_clip)

    # 2. Karaoke captions
    rel_words = _collect_words_in_range(segments, clip_start, clip_end)
    phrases = _group_words_into_phrases(rel_words, max_words=4, max_gap=0.7)

    for phrase in phrases:
        phrase_start = phrase[0].start
        phrase_end = phrase[-1].end
        texts = [w.text for w in phrase]
        # Render one ImageClip per word-highlight state
        for i, w in enumerate(phrase):
            frame = _make_caption_frame((W, H), texts, i,
                                        font_path, caption_font_size)
            duration = max(0.05, min(w.end, phrase_end) - w.start)
            ic = (ImageClip(np.array(frame))
                  .set_start(w.start)
                  .set_duration(duration))
            overlays.append(ic)

    # 3. Attach original audio (sliced to clip range)
    audio = AudioFileClip(original_video_path).subclip(clip_start, clip_end)
    video = video.set_audio(audio)

    final = CompositeVideoClip([video, *overlays], size=(W, H))
    final = final.set_duration(video.duration)

    final.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        fps=video.fps,
        preset="medium",
        threads=4,
        verbose=False,
        logger=None,
    )
    video.close()
    audio.close()
    final.close()
    return output_path

"""
End-to-end orchestration: one function, one long video → N vertical reels.
"""
from __future__ import annotations
import os
import json
import shutil
import tempfile
from dataclasses import asdict
from typing import Callable, List, Dict, Any
from moviepy.editor import VideoFileClip

from .transcribe import transcribe_video, segments_to_text
from .analyze import find_viral_moments, Clip, ScoreWeights
from .smart_crop import smart_crop_to_vertical
from .captions import add_karaoke_captions


def _extract_audio(video_path: str, out_path: str) -> str:
    """Extract mono 22.05 kHz WAV for librosa analysis."""
    with VideoFileClip(video_path) as v:
        v.audio.write_audiofile(out_path, fps=22050, nbytes=2,
                                codec="pcm_s16le",
                                verbose=False, logger=None)
    return out_path


def process_video(
    video_path: str,
    output_dir: str,
    num_clips: int = 5,
    min_clip_seconds: float = 25.0,
    max_clip_seconds: float = 60.0,
    whisper_model: str = "base",
    language: str | None = None,
    weights: ScoreWeights | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> Dict[str, Any]:
    """
    Full pipeline. Returns a dict with clip metadata and output file paths.

    progress_cb(message, pct_0_to_1) is called between stages for UI updates.
    """
    os.makedirs(output_dir, exist_ok=True)
    clips_dir = os.path.join(output_dir, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    def _p(msg, pct):
        if progress_cb:
            progress_cb(msg, pct)

    # -------- 1. Transcription -------------------------------------------
    _p("🎙️  Transcribing with Whisper…", 0.05)
    segments = transcribe_video(video_path, model_size=whisper_model,
                                language=language)
    transcript_text = segments_to_text(segments)
    with open(os.path.join(output_dir, "transcript.txt"), "w",
              encoding="utf-8") as f:
        f.write(transcript_text)
    with open(os.path.join(output_dir, "segments.json"), "w",
              encoding="utf-8") as f:
        json.dump([s.to_dict() for s in segments], f, indent=2)

    # -------- 2. Audio extraction ----------------------------------------
    _p("🎧  Analysing audio energy…", 0.30)
    tmp_audio = os.path.join(output_dir, "_audio.wav")
    _extract_audio(video_path, tmp_audio)

    # -------- 3. Viral-moment detection ----------------------------------
    _p("🔥  Scoring viral moments…", 0.45)
    viral_clips: List[Clip] = find_viral_moments(
        audio_path=tmp_audio,
        segments=segments,
        top_k=num_clips,
        min_clip_seconds=min_clip_seconds,
        max_clip_seconds=max_clip_seconds,
        weights=weights,
    )

    results = []
    for i, clip in enumerate(viral_clips, start=1):
        _p(f"🎬  Rendering clip {i}/{len(viral_clips)}…",
           0.5 + 0.45 * (i / max(1, len(viral_clips))))

        silent_out = os.path.join(clips_dir, f"clip_{i:02d}_silent.mp4")
        final_out = os.path.join(clips_dir, f"clip_{i:02d}.mp4")

        # 3a. Smart crop
        smart_crop_to_vertical(video_path, silent_out,
                               start=clip.start, end=clip.end)
        # 3b. Captions + audio mux
        add_karaoke_captions(
            silent_vertical_path=silent_out,
            original_video_path=video_path,
            segments=segments,
            clip_start=clip.start,
            clip_end=clip.end,
            hook_title=clip.hook_title,
            output_path=final_out,
        )
        try:
            os.remove(silent_out)
        except OSError:
            pass

        results.append({
            **clip.to_dict(),
            "file": os.path.relpath(final_out, output_dir),
        })

    # -------- 4. Save manifest -------------------------------------------
    manifest = {
        "source": os.path.basename(video_path),
        "num_clips": len(results),
        "clips": results,
    }
    with open(os.path.join(output_dir, "clips.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    try:
        os.remove(tmp_audio)
    except OSError:
        pass

    _p("✅  Done!", 1.0)
    return manifest

"""
Transcription module — uses faster-whisper locally (no API key needed).
Produces word-level timestamps required for karaoke captions.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
from faster_whisper import WhisperModel


@dataclass
class Word:
    start: float
    end: float
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: List[Word]
    avg_logprob: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "avg_logprob": self.avg_logprob,
            "words": [w.to_dict() for w in self.words],
        }


_MODEL_CACHE: Dict[str, WhisperModel] = {}


def _get_model(model_size: str = "base", device: str = "cpu",
               compute_type: str = "int8") -> WhisperModel:
    """Load a Whisper model, cached per size."""
    key = f"{model_size}-{device}-{compute_type}"
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = WhisperModel(
            model_size, device=device, compute_type=compute_type
        )
    return _MODEL_CACHE[key]


def transcribe_video(
    video_path: str,
    model_size: str = "base",
    language: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
) -> List[Segment]:
    """
    Transcribe a video file and return timestamped segments with word timings.

    Args:
        video_path: path to a video/audio file
        model_size: tiny | base | small | medium | large-v3
        language: language code (e.g. 'en') or None to auto-detect
        device: 'cpu' or 'cuda'
        compute_type: 'int8' (CPU-friendly) | 'float16' (GPU)

    Returns:
        List[Segment] with .words containing word-level timestamps.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    model = _get_model(model_size, device, compute_type)
    segments_iter, info = model.transcribe(
        video_path,
        language=language,
        word_timestamps=True,
        beam_size=5,
        vad_filter=True,             # skip silence
        vad_parameters={"min_silence_duration_ms": 500},
    )

    segments: List[Segment] = []
    for seg in segments_iter:
        words = [
            Word(start=w.start, end=w.end, text=w.word.strip())
            for w in (seg.words or [])
            if w.word and w.start is not None and w.end is not None
        ]
        segments.append(
            Segment(
                start=seg.start,
                end=seg.end,
                text=seg.text.strip(),
                words=words,
                avg_logprob=getattr(seg, "avg_logprob", 0.0) or 0.0,
            )
        )
    return segments


def segments_to_text(segments: List[Segment]) -> str:
    """Plain-text transcript."""
    return " ".join(s.text for s in segments).strip()

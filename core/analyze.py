"""
Hybrid Viral Moment Detection — 100% local, no paid APIs.

Scoring is a weighted combination of THREE signals:
  1. Audio Energy   (librosa RMS) — emotional peaks / passionate delivery
  2. Sentiment      (VADER)       — strong positive / negative language
  3. Hook Keywords  (rule-based)  — phrases that stop the scroll

Top-K non-overlapping windows are returned as ready-to-cut clips.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple
import numpy as np
import librosa
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .transcribe import Segment


# ---- Hook-phrase lexicon (feel free to extend) ---------------------------
HOOK_KEYWORDS = {
    # curiosity
    "secret", "truth", "nobody tells you", "hidden", "actually",
    "surprisingly", "you won't believe", "shocking", "revealed",
    # authority / insight
    "biggest mistake", "lesson", "realized", "learned the hard way",
    "what i wish", "turning point", "changed my life", "changed everything",
    # numbers / lists
    "three things", "two reasons", "one thing", "five steps", "number one",
    # emotional intensity
    "never", "always", "everyone", "no one", "the only", "must",
    "honestly", "literally", "insane", "crazy", "powerful",
    # storytelling markers
    "so i", "then i", "suddenly", "that's when", "the moment",
}

# ---- Configuration -------------------------------------------------------
@dataclass
class ScoreWeights:
    audio: float = 0.40
    sentiment: float = 0.30
    hooks: float = 0.30


@dataclass
class Clip:
    start: float
    end: float
    score: float
    text: str
    hook_title: str
    components: Dict[str, float] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "duration": round(self.duration, 2),
            "score": round(self.score, 4),
            "components": {k: round(v, 4) for k, v in self.components.items()},
            "hook_title": self.hook_title,
            "text": self.text,
        }


# ---- Helpers -------------------------------------------------------------
def _audio_energy_curve(audio_path: str, hop_seconds: float = 0.5
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (timestamps, normalized_rms) for the full audio track."""
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    hop_length = int(sr * hop_seconds)
    rms = librosa.feature.rms(y=y, frame_length=hop_length * 2,
                              hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)),
                                   sr=sr, hop_length=hop_length)
    # Normalize 0..1
    if rms.max() > 0:
        rms = (rms - rms.min()) / (rms.max() - rms.min() + 1e-9)
    return times, rms


def _segment_audio_score(seg: Segment, times: np.ndarray,
                         rms: np.ndarray) -> float:
    """Mean normalized RMS within the segment window."""
    mask = (times >= seg.start) & (times <= seg.end)
    if not mask.any():
        return 0.0
    return float(rms[mask].mean())


def _segment_sentiment_score(seg: Segment, analyzer: SentimentIntensityAnalyzer
                             ) -> float:
    """Absolute compound VADER score (strong emotion either direction)."""
    if not seg.text.strip():
        return 0.0
    return abs(analyzer.polarity_scores(seg.text)["compound"])


def _segment_hook_score(seg: Segment) -> float:
    """Fraction of hook keywords present, capped at 1.0."""
    text = seg.text.lower()
    hits = sum(1 for kw in HOOK_KEYWORDS if kw in text)
    # saturating curve: 1 hit ≈ 0.5, 3+ hits → 1.0
    return min(1.0, hits / 3.0 + (0.2 if hits > 0 else 0.0))


def _merge_into_windows(segments: List[Segment],
                        segment_scores: List[float],
                        min_clip: float = 20.0,
                        max_clip: float = 60.0) -> List[Clip]:
    """
    Build candidate clip windows by expanding around each segment until
    duration falls within [min_clip, max_clip]. Uses a greedy expansion
    that keeps the window centred on the high-score seed.
    """
    candidates: List[Clip] = []
    n = len(segments)
    for i, seed in enumerate(segments):
        left, right = i, i
        duration = seed.end - seed.start
        # Expand outward, preferring whichever neighbour keeps content dense
        while duration < min_clip and (left > 0 or right < n - 1):
            expand_left = left > 0
            expand_right = right < n - 1
            if expand_left and expand_right:
                # choose higher-scoring neighbour
                if segment_scores[left - 1] >= segment_scores[right + 1]:
                    left -= 1
                else:
                    right += 1
            elif expand_left:
                left -= 1
            else:
                right += 1
            duration = segments[right].end - segments[left].start
            if duration > max_clip:
                break

        if duration < min_clip * 0.6:       # too short even after expansion
            continue
        duration = min(duration, max_clip)
        start = segments[left].start
        end = min(start + duration, segments[right].end)

        window_scores = segment_scores[left:right + 1]
        avg_score = float(np.mean(window_scores)) if window_scores else 0.0
        text = " ".join(s.text for s in segments[left:right + 1])
        candidates.append(Clip(start=start, end=end, score=avg_score,
                               text=text, hook_title=""))
    return candidates


def _non_max_suppress(clips: List[Clip], iou_threshold: float = 0.3
                      ) -> List[Clip]:
    """Remove overlapping clips, keeping highest-scoring ones."""
    clips = sorted(clips, key=lambda c: c.score, reverse=True)
    kept: List[Clip] = []
    for c in clips:
        overlap = False
        for k in kept:
            inter = max(0.0, min(c.end, k.end) - max(c.start, k.start))
            union = max(c.end, k.end) - min(c.start, k.start)
            if union > 0 and inter / union > iou_threshold:
                overlap = True
                break
        if not overlap:
            kept.append(c)
    return kept


def _generate_hook_title(text: str, max_words: int = 9) -> str:
    """
    Lightweight hook-title generator (no LLM). Picks the most
    engaging short phrase from the clip text.
    """
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    if not sentences:
        return "You need to hear this"

    # Prefer sentences containing hook keywords
    scored = []
    for s in sentences:
        low = s.lower()
        hits = sum(1 for kw in HOOK_KEYWORDS if kw in low)
        scored.append((hits, len(s), s))
    scored.sort(key=lambda x: (-x[0], x[1]))       # more hooks, then shorter
    best = scored[0][2]

    words = best.split()
    if len(words) > max_words:
        best = " ".join(words[:max_words]) + "…"
    return best.strip().capitalize()


# ---- Public API ----------------------------------------------------------
def find_viral_moments(
    audio_path: str,
    segments: List[Segment],
    top_k: int = 6,
    min_clip_seconds: float = 25.0,
    max_clip_seconds: float = 60.0,
    weights: ScoreWeights | None = None,
) -> List[Clip]:
    """
    Main entry point. Returns top_k non-overlapping viral clip candidates
    sorted by combined score.
    """
    if not segments:
        return []
    weights = weights or ScoreWeights()

    # 1. Pre-compute per-segment component scores
    times, rms = _audio_energy_curve(audio_path)
    analyzer = SentimentIntensityAnalyzer()

    audio_scores, sent_scores, hook_scores = [], [], []
    for seg in segments:
        audio_scores.append(_segment_audio_score(seg, times, rms))
        sent_scores.append(_segment_sentiment_score(seg, analyzer))
        hook_scores.append(_segment_hook_score(seg))

    # Normalize audio (already 0..1), sentiment (0..1 via abs), hooks (0..1)
    audio_scores = np.array(audio_scores)
    sent_scores = np.array(sent_scores)
    hook_scores = np.array(hook_scores)

    combined = (
        weights.audio * audio_scores +
        weights.sentiment * sent_scores +
        weights.hooks * hook_scores
    )

    # 2. Expand each segment into a clip window
    candidates = _merge_into_windows(segments, combined.tolist(),
                                     min_clip=min_clip_seconds,
                                     max_clip=max_clip_seconds)

    # Attach component breakdowns (averaged across the window) + hook title
    for clip in candidates:
        # find which seed produced this clip (closest start match)
        idx = int(np.argmin([abs(s.start - clip.start) for s in segments]))
        clip.components = {
            "audio": float(audio_scores[idx]),
            "sentiment": float(sent_scores[idx]),
            "hooks": float(hook_scores[idx]),
        }
        clip.hook_title = _generate_hook_title(clip.text)

    # 3. Suppress overlaps, keep top_k
    kept = _non_max_suppress(candidates, iou_threshold=0.25)
    return kept[:top_k]

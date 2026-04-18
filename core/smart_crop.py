"""
Smart-Crop 16:9 → 9:16 with MediaPipe face tracking + EMA smoothing.
Keeps the speaker centred in the vertical frame with no jitter.
"""
from __future__ import annotations
import os
import cv2
import numpy as np
import mediapipe as mp
from typing import Optional


def _detect_face_centres(video_path: str, sample_fps: float = 5.0):
    """
    Run MediaPipe Face Detection at `sample_fps` and return a list of
    (timestamp_seconds, centre_x_normalised) — None when no face found.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_stride = max(1, int(round(src_fps / sample_fps)))

    detector = mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.4
    )

    samples = []                # list of (t_seconds, cx_norm_or_None)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.process(rgb)
            t = idx / src_fps
            if res.detections:
                # pick the largest face
                best = max(res.detections,
                           key=lambda d: d.location_data.relative_bounding_box.width
                                         * d.location_data.relative_bounding_box.height)
                bb = best.location_data.relative_bounding_box
                cx = bb.xmin + bb.width / 2.0
                samples.append((t, float(cx)))
            else:
                samples.append((t, None))
        idx += 1

    cap.release()
    detector.close()
    return samples, src_fps, total_frames


def _smooth_centres(samples, alpha: float = 0.15,
                    fallback: float = 0.5) -> list[tuple[float, float]]:
    """Fill gaps with last-known value then apply EMA smoothing."""
    last = fallback
    filled = []
    for t, cx in samples:
        if cx is None:
            cx = last
        else:
            last = cx
        filled.append((t, cx))

    # Exponential moving average
    smoothed = []
    ema = filled[0][1] if filled else fallback
    for t, cx in filled:
        ema = alpha * cx + (1 - alpha) * ema
        smoothed.append((t, ema))
    return smoothed


def _centre_at_time(smoothed, t: float, fallback: float = 0.5) -> float:
    """Linear-interp lookup into smoothed centre track."""
    if not smoothed:
        return fallback
    if t <= smoothed[0][0]:
        return smoothed[0][1]
    if t >= smoothed[-1][0]:
        return smoothed[-1][1]
    # binary search
    lo, hi = 0, len(smoothed) - 1
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if smoothed[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    t0, c0 = smoothed[lo]
    t1, c1 = smoothed[hi]
    frac = (t - t0) / (t1 - t0 + 1e-9)
    return c0 + frac * (c1 - c0)


def smart_crop_to_vertical(
    input_path: str,
    output_path: str,
    start: float,
    end: float,
    target_size: tuple[int, int] = (1080, 1920),   # 9:16
    sample_fps: float = 5.0,
    smoothing_alpha: float = 0.15,
) -> str:
    """
    Crop [start, end] of `input_path` to vertical 9:16 with speaker-centred
    dynamic crop, writing to `output_path` (no audio — merged later).
    """
    # 1. Analyse face track for the whole video once (cheap at 5fps)
    samples, src_fps, _ = _detect_face_centres(input_path, sample_fps=sample_fps)
    smoothed = _smooth_centres(samples, alpha=smoothing_alpha)

    # 2. Re-open for frame-accurate cropping
    cap = cv2.VideoCapture(input_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or src_fps

    # target 9:16 crop window dimensions inside source frame
    # we keep full source height, crop width = src_h * 9/16
    crop_w = int(round(src_h * target_size[0] / target_size[1]))
    crop_w = min(crop_w, src_w)
    crop_h = src_h

    # Seek to start
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    start_frame = int(round(start * fps))
    end_frame = int(round(end * fps))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, target_size)

    frame_idx = start_frame
    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        t = frame_idx / fps
        cx_norm = _centre_at_time(smoothed, t, fallback=0.5)
        cx_px = int(round(cx_norm * src_w))
        x0 = max(0, min(src_w - crop_w, cx_px - crop_w // 2))
        crop = frame[:, x0:x0 + crop_w]
        resized = cv2.resize(crop, target_size, interpolation=cv2.INTER_AREA)
        writer.write(resized)
        frame_idx += 1

    writer.release()
    cap.release()
    return output_path

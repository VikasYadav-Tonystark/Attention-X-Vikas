# 🎬 AttentionX — Automated Content Repurposing Engine

> Turn a **single mentorship session** into a **week's worth of viral Reels** — automatically.
> *Built for the AttentionX AI Hackathon (UnsaidTalks × Unstop, 2026).*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 The Problem

Mentors, educators and creators produce **hours of long-form content** (lectures, podcasts, workshops), but modern audiences consume in **60-second bursts**. Golden nuggets are buried in 60-minute videos, making them inaccessible.

Manually finding viral moments, reformatting 16:9 → 9:16, and hand-timing karaoke captions takes a full editor-day per video. **AttentionX does it in minutes.**

## ✨ What it does

Upload one long video → get back **5–10 ready-to-post vertical Reels**, each with:

| Feature | How |
|---|---|
| 🎧 **Viral-moment detection** | Hybrid scoring: audio RMS energy + VADER sentiment + hook-phrase density |
| 📱 **Smart-crop 16:9 → 9:16** | MediaPipe face detection + EMA-smoothed centre tracking |
| 💬 **Karaoke captions** | Word-level Whisper timestamps → per-word highlighted overlays |
| 🪝 **Hook titles** | Auto-generated scroll-stopping headlines burned into the top of the frame |
| 📦 **Bulk export** | Download each MP4 individually or the whole set as a ZIP |

## 🧠 How the viral-detection engine works

Most "clip finder" tools just ask an LLM "find the best parts". AttentionX uses a **hybrid 3-signal scorer** that works **100 % locally — no paid APIs needed**:

```
score = 0.40 × audio_energy        (librosa RMS, normalised 0–1)
      + 0.30 × sentiment_intensity (VADER |compound|)
      + 0.30 × hook_keyword_density (rule-based lexicon)
```

Top-scoring segments are expanded to 25–60 s windows, then **non-max-suppressed** to avoid overlaps. Weights are tunable in the UI for podcast-style vs. high-energy lecture content.

## 🏗️ Architecture

```
          ┌──────────────┐     ┌───────────────┐     ┌────────────────┐
Upload →  │  Whisper     │ →   │  Hybrid       │ →   │  Clip planner  │
 (MP4)    │ (faster-     │     │  Scorer       │     │  (NMS, top-K)  │
          │  whisper)    │     │ audio+sent+   │     └────────┬───────┘
          └──────────────┘     │  hooks        │              │
                               └───────────────┘              ▼
                                                    ┌────────────────────┐
                                                    │  MediaPipe face    │
                                                    │  tracker + EMA     │
                                                    │  (9:16 crop)       │
                                                    └─────────┬──────────┘
                                                              ▼
                                                    ┌────────────────────┐
                                                    │  PIL karaoke       │
                                                    │  overlay + hook    │
                                                    │  title + mux audio │
                                                    └─────────┬──────────┘
                                                              ▼
                                                     📱 Vertical Reels
```

## 🚀 Quick start

### Prerequisites
- Python 3.10+
- FFmpeg installed and on PATH (`ffmpeg -version` should work)

### Install
```bash
git clone https://github.com/<YOUR-USERNAME>/attentionx.git
cd attentionx
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501), upload a video, hit **🚀 Generate Reels**.

### First-run note
The first launch downloads the Whisper model (~140 MB for `base`). Later runs are cached.

## 🎛️ Configurable in the UI

- **Whisper size** — tiny / base / small / medium (accuracy vs speed)
- **Number of clips** — 1–10
- **Min / max duration** — 15–90 s
- **Scoring weights** — emphasise audio, sentiment, or hooks independently

## 📁 Project structure

```
attentionx/
├── app.py                  # Streamlit UI
├── core/
│   ├── transcribe.py       # faster-whisper wrapper (word timestamps)
│   ├── analyze.py          # Hybrid viral-moment scorer
│   ├── smart_crop.py       # MediaPipe face-tracking 9:16 cropper
│   ├── captions.py         # Karaoke overlay + hook title
│   └── pipeline.py         # End-to-end orchestrator
├── docs/                   # Pitch deck, architecture diagrams
├── requirements.txt
├── LICENSE
└── README.md
```

## 📊 Evaluation-criteria mapping

| Criterion | Weight | How AttentionX scores |
|---|---|---|
| **Impact** | 20% | Solves a real creator-economy pain; turns 1 video into a week of content |
| **Innovation** | 20% | Novel **hybrid 3-signal viral scorer** (audio + sentiment + hooks) — *not just "ask GPT"*; EMA-smoothed dynamic crop |
| **Technical Execution** | 20% | Modular Python, zero paid dependencies, runs offline, fully typed |
| **User Experience** | 25% | One-page Streamlit UI, real-time progress, tunable weights, one-click bulk ZIP export |
| **Presentation** | 15% | See `docs/pitch_deck.pdf` and the demo video below |

## 🎥 Demo video

👉 **[Watch the live demo on Google Drive](https://drive.google.com/REPLACE_WITH_YOUR_LINK)** *(3 min walkthrough)*

> Replace the link above with your uploaded screen recording before submission.

## 🌐 Live hosted demo *(optional bonus)*

Deploy to **Streamlit Community Cloud** in 2 minutes:

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), "New app", point it at `app.py`.
3. Add `packages.txt` containing just `ffmpeg` so the platform installs it.

A `packages.txt` is already included for convenience.

## 🧪 Ideas for extending

- Swap in a local LLM (Ollama + Llama 3) for smarter hook-title generation
- Multi-speaker diarisation with `pyannote-audio` to follow different faces per clip
- B-roll / stock-footage insertion at low-energy lulls
- Automatic A/B thumbnail generator using face-emotion peaks

## 🤝 Credits

Built with love using:
**[faster-whisper](https://github.com/SYSTRAN/faster-whisper)** ·
**[Librosa](https://librosa.org/)** ·
**[MediaPipe](https://developers.google.com/mediapipe)** ·
**[MoviePy](https://zulko.github.io/moviepy/)** ·
**[VADER](https://github.com/cjhutto/vaderSentiment)** ·
**[Streamlit](https://streamlit.io/)**

Problem statement by **[UnsaidTalks](https://www.unsaidtalks.com/)**.

## 📜 License

MIT — see [LICENSE](LICENSE).

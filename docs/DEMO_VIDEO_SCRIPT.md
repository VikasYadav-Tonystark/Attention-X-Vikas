# 🎥 AttentionX — Demo Video Script (3 minutes)

Target length: **2 min 45 s – 3 min 15 s**
Recommended tool: **OBS Studio** or **Loom** (1080p, system audio + mic)

---

## 🎬 Shot list & narration

### SHOT 1 — Hook (0:00 – 0:15)  *[screen: your face / webcam overlay]*
> *"Creators spend 3 hours producing a 60-minute podcast — and 6 more hours chopping it into shorts. What if one upload could give you a whole week of viral reels? Meet **AttentionX**."*

### SHOT 2 — The Problem (0:15 – 0:40) *[screen: PDF of problem statement OR whiteboard]*
> *"The AttentionX Hackathon problem: mentors create hour-long videos, but audiences consume in 60-second bursts. Manually finding viral moments, converting 16:9 to 9:16, and timing karaoke captions is painful."*
Show 3 animated bullet points:
- 🔍 Find viral moments manually
- 📱 Vertical cropping
- 💬 Caption timing

### SHOT 3 — The Solution Overview (0:40 – 1:00) *[screen: architecture diagram from docs/architecture.png]*
> *"AttentionX runs a **hybrid 3-signal viral-moment detector** — combining audio energy, sentiment intensity, and hook-phrase density — no paid APIs, all local."*

### SHOT 4 — LIVE DEMO: Upload (1:00 – 1:15) *[screen: Streamlit app]*
- Open the app
- Show the sidebar sliders
> *"One page. Upload any MP4 — a lecture, a podcast, a workshop."*
- Drag-and-drop a sample video
- Click **🚀 Generate Reels**

### SHOT 5 — LIVE DEMO: Processing (1:15 – 1:45) *[screen: progress bar animating]*
> *"First, **Whisper** transcribes with word-level timestamps. Then **Librosa** scans the audio RMS curve for emotional peaks. **VADER** scores sentiment intensity. A rule-based lexicon counts **hook phrases** like 'biggest mistake', 'the truth is'…"*
- Point at each progress message as it fires

### SHOT 6 — LIVE DEMO: Results grid (1:45 – 2:20) *[screen: final clips grid]*
> *"And here are the top 5 viral moments, already cropped to 9:16, karaoke-captioned, and titled with a scroll-stopping hook."*
- Play clip #1 — highlight the moving hook title + per-word yellow highlight
- Expand the "Score breakdown" — show audio/sentiment/hooks bars

### SHOT 7 — Smart-crop deep-dive (2:20 – 2:40) *[screen: split-view — original 16:9 vs output 9:16]*
> *"Notice how the frame **follows the speaker's face** — powered by MediaPipe face detection with an exponential moving average smoother, so there's no jitter."*

### SHOT 8 — Bulk download + Close (2:40 – 3:00)
- Click **📦 Download ALL reels**
> *"One click, one ZIP, a week of content ready to post to TikTok, Reels, or Shorts."*
> *"AttentionX — built in 48 hours, 100 % local, zero API costs. Source on GitHub, link in the description."*

---

## 🎙️ Recording tips
- **Speak at 1.1× your normal pace** to fit everything in 3 min
- **Zoom in** on the Streamlit UI so captions & clip cards are readable
- **Add lower-third chapters** in your editor for each shot
- Export **1080p 30fps**, upload to **Google Drive**, set sharing to **"Anyone with the link can view"**, paste the link into `README.md`

## 🎵 Royalty-free background music (optional)
- YouTube Audio Library → search "upbeat corporate" (volume at -24 dB)
- Or use Pixabay Music → "inspiring tech"

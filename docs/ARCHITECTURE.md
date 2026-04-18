# 🏗️  AttentionX Architecture

## End-to-end data flow

```
         ┌───────────────────────────────────────────────────┐
         │              long-form video (MP4)                │
         └──────────────────────┬────────────────────────────┘
                                ▼
               ┌────────────────────────────────┐
               │  1. Whisper (faster-whisper)   │
               │  • word-level timestamps       │
               │  • VAD-filtered segments       │
               └──────────────┬─────────────────┘
                              ▼
     ┌────────────────────────┬─────────────────────────────┐
     ▼                        ▼                             ▼
 ┌─────────┐          ┌─────────────────┐          ┌─────────────────┐
 │ Librosa │          │  VADER          │          │ Hook-keyword    │
 │  RMS    │          │  sentiment      │          │ lexicon match   │
 │ energy  │          │  |compound|     │          │  (rule-based)   │
 └────┬────┘          └────────┬────────┘          └────────┬────────┘
      └──────────┬─────────────┴────────────┬───────────────┘
                 ▼                          ▼
           ┌───────────────────────────────────────────┐
           │  2. Weighted combiner                     │
           │  score = 0.40·audio + 0.30·sent + 0.30·hk │
           └────────────────────┬──────────────────────┘
                                ▼
           ┌───────────────────────────────────────────┐
           │  3. Window expansion (25–60 s)            │
           │     + non-max suppression                 │
           └────────────────────┬──────────────────────┘
                                ▼
     ┌──────────────────────────┴────────────────────────┐
     ▼                                                   ▼
 ┌────────────────────────┐              ┌─────────────────────────┐
 │ 4. MediaPipe face      │              │ 4b. Hook-title generator│
 │    detector (5 fps)    │              │    (lexicon-weighted    │
 │  + EMA smoothing α=.15 │              │     sentence picker)    │
 └────────────┬───────────┘              └────────────┬────────────┘
              ▼                                       │
     ┌──────────────────────────┐                     │
     │ 5. Dynamic 9:16 cropper  │                     │
     │  (OpenCV VideoWriter)    │                     │
     └────────────┬─────────────┘                     │
                  └──────────────────┬────────────────┘
                                     ▼
                         ┌───────────────────────┐
                         │ 6. Karaoke captions   │
                         │   (PIL + MoviePy      │
                         │    per-word overlay)  │
                         └───────────┬───────────┘
                                     ▼
                         ┌───────────────────────┐
                         │ 7. Audio mux (AAC)    │
                         │    final MP4 output   │
                         └───────────┬───────────┘
                                     ▼
                            📱 Vertical Reels ZIP
```

## Design decisions

### Why a hybrid scorer and not "just call Gemini"?
- **Zero cost** and **zero latency** vs a cloud API
- **Deterministic & debuggable** — every score component is inspectable
- **Tunable** — the UI sliders let you re-balance live for different content types
- **Works offline** — can run on an air-gapped laptop

### Why MediaPipe + EMA (not centre-crop)?
A static centre-crop breaks the moment the speaker moves — common in on-stage workshops. EMA (α = 0.15) smooths out detector noise *without* introducing lag perceptible at 30 fps.

### Why Whisper locally (faster-whisper)?
`faster-whisper` uses CTranslate2 INT8 quantisation → **4× faster** than the reference OpenAI implementation on CPU, with identical quality. Word-timestamps are essential for karaoke captions.

## Performance (reference)
Measured on an M2 MacBook Air (8 GB, CPU only), `base` model:

| Stage                     | 10-min video |
|---------------------------|--------------|
| Transcription             | ~55 s        |
| Audio energy + scoring    | ~4 s         |
| Face track (5 fps sample) | ~25 s        |
| Per-clip render (45 s)    | ~35 s each   |
| **Total (5 clips)**       | **~4 min**   |

## Extension points
- Replace `_generate_hook_title` with a local LLM call (Ollama / Llama 3 8B)
- Add `pyannote-audio` speaker diarisation → per-speaker reels
- Plug in `SAM` for automatic B-roll cutouts
- Export also as `.srt` sidecar files for editor hand-off

"""
AttentionX — Streamlit front-end.
Run:  streamlit run app.py
"""
import os
import json
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from core.pipeline import process_video
from core.analyze import ScoreWeights


# ---------- Page config ---------------------------------------------------
st.set_page_config(
    page_title="AttentionX — Turn long videos into viral Reels",
    page_icon="🎬",
    layout="wide",
)

# ---------- Custom CSS ----------------------------------------------------
st.markdown(
    """
    <style>
      .big-title { font-size: 3rem; font-weight: 800;
                    background: linear-gradient(90deg,#FFD60A,#FF6B6B);
                    -webkit-background-clip: text; color: transparent; }
      .sub { color:#888; font-size:1.1rem; margin-top:-0.5rem;}
      .clip-card { border:1px solid #333; border-radius:14px;
                    padding:14px; margin-bottom:14px;
                    background:#0e1117; }
      .badge { display:inline-block; padding:2px 8px; border-radius:999px;
                background:#FFD60A; color:#111; font-weight:700;
                font-size:0.8rem; margin-right:6px;}
      .hook { font-size:1.15rem; font-weight:700; margin:6px 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="big-title">🎬 AttentionX</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub">Turn a <b>single mentorship session</b> into a '
    "<b>week's worth of viral Reels</b> — automatically.</div>",
    unsafe_allow_html=True,
)
st.markdown("")

# ---------- Sidebar config ------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    whisper_model = st.selectbox(
        "Whisper model",
        ["tiny", "base", "small", "medium"],
        index=1,
        help="Larger = more accurate but slower. Base is a great default.",
    )
    num_clips = st.slider("Number of clips", 1, 10, 5)
    min_dur = st.slider("Min clip duration (s)", 15, 45, 25)
    max_dur = st.slider("Max clip duration (s)", 30, 90, 60)
    st.markdown("---")
    st.markdown("**Scoring weights**")
    w_audio = st.slider("🎧 Audio energy",   0.0, 1.0, 0.40, 0.05)
    w_sent  = st.slider("💬 Sentiment",      0.0, 1.0, 0.30, 0.05)
    w_hook  = st.slider("🪝 Hook keywords",  0.0, 1.0, 0.30, 0.05)
    st.caption("Tip: boost 🪝 Hooks for podcast/advice content, "
               "boost 🎧 Audio for high-energy lectures.")

# ---------- Upload --------------------------------------------------------
uploaded = st.file_uploader(
    "📤 Upload a long-form video (MP4, MOV, MKV)",
    type=["mp4", "mov", "mkv", "webm"],
)

colA, colB = st.columns([3, 1])
with colB:
    go = st.button("🚀 Generate Reels", type="primary",
                   use_container_width=True, disabled=uploaded is None)

# ---------- Pipeline ------------------------------------------------------
if go and uploaded is not None:
    work_dir = tempfile.mkdtemp(prefix="attentionx_")
    in_path = os.path.join(work_dir, uploaded.name)
    with open(in_path, "wb") as f:
        f.write(uploaded.getbuffer())

    st.info(f"Working dir: `{work_dir}`")
    progress = st.progress(0.0, text="Starting…")
    status = st.empty()

    def cb(msg, pct):
        progress.progress(min(1.0, pct), text=msg)
        status.write(msg)

    try:
        manifest = process_video(
            video_path=in_path,
            output_dir=work_dir,
            num_clips=num_clips,
            min_clip_seconds=min_dur,
            max_clip_seconds=max_dur,
            whisper_model=whisper_model,
            weights=ScoreWeights(audio=w_audio,
                                 sentiment=w_sent,
                                 hooks=w_hook),
            progress_cb=cb,
        )
        st.session_state["manifest"] = manifest
        st.session_state["work_dir"] = work_dir
        st.success(f"✅  Generated {manifest['num_clips']} viral clips!")
    except Exception as e:
        st.error(f"Pipeline failed: {e}")
        raise

# ---------- Results -------------------------------------------------------
if "manifest" in st.session_state:
    manifest = st.session_state["manifest"]
    work_dir = st.session_state["work_dir"]

    st.subheader("🎯 Your Viral Reels")

    grid = st.columns(2)
    for i, clip in enumerate(manifest["clips"]):
        with grid[i % 2]:
            st.markdown('<div class="clip-card">', unsafe_allow_html=True)
            st.markdown(
                f'<span class="badge">#{i+1}</span>'
                f'<span class="badge">score {clip["score"]:.2f}</span>'
                f'<span class="badge">{clip["duration"]:.1f}s</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="hook">“{clip["hook_title"]}”</div>',
                        unsafe_allow_html=True)
            video_path = os.path.join(work_dir, clip["file"])
            if os.path.exists(video_path):
                st.video(video_path)
                with open(video_path, "rb") as f:
                    st.download_button(
                        "⬇️  Download MP4",
                        f,
                        file_name=f"reel_{i+1:02d}.mp4",
                        mime="video/mp4",
                        use_container_width=True,
                    )
            with st.expander("📊 Score breakdown & transcript"):
                st.json(clip["components"])
                st.caption(clip["text"])
            st.markdown("</div>", unsafe_allow_html=True)

    # Bulk download
    st.markdown("---")
    zip_path = os.path.join(work_dir, "all_reels.zip")
    if not os.path.exists(zip_path):
        shutil.make_archive(zip_path.replace(".zip", ""), "zip",
                            os.path.join(work_dir, "clips"))
    with open(zip_path, "rb") as f:
        st.download_button("📦  Download ALL reels (.zip)", f,
                           file_name="attentionx_reels.zip",
                           mime="application/zip",
                           use_container_width=True)

else:
    st.markdown("---")
    st.markdown("### 🧠 How it works")
    st.markdown(
        """
        1. **Transcribe** with Whisper (word-level timestamps)
        2. **Score every segment** with a hybrid signal:
           🎧 audio energy + 💬 sentiment + 🪝 hook-phrase density
        3. **Rank & deduplicate** → pick top-K viral moments
        4. **Smart-crop** 16:9 → 9:16 with MediaPipe face-tracking (+EMA smoothing)
        5. **Burn karaoke captions** and a **scroll-stopping hook title**
        6. **Export** ready-to-post vertical Reels
        """
    )

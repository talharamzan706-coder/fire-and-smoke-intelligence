"""Video Detection page for frame-by-frame fire and smoke analysis."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.sidebar import render_sidebar
from src.config import resolve_project_path
from src.inference.video_inference import run_video_inference
from src.utils.logging_utils import EventLogger
from src.utils.validation import SUPPORTED_VIDEO_EXTENSIONS, InputValidationError

st.set_page_config(page_title="Video Detection | Fire & Smoke", page_icon="🎥", layout="wide")
cfg, conf, iou, detector = render_sidebar()

st.title("🎥 Video Fire & Smoke Detection")
st.markdown(
    "Analyze recorded video clips frame-by-frame with configurable frame stride and consecutive-frame alert debouncing."
)

c_opt1, c_opt2, c_opt3 = st.columns(3)
frame_stride = c_opt1.number_input(
    "Frame Stride (process 1 in N frames)", min_value=1, max_value=15, value=cfg.video_frame_stride
)
max_frames = c_opt2.number_input(
    "Max Processed Frames", min_value=10, max_value=1200, value=min(300, cfg.max_video_frames), step=10
)
consecutive_frames = c_opt3.number_input(
    "Consecutive Frames for Alert", min_value=1, max_value=15, value=cfg.consecutive_frames
)

samples_dir = resolve_project_path("assets/samples")
sample_videos = (
    sorted(
        p for p in samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )
    if samples_dir.exists()
    else []
)

uploaded_video = st.file_uploader(
    "Upload a video file",
    type=["mp4", "avi", "mov", "mkv", "webm"],
)

use_sample = False
selected_sample: Path | None = None
if uploaded_video is None and sample_videos:
    selected_name = st.selectbox(
        "Or select a built-in demo video clip",
        options=[p.name for p in sample_videos],
    )
    if selected_name:
        selected_sample = samples_dir / selected_name
        use_sample = True

run_clicked = st.button("Run Video Analysis", type="primary", use_container_width=True)

if run_clicked:
    if detector is None:
        st.error("Cannot run video analysis without a loaded model checkpoint.")
    elif uploaded_video is None and selected_sample is None:
        st.warning("Please upload a video or choose a demo clip first.")
    else:
        progress_bar = st.progress(0.0, text="Starting video analysis...")
        status_text = st.empty()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_dir = Path(tmpdir)
                if uploaded_video is not None:
                    in_path = tmp_dir / uploaded_video.name
                    in_path.write_bytes(uploaded_video.getvalue())
                else:
                    in_path = selected_sample  # type: ignore[assignment]

                out_path = tmp_dir / f"annotated_{in_path.stem}.mp4"
                logger = EventLogger(cfg.event_log_csv)

                def _on_progress(frac: float, count: int) -> None:
                    progress_bar.progress(min(1.0, max(0.0, frac)), text=f"Processed {count} frames...")

                summary = run_video_inference(
                    detector=detector,
                    video_path=in_path,
                    output_path=out_path,
                    conf=conf,
                    iou=iou,
                    frame_stride=int(frame_stride),
                    max_frames=int(max_frames),
                    consecutive_frames=int(consecutive_frames),
                    event_logger=logger,
                    progress_callback=_on_progress,
                )
                progress_bar.progress(1.0, text="Video analysis completed.")
                status_text.success("Video processing finished successfully.")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Processed Frames", summary.processed_frames)
                m2.metric("Fire Detections", summary.fire_detections)
                m3.metric("Smoke Detections", summary.smoke_detections)
                m4.metric("Effective FPS", f"{summary.effective_fps:.1f} FPS")

                if out_path.exists():
                    video_bytes = out_path.read_bytes()
                    st.subheader("Annotated Video Output")
                    st.video(video_bytes)
                    st.download_button(
                        "Download Annotated Video (MP4)",
                        data=video_bytes,
                        file_name=f"annotated_{in_path.stem}.mp4",
                        mime="video/mp4",
                        use_container_width=True,
                    )

                if summary.frame_timeline:
                    st.subheader("Frame-by-Frame Detection Timeline")
                    tl_df = pd.DataFrame(summary.frame_timeline)
                    st.line_chart(
                        tl_df.set_index("timestamp_sec")[["fire_count", "smoke_count"]],
                        use_container_width=True,
                    )

                st.subheader("Triggered Advisory Alerts")
                if summary.alerts_triggered:
                    st.error(
                        f"{len(summary.alerts_triggered)} debounced alert(s) triggered across consecutive frames.",
                        icon="🚨",
                    )
                    st.dataframe(pd.DataFrame(summary.alerts_triggered), use_container_width=True, hide_index=True)
                else:
                    st.info("No sustained multi-frame alerts triggered.")
        except InputValidationError as exc:
            st.error(f"Video validation failed: {exc}")
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")

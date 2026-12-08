"""Image Detection page for the Fire & Smoke Detection System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.sidebar import render_sidebar
from app.components.visualizer import render_detection_summary
from src.config import resolve_project_path
from src.inference.image_inference import run_image_bytes_inference
from src.utils.logging_utils import EventLogger
from src.utils.validation import (
    SUPPORTED_IMAGE_EXTENSIONS,
    InputValidationError,
    validate_image_bytes,
)

st.set_page_config(page_title="Image Detection | Fire & Smoke", page_icon="🖼️", layout="wide")
cfg, conf, iou, detector = render_sidebar()

st.title("🖼️ Image Fire & Smoke Detection")
st.markdown("Upload an image or select a built-in sample image to detect visible fire and smoke regions.")

samples_dir = resolve_project_path("assets/samples")
sample_files = (
    sorted(
        p for p in samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if samples_dir.exists()
    else []
)

tab_upload, tab_sample = st.tabs(["Upload Image", "Built-in Sample Images"])
image_bytes: bytes | None = None
source_name = "sample.jpg"

with tab_upload:
    uploaded = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Supported formats: JPG, JPEG, PNG, BMP, WEBP.",
    )
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        source_name = uploaded.name

with tab_sample:
    if not sample_files:
        st.info("No built-in sample images found in `assets/samples/`.")
    else:
        chosen_name = st.selectbox(
            "Select a sample test image",
            options=[p.name for p in sample_files],
        )
        if chosen_name:
            chosen_path = samples_dir / chosen_name
            if image_bytes is None:
                image_bytes = chosen_path.read_bytes()
                source_name = chosen_name

log_events = st.checkbox("Log detections to Event History (`outputs/logs/events.csv`)", value=True)

if detector is None:
    st.error("Cannot run detection because no valid model checkpoint is loaded.")
elif image_bytes is not None:
    try:
        original_rgb = validate_image_bytes(image_bytes, filename=source_name, max_mb=cfg.max_upload_mb)
        with st.spinner("Running YOLO fire & smoke detection..."):
            result = run_image_bytes_inference(
                detector=detector,
                image_bytes=image_bytes,
                filename=source_name,
                conf=conf,
                iou=iou,
                max_mb=cfg.max_upload_mb,
            )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(original_rgb, use_container_width=True)
        with col2:
            st.subheader("Annotated Output")
            if result.annotated_rgb is not None:
                st.image(result.annotated_rgb, use_container_width=True)

        st.divider()
        render_detection_summary(result, key_prefix=Path(source_name).stem)

        if log_events and result.detections:
            logger = EventLogger(cfg.event_log_csv)
            for det in result.detections:
                logger.log_detection(
                    source_type="image",
                    source_name=source_name,
                    detected_class=det["class_name"],
                    confidence=det["confidence"],
                    bounding_box=det["bbox"],
                )
    except InputValidationError as exc:
        st.error(f"Input validation failed: {exc}")
    except Exception as exc:
        st.error(f"Inference error: {exc}")
else:
    st.info("Upload an image above to begin analysis.")

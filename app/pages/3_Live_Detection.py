"""Live Camera Detection page supporting browser camera and local OpenCV streams."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.sidebar import render_sidebar
from app.components.visualizer import render_detection_summary
from src.inference.camera_inference import (
    probe_local_camera,
    process_camera_frame,
    read_local_camera_frame,
)
from src.utils.logging_utils import EventLogger
from src.utils.validation import validate_image_bytes

st.set_page_config(page_title="Live Detection | Fire & Smoke", page_icon="📷", layout="wide")
cfg, conf, iou, detector = render_sidebar()

st.title("📷 Live Camera Fire & Smoke Detection")
st.markdown(
    "Capture frames from your browser camera (supported locally and on Streamlit Community Cloud) "
    "or stream directly from a local OpenCV webcam when running on your machine."
)

tab_browser, tab_local = st.tabs(["Browser Camera (Cloud & Local)", "Local OpenCV Webcam"])

with tab_browser:
    camera_photo = st.camera_input("Capture a frame from your webcam")
    if camera_photo is not None:
        if detector is None:
            st.error("Model checkpoint missing. Cannot analyze frame.")
        else:
            frame_rgb = validate_image_bytes(camera_photo.getvalue(), filename="camera.jpg")
            result = process_camera_frame(detector, frame_rgb, conf=conf, iou=iou)
            col_a, col_b = st.columns(2)
            col_a.subheader("Captured Frame")
            col_a.image(frame_rgb, use_container_width=True)
            col_b.subheader("Detected Regions")
            if result.annotated_rgb is not None:
                col_b.image(result.annotated_rgb, use_container_width=True)
            render_detection_summary(result, key_prefix="browser_cam")

            if result.detections:
                logger = EventLogger(cfg.event_log_csv)
                for det in result.detections:
                    logger.log_detection(
                        source_type="browser_camera",
                        source_name="webcam",
                        detected_class=det["class_name"],
                        confidence=det["confidence"],
                        bounding_box=det["bbox"],
                    )

with tab_local:
    cam_index = st.number_input("Camera Device Index", min_value=0, max_value=5, value=0)
    if st.button("Check Local Camera Availability"):
        if probe_local_camera(int(cam_index)):
            st.success(f"Camera index {int(cam_index)} is available.")
        else:
            st.warning(
                "No local OpenCV camera was detected. Note that hosted cloud containers "
                "(like Streamlit Community Cloud) do not have physical webcam access; use the "
                "**Browser Camera** tab instead."
            )

    if "local_cam_running" not in st.session_state:
        st.session_state.local_cam_running = False

    b1, b2 = st.columns(2)
    if b1.button("Start Local Stream", type="primary", use_container_width=True):
        st.session_state.local_cam_running = True
    if b2.button("Stop Local Stream", use_container_width=True):
        st.session_state.local_cam_running = False

    if st.session_state.local_cam_running:
        if detector is None:
            st.error("Model checkpoint not loaded.")
            st.session_state.local_cam_running = False
        elif not probe_local_camera(int(cam_index)):
            st.error("Local OpenCV camera could not be opened. Stopping stream.")
            st.session_state.local_cam_running = False
        else:
            frame_slot = st.empty()
            info_slot = st.empty()
            for _ in range(30):
                if not st.session_state.local_cam_running:
                    break
                frame_rgb = read_local_camera_frame(int(cam_index))
                if frame_rgb is None:
                    info_slot.warning("Failed to read frame from camera.")
                    break
                res = process_camera_frame(detector, frame_rgb, conf=conf, iou=iou)
                if res.annotated_rgb is not None:
                    frame_slot.image(res.annotated_rgb, use_container_width=True)
                info_slot.info(
                    f"Fire: {res.counts.get('fire', 0)} | Smoke: {res.counts.get('smoke', 0)} | "
                    f"Latency: {res.inference_time_ms:.1f} ms"
                )
                time.sleep(0.05)

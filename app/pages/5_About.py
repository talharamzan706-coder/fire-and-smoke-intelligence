"""About, Dataset Documentation, Limitations, and Safety Notice page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.metrics import load_json_if_exists
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="About & Docs | Fire & Smoke", page_icon="📘", layout="wide")
cfg, conf, iou, detector = render_sidebar()

st.title("📘 About & Technical Documentation")

eda_summary = load_json_if_exists("outputs/eda_summary.json")
dataset_meta = load_json_if_exists("outputs/dataset_metadata.json")

st.subheader("Project Objectives")
st.markdown(
    """
    - Detect and localize visible **fire** (`class 0`) and **smoke** (`class 1`) in images, videos, and camera streams.
    - Clean, deduplicate, validate, and split real-world visual fire/smoke data without data leakage.
    - Train and compare transfer-learning YOLO detectors under consistent split and evaluation protocols.
    - Provide an interactive, production-ready Streamlit dashboard with advisory event logging.
    """
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Dataset Summary")
    st.markdown(
        f"""
        - **Source:** {dataset_meta.get("source_name", "D-Fire (YOLO Fire & Smoke Dataset)")}
        - **Reference:** {dataset_meta.get("source_url", "https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire")}
        - **Total Curated Images:** {eda_summary.get("total_images", "N/A")}
        - **Splits:** {eda_summary.get("splits", {})}
        - **Class Annotations:** {eda_summary.get("class_counts", {})}
        """
    )

with col2:
    st.subheader("Model & Technology Stack")
    st.markdown(
        f"""
        - **Primary Architecture:** {cfg.architecture} (Ultralytics YOLO)
        - **Deep Learning Backend:** PyTorch (CPU-compatible deployment)
        - **Vision & Processing:** OpenCV, Pillow, NumPy
        - **Interactive Frontend:** Streamlit
        - **Active Checkpoint:** `{cfg.model_path.name}`
        """
    )

st.divider()
st.subheader("Known Limitations & Risk Management")
st.markdown(
    """
    1. Detects **visual patterns**, not heat, temperature, toxic gas, or invisible combustion.
    2. Smoke can visually resemble fog, clouds, steam, dust, or industrial emissions.
    3. Small, distant, occluded, or low-resolution flames/smoke may be missed.
    4. Lighting, reflections, sunsets, and camera angles can influence false positives.
    5. A confidence score is a model output, **not** a guaranteed probability of fire.
    """
)

st.error(
    "**Safety Disclaimer:** This software is a research and visual monitoring prototype. "
    "It is **not** a certified fire alarm or life-safety device. Keep certified smoke detectors, "
    "fire suppression systems, and trained personnel in place.",
    icon="⚠️",
)

"""Shared sidebar controls and model loader for Streamlit pages."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppSettings, load_settings
from src.inference.detector import FireSmokeDetector, ModelLoadError


@st.cache_resource(show_spinner="Loading YOLO detection model...")
def get_cached_detector(model_path_str: str, device: str) -> FireSmokeDetector:
    """Cache the loaded YOLO model across Streamlit reruns."""
    return FireSmokeDetector(model_path=model_path_str, device=device)


def render_sidebar(settings: AppSettings | None = None) -> tuple[AppSettings, float, float, FireSmokeDetector | None]:
    """Render shared sidebar settings and return active parameters + detector."""
    cfg = settings or load_settings()

    with st.sidebar:
        st.markdown("## 🔥 Detection Controls")
        conf = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(cfg.confidence_threshold),
            step=0.05,
            help="Minimum prediction confidence required to display a bounding box.",
        )
        iou = st.slider(
            "NMS IoU Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(cfg.iou_threshold),
            step=0.05,
            help="Overlap threshold used during Non-Maximum Suppression.",
        )

        st.divider()
        st.markdown("### 🧠 Model Status")
        detector: FireSmokeDetector | None = None
        target_path = cfg.model_path if cfg.model_path.exists() else cfg.fallback_model_path
        if target_path.exists():
            try:
                detector = get_cached_detector(str(target_path), cfg.device)
                st.success(f"Ready: `{target_path.name}` ({detector.device.upper()})")
                st.caption(f"Classes: `0: fire`, `1: smoke` • Input: `{cfg.image_size}px`")
            except ModelLoadError as exc:
                st.error(str(exc))
        else:
            st.error("Model checkpoint missing (`models/best.pt`).")

        st.divider()
        st.warning(
            "**Advisory Prototype Only**: Not a certified fire alarm or life-safety device. "
            "Always maintain certified fire detection systems.",
            icon="⚠️",
        )

    return cfg, conf, iou, detector

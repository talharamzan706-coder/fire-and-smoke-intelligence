"""Shared result visualization widgets for Streamlit pages."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image

from src.inference.detector import DetectionResult


def image_array_to_png_bytes(image_rgb) -> bytes:
    """Encode an RGB numpy image array as downloadable PNG bytes."""
    buf = BytesIO()
    Image.fromarray(image_rgb).save(buf, format="PNG")
    return buf.getvalue()


def render_detection_summary(result: DetectionResult, key_prefix: str = "det") -> None:
    """Render KPI metrics, status banner, and bounding-box table."""
    fire_cnt = result.counts.get("fire", 0)
    smoke_cnt = result.counts.get("smoke", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fire Detections", fire_cnt)
    c2.metric("Smoke Detections", smoke_cnt)
    c3.metric("Total Objects", result.total_detections)
    c4.metric("Inference Time", f"{result.inference_time_ms:.1f} ms")

    if result.has_alert:
        detected_labels = ", ".join(
            sorted({d["class_name"].upper() for d in result.detections})
        )
        st.error(
            f"Advisory Alert: Potential **{detected_labels}** detected "
            f"({result.total_detections} region(s)).",
            icon="🚨",
        )
    else:
        st.success("No fire or smoke detected above the selected confidence threshold.", icon="✅")

    if result.detections:
        rows = [
            {
                "Class": d["class_name"],
                "Confidence": round(float(d["confidence"]), 4),
                "x1": round(d["bbox"][0], 1),
                "y1": round(d["bbox"][1], 1),
                "x2": round(d["bbox"][2], 1),
                "y2": round(d["bbox"][3], 1),
            }
            for d in sorted(result.detections, key=lambda x: x["confidence"], reverse=True)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if result.annotated_rgb is not None:
        png_bytes = image_array_to_png_bytes(result.annotated_rgb)
        st.download_button(
            label="Download Annotated Image (PNG)",
            data=png_bytes,
            file_name=f"{key_prefix}_annotated.png",
            mime="image/png",
            use_container_width=True,
        )

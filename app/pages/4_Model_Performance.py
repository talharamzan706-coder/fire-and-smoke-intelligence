"""Model Performance, Comparison, and EDA Visualization page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.metrics import get_experiments_dataframe, load_json_if_exists
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Model Performance | Fire & Smoke", page_icon="📊", layout="wide")
cfg, conf, iou, detector = render_sidebar()

st.title("📊 Model Performance & Exploratory Data Analysis")
st.markdown(
    "Measured evaluation metrics on the held-out **test** split, model comparison, training diagnostics, and dataset EDA."
)

metrics_data = load_json_if_exists(cfg.metrics_json)
exp_df = get_experiments_dataframe(cfg.metrics_json)

st.subheader("1. Object Detection Model Comparison (Same Test Split)")
if exp_df.empty:
    st.info("No evaluation metrics recorded yet (`outputs/metrics_summary.json`).")
else:
    st.dataframe(exp_df, use_container_width=True, hide_index=True)

    experiments = metrics_data.get("experiments", [])
    per_class_rows = []
    for exp in experiments:
        for cls_name, stats in exp.get("per_class", {}).items():
            per_class_rows.append(
                {
                    "Model": exp.get("model_label"),
                    "Class": cls_name,
                    "Precision": stats.get("precision", 0.0),
                    "Recall": stats.get("recall", 0.0),
                    "F1-Score": stats.get("f1", 0.0),
                    "mAP@0.5": stats.get("map50", 0.0),
                    "mAP@0.5:0.95": stats.get("map50_95", 0.0),
                }
            )
    if per_class_rows:
        st.subheader("2. Per-Class Test Metrics (`fire` vs `smoke`)")
        st.dataframe(pd.DataFrame(per_class_rows), use_container_width=True, hide_index=True)

st.divider()
st.subheader("3. Training & Evaluation Curves")
charts_dir = cfg.charts_dir
chart_candidates = [
    ("Training Curves (YOLO11n)", charts_dir / "yolo11n_results.png"),
    ("Training Curves (YOLOv8n)", charts_dir / "yolov8n_results.png"),
    ("Confusion Matrix (YOLO11n Test)", charts_dir / "yolo11n_confusion_matrix.png"),
    ("Confusion Matrix (YOLOv8n Test)", charts_dir / "yolov8n_confusion_matrix.png"),
    ("Precision-Recall Curve (YOLO11n Test)", charts_dir / "yolo11n_pr_curve.png"),
    ("Sample Test Predictions", charts_dir / "test_predictions_grid.png"),
]
available_eval_charts = [(title, p) for title, p in chart_candidates if p.exists()]
if available_eval_charts:
    cols = st.columns(2)
    for idx, (title, p) in enumerate(available_eval_charts):
        with cols[idx % 2]:
            st.markdown(f"**{title}**")
            st.image(str(p), use_container_width=True)
else:
    st.info("Training and evaluation diagnostic charts will appear here after evaluation completes.")

st.divider()
st.subheader("4. Exploratory Data Analysis (EDA)")
eda_summary = load_json_if_exists("outputs/eda_summary.json")
if eda_summary:
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Images", eda_summary.get("total_images", 0))
    e2.metric("Total Annotations", eda_summary.get("total_annotations", 0))
    e3.metric("Negative Images", eda_summary.get("negative_images", 0))
    e4.metric("Avg Boxes / Image", eda_summary.get("avg_objects_per_image", 0.0))

eda_charts = [
    ("Split Distribution", charts_dir / "eda_split_distribution.png"),
    ("Class Distribution", charts_dir / "eda_class_distribution.png"),
    ("Image Dimensions", charts_dir / "eda_image_dimensions.png"),
    ("Bounding Box Sizes", charts_dir / "eda_bbox_distribution.png"),
    ("Box Center Spatial Heatmap", charts_dir / "eda_bbox_center_heatmap.png"),
    ("Annotated Samples", charts_dir / "eda_sample_annotations.png"),
]
available_eda = [(title, p) for title, p in eda_charts if p.exists()]
if available_eda:
    cols = st.columns(2)
    for idx, (title, p) in enumerate(available_eda):
        with cols[idx % 2]:
            st.markdown(f"**{title}**")
            st.image(str(p), use_container_width=True)

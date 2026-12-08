"""Loaders and formatters for EDA and model evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import resolve_project_path


def load_json_if_exists(path: str | Path) -> dict[str, Any]:
    """Load a JSON file if present, otherwise return an empty dictionary."""
    target = resolve_project_path(path)
    if not target.exists():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def get_experiments_dataframe(metrics_path: str | Path = "outputs/metrics_summary.json") -> pd.DataFrame:
    """Return evaluated experiment rows as a clean DataFrame."""
    data = load_json_if_exists(metrics_path)
    experiments = data.get("experiments", [])
    if not experiments:
        return pd.DataFrame()
    rows = []
    for exp in experiments:
        rows.append(
            {
                "Model": exp.get("model_label", "Unknown"),
                "Image Size": exp.get("imgsz", "-"),
                "Precision": exp.get("precision", 0.0),
                "Recall": exp.get("recall", 0.0),
                "F1-Score": exp.get("f1", 0.0),
                "mAP@0.5": exp.get("map50", 0.0),
                "mAP@0.5:0.95": exp.get("map50_95", 0.0),
                "Latency (ms)": exp.get("avg_inference_ms", 0.0),
                "FPS": exp.get("fps", 0.0),
            }
        )
    return pd.DataFrame(rows)

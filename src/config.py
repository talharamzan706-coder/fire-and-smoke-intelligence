"""Configuration loading and project path resolution utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_DATA_YAML_PATH = PROJECT_ROOT / "config" / "data.yaml"

CLASS_NAMES: dict[int, str] = {0: "fire", 1: "smoke"}
CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "fire": (255, 75, 43),
    "smoke": (148, 163, 184),
}


@dataclass(frozen=True)
class AppSettings:
    """Typed container for application runtime configuration."""

    project_name: str
    version: str
    model_path: Path
    fallback_model_path: Path
    architecture: str
    confidence_threshold: float
    iou_threshold: float
    image_size: int
    class_names: dict[int, str]
    device: str
    video_frame_stride: int
    max_video_frames: int
    max_upload_mb: int
    alerts_enabled: bool
    consecutive_frames: int
    cooldown_seconds: int
    dataset_dir: Path
    outputs_dir: Path
    logs_dir: Path
    charts_dir: Path
    predictions_dir: Path
    event_log_csv: Path
    metrics_json: Path


def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve a relative path against the repository root."""
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file safely and return a dictionary."""
    target = resolve_project_path(path)
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")
    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {target}")
    return data


def load_settings(path: str | Path = DEFAULT_SETTINGS_PATH) -> AppSettings:
    """Load and validate application settings from settings.yaml."""
    raw = load_yaml(path)
    project_cfg = raw.get("project", {})
    model_cfg = raw.get("model", {})
    classes_cfg = raw.get("classes", CLASS_NAMES)
    inference_cfg = raw.get("inference", {})
    alerts_cfg = raw.get("alerts", {})
    paths_cfg = raw.get("paths", {})

    parsed_classes = {int(k): str(v) for k, v in classes_cfg.items()}

    return AppSettings(
        project_name=str(project_cfg.get("name", "Fire & Smoke Detection System")),
        version=str(project_cfg.get("version", "1.0.0")),
        model_path=resolve_project_path(model_cfg.get("path", "models/best.pt")),
        fallback_model_path=resolve_project_path(
            model_cfg.get("fallback_path", "models/yolo11n_fire_smoke.pt")
        ),
        architecture=str(model_cfg.get("architecture", "YOLO11n")),
        confidence_threshold=float(model_cfg.get("confidence_threshold", 0.35)),
        iou_threshold=float(model_cfg.get("iou_threshold", 0.45)),
        image_size=int(model_cfg.get("image_size", 640)),
        class_names=parsed_classes,
        device=str(inference_cfg.get("device", "auto")),
        video_frame_stride=int(inference_cfg.get("video_frame_stride", 2)),
        max_video_frames=int(inference_cfg.get("max_video_frames", 600)),
        max_upload_mb=int(inference_cfg.get("max_upload_mb", 200)),
        alerts_enabled=bool(alerts_cfg.get("enabled", True)),
        consecutive_frames=int(alerts_cfg.get("consecutive_frames", 3)),
        cooldown_seconds=int(alerts_cfg.get("cooldown_seconds", 5)),
        dataset_dir=resolve_project_path(paths_cfg.get("dataset_dir", "dataset")),
        outputs_dir=resolve_project_path(paths_cfg.get("outputs_dir", "outputs")),
        logs_dir=resolve_project_path(paths_cfg.get("logs_dir", "outputs/logs")),
        charts_dir=resolve_project_path(paths_cfg.get("charts_dir", "outputs/charts")),
        predictions_dir=resolve_project_path(
            paths_cfg.get("predictions_dir", "outputs/predictions")
        ),
        event_log_csv=resolve_project_path(
            paths_cfg.get("event_log_csv", "outputs/logs/events.csv")
        ),
        metrics_json=resolve_project_path(
            paths_cfg.get("metrics_json", "outputs/metrics_summary.json")
        ),
    )

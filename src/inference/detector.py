"""Core YOLO fire and smoke detector wrapper."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

from src.config import CLASS_NAMES, AppSettings, load_settings
from src.utils.visualization import draw_detections


class ModelLoadError(FileNotFoundError):
    """Raised when the configured detection model checkpoint cannot be loaded."""


@dataclass
class DetectionResult:
    """Structured inference result for a single image or video frame."""

    detections: list[dict[str, Any]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=lambda: {"fire": 0, "smoke": 0})
    inference_time_ms: float = 0.0
    annotated_rgb: np.ndarray | None = None

    @property
    def total_detections(self) -> int:
        return len(self.detections)

    @property
    def has_alert(self) -> bool:
        return self.total_detections > 0


def resolve_device(device_pref: str = "auto") -> str:
    """Resolve inference device based on availability and preference."""
    if device_pref != "auto":
        return device_pref
    return "0" if torch.cuda.is_available() else "cpu"


def resolve_model_path(
    model_path: str | Path | None = None,
    settings: AppSettings | None = None,
) -> Path:
    """Locate a valid model checkpoint from explicit path or settings."""
    cfg = settings or load_settings()
    candidates: list[Path] = []
    if model_path is not None:
        candidates.append(Path(model_path))
    candidates.extend([cfg.model_path, cfg.fallback_model_path])

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    searched = ", ".join(str(p) for p in candidates)
    raise ModelLoadError(
        f"No trained model checkpoint found. Checked: {searched}. "
        "Train or place a valid .pt checkpoint at models/best.pt."
    )


class FireSmokeDetector:
    """Wrapper around Ultralytics YOLO for standardized fire & smoke inference."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        settings: AppSettings | None = None,
        device: str | None = None,
    ):
        self.settings = settings or load_settings()
        self.model_path = resolve_model_path(model_path, self.settings)
        self.device = resolve_device(device or self.settings.device)
        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLO weights from '{self.model_path}': {exc}"
            ) from exc

    def _normalize_class(self, class_id: int, raw_names: dict[int, str]) -> tuple[int, str]:
        raw_label = str(raw_names.get(class_id, CLASS_NAMES.get(class_id, f"class_{class_id}"))).strip().lower()
        if "fire" in raw_label or "flame" in raw_label:
            return 0, "fire"
        if "smoke" in raw_label:
            return 1, "smoke"
        if class_id in CLASS_NAMES:
            return class_id, CLASS_NAMES[class_id]
        return class_id, raw_label

    def predict(
        self,
        image_rgb: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        annotate: bool = True,
    ) -> DetectionResult:
        """Run detection on an RGB numpy array and return structured predictions."""
        conf_thresh = self.settings.confidence_threshold if conf is None else float(conf)
        iou_thresh = self.settings.iou_threshold if iou is None else float(iou)
        image_size = self.settings.image_size if imgsz is None else int(imgsz)

        start = time.perf_counter()
        results = self.model.predict(
            source=image_rgb,
            conf=conf_thresh,
            iou=iou_thresh,
            imgsz=image_size,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        detections: list[dict[str, Any]] = []
        counts = {"fire": 0, "smoke": 0}

        if results:
            res = results[0]
            raw_names = getattr(res, "names", None) or getattr(self.model, "names", CLASS_NAMES)
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                cls_list = boxes.cls.cpu().tolist()

                for xyxy, score, raw_cls in zip(xyxy_list, conf_list, cls_list):
                    norm_id, norm_name = self._normalize_class(int(raw_cls), raw_names)
                    detections.append(
                        {
                            "class_id": norm_id,
                            "class_name": norm_name,
                            "confidence": float(score),
                            "bbox": [float(v) for v in xyxy],
                        }
                    )
                    counts[norm_name] = counts.get(norm_name, 0) + 1

        annotated = draw_detections(image_rgb, detections) if annotate else None
        return DetectionResult(
            detections=detections,
            counts=counts,
            inference_time_ms=elapsed_ms,
            annotated_rgb=annotated,
        )

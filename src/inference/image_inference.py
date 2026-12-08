"""Image inference pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2

from src.inference.detector import DetectionResult, FireSmokeDetector
from src.utils.validation import validate_image_bytes, validate_image_file


def run_image_bytes_inference(
    detector: FireSmokeDetector,
    image_bytes: bytes,
    filename: str = "uploaded.jpg",
    conf: float | None = None,
    iou: float | None = None,
    imgsz: int | None = None,
    max_mb: int = 200,
) -> DetectionResult:
    """Validate uploaded image bytes and run fire/smoke detection."""
    image_rgb = validate_image_bytes(image_bytes, filename=filename, max_mb=max_mb)
    return detector.predict(image_rgb, conf=conf, iou=iou, imgsz=imgsz, annotate=True)


def run_image_file_inference(
    detector: FireSmokeDetector,
    image_path: str | Path,
    output_path: str | Path | None = None,
    conf: float | None = None,
    iou: float | None = None,
    imgsz: int | None = None,
) -> DetectionResult:
    """Validate an image on disk, run detection, and optionally save annotated output."""
    image_rgb = validate_image_file(image_path)
    result = detector.predict(image_rgb, conf=conf, iou=iou, imgsz=imgsz, annotate=True)

    if output_path is not None and result.annotated_rgb is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        bgr = cv2.cvtColor(result.annotated_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_file), bgr)

    return result

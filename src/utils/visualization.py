"""Bounding-box rendering and visual annotation helpers."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from src.config import CLASS_COLORS_RGB


def draw_detections(
    image_rgb: np.ndarray,
    detections: Sequence[dict],
    show_confidence: bool = True,
    line_thickness: int | None = None,
) -> np.ndarray:
    """Draw bounding boxes and readable class labels on an RGB image copy."""
    annotated = image_rgb.copy()
    height, width = annotated.shape[:2]
    thickness = line_thickness or max(2, int(round(0.0028 * (height + width))))
    font_scale = max(0.45, min(1.0, (height + width) / 2200.0))

    for det in detections:
        class_name = str(det.get("class_name", "unknown")).lower()
        confidence = float(det.get("confidence", 0.0))
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        color = CLASS_COLORS_RGB.get(class_name, (56, 189, 248))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = (
            f"{class_name.upper()} {confidence:.2f}"
            if show_confidence
            else class_name.upper()
        )
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_top = max(0, y1 - text_h - baseline - 8)
        label_bottom = max(text_h + baseline + 8, y1)
        label_right = min(width - 1, x1 + text_w + 10)

        cv2.rectangle(
            annotated,
            (x1, label_top),
            (label_right, label_bottom),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 5, label_bottom - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return annotated

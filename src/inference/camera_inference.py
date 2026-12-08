"""Live camera and browser snapshot inference utilities."""

from __future__ import annotations

import cv2
import numpy as np

from src.inference.detector import DetectionResult, FireSmokeDetector


def probe_local_camera(camera_index: int = 0) -> bool:
    """Check whether a local OpenCV camera device is available."""
    cap = cv2.VideoCapture(camera_index)
    try:
        if not cap.isOpened():
            return False
        ok, frame = cap.read()
        return bool(ok and frame is not None)
    finally:
        cap.release()


def read_local_camera_frame(camera_index: int = 0) -> np.ndarray | None:
    """Capture a single RGB frame from a local camera device."""
    cap = cv2.VideoCapture(camera_index)
    try:
        if not cap.isOpened():
            return None
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            return None
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def process_camera_frame(
    detector: FireSmokeDetector,
    frame_rgb: np.ndarray,
    conf: float | None = None,
    iou: float | None = None,
) -> DetectionResult:
    """Run detection on a captured RGB camera frame."""
    return detector.predict(frame_rgb, conf=conf, iou=iou, annotate=True)

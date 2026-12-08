"""Input validation utilities for images, videos, and model artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class InputValidationError(ValueError):
    """Raised when an uploaded image, video, or model path fails validation."""


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata extracted from a validated video file."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float


def validate_image_bytes(
    data: bytes,
    filename: str = "image.jpg",
    max_mb: int = 200,
) -> np.ndarray:
    """Validate raw image bytes and decode them as an RGB numpy array."""
    if not data:
        raise InputValidationError(f"Uploaded image '{filename}' is empty.")

    if len(data) > max_mb * 1024 * 1024:
        raise InputValidationError(
            f"Image '{filename}' exceeds the {max_mb} MB upload limit."
        )

    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        raise InputValidationError(
            f"Unsupported image extension '{suffix}'. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
        )

    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
        with Image.open(BytesIO(data)) as img:
            rgb_img = img.convert("RGB")
            array = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputValidationError(
            f"Image '{filename}' is corrupted or unreadable: {exc}"
        ) from exc

    if array.ndim != 3 or array.shape[0] == 0 or array.shape[1] == 0:
        raise InputValidationError(f"Image '{filename}' has invalid dimensions.")

    return array


def validate_image_file(path: str | Path, max_mb: int = 200) -> np.ndarray:
    """Read and validate an image file from disk as an RGB numpy array."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise InputValidationError(f"Image file not found: {file_path}")
    return validate_image_bytes(
        file_path.read_bytes(), filename=file_path.name, max_mb=max_mb
    )


def validate_video_file(path: str | Path, max_mb: int = 200) -> VideoMetadata:
    """Validate that a video file exists, has a supported extension, and is readable."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise InputValidationError(f"Video file not found: {file_path}")

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise InputValidationError(f"Video file '{file_path.name}' is empty.")
    if size_bytes > max_mb * 1024 * 1024:
        raise InputValidationError(
            f"Video '{file_path.name}' exceeds the {max_mb} MB limit."
        )

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise InputValidationError(
            f"Unsupported video extension '{suffix}'. Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
        )

    cap = cv2.VideoCapture(str(file_path))
    try:
        if not cap.isOpened():
            raise InputValidationError(f"Unable to open video file '{file_path.name}'.")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None or width <= 0 or height <= 0:
            raise InputValidationError(
                f"Video '{file_path.name}' contains no readable frames."
            )
    finally:
        cap.release()

    effective_fps = fps if fps > 0 else 24.0
    duration = frame_count / effective_fps if frame_count > 0 else 0.0
    return VideoMetadata(
        width=width,
        height=height,
        fps=effective_fps,
        frame_count=frame_count,
        duration_seconds=duration,
    )

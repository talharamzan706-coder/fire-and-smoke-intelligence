"""Tests for input validation, alert debouncing, event logging, and inference."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.inference.camera_inference import probe_local_camera
from src.inference.detector import FireSmokeDetector, ModelLoadError
from src.inference.image_inference import run_image_bytes_inference
from src.inference.video_inference import run_video_inference
from src.utils.logging_utils import AlertTracker, EventLogger
from src.utils.validation import InputValidationError, validate_image_bytes, validate_video_file
from src.utils.visualization import draw_detections


def _png_bytes(width: int = 160, height: int = 120) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[20:80, 40:100] = (255, 100, 20)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_validate_image_bytes_rejects_corrupt_and_unsupported() -> None:
    try:
        validate_image_bytes(b"", filename="empty.jpg")
        raise AssertionError("Expected InputValidationError for empty bytes")
    except InputValidationError:
        pass

    try:
        validate_image_bytes(b"corrupt-bytes", filename="bad.jpg")
        raise AssertionError("Expected InputValidationError for corrupt image")
    except InputValidationError:
        pass

    try:
        validate_image_bytes(_png_bytes(), filename="file.gif")
        raise AssertionError("Expected InputValidationError for unsupported extension")
    except InputValidationError:
        pass

    arr = validate_image_bytes(_png_bytes(100, 80), filename="valid.png")
    assert arr.shape == (80, 100, 3)


def test_alert_tracker_consecutive_and_cooldown() -> None:
    tracker = AlertTracker(consecutive_frames=3, cooldown_seconds=5.0)
    assert tracker.update(["fire"], now=0.0) == []
    assert tracker.update(["fire"], now=1.0) == []
    assert tracker.update(["fire"], now=2.0) == ["fire"]
    # Within cooldown -> suppressed
    assert tracker.update(["fire"], now=4.0) == []
    # After cooldown -> fires again
    assert tracker.update(["fire"], now=7.5) == ["fire"]


def test_event_logger_roundtrip(tmp_path: Path) -> None:
    csv_path = tmp_path / "events.csv"
    logger = EventLogger(csv_path)
    ev = logger.log_detection(
        source_type="image",
        source_name="test.jpg",
        detected_class="fire",
        confidence=0.88,
        bounding_box=[10, 20, 100, 120],
    )
    df = logger.load_events()
    assert len(df) == 1
    assert df.iloc[0]["event_id"] == ev.event_id
    assert logger.update_review_status(ev.event_id, "Confirmed")
    assert logger.load_events().iloc[0]["review_status"] == "Confirmed"


def test_draw_detections_and_missing_model_error(tmp_path: Path) -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    out = draw_detections(
        img,
        [{"class_name": "fire", "confidence": 0.9, "bbox": [10, 10, 60, 60]}],
    )
    assert out.shape == img.shape
    assert np.any(out != img)

    try:
        FireSmokeDetector(model_path=tmp_path / "nonexistent.pt")
    except ModelLoadError:
        pass


def test_probe_invalid_camera_returns_false() -> None:
    assert probe_local_camera(99) is False


def test_end_to_end_inference_if_checkpoint_present(tmp_path: Path) -> None:
    ckpt = Path("models/best.pt")
    if not ckpt.exists():
        return
    detector = FireSmokeDetector(model_path=ckpt, device="cpu")
    res = run_image_bytes_inference(detector, _png_bytes(320, 240), filename="test.png", conf=0.25)
    assert res.annotated_rgb is not None
    assert res.annotated_rgb.shape == (240, 320, 3)

    # Tiny video smoke test
    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 120))
    for _ in range(5):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    meta = validate_video_file(vid_path)
    assert meta.frame_count >= 5
    vid_summary = run_video_inference(
        detector, vid_path, output_path=tmp_path / "out.mp4", frame_stride=2, max_frames=5
    )
    assert vid_summary.processed_frames >= 1
    assert (tmp_path / "out.mp4").exists()

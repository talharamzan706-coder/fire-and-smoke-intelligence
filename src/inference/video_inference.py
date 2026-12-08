"""Video inference pipeline with frame striding and alert debouncing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from src.inference.detector import FireSmokeDetector
from src.utils.logging_utils import AlertTracker, EventLogger
from src.utils.validation import VideoMetadata, validate_video_file


@dataclass
class VideoInferenceSummary:
    """Aggregated statistics from processing a video."""

    metadata: VideoMetadata
    processed_frames: int
    total_frames_read: int
    fire_detections: int
    smoke_detections: int
    frames_with_detections: int
    average_inference_ms: float
    effective_fps: float
    output_video_path: Path | None = None
    alerts_triggered: list[dict] = field(default_factory=list)
    frame_timeline: list[dict] = field(default_factory=list)


def _create_video_writer(
    output_path: Path, fps: float, width: int, height: int
) -> cv2.VideoWriter:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Failed to initialize video writer for {output_path}")


def run_video_inference(
    detector: FireSmokeDetector,
    video_path: str | Path,
    output_path: str | Path | None = None,
    conf: float | None = None,
    iou: float | None = None,
    frame_stride: int = 2,
    max_frames: int = 600,
    consecutive_frames: int = 3,
    event_logger: EventLogger | None = None,
    progress_callback: Callable[[float, int], None] | None = None,
) -> VideoInferenceSummary:
    """Process a video file frame-by-frame and return detections + annotated video."""
    src_path = Path(video_path)
    meta = validate_video_file(src_path, max_mb=detector.settings.max_upload_mb)
    stride = max(1, int(frame_stride))

    cap = cv2.VideoCapture(str(src_path))
    writer: cv2.VideoWriter | None = None
    out_file = Path(output_path) if output_path is not None else None

    if out_file is not None:
        out_fps = max(1.0, meta.fps / stride)
        writer = _create_video_writer(out_file, out_fps, meta.width, meta.height)

    tracker = AlertTracker(
        consecutive_frames=consecutive_frames,
        cooldown_seconds=detector.settings.cooldown_seconds,
    )

    total_read = 0
    processed = 0
    fire_total = 0
    smoke_total = 0
    frames_with_hits = 0
    inference_times: list[float] = []
    alerts: list[dict] = []
    timeline: list[dict] = []

    try:
        while processed < max_frames:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            total_read += 1

            if (total_read - 1) % stride != 0:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = detector.predict(frame_rgb, conf=conf, iou=iou, annotate=True)
            processed += 1
            inference_times.append(result.inference_time_ms)

            fire_count = result.counts.get("fire", 0)
            smoke_count = result.counts.get("smoke", 0)
            fire_total += fire_count
            smoke_total += smoke_count
            if result.total_detections > 0:
                frames_with_hits += 1

            timestamp_sec = (total_read - 1) / meta.fps
            timeline.append(
                {
                    "frame_index": total_read - 1,
                    "timestamp_sec": round(timestamp_sec, 2),
                    "fire_count": fire_count,
                    "smoke_count": smoke_count,
                    "inference_ms": round(result.inference_time_ms, 2),
                }
            )

            triggered = tracker.update(
                [d["class_name"] for d in result.detections],
                now=timestamp_sec,
            )
            for cls_name in triggered:
                matching = [
                    d for d in result.detections if d["class_name"] == cls_name
                ]
                top_det = max(matching, key=lambda d: d["confidence"])
                alert_entry = {
                    "frame_index": total_read - 1,
                    "timestamp_sec": round(timestamp_sec, 2),
                    "class_name": cls_name,
                    "confidence": round(top_det["confidence"], 4),
                    "bbox": top_det["bbox"],
                }
                alerts.append(alert_entry)
                if event_logger is not None:
                    event_logger.log_detection(
                        source_type="video",
                        source_name=src_path.name,
                        detected_class=cls_name,
                        confidence=top_det["confidence"],
                        bounding_box=top_det["bbox"],
                    )

            if writer is not None and result.annotated_rgb is not None:
                annotated_bgr = cv2.cvtColor(result.annotated_rgb, cv2.COLOR_RGB2BGR)
                writer.write(annotated_bgr)

            if progress_callback is not None:
                denom = min(meta.frame_count, max_frames * stride) if meta.frame_count > 0 else max_frames * stride
                progress_callback(min(1.0, total_read / max(1, denom)), processed)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    avg_ms = sum(inference_times) / len(inference_times) if inference_times else 0.0
    eff_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return VideoInferenceSummary(
        metadata=meta,
        processed_frames=processed,
        total_frames_read=total_read,
        fire_detections=fire_total,
        smoke_detections=smoke_total,
        frames_with_detections=frames_with_hits,
        average_inference_ms=avg_ms,
        effective_fps=eff_fps,
        output_video_path=out_file,
        alerts_triggered=alerts,
        frame_timeline=timeline,
    )

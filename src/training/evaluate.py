"""Test-split evaluation and benchmark latency measurement."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import CLASS_NAMES, resolve_project_path
from src.utils.validation import SUPPORTED_IMAGE_EXTENSIONS


def evaluate_model_on_test(
    weights_path: str | Path,
    model_label: str,
    data_yaml: str | Path = "config/data.yaml",
    imgsz: int = 416,
    conf: float = 0.25,
    device: str = "cpu",
    save_dir: str | Path = "runs/eval",
) -> dict:
    """Evaluate a YOLO checkpoint on the untouched test split and benchmark speed."""
    ckpt = resolve_project_path(weights_path)
    data_path = resolve_project_path(data_yaml)
    eval_project = resolve_project_path(save_dir)

    model = YOLO(str(ckpt))
    val_res = model.val(
        data=str(data_path),
        split="test",
        imgsz=imgsz,
        conf=conf,
        device=device,
        project=str(eval_project),
        name=model_label,
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    precision = float(val_res.box.mp)
    recall = float(val_res.box.mr)
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)

    per_class = {}
    for cls_idx, cls_name in CLASS_NAMES.items():
        if hasattr(val_res.box, "class_result") and cls_idx < len(val_res.box.ap_class_index):
            p_c, r_c, ap50_c, ap_c = val_res.box.class_result(cls_idx)
            f1_c = (2.0 * p_c * r_c) / (p_c + r_c) if (p_c + r_c) > 0 else 0.0
            per_class[cls_name] = {
                "precision": round(float(p_c), 4),
                "recall": round(float(r_c), 4),
                "f1": round(float(f1_c), 4),
                "map50": round(float(ap50_c), 4),
                "map50_95": round(float(ap_c), 4),
            }

    # Measure genuine CPU/GPU inference latency across test images
    test_images_dir = resolve_project_path("dataset/images/test")
    sample_images = sorted(
        p
        for p in test_images_dir.glob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )[:30]
    latencies_ms: list[float] = []
    for img_path in sample_images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        model.predict(rgb, imgsz=imgsz, conf=conf, device=device, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "model_label": model_label,
        "weights_path": str(ckpt),
        "imgsz": imgsz,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "per_class": per_class,
        "avg_inference_ms": round(avg_ms, 2),
        "fps": round(fps, 2),
        "eval_dir": str(Path(getattr(val_res, "save_dir", eval_project / model_label))),
    }


def save_metrics_summary(
    experiments: list[dict],
    output_json: str | Path = "outputs/metrics_summary.json",
) -> Path:
    """Persist evaluated model metrics and comparison summary to JSON."""
    out_path = resolve_project_path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"experiments": experiments}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path

"""YOLO transfer-learning training script for fire and smoke object detection."""

from __future__ import annotations

import json
import platform
import shutil
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

from src.config import resolve_project_path


def train_yolo_model(
    model_weights: str = "yolo11n.pt",
    data_yaml: str | Path = "config/data.yaml",
    run_name: str = "yolo11n_fire_smoke",
    epochs: int = 12,
    imgsz: int = 416,
    batch: int = 16,
    patience: int = 6,
    seed: int = 42,
    lr0: float = 0.01,
    device: str = "cpu",
    project_dir: str | Path = "runs/fire_smoke",
) -> dict:
    """Fine-tune a pretrained YOLO checkpoint on the Fire & Smoke dataset."""
    data_path = resolve_project_path(data_yaml)
    out_project = resolve_project_path(project_dir)

    start = time.perf_counter()
    model = YOLO(model_weights)
    results = model.train(
        data=str(data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        seed=seed,
        lr0=lr0,
        device=device,
        project=str(out_project),
        name=run_name,
        exist_ok=True,
        workers=0,
        cache="ram",
        plots=True,
        verbose=True,
    )
    elapsed_sec = time.perf_counter() - start

    save_dir = Path(getattr(results, "save_dir", out_project / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"

    metadata = {
        "run_name": run_name,
        "pretrained_weights": model_weights,
        "data_yaml": str(data_path),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "seed": seed,
        "lr0": lr0,
        "device": device,
        "training_seconds": round(elapsed_sec, 2),
        "save_dir": str(save_dir),
        "best_checkpoint": str(best_pt) if best_pt.exists() else None,
        "last_checkpoint": str(last_pt) if last_pt.exists() else None,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "os": platform.platform(),
        },
    }
    (save_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def promote_best_checkpoint(best_pt: str | Path, dest_path: str | Path = "models/best.pt") -> Path:
    """Copy a validated best.pt checkpoint into models/best.pt."""
    src = Path(best_pt)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint not found: {src}")
    dst = resolve_project_path(dest_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst

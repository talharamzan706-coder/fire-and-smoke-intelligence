"""Train and compare YOLO11n vs YOLOv8n on the same split, then generate evaluation assets."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings, resolve_project_path
from src.inference.detector import FireSmokeDetector
from src.training.evaluate import evaluate_model_on_test, save_metrics_summary
from src.training.train import promote_best_checkpoint, train_yolo_model


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _generate_test_prediction_grid(
    weights_path: Path, test_images_dir: Path, out_path: Path, sample_count: int = 6
) -> None:
    detector = FireSmokeDetector(model_path=weights_path, device="cpu")
    image_files = sorted(
        p for p in test_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_files:
        return

    rng = np.random.default_rng(42)
    indices = rng.choice(len(image_files), size=min(sample_count, len(image_files)), replace=False)
    selected = [image_files[i] for i in indices]

    cols = 3
    rows = (len(selected) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.2 * rows))
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, img_path in zip(axes_flat, selected):
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        res = detector.predict(rgb, conf=0.30, imgsz=320, annotate=True)
        ax.imshow(res.annotated_rgb if res.annotated_rgb is not None else rgb)
        title = (
            f"{img_path.name[:18]} | fire:{res.counts.get('fire', 0)} "
            f"smoke:{res.counts.get('smoke', 0)}"
        )
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(selected):]:
        ax.axis("off")

    fig.suptitle("Sample Predictions on Held-Out Test Images", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _create_bundled_samples(
    weights_path: Path, test_images_dir: Path, samples_dir: Path
) -> None:
    """Copy a few real test images and build a short demo MP4 clip for the Streamlit app."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    detector = FireSmokeDetector(model_path=weights_path, device="cpu")
    candidates = sorted(
        p for p in test_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    fire_imgs: list[Path] = []
    smoke_imgs: list[Path] = []
    other_imgs: list[Path] = []
    for img_path in candidates:
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        res = detector.predict(rgb, conf=0.30, imgsz=320, annotate=False)
        if res.counts.get("fire", 0) > 0:
            fire_imgs.append(img_path)
        elif res.counts.get("smoke", 0) > 0:
            smoke_imgs.append(img_path)
        else:
            other_imgs.append(img_path)
        if len(fire_imgs) >= 4 and len(smoke_imgs) >= 4 and len(other_imgs) >= 2:
            break

    chosen = (fire_imgs[:2] + smoke_imgs[:2] + other_imgs[:1]) or candidates[:4]
    for idx, p in enumerate(chosen, start=1):
        shutil.copy2(p, samples_dir / f"sample_{idx:02d}{p.suffix.lower()}")

    # Create a short 640x480 demo MP4 from real fire/smoke test images (repeated smoothly)
    video_imgs = (fire_imgs[:4] + smoke_imgs[:4]) or candidates[:6]
    if video_imgs:
        clip_path = samples_dir / "demo_fire_smoke.mp4"
        writer = cv2.VideoWriter(
            str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (640, 480)
        )
        for p in video_imgs:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            resized = cv2.resize(bgr, (640, 480))
            for _ in range(4):
                writer.write(resized)
        writer.release()


def main() -> None:
    cfg = load_settings()
    data_yaml = resolve_project_path("config/data.yaml")

    experiments_cfg = [
        ("YOLO11n", "yolo11n.pt", "yolo11n_fire_smoke"),
        ("YOLOv8n", "yolov8n.pt", "yolov8n_fire_smoke"),
    ]

    eval_results: list[dict] = []
    run_metadata_map: dict[str, dict] = {}

    for label, weights, run_name in experiments_cfg:
        print(f"=== Training {label} ({weights}) ===")
        train_meta = train_yolo_model(
            model_weights=weights,
            data_yaml=data_yaml,
            run_name=run_name,
            epochs=6,
            imgsz=320,
            batch=16,
            patience=4,
            seed=42,
            device="cpu",
        )
        run_metadata_map[label] = train_meta
        best_ckpt = train_meta["best_checkpoint"]
        if not best_ckpt:
            raise RuntimeError(f"Training did not produce best.pt for {label}")

        print(f"=== Evaluating {label} on untouched test split ===")
        ev = evaluate_model_on_test(
            weights_path=best_ckpt,
            model_label=label,
            data_yaml=data_yaml,
            imgsz=320,
            conf=0.25,
            device="cpu",
        )
        ev["epochs"] = train_meta["epochs"]
        ev["training_seconds"] = train_meta["training_seconds"]
        ev["pretrained_weights"] = weights
        eval_results.append(ev)
        print(f"{label} test results:", json.dumps(ev, indent=2))

    # Select best model by mAP@0.5 (tie-break by mAP@0.5:0.95)
    winner = max(eval_results, key=lambda x: (x["map50"], x["map50_95"]))
    promoted_path = promote_best_checkpoint(winner["weights_path"], "models/best.pt")
    print(f"Promoted winner '{winner['model_label']}' to {promoted_path}")

    save_metrics_summary(eval_results, cfg.metrics_json)

    # Copy key training & eval charts into outputs/charts/ for Streamlit & docs
    for label, _, _ in experiments_cfg:
        prefix = label.lower()
        train_dir = Path(run_metadata_map[label]["save_dir"])
        eval_dir = Path(next(e["eval_dir"] for e in eval_results if e["model_label"] == label))
        _copy_if_exists(train_dir / "results.png", cfg.charts_dir / f"{prefix}_results.png")
        _copy_if_exists(eval_dir / "confusion_matrix.png", cfg.charts_dir / f"{prefix}_confusion_matrix.png")
        _copy_if_exists(eval_dir / "BoxPR_curve.png", cfg.charts_dir / f"{prefix}_pr_curve.png")

    test_img_dir = cfg.dataset_dir / "images" / "test"
    _generate_test_prediction_grid(promoted_path, test_img_dir, cfg.charts_dir / "test_predictions_grid.png")
    _create_bundled_samples(promoted_path, test_img_dir, resolve_project_path("assets/samples"))
    print("All experiments, charts, and bundled app samples generated.")


if __name__ == "__main__":
    main()

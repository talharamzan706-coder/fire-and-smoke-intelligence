"""Exploratory Data Analysis (EDA) and chart generation for YOLO fire/smoke datasets."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from src.config import CLASS_COLORS_RGB, CLASS_NAMES
from src.utils.validation import SUPPORTED_IMAGE_EXTENSIONS
from src.utils.visualization import draw_detections


def run_eda(
    dataset_dir: str | Path,
    charts_dir: str | Path,
    summary_output_path: str | Path | None = None,
) -> dict:
    """Compute dataset statistics and generate EDA visualization charts."""
    root = Path(dataset_dir)
    out_charts = Path(charts_dir)
    out_charts.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="darkgrid")
    image_rows: list[dict] = []
    box_rows: list[dict] = []

    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.exists():
            continue

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            with Image.open(img_path) as im:
                width, height = im.size

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes: list[tuple[int, float, float, float, float]] = []
            if lbl_path.exists():
                text = lbl_path.read_text(encoding="utf-8", errors="replace").strip()
                for line in text.splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls_id = int(parts[0])
                        xc, yc, bw, bh = (float(v) for v in parts[1:])
                        boxes.append((cls_id, xc, yc, bw, bh))
                        box_rows.append(
                            {
                                "split": split,
                                "image": img_path.name,
                                "class_id": cls_id,
                                "class_name": CLASS_NAMES.get(cls_id, f"class_{cls_id}"),
                                "x_center": xc,
                                "y_center": yc,
                                "width_norm": bw,
                                "height_norm": bh,
                                "area_norm": bw * bh,
                            }
                        )

            image_rows.append(
                {
                    "split": split,
                    "path": str(img_path),
                    "width": width,
                    "height": height,
                    "num_objects": len(boxes),
                    "is_negative": len(boxes) == 0,
                }
            )

    img_df = pd.DataFrame(image_rows)
    box_df = pd.DataFrame(box_rows)

    summary = {
        "total_images": int(len(img_df)),
        "splits": img_df["split"].value_counts().to_dict() if not img_df.empty else {},
        "negative_images": int(img_df["is_negative"].sum()) if not img_df.empty else 0,
        "total_annotations": int(len(box_df)),
        "class_counts": box_df["class_name"].value_counts().to_dict() if not box_df.empty else {},
        "avg_objects_per_image": round(float(img_df["num_objects"].mean()), 3) if not img_df.empty else 0.0,
        "image_width_mean": round(float(img_df["width"].mean()), 1) if not img_df.empty else 0.0,
        "image_height_mean": round(float(img_df["height"].mean()), 1) if not img_df.empty else 0.0,
    }

    if not img_df.empty:
        _plot_split_distribution(img_df, out_charts / "eda_split_distribution.png")
        _plot_image_dimensions(img_df, out_charts / "eda_image_dimensions.png")
        _plot_sample_grid(img_df, root, out_charts / "eda_sample_annotations.png")

    if not box_df.empty:
        _plot_class_distribution(box_df, out_charts / "eda_class_distribution.png")
        _plot_bbox_distribution(box_df, out_charts / "eda_bbox_distribution.png")
        _plot_center_heatmap(box_df, out_charts / "eda_bbox_center_heatmap.png")

    if summary_output_path is not None:
        out_json = Path(summary_output_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def _plot_split_distribution(img_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    order = [s for s in ("train", "val", "test") if s in img_df["split"].unique()]
    sns.countplot(data=img_df, x="split", order=order, hue="is_negative", ax=ax, palette="Set2")
    ax.set_title("Dataset Split Distribution (Positive vs Negative Samples)")
    ax.set_xlabel("Split")
    ax.set_ylabel("Image Count")
    ax.legend(title="Negative Sample", labels=["Contains Fire/Smoke", "Background Only"])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_class_distribution(box_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    order = [s for s in ("train", "val", "test") if s in box_df["split"].unique()]
    palette = {
        "fire": tuple(c / 255.0 for c in CLASS_COLORS_RGB["fire"]),
        "smoke": tuple(c / 255.0 for c in CLASS_COLORS_RGB["smoke"]),
    }
    sns.countplot(
        data=box_df,
        x="split",
        order=order,
        hue="class_name",
        ax=ax,
        palette=palette,
    )
    ax.set_title("Bounding Box Annotations by Class & Split")
    ax.set_xlabel("Split")
    ax.set_ylabel("Annotation Count")
    ax.legend(title="Class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_image_dimensions(img_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(img_df["width"], bins=20, ax=axes[0], color="#FF5722", kde=True)
    axes[0].set_title("Image Width Distribution (px)")
    sns.histplot(img_df["height"], bins=20, ax=axes[1], color="#607D8B", kde=True)
    axes[1].set_title("Image Height Distribution (px)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_bbox_distribution(box_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(data=box_df, x="width_norm", hue="class_name", bins=25, ax=axes[0], element="step")
    axes[0].set_title("Normalized Bounding Box Width")
    sns.histplot(data=box_df, x="area_norm", hue="class_name", bins=25, ax=axes[1], element="step")
    axes[1].set_title("Normalized Bounding Box Area")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_center_heatmap(box_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    hb = ax.hexbin(
        box_df["x_center"],
        1.0 - box_df["y_center"],
        gridsize=20,
        cmap="inferno",
        mincnt=1,
    )
    fig.colorbar(hb, ax=ax, label="Box Center Frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Spatial Heatmap of Bounding Box Centers")
    ax.set_xlabel("Normalized X Center")
    ax.set_ylabel("Normalized Y (Top=1, Bottom=0)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sample_grid(img_df: pd.DataFrame, dataset_root: Path, out_path: Path) -> None:
    pos_df = img_df[~img_df["is_negative"]]
    sample_df = pos_df.sample(n=min(6, len(pos_df)), random_state=42) if not pos_df.empty else img_df.head(6)
    n = len(sample_df)
    if n == 0:
        return
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.8 * rows))
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, (_, row) in zip(axes_flat, sample_df.iterrows()):
        img_path = Path(row["path"])
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]
        lbl_path = dataset_root / "labels" / row["split"] / f"{img_path.stem}.txt"
        dets = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = (float(v) for v in parts[1:])
                    x1 = (xc - bw / 2) * w
                    y1 = (yc - bh / 2) * h
                    x2 = (xc + bw / 2) * w
                    y2 = (yc + bh / 2) * h
                    dets.append(
                        {
                            "class_name": CLASS_NAMES.get(cls_id, str(cls_id)),
                            "confidence": 1.0,
                            "bbox": [x1, y1, x2, y2],
                        }
                    )
        annotated = draw_detections(rgb, dets, show_confidence=False)
        ax.imshow(annotated)
        ax.set_title(f"{row['split']}: {img_path.name[:22]}", fontsize=9)
        ax.axis("off")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Ground-Truth Annotated Samples (Fire & Smoke)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

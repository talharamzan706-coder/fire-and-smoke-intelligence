"""End-to-end dataset download, cleaning, splitting, validation, and EDA runner."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings, resolve_project_path
from src.data.clean_dataset import clean_yolo_pair_directory
from src.data.download_dataset import download_curated_dataset
from src.data.eda import run_eda
from src.data.split_dataset import split_yolo_dataset
from src.data.validate_labels import validate_yolo_labels


def main() -> None:
    cfg = load_settings()
    raw_dir = resolve_project_path("dataset_raw")

    print("[1/5] Downloading curated dataset sample from Hugging Face...")
    meta = download_curated_dataset(
        raw_dir=raw_dir,
        max_images=650,
        seed=42,
        metadata_path=cfg.outputs_dir / "dataset_metadata.json",
    )
    print("Downloaded:", meta["downloaded_sample_images"], "images.")

    print("[2/5] Running cleaning & quality control...")
    cleaning_report = clean_yolo_pair_directory(
        images_dir=raw_dir / "images",
        labels_dir=raw_dir / "labels",
        min_size=32,
        remove_duplicates=True,
        near_dup_threshold=3,
        report_path=cfg.logs_dir / "cleaning_report.json",
    )
    print(
        f"Cleaned: scanned={cleaning_report.scanned_images}, valid={cleaning_report.valid_images}, "
        f"corrupt={len(cleaning_report.removed_corrupted)}, "
        f"exact_dups={len(cleaning_report.removed_exact_duplicates)}, "
        f"near_dups_flagged={len(cleaning_report.flagged_near_duplicates)}"
    )

    print("[3/5] Splitting dataset (70/20/10) without hash leakage...")
    if cfg.dataset_dir.exists():
        shutil.rmtree(cfg.dataset_dir)
    split_counts = split_yolo_dataset(
        source_images_dir=raw_dir / "images",
        source_labels_dir=raw_dir / "labels",
        dest_dataset_dir=cfg.dataset_dir,
        train_ratio=0.70,
        val_ratio=0.20,
        test_ratio=0.10,
        seed=42,
    )
    print("Split counts:", split_counts)

    print("[4/5] Validating final split labels...")
    for split in ("train", "val", "test"):
        rep = validate_yolo_labels(cfg.dataset_dir / "labels" / split)
        print(
            f"  {split}: files={rep.total_label_files}, empty={rep.empty_label_files}, "
            f"boxes={rep.total_boxes}, classes={rep.class_counts}, valid={rep.is_valid}"
        )
        if not rep.is_valid:
            raise RuntimeError(f"Label validation failed in split '{split}': {rep.invalid_lines[:3]}")

    print("[5/5] Running Exploratory Data Analysis (EDA) & generating charts...")
    eda_summary = run_eda(
        dataset_dir=cfg.dataset_dir,
        charts_dir=cfg.charts_dir,
        summary_output_path=cfg.outputs_dir / "eda_summary.json",
    )
    print("EDA summary:", json.dumps(eda_summary, indent=2))

    # Clean up temporary raw staging folder to keep workspace tidy
    shutil.rmtree(raw_dir, ignore_errors=True)
    print("Dataset preparation complete.")


if __name__ == "__main__":
    main()

"""Tests for data validation, cleaning, and leakage-free splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.data.clean_dataset import clean_yolo_pair_directory
from src.data.split_dataset import split_yolo_dataset
from src.data.validate_labels import parse_yolo_label_line, validate_yolo_labels


def _make_rgb_image(path: Path, seed: int, size: tuple[int, int] = (128, 128)) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_parse_yolo_label_line_valid_and_invalid() -> None:
    cls_id, xc, yc, w, h = parse_yolo_label_line("0 0.5 0.5 0.25 0.30")
    assert cls_id == 0
    assert (xc, yc, w, h) == (0.5, 0.5, 0.25, 0.3)

    for bad in ("0 0.5 0.5", "2 0.5 0.5 0.2 0.2", "0 1.2 0.5 0.2 0.2", "1 0.5 0.5 0.0 0.2"):
        try:
            parse_yolo_label_line(bad)
            raise AssertionError(f"Expected ValueError for: {bad}")
        except ValueError:
            pass


def test_clean_yolo_pair_directory_removes_corrupted_and_duplicates(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    _make_rgb_image(img_dir / "img1.jpg", seed=1)
    (lbl_dir / "img1.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    # Exact duplicate of img1
    (img_dir / "img1_dup.jpg").write_bytes((img_dir / "img1.jpg").read_bytes())
    (lbl_dir / "img1_dup.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    # Corrupted file
    (img_dir / "corrupt.jpg").write_bytes(b"not-an-image")
    (lbl_dir / "corrupt.txt").write_text("1 0.4 0.4 0.2 0.2\n", encoding="utf-8")

    # Valid negative image without label file + invalid line in another label
    _make_rgb_image(img_dir / "neg.jpg", seed=99)
    _make_rgb_image(img_dir / "bad_lbl.jpg", seed=55)
    (lbl_dir / "bad_lbl.txt").write_text("0 0.5 0.5 0.2 0.2\n9 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = clean_yolo_pair_directory(
        img_dir, lbl_dir, remove_duplicates=True, near_dup_threshold=0
    )

    assert report.scanned_images == 5
    assert report.valid_images == 3
    assert len(report.removed_corrupted) == 1
    assert len(report.removed_exact_duplicates) == 1
    assert report.created_empty_labels == 1
    assert len(report.fixed_or_removed_labels) == 1

    val_report = validate_yolo_labels(lbl_dir)
    assert val_report.is_valid
    assert val_report.total_boxes == 2


def test_split_yolo_dataset_no_leakage(tmp_path: Path) -> None:
    src_img = tmp_path / "raw_images"
    src_lbl = tmp_path / "raw_labels"
    src_img.mkdir()
    src_lbl.mkdir()

    for idx in range(20):
        _make_rgb_image(src_img / f"sample_{idx:02d}.jpg", seed=idx + 10)
        if idx % 3 == 0:
            (src_lbl / f"sample_{idx:02d}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        elif idx % 3 == 1:
            (src_lbl / f"sample_{idx:02d}.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        else:
            (src_lbl / f"sample_{idx:02d}.txt").write_text("", encoding="utf-8")

    dest = tmp_path / "split"
    summary = split_yolo_dataset(src_img, src_lbl, dest)
    assert sum(summary.values()) == 20
    assert summary["train"] == 14
    assert summary["val"] == 4
    assert summary["test"] == 2

"""Leakage-free stratified splitting for YOLO fire and smoke datasets."""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data.clean_dataset import compute_sha256
from src.utils.validation import SUPPORTED_IMAGE_EXTENSIONS


def _image_stratum(label_path: Path) -> str:
    """Categorize an image into negative / fire / smoke / both for stratification."""
    if not label_path.exists():
        return "negative"
    content = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not content:
        return "negative"
    classes = set()
    for line in content.splitlines():
        parts = line.strip().split()
        if parts:
            classes.add(int(parts[0]))
    if 0 in classes and 1 in classes:
        return "both"
    if 0 in classes:
        return "fire"
    if 1 in classes:
        return "smoke"
    return "negative"


def split_yolo_dataset(
    source_images_dir: str | Path,
    source_labels_dir: str | Path,
    dest_dataset_dir: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, int]:
    """Split source image/label pairs into train/val/test without hash leakage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    src_img_dir = Path(source_images_dir)
    src_lbl_dir = Path(source_labels_dir)
    dest_root = Path(dest_dataset_dir)

    records: list[tuple[Path, Path, str, str]] = []
    seen_hashes: set[str] = set()
    for img_path in sorted(src_img_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        digest = compute_sha256(img_path)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        lbl_path = (src_lbl_dir / img_path.relative_to(src_img_dir)).with_suffix(".txt")
        stratum = _image_stratum(lbl_path)
        records.append((img_path, lbl_path, stratum, digest))

    if len(records) < 10:
        raise ValueError(f"Not enough unique images ({len(records)}) to split cleanly.")

    strata = [r[2] for r in records]
    counts_by_stratum: dict[str, int] = defaultdict(int)
    for s in strata:
        counts_by_stratum[s] += 1
    train_count = max(1, int(round(len(records) * train_ratio)))
    rem_count = len(records) - train_count
    stratify_main = (
        strata
        if min(counts_by_stratum.values()) >= 3
        and train_count >= len(counts_by_stratum)
        and rem_count >= len(counts_by_stratum)
        else None
    )

    train_rec, temp_rec = train_test_split(
        records,
        train_size=train_count,
        random_state=seed,
        stratify=stratify_main,
    )

    temp_strata = [r[2] for r in temp_rec]
    temp_counts: dict[str, int] = defaultdict(int)
    for s in temp_strata:
        temp_counts[s] += 1
    val_share = val_ratio / (val_ratio + test_ratio)
    val_count = max(1, int(round(len(temp_rec) * val_share)))
    test_count = len(temp_rec) - val_count
    stratify_temp = (
        temp_strata
        if min(temp_counts.values()) >= 2
        and val_count >= len(temp_counts)
        and test_count >= len(temp_counts)
        else None
    )

    val_rec, test_rec = train_test_split(
        temp_rec,
        train_size=val_count,
        random_state=seed,
        stratify=stratify_temp,
    )

    split_map = {"train": train_rec, "val": val_rec, "test": test_rec}
    summary: dict[str, int] = {}

    for split_name, items in split_map.items():
        out_img_dir = dest_root / "images" / split_name
        out_lbl_dir = dest_root / "labels" / split_name
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx, (img_path, lbl_path, _stratum, digest) in enumerate(items):
            target_stem = f"{split_name}_{idx:05d}_{digest[:8]}"
            shutil.copy2(img_path, out_img_dir / f"{target_stem}{img_path.suffix.lower()}")
            if lbl_path.exists():
                shutil.copy2(lbl_path, out_lbl_dir / f"{target_stem}.txt")
            else:
                (out_lbl_dir / f"{target_stem}.txt").write_text("", encoding="utf-8")

        summary[split_name] = len(items)

    return summary

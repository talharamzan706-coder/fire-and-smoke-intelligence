"""Dataset cleaning, corruption checks, duplicate detection, and label sanitization."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.data.validate_labels import parse_yolo_label_line
from src.utils.validation import SUPPORTED_IMAGE_EXTENSIONS


@dataclass
class CleaningReport:
    """Structured quality-control log for dataset cleaning."""

    scanned_images: int = 0
    valid_images: int = 0
    removed_corrupted: list[dict] = field(default_factory=list)
    removed_exact_duplicates: list[dict] = field(default_factory=list)
    flagged_near_duplicates: list[dict] = field(default_factory=list)
    fixed_or_removed_labels: list[dict] = field(default_factory=list)
    created_empty_labels: int = 0


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_ahash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute perceptual average hash (aHash) as an integer bitmask."""
    gray = image.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32)
    mean_val = float(pixels.mean())
    bits = (pixels >= mean_val).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    """Compute Hamming distance between two integer hashes."""
    return (a ^ b).bit_count()


def clean_yolo_pair_directory(
    images_dir: str | Path,
    labels_dir: str | Path,
    min_size: int = 32,
    remove_duplicates: bool = True,
    near_dup_threshold: int = 3,
    valid_classes: tuple[int, ...] = (0, 1),
    report_path: str | Path | None = None,
) -> CleaningReport:
    """Clean image/label pairs in place and record every action taken."""
    img_root = Path(images_dir)
    lbl_root = Path(labels_dir)
    lbl_root.mkdir(parents=True, exist_ok=True)

    report = CleaningReport()
    seen_sha256: dict[str, Path] = {}
    seen_ahashes: list[tuple[int, Path]] = []

    image_files = sorted(
        p
        for p in img_root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    for img_path in image_files:
        report.scanned_images += 1
        rel = img_path.relative_to(img_root)
        lbl_path = (lbl_root / rel).with_suffix(".txt")

        # 1. Verify readability & dimensions
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                width, height = im.size
                if width < min_size or height < min_size:
                    raise ValueError(f"Image too small: {width}x{height}")
                ahash = compute_ahash(im)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            report.removed_corrupted.append({"file": str(img_path), "reason": str(exc)})
            img_path.unlink(missing_ok=True)
            lbl_path.unlink(missing_ok=True)
            continue

        # 2. Exact duplicate removal
        file_hash = compute_sha256(img_path)
        if file_hash in seen_sha256:
            report.removed_exact_duplicates.append(
                {"file": str(img_path), "duplicate_of": str(seen_sha256[file_hash])}
            )
            if remove_duplicates:
                img_path.unlink(missing_ok=True)
                lbl_path.unlink(missing_ok=True)
                continue
        else:
            seen_sha256[file_hash] = img_path

        # 3. Near-duplicate detection
        is_near_dup = False
        for prev_hash, prev_path in seen_ahashes:
            if hamming_distance(ahash, prev_hash) <= near_dup_threshold:
                report.flagged_near_duplicates.append(
                    {"file": str(img_path), "near_duplicate_of": str(prev_path)}
                )
                is_near_dup = True
                break
        if not is_near_dup:
            seen_ahashes.append((ahash, img_path))

        # 4. Validate and sanitize corresponding YOLO label file
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        if not lbl_path.exists():
            lbl_path.write_text("", encoding="utf-8")
            report.created_empty_labels += 1
        else:
            raw_lines = lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
            cleaned_lines: list[str] = []
            had_bad = False
            for raw_line in raw_lines:
                if not raw_line.strip():
                    continue
                try:
                    cls_id, xc, yc, w, h = parse_yolo_label_line(
                        raw_line, valid_classes=valid_classes
                    )
                    cleaned_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                except ValueError as exc:
                    had_bad = True
                    report.fixed_or_removed_labels.append(
                        {"file": str(lbl_path), "raw": raw_line, "reason": str(exc)}
                    )
            if had_bad:
                lbl_path.write_text(
                    "\n".join(cleaned_lines) + ("\n" if cleaned_lines else ""),
                    encoding="utf-8",
                )

        report.valid_images += 1

    if report_path is not None:
        out_path = Path(report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    return report

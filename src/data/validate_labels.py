"""YOLO annotation validation utilities."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LabelValidationReport:
    """Summary of YOLO label validation across a directory."""

    total_label_files: int = 0
    empty_label_files: int = 0
    total_boxes: int = 0
    class_counts: dict[int, int] = field(default_factory=dict)
    invalid_lines: list[dict] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.invalid_lines) == 0


def parse_yolo_label_line(
    line: str, valid_classes: Iterable[int] = (0, 1)
) -> tuple[int, float, float, float, float]:
    """Parse and validate a single YOLO annotation row."""
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 fields, got {len(parts)}: '{line.strip()}'")

    class_id = int(parts[0])
    if class_id not in set(valid_classes):
        raise ValueError(f"Invalid class_id {class_id}; allowed: {sorted(valid_classes)}")

    xc, yc, w, h = (float(v) for v in parts[1:])
    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
        raise ValueError(f"Center coordinates out of [0, 1]: ({xc}, {yc})")
    if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError(f"Box width/height must be in (0, 1]: ({w}, {h})")

    return class_id, xc, yc, w, h


def validate_yolo_labels(
    labels_dir: str | Path, valid_classes: Iterable[int] = (0, 1)
) -> LabelValidationReport:
    """Validate all .txt YOLO label files recursively under labels_dir."""
    root = Path(labels_dir)
    report = LabelValidationReport(class_counts={c: 0 for c in valid_classes})
    if not root.exists():
        return report

    for label_file in sorted(root.rglob("*.txt")):
        report.total_label_files += 1
        content = label_file.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            report.empty_label_files += 1
            continue

        for line_no, raw_line in enumerate(content.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                cls_id, *_ = parse_yolo_label_line(stripped, valid_classes=valid_classes)
                report.total_boxes += 1
                report.class_counts[cls_id] = report.class_counts.get(cls_id, 0) + 1
            except ValueError as exc:
                report.invalid_lines.append(
                    {
                        "file": str(label_file),
                        "line": line_no,
                        "raw": stripped,
                        "error": str(exc),
                    }
                )
    return report

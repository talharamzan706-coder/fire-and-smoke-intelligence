# Dataset Card

## Source & Provenance
- **Dataset:** Jimei Fire & Smoke YOLO Dataset (Roboflow / Hugging Face mirror)
- **Repository:** `betasecond/jimei-fire-smoke-yolo-dataset`
- **URL:** https://huggingface.co/datasets/betasecond/jimei-fire-smoke-yolo-dataset
- **Revision SHA:** `90f21c5a71331900b8f01968bce77dd724099492`
- **Accessed:** `2026-12-08 01:53:57 UTC`
- **Upstream Total Images:** `10,463`
- **Curated Working Sample:** `650` images (deterministic sample with `seed=42`)

## Class Definitions
| Class ID | Class Name | Total Annotations (Curated) |
|---|---|---:|
| `0` | `fire` | 785 |
| `1` | `smoke` | 250 |

## Quality Control Summary (`src/data/clean_dataset.py`)
- **Scanned images:** 650
- **Valid images retained:** 650
- **Corrupted / unreadable removed:** 0
- **Exact SHA-256 duplicates removed:** 0
- **Near-duplicates flagged (aHash <= 3):** 80
- **Label format validation:** All split `.txt` files verified valid (`0 <= xc, yc <= 1`, `0 < w, h <= 1`).

## Split Breakdown (70% / 20% / 10%, Leakage-Free)
| Split | Total Images | Negative (Background) Images | Total Boxes | Fire Boxes | Smoke Boxes |
|---|---:|---:|---:|---:|---:|
| `train` | 455 | 21 | 723 | 544 | 179 |
| `val` | 130 | 6 | 207 | 158 | 49 |
| `test` | 65 | 3 | 105 | 83 | 22 |
| **Total** | **650** | **30** | **1,035** | **785** | **250** |

## Exploratory Data Analysis Findings
- Mean image dimensions across curated samples: `640.0 x 640.0` pixels.
- Average bounding boxes per image: `1.592`.
- **Class imbalance observation:** `fire` annotations outnumber `smoke` annotations by `3.14:1` (`785` vs `250`), which correlates with higher recall on `fire` than `smoke` in baseline CPU experiments.

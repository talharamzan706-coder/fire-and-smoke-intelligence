"""Reproducible dataset downloader for public Fire & Smoke YOLO datasets."""

from __future__ import annotations

import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from src.config import resolve_project_path

REPO_ID = "betasecond/jimei-fire-smoke-yolo-dataset"
REPO_URL = f"https://huggingface.co/datasets/{REPO_ID}"


def _download_pair(
    repo_id: str,
    img_repo_path: str,
    lbl_repo_path: str | None,
    out_img_dir: Path,
    out_lbl_dir: Path,
) -> tuple[Path, Path]:
    img_cached = Path(hf_hub_download(repo_id=repo_id, filename=img_repo_path, repo_type="dataset"))
    dest_img = out_img_dir / Path(img_repo_path).name
    shutil.copy2(img_cached, dest_img)

    dest_lbl = (out_lbl_dir / Path(img_repo_path).name).with_suffix(".txt")
    if lbl_repo_path:
        lbl_cached = Path(hf_hub_download(repo_id=repo_id, filename=lbl_repo_path, repo_type="dataset"))
        shutil.copy2(lbl_cached, dest_lbl)
    else:
        dest_lbl.write_text("", encoding="utf-8")
    return dest_img, dest_lbl


def download_curated_dataset(
    raw_dir: str | Path = "dataset_raw",
    max_images: int = 750,
    seed: int = 42,
    metadata_path: str | Path = "outputs/dataset_metadata.json",
) -> dict:
    """Download a deterministic stratified sample from Hugging Face YOLO dataset."""
    raw_root = resolve_project_path(raw_dir)
    raw_img_dir = raw_root / "images"
    raw_lbl_dir = raw_root / "labels"
    raw_img_dir.mkdir(parents=True, exist_ok=True)
    raw_lbl_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    info = api.dataset_info(REPO_ID)
    all_files = api.list_repo_files(REPO_ID, repo_type="dataset")
    file_set = set(all_files)

    pairs: list[tuple[str, str | None]] = []
    for split in ("train", "valid", "test"):
        img_prefix = f"{split}/images/"
        for f in sorted(all_files):
            if f.startswith(img_prefix) and Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                lbl = f"{split}/labels/{Path(f).stem}.txt"
                pairs.append((f, lbl if lbl in file_set else None))

    rng = random.Random(seed)
    rng.shuffle(pairs)
    selected = pairs[: min(max_images, len(pairs))]

    downloaded = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(_download_pair, REPO_ID, img_f, lbl_f, raw_img_dir, raw_lbl_dir)
            for img_f, lbl_f in selected
        ]
        for fut in as_completed(futures):
            fut.result()
            downloaded += 1

    meta = {
        "source_name": "Jimei Fire & Smoke YOLO Dataset (Roboflow / Hugging Face)",
        "repo_id": REPO_ID,
        "source_url": REPO_URL,
        "revision_sha": info.sha,
        "accessed_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total_upstream_images": len(pairs),
        "downloaded_sample_images": downloaded,
        "seed": seed,
        "classes": {"0": "fire", "1": "smoke"},
    }
    out_meta = resolve_project_path(metadata_path)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    result = download_curated_dataset()
    print(json.dumps(result, indent=2))

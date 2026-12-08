# Experiment Results & Model Comparison

All experiments were trained and evaluated on the **exact same** curated splits (`455` train / `130` val / `65` untouched test) using `imgsz=320`, `batch=16`, `epochs=6`, `seed=42`, and CPU inference (`Intel Core i5-10210U 1.60GHz`, `torch 2.6.0+cpu`, `ultralytics 8.4.230`).

## Overall Test-Set Comparison (`test` split, 65 images / 105 instances)

| Model | Pretrained Checkpoint | Image Size | Epochs | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Avg Latency (ms) | CPU FPS | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLO11n** | `yolo11n.pt` | 320 | 6 | 0.3600 | **0.3439** | **0.3518** | **0.2592** | **0.1342** | 56.90 | 17.58 | 397.00 |
| **YOLOv8n** | `yolov8n.pt` | 320 | 6 | **0.3716** | 0.3204 | 0.3441 | 0.1719 | 0.0906 | **54.24** | **18.44** | 346.71 |

## Per-Class Test Breakdown

| Model | Class | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|
| **YOLO11n** | `fire` | 0.3616 | 0.5060 | 0.4218 | 0.4139 | 0.1958 |
| **YOLO11n** | `smoke` | 0.3584 | 0.1818 | 0.2412 | 0.1045 | 0.0725 |
| **YOLOv8n** | `fire` | 0.5663 | 0.2771 | 0.3721 | 0.2344 | 0.1317 |
| **YOLOv8n** | `smoke` | 0.1769 | 0.3636 | 0.2380 | 0.1094 | 0.0495 |

## Key Observations
1. **Selected Production Checkpoint:** `YOLO11n` achieved significantly higher overall `mAP@0.5` (`0.2592` vs `0.1719`, +0.0873) and `mAP@0.5:0.95` (`0.1342` vs `0.0906`) on the untouched test split and was promoted to `models/best.pt`.
2. **Real-Time CPU Throughput:** Both lightweight architectures execute at ~17.6–18.4 FPS on CPU (`~54–57 ms/frame`), making them responsive for Streamlit Community Cloud CPU deployment.
3. **Smoke vs Fire Gap:** Smoke detection recall is lower than fire due to semi-transparent boundaries and 3.14x fewer training annotations (`250` smoke vs `785` fire).

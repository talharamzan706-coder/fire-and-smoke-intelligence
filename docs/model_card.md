# Model Card

## Model Overview
- **Selected Model:** `YOLO11n` (Ultralytics `8.4.230`) fine-tuned via transfer learning from COCO-pretrained `yolo11n.pt`
- **Checkpoint Path:** `models/best.pt` (`5.46 MB`)
- **Task:** 2-class object detection (`0: fire`, `1: smoke`)
- **Training Split:** 455 images (`val`: 130 images, `test`: 65 images)
- **Input Size:** `320 x 320`
- **Training Budget:** 6 epochs, batch size 16, seed 42, Intel Core i5-10210U CPU (`torch 2.6.0+cpu`)

## Intended Use & Limitations
- **Intended Use:** Academic/research visual fire and smoke detection prototype for uploaded images, recorded videos, and advisory camera monitoring.
- **Out-of-Scope / Prohibited Use:** Not a certified fire alarm, life-safety device, or sole emergency detection mechanism.
- **Known Limitations:**
  - Smoke can be confused with steam, clouds, fog, or dust; bright orange lights or sunsets can trigger false positives.
  - Under a constrained 6-epoch CPU budget on 455 training images, recall on `smoke` (`0.1818` on `YOLO11n`) lags `fire` (`0.5060`) due to class imbalance (`250` vs `785` instances) and short training duration.
  - Scaling training to the full upstream dataset (`10,463` images) for 50–100 epochs on GPU at `640px` is recommended for production-grade accuracy.

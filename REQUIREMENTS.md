# BeRAM Round 2 Assignment — Mandatory Requirements Checklist

This checklist tracks all functional, modeling, deployment, and documentation requirements for the **Real-Time Pothole & Crack Detection System**.

## 1. Dataset & Modeling
- [x] **2-Class Instance Segmentation:** Pixel/polygon segmentation masks for `0: pothole` and `1: crack` (not bounding-box-only detection).
- [x] **Clean Unified Split (`70 / 20 / 10`):** Merge source datasets, deduplicate by MD5 hash, and perform a stratified `70% train / 20% val / 10% test` split *before* any data augmentation to guarantee zero data leakage ([01_dataset_prep.ipynb](notebooks/01_dataset_prep.ipynb)).
- [x] **Pretrained Fine-Tuning (`>= 50` epochs):** Fine-tune `yolov8s-seg.pt` for `>= 50` epochs on GPU with domain-appropriate augmentations ([02_train_yolov8_seg.ipynb](notebooks/02_train_yolov8_seg.ipynb)).
- [x] **Per-Class Evaluation:** Report overall and per-class (`pothole`, `crack`) **Mask mAP@50** and **Mask mAP@50-95** on the unseen `test` split.

## 2. Required Training Deliverables (5 Files)
- [x] `training_report.md` — Datasets & licenses, model/training setup, augmentations, per-class metrics table, inference speed, and weights link.
- [x] `docs/metrics/results.png` — Training and validation loss / mAP curves.
- [x] `docs/metrics/confusion_matrix.png` — Normalized confusion matrix from evaluation.
- [ ] `docs/metrics/val_predictions.jpg` — 2x3 annotated mask prediction collage on sample test/val road images (run `scripts/prepare_training_artifacts.py --images-dir <path>` or export from notebook Cell 4).
- [x] `models/yolov8s_seg_v1/best.pt` — Trained PyTorch checkpoint (plus `best_416.onnx` for fast CPU streaming and GitHub Release link).

## 3. Real-Time Pipeline, Backend & Dashboard (Upcoming Tickets)
- [ ] **Live Phone Camera Streaming (`>= 5 FPS`):** Stream frames from a mobile browser camera to the inference backend at `>= 5 FPS` (using exported 416x416 ONNX model for low-latency CPU inference).
- [ ] **Automated GPS Report (`< 3s`):** Record GPS latitude/longitude + timestamp + damage class + mask-area severity (`minor`, `moderate`, `severe`) in `< 3 seconds` end-to-end.
- [ ] **Duplicate Suppression:** 10-meter spatial GPS deduplication so stationary or slow-walking frames do not flood the database with duplicate pins.
- [ ] **Live Auto-Updating Map Dashboard:** Interactive Leaflet map dashboard polling `GET /reports` every 2 seconds without manual page refreshes.
- [ ] **`POST /predict` API & Image Upload:** FastAPI `/predict` endpoint with Swagger docs and an interactive image upload preview on the web UI.
- [ ] **Public Live URL:** Deployed web app & API accessible via a public HTTPS URL.

## 4. Real-World Road Verification (Upcoming Ticket T-08)
- [ ] **500m+ Real Road Walk Test:** Walk `>= 500m` of real road with live phone camera + GPS and log ground-truth vs detected/missed/false-alert counts.
- [ ] **3–5 Minute Demo Video:** Continuous recorded screen + road walk video demonstrating live detection, severity grading, deduplication, and map updates.

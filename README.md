---
title: Road Damage Detection
sdk: gradio
app_file: app.py
python_version: "3.11"
suggested_hardware: zero-a10g
short_description: Real-time YOLOv8s-seg pothole and crack detection
license: mit
---

# Real-Time Pothole & Crack Detection System

Real-time 2-class (`pothole`, `crack`) instance segmentation system combining a mobile live camera scanner with GPS geotagging, mask-area severity grading, spatiotemporal duplicate suppression, WebSocket map updates, offline sync queueing, and a FastAPI `/predict` REST API.

## Live Deployment Links

| Resource | URL |
| :--- | :--- |
| **Live Map Dashboard & Upload Tester (`/`)** | https://karu12-road-damage-detection.hf.space/ |
| **Mobile Live Camera Scanner (`/camera`)** | https://karu12-road-damage-detection.hf.space/camera |
| **FastAPI Swagger API Docs (`/docs`)** | https://karu12-road-damage-detection.hf.space/docs |
| **Health Check (`/health`)** | https://karu12-road-damage-detection.hf.space/health |
| **Hugging Face Space** | https://huggingface.co/spaces/KARU12/road-damage-detection |

## System Architecture

```text
Phone Camera (/camera) + GPS
  │  416×416 JPEG frames over WS /ws/live (in-flight lock >= 5 FPS)
  ▼
FastAPI Backend (backend/app.py)
  ├─► Live Stream: YOLOv8s-seg ONNX (best_416.onnx, CPU) ──► Lightweight Polygon JSON ──► Canvas Overlay
  ├─► 2-Frame Confirmation + DeduplicationGuard (12 m Haversine / 15 s cooldown) ──► SQLite + Masked Snapshots
  ├─► Offline Queue Flush (POST /reports/sync) & Image Tester (POST /predict, best.pt CPU @ 640px)
  ▼
Live Dashboard (/, Leaflet 1.9.4 + Vanilla HTML/CSS/JS)
  └─► Hydrates via GET /reports + real-time pin updates via WS /ws/dashboard + Road Health Polylines
```

- **Frontend:** Vanilla HTML/CSS/JS with Leaflet 1.9.4 CDN (no Node/npm build step), severity-colored pins (`minor` `< 1.5%`, `moderate` `1.5%–5.0%`, `severe` `> 5.0%` or `>= 3` potholes), toggleable Road Health corridor polylines, CSV/JSON export, and mobile safeguards (`autoplay playsinline muted`, `navigator.wakeLock`, `100dvh`, IndexedDB offline queue).
- **Backend:** FastAPI + Uvicorn serving static assets, `POST /predict` (with privacy blur & optional `save_report`), `GET/DELETE /reports`, `POST /reports/sync`, `GET /health`, `GET /metrics`, `WS /ws/live`, and `WS /ws/dashboard`.

## Bonus Features Implemented

- **Mobile-Friendly UI:** Responsive dark-slate dashboard (`/`) and full-viewport mobile scanner (`/camera`) using `100dvh`, `playsinline` rear camera stream, screen Wake Lock, and safe-area HUD spacing.
- **Road Health Map:** Toggleable Leaflet polyline layer connecting sequential GPS reports (`< 150 m` apart) colored by worst endpoint severity (`minor`, `moderate`, `severe`) to visualize damaged road corridors.
- **Offline Mode (IndexedDB Queue & Auto-Sync):** When offline or disconnected during a scan, `/camera` switches to Offline Capture Mode (saving JPEG blobs + GPS every `5 s` with `10 m` spatial dedup into IndexedDB `offline_reports`, capped at `50` items, plus manual **Capture Offline**), displays an **Offline Queue** pill + **Sync Now** button, and auto-flushes sequentially to `POST /predict?save_report=true` upon reconnect.
- **Privacy Blur:** [backend/privacy.py](backend/privacy.py) runs OpenCV Haar cascades (`haarcascade_frontalface_default.xml` & `haarcascade_russian_plate_number.xml`) with Gaussian blur (`>= 31px` odd kernel) on faces and vehicle license plates *after* YOLOv8s-seg inference and *before* saving snapshots or returning `/predict` previews.

## Datasets & Licences

| Dataset | Contents | Licence | Source |
| :--- | :--- | :--- | :--- |
| Potholes Detection Segmentation (Roboflow) | `pothole` masks (~780 images, YOLOv8 ready) | CC BY 4.0 | https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation |
| DeepCrack | Road crack photos with binary masks (537 images) | Non-commercial research & educational use | https://github.com/yhlleo/DeepCrack |

- Balanced 2-class road dataset (~780 potholes vs 537 cracks, ~59% / 41%) unified, MD5-deduplicated, and stratified `70% train / 20% val / 10% test` *before* augmentation ([01_dataset_prep.ipynb](notebooks/01_dataset_prep.ipynb)).

## Model Performance

Evaluated once on the held-out `10%` test split (`YOLOv8s-seg v1`, `imgsz=640`, see [docs/metrics/v1_test_metrics.json](docs/metrics/v1_test_metrics.json)):

| Class | Mask mAP@50 | Mask mAP@50-95 | Box mAP@50 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pothole` | 0.9077 | 0.5992 | 0.9053 | 0.8972 | 0.8304 |
| `crack` | 0.5402 | 0.2101 | 0.6218 | 0.6590 | 0.4934 |
| **Overall** | **0.7240** | **0.4047** | **0.7636** | **0.7781** | **0.6619** |

- **Inference Speed:**
  - **Kaggle T4 GPU (`best.pt`, `640×640`):** **62.93 FPS** (`15.89 ms/img`)
  - **Local CPU ONNX Runtime (`best_416.onnx`, `416×416`, i7-12700H):** **18.03 FPS** (`55.47 ms/img` avg, [docs/metrics/onnx_cpu_benchmark.json](docs/metrics/onnx_cpu_benchmark.json))
- **Reports & Visuals:**
  - Full Training & Ablation Report: [training_report.md](training_report.md)
  - Sample Validation Predictions Grid: [docs/metrics/val_predictions.jpg](docs/metrics/val_predictions.jpg)
  - Training Curves & Confusion Matrix: [docs/metrics/results.png](docs/metrics/results.png) · [docs/metrics/confusion_matrix.png](docs/metrics/confusion_matrix.png)

## Demo Video & Road Test Results

- **3–5 Min Daytime Road Walk Video (`>= 500 m`):** _Pending road walk recording_
- **Live Map Screenshot:** _Pending road walk capture_
- **Distance Walked:** _Pending (`>= 500 m`)_

| Class | Actual Count | Detected | Missed | False Alerts |
| :--- | :---: | :---: | :---: | :---: |
| `pothole` | | | | |
| `crack` | | | | |

## Local Setup & Docker

### Run Locally (Python)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

# Download trained weights (best.pt + best_416.onnx) from GitHub Release v1.0.0
python scripts/download_models.py

# Start FastAPI server (or run `python app.py`)
uvicorn backend.app:app --host 0.0.0.0 --port 7860
```

Run tests locally:

```bash
pytest tests/ -v
```

### Run via Docker

```bash
docker build -t road-damage-detection .
docker run -p 7860:7860 road-damage-detection
```

Open http://localhost:7860 for the dashboard and http://localhost:7860/camera for the scanner. See [docs/deploy_hf_spaces.md](docs/deploy_hf_spaces.md) for Hugging Face Spaces deployment steps.

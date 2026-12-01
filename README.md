# Real-Time Pothole & Crack Detection System

Real-time 2-class (`pothole`, `crack`) instance segmentation system using a live phone camera with GPS geotagging, mask-area severity grading, 10m GPS deduplication, an auto-updating map dashboard, image upload preview, and a FastAPI `/predict` API.

## Live Links & Demo Video

- **Live Dashboard URL:** _Pending deployment_
- **`/predict` API Docs URL:** _Pending deployment_
- **3–5 Min Real Road Test Demo Video:** _Pending T-08_

## System Architecture

```text
Phone Camera + GPS -> FastAPI + YOLOv8s-seg -> Mask Severity & 10m GPS Dedup -> SQLite -> Auto-Updating Leaflet Map Dashboard (2s polling)
```

## Datasets & Licences

| Dataset | Contents | Licence | Source |
| :--- | :--- | :--- | :--- |
| Potholes Detection Segmentation (Roboflow) | `pothole` masks (YOLOv8 ready) | CC BY 4.0 | https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation |
| CRACK500 | Road crack photos with binary masks (500 images) | Research/Open (verified in T-02) | https://github.com/fyangneil/pavement-crack-detection |
| DeepCrack | Road crack photos with binary masks (537 images) | Research/Open (verified in T-02) | https://github.com/yhlleo/DeepCrack |

- Nearly balanced 2-class dataset (~780 potholes vs 1,037 road cracks) using only real road/pavement photos.
- Skipped CrackSeg9k (9,255 images) to avoid severe 10:1 class imbalance, and skipped Potholes & Roads because it includes an unnecessary `road` class.

## Model & Evaluation Results (Pending T-03)

| Class | Mask mAP@50 | Mask mAP@50-95 |
| :--- | :--- | :--- |
| `pothole` | | |
| `crack` | | |
| **Overall** | | |

- **Inference FPS:** _Pending T-03_
- **Training Report:** [training_artifacts/training_report.md](training_artifacts/training_report.md) _(Pending T-03)_

## Real Road Test Results (Pending T-08)

| Class | Actual Count | Detected | Missed | False Alerts |
| :--- | :--- | :--- | :--- | :--- |
| `pothole` | | | | |
| `crack` | | | | |

- **Distance Walked (>= 500m):** _Pending T-08_

## Local Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the FastAPI server:

   ```bash
   uvicorn app.main:app --reload
   ```

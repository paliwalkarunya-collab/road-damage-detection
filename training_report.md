# Training & Evaluation Report — YOLOv8s-seg Road Damage Detection

## 1. Datasets & Licenses

| Dataset | Role & Contents | License | Source |
| :--- | :--- | :--- | :--- |
| **Potholes Detection Segmentation** (Roboflow) | `pothole` instance polygon masks (~780 real road images) | CC BY 4.0 | https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation |
| **DeepCrack** | Pavement crack photos with pixel-level binary masks (537 images) | Non-commercial research & educational use | https://github.com/yhlleo/DeepCrack |

### Dataset Unification & Leakage-Free 70 / 20 / 10 Split
1. **2-Class Polygon Standardization (`0: pothole`, `1: crack`):**
   - Roboflow Potholes labels were merged across existing splits, validated to contain `>= 7` tokens per line (guaranteeing polygon masks rather than 5-token bounding boxes), and mapped to class ID `0`.
   - DeepCrack binary masks (`train_img`/`train_lab` + `test_img`/`test_lab`) were converted into normalized YOLOv8 polygon coordinates (`class_id = 1`) using `cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` and `cv2.approxPolyDP` (`epsilon = 0.002 * arcLength`, `MIN_CONTOUR_AREA = 25`), preserving thin crack geometry while removing pixel noise.
2. **Deduplication & Stratified Split *Before* Augmentation:**
   - All images were deduplicated by **MD5 file hash** before splitting.
   - We performed a source-stratified **70% train / 20% validation / 10% test** split (`SEED = 42`) *before* any data augmentation, and verified `0` MD5 hash overlap across `train`, `val`, and `test`. Splitting prior to augmentation guarantees that augmented or transformed variants of a road photo never leak into `val` or the held-out `test` set.

---

## 2. Model & Training Setup

- **Architecture:** `yolov8s-seg` initialized from COCO-pretrained `yolov8s-seg.pt` (`11,780,374` parameters; `16.9 GFLOPs` at `416x416`).
- **Hardware:** Kaggle **NVIDIA T4 GPU**.
- **Schedule & Early Stopping:** Configured for `epochs=50`, `batch=16`, `imgsz=640`, `seed=42`, with `patience=15` early stopping to guard against overfitting if validation Mask mAP plateaus. As logged in [docs/metrics/results.csv](docs/metrics/results.csv), validation segmentation metrics continued climbing steadily through epoch 50 (reaching `metrics/mAP50(M) = 0.7543` and `metrics/mAP50-95(M) = 0.4272` in ~15.7 minutes), so training ran the full 50-epoch schedule without triggering early stopping.
- **Data Augmentations:**
  - `fliplr=0.5` (horizontal flips preserve road perspective) and `flipud=0.0` (roads are never upside down).
  - `hsv_v=0.4` brightness/value jitter (alongside Ultralytics defaults `hsv_h=0.015`, `hsv_s=0.7`) for harsh sunlight and tree/vehicle shadow robustness.
  - `mosaic=1.0` (disabled in the final 10 epochs) and `scale=0.5` / `translate=0.1` for multi-scale generalization across camera heights.
- **Honest Note on Motion Blur (Walking Footage):**
  - No explicit synthetic motion-blur augmentation (e.g., directional blur kernels) was applied during training. During live walking capture, rapid phone movement or low-light shutter drag can soften thin crack edges. In production, this is mitigated by running low-latency `416x416` ONNX inference (`>= 5 FPS`), keeping a steady downward camera angle, and aggregating detections across frames with 10m GPS deduplication.

---

## 3. Unseen Test-Set Metrics & Ablation (`v1` vs. `v2`)

Evaluated once on the held-out `10%` `test` split (`conf` sweep for mAP; source metrics in [docs/metrics/v1_test_metrics.json](docs/metrics/v1_test_metrics.json)):

### Model Comparison (v1 vs. v2 Ablation)

| Variant | Backbone & `imgsz` | Overall Mask mAP@50 | Overall Mask mAP@50-95 | Pothole Mask mAP@50 | Crack Mask mAP@50 | T4 GPU FPS | Selected |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 (Production)** | `yolov8s-seg` @ `640` | **0.7240** | **0.4047** | 0.9077 | **0.5402** | **62.93 FPS** | **Yes** |
| **v2 (Ablation)** | `yolov8m-seg` @ `800` | 0.7231 | — | **0.9401** | 0.5062 | 20.52 FPS | No |

### Detailed v1 Per-Class Test Metrics (`yolov8s-seg`, `imgsz=640`)

| Class | Mask mAP@50 | Mask mAP@50-95 | Box mAP@50 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall** | **0.7240** | **0.4047** | **0.7636** | **0.7781** | **0.6619** |
| `pothole` | 0.9077 | 0.5992 | 0.9053 | 0.8972 | 0.8304 |
| `crack` | 0.5402 | 0.2101 | 0.6218 | 0.6590 | 0.4934 |

### Analysis of Per-Class Results & Model Selection
- **Why `crack` Mask IoU trails `pothole` (`0.5402` vs. `0.9077` mAP@50; `0.2101` vs. `0.5992` mAP@50-95):** Potholes are compact, blob-like regions with high area-to-perimeter ratios, making pixel IoU forgiving to minor boundary offsets. Road cracks are thin `2–4 px` elongated structures where even a `1–2 px` mask shift sharply lowers pixel Intersection over Union, especially across strict `IoU = 0.75–0.95` thresholds in `mAP@50-95` (note that Crack Box mAP@50 is `0.6218`, confirming the detector localizes cracks better than strict pixel IoU reflects).
- **Why `v1` was chosen over `v2`:** Scaling up to `yolov8m-seg` at `800px` improved pothole Mask mAP@50 (`0.9401` vs. `0.9077`) but **hurt crack Mask mAP@50** (`0.5062` vs. `0.5402`), lowered overall Mask mAP@50 slightly (`0.7231` vs. `0.7240`), and cut GPU throughput by **3.07x** (`20.52 FPS` vs. `62.93 FPS`). Choosing `v1` gives stronger crack segmentation and meets real-time CPU streaming constraints.

---

## 4. Inference Speed Benchmarks

| Environment | Model Format | Input Size | Avg Latency | Throughput (FPS) | Target (`>= 5 FPS`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Kaggle T4 GPU** | PyTorch (`best.pt`) | `640x640` | 15.89 ms/img (`1.304` pre + `13.100` inf + `1.487` post) | **62.93 FPS** | Pass |
| **Local CPU** (`12th Gen Intel Core i7-12700H`, `CPUExecutionProvider`) | ONNX Runtime (`best_416.onnx`, opset 12, simplified) | `416x416` | 55.47 ms/img (`51.17 ms` p50, `47.57 ms` min; 30 runs) | **18.03 FPS** | **Pass (3.6x target)** |

Benchmark reproduced via [scripts/prepare_training_artifacts.py](scripts/prepare_training_artifacts.py) and saved to [docs/metrics/onnx_cpu_benchmark.json](docs/metrics/onnx_cpu_benchmark.json).

---

## 5. Artifacts & Model Weights Link

### Training & Evaluation Plots
- Training & Validation Curves: [docs/metrics/results.png](docs/metrics/results.png)
- Confusion Matrix: [docs/metrics/confusion_matrix.png](docs/metrics/confusion_matrix.png)
- Mask Precision–Recall Curve: [docs/metrics/MaskPR_curve.png](docs/metrics/MaskPR_curve.png)
- Box Precision–Recall Curve: [docs/metrics/BoxPR_curve.png](docs/metrics/BoxPR_curve.png)
- Sample Test Predictions Collage: [docs/metrics/val_predictions.jpg](docs/metrics/val_predictions.jpg) _(run `python scripts/prepare_training_artifacts.py --images-dir <test_images_folder>` if not yet generated locally)_

### Model Weights
- **Local PyTorch Checkpoint:** [models/yolov8s_seg_v1/best.pt](models/yolov8s_seg_v1/best.pt) (22.74 MB)
- **Local Deployment ONNX (`416x416`):** [models/yolov8s_seg_v1/best_416.onnx](models/yolov8s_seg_v1/best_416.onnx) (45.09 MB)
- **GitHub Release Download URL (`best.pt`):** https://github.com/paliwalkarunya-collab/road-damage-detection/releases/download/v1.0.0/best.pt
- **GitHub Release Download URL (`best_416.onnx`):** https://github.com/paliwalkarunya-collab/road-damage-detection/releases/download/v1.0.0/best_416.onnx

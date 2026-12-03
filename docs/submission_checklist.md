# Final Submission Checklist

Use this checklist before submitting the BeRAM Round 2 Road Damage Detection assignment.

## 1. Source Repository & Model Release
- [x] **GitHub Repository:** https://github.com/paliwalkarunya-collab/road-damage-detection (`main` branch clean, `data/` and `INTERVIEW_PREP.md` excluded via `.gitignore`).
- [x] **Model Weights Release (`v1.0.0`):** `best.pt` and `best_416.onnx` published at https://github.com/paliwalkarunya-collab/road-damage-detection/releases/tag/v1.0.0 and downloaded cleanly via [scripts/download_models.py](../scripts/download_models.py).

## 2. Training Deliverables
- [x] **Training Report:** [training_report.md](../training_report.md) covering datasets/licenses, pre-augmentation 70/20/10 split, `v1` vs. `v2` ablation, per-class metrics, and GPU/CPU inference FPS.
- [x] **Training Curves:** [docs/metrics/results.png](metrics/results.png) & [docs/metrics/results.csv](metrics/results.csv).
- [x] **Confusion Matrix:** [docs/metrics/confusion_matrix.png](metrics/confusion_matrix.png) & [docs/metrics/confusion_matrix_normalized.png](metrics/confusion_matrix_normalized.png).
- [x] **Validation Predictions Visual:** [docs/metrics/val_predictions.jpg](metrics/val_predictions.jpg) generated via [scripts/generate_val_predictions.py](../scripts/generate_val_predictions.py).

## 3. Live Deployment & Mobile Verification
- [x] **Live HTTPS URL:** https://karu12-road-damage-detection.hf.space/ (`/`, `/camera`, `/docs`, `/health` verified HTTP `200`; `POST /predict`, `POST /reports/sync`, `WS /ws/live`, `WS /ws/dashboard` verified live).
- [ ] **`/camera` Mobile Field Check:** Verify on a physical phone over 4G/5G (`>= 5 FPS` live canvas masks, GPS lock `±m`, 2-frame report logging, 12 m duplicate suppression, and offline queue sync).

## 4. 500 m Real Road Walk & Demo Video
- [ ] **Clear Demo Data:** Click **Clear Reports** (`DELETE /reports`) before starting the graded road walk.
- [ ] **500 m+ Daytime Walk & Recording:** Record a continuous 3–5 min video showing `/camera` detecting potholes/cracks live alongside `/` updating in real time (`< 3 s`), plus a final map screenshot.
- [ ] **Populate README Results:** Paste the demo video link, map screenshot, distance walked (`>= 500 m`), and `Actual / Detected / Missed / False Alerts` counts into [README.md](../README.md).

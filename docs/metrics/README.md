# Training & Evaluation Metrics (`yolov8s-seg` v1)

Full analysis and ablation details are documented in the root report: **[training_report.md](../../training_report.md)**.

## Artifact Index

| Artifact | Description |
| :--- | :--- |
| [training_report.md](../../training_report.md) | Complete training, dataset, ablation, and speed report |
| [results.png](results.png) | Training & validation loss and mAP curves across 50 epochs |
| [confusion_matrix.png](confusion_matrix.png) | Normalized confusion matrix (`pothole`, `crack`, `background`) |
| [confusion_matrix_normalized.png](confusion_matrix_normalized.png) | Original normalized confusion matrix export |
| [BoxPR_curve.png](BoxPR_curve.png) | Bounding-box Precision–Recall curve on unseen test split |
| [MaskPR_curve.png](MaskPR_curve.png) | Segmentation mask Precision–Recall curve on unseen test split |
| [results.csv](results.csv) | Epoch-by-epoch training & validation metrics log |
| [v1_test_metrics.json](v1_test_metrics.json) | Raw JSON metrics from `yolov8s-seg` v1 unseen test evaluation |
| [val_predictions.jpg](val_predictions.jpg) | 2x3 sample mask predictions collage (generated via `scripts/prepare_training_artifacts.py`) |

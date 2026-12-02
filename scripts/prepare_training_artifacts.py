"""Prepare training deliverables and export ONNX weights for Ticket T-03.

Tasks performed:
1. Ensure ``docs/metrics/confusion_matrix.png`` exists (copied from
   ``docs/metrics/confusion_matrix_normalized.png`` if missing).
2. Export ``models/yolov8s_seg_v1/best.pt`` to ONNX at ``imgsz=416``
   (``models/yolov8s_seg_v1/best_416.onnx``, ``opset=12``, ``simplify=True``)
   and benchmark local CPU inference speed (ms/img and FPS) with ONNX Runtime.
3. Generate ``docs/metrics/val_predictions.jpg`` as a 2x3 annotated mask
   collage when sample road images are available locally or via ``--images-dir``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "yolov8s_seg_v1" / "best.pt"
DEFAULT_ONNX = REPO_ROOT / "models" / "yolov8s_seg_v1" / "best_416.onnx"
METRICS_DIR = REPO_ROOT / "docs" / "metrics"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_confusion_matrix(metrics_dir: Path) -> Path | None:
    """Ensure ``confusion_matrix.png`` exists by copying the normalized matrix if needed."""
    target = metrics_dir / "confusion_matrix.png"
    normalized = metrics_dir / "confusion_matrix_normalized.png"
    if target.exists():
        print(f"[OK] {target.relative_to(REPO_ROOT)} already exists.")
        return target
    if normalized.exists():
        metrics_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(normalized, target)
        print(f"[COPIED] {normalized.relative_to(REPO_ROOT)} -> {target.relative_to(REPO_ROOT)}")
        return target
    print(f"[WARN] Neither {target.name} nor {normalized.name} found in {metrics_dir}.")
    return None


def export_onnx_416(weights_path: Path, onnx_output_path: Path) -> Path:
    """Export YOLOv8-seg ``best.pt`` to a 416x416 simplified ONNX model (opset 12)."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights_path}")

    print(f"Exporting {weights_path.relative_to(REPO_ROOT)} -> ONNX (imgsz=416, opset=12, simplify=True)...")
    model = YOLO(str(weights_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=416,
            opset=12,
            simplify=True,
            dynamic=False,
        )
    )

    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != onnx_output_path.resolve():
        if onnx_output_path.exists():
            onnx_output_path.unlink()
        shutil.move(str(exported), str(onnx_output_path))

    size_mb = onnx_output_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved ONNX model: {onnx_output_path.relative_to(REPO_ROOT)} ({size_mb:.2f} MB)")
    return onnx_output_path


def benchmark_onnx_cpu(
    onnx_path: Path,
    imgsz: int = 416,
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, float]:
    """Benchmark local CPU inference latency and FPS using ONNX Runtime."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    input_meta = session.get_inputs()[0]
    dummy_input = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {input_meta.name: dummy_input})

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_meta.name: dummy_input})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.median(latencies_ms))
    min_ms = float(np.min(latencies_ms))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    results = {
        "imgsz": imgsz,
        "provider": "CPUExecutionProvider",
        "warmup_runs": warmup,
        "benchmark_runs": runs,
        "avg_ms": round(avg_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "min_ms": round(min_ms, 2),
        "fps": round(fps, 2),
    }

    print(
        f"[BENCHMARK] ONNX CPU ({imgsz}x{imgsz}): "
        f"avg={results['avg_ms']:.2f} ms/img | p50={results['p50_ms']:.2f} ms | "
        f"FPS={results['fps']:.2f} ({'PASS >= 5 FPS' if fps >= 5.0 else 'BELOW 5 FPS'})"
    )
    return results


def discover_sample_images(explicit_dir: Path | None, limit: int = 6) -> list[Path]:
    """Find up to ``limit`` road images from ``--images-dir`` or default local folders."""
    candidate_roots = (
        [explicit_dir]
        if explicit_dir is not None
        else [
            REPO_ROOT / "data" / "unified_dataset" / "test" / "images",
            REPO_ROOT / "data" / "unified_dataset" / "val" / "images",
            REPO_ROOT / "data" / "test" / "images",
            REPO_ROOT / "data" / "val" / "images",
            REPO_ROOT / "data",
        ]
    )

    for root in candidate_roots:
        if root is None or not root.exists():
            continue
        imgs = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if imgs:
            return imgs[:limit]
    return []


def generate_val_predictions_collage(
    weights_path: Path,
    images: list[Path],
    output_path: Path,
) -> Path | None:
    """Run ``best.pt`` on up to 6 images and save a 2x3 annotated mask collage."""
    if not images:
        print(
            "[SKIP] No local road images found to generate docs/metrics/val_predictions.jpg.\n"
            "       Pass --images-dir <folder_with_6_test_images> or save the 2x3 plot from\n"
            "       notebooks/02_train_yolov8_seg.ipynb Cell 4 directly to docs/metrics/val_predictions.jpg."
        )
        return None

    model = YOLO(str(weights_path))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("YOLOv8s-seg v1 — Sample Test/Validation Mask Predictions (conf=0.25)", fontsize=13)

    for idx, ax in enumerate(axes.flat):
        if idx < len(images):
            img_path = images[idx]
            pred = model.predict(source=str(img_path), conf=0.25, imgsz=640, verbose=False)[0]
            annotated_rgb = cv2.cvtColor(pred.plot(), cv2.COLOR_BGR2RGB)
            ax.imshow(annotated_rgb)
            if pred.boxes is not None and len(pred.boxes) > 0:
                labels = [f"{model.names[int(c)]}:{float(cf):.2f}" for c, cf in zip(pred.boxes.cls, pred.boxes.conf)]
                subtitle = ", ".join(labels[:3]) + (" ..." if len(labels) > 3 else "")
            else:
                subtitle = "no detections"
            ax.set_title(f"{img_path.name}\n{subtitle}", fontsize=9)
        else:
            ax.text(0.5, 0.5, "No image", ha="center", va="center")
        ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved prediction collage: {output_path.relative_to(REPO_ROOT)}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare T-03 training artifacts and ONNX export.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Path to trained best.pt weights.",
    )
    parser.add_argument(
        "--onnx-out",
        type=Path,
        default=DEFAULT_ONNX,
        help="Destination path for 416x416 ONNX model.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Optional directory containing up to 6 test/val road images for val_predictions.jpg.",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=30,
        help="Number of timed CPU inference runs for ONNX benchmarking.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_confusion_matrix(METRICS_DIR)
    onnx_path = export_onnx_416(args.weights, args.onnx_out)
    bench = benchmark_onnx_cpu(onnx_path, imgsz=416, warmup=5, runs=args.benchmark_runs)

    bench_json = METRICS_DIR / "onnx_cpu_benchmark.json"
    bench_json.parent.mkdir(parents=True, exist_ok=True)
    bench_json.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print(f"[OK] Saved benchmark summary: {bench_json.relative_to(REPO_ROOT)}")

    sample_images = discover_sample_images(args.images_dir, limit=6)
    generate_val_predictions_collage(args.weights, sample_images, METRICS_DIR / "val_predictions.jpg")


if __name__ == "__main__":
    main()

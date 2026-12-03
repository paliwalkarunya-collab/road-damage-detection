"""Generate a 2x2 or 2x3 annotated segmentation predictions collage at docs/metrics/val_predictions.jpg."""

from __future__ import annotations

import argparse
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "yolov8s_seg_v1" / "best.pt"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "metrics" / "val_predictions.jpg"
CACHE_SAMPLES_DIR = REPO_ROOT / "data" / "val_samples"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Diverse public road pothole & crack sample images (used only if no local images exist)
PUBLIC_SAMPLE_URLS: tuple[tuple[str, str], ...] = (
    (
        "pothole_sample_1.png",
        "https://raw.githubusercontent.com/ErynVarghese/Road-Damage-Segmentation/main/test-images/Pothole1.png",
    ),
    (
        "pothole_sample_2.png",
        "https://raw.githubusercontent.com/ErynVarghese/Road-Damage-Segmentation/main/test-images/Pothole2.png",
    ),
    (
        "pothole_sample_3.jpg",
        "https://raw.githubusercontent.com/ErynVarghese/Road-Damage-Segmentation/main/data/images/train/883232_RS_290_290RS150131_16890_RAW_jpg.rf.9c4c8eb402f5f0569b523b3b6c3fc61d.jpg",
    ),
)
DEEPCRACK_ZIP_URL = "https://github.com/yhlleo/DeepCrack/raw/master/dataset/DeepCrack.zip"
DEEPCRACK_SAMPLE_MEMBERS: tuple[tuple[str, str], ...] = (
    ("crack_sample_1.jpg", "test_img/111212-1.jpg"),
    ("crack_sample_2.jpg", "test_img/11215-12.jpg"),
    ("crack_sample_3.jpg", "test_img/11218-2.jpg"),
)


def find_local_images(explicit_dir: Path | None, limit: int = 6) -> list[Path]:
    """Search explicit directory, data/, or training_artifacts/ for sample road images."""
    if explicit_dir is not None:
        if not explicit_dir.exists():
            print(f"[WARN] Provided --images-dir does not exist: {explicit_dir}")
            return []
        return sorted(
            p for p in explicit_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )[:limit]

    search_roots = [
        REPO_ROOT / "data" / "unified_dataset" / "test" / "images",
        REPO_ROOT / "data" / "unified_dataset" / "val" / "images",
        REPO_ROOT / "data" / "test" / "images",
        REPO_ROOT / "data" / "val" / "images",
        CACHE_SAMPLES_DIR,
        REPO_ROOT / "data",
        REPO_ROOT / "training_artifacts",
    ]

    for root in search_roots:
        if not root.exists():
            continue
        imgs = sorted(
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
            and "snapshots" not in p.parts
        )
        if imgs:
            return sorted(
                imgs,
                key=lambda p: (0 if "pothole" in p.name.lower() else 1, p.name.lower()),
            )[:limit]

    return []


def download_cached_samples(target_dir: Path = CACHE_SAMPLES_DIR) -> list[Path]:
    """Download public road pothole/crack sample images into gitignored data/val_samples/."""
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for filename, url in PUBLIC_SAMPLE_URLS:
        dest = target_dir / filename
        if dest.exists() and dest.stat().st_size > 1024:
            downloaded.append(dest)
            continue
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "road-damage-detection-val-collage/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = resp.read()
            if len(payload) > 1024:
                dest.write_bytes(payload)
                downloaded.append(dest)
                print(f"[DOWNLOADED] {filename} ({len(payload) / 1024:.1f} KB)")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[WARN] Could not fetch sample {filename}: {exc}")
    if not all((target_dir / fname).exists() for fname, _ in DEEPCRACK_SAMPLE_MEMBERS):
        req = urllib.request.Request(
            DEEPCRACK_ZIP_URL,
            headers={"User-Agent": "road-damage-detection-val-collage/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                zip_bytes = resp.read()
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                for fname, member in DEEPCRACK_SAMPLE_MEMBERS:
                    dest = target_dir / fname
                    if member in zf.namelist():
                        dest.write_bytes(zf.read(member))
                        downloaded.append(dest)
                        print(f"[EXTRACTED] {fname} <- {member}")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, zipfile.BadZipFile) as exc:
            print(f"[WARN] Could not extract DeepCrack samples: {exc}")
    else:
        for fname, _ in DEEPCRACK_SAMPLE_MEMBERS:
            downloaded.append(target_dir / fname)

    # Sort pothole samples first, crack samples second for clean 2x3 row pairing
    return sorted(set(downloaded), key=lambda p: (0 if "pothole" in p.name else 1, p.name))


def build_predictions_grid(
    weights_path: Path,
    images: list[Path],
    output_path: Path,
    conf: float = 0.25,
) -> Path:
    """Run CPU YOLOv8s-seg inference on 4-6 images and render a 2x2 or 2x3 annotated grid."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    selected = images[:6]
    nrows = 2
    ncols = 2 if len(selected) <= 4 else 3

    model = YOLO(str(weights_path), task="segment")
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    fig.suptitle(
        "YOLOv8s-seg v1 — Sample Segmentation Predictions (CPU, conf=0.25)",
        fontsize=13,
        fontweight="bold",
    )

    for idx, ax in enumerate(axes.flat):
        if idx < len(selected):
            img_path = selected[idx]
            pred = model.predict(
                source=str(img_path),
                conf=conf,
                imgsz=640,
                device="cpu",
                retina_masks=True,
                verbose=False,
            )[0]
            annotated_rgb = cv2.cvtColor(pred.plot(), cv2.COLOR_BGR2RGB)
            ax.imshow(annotated_rgb)

            if pred.boxes is not None and len(pred.boxes) > 0:
                tags = [
                    f"{model.names[int(c)]} {float(cf):.2f}"
                    for c, cf in zip(pred.boxes.cls, pred.boxes.conf)
                ]
                subtitle = ", ".join(tags[:3]) + (" ..." if len(tags) > 3 else "")
            else:
                subtitle = "no detections"

            ax.set_title(f"{img_path.name}\n{subtitle}", fontsize=9)
        else:
            ax.set_visible(False)
        ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved validation predictions grid ({len(selected)} images) -> {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 2x2 or 2x3 annotated mask predictions collage using best.pt on CPU."
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download cached sample images if local data/ or training_artifacts/ are empty.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    images = find_local_images(args.images_dir, limit=6)

    if not images:
        print(
            "[INFO] No local validation images found in data/ or training_artifacts/."
        )
        if args.no_download or args.images_dir is not None:
            print(
                "[ERROR] Provide sample road images via --images-dir <folder> or remove --no-download.",
                file=sys.stderr,
            )
            return 1
        print("[INFO] Downloading cached public road damage samples to data/val_samples/ ...")
        images = download_cached_samples()

    if not images:
        print(
            "[ERROR] Unable to locate or download sample road images for val_predictions.jpg.",
            file=sys.stderr,
        )
        return 1

    build_predictions_grid(args.weights, images, args.output, conf=args.conf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

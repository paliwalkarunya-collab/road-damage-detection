"""Download trained YOLOv8s-seg weights into models/yolov8s_seg_v1/ (or /tmp fallback) if missing."""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_BASE_URL = (
    "https://github.com/paliwalkarunya-collab/road-damage-detection/releases/download/v1.0.0"
)
TARGET_DIR = REPO_ROOT / "models" / "yolov8s_seg_v1"
FALLBACK_TARGET_DIR = Path("/tmp/road_damage_models/yolov8s_seg_v1")
MODEL_FILES = ("best.pt", "best_416.onnx")
MIN_VALID_BYTES = 1_048_576  # 1 MB minimum sanity threshold
USER_AGENT = "road-damage-detection-model-fetcher/1.0"


def _is_writable_dir(directory: Path) -> bool:
    """Return True if ``directory`` can be created and written to."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _download_file(url: str, dest: Path) -> int:
    """Stream a URL (following redirects) into ``dest`` and return byte count."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out_f:
            while chunk := resp.read(1024 * 1024):
                out_f.write(chunk)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        tmp_path.unlink(missing_ok=True)
        raise

    size_bytes = tmp_path.stat().st_size
    if size_bytes < MIN_VALID_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded file {dest.name} is too small ({size_bytes} bytes < {MIN_VALID_BYTES} bytes)."
        )

    tmp_path.replace(dest)
    return size_bytes


def ensure_models(target_dir: Path | None = None) -> tuple[Path, Path]:
    """Ensure ``best.pt`` and ``best_416.onnx`` exist locally, downloading any missing file."""
    preferred_dir = target_dir or TARGET_DIR
    existing_paths = [preferred_dir / name for name in MODEL_FILES]
    if all(p.exists() and p.stat().st_size >= MIN_VALID_BYTES for p in existing_paths):
        for p in existing_paths:
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {p} already exists ({size_mb:.2f} MB).")
        return existing_paths[0], existing_paths[1]

    dest_dir = preferred_dir if _is_writable_dir(preferred_dir) else FALLBACK_TARGET_DIR
    if dest_dir != preferred_dir:
        print(f"[INFO] {preferred_dir} is not writable; using fallback directory {dest_dir}.")
        dest_dir.mkdir(parents=True, exist_ok=True)

    base_url = os.environ.get("MODEL_BASE_URL", DEFAULT_MODEL_BASE_URL).strip().rstrip("/")
    if not base_url:
        raise ValueError("MODEL_BASE_URL environment variable is empty.")

    resolved_paths: list[Path] = []
    for filename in MODEL_FILES:
        # Reuse valid file in preferred_dir if present even when dest_dir fell back to /tmp
        preferred_file = preferred_dir / filename
        if preferred_file.exists() and preferred_file.stat().st_size >= MIN_VALID_BYTES:
            resolved_paths.append(preferred_file)
            continue

        dest_path = dest_dir / filename
        if dest_path.exists() and dest_path.stat().st_size >= MIN_VALID_BYTES:
            size_mb = dest_path.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {dest_path} already exists ({size_mb:.2f} MB).")
            resolved_paths.append(dest_path)
            continue

        download_url = f"{base_url}/{filename}"
        print(f"[DOWNLOADING] {download_url} -> {dest_path} ...")
        size_bytes = _download_file(download_url, dest_path)
        size_mb = size_bytes / (1024 * 1024)
        print(f"[OK] Downloaded {filename} ({size_mb:.2f} MB).")
        resolved_paths.append(dest_path)

    return resolved_paths[0], resolved_paths[1]


def main() -> int:
    try:
        ensure_models()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"[ERROR] Model download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

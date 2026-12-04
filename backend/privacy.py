"""Privacy blur for faces and vehicle license plates in saved road-damage snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

FACE_CASCADE_XML = "haarcascade_frontalface_default.xml"
PLATE_CASCADE_XML = "haarcascade_russian_plate_number.xml"


def _load_cascade(xml_filename: str) -> Any | None:
    """Safely load an OpenCV Haar cascade classifier, returning None if unavailable."""
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    data_mod = getattr(cv2, "data", None)
    cascades_dir = getattr(data_mod, "haarcascades", None) if data_mod is not None else None
    if not cascades_dir:
        return None
    xml_path = Path(cascades_dir) / xml_filename
    if not xml_path.exists():
        return None
    try:
        cascade = cv2.CascadeClassifier(str(xml_path))
    except (cv2.error, OSError, AttributeError):
        return None
    if cascade is None or cascade.empty():
        return None
    return cascade


FACE_CASCADE = _load_cascade(FACE_CASCADE_XML)
PLATE_CASCADE = _load_cascade(PLATE_CASCADE_XML)


def _detect_regions(cascade: Any | None, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Run conservative Haar detection on grayscale frame to avoid false positives on asphalt."""
    if cascade is None:
        return []
    try:
        empty_check = getattr(cascade, "empty", None)
        if callable(empty_check) and empty_check():
            return []
        rects = cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(24, 24),
        )
    except (cv2.error, AttributeError, ValueError):
        return []

    if rects is None or len(rects) == 0:
        return []
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]


def blur_sensitive_regions(
    image_bgr: np.ndarray,
    kernel_size: int = 35,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Detect faces and vehicle license plates and apply strong Gaussian blur over them.

    Returns ``(blurred_bgr, {"faces_blurred": int, "plates_blurred": int})``.
    """
    counts = {"faces_blurred": 0, "plates_blurred": 0}
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr, counts

    blurred = image_bgr.copy()
    if FACE_CASCADE is None and PLATE_CASCADE is None:
        return blurred, counts

    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    face_boxes = _detect_regions(FACE_CASCADE, gray)
    plate_boxes = _detect_regions(PLATE_CASCADE, gray)

    if not face_boxes and not plate_boxes:
        return blurred, counts

    img_h, img_w = blurred.shape[:2]
    k = max(31, kernel_size | 1)  # Enforce odd kernel >= 31

    def _blur_boxes(boxes: list[tuple[int, int, int, int]]) -> int:
        applied = 0
        for x, y, w, h in boxes:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            roi = blurred[y1:y2, x1:x2]
            blurred[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
            applied += 1
        return applied

    counts["faces_blurred"] = _blur_boxes(face_boxes)
    counts["plates_blurred"] = _blur_boxes(plate_boxes)
    return blurred, counts

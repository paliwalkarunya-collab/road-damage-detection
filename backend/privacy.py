"""Privacy blur for faces and vehicle license plates in saved road-damage snapshots."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FACE_CASCADE_XML = "haarcascade_frontalface_default.xml"
FACE_ALT2_CASCADE_XML = "haarcascade_frontalface_alt2.xml"
FACE_PROFILE_CASCADE_XML = "haarcascade_profileface.xml"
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
FACE_ALT2_CASCADE = _load_cascade(FACE_ALT2_CASCADE_XML)
FACE_PROFILE_CASCADE = _load_cascade(FACE_PROFILE_CASCADE_XML)
PLATE_CASCADE = _load_cascade(PLATE_CASCADE_XML)


def _is_cascade_ready(cascade: Any | None) -> bool:
    if cascade is None:
        return False
    empty_check = getattr(cascade, "empty", None)
    if callable(empty_check):
        try:
            return not bool(empty_check())
        except (cv2.error, AttributeError):
            return False
    return True


def get_loaded_cascade_counts() -> dict[str, int]:
    """Return counts of loaded face and plate Haar cascade classifiers."""
    return {
        "face": sum(
            1
            for cascade in (FACE_CASCADE, FACE_ALT2_CASCADE, FACE_PROFILE_CASCADE)
            if _is_cascade_ready(cascade)
        ),
        "plate": 1 if _is_cascade_ready(PLATE_CASCADE) else 0,
    }


def _detect_regions(
    cascade: Any | None,
    gray: np.ndarray,
    *,
    scale_factor: float,
    min_neighbors: int,
    min_size: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    """Run Haar cascade detection on a grayscale image safely."""
    if not _is_cascade_ready(cascade):
        return []
    try:
        rects = cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )
    except (cv2.error, AttributeError, ValueError):
        return []

    if rects is None or len(rects) == 0:
        return []
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]


def _box_iou_xywh(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _dedup_boxes_xywh(
    boxes: list[tuple[int, int, int, int]],
    iou_threshold: float = 0.45,
) -> list[tuple[int, int, int, int]]:
    """Merge duplicate detections across multiple cascades or contour passes."""
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for cand in ordered:
        if any(_box_iou_xywh(cand, existing) >= iou_threshold for existing in kept):
            continue
        kept.append(cand)
    return kept


def _detect_plate_contours(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Fallback OpenCV rectangular contour detector for bright white/yellow license plates."""
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(smoothed, 60, 180)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    _, bright_mask = cv2.threshold(smoothed, 135, 255, cv2.THRESH_BINARY)

    candidate_boxes: list[tuple[int, int, int, int]] = []
    for mask in (bright_mask, closed_edges):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h <= 0 or w < 28 or w > 350 or h < 10 or h > 110:
                continue
            aspect = w / float(h)
            if not (2.0 <= aspect <= 5.5):
                continue

            roi = gray[y : y + h, x : x + w]
            if roi.size == 0 or float(np.mean(roi)) < 135.0:
                continue

            mx = min(max(1, w // 10), max(0, (w - 4) // 2))
            my = min(max(1, h // 8), max(0, (h - 4) // 2))
            inner = roi[my : h - my, mx : w - mx]
            if inner.size == 0:
                inner = roi

            if float(np.std(inner)) < 20.0:
                continue

            sobel_x = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3)
            sobel_density = float((np.abs(sobel_x) > 45.0).mean())
            canny_density = float((cv2.Canny(inner, 50, 150) > 0).mean())
            if sobel_density >= 0.08 or canny_density >= 0.08:
                candidate_boxes.append((int(x), int(y), int(w), int(h)))

    return _dedup_boxes_xywh(candidate_boxes, iou_threshold=0.45)


def _pad_and_clamp_box(
    box: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.15,
) -> tuple[int, int, int, int] | None:
    x, y, w, h = box
    pad_x = round(w * pad_ratio)
    pad_y = round(h * pad_ratio)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _overlaps_excluded(
    xyxy: tuple[int, int, int, int],
    exclude_xyxy: list[tuple[float, float, float, float]],
) -> bool:
    x1, y1, x2, y2 = xyxy
    for ex1, ey1, ex2, ey2 in exclude_xyxy:
        if min(float(x2), ex2) > max(float(x1), ex1) and min(float(y2), ey2) > max(float(y1), ey1):
            return True
    return False


def blur_sensitive_regions(
    image_bgr: np.ndarray,
    kernel_size: int = 35,
    exclude_boxes: Sequence[Sequence[float]] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Detect faces and vehicle license plates and apply strong Gaussian blur over them.

    ``exclude_boxes`` accepts detected defect ``[x1, y1, x2, y2]`` pixel boxes that plate
    blurring must never overlap. Returns ``(blurred_bgr, {"faces_blurred": int, "plates_blurred": int})``.
    """
    counts = {"faces_blurred": 0, "plates_blurred": 0}
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr, counts

    blurred = image_bgr.copy()
    img_h, img_w = blurred.shape[:2]

    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    # Upscale frames narrower than 1400px by 1.5x so distant street faces are caught
    if img_w < 1400:
        face_scale = 1.5
        face_gray = cv2.resize(gray_eq, (0, 0), fx=face_scale, fy=face_scale, interpolation=cv2.INTER_LINEAR)
    else:
        face_scale = 1.0
        face_gray = gray_eq

    face_boxes_raw: list[tuple[int, int, int, int]] = []
    for cascade in (FACE_CASCADE, FACE_ALT2_CASCADE, FACE_PROFILE_CASCADE):
        detected = _detect_regions(
            cascade,
            face_gray,
            scale_factor=1.06,
            min_neighbors=3,
            min_size=(16, 16),
        )
        for x, y, w, h in detected:
            face_boxes_raw.append(
                (
                    round(x / face_scale),
                    round(y / face_scale),
                    round(w / face_scale),
                    round(h / face_scale),
                )
            )
    face_boxes = _dedup_boxes_xywh(face_boxes_raw, iou_threshold=0.45)

    plate_cascade_boxes = _detect_regions(
        PLATE_CASCADE,
        gray_eq,
        scale_factor=1.05,
        min_neighbors=2,
        min_size=(24, 8),
    )
    plate_contour_boxes = _detect_plate_contours(gray)
    plate_boxes = _dedup_boxes_xywh([*plate_cascade_boxes, *plate_contour_boxes], iou_threshold=0.45)

    if not face_boxes and not plate_boxes:
        return blurred, counts

    normalized_excludes: list[tuple[float, float, float, float]] = []
    if exclude_boxes:
        for box in exclude_boxes:
            if len(box) >= 4:
                normalized_excludes.append(
                    (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                )

    k = max(31, kernel_size | 1)  # Enforce odd kernel >= 31

    def _blur_boxes(
        boxes: list[tuple[int, int, int, int]],
        *,
        respect_excludes: bool,
    ) -> int:
        applied = 0
        for box in boxes:
            clamped = _pad_and_clamp_box(box, img_w, img_h, pad_ratio=0.15)
            if clamped is None:
                continue
            if respect_excludes and normalized_excludes and _overlaps_excluded(clamped, normalized_excludes):
                continue
            x1, y1, x2, y2 = clamped
            roi = blurred[y1:y2, x1:x2]
            blurred[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
            applied += 1
        return applied

    counts["faces_blurred"] = _blur_boxes(face_boxes, respect_excludes=False)
    counts["plates_blurred"] = _blur_boxes(plate_boxes, respect_excludes=bool(normalized_excludes))
    return blurred, counts

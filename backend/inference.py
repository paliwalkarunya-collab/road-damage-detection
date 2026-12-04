"""YOLOv8-seg inference engine for high-resolution image prediction and fast live streaming."""

from __future__ import annotations

import base64
import io
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

from backend.privacy import blur_sensitive_regions

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PT_WEIGHTS = REPO_ROOT / "models" / "yolov8s_seg_v1" / "best.pt"
DEFAULT_ONNX_WEIGHTS = REPO_ROOT / "models" / "yolov8s_seg_v1" / "best_416.onnx"

CLASS_NAMES: dict[int, str] = {0: "pothole", 1: "crack"}
# BGR colors for OpenCV overlays
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "pothole": (68, 68, 239),   # Coral/Red (#EF4444)
    "crack": (238, 211, 34),    # Cyan (#22D3EE)
}


def compute_severity(
    total_detections: int,
    pothole_count: int,
    total_damage_pct: float,
) -> str:
    """Assign road damage severity tier from detection count and union mask area percentage."""
    if total_detections == 0:
        return "none"
    if total_damage_pct > 5.0 or pothole_count >= 3:
        return "severe"
    if total_damage_pct >= 1.5:
        return "moderate"
    return "minor"


def _decode_image_bytes(image_bytes: bytes, apply_exif: bool = True) -> np.ndarray:
    """Decode raw image bytes into a BGR OpenCV ndarray, raising ValueError if invalid."""
    if not image_bytes:
        raise ValueError("Empty image payload.")

    if apply_exif:
        try:
            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                try:
                    pil_img = ImageOps.exif_transpose(pil_img)
                except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
                    pass
                rgb_img = pil_img.convert("RGB")
                return cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError, TypeError):
            # Fall back to OpenCV decoder before rejecting payload
            pass

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr_img is None or bgr_img.size == 0:
        raise ValueError("Uploaded file is not a valid image.")
    return bgr_img


def _resize_if_oversized(bgr_img: np.ndarray, max_side: int = 1600) -> np.ndarray:
    """Downscale high-megapixel phone uploads to keep retina_masks memory bounded on CPU."""
    h, w = bgr_img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr_img
    scale = max_side / float(longest)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _simplify_normalized_polygon(
    poly_norm: np.ndarray,
    max_points: int = 40,
) -> list[list[float]]:
    """Simplify normalized [0, 1] polygon vertices so WebSocket/JSON payloads stay lightweight."""
    if poly_norm is None or len(poly_norm) < 3:
        return []
    pts = np.asarray(poly_norm, dtype=np.float32)
    if len(pts) > max_points:
        contour = (pts * 1000.0).reshape(-1, 1, 2).astype(np.float32)
        arc = cv2.arcLength(contour, closed=True)
        approx = cv2.approxPolyDP(contour, 0.004 * arc, closed=True).reshape(-1, 2)
        if len(approx) >= 3:
            pts = approx / 1000.0
    pts = np.clip(pts, 0.0, 1.0)
    return [[round(float(x), 4), round(float(y), 4)] for x, y in pts]


def _draw_detections_on_image(
    bgr_img: np.ndarray,
    detections: list[dict[str, Any]],
    alpha: float = 0.42,
) -> np.ndarray:
    """Draw semi-transparent segmentation masks, polygon outlines, and labels onto a BGR image."""
    annotated = bgr_img.copy()
    if not detections:
        return annotated

    h, w = annotated.shape[:2]
    overlay = annotated.copy()
    scale_arr = np.array([[w, h]], dtype=np.float32)

    for det in detections:
        cls_name = det["class_name"]
        color = CLASS_COLORS_BGR.get(cls_name, (0, 255, 255))
        poly = det.get("polygon") or det.get("points") or []
        if len(poly) >= 3:
            pts = np.round(np.asarray(poly, dtype=np.float32) * scale_arr).astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)
        elif "bbox" in det:
            x1, y1, x2, y2 = [round(v) for v in det["bbox"]]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=-1)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness=2)

    blended = cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0)

    # Render crisp label pills after blending so text stays legible
    for det in detections:
        cls_name = det["class_name"]
        conf = float(det["confidence"])
        color = CLASS_COLORS_BGR.get(cls_name, (0, 255, 255))
        label_text = f"{cls_name} {conf:.2f}"

        if "bbox" in det:
            tx, ty = round(det["bbox"][0]), round(det["bbox"][1])
        elif "bbox_norm" in det:
            tx = round(det["bbox_norm"][0] * w)
            ty = round(det["bbox_norm"][1] * h)
        else:
            poly = det.get("polygon") or det.get("points") or [[0.02, 0.05]]
            tx = round(poly[0][0] * w)
            ty = round(poly[0][1] * h)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.48, min(w, h) / 900.0)
        thickness = 1 if font_scale < 0.6 else 2
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

        x_left = max(0, min(tx, w - tw - 8))
        y_top = max(th + baseline + 6, ty)
        cv2.rectangle(
            blended,
            (x_left, y_top - th - baseline - 6),
            (x_left + tw + 8, y_top),
            color,
            thickness=-1,
        )
        cv2.putText(
            blended,
            label_text,
            (x_left + 4, y_top - baseline - 3),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return blended


def _encode_jpeg(bgr_img: np.ndarray, quality: int = 88) -> bytes:
    """Encode BGR ndarray as JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image as JPEG.")
    return buf.tobytes()


class RoadDamageDetector:
    """Dual-backend YOLOv8-seg detector using PyTorch for uploads and ONNX for live streams."""

    def __init__(
        self,
        pt_weights_path: str | Path = DEFAULT_PT_WEIGHTS,
        onnx_weights_path: str | Path = DEFAULT_ONNX_WEIGHTS,
    ) -> None:
        self.pt_weights_path = Path(pt_weights_path)
        self.onnx_weights_path = Path(onnx_weights_path)

        if not self.pt_weights_path.exists():
            raise FileNotFoundError(
                f"Required PyTorch model weights not found at: {self.pt_weights_path}"
            )

        self.pt_model = YOLO(str(self.pt_weights_path), task="segment")
        self._pt_lock = threading.Lock()

        # On Hugging Face ZeroGPU spaces, `spaces` patches torch.cuda.is_available() outside
        # @spaces.GPU handlers; pin CPU unless an explicit real non-ZeroGPU CUDA device exists.
        explicit_device = os.environ.get("INFERENCE_DEVICE", "").strip()
        if explicit_device:
            self.pt_device = explicit_device
        elif os.environ.get("SPACE_ID") or "spaces" in sys.modules or not torch.cuda.is_available():
            self.pt_device = "cpu"
        else:
            self.pt_device = "0"

        if self.onnx_weights_path.exists():
            self.live_model = YOLO(str(self.onnx_weights_path), task="segment")
            self.live_backend = "onnx"
            self.live_device = "cpu"
        else:
            self.live_model = self.pt_model
            self.live_backend = "pytorch_fallback"
            self.live_device = self.pt_device
        self._live_lock = self._pt_lock if self.live_model is self.pt_model else threading.Lock()

        self.class_names = dict(CLASS_NAMES)
        if hasattr(self.pt_model, "names") and isinstance(self.pt_model.names, dict):
            self.class_names.update({int(k): str(v) for k, v in self.pt_model.names.items()})

    def predict_image(
        self,
        image_bytes: bytes,
        conf: float = 0.25,
        imgsz: int = 640,
    ) -> dict[str, Any]:
        """Run high-resolution segmentation on an uploaded image and return detections + base64 overlay."""
        bgr_img = _resize_if_oversized(_decode_image_bytes(image_bytes, apply_exif=True))
        h, w = bgr_img.shape[:2]
        total_pixels = float(h * w)

        t0 = time.perf_counter()
        with self._pt_lock:
            result = self.pt_model.predict(
                source=bgr_img,
                conf=conf,
                imgsz=imgsz,
                device=self.pt_device,
                retina_masks=True,
                verbose=False,
            )[0]
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        detections: list[dict[str, Any]] = []
        union_mask = np.zeros((h, w), dtype=bool)
        pothole_count = 0
        crack_count = 0

        if result.boxes is not None and len(result.boxes) > 0:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)

            masks_data = (
                result.masks.data.cpu().numpy()
                if result.masks is not None and result.masks.data is not None
                else None
            )
            masks_xyn = (
                result.masks.xyn
                if result.masks is not None and result.masks.xyn is not None
                else []
            )

            for idx, (cls_id, det_conf, box) in enumerate(zip(cls_ids, confs, boxes_xyxy)):
                cls_name = self.class_names.get(int(cls_id), str(cls_id))
                if cls_name == "pothole":
                    pothole_count += 1
                elif cls_name == "crack":
                    crack_count += 1

                det_area_pct = 0.0
                if masks_data is not None and idx < len(masks_data):
                    mask_arr = masks_data[idx]
                    if mask_arr.shape != (h, w):
                        mask_arr = cv2.resize(mask_arr, (w, h), interpolation=cv2.INTER_NEAREST)
                    mask_bin = mask_arr > 0.5
                    union_mask |= mask_bin
                    det_area_pct = round(float(mask_bin.sum() / total_pixels * 100.0), 4)

                raw_poly = masks_xyn[idx] if idx < len(masks_xyn) else np.empty((0, 2))
                poly_norm = _simplify_normalized_polygon(raw_poly)

                detections.append(
                    {
                        "class_name": cls_name,
                        "confidence": round(float(det_conf), 4),
                        "area_pct": det_area_pct,
                        "bbox": [round(float(v), 2) for v in box.tolist()],
                        "polygon": poly_norm,
                    }
                )

        total_damage_pct = round(float(union_mask.sum() / total_pixels * 100.0), 4)
        severity = compute_severity(len(detections), pothole_count, total_damage_pct)

        # Inference ran on untouched original frame; blur faces/plates before drawing preview
        exclude_boxes = [det["bbox"] for det in detections if "bbox" in det]
        blurred_bgr, privacy_blur = blur_sensitive_regions(bgr_img, exclude_boxes=exclude_boxes)
        annotated_bgr = _draw_detections_on_image(blurred_bgr, detections)
        annotated_b64 = base64.b64encode(_encode_jpeg(annotated_bgr, quality=88)).decode("ascii")

        return {
            "detections": detections,
            "severity": severity,
            "summary": {
                "pothole_count": pothole_count,
                "crack_count": crack_count,
                "total_damage_pct": total_damage_pct,
                "severity": severity,
                "inference_ms": inference_ms,
            },
            "privacy_blur": privacy_blur,
            "annotated_image_base64": annotated_b64,
        }

    def predict_live_frame(
        self,
        frame_bytes: bytes,
        conf: float = 0.30,
    ) -> dict[str, Any]:
        """Fast 416px segmentation returning lightweight normalized polygons without image re-encoding."""
        bgr_img = _decode_image_bytes(frame_bytes, apply_exif=False)
        h, w = bgr_img.shape[:2]

        t0 = time.perf_counter()
        with self._live_lock:
            result = self.live_model.predict(
                source=bgr_img,
                conf=conf,
                imgsz=416,
                device=self.live_device,
                retina_masks=False,
                verbose=False,
            )[0]
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        polygons: list[dict[str, Any]] = []
        pothole_count = 0
        crack_count = 0

        # Rasterize normalized polygons onto a compact 160x160 grid to compute
        # accurate aspect-ratio-safe union mask area with negligible overhead.
        grid_size = 160
        grid_pixels = float(grid_size * grid_size)
        union_grid = np.zeros((grid_size, grid_size), dtype=np.uint8)

        if result.boxes is not None and len(result.boxes) > 0:
            boxes_xyxyn = result.boxes.xyxyn.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            masks_xyn = (
                result.masks.xyn
                if result.masks is not None and result.masks.xyn is not None
                else []
            )

            for idx, (cls_id, det_conf, box_n) in enumerate(zip(cls_ids, confs, boxes_xyxyn)):
                cls_name = self.class_names.get(int(cls_id), str(cls_id))
                if cls_name == "pothole":
                    pothole_count += 1
                elif cls_name == "crack":
                    crack_count += 1

                raw_poly = masks_xyn[idx] if idx < len(masks_xyn) else np.empty((0, 2))
                poly_norm = _simplify_normalized_polygon(raw_poly)

                det_grid = np.zeros((grid_size, grid_size), dtype=np.uint8)
                if len(poly_norm) >= 3:
                    pts = np.round(np.asarray(poly_norm, dtype=np.float32) * grid_size).astype(
                        np.int32
                    )
                    cv2.fillPoly(det_grid, [pts], 1)
                else:
                    x1 = int(np.clip(box_n[0] * grid_size, 0, grid_size - 1))
                    y1 = int(np.clip(box_n[1] * grid_size, 0, grid_size - 1))
                    x2 = int(np.clip(box_n[2] * grid_size, x1 + 1, grid_size))
                    y2 = int(np.clip(box_n[3] * grid_size, y1 + 1, grid_size))
                    det_grid[y1:y2, x1:x2] = 1

                union_grid = np.bitwise_or(union_grid, det_grid)
                det_area_pct = round(float(det_grid.sum() / grid_pixels * 100.0), 4)

                polygons.append(
                    {
                        "class_name": cls_name,
                        "confidence": round(float(det_conf), 4),
                        "area_pct": det_area_pct,
                        "bbox_norm": [round(float(v), 4) for v in np.clip(box_n, 0.0, 1.0).tolist()],
                        "points": poly_norm,
                    }
                )

        total_damage_pct = round(float(union_grid.sum() / grid_pixels * 100.0), 4)
        severity = compute_severity(len(polygons), pothole_count, total_damage_pct)

        return {
            "polygons": polygons,
            "severity": severity,
            "total_damage_pct": total_damage_pct,
            "pothole_count": pothole_count,
            "crack_count": crack_count,
            "frame_size": {"width": w, "height": h},
            "inference_ms": inference_ms,
        }

    def render_masked_snapshot(
        self,
        frame_bytes: bytes,
        detections: list[dict[str, Any]],
    ) -> bytes:
        """Apply privacy blur to faces/plates, draw masks/labels, and encode JPEG for saved reports."""
        bgr_img = _decode_image_bytes(frame_bytes, apply_exif=False)
        img_h, img_w = bgr_img.shape[:2]
        exclude_boxes: list[list[float]] = []
        for det in detections:
            if "bbox" in det and len(det["bbox"]) >= 4:
                exclude_boxes.append([float(v) for v in det["bbox"][:4]])
            elif "bbox_norm" in det and len(det["bbox_norm"]) >= 4:
                x1n, y1n, x2n, y2n = det["bbox_norm"][:4]
                exclude_boxes.append(
                    [float(x1n) * img_w, float(y1n) * img_h, float(x2n) * img_w, float(y2n) * img_h]
                )
        blurred_bgr, _ = blur_sensitive_regions(bgr_img, exclude_boxes=exclude_boxes)
        annotated_bgr = _draw_detections_on_image(blurred_bgr, detections)
        return _encode_jpeg(annotated_bgr, quality=88)

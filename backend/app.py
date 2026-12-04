"""FastAPI backend for real-time road damage segmentation, WebSocket streaming, and GPS reporting."""

from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import cv2
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.dedup import DeduplicationGuard, select_primary_damage
from backend.inference import (
    CLASS_NAMES,
    DEFAULT_ONNX_WEIGHTS,
    DEFAULT_PT_WEIGHTS,
    RoadDamageDetector,
)
from backend.privacy import get_loaded_cascade_counts

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
DB_PATH = DATA_DIR / "reports.db"
METRICS_DIR = REPO_ROOT / "docs" / "metrics"
FRONTEND_DIR = REPO_ROOT / "frontend"
logger = logging.getLogger(__name__)


class SyncReportRequest(BaseModel):
    """Offline-queued mobile detection payload submitted when connectivity returns."""

    image_base64: str = Field(..., min_length=1)
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lng: float | None = Field(default=None, ge=-180.0, le=180.0)
    timestamp: str | None = Field(default=None)
    conf: float = Field(default=0.25, ge=0.01, le=1.0)


class ConnectionManager:
    """Tracks active dashboard WebSocket connections and broadcasts new report events."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._connections)
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except (WebSocketDisconnect, RuntimeError, OSError):
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)


def _decode_base64_image(raw_b64: str) -> bytes:
    """Decode raw or data-URL-prefixed base64 image text into raw bytes."""
    cleaned = raw_b64.strip()
    if "," in cleaned and cleaned.lower().startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    if not decoded:
        raise ValueError("Empty base64 image payload.")
    return decoded


def _extract_exif_gps(image_bytes: bytes) -> tuple[float | None, float | None]:
    """Extract decimal (lat, lng) GPS coordinates from EXIF metadata when present."""
    try:
        from PIL import ExifTags, Image

        with Image.open(io.BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return (None, None)
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
            if not gps_ifd:
                return (None, None)
            gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
            lat_vals = gps.get("GPSLatitude")
            lat_ref = gps.get("GPSLatitudeRef")
            lng_vals = gps.get("GPSLongitude")
            lng_ref = gps.get("GPSLongitudeRef")
            if not lat_vals or not lng_vals or len(lat_vals) < 3 or len(lng_vals) < 3:
                return (None, None)

            def _dms_to_deg(dms: Any, ref: Any) -> float:
                val = float(dms[0]) + (float(dms[1]) / 60.0) + (float(dms[2]) / 3600.0)
                ref_str = (
                    ref.decode("ascii", errors="ignore")
                    if isinstance(ref, bytes)
                    else str(ref or "")
                )
                if ref_str.upper().startswith(("S", "W")):
                    val = -abs(val)
                return val

            parsed_lat = _dms_to_deg(lat_vals, lat_ref)
            parsed_lng = _dms_to_deg(lng_vals, lng_ref)
            if -90.0 <= parsed_lat <= 90.0 and -180.0 <= parsed_lng <= 180.0:
                return (round(parsed_lat, 6), round(parsed_lng, 6))
    except (OSError, ValueError, TypeError, ZeroDivisionError, KeyError, AttributeError, IndexError):
        return (None, None)
    return (None, None)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _get_detector(app_instance: FastAPI) -> RoadDamageDetector:
    detector: RoadDamageDetector | None = getattr(app_instance.state, "detector", None)
    if detector is None:
        reason = getattr(
            app_instance.state,
            "detector_error",
            "Model weights are missing or failed to load.",
        )
        raise HTTPException(status_code=503, detail=reason)
    return detector


def _get_guard(app_instance: FastAPI) -> DeduplicationGuard:
    guard: DeduplicationGuard | None = getattr(app_instance.state, "guard", None)
    if guard is None:
        raise HTTPException(status_code=503, detail="Report persistence store is not initialized.")
    return guard


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Initialize SQLite persistence, snapshots directory, and YOLO models once at startup."""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    app_instance.state.guard = DeduplicationGuard(
        db_path=DB_PATH,
        snapshots_dir=SNAPSHOTS_DIR,
    )
    app_instance.state.dashboard_manager = ConnectionManager()

    pt_path = Path(os.environ.get("PT_WEIGHTS_PATH", str(DEFAULT_PT_WEIGHTS)))
    onnx_path = Path(os.environ.get("ONNX_WEIGHTS_PATH", str(DEFAULT_ONNX_WEIGHTS)))

    try:
        app_instance.state.detector = await asyncio.to_thread(
            RoadDamageDetector,
            pt_path,
            onnx_path,
        )
        app_instance.state.detector_error = None
    except FileNotFoundError as exc:
        logger.error("Model weights missing at startup: %s", exc)
        app_instance.state.detector = None
        app_instance.state.detector_error = str(exc)
    except Exception as exc:
        logger.exception("Failed to load model weights at startup")
        app_instance.state.detector = None
        app_instance.state.detector_error = f"Failed to load model weights: {exc}"

    yield


_fastapi_kwargs: dict[str, Any] = {}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _fastapi_kwargs["telemetry"] = {"logs": False}

app = FastAPI(
    title="Real-Time Pothole & Crack Detection API",
    version="1.0.0",
    description="YOLOv8s-seg inference, live phone WebSocket streaming, and GPS deduplicated reporting.",
    lifespan=lifespan,
    **_fastapi_kwargs,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Ensure unexpected server failures return JSON instead of plain-text 500 pages."""
    logger.exception("Unhandled server exception", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": f"Internal server error: {exc}"})

SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOTS_DIR)), name="snapshots")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    """Serve the live Leaflet map dashboard and image upload tester."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend dashboard not found.")
    return FileResponse(index_path)


@app.get("/camera", include_in_schema=False)
@app.get("/camera/", include_in_schema=False)
async def serve_camera() -> FileResponse:
    """Serve the mobile live camera scanner UI."""
    camera_path = FRONTEND_DIR / "camera.html"
    if not camera_path.exists():
        raise HTTPException(status_code=404, detail="Frontend camera scanner not found.")
    return FileResponse(camera_path)


@app.get("/reports-view", include_in_schema=False)
@app.get("/reports-view/", include_in_schema=False)
async def serve_reports_view() -> FileResponse:
    """Serve the dedicated full-screen reports browser and inspection UI."""
    reports_path = FRONTEND_DIR / "reports.html"
    if not reports_path.exists():
        raise HTTPException(status_code=404, detail="Frontend reports view not found.")
    return FileResponse(reports_path)


@app.get("/health")
async def health() -> JSONResponse:
    """Report service health, loaded model paths, and active class mapping."""
    detector: RoadDamageDetector | None = getattr(app.state, "detector", None)
    if detector is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "detail": getattr(app.state, "detector_error", "Model weights not loaded."),
                "models": {},
                "classes": {str(k): v for k, v in CLASS_NAMES.items()},
                "opencv_version": cv2.__version__,
                "privacy_cascades_loaded": get_loaded_cascade_counts(),
            },
        )

    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "models": {
                "image_model": detector.pt_weights_path.name,
                "live_model": (
                    detector.onnx_weights_path.name
                    if detector.live_backend == "onnx"
                    else detector.pt_weights_path.name
                ),
                "live_backend": detector.live_backend,
            },
            "classes": {str(k): v for k, v in detector.class_names.items()},
            "opencv_version": cv2.__version__,
            "privacy_cascades_loaded": get_loaded_cascade_counts(),
        },
    )


@app.get("/metrics")
async def get_metrics() -> dict[str, Any]:
    """Return stored test-set evaluation metrics and CPU ONNX benchmark results."""
    v1_metrics = _read_json_if_exists(METRICS_DIR / "v1_test_metrics.json")
    if v1_metrics is None:
        raise HTTPException(status_code=404, detail="docs/metrics/v1_test_metrics.json not found.")

    payload: dict[str, Any] = dict(v1_metrics)
    payload["v1"] = v1_metrics

    v2_metrics = _read_json_if_exists(METRICS_DIR / "v2_test_metrics.json")
    if v2_metrics is not None:
        payload["v2"] = v2_metrics

    onnx_bench = _read_json_if_exists(METRICS_DIR / "onnx_cpu_benchmark.json")
    if onnx_bench is not None:
        payload["onnx_cpu_benchmark"] = onnx_bench

    return payload


@app.post("/predict")
async def predict(
    file: Annotated[UploadFile, File(...)],
    conf: Annotated[float, Query(ge=0.01, le=1.0)] = 0.25,
    lat: Annotated[float | None, Query(ge=-90.0, le=90.0)] = None,
    lng: Annotated[float | None, Query(ge=-180.0, le=180.0)] = None,
    lon: Annotated[float | None, Query(ge=-180.0, le=180.0)] = None,
    save_report: Annotated[bool, Query()] = False,
    bypass_dedup: Annotated[bool, Query()] = False,
    timestamp: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """Run high-resolution 640px segmentation on an uploaded image (optionally logging report)."""
    detector = _get_detector(app)
    effective_lng = lng if lng is not None else lon

    if file.content_type and not (
        file.content_type.startswith("image/")
        or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Upload an image file.",
        )

    image_bytes = await file.read()
    try:
        result = await asyncio.to_thread(detector.predict_image, image_bytes, conf, 640)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, cv2.error, OSError, MemoryError) as exc:
        logger.exception("Image prediction failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    if save_report and lat is None and effective_lng is None:
        exif_lat, exif_lng = await asyncio.to_thread(_extract_exif_gps, image_bytes)
        if exif_lat is not None and exif_lng is not None:
            lat, effective_lng = exif_lat, exif_lng

    response_payload: dict[str, Any] = {
        "detections": result["detections"],
        "severity": result["severity"],
        "summary": result["summary"],
        "coordinates": {"lat": lat, "lng": effective_lng},
        "privacy_blur": result.get("privacy_blur", {"faces_blurred": 0, "plates_blurred": 0}),
        "annotated_image_base64": result["annotated_image_base64"],
        "saved_report": None,
    }

    if save_report:
        guard = _get_guard(app)
        dashboard_manager: ConnectionManager = app.state.dashboard_manager
        detections = result["detections"]
        if not detections:
            response_payload.update(
                {
                    "report_created": False,
                    "dedup_skipped": False,
                    "report": None,
                    "saved_report": None,
                }
            )
        else:
            primary_cls, primary_conf = select_primary_damage(detections)
            summary = result["summary"]

            def _build_snapshot(b64_img: str = result["annotated_image_base64"]) -> bytes:
                return base64.b64decode(b64_img)

            created_report = await asyncio.to_thread(
                guard.create_report_if_unique,
                primary_cls,
                summary["severity"],
                primary_conf,
                summary["total_damage_pct"],
                summary["pothole_count"],
                summary["crack_count"],
                lat,
                effective_lng,
                _build_snapshot,
                timestamp,
                bypass_dedup=bypass_dedup,
                detections_meta=detections,
                source="upload",
                privacy_blur=response_payload["privacy_blur"],
            )
            if created_report is not None:
                await dashboard_manager.broadcast(
                    {"event": "new_report", "report": created_report}
                )
                response_payload.update(
                    {
                        "report_created": True,
                        "dedup_skipped": False,
                        "report": created_report,
                        "saved_report": created_report,
                    }
                )
            else:
                response_payload.update(
                    {
                        "report_created": False,
                        "dedup_skipped": True,
                        "report": None,
                        "saved_report": None,
                    }
                )

    return response_payload


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    """Stream live camera frames, return fast 416px polygons, and log confirmed GPS reports."""
    await websocket.accept()

    detector: RoadDamageDetector | None = getattr(app.state, "detector", None)
    if detector is None:
        await websocket.send_json(
            {
                "error": getattr(app.state, "detector_error", "Model weights not loaded."),
                "status": 503,
            }
        )
        await websocket.close(code=1013)
        return

    guard = _get_guard(app)
    dashboard_manager: ConnectionManager = app.state.dashboard_manager

    # Per-connection 2-consecutive-frame confirmation buffer
    consecutive_class: str | None = None
    consecutive_count = 0

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            lat: float | None = None
            lng: float | None = None
            conf = 0.30
            auto_report = True

            try:
                if message.get("bytes") is not None:
                    frame_bytes = message["bytes"]
                elif message.get("text") is not None:
                    payload = json.loads(message["text"])
                    raw_b64 = payload.get("frame") or payload.get("image") or payload.get("image_base64")
                    if not raw_b64:
                        await websocket.send_json({"error": "Missing base64 'frame' field."})
                        continue
                    frame_bytes = _decode_base64_image(str(raw_b64))
                    lat = float(payload["lat"]) if payload.get("lat") is not None else None
                    lng = float(payload["lng"]) if payload.get("lng") is not None else None
                    conf = float(payload.get("conf", 0.30))
                    auto_report = bool(payload.get("auto_report", True))
                else:
                    continue

                live_res = await asyncio.to_thread(detector.predict_live_frame, frame_bytes, conf)
            except (ValueError, json.JSONDecodeError, TypeError) as exc:
                await websocket.send_json({"error": str(exc)})
                continue

            polygons = live_res["polygons"]
            if not polygons:
                consecutive_class = None
                consecutive_count = 0
                confirmed = False
            else:
                primary_cls, primary_conf = select_primary_damage(polygons)
                if primary_cls == consecutive_class:
                    consecutive_count += 1
                else:
                    consecutive_class = primary_cls
                    consecutive_count = 1
                confirmed = consecutive_count >= 2

            report_created = False
            report_id: int | None = None
            dedup_skipped = False
            created_report: dict[str, Any] | None = None

            if confirmed and auto_report and polygons:
                primary_cls, primary_conf = select_primary_damage(polygons)
                snapshot_fn = partial(detector.render_masked_snapshot, frame_bytes, polygons)

                created_report = await asyncio.to_thread(
                    guard.create_report_if_unique,
                    primary_cls,
                    live_res["severity"],
                    primary_conf,
                    live_res["total_damage_pct"],
                    live_res["pothole_count"],
                    live_res["crack_count"],
                    lat,
                    lng,
                    snapshot_fn,
                    None,
                    detections_meta=polygons,
                    source="live",
                )
                if created_report is not None:
                    report_created = True
                    report_id = int(created_report["id"])
                    await dashboard_manager.broadcast(
                        {"event": "new_report", "report": created_report}
                    )
                else:
                    dedup_skipped = True

            await websocket.send_json(
                {
                    **live_res,
                    "confirmed": confirmed,
                    "consecutive_count": consecutive_count,
                    "report_created": report_created,
                    "report_id": report_id,
                    "dedup_skipped": dedup_skipped,
                    "report": created_report,
                }
            )
    except WebSocketDisconnect:
        pass


@app.post("/reports/sync")
async def sync_offline_report(payload: SyncReportRequest) -> dict[str, Any]:
    """Process an offline-queued mobile image + GPS report when connectivity returns."""
    detector = _get_detector(app)
    guard = _get_guard(app)
    dashboard_manager: ConnectionManager = app.state.dashboard_manager

    try:
        frame_bytes = _decode_base64_image(payload.image_base64)
        pred = await asyncio.to_thread(detector.predict_image, frame_bytes, payload.conf, 640)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    detections = pred["detections"]
    if not detections:
        return {
            "accepted": False,
            "reason": "no_damage_detected",
            "dedup_skipped": False,
            "report": None,
        }

    primary_cls, primary_conf = select_primary_damage(detections)
    summary = pred["summary"]

    def _build_snapshot() -> bytes:
        return base64.b64decode(pred["annotated_image_base64"])

    created_report = await asyncio.to_thread(
        guard.create_report_if_unique,
        primary_cls,
        summary["severity"],
        primary_conf,
        summary["total_damage_pct"],
        summary["pothole_count"],
        summary["crack_count"],
        payload.lat,
        payload.lng,
        _build_snapshot,
        payload.timestamp,
        detections_meta=detections,
        source="offline_sync",
        privacy_blur=pred.get("privacy_blur"),
    )

    if created_report is None:
        return {
            "accepted": False,
            "reason": "duplicate_suppressed",
            "dedup_skipped": True,
            "report": None,
        }

    await dashboard_manager.broadcast({"event": "new_report", "report": created_report})
    return {
        "accepted": True,
        "dedup_skipped": False,
        "report": created_report,
    }


@app.get("/reports")
async def list_reports() -> dict[str, Any]:
    """Return all saved road damage reports ordered newest first."""
    guard = _get_guard(app)
    reports = await asyncio.to_thread(guard.list_reports)
    return {"reports": reports, "count": len(reports)}


@app.delete("/reports/{report_id}")
async def delete_single_report(report_id: int) -> dict[str, Any]:
    """Delete an individual saved report and broadcast the removal to dashboards."""
    guard = _get_guard(app)
    dashboard_manager: ConnectionManager = app.state.dashboard_manager
    deleted = await asyncio.to_thread(guard.delete_report, report_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail=f"Report #{report_id} not found.")
    await dashboard_manager.broadcast({"event": "report_deleted", "report_id": report_id})
    return {"status": "deleted", "deleted_id": report_id}


@app.delete("/reports")
async def delete_reports() -> dict[str, Any]:
    """Clear all saved reports and snapshots (e.g., before starting a new road test)."""
    guard = _get_guard(app)
    dashboard_manager: ConnectionManager = app.state.dashboard_manager
    deleted_count = await asyncio.to_thread(guard.clear_reports)
    await dashboard_manager.broadcast({"event": "reports_cleared"})
    return {"status": "cleared", "deleted_count": deleted_count}


@app.websocket("/ws/dashboard")
async def ws_dashboard(websocket: WebSocket) -> None:
    """Real-time WebSocket feed pushing newly created defect reports to dashboards."""
    manager: ConnectionManager = app.state.dashboard_manager
    await manager.connect(websocket)
    try:
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_text("pong")
    except (WebSocketDisconnect, RuntimeError, OSError):
        await manager.disconnect(websocket)

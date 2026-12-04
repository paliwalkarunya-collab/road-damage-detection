"""Unit and integration tests for Ticket T-04 FastAPI backend, inference, and deduplication."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import backend.app as app_module
import backend.privacy as privacy_module
from backend.dedup import DeduplicationGuard, haversine_distance_m
from backend.inference import RoadDamageDetector, compute_severity
from backend.privacy import blur_sensitive_regions


def _make_dummy_jpeg(width: int = 416, height: int = 416) -> bytes:
    """Create a valid synthetic asphalt-colored JPEG byte payload."""
    arr = np.full((height, width, 3), 90, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_haversine_distance_m() -> None:
    assert haversine_distance_m(28.6139, 77.2090, 28.6139, 77.2090) == 0.0
    # ~0.0001 deg latitude is ~11.12 meters
    dist_small = haversine_distance_m(28.6139, 77.2090, 28.6140, 77.2090)
    assert 10.5 <= dist_small <= 11.8


def test_compute_severity_tiers() -> None:
    assert compute_severity(0, 0, 0.0) == "none"
    assert compute_severity(1, 1, 0.8) == "minor"
    assert compute_severity(1, 1, 1.5) == "moderate"
    assert compute_severity(2, 2, 5.0) == "moderate"
    assert compute_severity(1, 1, 5.01) == "severe"
    assert compute_severity(3, 3, 0.5) == "severe"


def test_deduplication_guard_distance_and_cooldown(tmp_path: Path) -> None:
    guard = DeduplicationGuard(
        db_path=tmp_path / "reports.db",
        snapshots_dir=tmp_path / "snapshots",
        distance_m=12.0,
        cooldown_sec=15.0,
    )
    img_bytes = _make_dummy_jpeg(160, 120)

    first = guard.create_report_if_unique(
        damage_type="pothole",
        severity="moderate",
        confidence=0.88,
        area_pct=2.4,
        pothole_count=1,
        crack_count=0,
        lat=28.61390,
        lng=77.20900,
        snapshot_builder=lambda: img_bytes,
        timestamp="2026-12-02T10:00:00Z",
    )
    assert first is not None
    assert first["damage_type"] == "pothole"
    assert first["image_url"].startswith("/snapshots/")
    assert (tmp_path / "snapshots" / Path(first["image_url"]).name).exists()

    # ~5.5m away, same class -> suppressed
    dup_same_cls = guard.create_report_if_unique(
        damage_type="pothole",
        severity="minor",
        confidence=0.81,
        area_pct=1.0,
        pothole_count=1,
        crack_count=0,
        lat=28.61395,
        lng=77.20900,
        snapshot_builder=lambda: img_bytes,
        timestamp="2026-12-02T10:00:25Z",
    )
    assert dup_same_cls is None

    # ~5.5m away, different class ('crack') -> accepted
    diff_cls = guard.create_report_if_unique(
        damage_type="crack",
        severity="minor",
        confidence=0.72,
        area_pct=0.6,
        pothole_count=0,
        crack_count=1,
        lat=28.61395,
        lng=77.20900,
        snapshot_builder=lambda: img_bytes,
        timestamp="2026-12-02T10:00:05Z",
    )
    assert diff_cls is not None

    # ~22m away, same class ('pothole') -> accepted
    far_pothole = guard.create_report_if_unique(
        damage_type="pothole",
        severity="severe",
        confidence=0.92,
        area_pct=6.2,
        pothole_count=1,
        crack_count=0,
        lat=28.61410,
        lng=77.20900,
        snapshot_builder=lambda: img_bytes,
        timestamp="2026-12-02T10:00:08Z",
    )
    assert far_pothole is not None

    # Missing GPS within 15s cooldown -> suppressed; after 15s -> accepted
    no_gps_dup = guard.create_report_if_unique(
        damage_type="crack",
        severity="minor",
        confidence=0.65,
        area_pct=0.4,
        pothole_count=0,
        crack_count=1,
        lat=None,
        lng=None,
        snapshot_builder=lambda: img_bytes,
        timestamp="2026-12-02T10:00:15Z",
    )
    assert no_gps_dup is None

    no_gps_ok = guard.create_report_if_unique(
        damage_type="crack",
        severity="minor",
        confidence=0.68,
        area_pct=0.5,
        pothole_count=0,
        crack_count=1,
        lat=None,
        lng=None,
        snapshot_builder=lambda: img_bytes,
        timestamp="2026-12-02T10:00:25Z",
    )
    assert no_gps_ok is not None

    listed = guard.list_reports()
    assert len(listed) == 4
    assert listed[0]["timestamp"] >= listed[-1]["timestamp"]

    deleted = guard.clear_reports()
    assert deleted == 4
    assert guard.list_reports() == []
    assert list((tmp_path / "snapshots").glob("*")) == []


def test_detector_real_weights_and_snapshot() -> None:
    detector = RoadDamageDetector()
    assert detector.live_backend == "onnx"

    jpeg_bytes = _make_dummy_jpeg(480, 360)
    img_res = detector.predict_image(jpeg_bytes, conf=0.25, imgsz=640)
    assert {"detections", "severity", "summary", "annotated_image_base64"} <= set(img_res)
    assert base64.b64decode(img_res["annotated_image_base64"]).startswith(b"\xff\xd8")

    live_res = detector.predict_live_frame(jpeg_bytes, conf=0.30)
    assert "annotated_image_base64" not in live_res
    assert {"polygons", "severity", "inference_ms"} <= set(live_res)

    masked_jpg = detector.render_masked_snapshot(
        jpeg_bytes,
        [
            {
                "class_name": "pothole",
                "confidence": 0.91,
                "area_pct": 2.1,
                "points": [[0.2, 0.2], [0.5, 0.2], [0.5, 0.5], [0.2, 0.5]],
                "bbox_norm": [0.2, 0.2, 0.5, 0.5],
            }
        ],
    )
    assert masked_jpg.startswith(b"\xff\xd8")


def test_api_endpoints_and_websockets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "DB_PATH", tmp_path / "test_reports.db")
    monkeypatch.setattr(app_module, "SNAPSHOTS_DIR", tmp_path / "snapshots")

    jpeg_bytes = _make_dummy_jpeg(416, 416)
    b64_frame = base64.b64encode(jpeg_bytes).decode("ascii")

    with TestClient(app_module.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["classes"] == {"0": "pothole", "1": "crack"}
        assert health_data["opencv_version"] == cv2.__version__
        assert {"face", "plate"} <= set(health_data["privacy_cascades_loaded"])
        assert isinstance(health_data["privacy_cascades_loaded"]["face"], int)
        assert isinstance(health_data["privacy_cascades_loaded"]["plate"], int)

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_data = metrics_resp.json()
        assert metrics_data["overall"]["mask_map50"] == 0.724
        assert metrics_data["onnx_cpu_benchmark"]["fps"] >= 5.0

        # Invalid upload rejected with HTTP 400
        bad_resp = client.post(
            "/predict",
            files={"file": ("notes.txt", b"not an image", "text/plain")},
        )
        assert bad_resp.status_code == 400

        # Valid upload succeeds
        ok_resp = client.post(
            "/predict?conf=0.25&lat=28.6139&lng=77.2090",
            files={"file": ("road.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert ok_resp.status_code == 200
        pred_data = ok_resp.json()
        assert pred_data["coordinates"] == {"lat": 28.6139, "lng": 77.2090}
        assert "annotated_image_base64" in pred_data

        # Test 2-frame confirmation + dedup + dashboard broadcast using mocked live/image detections
        sample_live_detection = {
            "polygons": [
                {
                    "class_name": "pothole",
                    "confidence": 0.90,
                    "area_pct": 2.5,
                    "bbox_norm": [0.2, 0.2, 0.5, 0.5],
                    "points": [[0.2, 0.2], [0.5, 0.2], [0.5, 0.5], [0.2, 0.5]],
                }
            ],
            "severity": "moderate",
            "total_damage_pct": 2.5,
            "pothole_count": 1,
            "crack_count": 0,
            "frame_size": {"width": 416, "height": 416},
            "inference_ms": 12.0,
        }
        sample_image_detection = {
            "detections": [
                {
                    "class_name": "crack",
                    "confidence": 0.85,
                    "area_pct": 1.1,
                    "bbox": [50.0, 50.0, 200.0, 200.0],
                    "polygon": [[0.12, 0.12], [0.48, 0.12], [0.48, 0.48]],
                }
            ],
            "severity": "minor",
            "summary": {
                "pothole_count": 0,
                "crack_count": 1,
                "total_damage_pct": 1.1,
                "severity": "minor",
                "inference_ms": 20.0,
            },
            "annotated_image_base64": b64_frame,
        }

        detector = app_module.app.state.detector
        with (
            patch.object(detector, "predict_live_frame", return_value=sample_live_detection),
            patch.object(detector, "predict_image", return_value=sample_image_detection),
            client.websocket_connect("/ws/dashboard") as ws_dash,
            client.websocket_connect("/ws/live") as ws_live,
        ):
            # Frame 1 -> not yet confirmed
            ws_live.send_json({"frame": b64_frame, "lat": 28.6139, "lng": 77.2090})
            msg1 = ws_live.receive_json()
            assert msg1["confirmed"] is False
            assert msg1["report_created"] is False

            # Frame 2 -> confirmed & persisted & broadcast to dashboard
            ws_live.send_json({"frame": b64_frame, "lat": 28.6139, "lng": 77.2090})
            msg2 = ws_live.receive_json()
            assert msg2["confirmed"] is True
            assert msg2["report_created"] is True
            assert msg2["dedup_skipped"] is False
            assert msg2["report_id"] is not None

            dash_event = ws_dash.receive_json()
            assert dash_event["event"] == "new_report"
            assert dash_event["report"]["id"] == msg2["report_id"]

            # Frame 3 at same location -> confirmed but suppressed by DeduplicationGuard
            ws_live.send_json({"frame": b64_frame, "lat": 28.6139, "lng": 77.2090})
            msg3 = ws_live.receive_json()
            assert msg3["confirmed"] is True
            assert msg3["report_created"] is False
            assert msg3["dedup_skipped"] is True

            # Offline sync for a crack report -> accepted and broadcast
            sync_resp = client.post(
                "/reports/sync",
                json={
                    "image_base64": f"data:image/jpeg;base64,{b64_frame}",
                    "lat": 28.6150,
                    "lng": 77.2100,
                    "timestamp": "2026-12-02T11:00:00Z",
                },
            )
            assert sync_resp.status_code == 200
            assert sync_resp.json()["accepted"] is True

            dash_sync_event = ws_dash.receive_json()
            assert dash_sync_event["event"] == "new_report"
            assert dash_sync_event["report"]["damage_type"] == "crack"

        # Check GET /reports and DELETE /reports
        list_resp = client.get("/reports")
        assert list_resp.status_code == 200
        assert list_resp.json()["count"] == 2

        del_resp = client.delete("/reports")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted_count"] == 2
        assert client.get("/reports").json()["count"] == 0


def test_missing_weights_returns_503(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "DB_PATH", tmp_path / "missing_reports.db")
    monkeypatch.setattr(app_module, "SNAPSHOTS_DIR", tmp_path / "snapshots")
    monkeypatch.setenv("PT_WEIGHTS_PATH", str(tmp_path / "nonexistent_best.pt"))
    monkeypatch.setenv("ONNX_WEIGHTS_PATH", str(tmp_path / "nonexistent_best.onnx"))

    with TestClient(app_module.app) as client:
        assert client.get("/health").status_code == 503
        resp = client.post(
            "/predict",
            files={"file": ("road.jpg", _make_dummy_jpeg(), "image/jpeg")},
        )
        assert resp.status_code == 503


def test_zerogpu_forces_cpu_and_handles_large_and_corrupt_exif_images(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("SPACE_ID", "demo/road-damage-detection")
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    detector = RoadDamageDetector()
    assert detector.pt_device == "cpu"
    assert detector.live_device == "cpu"

    # Build oversized 2000x1500 JPEG with malformed EXIF tag bytes
    large_arr = np.full((1500, 2000, 3), 110, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(large_arr, mode="RGB").save(buf, format="JPEG", quality=80, exif=b"Exif\x00\x00BAD")
    res = detector.predict_image(buf.getvalue(), conf=0.25, imgsz=640)
    assert res["severity"] in {"none", "minor", "moderate", "severe"}

    # Unhandled inference failure returns JSON {"detail": ...} instead of plain text
    monkeypatch.setattr(app_module, "DB_PATH", tmp_path / "err_reports.db")
    monkeypatch.setattr(app_module, "SNAPSHOTS_DIR", tmp_path / "snapshots")
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    with (
        TestClient(app_module.app, raise_server_exceptions=False) as client,
        patch.object(
            RoadDamageDetector,
            "predict_image",
            side_effect=RuntimeError("simulated backend error"),
        ),
    ):
        err_resp = client.post(
            "/predict",
            files={"file": ("road.jpg", _make_dummy_jpeg(), "image/jpeg")},
        )
        assert err_resp.status_code == 500
        assert err_resp.headers["content-type"].startswith("application/json")
        assert "simulated backend error" in err_resp.json()["detail"]


def test_privacy_blur_and_predict_save_report(tmp_path: Path, monkeypatch) -> None:
    # Blank frame passes through cleanly without errors
    blank = np.full((120, 160, 3), 95, dtype=np.uint8)
    out_blank, counts_blank = blur_sensitive_regions(blank)
    assert out_blank.shape == blank.shape
    assert out_blank.dtype == blank.dtype
    assert counts_blank == {"faces_blurred": 0, "plates_blurred": 0}

    # Verify Gaussian blur executes cleanly when cascades detect regions
    synthetic = np.full((120, 160, 3), 20, dtype=np.uint8)
    synthetic[20:60, 30:70] = 240  # high-contrast square for face ROI
    synthetic[70:100, 80:140] = 250  # high-contrast rectangle for plate ROI

    class _FakeCascade:
        def __init__(self, boxes: list[tuple[int, int, int, int]], base_w: int = 160) -> None:
            self._boxes = boxes
            self._base_w = base_w

        def empty(self) -> bool:
            return False

        def detectMultiScale(self, gray, *_args, **_kwargs):
            scale = gray.shape[1] / float(self._base_w)
            return np.array(
                [
                    (round(x * scale), round(y * scale), round(w * scale), round(h * scale))
                    for (x, y, w, h) in self._boxes
                ],
                dtype=np.int32,
            )

    monkeypatch.setattr(privacy_module, "FACE_CASCADE", _FakeCascade([(20, 10, 60, 60)]))
    monkeypatch.setattr(privacy_module, "FACE_ALT2_CASCADE", None)
    monkeypatch.setattr(privacy_module, "FACE_PROFILE_CASCADE", None)
    monkeypatch.setattr(privacy_module, "PLATE_CASCADE", _FakeCascade([(70, 65, 80, 45)]))

    blurred, counts = blur_sensitive_regions(synthetic)
    assert counts == {"faces_blurred": 1, "plates_blurred": 1}
    assert blurred.shape == synthetic.shape
    assert not np.array_equal(blurred, synthetic)

    # Verify OpenCV fallback catches bright rectangular plates with dark text and respects exclude_boxes
    monkeypatch.setattr(privacy_module, "FACE_CASCADE", None)
    monkeypatch.setattr(privacy_module, "PLATE_CASCADE", None)
    plate_scene = np.full((240, 360, 3), 55, dtype=np.uint8)
    cv2.rectangle(plate_scene, (100, 90), (250, 130), (242, 242, 242), thickness=-1)
    cv2.putText(
        plate_scene,
        "MH31AB",
        (108, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (20, 20, 20),
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    blurred_plate, plate_counts = blur_sensitive_regions(plate_scene)
    assert plate_counts["plates_blurred"] >= 1
    assert not np.array_equal(blurred_plate[90:130, 100:250], plate_scene[90:130, 100:250])

    excluded_out, excluded_counts = blur_sensitive_regions(
        plate_scene,
        exclude_boxes=[[95.0, 85.0, 255.0, 135.0]],
    )
    assert excluded_counts["plates_blurred"] == 0
    assert np.array_equal(excluded_out, plate_scene)

    # Verify POST /predict supports privacy_blur + save_report=true + lon alias
    monkeypatch.setattr(app_module, "DB_PATH", tmp_path / "save_predict.db")
    monkeypatch.setattr(app_module, "SNAPSHOTS_DIR", tmp_path / "snapshots")
    jpeg_bytes = _make_dummy_jpeg(416, 416)
    b64_frame = base64.b64encode(jpeg_bytes).decode("ascii")

    mocked_pred = {
        "detections": [
            {
                "class_name": "pothole",
                "confidence": 0.91,
                "area_pct": 2.2,
                "bbox": [40.0, 40.0, 180.0, 180.0],
                "polygon": [[0.1, 0.1], [0.43, 0.1], [0.43, 0.43]],
            }
        ],
        "severity": "moderate",
        "summary": {
            "pothole_count": 1,
            "crack_count": 0,
            "total_damage_pct": 2.2,
            "severity": "moderate",
            "inference_ms": 15.0,
        },
        "privacy_blur": {"faces_blurred": 1, "plates_blurred": 0},
        "annotated_image_base64": b64_frame,
    }

    with (
        TestClient(app_module.app) as client,
        patch.object(RoadDamageDetector, "predict_image", return_value=mocked_pred),
    ):
        resp = client.post(
            "/predict?save_report=true&lat=21.1458&lon=79.0882&timestamp=2026-12-05T01:00:00Z",
            files={"file": ("offline_capture.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["privacy_blur"] == {"faces_blurred": 1, "plates_blurred": 0}
        assert data["coordinates"] == {"lat": 21.1458, "lng": 79.0882}
        assert data["report_created"] is True
        assert data["report"]["lat"] == 21.1458
        assert data["report"]["lng"] == 79.0882
        assert data["saved_report"]["id"] == data["report"]["id"]
        assert client.get("/reports").json()["count"] == 1

        # Second upload at identical coords succeeds when bypass_dedup=true
        second_resp = client.post(
            "/predict?save_report=true&lat=21.1458&lon=79.0882&bypass_dedup=true",
            files={"file": ("manual_upload.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert second_resp.status_code == 200
        second_data = second_resp.json()
        assert second_data["report_created"] is True
        saved = second_data["saved_report"]
        assert saved is not None
        assert saved["source"] == "upload"
        assert saved["detection_count"] == 1
        snap_file = (tmp_path / "snapshots") / Path(saved["image_url"]).name
        assert snap_file.is_file()
        assert client.get("/reports").json()["count"] == 2

        # Delete individual report cleanly removes row and snapshot without clearing others
        del_resp = client.delete(f"/reports/{saved['id']}")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"status": "deleted", "deleted_id": saved["id"]}
        assert not snap_file.exists()
        assert client.get("/reports").json()["count"] == 1
        assert client.delete(f"/reports/{saved['id']}").status_code == 404


def test_privacy_blur_highres_scaled_white_and_yellow_plates(monkeypatch) -> None:
    """Verify resolution-independent detection blurs scaled white/yellow plates at 3000x2000."""
    monkeypatch.setattr(privacy_module, "FACE_CASCADE", None)
    monkeypatch.setattr(privacy_module, "FACE_ALT2_CASCADE", None)
    monkeypatch.setattr(privacy_module, "FACE_PROFILE_CASCADE", None)
    monkeypatch.setattr(privacy_module, "PLATE_CASCADE", None)

    highres = np.full((2000, 3000, 3), 50, dtype=np.uint8)

    # Shaded white plate (600x160 px -> larger than legacy 350px cap without scaling)
    cv2.rectangle(highres, (350, 500), (950, 660), (200, 200, 200), thickness=-1)
    cv2.putText(
        highres,
        "MH31CD9012",
        (375, 605),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.1,
        (20, 20, 20),
        thickness=5,
        lineType=cv2.LINE_AA,
    )

    # Shaded commercial yellow Indian plate (BGR: 20, 145, 190)
    cv2.rectangle(highres, (1650, 1100), (2250, 1260), (20, 145, 190), thickness=-1)
    cv2.putText(
        highres,
        "KA05MN4321",
        (1675, 1205),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.1,
        (15, 15, 15),
        thickness=5,
        lineType=cv2.LINE_AA,
    )

    blurred, counts = blur_sensitive_regions(highres)
    assert counts["plates_blurred"] >= 2
    assert blurred.shape == highres.shape
    assert not np.array_equal(blurred[500:660, 350:950], highres[500:660, 350:950])
    assert not np.array_equal(blurred[1100:1260, 1650:2250], highres[1100:1260, 1650:2250])

    # Excluding the yellow plate region leaves it unblurred while still blurring the white plate
    partial_out, partial_counts = blur_sensitive_regions(
        highres,
        exclude_boxes=[[1630.0, 1080.0, 2270.0, 1280.0]],
    )
    assert partial_counts["plates_blurred"] == 1
    assert not np.array_equal(partial_out[500:660, 350:950], highres[500:660, 350:950])
    assert np.array_equal(partial_out[1100:1260, 1650:2250], highres[1100:1260, 1650:2250])

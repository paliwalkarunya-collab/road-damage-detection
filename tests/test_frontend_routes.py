"""Route and asset serving tests for Ticket T-05 frontend integration."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import backend.app as app_module


def test_frontend_pages_and_static_assets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "DB_PATH", tmp_path / "frontend_test.db")
    monkeypatch.setattr(app_module, "SNAPSHOTS_DIR", tmp_path / "snapshots")

    with TestClient(app_module.app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"]
        assert "RoadGuard CV" in root_resp.text
        assert "/static/dashboard.js" in root_resp.text

        for cam_route in ("/camera", "/camera/"):
            cam_resp = client.get(cam_route)
            assert cam_resp.status_code == 200
            assert "text/html" in cam_resp.headers["content-type"]
            assert "autoplay playsinline muted" in cam_resp.text
            assert "/static/camera.js" in cam_resp.text

        css_resp = client.get("/static/style.css")
        assert css_resp.status_code == 200
        assert "100dvh" in css_resp.text

        dash_js_resp = client.get("/static/dashboard.js")
        assert dash_js_resp.status_code == 200
        assert "/ws/dashboard" in dash_js_resp.text

        cam_js_resp = client.get("/static/camera.js")
        assert cam_js_resp.status_code == 200
        assert "/ws/live" in cam_js_resp.text

        # Confirm API & Swagger docs routes are never shadowed
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 200
        assert client.get("/reports").status_code == 200
        assert client.get("/docs").status_code == 200

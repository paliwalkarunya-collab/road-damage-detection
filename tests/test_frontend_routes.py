"""Route and asset serving tests for Ticket T-05 frontend integration."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app as root_app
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


def test_zerogpu_registration_failure_does_not_block_uvicorn(monkeypatch, tmp_path: Path) -> None:
    fake_pt = tmp_path / "best.pt"
    fake_onnx = tmp_path / "best_416.onnx"
    fake_pt.write_bytes(b"pt")
    fake_onnx.write_bytes(b"onnx")

    class _FailingDemo:
        def __init__(self) -> None:
            self.received_ssr_mode: object = None

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def launch(
            self,
            *,
            server_name: str,
            server_port: int,
            prevent_thread_lock: bool,
            quiet: bool,
            ssr_mode: bool = True,
        ) -> None:
            self.received_ssr_mode = ssr_mode
            assert server_name == "127.0.0.1"
            assert server_port == 7861
            assert prevent_thread_lock is True
            assert quiet is True
            raise RuntimeError(
                "Couldn't start the app because 'http://127.0.0.1:7861/gradio_api/startup-events' failed (code 500)"
            )

        def close(self) -> None:
            pass

    failing_demo = _FailingDemo()
    fake_btn = MagicMock()
    fake_gradio = SimpleNamespace(
        Blocks=lambda: failing_demo,
        Button=lambda *_a, **_kw: fake_btn,
        Textbox=lambda *_a, **_kw: MagicMock(),
    )
    fake_spaces = SimpleNamespace(GPU=lambda duration=1: (lambda fn: fn))

    monkeypatch.setenv("SPACE_ID", "KARU12/road-damage-detection")
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.setattr(root_app, "spaces", fake_spaces)
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)

    with (
        patch.object(root_app, "ensure_models", return_value=(fake_pt, fake_onnx)),
        patch.object(root_app.uvicorn, "run") as mock_run,
    ):
        root_app.main()
        assert failing_demo.received_ssr_mode is False
        mock_run.assert_called_once_with("backend.app:app", host="0.0.0.0", port=7860)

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

        for reports_route in ("/reports-view", "/reports-view/"):
            rep_resp = client.get(reports_route)
            assert rep_resp.status_code == 200
            assert "text/html" in rep_resp.headers["content-type"]
            assert "/static/reports.js" in rep_resp.text

        css_resp = client.get("/static/style.css")
        assert css_resp.status_code == 200
        assert "100dvh" in css_resp.text

        dash_js_resp = client.get("/static/dashboard.js")
        assert dash_js_resp.status_code == 200
        assert "/ws/dashboard" in dash_js_resp.text

        cam_js_resp = client.get("/static/camera.js")
        assert cam_js_resp.status_code == 200
        assert "/ws/live" in cam_js_resp.text

        rep_js_resp = client.get("/static/reports.js")
        assert rep_js_resp.status_code == 200
        assert "/reports" in rep_js_resp.text

        # Confirm API & Swagger docs routes are never shadowed
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 200
        assert client.get("/reports").status_code == 200
        assert client.get("/docs").status_code == 200


def test_zerogpu_mount_and_failure_fallback(monkeypatch, tmp_path: Path) -> None:
    fake_pt = tmp_path / "best.pt"
    fake_onnx = tmp_path / "best_416.onnx"
    fake_pt.write_bytes(b"pt")
    fake_onnx.write_bytes(b"onnx")

    class _DummyBlocks:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    mounted_sentinel = object()
    gpu_decorated_calls: list[int] = []

    def _fake_gpu(duration: int = 1):
        gpu_decorated_calls.append(duration)
        return lambda fn: fn

    def _fake_mount(fastapi_app, demo, *, path: str, ssr_mode: bool = True):
        assert fastapi_app is app_module.app
        assert isinstance(demo, _DummyBlocks)
        assert path == "/gradio"
        assert ssr_mode is False
        return mounted_sentinel

    fake_gradio = SimpleNamespace(
        Blocks=lambda: _DummyBlocks(),
        Button=lambda *_a, **_kw: MagicMock(),
        Textbox=lambda *_a, **_kw: MagicMock(),
        mount_gradio_app=_fake_mount,
    )
    fake_spaces = SimpleNamespace(GPU=_fake_gpu)

    monkeypatch.setenv("SPACE_ID", "KARU12/road-damage-detection")
    monkeypatch.setenv("SPACES_ZERO_GPU", "true")
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.setattr(root_app, "spaces", fake_spaces)
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)

    with (
        patch.object(root_app, "ensure_models", return_value=(fake_pt, fake_onnx)),
        patch.object(root_app.uvicorn, "run") as mock_run,
    ):
        root_app.main()
        assert gpu_decorated_calls == [1]
        mock_run.assert_called_once_with(mounted_sentinel, host="0.0.0.0", port=7860)

    # Also verify graceful fallback to pure FastAPI if mount_gradio_app raises
    def _failing_mount(*_args, **_kwargs):
        raise RuntimeError("simulated mount error")

    fake_gradio.mount_gradio_app = _failing_mount
    with (
        patch.object(root_app, "ensure_models", return_value=(fake_pt, fake_onnx)),
        patch.object(root_app.uvicorn, "run") as mock_run,
    ):
        root_app.main()
        mock_run.assert_called_once_with(app_module.app, host="0.0.0.0", port=7860)

"""Hugging Face Spaces (Gradio + ZeroGPU) entrypoint serving FastAPI + mounted Gradio."""

from __future__ import annotations

try:
    import spaces  # Must be imported before torch / ultralytics / backend.app on ZeroGPU
except ImportError:
    spaces = None

import inspect
import os
import traceback
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("ORT_NUM_THREADS", "2")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("GRADIO_SSR_MODE", "false")

import uvicorn

from scripts.download_models import ensure_models


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _mount_gradio_if_needed(fastapi_app: Any) -> Any:
    """Mount a minimal Gradio + ZeroGPU app at /gradio on HF Spaces without a second port."""
    if not os.environ.get("SPACE_ID"):
        return fastapi_app

    try:
        import gradio as gr

        def _zerogpu_noop() -> str:
            return "ok"

        if spaces is not None and _is_truthy(os.environ.get("SPACES_ZERO_GPU")):
            _zerogpu_noop = spaces.GPU(duration=1)(_zerogpu_noop)

        with gr.Blocks() as demo:
            hidden_btn = gr.Button("init", visible=False)
            hidden_out = gr.Textbox(visible=False)
            hidden_btn.click(fn=_zerogpu_noop, outputs=hidden_out)

        mount_kwargs: dict[str, Any] = {"path": "/gradio"}
        try:
            if "ssr_mode" in inspect.signature(gr.mount_gradio_app).parameters:
                mount_kwargs["ssr_mode"] = False
        except (TypeError, ValueError):
            pass

        return gr.mount_gradio_app(fastapi_app, demo, **mount_kwargs)
    except Exception:  # noqa: BLE001
        print("[WARN] Failed to mount Gradio/ZeroGPU app; falling back to pure FastAPI:", flush=True)
        traceback.print_exc()
        return fastapi_app


def main() -> None:
    pt_path, onnx_path = ensure_models()
    os.environ.setdefault("PT_WEIGHTS_PATH", str(pt_path))
    os.environ.setdefault("ONNX_WEIGHTS_PATH", str(onnx_path))

    from backend.app import app as fastapi_app

    asgi_app = _mount_gradio_if_needed(fastapi_app)
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(asgi_app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()

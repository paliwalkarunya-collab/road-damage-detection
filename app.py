"""Hugging Face Spaces (Gradio + ZeroGPU) entrypoint serving our FastAPI app on port 7860."""

from __future__ import annotations

try:
    import spaces  # Must be imported before torch / ultralytics / backend.app on ZeroGPU
except ImportError:
    spaces = None

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("ORT_NUM_THREADS", "2")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import uvicorn

from scripts.download_models import ensure_models


def _register_zerogpu_if_needed() -> None:
    """Satisfy Hugging Face ZeroGPU startup verification without consuming GPU quota at runtime."""
    if not os.environ.get("SPACE_ID") or spaces is None:
        return

    import gradio as gr

    @spaces.GPU(duration=1)
    def _zerogpu_noop() -> str:
        return "ok"

    with gr.Blocks() as demo:
        hidden_btn = gr.Button("init", visible=False)
        hidden_out = gr.Textbox(visible=False)
        hidden_btn.click(fn=_zerogpu_noop, outputs=hidden_out)

    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=7861,
            prevent_thread_lock=True,
            ssr_mode=False,
            quiet=True,
        )
    finally:
        try:
            demo.close()
        except (OSError, RuntimeError):
            pass


def main() -> None:
    pt_path, onnx_path = ensure_models()
    os.environ.setdefault("PT_WEIGHTS_PATH", str(pt_path))
    os.environ.setdefault("ONNX_WEIGHTS_PATH", str(onnx_path))

    _register_zerogpu_if_needed()

    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    uvicorn.run("backend.app:app", host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()

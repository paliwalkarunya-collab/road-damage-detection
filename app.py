"""Hugging Face Spaces (Gradio + ZeroGPU) entrypoint serving our FastAPI app on port 7860."""

from __future__ import annotations

try:
    import spaces  # Must be imported before torch / ultralytics / backend.app on ZeroGPU
except ImportError:
    spaces = None

import inspect
import logging
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("ORT_NUM_THREADS", "2")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import uvicorn

from scripts.download_models import ensure_models

logger = logging.getLogger(__name__)


def _register_zerogpu_if_needed() -> None:
    """Satisfy Hugging Face ZeroGPU startup verification without blocking FastAPI boot."""
    if not os.environ.get("SPACE_ID") or spaces is None:
        return

    demo = None
    try:
        import gradio as gr

        @spaces.GPU(duration=1)
        def _zerogpu_noop() -> str:
            return "ok"

        with gr.Blocks() as blocks_demo:
            hidden_btn = gr.Button("init", visible=False)
            hidden_out = gr.Textbox(visible=False)
            hidden_btn.click(fn=_zerogpu_noop, outputs=hidden_out)
        demo = blocks_demo

        launch_kwargs: dict[str, object] = {
            "server_name": "127.0.0.1",
            "server_port": 7861,
            "prevent_thread_lock": True,
            "quiet": True,
        }
        try:
            sig = inspect.signature(demo.launch)
            if "ssr_mode" in sig.parameters:
                launch_kwargs["ssr_mode"] = False
        except (TypeError, ValueError):
            launch_kwargs["ssr_mode"] = False

        try:
            demo.launch(**launch_kwargs)
        except TypeError:
            launch_kwargs.pop("ssr_mode", None)
            demo.launch(**launch_kwargs)
    except Exception as exc:  # noqa: BLE001
        msg = f"[WARN] ZeroGPU Gradio dummy registration skipped cleanly: {exc}"
        logger.warning(msg)
        print(msg, flush=True)
    finally:
        if demo is not None:
            try:
                demo.close()
            except Exception as close_exc:  # noqa: BLE001
                logger.debug("Ignoring ZeroGPU dummy Gradio close error: %s", close_exc)


def main() -> None:
    pt_path, onnx_path = ensure_models()
    os.environ.setdefault("PT_WEIGHTS_PATH", str(pt_path))
    os.environ.setdefault("ONNX_WEIGHTS_PATH", str(onnx_path))

    _register_zerogpu_if_needed()

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("backend.app:app", host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()

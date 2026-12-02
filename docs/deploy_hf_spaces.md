# Deploying to Hugging Face Spaces (Free Gradio + ZeroGPU Tier)

This project is pre-configured for **Hugging Face Spaces (`sdk: gradio`, `suggested_hardware: zero-a10g`)** via [app.py](../app.py), serving our full FastAPI application (`/`, `/camera`, `/predict`, `/ws/live`, `/ws/dashboard`, `/health`, `/metrics`, `/reports`) on port `7860` over public HTTPS.

> The existing [Dockerfile](../Dockerfile) remains intact for optional self-hosted Docker deployments.

## 1. Confirm GitHub Release Weights (`v1.0.0`)
At startup, [app.py](../app.py) calls `ensure_models()` from [scripts/download_models.py](../scripts/download_models.py) to fetch `best.pt` and `best_416.onnx` if not present locally:
- `https://github.com/paliwalkarunya-collab/road-damage-detection/releases/download/v1.0.0/best.pt`
- `https://github.com/paliwalkarunya-collab/road-damage-detection/releases/download/v1.0.0/best_416.onnx`

Ensure both files are attached as assets to release tag `v1.0.0` on GitHub before starting the Space.

## 2. Create the Hugging Face Space
1. Go to [https://huggingface.co/new-space](https://huggingface.co/new-space).
2. Enter a Space name (e.g., `road-damage-detection`).
3. Select **Gradio** as the Space SDK (our [README.md](../README.md) YAML header already sets `sdk: gradio`, `app_file: app.py`, and `suggested_hardware: zero-a10g`).
4. Select **ZeroGPU (Free)** hardware (or **CPU basic** if preferred) and set visibility to **Public**.

## 3. How ZeroGPU Startup Works Without Burning GPU Quota
- [packages.txt](../packages.txt) installs `libgl1` and `libglib2.0-0` for OpenCV.
- [app.py](../app.py) imports `spaces` first, downloads the model weights, runs a minimal hidden `gr.Blocks()` loopback launch/close on port `7861` (only when `SPACE_ID` is set) so ZeroGPU startup checks succeed, and immediately starts `uvicorn backend.app:app` on port `7860`.
- Live camera streaming (`/camera` -> `WS /ws/live`) runs on CPU ONNX (`416x416`, ~18 FPS locally), so your 500m road walk never consumes daily ZeroGPU quota.

## 4. Add the `hf` Git Remote and Push `main`
From your local repo root (`road-damage-detection`):

```bash
# Add Hugging Face Space remote (replace <HF_USERNAME> and <SPACE_NAME>)
git remote add hf https://huggingface.co/spaces/<HF_USERNAME>/<SPACE_NAME>

# Push main directly to build and start the Space
git push hf main
```

When prompted for a password, paste a Hugging Face **Access Token** with **Write** permission (created at `Settings -> Access Tokens` on Hugging Face).

## 5. Verify Live Deployment (Desktop & Phone over 4G/5G)
Once the Space status badge turns **Running**, open `https://<HF_USERNAME>-<SPACE_NAME>.hf.space`:

1. **API Health (`GET /health`):** Confirm HTTP `200` with `"status": "ok"`, `"live_backend": "onnx"`, and classes `0: pothole`, `1: crack`.
2. **Map Dashboard (`/`):** Confirm `Dashboard WS: Connected` and test **Image Upload Tester** (`POST /predict`) on a road photo.
3. **Live Phone Scanner (`/camera`):** Open `/camera` on your phone over 4G/5G, grant **Camera** and **Location (GPS)** permissions, tap **Start Scan**, and verify live `>= 5 FPS` overlays and instant map pins on `/`.

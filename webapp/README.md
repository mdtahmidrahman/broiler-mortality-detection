# BroilerVision Studio — FastAPI Web App

Web dashboard to drag-and-drop **images** or **videos**, detect broilers with `.pt` YOLO weights, compare **Fixed-Box** vs **ByteTrack** (including **Side-by-Side**), and run your **8-frame `ResNet-18 + BiLSTM`** (`Stationary` vs `Moving`) classifier.

## What's Included
- **`app.py`** — FastAPI backend with background video jobs, progress polling, model auto-discovery, and file downloads.
- **`inference.py`** — Exact `ResNetBiLSTM` + NB01 `crop_patch` preprocessing (`pad=0.20`, `128×128`), `ByteTrack`, `Fixed-Box`, `Side-by-Side`, and `ffmpeg` H.264 MP4 encoding.
- **`static/`** — Dark-navy & teal responsive single-page UI (`index.html`, `style.css`, `app.js`).
- **`models/`** — Optional folder to drop extra `.pt` weights (for example, `yolo26l_mortality.pt` from Colab/Drive for direct dead-chicken detection on images).

The app automatically detects `.pt` files in both:
- `../` (already includes **`yolo11x_1920.pt`** and **`E2a_resnet18_partial_bilstm_best.pt`**)
- `webapp/models/`

## Quick Start (Windows / PowerShell)

1. Install any missing web dependencies (Python 3.14 already has `torch`, `torchvision`, `ultralytics`, `cv2`, `uvicorn`):
```powershell
py -3.14 -m pip install fastapi python-multipart lapx
```

2. Run the server:
```powershell
cd webapp
.\run.ps1
```
*(Or directly: `py -3.14 -m uvicorn app:app --host 127.0.0.1 --port 8000`)*

3. Open **http://127.0.0.1:8000** in your browser.

## Modes
- **Image Detection:** Runs YOLO only (draws bounding boxes + confidence scores + class summary table).
- **Video Pipeline:**
  - **Side-by-Side:** Renders **ByteTrack** (left) next to **Fixed-Box** (right) on the same video with comparative KPIs.
  - **ByteTrack:** Actively follows each bird with persistent track IDs (`tracker="bytetrack.yaml"`).
  - **Fixed-Box:** Freezes initial frame-0 bounding boxes (*Park & Song* baseline).

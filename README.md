<div align="center">

# 🪄 Sticker3D AR

### Mobile Camera & Hand-Gesture 3D Puffy Sticker Studio

Turn physical stickers into interactive, watertight **3D puffy vinyl/enamel renders** using your **phone camera** (no laptop webcam required), **OpenCV segmentation**, **MediaPipe hand gestures**, and **Three.js WebGL** — with one-click `.glb` export.

[Features](#-features) • [Architecture](#-architecture) • [Quick Start](#-quick-start) • [Hand Gestures](#-hand-gesture-controls) • [API](#-api-reference) • [Tests](#-running-tests)

<br />

<!-- Tech Stack Badges -->
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-GrabCut%20%2B%20ORB-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarks-0097A7?style=for-the-badge&logo=google&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-r147%20WebGL-000000?style=for-the-badge&logo=threedotjs&logoColor=white)
<br />
![NumPy](https://img.shields.io/badge/NumPy-Mesh%20Geometry-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Trimesh](https://img.shields.io/badge/Trimesh-.GLB%20Export-F97316?style=for-the-badge)
![Pillow](https://img.shields.io/badge/Pillow-PBR%20Textures-38BDF8?style=for-the-badge)
![WebSockets](https://img.shields.io/badge/WebSockets-Live%20Stream-818CF8?style=for-the-badge)

</div>

---

## ✨ Features

- **📱 Phone-First Camera Support** — Works with virtual webcams (**ASUS GlideX SharedCam**, **Iriun**, **DroidCam**, **Windows Phone Link**), Wi-Fi IP streams (**IP Webcam**), uploaded photos, or the built-in **Demo Sticker Desk**.
- **✂️ Smart Sticker Segmentation** — Auto-detects stickers via perceptual `LAB` color distance + Canny edges (or a custom drawn ROI box) and refines cutouts using **OpenCV GrabCut**.
- **🫧 Watertight 3D Puffy Mesh** — Converts the 2D silhouette's `distanceTransform` into a domed 3D mesh with front/back relief, stitched rims, smooth normals, and PBR textures.
- **🎯 Live ORB Tracking + Occlusion Hold** — Locks onto the physical sticker across frames via `ORB` + `RANSAC` homography and holds position gracefully when your hand passes in front.
- **🖐️ Touchless Hand Gesture Controls** — Pop out, zoom (1-hand pinch or 2-hand spread), 360° turntable spin, reset, and cancel/clear using **MediaPipe 21-point hand landmarks**.
- **📦 One-Click `.GLB` Export** — Download the generated 3D sticker as a standard `sticker_3d.glb` asset ready for Blender, Unity, or any glTF viewer.

---

## 🧠 Architecture

```mermaid
flowchart LR
    A["📱 Camera / IP Stream / Photo / Demo"] --> B["camera_manager.py"]
    B --> C["app.py (FastAPI + WebSocket /ws)"]
    C -->|On Capture / Upload| D["sticker_segmenter.py<br/>LAB + GrabCut + DistanceTransform"]
    D -->|PBR Mesh + .GLB| E["Three.js WebGL Stage"]
    C -->|Live Frame Loop| F["hand_tracker.py<br/>MediaPipe 21-pt Gestures"]
    C -->|Live Frame Loop| G["sticker_tracker.py<br/>ORB + RANSAC Homography"]
    F -->|Telemetry + Landmarks| E
    G -->|Anchor Quad + Occlusion Hold| E
```

---

## 🚀 Quick Start (Clone & Run Locally)

### 1. Clone the repository & install dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/Shruti26-hub/Computer-Vision-3D-Sticker-Generator.git
cd Computer-Vision-3D-Sticker-Generator
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/Shruti26-hub/Computer-Vision-3D-Sticker-Generator.git
cd Computer-Vision-3D-Sticker-Generator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the local server

- **Windows one-click (after `.venv` is set up):** Double-click `start_app.bat`
- **Or from terminal:**
  ```powershell
  python app.py --open
  ```

> [!TIP]
> Omit `--open` if you prefer to open `http://127.0.0.1:8000` manually in Chrome or Edge *(note: `127.0.0.1:8000` is your local machine, so it only opens after you start the server locally)*. No phone attached? Switch to the **Demo / Photo** tab and click **Demo Desk** or **Upload Photo** to test immediately.

---

## 📷 Connecting Your Mobile Camera

<details>
<summary><b>Click to expand camera setup options (Webcam App, IP URL, Demo/Photo)</b></summary>

1. **GlideX / Webcam (Recommended)**
   - Start **ASUS GlideX SharedCam**, **Iriun Webcam**, **DroidCam**, or **Windows Phone Link** on your phone & PC.
   - Click **Scan** (probes Windows `MSMF` and `DSHOW` camera indices `0–4`), pick your camera, and click **Connect Mobile Webcam**.
2. **Phone IP URL**
   - Open **IP Webcam** (Android), tap **Start server**, and paste the stream URL (e.g., `http://192.168.1.50:8080/video`) into the **Phone IP URL** tab.
3. **Demo / Photo**
   - Click **Demo Desk** for the built-in 3-sticker synthetic desk, or **Upload Photo** to turn any sticker image into a 3D asset.
   - Toggle **Mirror Camera Feed (Selfie Mode)** anytime if using a front-facing camera.

</details>

---

## 🖐️ Hand Gesture Controls

| Gesture | Action | Details |
| :--- | :--- | :--- |
| ✋ **Open Palm** | **Pop Out / Stop Spin** | 3+ fingers open (including pinky) pops the 3D sticker off the surface and stops 360° spin. |
| 🤏 **Thumb + Index** | **1-Hand Zoom (`1.0x–3.5x`)** | Joined (`pinch_ratio < 0.38`) snaps to `1.0x`; spreading with pinky curled smoothly zooms in/out. |
| 🙌 **2-Hand Spread** | **2-Hand Relative Zoom** | Moving two index fingers apart/together scales the 3D sticker (`0.35x–3.8x`). |
| 🤘 **Rock Sign** | **Toggle 360° Spin** | Index + pinky extended toggles continuous turntable rotation. |
| 👍 **Thumbs Up** | **Stop Spin & Reset Zoom** | Halts auto-spin and resets zoom back to `1.0x`. |
| ✊ **Closed Fist** | **Cancel / Clear Sticker** | Clears the active 3D sticker so you can capture a new one. |

> [!NOTE]
> You can also drag directly on the 3D sticker in the viewport to orbit it manually, or use the sidebar's **Pop / Spin / +Zoom / -Zoom / Reset** override buttons.

---

## 🔧 How the 2D → 3D Pipeline Works

<details>
<summary><b>Click to inspect the computer vision & geometry pipeline</b></summary>

1. **Detection (`detect_sticker_candidates`)** — Converts the frame to `LAB` color space, estimates the background color from the outer 5% border strip, combines Otsu-thresholded perceptual color distance with dilated Canny edges, and ranks contours by area and centrality.
2. **Segmentation (`segment_sticker`)** — Runs `cv2.grabCut` inside the auto-detected box or user-drawn ROI, keeps and fills the largest connected component, crops tightly with 4 px padding, and feathers alpha edges with Gaussian blur.
3. **Puffy Mesh (`build_puffy_sticker_mesh`)** — Computes `cv2.distanceTransform` on the binary mask (`grid_res=64`) to extrude a smooth front dome (`base_thickness + puff_depth * d_norm^0.55`) and gentle back curve, stitches boundary rim triangles into a watertight mesh, computes area-weighted vertex normals, and exports a PBR-textured `.glb` via `trimesh`.
4. **Tracking (`StickerTracker`)** — Extracts up to 650 `ORB` keypoints and matches them across frames with Lowe's ratio test (`0.76`) and `RANSAC` homography, holding the last locked anchor if a hand occludes the sticker.

</details>

---

## 🌐 API Reference

<details>
<summary><b>Click to view REST & WebSocket endpoints</b></summary>

| Method & Path | Purpose |
| :--- | :--- |
| `GET /` | Serves the single-page AR Studio UI (`static/index.html`) |
| `GET /api/health` | Returns server status, active camera info, and whether a sticker is loaded |
| `GET /api/camera/scan` | Scans local/virtual cameras across `MSMF` and `DSHOW` backends |
| `POST /api/camera/connect` | Connects to `webcam`, `ip_url`, or `demo` camera mode |
| `POST /api/camera/mirror` | Enables or disables horizontal feed mirroring |
| `POST /api/sticker/capture` | Segments a sticker (auto or normalized `roi` box) and returns the 3D mesh payload |
| `POST /api/sticker/upload` | Accepts an uploaded image file and builds its 3D sticker mesh |
| `POST /api/sticker/clear` | Clears the active sticker asset and resets tracking/gesture state |
| `GET /api/sticker/export.glb` | Downloads the active 3D sticker as `sticker_3d.glb` |
| `POST /api/gesture/override` | Triggers `pop`, `dock`, `toggle_spin`, `zoom_in`, `zoom_out`, or `reset` |
| `WS /ws` | Streams base64 JPEG frames, hand landmarks/telemetry, and sticker anchor quads (~40 Hz) |

</details>

---

## 📁 Project Structure

<details>
<summary><b>Click to view repository layout</b></summary>

```text
computer vision sticker project/
├── app.py                        # FastAPI server, REST API & WebSocket stream
├── requirements.txt              # Python dependencies for local setup
├── start_app.bat                 # Windows one-click launcher (--open)
├── models/
│   └── hand_landmarker.task      # MediaPipe HandLandmarker model
├── sticker3d/
│   ├── camera_manager.py         # Webcam scanner, IP stream, demo desk & photo loader
│   ├── sticker_segmenter.py      # LAB+Canny detection, GrabCut, 3D puffy mesh & .GLB export
│   ├── sticker_tracker.py        # ORB + RANSAC homography tracking with occlusion hold
│   └── hand_tracker.py           # MediaPipe 21-point gesture state machine
├── static/
│   ├── index.html                # Studio UI layout
│   ├── app.js                    # Three.js WebGL renderer, HUD & pointer controls
│   ├── styles.css                # Dark studio theme
│   └── vendor/                   # Vendored Three.js r147 & GLTFExporter.js
└── tests/
    └── test_pipeline.py          # Mesh, tracking, gesture & API unit tests
```

</details>

---

## 🧪 Running Tests

Run the automated `unittest` suite covering segmentation, 3D mesh/.GLB generation, ORB shift tracking & occlusion hold, hand gesture classification, and FastAPI state logic:

```powershell
.\.venv\Scripts\python.exe tests\test_pipeline.py
```

"""FastAPI server for Mobile-Camera Sticker-to-3D AR with Hand Gesture Control."""

from __future__ import annotations

import asyncio
import base64
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sticker3d.camera_manager import CameraManager, scan_local_cameras
from sticker3d.hand_tracker import HandGestureTracker
from sticker3d.sticker_segmenter import StickerAsset, create_sticker_asset
from sticker3d.sticker_tracker import StickerTracker

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
STATIC_DIR = BASE_DIR / "static"


class AppState:
    def __init__(self) -> None:
        self.camera = CameraManager()
        self.hand_tracker = HandGestureTracker(MODEL_PATH)
        self.sticker_tracker = StickerTracker()
        self.current_asset: Optional[StickerAsset] = None
        self.asset_lock = threading.Lock()
        self.mirror_feed = False


state: Optional[AppState] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global state
    state = AppState()
    try:
        yield
    finally:
        if state is not None:
            state.camera.close()
            state.hand_tracker.close()


app = FastAPI(title="Sticker3D AR", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class CameraConnectRequest(BaseModel):
    mode: str  # "webcam" | "ip_url" | "demo"
    index: int = 0
    backend: str = "auto"
    url: str = ""
    mirror: Optional[bool] = None


class CaptureRequest(BaseModel):
    roi: Optional[Tuple[float, float, float, float]] = None


class GestureOverrideRequest(BaseModel):
    action: str


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/health")
async def health():
    assert state is not None
    return {
        "ok": True,
        "camera": state.camera.status,
        "has_sticker": state.current_asset is not None,
    }


@app.get("/api/camera/scan")
async def camera_scan():
    cameras = await asyncio.to_thread(scan_local_cameras, 5)
    return {"cameras": cameras}


@app.post("/api/camera/connect")
async def camera_connect(req: CameraConnectRequest):
    assert state is not None
    if req.mirror is not None:
        state.mirror_feed = bool(req.mirror)

    if req.mode == "demo":
        state.camera.use_demo()
        return {"ok": True, "message": "Switched to Demo Sticker Desk", "camera": state.camera.status}
    if req.mode == "webcam":
        ok, msg = await asyncio.to_thread(state.camera.connect_webcam, req.index, req.backend)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "message": msg, "camera": state.camera.status}
    if req.mode == "ip_url":
        ok, msg = await asyncio.to_thread(state.camera.connect_ip_url, req.url)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "message": msg, "camera": state.camera.status}

    raise HTTPException(status_code=400, detail=f"Unsupported camera mode: {req.mode}")


@app.post("/api/camera/mirror")
async def toggle_mirror(mirror: bool):
    assert state is not None
    state.mirror_feed = mirror
    return {"ok": True, "mirror": state.mirror_feed}


def _build_asset_sync(
    frame_bgr: np.ndarray,
    roi: Optional[Tuple[float, float, float, float]],
    exclude_box_norm: Optional[Tuple[float, float, float, float]] = None,
) -> StickerAsset:
    assert state is not None
    asset = create_sticker_asset(frame_bgr, roi_norm=roi, exclude_box_norm=exclude_box_norm)
    with state.asset_lock:
        state.current_asset = asset
        state.sticker_tracker.set_template(asset.template_bgr, asset.template_mask, asset.bbox_norm)
        state.hand_tracker.reset_state()
    return asset


@app.post("/api/sticker/capture")
async def capture_sticker(req: CaptureRequest):
    assert state is not None
    frame = state.camera.get_frame()
    if state.mirror_feed:
        frame = cv2.flip(frame, 1)
    asset = await asyncio.to_thread(_build_asset_sync, frame, req.roi)
    return {"ok": True, "mesh": asset.to_mesh_payload()}


@app.post("/api/sticker/upload")
async def upload_sticker(file: UploadFile = File(...)):
    assert state is not None
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")

    state.camera.set_uploaded_image(frame, label=f"Uploaded: {file.filename or 'sticker'}")
    asset = await asyncio.to_thread(_build_asset_sync, frame, None)
    return {"ok": True, "mesh": asset.to_mesh_payload(), "camera": state.camera.status}


@app.post("/api/sticker/clear")
async def clear_sticker():
    assert state is not None
    with state.asset_lock:
        state.current_asset = None
        state.sticker_tracker.clear()
        state.hand_tracker.reset_state()
    return {"ok": True}


@app.get("/api/sticker/export.glb")
async def export_glb():
    assert state is not None
    with state.asset_lock:
        asset = state.current_asset
    if asset is None:
        raise HTTPException(status_code=404, detail="No 3D sticker generated yet.")
    return Response(
        content=asset.glb_bytes,
        media_type="model/gltf-binary",
        headers={"Content-Disposition": 'attachment; filename="sticker_3d.glb"'},
    )


@app.post("/api/gesture/override")
async def gesture_override(req: GestureOverrideRequest):
    assert state is not None
    state.hand_tracker.set_override(req.action)
    return {"ok": True}


def _process_frame_sync() -> dict:
    assert state is not None
    frame = state.camera.get_frame()
    if state.mirror_feed:
        frame = cv2.flip(frame, 1)

    hand = state.hand_tracker.process(frame)
    sticker_cleared = False

    if hand.cancel_sticker:
        with state.asset_lock:
            if state.current_asset is not None:
                state.current_asset = None
                state.sticker_tracker.clear()
                sticker_cleared = True

    with state.asset_lock:
        anchor = state.sticker_tracker.update(frame)

    ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 76])
    frame_b64 = base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""

    h, w = frame.shape[:2]
    return {
        "frame_b64": frame_b64,
        "width": int(w),
        "height": int(h),
        "camera": state.camera.status,
        "mirror": state.mirror_feed,
        "hand": hand.to_dict(),
        "anchor": anchor.to_dict(),
        "sticker_cleared": sticker_cleared,
    }


@app.websocket("/ws")
async def websocket_stream(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            payload = await asyncio.to_thread(_process_frame_sync)
            await ws.send_json(payload)
            await asyncio.sleep(0.025)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import argparse
    import threading
    import time
    import urllib.request
    import webbrowser
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true", help="Open browser once server is ready")
    args = parser.parse_args()

    if args.open:
        def _open_when_ready() -> None:
            for _ in range(60):
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=1) as r:
                        if r.status == 200:
                            webbrowser.open("http://127.0.0.1:8000")
                            return
                except Exception:
                    time.sleep(0.25)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

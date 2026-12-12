"""Mobile camera manager supporting virtual webcams, IP camera URLs, and demo mode."""

from __future__ import annotations

import platform
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _build_demo_desk_frame(width: int = 800, height: int = 520) -> np.ndarray:
    """Create a synthetic desk scene with crisp colorful stickers for immediate testing."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Soft slate-wood studio surface gradient.
    ys = np.linspace(0.0, 1.0, height)[:, None]
    xs = np.linspace(0.0, 1.0, width)[None, :]
    frame[:, :, 0] = np.clip(42 + 18 * (1.0 - ys) + 8 * xs, 0, 255).astype(np.uint8)
    frame[:, :, 1] = np.clip(46 + 16 * (1.0 - ys) + 6 * xs, 0, 255).astype(np.uint8)
    frame[:, :, 2] = np.clip(54 + 14 * (1.0 - ys) + 10 * xs, 0, 255).astype(np.uint8)

    # Subtle grid mat lines.
    for gx in range(40, width, 40):
        cv2.line(frame, (gx, 0), (gx, height), (56, 60, 68), 1)
    for gy in range(40, height, 40):
        cv2.line(frame, (0, gy), (width, gy), (56, 60, 68), 1)

    # Sticker 1 (Center): Starry Space Badge sticker with white die-cut border.
    cx, cy = width // 2, height // 2
    cv2.circle(frame, (cx + 5, cy + 7), 124, (28, 30, 35), -1)  # drop shadow
    cv2.circle(frame, (cx, cy), 122, (248, 248, 252), -1)  # white die-cut rim
    cv2.circle(frame, (cx, cy), 110, (145, 58, 34), -1)  # deep navy core
    cv2.circle(frame, (cx, cy), 92, (215, 92, 52), 3)

    # Draw golden planet ring & 5-point star inside badge.
    cv2.ellipse(frame, (cx, cy + 12), (82, 24), -18, 0, 360, (60, 210, 255), 8, cv2.LINE_AA)
    star_pts = []
    for i in range(10):
        ang = -np.pi / 2 + i * np.pi / 5
        r = 56 if i % 2 == 0 else 24
        star_pts.append([int(cx + r * np.cos(ang)), int(cy - 6 + r * np.sin(ang))])
    cv2.fillPoly(frame, [np.array(star_pts, dtype=np.int32)], (50, 215, 255), cv2.LINE_AA)
    cv2.polylines(frame, [np.array(star_pts, dtype=np.int32)], True, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, (cx - 46, cy - 42), 8, (180, 120, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + 54, cy - 30), 6, (120, 245, 200), -1, cv2.LINE_AA)

    # Sticker 2 (Left): Cute Emerald Diamond Gem sticker.
    gx, gy = 148, 265
    gem_outer = np.array(
        [[gx, gy - 72], [gx + 64, gy - 18], [gx + 44, gy + 66], [gx - 44, gy + 66], [gx - 64, gy - 18]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [gem_outer + [5, 7]], (26, 28, 32), cv2.LINE_AA)
    cv2.polylines(frame, [gem_outer], True, (246, 250, 252), 20, cv2.LINE_AA)
    cv2.fillPoly(frame, [gem_outer], (165, 215, 65), cv2.LINE_AA)
    gem_inner = np.array(
        [[gx, gy - 50], [gx + 42, gy - 12], [gx + 28, gy + 44], [gx - 28, gy + 44], [gx - 42, gy - 12]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [gem_inner], (210, 245, 115), cv2.LINE_AA)

    # Sticker 3 (Right): Coral Lightning Bolt sticker.
    lx, ly = width - 148, 255
    bolt = np.array(
        [
            [lx + 12, ly - 74],
            [lx - 46, ly + 8],
            [lx - 4, ly + 8],
            [lx - 20, ly + 76],
            [lx + 48, ly - 10],
            [lx + 4, ly - 10],
        ],
        dtype=np.int32,
    )
    cv2.polylines(frame, [bolt + [4, 6]], True, (26, 28, 32), 22, cv2.LINE_AA)
    cv2.polylines(frame, [bolt], True, (248, 248, 252), 20, cv2.LINE_AA)
    cv2.fillPoly(frame, [bolt], (95, 105, 255), cv2.LINE_AA)

    return frame


def _backend_code(name: str) -> int:
    mapping = {
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "any": cv2.CAP_ANY,
    }
    return mapping.get(name.lower(), cv2.CAP_ANY)


def _read_warmup_frame(cap: cv2.VideoCapture, attempts: int = 8) -> Tuple[bool, Optional[np.ndarray]]:
    """Read a few frames so virtual cameras (e.g. ASUS GlideX) finish initializing."""
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return True, frame
        time.sleep(0.05)
    return False, None


def scan_local_cameras(max_index: int = 5) -> List[Dict[str, object]]:
    """Probe local/virtual webcam indices across MSMF and DSHOW (GlideX, DroidCam, Iriun, etc.)."""
    found: List[Dict[str, object]] = []
    is_win = platform.system().lower() == "windows"
    backends = [("msmf", cv2.CAP_MSMF), ("dshow", cv2.CAP_DSHOW)] if is_win else [("any", cv2.CAP_ANY)]

    for b_name, b_code in backends:
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, b_code)
            if cap.isOpened():
                ok, frame = _read_warmup_frame(cap, attempts=6)
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    is_blank = float(frame.std()) < 0.5
                    tag = " [Blank/Idle]" if is_blank else ""
                    found.append(
                        {
                            "index": idx,
                            "backend": b_name,
                            "label": f"Camera #{idx} [{b_name.upper()}] ({w}x{h}){tag}",
                            "width": int(w),
                            "height": int(h),
                            "is_blank": is_blank,
                        }
                    )
            cap.release()

    # Prefer non-blank cameras first, and MSMF higher-res virtual cams near the top.
    found.sort(key=lambda c: (bool(c["is_blank"]), -int(c["width"]), int(c["index"])))
    return found


class CameraManager:
    """Thread-safe camera feed supporting virtual webcams, IP camera streams, and demo desk."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mode = "demo"  # 'demo' | 'webcam' | 'ip_url' | 'uploaded'
        self._source_label = "Demo Sticker Desk"
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: np.ndarray = _build_demo_desk_frame()
        self._demo_base: np.ndarray = self._latest_frame.copy()
        self._uploaded_frame: Optional[np.ndarray] = None
        self._last_error: Optional[str] = None

    @property
    def status(self) -> Dict[str, object]:
        with self._lock:
            h, w = self._latest_frame.shape[:2]
            return {
                "mode": self._mode,
                "source": self._source_label,
                "width": int(w),
                "height": int(h),
                "error": self._last_error,
            }

    def _stop_capture_thread(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _open_capture(self, source: int | str, backend: str = "auto") -> cv2.VideoCapture:
        if isinstance(source, int) and platform.system().lower() == "windows":
            order = [backend] if backend in ("msmf", "dshow", "any") else ["msmf", "dshow", "any"]
            for b_name in order:
                cap = cv2.VideoCapture(source, _backend_code(b_name))
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    return cap
                cap.release()

        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _reader_loop(self) -> None:
        fail_count = 0
        while self._running:
            cap = self._cap
            if cap is None or not cap.isOpened():
                break
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                fail_count = 0
                # Resize oversized phone feeds cleanly to keep CV & WebSocket fast.
                h, w = frame.shape[:2]
                if w > 960:
                    new_h = int(h * (960.0 / w))
                    frame = cv2.resize(frame, (960, new_h), interpolation=cv2.INTER_AREA)
                with self._lock:
                    self._latest_frame = frame
                    self._last_error = None
            else:
                fail_count += 1
                if fail_count > 45:
                    with self._lock:
                        self._last_error = "Camera stream interrupted or unreachable."
                    time.sleep(0.25)
                else:
                    time.sleep(0.02)

    def connect_webcam(self, index: int, backend: str = "auto") -> Tuple[bool, str]:
        self._stop_capture_thread()
        cap = self._open_capture(int(index), backend=backend)
        if not cap.isOpened():
            cap.release()
            msg = f"Could not open virtual/USB camera #{index} ({backend}). Check GlideX/DroidCam/Iriun is active."
            with self._lock:
                self._last_error = msg
            return False, msg

        ok, frame = _read_warmup_frame(cap, attempts=12)
        if not ok or frame is None:
            cap.release()
            msg = f"Camera #{index} ({backend}) opened but returned no frames."
            with self._lock:
                self._last_error = msg
            return False, msg

        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * (960.0 / w))), interpolation=cv2.INTER_AREA)

        with self._lock:
            self._cap = cap
            self._mode = "webcam"
            self._source_label = f"Mobile Virtual Webcam #{index} ({backend.upper()})"
            self._latest_frame = frame
            self._last_error = None

        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True, f"Connected to Camera #{index} ({backend.upper()})"

    def connect_ip_url(self, url: str) -> Tuple[bool, str]:
        cleaned = url.strip()
        if not cleaned:
            return False, "Please enter a valid mobile IP camera URL."
        self._stop_capture_thread()
        cap = self._open_capture(cleaned)
        if not cap.isOpened():
            cap.release()
            msg = f"Unable to connect to IP stream: {cleaned}"
            with self._lock:
                self._last_error = msg
            return False, msg

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            msg = f"Connected to {cleaned}, but no video frame arrived."
            with self._lock:
                self._last_error = msg
            return False, msg

        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * (960.0 / w))), interpolation=cv2.INTER_AREA)

        with self._lock:
            self._cap = cap
            self._mode = "ip_url"
            self._source_label = f"Phone Stream ({cleaned})"
            self._latest_frame = frame
            self._last_error = None

        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True, f"Connected to {cleaned}"

    def use_demo(self) -> None:
        self._stop_capture_thread()
        with self._lock:
            self._mode = "demo"
            self._source_label = "Demo Sticker Desk"
            self._latest_frame = self._demo_base.copy()
            self._last_error = None

    def set_uploaded_image(self, frame_bgr: np.ndarray, label: str = "Uploaded Sticker Photo") -> None:
        self._stop_capture_thread()
        h, w = frame_bgr.shape[:2]
        if w > 960:
            frame_bgr = cv2.resize(frame_bgr, (960, int(h * (960.0 / w))), interpolation=cv2.INTER_AREA)
        with self._lock:
            self._mode = "uploaded"
            self._source_label = label
            self._uploaded_frame = frame_bgr.copy()
            self._latest_frame = frame_bgr.copy()
            self._last_error = None

    def get_frame(self) -> np.ndarray:
        with self._lock:
            return self._latest_frame.copy()

    def close(self) -> None:
        self._stop_capture_thread()

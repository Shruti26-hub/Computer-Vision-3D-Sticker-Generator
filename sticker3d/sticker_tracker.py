"""Feature-based physical sticker tracker with occlusion hold for hand gestures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class TrackedAnchor:
    """Normalized anchor position and size of the sticker in the camera frame."""

    locked: bool = False
    tracking_ok: bool = False
    center: Tuple[float, float] = (0.5, 0.5)
    scale: float = 0.35
    angle_deg: float = 0.0
    corners: List[List[float]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.corners is None:
            self.corners = [[0.35, 0.35], [0.65, 0.35], [0.65, 0.65], [0.35, 0.65]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "locked": self.locked,
            "tracking_ok": self.tracking_ok,
            "center": [round(self.center[0], 4), round(self.center[1], 4)],
            "scale": round(self.scale, 4),
            "angle_deg": round(self.angle_deg, 2),
            "corners": [[round(c[0], 4), round(c[1], 4)] for c in self.corners],
        }


def _is_valid_quad(pts: np.ndarray, frame_w: int, frame_h: int, base_area: float) -> bool:
    """Check that a projected 4-point quad is convex, in-bounds, and sensibly scaled."""
    if pts.shape != (4, 1, 2):
        return False
    poly = pts.reshape(4, 2)
    if not np.all(np.isfinite(poly)):
        return False
    if not cv2.isContourConvex(poly.astype(np.float32)):
        return False
    area = abs(cv2.contourArea(poly.astype(np.float32)))
    if area < max(400.0, base_area * 0.18) or area > frame_w * frame_h * 0.92:
        return False
    return True


class StickerTracker:
    """Tracks a captured sticker template across live camera frames via ORB + Homography."""

    def __init__(self) -> None:
        self._orb = cv2.ORB_create(nfeatures=650)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._tpl_kp = None
        self._tpl_des = None
        self._tpl_w = 1
        self._tpl_h = 1
        self._anchor = TrackedAnchor()

    def clear(self) -> None:
        self._tpl_kp = None
        self._tpl_des = None
        self._anchor = TrackedAnchor()

    def set_template(
        self,
        template_bgr: np.ndarray,
        template_mask: Optional[np.ndarray],
        bbox_norm: Tuple[float, float, float, float],
    ) -> None:
        """Register a captured sticker template and its initial normalized box."""
        gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        self._tpl_h, self._tpl_w = gray.shape[:2]

        mask = None
        if template_mask is not None and template_mask.shape[:2] == gray.shape[:2]:
            mask = template_mask

        kp, des = self._orb.detectAndCompute(gray, mask)
        if kp is None or des is None or len(kp) < 6:
            kp, des = self._orb.detectAndCompute(gray, None)

        self._tpl_kp = kp
        self._tpl_des = des

        x, y, w, h = bbox_norm
        cx = x + w * 0.5
        cy = y + h * 0.5
        self._anchor = TrackedAnchor(
            locked=True,
            tracking_ok=True,
            center=(float(cx), float(cy)),
            scale=float(max(w, h)),
            angle_deg=0.0,
            corners=[
                [x, y],
                [x + w, y],
                [x + w, y + h],
                [x, y + h],
            ],
        )

    def update(self, frame_bgr: np.ndarray) -> TrackedAnchor:
        """Update anchor position using ORB matching; hold smoothly if hand occludes sticker."""
        if not self._anchor.locked or self._tpl_des is None or len(self._tpl_kp) < 6:
            return self._anchor

        fh, fw = frame_bgr.shape[:2]
        proc_scale = min(1.0, 480.0 / max(fw, 1))
        if proc_scale < 1.0:
            small = cv2.resize(
                frame_bgr,
                (int(fw * proc_scale), int(fh * proc_scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame_bgr

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        kp_frame, des_frame = self._orb.detectAndCompute(gray, None)
        if des_frame is None or len(kp_frame) < 8:
            self._anchor.tracking_ok = False
            return self._anchor

        matches = self._matcher.knnMatch(self._tpl_des, des_frame, k=2)
        good = []
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < 0.76 * pair[1].distance:
                good.append(pair[0])

        if len(good) < 10:
            self._anchor.tracking_ok = False
            return self._anchor

        src_pts = np.float32([self._tpl_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.5)
        if H is None:
            self._anchor.tracking_ok = False
            return self._anchor

        tpl_corners = np.float32(
            [
                [0, 0],
                [self._tpl_w, 0],
                [self._tpl_w, self._tpl_h],
                [0, self._tpl_h],
            ]
        ).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(tpl_corners, H)

        sw, sh = small.shape[1], small.shape[0]
        base_area = (self._tpl_w * self._tpl_h) * (proc_scale ** 2)
        if not _is_valid_quad(projected, sw, sh, base_area):
            self._anchor.tracking_ok = False
            return self._anchor

        pts_norm = projected.reshape(4, 2) / np.array([[sw, sh]], dtype=np.float32)
        cx = float(np.mean(pts_norm[:, 0]))
        cy = float(np.mean(pts_norm[:, 1]))
        width_n = float(np.linalg.norm(pts_norm[1] - pts_norm[0]))
        height_n = float(np.linalg.norm(pts_norm[3] - pts_norm[0]))
        scale_n = float(np.clip(max(width_n, height_n), 0.10, 0.85))
        dx, dy = pts_norm[1] - pts_norm[0]
        angle_deg = float(np.degrees(np.arctan2(dy, dx)))

        # Exponential smoothing to eliminate micro-jitter.
        alpha = 0.35
        old_cx, old_cy = self._anchor.center
        self._anchor.center = (
            (1.0 - alpha) * old_cx + alpha * cx,
            (1.0 - alpha) * old_cy + alpha * cy,
        )
        self._anchor.scale = (1.0 - alpha) * self._anchor.scale + alpha * scale_n
        self._anchor.angle_deg = (1.0 - alpha) * self._anchor.angle_deg + alpha * angle_deg
        self._anchor.corners = pts_norm.tolist()
        self._anchor.tracking_ok = True
        return self._anchor

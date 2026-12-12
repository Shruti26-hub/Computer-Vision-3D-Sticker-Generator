"""MediaPipe hand-gesture tracker for 3D sticker pop-out, zoom, 360 spin, reset, and cancel."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class HandTelemetry:
    """Processed hand gesture state for AR 3D sticker interaction."""

    detected: bool = False
    hand_count: int = 0
    gesture: str = "none"
    popped: bool = False
    auto_spin: bool = False
    zoom: float = 1.0
    rot_x: float = 0.0
    rot_y: float = 0.0
    hand_center: Tuple[float, float] = (0.5, 0.5)
    pinch_ratio: float = 0.0
    cancel_sticker: bool = False
    landmarks_2d: List[List[Tuple[float, float]]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "detected": self.detected,
            "hand_count": self.hand_count,
            "gesture": self.gesture,
            "popped": self.popped,
            "auto_spin": self.auto_spin,
            "zoom": round(self.zoom, 3),
            "rot_x": round(self.rot_x, 3),
            "rot_y": round(self.rot_y, 3),
            "hand_center": [round(self.hand_center[0], 4), round(self.hand_center[1], 4)],
            "pinch_ratio": round(self.pinch_ratio, 3),
            "cancel_sticker": self.cancel_sticker,
            "landmarks_2d": self.landmarks_2d,
        }


def _dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _pinch_ratio_to_zoom(pinch_ratio: float) -> float:
    """Map normalized thumb-index gap to zoom: joined <= 0.36 -> 1.0x (original), spread -> 3.5x."""
    t = float(np.clip((pinch_ratio - 0.36) / (1.08 - 0.36), 0.0, 1.0))
    return float(1.0 + (t ** 1.15) * (3.50 - 1.0))


def _classify_single_hand(lms) -> Tuple[str, float, Tuple[float, float]]:
    """
    Classify one 21-landmark hand into (gesture_name, pinch_ratio, center_xy).

    Gestures:
      - 'fist': all 5 digits curled tightly into palm -> cancel / clear 3D sticker
      - 'thumbs_up': thumb extended upward while 4 fingers curled -> stop spin & reset zoom
      - 'rock': index + pinky extended -> toggle 360 turntable auto-spin
      - 'pinch_zoom': thumb+index joined (<0.38) = 1.0x original, or spread with pinky curled = zoom in/out
      - 'open_palm': 3+ fingers open including pinky -> pop out 3D sticker & stop spin
    """
    wrist = lms[0]
    palm_size = max(_dist(wrist, lms[9]), 1e-4)

    d_index_tip = _dist(wrist, lms[8])
    d_middle_tip = _dist(wrist, lms[12])

    index_ext = d_index_tip > 1.10 * _dist(wrist, lms[6])
    middle_ext = d_middle_tip > 1.15 * _dist(wrist, lms[10])
    ring_ext = _dist(wrist, lms[16]) > 1.15 * _dist(wrist, lms[14])
    pinky_ext = _dist(wrist, lms[20]) > 1.15 * _dist(wrist, lms[18])
    thumb_ext = _dist(lms[17], lms[4]) > 1.16 * _dist(lms[17], lms[3])

    four_fingers = sum([index_ext, middle_ext, ring_ext, pinky_ext])
    pinch_ratio = _dist(lms[4], lms[8]) / palm_size
    center = (float(lms[9].x), float(lms[9].y))

    # Index reaches further out than curled middle finger -> pinch/point pose, not fist.
    index_reaching_out = d_index_tip > 1.18 * max(d_middle_tip, 1e-4)

    # 1. Closed Fist (all 4 fingers curled at similar depth & thumb tucked) -> Cancel / Clear.
    if four_fingers == 0 and not thumb_ext and not index_reaching_out and pinch_ratio < 0.50:
        return "fist", pinch_ratio, center

    # 2. Thumbs Up (only thumb extended upward while 4 fingers curled) -> Reset & stop spin.
    if four_fingers == 0 and thumb_ext and not index_reaching_out and lms[4].y < (lms[5].y - 0.03):
        return "thumbs_up", pinch_ratio, center

    # 3. Rock / Horns (index + pinky extended, middle + ring curled) -> Toggle 360 spin.
    if index_ext and pinky_ext and not middle_ext and not ring_ext:
        return "rock", pinch_ratio, center

    # 4. Thumb + Index Joined (OK-pinch or closed pinch) -> Original form (1.0x), even if other fingers are up.
    if pinch_ratio < 0.38:
        return "pinch_zoom", pinch_ratio, center

    # 5. Open Palm (3+ fingers open including pinky, thumb separated) -> Pop Out 3D / Stop Spin.
    if four_fingers >= 3 and pinky_ext:
        return "open_palm", pinch_ratio, center

    # 6. Thumb + Index Spread Zoom (pinky curled/relaxed, thumb+index adjusting size).
    if not pinky_ext and (index_ext or thumb_ext or index_reaching_out):
        return "pinch_zoom", pinch_ratio, center

    return "hover", pinch_ratio, center


class HandGestureTracker:
    """Stateful MediaPipe HandLandmarker wrapper with debounced gestures."""

    def __init__(self, model_path: str | Path) -> None:
        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

        self._popped = False
        self._auto_spin = False
        self._zoom = 1.0

        self._open_streak = 0
        self._fist_streak = 0
        self._rock_streak = 0
        self._thumb_streak = 0

        self._rock_latched = False
        self._fist_latched = False

        # Two-hand relative zoom anchor state.
        self._two_hand_zoom_active = False
        self._two_hand_anchor_metric = 0.0
        self._two_hand_anchor_scale = 1.0

    def reset_state(self) -> None:
        self._popped = False
        self._auto_spin = False
        self._zoom = 1.0
        self._open_streak = 0
        self._fist_streak = 0
        self._rock_streak = 0
        self._thumb_streak = 0
        self._rock_latched = False
        self._fist_latched = False
        self._two_hand_zoom_active = False

    def set_override(self, action: str) -> None:
        """Apply manual UI button override for testing or hands-free control."""
        if action == "pop":
            self._popped = True
        elif action == "dock":
            self._popped = False
            self._auto_spin = False
        elif action == "toggle_spin":
            self._popped = True
            self._auto_spin = not self._auto_spin
        elif action == "zoom_in":
            self._popped = True
            self._zoom = float(np.clip(self._zoom * 1.25, 0.35, 3.8))
        elif action == "zoom_out":
            self._zoom = float(np.clip(self._zoom * 0.8, 0.35, 3.8))
        elif action == "reset":
            self.reset_state()

    def process(self, frame_bgr: np.ndarray) -> HandTelemetry:
        """Run hand landmark detection and update pop/zoom/spin/cancel state."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        hands = result.hand_landmarks or []
        if not hands:
            self._open_streak = 0
            self._fist_streak = 0
            self._rock_streak = 0
            self._thumb_streak = 0
            self._rock_latched = False
            self._fist_latched = False
            self._two_hand_zoom_active = False
            return HandTelemetry(
                detected=False,
                hand_count=0,
                gesture="none",
                popped=self._popped,
                auto_spin=self._auto_spin,
                zoom=self._zoom,
            )

        landmarks_2d = [
            [(round(float(pt.x), 4), round(float(pt.y), 4)) for pt in hand]
            for hand in hands
        ]

        # Two-hand spread zoom takes priority when two hands are visible.
        if len(hands) >= 2:
            h1, h2 = hands[0], hands[1]
            c1 = (float(h1[9].x), float(h1[9].y))
            c2 = (float(h2[9].x), float(h2[9].y))
            avg_palm = max((_dist(h1[0], h1[9]) + _dist(h2[0], h2[9])) * 0.5, 1e-4)
            span_metric = _dist(h1[8], h2[8]) / avg_palm

            self._popped = True
            if not self._two_hand_zoom_active:
                self._two_hand_zoom_active = True
                self._two_hand_anchor_metric = max(span_metric, 0.25)
                self._two_hand_anchor_scale = self._zoom
            else:
                ratio = span_metric / max(self._two_hand_anchor_metric, 0.15)
                target_zoom = float(np.clip(self._two_hand_anchor_scale * ratio, 0.35, 3.8))
                self._zoom = 0.65 * self._zoom + 0.35 * target_zoom

            mid = ((c1[0] + c2[0]) * 0.5, (c1[1] + c2[1]) * 0.5)
            return HandTelemetry(
                detected=True,
                hand_count=len(hands),
                gesture="two_hand_zoom",
                popped=self._popped,
                auto_spin=self._auto_spin,
                zoom=self._zoom,
                hand_center=mid,
                pinch_ratio=span_metric,
                landmarks_2d=landmarks_2d,
            )

        self._two_hand_zoom_active = False

        # Single-hand classification.
        gesture, pinch_ratio, center = _classify_single_hand(hands[0])
        cancel_triggered = False

        if gesture != "rock":
            self._rock_streak = 0
            self._rock_latched = False
        if gesture != "fist":
            self._fist_streak = 0
            self._fist_latched = False
        if gesture != "thumbs_up":
            self._thumb_streak = 0

        if gesture == "open_palm":
            self._open_streak += 1
            if self._open_streak >= 2:
                self._popped = True
                self._auto_spin = False
        elif gesture == "fist":
            self._fist_streak += 1
            self._open_streak = 0
            if self._fist_streak >= 2 and not self._fist_latched:
                self._fist_latched = True
                self._popped = False
                self._auto_spin = False
                self._zoom = 1.0
                cancel_triggered = True
        elif gesture == "rock":
            self._rock_streak += 1
            self._open_streak = 0
            if self._rock_streak >= 2 and not self._rock_latched:
                self._rock_latched = True
                self._popped = True
                self._auto_spin = not self._auto_spin
        elif gesture == "thumbs_up":
            self._thumb_streak += 1
            self._open_streak = 0
            if self._thumb_streak >= 2:
                self._zoom = 1.0
                self._auto_spin = False
        elif gesture == "pinch_zoom":
            self._open_streak = 0
            self._popped = True
            target_zoom = _pinch_ratio_to_zoom(pinch_ratio)
            self._zoom = 0.62 * self._zoom + 0.38 * target_zoom
        else:
            self._open_streak = 0

        return HandTelemetry(
            detected=True,
            hand_count=1,
            gesture=gesture,
            popped=self._popped,
            auto_spin=self._auto_spin,
            zoom=self._zoom,
            hand_center=center,
            pinch_ratio=pinch_ratio,
            cancel_sticker=cancel_triggered,
            landmarks_2d=landmarks_2d,
        )

    def close(self) -> None:
        self._landmarker.close()

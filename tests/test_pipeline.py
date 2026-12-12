"""Verification tests for sticker segmentation, 3D mesh export, tracking, gestures, and API."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sticker3d.camera_manager import _build_demo_desk_frame
from sticker3d.hand_tracker import HandGestureTracker, _classify_single_hand, _pinch_ratio_to_zoom
from sticker3d.sticker_segmenter import create_sticker_asset, detect_sticker_candidates
from sticker3d.sticker_tracker import StickerTracker


def _make_hand(coords):
    return [SimpleNamespace(x=float(x), y=float(y), z=0.0) for x, y in coords]


class TestSticker3DPipeline(unittest.TestCase):
    def test_detect_segment_and_build_3d_mesh(self) -> None:
        frame = _build_demo_desk_frame()
        candidates = detect_sticker_candidates(frame)
        self.assertGreaterEqual(len(candidates), 1)

        asset = create_sticker_asset(frame)
        payload = asset.to_mesh_payload()

        self.assertGreater(payload["vertex_count"], 100)
        self.assertGreater(payload["triangle_count"], 100)
        self.assertTrue(np.all(np.isfinite(asset.vertices)))
        self.assertTrue(np.all(np.isfinite(asset.normals)))
        self.assertGreater(float(asset.vertices[:, 2].max()), 0.1)
        self.assertLess(float(asset.vertices[:, 2].min()), 0.0)
        self.assertTrue(asset.glb_bytes[:4] == b"glTF")
        self.assertTrue(payload["texture_data_url"].startswith("data:image/png;base64,"))

    def test_sticker_tracker_shift_and_occlusion_hold(self) -> None:
        frame = _build_demo_desk_frame()
        asset = create_sticker_asset(frame)

        tracker = StickerTracker()
        tracker.set_template(asset.template_bgr, asset.template_mask, asset.bbox_norm)

        # Shift frame by (+20, -15) px and verify tracker tracks movement.
        M = np.float32([[1, 0, 20], [0, 1, -15]])
        shifted = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))
        anchor_shifted = tracker.update(shifted)
        self.assertTrue(anchor_shifted.locked)
        self.assertTrue(anchor_shifted.tracking_ok)

        # Blackout frame (hand occlusion) should keep locked anchor gracefully.
        occluded = np.zeros_like(frame)
        anchor_hold = tracker.update(occluded)
        self.assertTrue(anchor_hold.locked)
        self.assertFalse(anchor_hold.tracking_ok)

    def test_hand_gesture_classification_and_overrides(self) -> None:
        # Construct canonical 21-point open palm (all fingers far from wrist at (0.5, 0.8)).
        open_coords = [(0.5, 0.8)] * 21
        open_coords[9] = (0.5, 0.55)
        open_coords[17] = (0.62, 0.58)
        open_coords[3] = (0.36, 0.62)
        open_coords[4] = (0.25, 0.52)  # thumb tip far from pinky MCP (0.62, 0.58)
        open_coords[6], open_coords[8] = (0.42, 0.45), (0.38, 0.25)
        open_coords[10], open_coords[12] = (0.50, 0.42), (0.50, 0.20)
        open_coords[14], open_coords[16] = (0.57, 0.44), (0.59, 0.24)
        open_coords[18], open_coords[20] = (0.64, 0.48), (0.68, 0.31)
        g_open, _, _ = _classify_single_hand(_make_hand(open_coords))
        self.assertEqual(g_open, "open_palm")

        # Construct closed fist (tips closer to wrist than PIPs).
        fist_coords = [(0.5, 0.8)] * 21
        fist_coords[9] = (0.5, 0.55)
        fist_coords[17] = (0.62, 0.58)
        fist_coords[3], fist_coords[4] = (0.42, 0.60), (0.47, 0.62)
        fist_coords[6], fist_coords[8] = (0.43, 0.50), (0.44, 0.62)
        fist_coords[10], fist_coords[12] = (0.50, 0.49), (0.50, 0.63)
        fist_coords[14], fist_coords[16] = (0.56, 0.50), (0.56, 0.63)
        fist_coords[18], fist_coords[20] = (0.62, 0.52), (0.61, 0.64)
        g_fist, _, _ = _classify_single_hand(_make_hand(fist_coords))
        self.assertEqual(g_fist, "fist")

        # Construct wide pinch_zoom (thumb + index spread apart) -> zoomed in (> 2.0x).
        zoom_wide_coords = list(fist_coords)
        zoom_wide_coords[4] = (0.28, 0.50)
        zoom_wide_coords[8] = (0.40, 0.28)
        g_zoom_wide, ratio_wide, _ = _classify_single_hand(_make_hand(zoom_wide_coords))
        self.assertEqual(g_zoom_wide, "pinch_zoom")
        self.assertGreater(ratio_wide, 0.8)
        self.assertGreater(_pinch_ratio_to_zoom(ratio_wide), 2.0)

        # Even if middle finger is relaxed while pinky is curled, pinch_zoom still triggers.
        zoom_relaxed_mid = list(zoom_wide_coords)
        zoom_relaxed_mid[12] = (0.50, 0.28)
        g_relaxed, _, _ = _classify_single_hand(_make_hand(zoom_relaxed_mid))
        self.assertEqual(g_relaxed, "pinch_zoom")

        # Joined thumb + index (both with curled fingers OR OK-sign with middle/ring/pinky up) -> 1.0x original form.
        zoom_joined_coords = list(open_coords)
        zoom_joined_coords[3] = (0.39, 0.50)
        zoom_joined_coords[4] = (0.40, 0.43)
        zoom_joined_coords[6] = (0.42, 0.45)
        zoom_joined_coords[8] = (0.40, 0.44)
        g_joined, ratio_joined, _ = _classify_single_hand(_make_hand(zoom_joined_coords))
        self.assertEqual(g_joined, "pinch_zoom")
        self.assertLess(ratio_joined, 0.36)
        self.assertAlmostEqual(_pinch_ratio_to_zoom(ratio_joined), 1.0, places=3)

        # Construct rock (index + pinky extended, middle + ring curled).
        rock_coords = list(fist_coords)
        rock_coords[8] = (0.40, 0.22)
        rock_coords[20] = (0.68, 0.28)
        g_rock, _, _ = _classify_single_hand(_make_hand(rock_coords))
        self.assertEqual(g_rock, "rock")

        # Construct thumbs_up (thumb extended upward above index knuckle, 4 fingers curled).
        thumb_coords = list(fist_coords)
        thumb_coords[5] = (0.44, 0.55)
        thumb_coords[3] = (0.38, 0.48)
        thumb_coords[4] = (0.36, 0.36)
        g_thumb, _, _ = _classify_single_hand(_make_hand(thumb_coords))
        self.assertEqual(g_thumb, "thumbs_up")

        tracker = HandGestureTracker(ROOT / "models" / "hand_landmarker.task")
        try:
            tel = tracker.process(_build_demo_desk_frame())
            self.assertFalse(tel.detected)
            tracker.set_override("pop")
            tracker.set_override("toggle_spin")
            tracker.set_override("zoom_in")
            tel2 = tracker.process(_build_demo_desk_frame())
            self.assertTrue(tel2.popped)
            self.assertTrue(tel2.auto_spin)
            self.assertGreater(tel2.zoom, 1.0)
            tracker.set_override("dock")
            tel3 = tracker.process(_build_demo_desk_frame())
            self.assertFalse(tel3.popped)
            self.assertFalse(tel3.auto_spin)
        finally:
            tracker.close()

    def test_app_state_and_route_logic(self) -> None:
        import app as app_mod

        app_state = app_mod.AppState()
        app_mod.state = app_state
        try:
            # Verify static frontend exists and includes expected UI title.
            index_path = app_mod.STATIC_DIR / "index.html"
            self.assertTrue(index_path.exists())
            self.assertIn("Sticker3D AR", index_path.read_text(encoding="utf-8"))
            self.assertTrue((app_mod.STATIC_DIR / "vendor" / "three.min.js").exists())

            # Capture sticker from demo desk and generate 3D mesh + GLB.
            frame = app_state.camera.get_frame()
            asset = app_mod._build_asset_sync(frame, None)
            self.assertGreater(asset.to_mesh_payload()["vertex_count"], 100)
            self.assertEqual(asset.glb_bytes[:4], b"glTF")

            # Verify hand gesture overrides and frame streaming payload.
            app_state.hand_tracker.set_override("pop")
            app_state.hand_tracker.set_override("zoom_in")
            frame_payload = app_mod._process_frame_sync()
            self.assertTrue(frame_payload["hand"]["popped"])
            self.assertGreater(frame_payload["hand"]["zoom"], 1.0)
            self.assertTrue(frame_payload["anchor"]["locked"])
            self.assertGreater(len(frame_payload["frame_b64"]), 100)
        finally:
            app_state.camera.close()
            app_state.hand_tracker.close()
            app_mod.state = None


if __name__ == "__main__":
    unittest.main(verbosity=2)

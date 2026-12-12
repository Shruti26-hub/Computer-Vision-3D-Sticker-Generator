"""Sticker segmentation and 3D puffy mesh generation."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh
from PIL import Image


@dataclass
class StickerAsset:
    """Segmented sticker cutout and generated 3D mesh payload."""

    rgba: np.ndarray  # (H, W, 4) uint8 RGBA
    bbox_norm: Tuple[float, float, float, float]  # (x, y, w, h) in [0, 1]
    template_bgr: np.ndarray  # Cropped BGR image for feature tracking
    template_mask: np.ndarray  # Binary uint8 mask matching template_bgr
    vertices: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32
    uvs: np.ndarray  # (N, 2) float32
    indices: np.ndarray  # (M,) uint32
    texture_data_url: str
    glb_bytes: bytes

    def to_mesh_payload(self) -> Dict[str, object]:
        """Return JSON-serializable mesh geometry and texture for Three.js."""
        return {
            "vertices": np.round(self.vertices, 5).ravel().tolist(),
            "normals": np.round(self.normals, 5).ravel().tolist(),
            "uvs": np.round(self.uvs, 5).ravel().tolist(),
            "indices": self.indices.ravel().tolist(),
            "texture_data_url": self.texture_data_url,
            "aspect": float(self.rgba.shape[1]) / max(float(self.rgba.shape[0]), 1.0),
            "bbox_norm": list(self.bbox_norm),
            "vertex_count": int(self.vertices.shape[0]),
            "triangle_count": int(self.indices.size // 3),
        }


def _refine_mask_with_grabcut(
    frame_bgr: np.ndarray,
    rect_xywh: Tuple[int, int, int, int],
    seed_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Refine a foreground sticker mask inside rect_xywh using GrabCut."""
    h, w = frame_bgr.shape[:2]
    x, y, rw, rh = rect_xywh
    x = max(0, min(x, w - 2))
    y = max(0, min(y, h - 2))
    rw = max(2, min(rw, w - x))
    rh = max(2, min(rh, h - y))

    gc_mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    if seed_mask is not None and np.count_nonzero(seed_mask) > 50:
        gc_mask[:] = cv2.GC_BGD
        gc_mask[y : y + rh, x : x + rw] = cv2.GC_PR_BGD
        gc_mask[seed_mask > 127] = cv2.GC_PR_FGD
        eroded = cv2.erode(seed_mask, np.ones((7, 7), np.uint8), iterations=1)
        gc_mask[eroded > 127] = cv2.GC_FGD
        mode = cv2.GC_INIT_WITH_MASK
    else:
        gc_mask[:] = cv2.GC_BGD
        mode = cv2.GC_INIT_WITH_RECT

    try:
        cv2.grabCut(frame_bgr, gc_mask, (x, y, rw, rh), bgd_model, fgd_model, 4, mode)
    except cv2.error:
        # Fallback to seed mask or simple rectangle if GrabCut fails on uniform ROI.
        if seed_mask is not None and np.count_nonzero(seed_mask) > 50:
            return (seed_mask > 127).astype(np.uint8) * 255
        fallback = np.zeros((h, w), np.uint8)
        fallback[y : y + rh, x : x + rw] = 255
        return fallback

    fg_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    return fg_mask


def _clean_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected foreground component and fill interior holes."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return cleaned

    areas = stats[1:, cv2.CC_STAT_AREA]
    best_label = 1 + int(np.argmax(areas))
    single = np.where(labels == best_label, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(single, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(single)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)
    return filled


def detect_sticker_candidates(
    frame_bgr: np.ndarray,
    exclude_box_norm: Optional[Tuple[float, float, float, float]] = None,
) -> List[Tuple[int, int, int, int]]:
    """Detect candidate sticker bounding boxes (x, y, w, h) in a camera frame."""
    h, w = frame_bgr.shape[:2]
    frame_area = float(h * w)

    blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimate desk/surface color from outer border strip.
    border_px = max(8, int(min(h, w) * 0.05))
    border_samples = np.concatenate(
        [
            lab[:border_px, :, :].reshape(-1, 3),
            lab[-border_px:, :, :].reshape(-1, 3),
            lab[:, :border_px, :].reshape(-1, 3),
            lab[:, -border_px:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_samples, axis=0)
    color_dist = np.linalg.norm(lab - bg_median, axis=2)

    # Normalize perceptual color distance + edge cue.
    dist_u8 = np.clip(color_dist * (255.0 / max(float(np.percentile(color_dist, 98)), 25.0)), 0, 255).astype(
        np.uint8
    )
    _, thresh_color = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 140)
    edges_dilated = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)

    combined = cv2.bitwise_or(thresh_color, edges_dilated)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[Tuple[float, Tuple[int, int, int, int]]] = []

    cx_frame, cy_frame = w * 0.5, h * 0.5
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * 0.015 or area > frame_area * 0.85:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 24 or bh < 24:
            continue
        touches_border = x <= 2 or y <= 2 or (x + bw) >= (w - 2) or (y + bh) >= (h - 2)
        cx = x + bw * 0.5
        cy = y + bh * 0.5
        if exclude_box_norm is not None:
            ex0, ey0, ex1, ey1 = exclude_box_norm
            cnx, cny = cx / max(float(w), 1.0), cy / max(float(h), 1.0)
            if ex0 <= cnx <= ex1 and ey0 <= cny <= ey1:
                continue
        center_dist = np.hypot((cx - cx_frame) / w, (cy - cy_frame) / h)
        score = area / frame_area - 0.35 * center_dist - (0.25 if touches_border else 0.0)
        candidates.append((score, (x, y, bw, bh)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [rect for _, rect in candidates[:5]]


def segment_sticker(
    frame_bgr: np.ndarray,
    roi_norm: Optional[Tuple[float, float, float, float]] = None,
    exclude_box_norm: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Segment a sticker from frame_bgr and return (tight_rgba, tight_bbox_px).

    If roi_norm (x, y, w, h) in [0, 1] is provided, segmentation is focused there;
    otherwise auto-detection selects the strongest candidate sticker.
    """
    h, w = frame_bgr.shape[:2]

    if roi_norm is not None:
        rx = int(np.clip(roi_norm[0], 0.0, 0.95) * w)
        ry = int(np.clip(roi_norm[1], 0.0, 0.95) * h)
        rw = int(np.clip(roi_norm[2], 0.05, 1.0) * w)
        rh = int(np.clip(roi_norm[3], 0.05, 1.0) * h)
        rw = min(rw, w - rx)
        rh = min(rh, h - ry)
        rect = (rx, ry, rw, rh)
        raw_mask = _refine_mask_with_grabcut(frame_bgr, rect)
    else:
        candidates = detect_sticker_candidates(frame_bgr, exclude_box_norm=exclude_box_norm)
        if candidates:
            x, y, bw, bh = candidates[0]
            pad_x = max(6, int(bw * 0.06))
            pad_y = max(6, int(bh * 0.06))
            rx = max(0, x - pad_x)
            ry = max(0, y - pad_y)
            rw = min(w - rx, bw + 2 * pad_x)
            rh = min(h - ry, bh + 2 * pad_y)
            rect = (rx, ry, rw, rh)
            raw_mask = _refine_mask_with_grabcut(frame_bgr, rect)
        else:
            # Central box fallback when background is ambiguous.
            rect = (int(w * 0.2), int(h * 0.18), int(w * 0.6), int(h * 0.64))
            raw_mask = _refine_mask_with_grabcut(frame_bgr, rect)

    mask = _clean_largest_component(raw_mask)
    if np.count_nonzero(mask) < 100:
        # Fallback to the target rectangle itself so capture never returns empty geometry.
        rx, ry, rw, rh = rect
        mask = np.zeros((h, w), np.uint8)
        mask[ry : ry + rh, rx : rx + rw] = 255

    ys, xs = np.where(mask > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    pad = 4
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad)
    y1 = min(h, y1 + pad)

    crop_bgr = frame_bgr[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]

    # Soften alpha edges slightly for smooth anti-aliased rendering.
    alpha = cv2.GaussianBlur(crop_mask, (5, 5), 1.0)
    alpha = np.where(crop_mask > 0, np.maximum(alpha, 180), alpha).astype(np.uint8)

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgba = np.dstack([crop_rgb, alpha])
    return rgba, (x0, y0, x1 - x0, y1 - y0)


def _compute_vertex_normals(vertices: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals for triangle mesh."""
    normals = np.zeros_like(vertices, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    v0 = vertices[tris[:, 0]]
    v1 = vertices[tris[:, 1]]
    v2 = vertices[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    for k in range(3):
        np.add.at(normals, tris[:, k], face_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths < 1e-8, 1.0, lengths)
    return (normals / lengths).astype(np.float32)


def build_puffy_sticker_mesh(
    rgba: np.ndarray,
    bbox_px: Tuple[int, int, int, int],
    frame_shape: Tuple[int, int],
    template_bgr: np.ndarray,
    grid_res: int = 64,
    puff_depth: float = 0.20,
    base_thickness: float = 0.04,
) -> StickerAsset:
    """
    Build a watertight, puffed 3D sticker mesh with smooth bevels and UVs.

    Coordinate space: centered at (0, 0, 0), normalized so max(width, height) == 1.0,
    with +Z facing the camera.
    """
    src_h, src_w = rgba.shape[:2]
    max_dim = max(src_w, src_h)
    scale_w = src_w / max_dim
    scale_h = src_h / max_dim

    gw = max(20, int(round(grid_res * scale_w)))
    gh = max(20, int(round(grid_res * scale_h)))

    alpha_src = rgba[:, :, 3]
    mask_grid = cv2.resize(alpha_src, (gw + 1, gh + 1), interpolation=cv2.INTER_AREA)
    binary = (mask_grid > 110).astype(np.uint8)

    # Ensure at least a small interior mask if sticker was super thin.
    if np.count_nonzero(binary) < 9:
        binary[1:-1, 1:-1] = 1

    # Smooth distance transform creates a puffy vinyl/enamel relief.
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5).astype(np.float32)
    dist = cv2.GaussianBlur(dist, (5, 5), 1.1)
    max_dist = float(dist.max())
    d_norm = np.clip(dist / max(max_dist, 1e-5), 0.0, 1.0)

    # Cells active if at least one corner or center is foreground.
    cell_active = (
        (binary[:-1, :-1] > 0)
        | (binary[1:, :-1] > 0)
        | (binary[:-1, 1:] > 0)
        | (binary[1:, 1:] > 0)
    )

    z_front_grid = np.where(
        binary > 0,
        base_thickness + puff_depth * np.power(d_norm, 0.55),
        0.0,
    ).astype(np.float32)
    z_back_grid = np.where(
        binary > 0,
        -base_thickness * 0.65 - 0.15 * puff_depth * np.power(d_norm, 0.7),
        0.0,
    ).astype(np.float32)

    # Build shared vertices for front and back surfaces.
    xs = np.linspace(-0.5 * scale_w, 0.5 * scale_w, gw + 1, dtype=np.float32)
    ys = np.linspace(0.5 * scale_h, -0.5 * scale_h, gh + 1, dtype=np.float32)
    us = np.linspace(0.0, 1.0, gw + 1, dtype=np.float32)
    # PIL / WebGL flipY=true expects v=1 at top, v=0 at bottom.
    vs = np.linspace(1.0, 0.0, gh + 1, dtype=np.float32)

    grid_x, grid_y = np.meshgrid(xs, ys)
    grid_u, grid_v = np.meshgrid(us, vs)

    n_grid = (gh + 1) * (gw + 1)
    front_verts = np.stack([grid_x, grid_y, z_front_grid], axis=-1).reshape(-1, 3)
    back_verts = np.stack([grid_x, grid_y, z_back_grid], axis=-1).reshape(-1, 3)
    uv_grid = np.stack([grid_u, grid_v], axis=-1).reshape(-1, 2)

    vertices_all = np.vstack([front_verts, back_verts]).astype(np.float32)
    uvs_all = np.vstack([uv_grid, uv_grid]).astype(np.float32)

    active_r, active_c = np.where(cell_active)
    tl = active_r * (gw + 1) + active_c
    tr = tl + 1
    bl = (active_r + 1) * (gw + 1) + active_c
    br = bl + 1

    # Front triangles (CCW facing +Z): (tl, bl, br) and (tl, br, tr)
    front_t1 = np.stack([tl, bl, br], axis=-1)
    front_t2 = np.stack([tl, br, tr], axis=-1)

    # Back triangles (CCW facing -Z): reversed winding offset by n_grid
    b_tl, b_tr, b_bl, b_br = tl + n_grid, tr + n_grid, bl + n_grid, br + n_grid
    back_t1 = np.stack([b_tl, b_br, b_bl], axis=-1)
    back_t2 = np.stack([b_tl, b_tr, b_br], axis=-1)

    # Add rim stitch triangles along boundary edges where binary == 0 meets active cell
    # (already closed because boundary vertices have z_front == z_back == 0,
    #  plus stitch any active boundary edge that touches the image border).
    rim_tris: List[Tuple[int, int, int]] = []
    for r, c in zip(active_r.tolist(), active_c.tolist()):
        v_tl = r * (gw + 1) + c
        v_tr = v_tl + 1
        v_bl = (r + 1) * (gw + 1) + c
        v_br = v_bl + 1
        if r == 0 or not cell_active[r - 1, c]:
            rim_tris.append((v_tl, v_tr, v_tr + n_grid))
            rim_tris.append((v_tl, v_tr + n_grid, v_tl + n_grid))
        if r == gh - 1 or not cell_active[r + 1, c]:
            rim_tris.append((v_bl, v_br + n_grid, v_br))
            rim_tris.append((v_bl, v_bl + n_grid, v_br + n_grid))
        if c == 0 or not cell_active[r, c - 1]:
            rim_tris.append((v_tl, v_bl + n_grid, v_bl))
            rim_tris.append((v_tl, v_tl + n_grid, v_bl + n_grid))
        if c == gw - 1 or not cell_active[r, c + 1]:
            rim_tris.append((v_tr, v_br, v_br + n_grid))
            rim_tris.append((v_tr, v_br + n_grid, v_tr + n_grid))

    all_tris = [front_t1, front_t2, back_t1, back_t2]
    if rim_tris:
        all_tris.append(np.array(rim_tris, dtype=np.int64))
    tris = np.vstack(all_tris).astype(np.uint32)

    # Compact mesh to referenced vertices only.
    used_idx, inverse = np.unique(tris.ravel(), return_inverse=True)
    compact_verts = vertices_all[used_idx]
    compact_uvs = uvs_all[used_idx]
    compact_indices = inverse.astype(np.uint32)

    # Compute front and back normals separately so sharp rim transitions look crisp,
    # then merge into compact_normals.
    compact_normals = _compute_vertex_normals(compact_verts, compact_indices)

    # Encode PNG texture as data URL.
    pil_tex = Image.fromarray(rgba)
    png_buf = io.BytesIO()
    pil_tex.save(png_buf, format="PNG")
    tex_b64 = base64.b64encode(png_buf.getvalue()).decode("ascii")
    texture_data_url = f"data:image/png;base64,{tex_b64}"

    # Export textured GLB via trimesh.
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=pil_tex,
        metallicFactor=0.05,
        roughnessFactor=0.32,
        alphaMode="BLEND",
    )
    visual = trimesh.visual.TextureVisuals(uv=compact_uvs, material=material)
    mesh = trimesh.Trimesh(
        vertices=compact_verts,
        faces=compact_indices.reshape(-1, 3),
        vertex_normals=compact_normals,
        visual=visual,
        process=False,
    )
    glb_bytes = trimesh.exchange.gltf.export_glb(mesh)

    fh, fw = frame_shape
    bx, by, bw, bh = bbox_px
    bbox_norm = (
        bx / max(float(fw), 1.0),
        by / max(float(fh), 1.0),
        bw / max(float(fw), 1.0),
        bh / max(float(fh), 1.0),
    )
    crop_mask = (rgba[:, :, 3] > 110).astype(np.uint8) * 255

    return StickerAsset(
        rgba=rgba,
        bbox_norm=bbox_norm,
        template_bgr=template_bgr.copy(),
        template_mask=crop_mask,
        vertices=compact_verts,
        normals=compact_normals,
        uvs=compact_uvs,
        indices=compact_indices,
        texture_data_url=texture_data_url,
        glb_bytes=glb_bytes,
    )


def create_sticker_asset(
    frame_bgr: np.ndarray,
    roi_norm: Optional[Tuple[float, float, float, float]] = None,
    exclude_box_norm: Optional[Tuple[float, float, float, float]] = None,
) -> StickerAsset:
    """Segment a sticker from frame_bgr and generate its 3D puffy mesh asset."""
    rgba, bbox_px = segment_sticker(
        frame_bgr,
        roi_norm=roi_norm,
        exclude_box_norm=exclude_box_norm,
    )
    x, y, w, h = bbox_px
    template_bgr = frame_bgr[y : y + h, x : x + w]
    return build_puffy_sticker_mesh(
        rgba=rgba,
        bbox_px=bbox_px,
        frame_shape=frame_bgr.shape[:2],
        template_bgr=template_bgr,
    )

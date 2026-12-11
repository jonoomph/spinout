"""Pictures of meshes without a graphics card, for review pages and tests.

    render(model.triangles, size=(320, 240), yaw=35.0, pitch=15.0)

draws ``(n, 10)`` triangles from a little above and to one side, flat shaded,
and returns a PIL image.  It is slow (a few thousand triangles a second) and
only meant for looking at assets.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image

SKY = (143, 166, 189)
LIGHT = np.array([-0.35, 0.80, 0.50])


def view_matrix(yaw: float, pitch: float) -> np.ndarray:
    """World to view: x to the right of the picture, y up, z towards the viewer."""
    y, p = math.radians(yaw), math.radians(pitch)
    turn = np.array([[math.cos(y), 0.0, -math.sin(y)], [0.0, 1.0, 0.0], [math.sin(y), 0.0, math.cos(y)]])
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]])
    # The model's forward (z) points out of the picture at yaw 0; x is flipped to keep it right-handed.
    return tilt @ turn @ np.diag([-1.0, 1.0, 1.0])


def bounds_of(triangles: np.ndarray, yaw: float, pitch: float) -> Tuple[float, float, float, float]:
    """The view-space box ``(x0, x1, y0, y1)`` that holds the triangles."""
    points = triangles[:, :3].astype(float) @ view_matrix(yaw, pitch).T
    return (float(points[:, 0].min()), float(points[:, 0].max()), float(points[:, 1].min()), float(points[:, 1].max()))


def render(
    triangles: np.ndarray,
    size: Tuple[int, int] = (320, 240),
    yaw: float = 35.0,
    pitch: float = 15.0,
    background: Sequence[int] = SKY,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    supersample: int = 2,
    margin: float = 0.06,
) -> Image.Image:
    """Draw the triangles; ``bounds`` (from :func:`bounds_of`) fixes the framing across pictures."""
    width, height = size[0] * supersample, size[1] * supersample
    view = view_matrix(yaw, pitch)
    tris = np.asarray(triangles, dtype=float)
    points = (tris[:, :3] @ view.T).reshape(-1, 3, 3)
    normals = (tris[:, 3:6] @ view.T).reshape(-1, 3, 3)[:, 0]
    colours = tris[:, 6:9].reshape(-1, 3, 3)[:, 0]

    x0, x1, y0, y1 = bounds or bounds_of(tris, yaw, pitch)
    scale = (1.0 - 2.0 * margin) * min(width / max(x1 - x0, 1e-6), height / max(y1 - y0, 1e-6))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    px = (points[:, :, 0] - cx) * scale + 0.5 * width
    py = 0.5 * height - (points[:, :, 1] - cy) * scale
    pz = points[:, :, 2]

    light = view @ (LIGHT / np.linalg.norm(LIGHT))
    shade = 0.50 + 0.60 * np.clip(normals @ light, 0.0, 1.0)
    rgb = np.clip(colours * shade[:, None], 0.0, 1.0) * 255.0

    frame = np.empty((height, width, 3), dtype=np.float32)
    frame[:] = np.asarray(background, dtype=np.float32)
    depth = np.full((height, width), -np.inf, dtype=np.float32)

    for i in np.nonzero(normals[:, 2] > 1e-6)[0]:
        ax, bx, cx_ = px[i]
        ay, by, cy_ = py[i]
        lo_x, hi_x = max(int(math.floor(min(ax, bx, cx_))), 0), min(int(math.ceil(max(ax, bx, cx_))), width - 1)
        lo_y, hi_y = max(int(math.floor(min(ay, by, cy_))), 0), min(int(math.ceil(max(ay, by, cy_))), height - 1)
        if lo_x > hi_x or lo_y > hi_y:
            continue
        area = (bx - ax) * (cy_ - ay) - (cx_ - ax) * (by - ay)
        if abs(area) < 1e-9:
            continue
        xs = np.arange(lo_x, hi_x + 1) + 0.5
        ys = (np.arange(lo_y, hi_y + 1) + 0.5)[:, None]
        w_b = ((xs - ax) * (cy_ - ay) - (cx_ - ax) * (ys - ay)) / area
        w_c = ((bx - ax) * (ys - ay) - (xs - ax) * (by - ay)) / area
        w_a = 1.0 - w_b - w_c
        z = w_a * pz[i, 0] + w_b * pz[i, 1] + w_c * pz[i, 2]
        block = depth[lo_y:hi_y + 1, lo_x:hi_x + 1]
        hit = (w_a >= -1e-4) & (w_b >= -1e-4) & (w_c >= -1e-4) & (z > block)
        if hit.any():
            block[hit] = z[hit]
            frame[lo_y:hi_y + 1, lo_x:hi_x + 1][hit] = rgb[i]

    image = Image.fromarray(frame.astype(np.uint8))
    if supersample > 1:
        image = image.resize(size, Image.LANCZOS)
    return image


def ground(x0: float, x1: float, z0: float, z1: float, colour=(0.36, 0.37, 0.38)) -> np.ndarray:
    """A flat patch of ground to stand things on, as ``(6, 10)`` triangles."""
    corners = [(x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1)]
    rows = [(*corners[i], 0.0, 1.0, 0.0, *colour, 1.0) for i in (0, 1, 2, 0, 2, 3)]
    return np.asarray(rows, dtype="f4")


__all__ = ["bounds_of", "ground", "render", "view_matrix"]

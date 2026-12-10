"""Road alignment: a smooth centreline and a designed vertical profile.

The road plan is a polyline.  Driving on it directly makes every vertex a
small corner, so the centreline is rebuilt here as a curve with a continuous
heading, and the road's elevation is designed like a real one: it follows the
ground, but within a grade limit and with rounded crests and dips.
"""

from __future__ import annotations

import zlib
from typing import Optional, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import plan as cfg


def path_rng(path: Sequence, salt: int) -> np.random.Generator:
    """Random generator tied to the road's shape.

    The same road always gets the same stream, and drawing from it does not
    disturb the environment's own generator.
    """

    data = np.ascontiguousarray(np.asarray(path, dtype=np.float64)).tobytes()
    return np.random.default_rng([zlib.crc32(data), int(salt)])


def road_class_for_lanes(lanes: int) -> str:
    for name, max_lanes, _, _ in cfg.ROAD_CLASSES:
        if lanes <= max_lanes:
            return name
    return cfg.ROAD_CLASSES[-1][0]


def smooth_centerline(path_np: Sequence[np.ndarray], along_step: float):
    """Sample the plan polyline as a curve with a continuous heading.

    Returns ``(centers, directions, stations)``.  The curve passes through
    every plan point (a Catmull-Rom spline), so it stays within millimetres of
    the polyline the planner follows, and ``stations`` match the polyline's
    own chord length.
    """

    pts = [np.asarray(path_np[0], dtype=float)] if len(path_np) else []
    for p in path_np[1:]:
        p = np.asarray(p, dtype=float)
        if np.linalg.norm(p - pts[-1]) > 1e-6:
            pts.append(p)
    if len(pts) < 2:
        centers = np.array(pts, dtype=float).reshape(-1, 2)
        dirs = np.tile(np.array([0.0, 1.0]), (len(pts), 1))
        return centers, dirs, np.zeros(len(pts), dtype=float)

    P = np.array(pts, dtype=float)
    chord = np.linalg.norm(np.diff(P, axis=0), axis=1)
    u = np.concatenate(([0.0], np.cumsum(chord)))

    # Tangent at each plan point from its two neighbours (one-sided at ends).
    M = np.empty_like(P)
    M[1:-1] = (P[2:] - P[:-2]) / (u[2:] - u[:-2])[:, None]
    M[0] = (P[1] - P[0]) / chord[0]
    M[-1] = (P[-1] - P[-2]) / chord[-1]

    total = float(u[-1])
    count = max(2, int(np.ceil(total / max(along_step, 1e-3))) + 1)
    s = np.linspace(0.0, total, count)
    seg = np.clip(np.searchsorted(u, s, side="right") - 1, 0, len(P) - 2)
    h = chord[seg]
    t = ((s - u[seg]) / h)[:, None]
    hcol = h[:, None]
    p0, p1, m0, m1 = P[seg], P[seg + 1], M[seg] * hcol, M[seg + 1] * hcol
    t2, t3 = t * t, t * t * t
    centers = (
        (2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0
        + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1
    )
    deriv = (
        (6 * t2 - 6 * t) * p0 + (3 * t2 - 4 * t + 1) * m0
        + (-6 * t2 + 6 * t) * p1 + (3 * t2 - 2 * t) * m1
    ) / hcol
    norm = np.linalg.norm(deriv, axis=1)
    fallback = (p1 - p0) / hcol
    dirs = np.where(norm[:, None] > 1e-9, deriv / np.maximum(norm, 1e-9)[:, None], fallback)
    return centers, dirs, s


def _limit_grade(heights: np.ndarray, s: np.ndarray, max_grade: np.ndarray) -> np.ndarray:
    """Closest profile to ``heights`` that never exceeds ``max_grade``.

    Averages the lowest profile that stays above the ground with the highest
    one that stays below it, so cuts and fills are balanced.
    """

    n = len(heights)
    if n < 2:
        return heights.copy()
    rise = (0.5 * (max_grade[1:] + max_grade[:-1]) * np.diff(s)).tolist()
    ground = heights.tolist()
    upper = list(ground)
    lower = list(ground)
    for i in range(1, n):
        step = rise[i - 1]
        if upper[i - 1] - step > upper[i]:
            upper[i] = upper[i - 1] - step
        if lower[i - 1] + step < lower[i]:
            lower[i] = lower[i - 1] + step
    for i in range(n - 2, -1, -1):
        step = rise[i]
        if upper[i + 1] - step > upper[i]:
            upper[i] = upper[i + 1] - step
        if lower[i + 1] + step < lower[i]:
            lower[i] = lower[i + 1] + step
    return 0.5 * (np.array(upper) + np.array(lower))


def design_profile(
    ground: np.ndarray,
    s: np.ndarray,
    lanes: int,
    rng: Optional[np.random.Generator] = None,
    max_grade: Optional[float] = None,
    steep_sections: Optional[Sequence[dict]] = None,
) -> dict:
    """Design the centreline elevation over the natural ``ground``.

    Each road class has a normal grade limit and a rounding length for crests
    and dips.  Now and then a road also gets a steep section, placed where the
    natural ground is steepest, so the occasional big hill survives.

    Returns ``{"profile", "max_grade", "steep_sections", "smooth"}``.
    """

    ground = np.asarray(ground, dtype=float)
    s = np.asarray(s, dtype=float)
    spec = cfg.VERTICAL_ALIGNMENT[road_class_for_lanes(lanes)]
    base_grade = float(spec["max_grade"] if max_grade is None else max_grade)
    smooth = float(spec["smooth"])
    if len(ground) < 3:
        return {"profile": ground.copy(), "max_grade": base_grade, "steep_sections": [], "smooth": smooth}

    step = max(float(np.mean(np.diff(s))), 1e-3)
    sigma = smooth / step
    eased = gaussian_filter1d(ground, sigma=sigma, mode="nearest")

    if steep_sections is None:
        steep_sections = []
        if rng is not None and float(rng.random()) < float(spec["steep_chance"]):
            natural = np.abs(np.gradient(eased, s))
            length = float(rng.uniform(*cfg.STEEP_SECTION_LENGTH))
            center = float(s[int(np.argmax(natural))])
            grade = float(rng.uniform(*spec["steep_grade"]))
            steep_sections.append(
                {"start_s": center - 0.5 * length, "end_s": center + 0.5 * length, "max_grade": grade}
            )

    limit = np.full(len(s), base_grade, dtype=float)
    ramp = cfg.STEEP_SECTION_RAMP
    for section in steep_sections:
        start, end = float(section["start_s"]), float(section["end_s"])
        inside = np.clip(np.minimum(s - start, end - s) / ramp + 1.0, 0.0, 1.0)
        inside = inside * inside * (3.0 - 2.0 * inside)
        limit = np.maximum(limit, base_grade + inside * (float(section["max_grade"]) - base_grade))

    profile = _limit_grade(eased, s, limit)
    profile = gaussian_filter1d(profile, sigma=sigma, mode="nearest")
    return {
        "profile": profile,
        "max_grade": base_grade,
        "steep_sections": list(steep_sections),
        "smooth": smooth,
    }

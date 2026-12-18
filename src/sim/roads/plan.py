"""Generate realistic road geometry over a heightmap terrain.

Key additions in this revision
------------------------------
- **Bottom→Top routing**: the road starts near the *bottom edge* and snakes
  generally upward, exiting near the top.
- **Piecewise road grammar**: straight, arc (C), S-curve, and hard 90° turns
  chosen under lane-aware curvature limits (wider roads curve less).
- **Physics ditch**: ditches are cut into the heightmap (not only visual).
  The downhill side digs deeper; the uphill side is shallower. Profile is
  smooth and clamps to only *lower* the terrain.
- **Car placement helper**: see note at bottom for orienting the car to the
  first segment direction (yaw quaternion snippet for `game.py`).

The rest of the module still:
- stamps the road deck into the heightmap (collisions work),
- emits a dense gray deck plus multiple green skirt rings that blend back to
  terrain, and
- keeps all tunables at the top.

Improvements in this version:
- Increased deviation scales and allowed more backtracking for snakier paths on narrower roads.
- Made road height lane-dependent: higher for more lanes to keep edges above terrain.
- Reduced resampling step for fewer dense points while maintaining smoothness.
- Added sinuosity and terrain height range to the road plan printout.
- Fixed mini-map downsampling and added pure NumPy implementation.
"""

from __future__ import annotations

import math
from typing import List, Tuple, Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

# Allow running this file directly without installing the package
import os
import sys
if __package__ is None:  # e.g. `python src/sim/roads/plan.py`
    sys.path.append(
        os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
        )
    )
    from src.sim.physics import Quaternion  # type: ignore
else:
    from ..physics import Quaternion

# ---------------- Tunables / randomness (all in one place) -----------------
# Lanes & shoulders
LANE_WIDTH_MIN = 2.8  # m
LANE_WIDTH_MAX = 3.6
LANE_COUNT_MIN = 1
LANE_COUNT_MAX = 6
SHOULDER_MIN = 0.0    # m per side
SHOULDER_MAX = 1.8

# Cross slope (runoff camber)
CROSS_PITCH_MIN_DEG = 1.0
CROSS_PITCH_MAX_DEG = 4.0

# Embankment/ditch blending width beyond shoulder
DITCH_WIDTH_MIN = 1.5  # m
DITCH_WIDTH_MAX = 4.0
DITCH_DEPTH_MIN = 0.25  # m (extra cut below original terrain)
DITCH_DEPTH_MAX = 1.25

# How far the deck edge sits above the ground beside it, by road class (m).
# Every road keeps its cross slope for runoff; only the embankment differs.
ROAD_CLASSES = (
    # name, lanes up to, embankment min, embankment max
    ("rural", 2, 0.0, 0.15),      # slow country road, level with the ground
    ("arterial", 4, 0.15, 0.5),
    ("highway", 6, 0.5, 1.2),
)
RAISED_ROAD_CHANCE = 0.08        # occasional causeway-style raised road
RAISED_ROAD_HEIGHT = (1.5, 3.0)  # m

# Terrain grading (cut and fill) around the road
GRADE_MAX_SLOPE = 0.33   # steepest cut/fill slope back to natural ground (1:3)
GRADE_BLEND_MIN = 10.0   # m, shortest transition back to natural ground
GRADE_BLEND_MAX = 45.0   # m, longest transition
GRADE_MIN_BED = 0.02     # m the graded ground stays below the lowest deck edge

# Vertical alignment by road class: the normal grade limit, how far crests and
# dips are rounded (m), and how often a road keeps one steep natural hill.
VERTICAL_ALIGNMENT = {
    "rural": {"max_grade": 0.10, "smooth": 14.0, "steep_chance": 0.35, "steep_grade": (0.14, 0.24)},
    "arterial": {"max_grade": 0.07, "smooth": 20.0, "steep_chance": 0.20, "steep_grade": (0.10, 0.16)},
    "highway": {"max_grade": 0.05, "smooth": 28.0, "steep_chance": 0.08, "steep_grade": (0.07, 0.10)},
}
STEEP_SECTION_LENGTH = (90.0, 260.0)  # m
STEEP_SECTION_RAMP = 40.0             # m over which the grade limit eases in and out

# Cross-section shaping for floating roads
CURB_HEIGHT = 0.18  # m drop from deck into the shoulder
SHOULDER_SIGMA_K = 6.0  # logistic steepness for curb drop
DITCH_SIGMA_MIN = 3.0  # min steepness for shallow ditches
DITCH_SIGMA_MAX = 7.0  # max steepness for deep ditches
SKIRT_MAX_GRADE = 0.33  # max vertical drop per meter when extending skirt (1:3)
SKIRT_EXTRA_MAX = 12.0  # max additional skirt length per side (m)
SKIRT_SAMPLE_SPACING = 1.0  # spacing used when generating ring offsets (m)
SKIRT_EPS = 0.005  # keep skirt slightly above terrain while staying below the deck

# Centerline generation (bottom → top bias)
RESAMPLE_STEP = 5.0          # dense resampling step for stamping (increased for fewer points)
MAX_CTRL_POINTS = 25         # max number of control points (fewer for more lanes)
MIN_CTRL_POINTS = 4
CTRL_DEVIATION_SCALE_X = 0.5 # deviation factor for x, smaller for more lanes
CTRL_DEVIATION_SCALE_Z = 0.3 # deviation factor for z, smaller for more lanes
SELF_HIT_MARGIN_FACTOR = 1.5 # margin as factor of full road width
BOTTOM_MARGIN = 0.0         # start z at bottom
SIDE_MARGIN = 0.10           # keep x inside 10% margins
TOP_EXIT_MARGIN = 0.0       # stop once z > 95% of map size
GEN_MAX_TRIES = 50           # max tries to generate non-overlapping path
MAX_CTRL_FACTOR = 3          # max control points = target * factor
BACKTRACK_FACTOR = 0.3       # max backtrack as fraction of z_advance

# Curvature is lane-width aware. Use min radius per lane count.
# (crude but effective for shaping)
MIN_RADIUS_BY_LANES = {  # meters
    1: 15.0,
    2: 25.0,
    3: 45.0,
    4: 80.0,
    5: 120.0,
    6: 160.0,
}
MIN_RADIUS_SCALE_WITH_LANEWIDTH = 3.2  # scale vs 3.2 m nominal lane
MIN_DEV_SCALE = 0.05  # minimum deviation scale for large roads

# Sampling density around the road for stamping & rendering
ALONG_STEP_FACTOR = 0.1   # step = cell_size * factor (>= 0.35 m)
ACROSS_STEP = 0.5          # meters between cross samples for stamping
SKIRT_RINGS = 7            # number of green rings to blend back to terrain

# Surface irregularities (pick a personality once per road)
NOISE_FREQ_MIN = 0.01
NOISE_FREQ_MAX = 0.03
BUMP_MAX = 0.05  # m
HOLE_MAX = 0.05  # m depth (negative)

# Potholes and bumps are placed as individual features on a smooth road.
# ``bump_amp`` and ``hole_amp`` (0..BUMP_MAX / 0..HOLE_MAX) set how worn a road
# is; the counts below are per kilometre for a fully worn road of each class.
FEATURE_DENSITY = {
    # class: (potholes, bumps, cross-road ridges and dips)
    "rural": (26.0, 12.0, 3.0),
    "arterial": (12.0, 6.0, 2.0),
    "highway": (5.0, 3.0, 1.5),
}
FEATURE_ROAD_TYPE_SCALE = {"asphalt": 1.0, "concrete": 0.6, "gravel": 1.8, "dirt_trail": 1.6, "gravel_trail": 1.4}
FEATURE_WEAR_MIN = 0.12        # roads less worn than this are left clean
FEATURE_CLEAR_START = 40.0     # m of clean road where the car starts
POTHOLE_CLUSTER_CHANCE = 0.3
# What each pothole drawn is, and how often (see ``generate_surface_features``).  About half are
# the minor kind a driver hardly notices: a shallow dip, a hole smaller than a tyre's footprint
# (rolled over with barely a jolt), a patch sealed over an old one.  Then the ordinary ragged
# hole a wheel is steered a little to miss, inside the lane; the odd big one, sharp-edged; a
# square cut sawn out of the pavement (utility work); and, very rarely, a crater most of a lane
# wide, that a car goes round through the next lane.
POTHOLE_KINDS = (("dip", 0.20), ("pit", 0.15), ("patch", 0.15), ("hole", 0.355), ("big", 0.12),
                 ("cut", 0.03), ("crater", 0.005))
# (The driver goes round a hole too wide to straddle or too deep to roll over as round anything
# standing in the road, out over the middle if it must: ``hazards.Gains.huge_width``.  Only the
# crater, and the odd long cut turned across, are that.)
# On a trail, only these.
TRAIL_HOLE_KINDS = ("dip", "pit", "hole", "big")
TRAIL_HOLE_KINDS_ON = ("dirt_trail", "gravel_trail")
# Some of the big ones are marked with a cone or a few, by somebody, until they are mended.
CONED = {"big": 0.05, "cut": 0.2, "crater": 0.5}
CONE_COUNT = {"big": (1, 2), "cut": (1, 3), "crater": (2, 3)}
# Manhole covers in the lanes, per km by class of road (none on a highway, a ramp or a trail):
# an iron disc, flush or sunk a centimetre or two, now and then in a ring of broken asphalt.
MANHOLES_KM = {"street": 6.0, "arterial": 3.0, "rural": 0.6}
MANHOLE_SIZE = (0.6, 0.8)      # m across
BUMP_LENGTH = (1.0, 4.0)       # m along the road
BUMP_WIDTH = (0.8, 2.5)        # m across
BUMP_HEIGHT = (0.015, 0.05)    # m
RIDGE_LENGTH = (0.5, 1.4)      # m along the road, spanning every lane
RIDGE_HEIGHT = (0.015, 0.04)   # m, raised or sunken
RELIEF_CELL_MIN = 0.05         # m, finest mesh spacing inside a pothole
RELIEF_CELL_MAX = 0.18         # m, spacing over gentle bumps
POTHOLE_FLOOR_TINT = (0.40, 0.36, 0.31)  # road colour multiplier inside a hole
POTHOLE_TINT_DEPTH = 0.012     # m below the road at which the tint is complete
BUMP_PATCH_SHADE = 0.12        # how much darker a raised patch is at its crest
RELIEF_LIT_SLOPE = (0.15, 0.45)  # slope where a feature starts to be lit as a slope, and fully is
FEATURE_BIN = 4.0              # m, station bucket used to find nearby features
TYRE_ENVELOPE_REACH = 0.25     # m ahead/behind the axle a tyre can bridge

# Spline smoothing for resampling (in dense points units)
PATH_SMOOTH_SIGMA_MIN = 1.0
PATH_SMOOTH_SIGMA_MAX = 20.0  # higher for more lanes

# Longitudinal smoothing for road base height
LONG_SMOOTH_SIGMA_MIN = 100.0
LONG_SMOOTH_SIGMA_MAX = 300.0  # higher for smoother longitudinal (in dense points units)

# Collision profile smoothing along the road centreline (in meters)
ROAD_PROFILE_SMOOTH_MIN = 4.0
ROAD_PROFILE_SMOOTH_MAX = 12.0

# Heightmap upsampling for higher resolution near roads
UPSAMPLE_FACTOR = 4  # Increase resolution by this factor for better detail

# Car placement
CAR_HEIGHT_ABOVE_ROAD = 1.2  # meters

# Lane markings
LINE_WIDTH = 0.15  # m
DASH_LENGTH = 3.0  # m
GAP_LENGTH = 9.0   # m
ROAD_EPS = 0.015    # small offset to prevent z-fighting and ensure mesh above terrain
LINE_EPS = 0.03     # extra lift for lane markings to avoid z-fighting
DRIVE_LINE_WIDTH = 0.35  # m width of green driveline guide
DRIVE_LINE_HEIGHT = 0.07   # m above road surface for driveline helper
DRIVE_LINE_STEP = 1.0  # m spacing of driveline samples for rendering

# Colors
ROAD_COL = [0.55, 0.55, 0.55, 1.0]
SKIRT_COL = [34 / 255, 139 / 255, 34 / 255, 1.0]
YELLOW_COL = [1.0, 1.0, 0.0, 1.0]
WHITE_COL = [1.0, 1.0, 1.0, 1.0]

# Speed limit choices in miles per hour for US style roads
# Use 5 mph increments from 25 up to 80
SPEED_LIMIT_CHOICES = list(range(25, 85, 5))

# Minimum distance the driveline stays in a lane before considering a change (m)
LANE_CHANGE_MIN_DIST = 100.0

# Sigmoid steepness for lane changes
LANE_CHANGE_SIGMOID_K = 1.5

# ---------------------------------------------------------------------------
# Utilities

_vec2 = np.ndarray


def _seg_intersect(a1: _vec2, a2: _vec2, b1: _vec2, b2: _vec2) -> bool:
    def orient(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    o1 = orient(a1, a2, b1)
    o2 = orient(a1, a2, b2)
    o3 = orient(b1, b2, a1)
    o4 = orient(b1, b2, a2)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _too_close(p: _vec2, a: _vec2, b: _vec2, margin: float) -> bool:
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0)
    closest = a + t * ab
    return float(np.linalg.norm(p - closest)) < margin


def _estimate_min_radius(path: List[_vec2], min_rad_required: float) -> bool:
    if len(path) < 3:
        return True
    xs = np.array([p[0] for p in path])
    zs = np.array([p[1] for p in path])
    dx = np.diff(xs)
    dz = np.diff(zs)
    ddx = np.diff(dx)
    ddz = np.diff(dz)
    kappa = np.abs(dx[:-1] * ddz - dz[:-1] * ddx) / (dx[:-1]**2 + dz[:-1]**2)**1.5 + 1e-6
    max_kappa = np.max(kappa)
    min_rad = 1 / max_kappa if max_kappa > 0 else np.inf
    return min_rad >= min_rad_required


def _max_tail_heading_change(xs, ys, check_meters=300.0):
    """Return max heading change (deg) in the last `check_meters` section of the spline."""
    pts = np.column_stack([xs, ys])
    y_span = ys[-1] - check_meters
    indices = np.where(ys >= y_span)[0]
    if len(indices) < 3:
        indices = np.arange(len(xs))
    pts = pts[indices]
    v = np.diff(pts, axis=0)
    headings = np.arctan2(v[:,1], v[:,0])
    heading_diff = np.diff(headings)
    heading_diff = (heading_diff + np.pi) % (2 * np.pi) - np.pi
    return np.max(np.abs(np.rad2deg(heading_diff))) if len(heading_diff) > 0 else 0.0

def _generate_bottom_to_top(
    terrain,
    rng: np.random.Generator,
    lanes: int,
    lane_width: float,
    shoulder: float,
    max_spline_turn_deg=45.0,
    check_meters=300.0,
):
    width = terrain.width
    height = terrain.height

    # Account for full road width (lanes + shoulder) when staying in bounds
    half_road = 0.5 * lane_width * lanes
    half_plus_sh = half_road + shoulder

    # Keep some margin from map edges while respecting the road width
    side_margin = SIDE_MARGIN * width
    min_map_x = max(side_margin, half_plus_sh)
    max_map_x = min(width - side_margin, width - half_plus_sh)

    # Initial position constrained by bounds
    start_min = max(min_map_x, 0.15 * width)
    start_max = min(max_map_x, 0.85 * width)
    x = rng.uniform(start_min, start_max)
    y = 0.0

    step = 100.0

    # Lane-dependent max angle: curvier for fewer lanes, straighter for more
    LANES_MIN = 1
    LANES_MAX = 6
    ANGLE_MIN_DEG = 20.0   # for 6 lanes
    ANGLE_MAX_DEG = 80.0   # for 1 lane

    lanes_clamped = np.clip(lanes, LANES_MIN, LANES_MAX)
    start_angle_deg = np.interp(lanes_clamped, [LANES_MIN, LANES_MAX], [ANGLE_MAX_DEG, ANGLE_MIN_DEG])
    max_angle = np.deg2rad(start_angle_deg)
    print(f"[debug] Using max angle {start_angle_deg:.1f}° for {lanes} lanes")

    min_angle = 0.0
    angle_step = np.deg2rad(10)

    points = [np.array([x, y])]
    print(f"[debug] Start point: ({x:.2f}, {y:.2f})")

    while y < height:
        found_point = False
        try_angles = np.arange(max_angle, min_angle - angle_step, -angle_step)
        for angle_offset in try_angles:
            if angle_offset > 0:
                angle = np.pi / 2 + rng.uniform(-angle_offset, angle_offset)
            else:
                angle = np.pi / 2  # perfectly straight up

            # Always accept 0-degree (vertical) as a fail-safe, skip all checks
            if angle_offset <= 0.0 or np.isclose(angle_offset, 0.0):
                dx = 0
                dy = step
                x_new = np.clip(x, min_map_x, max_map_x)
                y_new = y + dy
                if y_new >= height:
                    y_new = height
                points.append(np.array([x_new, y_new]))
                print(f"[debug] Forcibly added straight control point: ({x_new:.2f}, {y_new:.2f})")
                x, y = x_new, y_new
                found_point = True
                break

            # Usual candidate checks
            dx = step * np.cos(angle)
            dy = step * np.sin(angle)
            x_new = np.clip(x + dx, min_map_x, max_map_x)
            y_new = y + dy
            if y_new >= height:
                y_new = height
                x_new = np.clip(x_new + rng.uniform(-30, 30), min_map_x, max_map_x)

            # Try this point
            test_points = points + [np.array([x_new, y_new])]
            xs = [pt[0] for pt in test_points]
            ys = [pt[1] for pt in test_points]
            try:
                cs = CubicSpline(ys, xs, bc_type="natural")
                y_test = np.linspace(max(0, ys[-1] - check_meters), ys[-1], 10)
                x_test = cs(y_test)
                if np.any(x_test - half_plus_sh < 0) or np.any(x_test + half_plus_sh > width):
                    continue  # out of bounds when accounting for road width

                heading_change = _max_tail_heading_change(x_test, y_test, check_meters)
                if heading_change > max_spline_turn_deg:
                    print(f"[debug] REJECT angle {np.rad2deg(angle_offset):.1f}°: tail heading change {heading_change:.1f}°")
                    continue  # too sharp
            except Exception:
                continue  # Spline fitting failed

            # Accept point
            points.append(np.array([x_new, y_new]))
            print(f"[debug] Control point: ({x_new:.2f}, {y_new:.2f}), angle={np.rad2deg(angle_offset):.1f}°")
            x, y = x_new, y_new
            found_point = True
            break

        if not found_point:
            print("[debug] Could not find a valid control point, ending early")
            break

    # Final spline fit
    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    cs = CubicSpline(ys, xs, bc_type="natural")
    n_samples = max(2, int(height // 2))
    y_samples = np.linspace(0, ys[-1], n_samples)
    x_samples = cs(y_samples)

    sigma = np.interp(lanes, [1, 4], [2.0, 0.5])
    if sigma > 1.0:
        x_samples = gaussian_filter1d(x_samples, sigma)

    print(f"[debug] Sampled {len(x_samples)} spline points.")
    for i in range(0, len(x_samples), max(1, len(x_samples)//10)):
        print(f"[debug] Spline pt: ({x_samples[i]:.2f}, {y_samples[i]:.2f})")

    heading_change = _max_tail_heading_change(x_samples, y_samples, check_meters)
    print(f"[debug] FINAL max heading change (tail): {heading_change:.1f}°")
    path = [np.array([float(xi), float(yi)]) for xi, yi in zip(x_samples, y_samples)]
    return path


def _compute_speed_limits(path: List[_vec2], terrain, road_friction: float) -> List[dict]:
    """Compute speed limits every 100 m based on curvature and terrain.

    In addition to horizontal curvature, the calculation now considers the
    road's vertical profile and cross‑slope (roll).  Steep crests/valleys or a
    heavily banked surface will therefore lower the suggested speed compared to
    a flat section of road.  This helps avoid unrealistic recommendations, such
    as high speeds over sharp hill peaks.
    """
    path_arr = np.array(path)
    xs = path_arr[:, 0]
    zs = path_arr[:, 1]
    dx = np.diff(xs)
    dz = np.diff(zs)
    ds = np.sqrt(dx ** 2 + dz ** 2)
    s = np.concatenate(([0.0], np.cumsum(ds)))
    heights = np.array([terrain.get_height(x, z) for x, z in path_arr])

    segments = []
    total_len = s[-1]
    g = 9.81
    prev_speed = None
    for start in np.arange(0.0, total_len, 100.0):
        end = min(start + 100.0, total_len)
        idx0 = int(np.searchsorted(s, start, side="left"))
        idx1 = int(np.searchsorted(s, end, side="left"))
        idx1 = min(max(idx1, idx0 + 2), len(path_arr) - 1)

        dx_seg = np.diff(xs[idx0:idx1 + 1])
        dz_seg = np.diff(zs[idx0:idx1 + 1])
        ddx = np.diff(dx_seg)
        ddz = np.diff(dz_seg)
        if len(ddx) > 0:
            kappa = (
                np.abs(dx_seg[:-1] * ddz - dz_seg[:-1] * ddx)
                / ((dx_seg[:-1] ** 2 + dz_seg[:-1] ** 2) ** 1.5 + 1e-9)
            )
            max_kappa = float(np.max(kappa)) if kappa.size else 0.0
        else:
            max_kappa = 0.0
        min_radius = math.inf if max_kappa <= 1e-6 else 1.0 / max_kappa

        seg_heights = heights[idx0:idx1 + 1]
        seg_ds = ds[idx0:idx1]

        # Grade (incline/decline)
        grades = np.diff(seg_heights) / (seg_ds + 1e-6)
        max_grade = float(np.max(np.abs(grades))) if grades.size else 0.0

        # Vertical curvature – change in grade along the segment
        if len(grades) > 1:
            angles = np.arctan(grades)
            dtheta = np.diff(angles)
            ds_mid = (seg_ds[1:] + seg_ds[:-1]) / 2.0
            kappa_v = np.abs(dtheta) / (ds_mid + 1e-6)
            max_kappa_v = float(np.max(kappa_v)) if kappa_v.size else 0.0
        else:
            max_kappa_v = 0.0
        min_radius_v = math.inf if max_kappa_v <= 1e-6 else 1.0 / max_kappa_v

        # Cross slope (roll) sampled from terrain normals
        rolls: List[float] = []
        for j in range(idx0, idx1):
            dir_vec = np.array([dx[j], 0.0, dz[j]])
            norm_dir = np.linalg.norm(dir_vec)
            if norm_dir <= 1e-6:
                continue
            t_unit = dir_vec / norm_dir
            left = np.array([-t_unit[2], 0.0, t_unit[0]])
            n = terrain.get_normal(xs[j], zs[j])
            roll = math.asin(np.clip(np.dot(n, left), -1.0, 1.0))
            rolls.append(abs(roll))
        max_roll = max(rolls) if rolls else 0.0

        # Base speed from horizontal and vertical curvature
        v_mps_h = (
            math.sqrt(max(road_friction, 0.1) * g * min_radius)
            if math.isfinite(min_radius)
            else 40.0
        )
        v_mps_v = (
            math.sqrt(g * min_radius_v)
            if math.isfinite(min_radius_v)
            else 40.0
        )
        v_mps = min(v_mps_h, v_mps_v)
        v_mph = v_mps * 2.23694

        # Adjust for steep grades
        if max_grade > 0.06:
            v_mph *= 0.7
        elif max_grade > 0.04:
            v_mph *= 0.85

        # Adjust for cross‑slope/roll
        roll_deg = math.degrees(max_roll)
        if roll_deg > 12.0:
            v_mph *= 0.6
        elif roll_deg > 8.0:
            v_mph *= 0.8

        speed = SPEED_LIMIT_CHOICES[0]
        for lim in SPEED_LIMIT_CHOICES:
            if v_mph >= lim:
                speed = lim
        if prev_speed is not None and speed > prev_speed + 15:
            speed = min(speed, prev_speed + 15)
        prev_speed = speed

        # place sign slightly ahead of the segment start so the first is visible
        # to the car when spawning at the bottom of the road
        sign_idx = min(idx0 + 1, len(path_arr) - 1)
        segments.append({
            "start_idx": idx0,
            "end_idx": idx1,
            "start_s": float(start),
            "end_s": float(end),
            "speed_mph": int(speed),
            "sign_idx": sign_idx,
        })

    return segments


def _lane_center_offset(lane: int, lanes: int, lane_width: float) -> float:
    """Return offset from center for a lane index (0 = leftmost).

    Positive offsets point to the left of travel; negative offsets are to the
    right. This matches the left-handed normal used when sweeping road geometry
    so that the rightmost lane ends up on the correct side of the road."""
    half = lane_width * lanes / 2.0
    # Leftmost lane has the largest positive offset; rightmost is most negative
    return half - lane_width * 0.5 - lane * lane_width


def _speed_limit_at(dist: float, segments: List[dict]) -> float:
    for seg in segments:
        if seg["start_s"] <= dist < seg["end_s"]:
            return seg["speed_mph"]
    return segments[-1]["speed_mph"] if segments else SPEED_LIMIT_CHOICES[0]


def _smoothstep(x: float) -> float:
    """Cubic easing with zero slope at both ends."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _generate_drive_line(
    path: List[_vec2],
    segments: List[dict],
    lanes: int,
    lane_width: float,
    rng: np.random.Generator,
) -> List[Tuple[float, float]]:
    path_arr = np.array(path)
    xs = path_arr[:, 0]
    zs = path_arr[:, 1]
    dx = np.diff(xs)
    dz = np.diff(zs)
    ds = np.sqrt(dx ** 2 + dz ** 2)
    s = np.concatenate(([0.0], np.cumsum(ds)))

    x_spline = CubicSpline(s, xs)
    z_spline = CubicSpline(s, zs)
    dx_ds = x_spline.derivative()
    dz_ds = z_spline.derivative()

    total = s[-1]
    step = DRIVE_LINE_STEP
    s_vals = np.arange(0.0, total + step, step)

    start_lane = int(rng.integers(lanes // 2, lanes)) if lanes > 1 else 0
    current_lane = start_lane
    offset = _lane_center_offset(current_lane, lanes, lane_width)
    next_change = LANE_CHANGE_MIN_DIST
    change = None
    drive_line: List[Tuple[float, float]] = []

    for s_i in s_vals:
        if change:
            frac = (s_i - change["start_s"]) / change["dist"]
            t = _smoothstep(frac)
            offset = change["start_off"] + (change["target_off"] - change["start_off"]) * t
            if frac >= 1.0:
                current_lane = change["target_lane"]
                change = None
                next_change = s_i + LANE_CHANGE_MIN_DIST
        else:
            offset = _lane_center_offset(current_lane, lanes, lane_width)
            if s_i >= next_change and lanes >= 3:
                min_lane = lanes // 2
                adj = []
                if current_lane - 1 >= min_lane:
                    adj.append(current_lane - 1)
                if current_lane + 1 < lanes:
                    adj.append(current_lane + 1)
                choices = [current_lane] + adj
                new_lane = int(rng.choice(choices))
                next_change = s_i + LANE_CHANGE_MIN_DIST
                if new_lane != current_lane:
                    speed = _speed_limit_at(s_i, segments)
                    dist_change = float(np.interp(speed, [25, 80], [40.0, 120.0]))
                    change = {
                        "start_s": s_i,
                        "dist": dist_change,
                        "start_off": offset,
                        "target_off": _lane_center_offset(new_lane, lanes, lane_width),
                        "target_lane": new_lane,
                    }

        x = float(x_spline(s_i))
        z = float(z_spline(s_i))
        tdir = np.array([dx_ds(s_i), dz_ds(s_i)], dtype=float)
        n = np.linalg.norm(tdir)
        if n > 1e-6:
            tdir /= n
        else:
            tdir = np.array([0.0, 1.0])
        nrm = np.array([-tdir[1], tdir[0]])
        pos = np.array([x, z]) + nrm * offset
        drive_line.append((float(pos[0]), float(pos[1])))

    return drive_line


def generate_surface_features(
    path,
    lanes: int,
    lane_width: float,
    road_type: str,
    bump_amp: float,
    hole_amp: float,
    road_class: Optional[str] = None,
) -> List[dict]:
    """Place potholes, patches, manhole covers, bumps and cross-road ridges along the road.

    Each feature is a shape on the road surface: ``s`` (m along the road), ``offset`` (m left
    of the centreline), ``length`` and ``width`` (m, along and across it before it is turned
    by ``yaw``), ``height`` (m, negative for holes), ``edge`` (the share of the radius over
    which it blends into the road: small is a sheer wall, 1 a smooth swell), ``shape`` (2 an
    ellipse, more and more square-cornered above that), ``rough`` (how ragged its rim) and
    ``broken`` (whether the pavement is broken through, showing the base under it).  A
    ``shade`` colours it (a patch darker or lighter than the road, a cover's iron), and
    ``cones`` are where cones stand round it, ``(s, offset)``.  ``kind`` is ``pothole``
    (with ``sort``, its kind of ``POTHOLE_KINDS``), ``patch``, ``manhole``, ``bump`` or
    ``ridge``.  The layout depends only on the road, so the same seed always gives the same.
    """

    from .alignment import path_rng, road_class_for_lanes

    path_arr = np.asarray(path, dtype=float)
    if len(path_arr) < 2:
        return []
    total = float(np.sum(np.linalg.norm(np.diff(path_arr, axis=0), axis=1)))
    usable = total - 2.0 * FEATURE_CLEAR_START
    if usable <= 0.0:
        return []

    rng = path_rng(path_arr, 7001)
    look = path_rng(path_arr, 7003)          # what each is like: apart from where they lie
    holes_km, bumps_km, ridges_km = FEATURE_DENSITY[road_class_for_lanes(lanes)]
    type_scale = FEATURE_ROAD_TYPE_SCALE.get(road_type, 1.0)
    hole_wear = hole_amp / HOLE_MAX if HOLE_MAX > 0 else 0.0
    bump_wear = bump_amp / BUMP_MAX if BUMP_MAX > 0 else 0.0
    half_road = 0.5 * lane_width * lanes
    km = usable / 1000.0

    def count(per_km: float, wear: float) -> int:
        if wear < FEATURE_WEAR_MIN:
            return 0
        return int(rng.poisson(per_km * type_scale * wear * km))

    def station() -> float:
        return float(rng.uniform(FEATURE_CLEAR_START, total - FEATURE_CLEAR_START))

    def wheel_track_offset() -> float:
        # Wear concentrates where tyres run: either side of a lane centre.
        lane = int(rng.integers(0, lanes))
        lane_center = -half_road + (lane + 0.5) * lane_width
        side = -1.0 if rng.random() < 0.5 else 1.0
        return float(lane_center + side * 0.27 * lane_width + rng.normal(0.0, 0.2))

    features: List[dict] = []
    kinds = POTHOLE_KINDS
    if road_type in TRAIL_HOLE_KINDS_ON:
        # A trail one lane wide has no patches or saw cuts, and nowhere to go round a crater.
        kinds = tuple((k, w) for k, w in POTHOLE_KINDS if k in TRAIL_HOLE_KINDS)
    sorts, shares = zip(*kinds)
    shares = np.asarray(shares) / np.sum(shares)

    def add_pothole(s: float, offset: float, sort: Optional[str] = None) -> str:
        sort = sort or str(look.choice(sorts, p=shares))
        u = look.uniform
        yaw = float(u(-math.pi, math.pi))
        f = {"kind": "pothole", "sort": sort, "shape": 2.0, "rough": 0.0, "broken": True,
             "phase": float(u(0.0, 2.0 * math.pi))}
        if sort == "dip":                      # a shallow, smooth hollow: felt as a sway, if at all
            size = float(u(0.5, 1.6))
            # (Seen only as the dirt and damp that collect in it: a faint darker stain.)
            f.update(length=size * float(u(1.0, 1.8)), width=size, height=-float(u(0.008, 0.018)), edge=1.0,
                     broken=False, shape=float(u(2.0, 2.6)), shade=float(u(0.84, 0.93)))
        elif sort == "pit":                    # smaller than a tyre's footprint: it rolls over
            size = float(u(0.08, 0.22))
            f.update(length=size * float(u(1.0, 1.4)), width=size, height=-float(u(0.02, 0.04)),
                     edge=float(u(0.2, 0.35)), rough=float(u(0.2, 0.5)), shape=float(u(2.0, 3.0)))
        elif sort == "patch":                  # a square of new asphalt over an old hole
            f.update(kind="patch", length=float(u(0.5, 1.8)), width=float(u(0.4, 1.2)),
                     height=float(u(0.003, 0.008)), edge=float(u(0.08, 0.15)), broken=False,
                     shape=float(u(4.0, 10.0)), yaw=float(look.normal(0.0, 0.08)),
                     shade=float(u(0.68, 0.85)) if look.random() < 0.65 else float(u(1.1, 1.22)))
            yaw = f["yaw"]
        elif sort == "hole":                   # the ordinary ragged pothole
            size = float(u(0.25, 0.7))
            f.update(length=size * float(u(1.0, 1.5)), width=size,
                     height=-float(0.025 + 0.035 * np.clip(0.6 * (size - 0.25) / 0.45 + 0.4 * look.random(), 0.0, 1.0)),
                     edge=float(u(0.2, 0.4)), rough=float(u(0.15, 0.45)), shape=float(u(2.0, 3.5)))
        elif sort == "big":                    # wide, deep and sharp, drawn out along the wheel track
            size = float(u(0.6, 0.95))
            f.update(length=size * float(u(1.1, 1.6)), width=size, height=-float(u(0.05, 0.11)),
                     edge=float(u(0.08, 0.25)), rough=float(u(0.25, 0.55)), shape=float(u(2.0, 4.0)))
            # (Never turned so far as to be too wide to straddle: ``hazards.Gains.huge_width``.)
            yaw = float(np.clip(look.normal(0.0, 0.2), -0.15, 0.15))
        elif sort == "cut":                    # sawn square, sheer-sided, lined up with the road
            f.update(length=float(u(0.6, 1.8)), width=float(u(0.5, 1.0)), height=-float(u(0.06, 0.11)),
                     edge=0.03, shape=12.0, phase=0.0)
            yaw = float(look.normal(0.0, 0.03)) + (0.5 * math.pi if f["length"] < 1.0 and look.random() < 0.4 else 0.0)
        else:                                  # a crater most of a lane wide, in the middle of it
            lane = int(np.clip(round((offset + half_road) / lane_width - 0.5), 0, lanes - 1))
            offset = -half_road + (lane + 0.5) * lane_width
            f.update(length=float(u(1.5, 3.0)), width=float(min(u(0.65, 0.85) * lane_width, 2.8)),
                     height=-float(u(0.08, 0.15)), edge=float(u(0.1, 0.2)), rough=float(u(0.3, 0.5)),
                     shape=float(u(2.0, 3.0)))
            yaw = float(look.normal(0.0, 0.1))
        f["yaw"] = yaw
        # The space it takes, turned: an ordinary or a big hole never so wide across as to be gone
        # round rather than straddled or steered past (``hazards.Gains.huge_width``)...
        c, sn = abs(math.cos(yaw)), abs(math.sin(yaw))
        wide = f["length"] * sn + f["width"] * c
        if sort in ("hole", "big") and wide > 1.1:
            f["length"], f["width"] = f["length"] * 1.1 / wide, f["width"] * 1.1 / wide
        # ...and its offset limited to keep it all on the road.
        across = 0.5 * (f["length"] * sn + f["width"] * c)
        limit = max(half_road - across, 0.0)
        f["s"], f["offset"] = float(s), float(np.clip(offset, -limit, limit))
        if look.random() < CONED.get(sort, 0.0) and road_type not in TRAIL_HOLE_KINDS_ON:   # (no way round them there)
            f["cones"] = _cones_round(f, int(look.integers(CONE_COUNT[sort][0], CONE_COUNT[sort][1] + 1)),
                                      look, half_road)
        features.append(f)
        return sort

    for _ in range(count(holes_km, hole_wear)):
        s, offset = station(), wheel_track_offset()
        sort = add_pothole(s, offset)
        if rng.random() < POTHOLE_CLUSTER_CHANCE:
            # More of the same kind near it (where the road is failing); a cut or a crater alone.
            for _ in range(int(rng.integers(1, 4))):
                near = s + float(rng.normal(0.0, 2.5)), offset + float(rng.normal(0.0, 0.5))
                if sort not in ("cut", "crater"):
                    add_pothole(*near, sort=sort)

    # Manhole covers: not wear, but what is under the road (no trail, highway or ramp has any).
    kind_of_road = road_class or road_class_for_lanes(lanes)
    if road_type in ("asphalt", "concrete"):
        for _ in range(int(look.poisson(MANHOLES_KM.get(kind_of_road, 0.0) * km))):
            size = float(look.uniform(*MANHOLE_SIZE))
            lane = int(look.integers(0, lanes))
            offset = -half_road + (lane + 0.5) * lane_width + float(look.normal(0.0, 0.3))
            s = float(look.uniform(FEATURE_CLEAR_START, total - FEATURE_CLEAR_START))
            sunk = look.random() < 0.4
            features.append({
                "kind": "manhole", "s": s, "offset": offset, "length": size, "width": size, "yaw": 0.0,
                "height": -float(look.uniform(0.01, 0.02) if sunk else look.uniform(0.002, 0.006)),
                "edge": 0.04, "shape": 2.0, "rough": 0.0, "broken": False, "shade": 0.42, "pattern": "manhole",
                "phase": float(look.uniform(0.0, 2.0 * math.pi)),
            })
            if sunk and look.random() < 0.35:
                # The asphalt round it broken away: a ragged ring a little lower than the road.
                ring = size + float(look.uniform(0.15, 0.35))
                features.append({
                    "kind": "manhole", "s": s, "offset": offset, "length": ring, "width": ring, "yaw": 0.0,
                    "height": -float(look.uniform(0.006, 0.012)), "edge": 0.25, "shape": 2.0,
                    "rough": float(look.uniform(0.15, 0.35)), "broken": True,
                    "phase": float(look.uniform(0.0, 2.0 * math.pi)),
                })

    for _ in range(count(bumps_km, bump_wear)):
        width = float(rng.uniform(*BUMP_WIDTH))
        limit = max(half_road - 0.5 * width, 0.0)
        features.append({
            "kind": "bump",
            "s": station(),
            "offset": float(np.clip(wheel_track_offset(), -limit, limit)),
            "length": float(rng.uniform(*BUMP_LENGTH)),
            "width": width,
            "height": float(rng.uniform(*BUMP_HEIGHT)),
            "edge": 1.0,
        })

    for _ in range(count(ridges_km, max(bump_wear, hole_wear))):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        features.append({
            "kind": "ridge",
            "s": station(),
            "offset": 0.0,
            "length": float(rng.uniform(*RIDGE_LENGTH)),
            # Far wider than the road, so it is the same height in every lane.
            "width": 12.0 * half_road,
            "height": sign * float(rng.uniform(*RIDGE_HEIGHT)),
            "edge": 1.0,
        })

    features = [f for f in features if FEATURE_CLEAR_START <= f["s"] <= total - FEATURE_CLEAR_START]
    features.sort(key=lambda f: f["s"])
    return features


def _cones_round(f: dict, n: int, rng, half_road: float) -> List[Tuple[float, float]]:
    """Where ``n`` cones stand round the hole ``f``: one before it, then after, then beside it
    (towards the middle of its lane), a little clear of its rim; all on the road."""
    c, sn = abs(math.cos(f["yaw"])), abs(math.sin(f["yaw"]))
    along = 0.5 * (f["length"] * c + f["width"] * sn) + 0.35
    across = 0.5 * (f["length"] * sn + f["width"] * c) + 0.35
    s0, o0 = f["s"], f["offset"]
    side = -1.0 if o0 > 0.0 else 1.0
    spots = [(s0 - along, o0), (s0 + along, o0), (s0, o0 + side * across)]
    if n == 1 and rng.random() < 0.3:
        spots = [(s0, o0)]                      # stood in the hole itself
    limit = half_road - 0.25
    return [(float(a), float(np.clip(b, -limit, limit))) for a, b in spots[:n]]


def generate_plan(
    terrain,
    rng: Optional[np.random.Generator] = None,
    road_type: str = "asphalt",
    weather: str = "dry",
    terrain_type: str = "grass",
    road_color=ROAD_COL,
    skirt_color=SKIRT_COL,
    road_friction: float = 1.0,
) -> Tuple[List[Tuple[float, float]], dict]:
    if rng is None:
        rng = np.random.default_rng()

    lane_width = float(rng.uniform(LANE_WIDTH_MIN, LANE_WIDTH_MAX))
    lanes = int(rng.integers(LANE_COUNT_MIN, LANE_COUNT_MAX + 1))
    shoulder = float(rng.uniform(SHOULDER_MIN, SHOULDER_MAX))
    ditch_width = float(rng.uniform(DITCH_WIDTH_MIN, DITCH_WIDTH_MAX))
    ditch_depth = float(rng.uniform(DITCH_DEPTH_MIN, DITCH_DEPTH_MAX))
    cross_pitch = math.radians(float(rng.uniform(CROSS_PITCH_MIN_DEG, CROSS_PITCH_MAX_DEG)))
    half_road = 0.5 * lane_width * lanes

    # Embankment height comes from the road class; the terrain is graded to
    # meet the road, so it no longer has to be lifted clear of the hills.
    road_class, _, embank_lo, embank_hi = next(
        (c for c in ROAD_CLASSES if lanes <= c[1]), ROAD_CLASSES[-1]
    )
    embankment = float(rng.uniform(embank_lo, embank_hi))
    if float(rng.random()) < RAISED_ROAD_CHANCE:
        road_class = f"{road_class} (raised)"
        embankment = float(rng.uniform(*RAISED_ROAD_HEIGHT))
    # ``road_height`` is the centreline above the graded ground: the
    # embankment plus the crown's own rise from edge to centre.
    road_height = embankment + math.tan(abs(cross_pitch)) * half_road + ROAD_EPS

    noise_f = float(rng.uniform(NOISE_FREQ_MIN, NOISE_FREQ_MAX))
    bump_amp = float(rng.uniform(0.0, BUMP_MAX))
    hole_amp = float(rng.uniform(0.0, HOLE_MAX))
    # personality tweak
    choice = rng.random()
    if choice < 0.33:
        hole_amp *= 0.25  # bumpy, few holes
    elif choice > 0.66:
        bump_amp *= 0.25  # holey, few bumps

    path = _generate_bottom_to_top(terrain, rng, lanes, lane_width, shoulder)
    surface_features = generate_surface_features(
        path, lanes, lane_width, road_type, bump_amp, hole_amp
    )

    # Determine speed limits and drive line before returning
    speed_limits = _compute_speed_limits(path, terrain, road_friction)
    drive_line = _generate_drive_line(path, speed_limits, lanes, lane_width, rng)

    path_arr = np.array(path)
    ds = np.linalg.norm(np.diff(path_arr, axis=0), axis=1)
    path_length = np.sum(ds)
    norm = max(terrain.width, terrain.height)
    sinuosity = path_length / norm if norm > 0 else 1.0

    heights_orig = terrain.heights.copy()
    h_min = np.min(heights_orig)
    h_max = np.max(heights_orig)

    min_rad = MIN_RADIUS_BY_LANES.get(lanes, 65.0) * (lane_width / MIN_RADIUS_SCALE_WITH_LANEWIDTH)

    # Print road plan
    print("Generating road plan:")
    print(f"  Weather: {weather}")
    print(f"  Road type: {road_type} (friction {road_friction:.2f})")
    print(
        f"  Terrain type: {terrain_type} (friction {terrain.base_friction:.2f})"
    )
    print(f"  Lanes: {lanes}")
    print(f"  Lane width: {lane_width:.2f} m")
    print(f"  Shoulder width: {shoulder:.2f} m")
    print(f"  Road class: {road_class}")
    print(f"  Embankment height: {embankment:.2f} m")
    print(f"  Cross pitch: {math.degrees(cross_pitch):.2f} deg")
    print(f"  Ditch width: {ditch_width:.2f} m")
    print(f"  Ditch depth: {ditch_depth:.2f} m")
    print(f"  Minimum curve radius: {min_rad:.2f} m")
    kinds = [f["kind"] for f in surface_features]
    print(
        f"  Surface: {kinds.count('pothole')} potholes, {kinds.count('bump')} bumps, "
        f"{kinds.count('ridge')} ridges/dips"
    )
    print(f"  Number of road points: {len(path)}")
    print(f"  Sinuosity: {sinuosity:.2f}")
    print(f"  Terrain height range: {h_min:.2f} to {h_max:.2f} m")

    params = {
        "lane_width": lane_width,
        "lanes": lanes,
        "shoulder": shoulder,
        "road_height": road_height,
        "road_class": road_class,
        "embankment": embankment,
        "cross_pitch": cross_pitch,
        "ditch_width": ditch_width,
        "ditch_depth": ditch_depth,
        "bump_amp": bump_amp,
        "hole_amp": hole_amp,
        "noise_f": noise_f,
        "surface_features": surface_features,
        "road_friction": road_friction,
        "road_color": road_color,
        "skirt_color": skirt_color,
        "speed_limits": speed_limits,
        "drive_line": drive_line,
    }
    return [(float(p[0]), float(p[1])) for p in path], params



def get_safe_start_position_and_rot(terrain, road_points: List[Tuple[float, float]], distance_meters: float = 5.0):
    distance = distance_meters
    if len(road_points) < 2:
        raise ValueError("Not enough road points to compute start position.")
    xs = np.array([p[0] for p in road_points])
    zs = np.array([p[1] for p in road_points])
    dx = np.diff(xs)
    dz = np.diff(zs)
    ds = np.sqrt(dx**2 + dz**2)
    s = np.cumsum(np.concatenate(([0.0], ds)))
    if distance >= s[-1]:
        raise ValueError("Requested distance exceeds road length.")
    idx = np.searchsorted(s, distance)
    if idx == 0:
        idx = 1
    frac = (distance - s[idx - 1]) / (s[idx] - s[idx - 1])
    pos_x = xs[idx - 1] + frac * dx[idx - 1]
    pos_z = zs[idx - 1] + frac * dz[idx - 1]
    height = terrain.get_height(pos_x, pos_z)
    if not np.isfinite(height):
        raise ValueError("Start position lies outside terrain bounds")
    car_pos = np.array([pos_x, height + CAR_HEIGHT_ABOVE_ROAD, pos_z])
    dir_x = dx[idx - 1]
    dir_z = dz[idx - 1]
    norm = np.sqrt(dir_x**2 + dir_z**2)
    if norm > 0:
        dir_x /= norm
        dir_z /= norm
    yaw = math.atan2(dir_x, dir_z)
    def quat_from_yaw(theta):
        return Quaternion(math.cos(theta/2), 0.0, math.sin(theta/2), 0.0)
    car_rot = quat_from_yaw(yaw)
    return car_pos, car_rot

def preview_plan(terrain, road_points, lanes=1):
    """
    Show a top-down view of the road centreline over the terrain heightmap.
    """
    # terrain.heights: (res × res) array
    heights = terrain.heights
    width = terrain.width
    height = terrain.height

    import matplotlib.pyplot as plt     # only this debug plot needs it: see requirements-dev.txt

    plt.figure(figsize=(6, 6))
    plt.imshow(
        heights.T,
        origin='lower',
        cmap='terrain',
        extent=[0, width, 0, height],
        alpha=0.8
    )

    xs = [p[0] for p in road_points]
    zs = [p[1] for p in road_points]

    min_width = 2
    max_width = 8
    width = min_width + (max_width - min_width) * ((lanes - 1) / (LANE_COUNT_MAX - 1))
    plt.plot(xs, zs, color='red', linewidth=width, label=f'{lanes} Lane Road')

    plt.xlabel('X (m)')
    plt.ylabel('Z (m)')
    plt.title('Road Plan Preview')
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    """Generate a random terrain and stamp a road for quick experimentation."""
    import os
    import sys
    import numpy as np

    # Ensure repo root on sys.path when running as script
    if __package__ is None:
        sys.path.append(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                )
            )
        )
        from src.sim.physics import Terrain  # type: ignore
        from src.sim.roads.build import apply_plan  # type: ignore
    else:
        from ..physics import Terrain
        from .build import apply_plan

    rng = np.random.default_rng()
    terrain = Terrain(res=120)
    pts, params = generate_plan(terrain, rng=rng)
    apply_plan(terrain, pts, params, rng=rng)

    print(f"Generated road with {len(pts)} points on {terrain.res_x}×{terrain.res_z} terrain")
    preview_plan(terrain, pts, params['lanes'])


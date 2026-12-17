"""Helpers to convert a road plan into geometry and terrain updates."""


from __future__ import annotations

import math
from bisect import bisect_right
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import plan as cfg
from .alignment import design_profile, path_rng, smooth_centerline

# ---------------------------------------------------------------------------
# Helpers


_vec2 = np.ndarray


def _sigma_curve(t: float, steepness: float) -> float:
    """Return a 0..1 curve shaped like a logistic sigma."""

    t = min(max(float(t), 0.0), 1.0)
    if steepness <= 0.0:
        return t
    half = steepness * 0.5
    exp_pos = math.exp(half)
    exp_neg = math.exp(-half)
    # Normalize so curve(0)=0 and curve(1)=1
    denom = 1.0 + exp_neg
    start = 1.0 / (1.0 + exp_pos)
    end = 1.0 / denom
    val = 1.0 / (1.0 + math.exp(-steepness * (t - 0.5)))
    return (val - start) / (end - start + 1e-12)


def _estimate_required_ditch_width(
    terrain,
    base_height,
    c: np.ndarray,
    nrm2: np.ndarray,
    half_road: float,
    shoulder: float,
    base_width: float,
    start_height: float,
) -> float:
    """Extend ditch width so the skirt grade stays within bounds."""

    width = max(base_width, 0.0)
    max_width = base_width + cfg.SKIRT_EXTRA_MAX
    for _ in range(12):
        offset = half_road + shoulder + width
        x = c[0] + nrm2[0] * offset
        z = c[1] + nrm2[1] * offset
        terrain_y = base_height(x, z)
        drop = start_height - terrain_y
        required = drop / max(cfg.SKIRT_MAX_GRADE, 1e-6)
        if required <= width + 0.05:
            break
        width = min(max_width, max(width + 0.5, required))
        if width >= max_width - 1e-6:
            break
    return max(width, 0.0)


def _build_offsets(half_road: float, shoulder: float, ditch_width: float) -> List[float]:
    """Generate symmetric offsets for the ring mesh."""

    spacing = max(cfg.SKIRT_SAMPLE_SPACING, 0.2)
    outer = max(half_road + shoulder + ditch_width, spacing)
    count = max(1, int(math.ceil(outer / spacing)))
    step = outer / count if count > 0 else spacing
    offsets_pos = [0.0]
    for i in range(1, count + 1):
        offsets_pos.append(min(outer, i * step))
    required = {0.0, outer}
    if half_road > 1e-6:
        required.add(min(outer, half_road))
    if shoulder > 1e-6:
        required.add(min(outer, half_road + shoulder))
    offsets_pos.extend(required)
    if abs(offsets_pos[-1] - outer) > 1e-6:
        offsets_pos.append(outer)
    offsets_pos = sorted(set(round(v, 6) for v in offsets_pos))
    neg = [-v for v in reversed(offsets_pos[1:])]
    return neg + offsets_pos


def _road_surface_height(
    terrain,
    base_height,
    sample,
    offset: float,
    half_road: float,
    shoulder: float,
    curb_height: float,
    cross_pitch: float,
    ditch_sigma: float,
    ditch_width: float,
) -> float:
    """Compute the road/skirt height for a given lateral offset."""

    c = sample["center"]
    nrm2 = sample["nrm2"]
    terrain_y = base_height(c[0] + nrm2[0] * offset, c[1] + nrm2[1] * offset)
    center_surface = sample["center_surface"]
    cross_pitch_mode = str(sample.get("cross_pitch_mode", "crown"))
    if cross_pitch_mode == "bank":
        clamped_offset = min(max(float(offset), -half_road), half_road)
        deck_height = center_surface + math.tan(cross_pitch) * clamped_offset
        edge_height = center_surface + math.tan(cross_pitch) * half_road * (-1.0 if offset < 0 else 1.0)
    else:
        edge_height = center_surface - math.tan(cross_pitch) * half_road
        deck_drop = math.tan(cross_pitch) * min(abs(offset), half_road)
        deck_height = center_surface - deck_drop
    if abs(offset) <= half_road:
        return deck_height + cfg.ROAD_EPS

    x_rel = abs(offset) - half_road
    shoulder_start = edge_height
    ditch_start = edge_height - curb_height
    cap_drop = min(cfg.ROAD_EPS * 0.6, 0.004)
    cap_height = deck_height + cfg.ROAD_EPS - cap_drop
    terrain_min = terrain_y + cfg.SKIRT_EPS

    if shoulder > 1e-6:
        if x_rel <= shoulder:
            frac = x_rel / max(shoulder, 1e-6)
            drop = curb_height * _sigma_curve(frac, cfg.SHOULDER_SIGMA_K)
            surface = shoulder_start - drop
            if terrain_min <= cap_height:
                surface = max(surface, terrain_min)
            return float(min(surface, cap_height))
        x_rel -= shoulder
    else:
        ditch_start = edge_height - curb_height

    if ditch_width <= 1e-6:
        surface = ditch_start
        if terrain_min <= cap_height:
            surface = max(surface, terrain_min)
        return float(min(surface, cap_height))

    t = min(x_rel / max(ditch_width, 1e-6), 1.0)
    blend = _sigma_curve(t, ditch_sigma)
    target = terrain_y + cfg.SKIRT_EPS
    height = (1.0 - blend) * ditch_start + blend * target
    if terrain_min <= cap_height:
        height = max(height, terrain_min)
    return float(min(height, cap_height))


def _cross_pitch_at_s(
    s_value: float,
    cross_pitch: float,
    cross_pitch_profile,
) -> float:
    if not cross_pitch_profile:
        return float(cross_pitch)
    if callable(cross_pitch_profile):
        return float(cross_pitch_profile(float(s_value)))
    for segment in cross_pitch_profile:
        start_s = float(segment.get("start_s", 0.0))
        end_s = float(segment.get("end_s", float("inf")))
        if start_s <= s_value <= end_s:
            return float(segment.get("cross_pitch", cross_pitch))
    return float(cross_pitch)


def _centerline_samples(path_np: list[np.ndarray], along_step: float) -> list[dict]:
    """Dense samples along the centreline: position, normal, direction and station.

    The samples follow a smooth curve through the plan points, so the heading
    turns gradually instead of jumping at every plan vertex.
    """

    centers, dirs, stations = smooth_centerline(path_np, along_step)
    samples: list[dict] = []
    for c, d, s_val in zip(centers, dirs, stations):
        samples.append(
            {
                "center": c,
                "nrm2": np.array([-d[1], d[0]], dtype=float),
                "s": float(s_val),
                "dir2": d,
            }
        )
    return samples


def _smooth_along(heights: np.ndarray, s_values: np.ndarray, along_step: float, smooth_span: float) -> np.ndarray:
    """Gaussian-smooth centreline heights over ``smooth_span`` metres."""

    if len(heights) < 2 or smooth_span <= 1e-6:
        return heights
    diffs = np.diff(s_values)
    valid = diffs[diffs > 1e-6]
    mean_step = float(np.mean(valid)) if valid.size else float(along_step)
    step = max(mean_step, float(along_step), 1e-3)
    sigma_samples = smooth_span / step
    if sigma_samples <= 1e-3:
        return heights
    return gaussian_filter1d(heights, sigma=sigma_samples, mode="nearest")


def _path_key(path_np: list[np.ndarray]) -> tuple:
    if not path_np:
        return (0,)
    first, last = path_np[0], path_np[-1]
    return (len(path_np), float(first[0]), float(first[1]), float(last[0]), float(last[1]))


def _profile_key(path_np, half_road, shoulder, road_height, cross_pitch, cross_pitch_mode, ditch_width) -> tuple:
    return _path_key(path_np) + (
        float(half_road), float(shoulder), float(road_height), float(cross_pitch),
        str(cross_pitch_mode), float(ditch_width),
    )


def _grade_terrain(
    terrain,
    path_np: list[np.ndarray],
    half_road: float,
    shoulder: float,
    road_height: float,
    max_edge_drop: float,
    along_step: float,
    lanes: int = 2,
    max_grade: Optional[float] = None,
    steep_sections: Optional[Sequence[dict]] = None,
) -> None:
    """Cut and fill the heightmap so the ground meets the road.

    The road's centreline elevation is designed from the natural ground
    (grade-limited and rounded, plus ``road_height``).  The heightmap is then
    reshaped around it: close to the road the ground is set ``road_height``
    below the centreline, and further out it eases back to the natural ground
    at no more than ``GRADE_MAX_SLOPE``.  Hills beside the road are cut back
    and hollows are filled, instead of leaving the deck on a tall embankment.

    The design is stored on ``terrain.road_design`` so the collision surface
    and the render mesh use the same elevations.
    """

    samples = _centerline_samples(path_np, along_step)
    if len(samples) < 2:
        return
    centers = np.array([smp["center"] for smp in samples], dtype=float)
    s_values = np.array([float(smp["s"]) for smp in samples], dtype=float)

    eps = 1e-6
    ground = np.array(
        [
            terrain._height_from_grid(
                min(max(c[0], 0.0), terrain.width - eps),
                min(max(c[1], 0.0), terrain.height - eps),
            )
            for c in centers
        ],
        dtype=float,
    )
    design = design_profile(
        ground,
        s_values,
        lanes,
        rng=path_rng(path_np, 7002),
        max_grade=max_grade,
        steep_sections=steep_sections,
    )
    surface = design["profile"] + road_height
    record = {
        "key": _path_key(path_np),
        "s": s_values,
        "surface": surface,
        "max_grade": design["max_grade"],
        "steep_sections": design["steep_sections"],
    }

    # Ground level beside the road, relative to the centreline surface.  Keep
    # it below the lowest deck edge so the heightmap never pokes through.
    bed = max(road_height, max_edge_drop + cfg.GRADE_MIN_BED)
    formation = surface - bed

    xs = np.arange(terrain.res_x) * terrain.cell_size_x
    zs = np.arange(terrain.res_z) * terrain.cell_size_z
    grid_x, grid_z = np.meshgrid(xs, zs, indexing="ij")
    points = np.column_stack([grid_x.ravel(), grid_z.ravel()])

    cell_diag = math.hypot(terrain.cell_size_x, terrain.cell_size_z)
    flat_width = half_road + shoulder + cell_diag
    reach = flat_width + cfg.GRADE_BLEND_MAX
    dist, idx = cKDTree(centers).query(points, distance_upper_bound=reach)
    near = np.isfinite(dist)
    if not near.any():
        terrain.road_design = record
        return

    heights = terrain.heights.ravel().copy()
    natural = heights[near]
    delta = formation[idx[near]] - natural
    blend = np.clip(
        1.5 * np.abs(delta) / max(cfg.GRADE_MAX_SLOPE, 1e-6),
        cfg.GRADE_BLEND_MIN,
        cfg.GRADE_BLEND_MAX,
    )
    t = np.clip((dist[near] - flat_width) / blend, 0.0, 1.0)
    weight = 1.0 - t * t * (3.0 - 2.0 * t)
    heights[near] = natural + weight * delta
    terrain.heights = heights.reshape(terrain.heights.shape)
    terrain.road_design = record


def _collect_profile(
    terrain,
    path_np: list[np.ndarray],
    half_road: float,
    shoulder: float,
    road_height: float,
    cross_pitch: float,
    cross_pitch_profile,
    cross_pitch_mode: str,
    ditch_width: float,
    ditch_depth: float,
    along_step: float,
    smooth_span: float,
    design: Optional[dict] = None,
    spans: Sequence = (),
):
    """Gather per-sample geometry information shared by several builders.

    ``design`` gives the centreline elevations to use (``{"s", "surface"}``);
    without it the design stored on the terrain for this path is used.
    ``spans`` lists ``(kind, start_s, end_s)`` stretches on a bridge or in a
    tunnel, which carry no embankment.
    """

    def base_height(x: float, z: float) -> float:
        return float(terrain.get_height(x, z, include_roads=False))

    curb_height = cfg.CURB_HEIGHT
    ditch_sigma = float(
        np.interp(
            ditch_depth,
            [cfg.DITCH_DEPTH_MIN, cfg.DITCH_DEPTH_MAX],
            [cfg.DITCH_SIGMA_MIN, cfg.DITCH_SIGMA_MAX],
        )
    )

    samples = _centerline_samples(path_np, along_step)

    sample_info: list[dict] = []
    raw_heights: list[float] = []
    s_values: list[float] = []
    for sample in samples:
        c = sample["center"]
        nrm2 = sample["nrm2"]
        ground = float(base_height(c[0], c[1]))
        raw_heights.append(ground)
        s_values.append(float(sample["s"]))
        sample_info.append(
            {
                "center": c,
                "nrm2": nrm2,
                "dir2": sample["dir2"],
                "s": sample["s"],
                "cross_pitch": _cross_pitch_at_s(sample["s"], cross_pitch, cross_pitch_profile),
                "cross_pitch_mode": cross_pitch_mode,
            }
        )

    max_ditch_width = 0.0
    if design is None:
        design = getattr(terrain, "road_design", None)
        if design is not None and design.get("key") != _path_key(path_np):
            design = None
    for info in sample_info:
        info["span"] = next(
            (kind for kind, lo, hi in spans if lo <= float(info["s"]) <= hi), None
        )
    if sample_info:
        s_arr = np.array(s_values, dtype=float)
        if design is not None:
            # The terrain was graded for this road: use its design elevations.
            smooth_heights = np.interp(s_arr, design["s"], design["surface"]) - road_height
        else:
            heights_arr = np.array(raw_heights, dtype=float)
            smooth_heights = _smooth_along(heights_arr, s_arr, along_step, smooth_span)
            # Without grading the deck has to clear the highest ground under it.
            if heights_arr.size:
                lift = float(np.max(heights_arr - smooth_heights))
                if lift > 0.0:
                    smooth_heights = smooth_heights + lift

    for idx, info in enumerate(sample_info):
        center_surface = float(smooth_heights[idx] + road_height)
        info["center_ground"] = float(smooth_heights[idx])
        info["center_surface"] = center_surface
        c = info["center"]
        nrm2 = info["nrm2"]
        sample_cross_pitch = float(info.get("cross_pitch", cross_pitch))
        sample_cross_pitch_mode = str(info.get("cross_pitch_mode", cross_pitch_mode))
        if sample_cross_pitch_mode == "bank":
            edge_height = min(
                center_surface + math.tan(sample_cross_pitch) * half_road,
                center_surface - math.tan(sample_cross_pitch) * half_road,
            )
        else:
            edge_height = center_surface - math.tan(sample_cross_pitch) * half_road
        start_height = edge_height - curb_height
        if info["span"]:
            # Nothing to blend into: a bridge has air beside it, a tunnel rock.
            width_needed = ditch_width
        else:
            width_needed = _estimate_required_ditch_width(
                terrain,
                base_height,
                c,
                nrm2,
                half_road,
                shoulder,
                ditch_width,
                start_height,
            )
        info["ditch_width"] = width_needed
        max_ditch_width = max(max_ditch_width, width_needed)
        info["index"] = idx

    offsets = _build_offsets(half_road, shoulder, max_ditch_width)

    return {
        "key": _profile_key(
            path_np, half_road, shoulder, road_height, cross_pitch, cross_pitch_mode, ditch_width
        ),
        "samples": samples,
        "sample_info": sample_info,
        "offsets": offsets,
        "ditch_sigma": ditch_sigma,
        "curb_height": curb_height,
        "half_road": half_road,
        "shoulder": shoulder,
        "cross_pitch": cross_pitch,
        "cross_pitch_profile": cross_pitch_profile,
        "cross_pitch_mode": cross_pitch_mode,
        "along_step": along_step,
    }


class _FeatureEntry(NamedTuple):
    """A pothole, patch, cover or bump as ``RoadSurface`` keeps it (see ``generate_surface_features``)."""

    s: float
    offset: float
    inv_len: float          # 1 / half its length
    inv_wid: float          # 1 / half its width
    height: float
    edge: float
    rough: float
    phase: float
    cos: float              # of its yaw
    sin: float
    shape: float            # 2 an ellipse, higher more square
    bound: float            # m: how far it reaches from its middle, along or across
    broken: bool
    shade: float
    pattern: int            # 1 a manhole cover's cast face


class RoadSurface:
    """Collision helper that evaluates the procedural road surface."""

    # The snow on it, with its banks (a ``snow.SnowRoad``), if any; and the bank at the last point
    # sampled (see ``sample``): ``(how high its snow stands, how high it holds a wheel up)``.
    snow = None
    last_bank = (0.0, 0.0)

    def __init__(
        self,
        terrain,
        profile: dict,
        features: Optional[Sequence[dict]] = None,
        *,
        use_mask: bool = True,
        flares: Sequence[Tuple[float, float, float]] = (),
        conform: Sequence[tuple] = (),
    ):
        """``flares`` widen the deck near a junction: ``(station, direction,
        radius)`` rounds both corners where the road ends at ``station``
        (``direction`` +1 if it ends there, -1 if it starts there).
        ``use_mask`` checks the terrain's road map before any other work; a
        network that already knows which roads are near turns it off.
        """
        self.terrain = terrain
        self.profile = profile
        self._use_mask = bool(use_mask)
        # Stretches where this road takes the shape of the road it joins:
        # ``(from station, to station, fade length, heights(points))``.
        self._conform = list(conform)
        # Each zone's height at one point, the quick way where the road it joins offers one.
        self._conform_at = [getattr(getattr(heights, "__self__", None), "plane_height", None)
                            for _, _, _, heights in self._conform]
        self._flares = [(float(s), float(d), float(r)) for s, d, r in flares if r > 0.0]
        self.sample_info = profile.get("sample_info", [])
        self.half_road = float(profile.get("half_road", 0.0))
        self.shoulder = float(profile.get("shoulder", 0.0))
        self.curb_height = float(profile.get("curb_height", cfg.CURB_HEIGHT))
        self.cross_pitch = float(profile.get("cross_pitch", 0.0))
        self.cross_pitch_mode = str(profile.get("cross_pitch_mode", "crown"))
        self.ditch_sigma = float(profile.get("ditch_sigma", cfg.DITCH_SIGMA_MIN))
        self.search_radius = max(float(profile.get("along_step", 0.5)) * 1.6, 1.5)
        offsets = profile.get("offsets", [0.0])
        if not offsets:
            offsets = [0.0]
        offsets = sorted(float(o) for o in offsets)
        self.offsets = np.array(offsets, dtype=float)
        self._max_offset = (
            float(max(abs(self.offsets[0]), abs(self.offsets[-1])))
            if len(self.offsets)
            else 0.0
        )
        outer_extent = self._max_offset + cfg.SKIRT_SAMPLE_SPACING
        self.search_radius = max(self.search_radius, outer_extent + 0.5)
        if self._flares:
            # A junction's paved corner reaches further from the road than its verge does.
            self.search_radius = max(self.search_radius, self.half_road + max(f[2] for f in self._flares) + 0.5)
        self._query_radius = self.search_radius + 0.5
        self._outer_extent = outer_extent
        self._outer_limit = outer_extent + 0.5
        self._query_radius2 = self._query_radius * self._query_radius
        self._cell_size = max(self.search_radius * 0.5, 1.0)
        base_mask = terrain.road_friction > 0
        self._road_mask = base_mask
        if base_mask.size:
            dilated = base_mask.copy()
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dz == 0:
                        continue
                    rolled = np.roll(base_mask, shift=(dx, dz), axis=(0, 1))
                    if dx > 0:
                        rolled[:dx, :] = False
                    elif dx < 0:
                        rolled[dx:, :] = False
                    if dz > 0:
                        rolled[:, :dz] = False
                    elif dz < 0:
                        rolled[:, dz:] = False
                    dilated |= rolled
        else:
            dilated = base_mask
        self._road_mask_any = dilated
        self._offset_min = float(self.offsets[0]) if len(self.offsets) else 0.0
        self._offset_max = float(self.offsets[-1]) if len(self.offsets) else 0.0
        self._uniform_offsets = False
        self._offset_step = 0.0
        self._offset_inv_step = 0.0
        if len(self.offsets) >= 2:
            diffs = np.diff(self.offsets)
            first = float(diffs[0])
            if abs(first) > 1e-9 and np.allclose(diffs, first, atol=1e-6, rtol=1e-6):
                self._uniform_offsets = True
                self._offset_step = first
                self._offset_inv_step = 1.0 / first
        if self.sample_info:
            centers = np.array([info["center"] for info in self.sample_info], dtype=float)
            s_values = np.array([float(info["s"]) for info in self.sample_info], dtype=float)
        else:
            centers = np.empty((0, 2), dtype=float)
            s_values = np.empty(0, dtype=float)
        self._centers = centers
        self._s_values = s_values
        def base_height(px: float, pz: float) -> float:
            # A road near the edge of the map has a verge that reaches past it: the ground there
            # is the edge's (off the map there is none, and the verge would come out infinitely low).
            terrain, eps = self.terrain, 1e-6
            return float(terrain._height_from_grid(min(max(px, 0.0), terrain.width - eps),
                                                   min(max(pz, 0.0), terrain.height - eps)))

        for info in self.sample_info:
            heights: list[float] = []
            for off in self.offsets:
                h = _road_surface_height(
                    self.terrain,
                    base_height,
                    info,
                    off,
                    self.half_road,
                    self.shoulder,
                    self.curb_height,
                    float(info.get("cross_pitch", self.cross_pitch)),
                    self.ditch_sigma,
                    info["ditch_width"],
                )
                heights.append(float(h))
            info["heights"] = np.array(heights, dtype=float)

        # Flat arrays for the per-wheel lookup (plain lists index fastest).
        count = len(self.sample_info)
        self._count = count
        self._cx = centers[:, 0].tolist() if count else []
        self._cz = centers[:, 1].tolist() if count else []
        self._tx = [float(info["dir2"][0]) for info in self.sample_info]
        self._tz = [float(info["dir2"][1]) for info in self.sample_info]
        self._s = s_values.tolist()
        surface = np.array([float(info["center_surface"]) for info in self.sample_info], dtype=float)
        self._y = surface.tolist()
        self._dy = np.gradient(surface, s_values).tolist() if count >= 2 else [0.0] * count
        self._tan = [
            math.tan(float(info.get("cross_pitch", self.cross_pitch))) for info in self.sample_info
        ]
        self._bank = self.cross_pitch_mode == "bank"
        self._offset_list = self.offsets.tolist()
        # Cross-section heights relative to the centreline, per sample.
        self._rel = [
            (info["heights"] - float(info["center_surface"])).tolist() for info in self.sample_info
        ]
        # 1 on a bridge, 2 in a tunnel, 0 on the ground.
        self._span = [
            {"bridge": 1, "tunnel": 2}.get(info.get("span"), 0) for info in self.sample_info
        ]
        self._deck_limit = self.half_road + self.shoulder
        self._tree = cKDTree(centers) if count else None
        self._last_index = -1
        self._walk_radius2 = 8.0 * 8.0

        self.set_features(features)

    def set_features(self, features: Optional[Sequence[dict]]) -> None:
        """The potholes, patches, covers and bumps in it (see ``generate_surface_features``)."""
        self.features: list[dict] = [dict(f) for f in (features or [])]
        self._bins: dict[int, list[tuple]] = {}
        reach = cfg.TYRE_ENVELOPE_REACH + 0.1
        for feature in self.features:
            half_len = 0.5 * float(feature["length"])
            half_wid = 0.5 * float(feature["width"])
            if half_len <= 1e-6 or half_wid <= 1e-6:
                continue
            yaw = float(feature.get("yaw", 0.0))
            rough = min(max(float(feature.get("rough", 0.0)), 0.0), 0.9)
            height = float(feature["height"])
            # How far from its middle it can reach, along or across: turned, a long one reaches
            # across the road; its ragged rim never further out than its own outline.
            bound = math.hypot(half_len, half_wid) if yaw else max(half_len, half_wid)
            entry = _FeatureEntry(
                float(feature["s"]),
                float(feature["offset"]),
                1.0 / half_len,
                1.0 / half_wid,
                height,
                min(max(float(feature.get("edge", 1.0)), 1e-3), 1.0),
                rough,
                float(feature.get("phase", 0.0)),
                math.cos(yaw),
                math.sin(yaw),
                max(float(feature.get("shape", 2.0)), 1.0),
                bound,
                bool(feature.get("broken", rough > 0.0 and height < 0.0)),
                float(feature.get("shade", 1.0)),
                1 if feature.get("pattern") == "manhole" else 0,
            )
            lo = int(math.floor((entry.s - bound - reach) / cfg.FEATURE_BIN))
            hi = int(math.floor((entry.s + bound + reach) / cfg.FEATURE_BIN))
            for key in range(lo, hi + 1):
                self._bins.setdefault(key, []).append(entry)

    # -- geometry -----------------------------------------------------------

    def _nearest(self, x: float, z: float) -> tuple[int, float]:
        """Index of the closest centreline sample and its squared distance."""

        cx, cz = self._cx, self._cz
        i = self._last_index
        d = 0.0
        if i >= 0:
            dx = x - cx[i]
            dz = z - cz[i]
            d = dx * dx + dz * dz
            if d > self._walk_radius2:
                i = -1
        if i < 0:
            dist, idx = self._tree.query((x, z))
            i = int(idx)
            d = float(dist) * float(dist)
        last = self._count - 1
        while i < last:
            dx = x - cx[i + 1]
            dz = z - cz[i + 1]
            d1 = dx * dx + dz * dz
            if d1 >= d:
                break
            i += 1
            d = d1
        while i > 0:
            dx = x - cx[i - 1]
            dz = z - cz[i - 1]
            d1 = dx * dx + dz * dz
            if d1 >= d:
                break
            i -= 1
            d = d1
        self._last_index = i
        return i, d

    def _project(self, x: float, z: float):
        """Project a point onto the centreline.

        Returns ``(j, t, offset, ux, uz)``: the point lies ``t`` of the way
        from sample ``j`` to ``j + 1``, ``offset`` metres left of the
        centreline, where the road points along ``(ux, uz)``.  The direction
        is blended between samples, so station and offset change smoothly as a
        wheel rolls from one sample to the next.
        """

        if self._count < 2:
            return None
        i, d2 = self._nearest(x, z)
        if d2 > self._query_radius2:
            return None
        cx, cz, tx, tz = self._cx, self._cz, self._tx, self._tz
        j = i
        if (x - cx[i]) * tx[i] + (z - cz[i]) * tz[i] < 0.0:
            j = i - 1
        if j < 0:
            j = 0
        elif j > self._count - 2:
            j = self._count - 2
        px = x - cx[j]
        pz = z - cz[j]
        seg_x = cx[j + 1] - cx[j]
        seg_z = cz[j + 1] - cz[j]
        turn_x = tx[j + 1] - tx[j]
        turn_z = tz[j + 1] - tz[j]
        # Solve (p - C(t)) . T(t) = 0 with C and T blended along the segment.
        a = px * tx[j] + pz * tz[j]
        b = px * turn_x + pz * turn_z - (seg_x * tx[j] + seg_z * tz[j])
        c = -(seg_x * turn_x + seg_z * turn_z)
        if b > -1e-9:
            t = 0.5
        else:
            t = -a / b
            slope = b + 2.0 * c * t
            if slope < -1e-9:
                t -= (a + (b + c * t) * t) / slope
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        ux = tx[j] + turn_x * t
        uz = tz[j] + turn_z * t
        inv = 1.0 / (math.hypot(ux, uz) or 1.0)
        ux *= inv
        uz *= inv
        offset = (z - cz[j] - seg_z * t) * ux - (x - cx[j] - seg_x * t) * uz
        return j, t, offset, ux, uz

    def _rel_at(self, index: int, offset: float) -> float:
        """Cross-section height at ``offset``, relative to the centreline."""

        heights = self._rel[index]
        if offset <= self._offset_min:
            return heights[0]
        if offset >= self._offset_max:
            return heights[-1]
        if self._uniform_offsets:
            pos = (offset - self._offset_min) * self._offset_inv_step
            k = int(pos)
            if k >= len(heights) - 1:
                return heights[-1]
            return heights[k] + (heights[k + 1] - heights[k]) * (pos - k)
        offsets = self._offset_list
        k = bisect_right(offsets, offset) - 1
        if k >= len(heights) - 1:
            return heights[-1]
        span = offsets[k + 1] - offsets[k]
        if span < 1e-9:
            return heights[k]
        return heights[k] + (heights[k + 1] - heights[k]) * ((offset - offsets[k]) / span)

    def _surface(self, j: int, t: float, offset: float) -> float:
        """Smooth road height (no potholes or bumps) at a projected point."""

        s = self._s
        y = self._y
        dy = self._dy
        span = s[j + 1] - s[j]
        t2 = t * t
        t3 = t2 * t
        # Cubic along the road: height and grade are both continuous.
        base = (
            (2.0 * t3 - 3.0 * t2 + 1.0) * y[j]
            + (t3 - 2.0 * t2 + t) * span * dy[j]
            + (3.0 * t2 - 2.0 * t3) * y[j + 1]
            + (t3 - t2) * span * dy[j + 1]
        )
        if -self.half_road <= offset <= self.half_road:
            tan = self._tan[j] + (self._tan[j + 1] - self._tan[j]) * t
            cross = tan * offset if self._bank else -tan * abs(offset)
            return base + cross + cfg.ROAD_EPS
        if self._flares and abs(offset) <= self.half_road + self.flare_extra(s[j] + span * t):
            # Paved corner of a junction: the lane surface carried outwards.
            tan = self._tan[j] + (self._tan[j + 1] - self._tan[j]) * t
            edge = self.half_road if offset > 0.0 else -self.half_road
            cross = tan * edge if self._bank else -tan * self.half_road
            return base + cross + cfg.ROAD_EPS
        low = self._rel_at(j, offset)
        return base + low + (self._rel_at(j + 1, offset) - low) * t

    @staticmethod
    def _feature_height(s: float, offset: float, entries) -> float:
        total = 0.0
        for e in entries:
            ds = s - e.s
            bound = e.bound
            if ds >= bound or ds <= -bound:
                continue
            do = offset - e.offset
            if do >= bound or do <= -bound:
                continue
            # In its own frame (turned by its yaw), as shares of its half length and width.
            u = (ds * e.cos + do * e.sin) * e.inv_len
            v = (do * e.cos - ds * e.sin) * e.inv_wid
            if u >= 1.0 or u <= -1.0 or v >= 1.0 or v <= -1.0:
                continue
            n = e.shape
            if n == 2.0:
                r2 = u * u + v * v
                if r2 >= 1.0:
                    continue
                r = math.sqrt(r2)
            else:
                # A superellipse: square-cornered the higher ``n``.
                r = (abs(u) ** n + abs(v) ** n) ** (1.0 / n)
                if r >= 1.0:
                    continue
            rough = e.rough
            if rough > 0.0 and r > 1e-6:
                # A ragged rim: the outline pulls in unevenly around the hole.
                ang = math.atan2(v, u)
                phase = e.phase
                r *= 1.0 + rough * (
                    0.5
                    + 0.25 * math.sin(2.0 * ang + phase)
                    + 0.15 * math.sin(3.0 * ang + 2.3 * phase)
                    + 0.10 * math.sin(5.0 * ang + 4.1 * phase)
                )
                if r >= 1.0:
                    continue
            q = (1.0 - r) / e.edge
            height = e.height
            total += height if q >= 1.0 else height * q * q * (3.0 - 2.0 * q)
        return total

    def feature_heights(self, s: np.ndarray, offset: np.ndarray, holes: bool = False, shade: bool = False):
        """Array form of the feature height, for building the mesh.

        Returns ``(height, depth)`` where ``depth`` is 0 on untouched road and
        1 at the full depth (or height) of a feature.  With ``holes``, a third
        array: how far down the surface is broken through (a pothole, with its
        ragged rim; not a place where the whole road has merely sunk a little).
        With ``shade`` as well, a fourth: what the road's colour is multiplied by
        (a patch's new or faded asphalt, a manhole cover's iron and its pattern).
        """

        s = np.asarray(s, dtype=float)
        offset = np.asarray(offset, dtype=float)
        total = np.zeros(s.shape, dtype=float)
        depth = np.zeros(s.shape, dtype=float)
        broken = np.zeros(s.shape, dtype=float)
        tone = np.ones(s.shape, dtype=float)

        def out(fade=1.0):
            got = (total * fade, depth * fade)
            if holes:
                got += (broken * fade,)
                if shade:
                    got += (1.0 - (1.0 - tone) * fade,)
            return got

        if not self._bins or s.size == 0:
            return out()
        lo = int(math.floor(float(s.min()) / cfg.FEATURE_BIN))
        hi = int(math.floor(float(s.max()) / cfg.FEATURE_BIN))
        entries = {e for key in range(lo, hi + 1) for e in self._bins.get(key, ())}
        for e in sorted(entries):
            ds, do = s - e.s, offset - e.offset
            u = (ds * e.cos + do * e.sin) * e.inv_len
            v = (do * e.cos - ds * e.sin) * e.inv_wid
            if e.shape == 2.0:
                r = np.sqrt(u * u + v * v)
            else:
                r = (np.abs(u) ** e.shape + np.abs(v) ** e.shape) ** (1.0 / e.shape)
            if e.rough > 0.0:
                ang = np.arctan2(v, u)
                phase = e.phase
                r = r * (
                    1.0
                    + e.rough
                    * (
                        0.5
                        + 0.25 * np.sin(2.0 * ang + phase)
                        + 0.15 * np.sin(3.0 * ang + 2.3 * phase)
                        + 0.10 * np.sin(5.0 * ang + 4.1 * phase)
                    )
                )
            q = np.clip((1.0 - r) / e.edge, 0.0, 1.0)
            q = np.where((np.abs(u) < 1.0) & (np.abs(v) < 1.0), q, 0.0)
            w = q * q * (3.0 - 2.0 * q)
            total += e.height * w
            depth = np.maximum(depth, w)
            if e.broken and e.height < 0.0:
                broken += -e.height * w
            if shade and (e.shade != 1.0 or e.pattern):
                # Its colour has a fairly crisp edge; a smooth hollow's fades in as it does.
                inside = np.clip((1.0 - r) / max(0.06, 0.8 * e.edge if e.edge >= 0.5 else 0.06), 0.0, 1.0)
                colour = np.full(s.shape, e.shade)
                if e.pattern == 1:
                    # A cover's cast face: a lighter steel frame round it, a dark gap inside that,
                    # and on the lid two rings and a cross of raised bars catching the light.
                    a = np.abs(ds * e.cos + do * e.sin) * e.inv_len
                    b = np.abs(do * e.cos - ds * e.sin) * e.inv_wid
                    bars = (np.minimum(a, b) < 0.07) & (r < 0.78)
                    rings = (np.abs(r - 0.42) < 0.05) | (np.abs(r - 0.72) < 0.04)
                    colour = colour * np.where(bars | rings, 1.5, 1.0)
                    colour = np.where(r > 0.86, 1.25 * e.shade, colour)          # the frame
                    colour = np.where((r > 0.8) & (r <= 0.86), 0.45 * e.shade, colour)   # the gap
                tone = tone * (1.0 - inside * (1.0 - colour))
        fade = np.clip(1.0 - (np.abs(offset) - self.half_road) / 0.5, 0.0, 1.0)
        return out(fade)

    def _feature_fade(self, offset: float) -> float:
        """Features cover the lanes and fade out across the first of the shoulder."""

        over = abs(offset) - self.half_road
        if over <= 0.0:
            return 1.0
        return max(0.0, 1.0 - over / 0.5)

    def _on_road(self, x: float, z: float) -> bool:
        terrain = self.terrain
        if not self._count or x < 0.0 or x > terrain.width or z < 0.0 or z > terrain.height:
            return False
        ix = min(max(int(x / terrain.cell_size_x), 0), terrain.res_x - 1)
        iz = min(max(int(z / terrain.cell_size_z), 0), terrain.res_z - 1)
        return bool(self._road_mask_any[ix, iz])

    # -- queries ------------------------------------------------------------

    def locate(self, x: float, z: float) -> Optional[tuple[float, float]]:
        """Road coordinates of a point: ``(station, offset left of centre)``."""

        hit = self._project(x, z)
        if hit is None:
            return None
        j, t, offset, _, _ = hit
        return self._s[j] + (self._s[j + 1] - self._s[j]) * t, offset

    def point_at(self, s: float, offset: float, include_features: bool = False):
        """World ``(x, y, z)`` of a point given in road coordinates."""

        if self._count < 2:
            return None
        j = min(max(bisect_right(self._s, s) - 1, 0), self._count - 2)
        span = self._s[j + 1] - self._s[j]
        t = min(max((s - self._s[j]) / span, 0.0), 1.0) if span > 1e-9 else 0.0
        ux = self._tx[j] + (self._tx[j + 1] - self._tx[j]) * t
        uz = self._tz[j] + (self._tz[j + 1] - self._tz[j]) * t
        inv = 1.0 / (math.hypot(ux, uz) or 1.0)
        x = self._cx[j] + (self._cx[j + 1] - self._cx[j]) * t - uz * inv * offset
        z = self._cz[j] + (self._cz[j + 1] - self._cz[j]) * t + ux * inv * offset
        y = self._surface(j, t, offset)
        if include_features:
            entries = self._bins.get(int(math.floor(s / cfg.FEATURE_BIN)))
            if entries:
                y += self._feature_fade(offset) * self._feature_height(s, offset, entries)
        return x, y, z

    def conform_weight(self, s):
        """How fully the road follows the one it joins at station(s) ``s``: 0 to 1 per zone."""
        s = np.asarray(s, dtype=float)
        weights = []
        for lo, hi, fade, _ in self._conform:
            d = np.maximum(np.maximum(lo - s, s - hi), 0.0)
            u = np.clip(d / max(fade, 1e-6), 0.0, 1.0)
            weights.append(1.0 - u * u * (3.0 - 2.0 * u))
        return weights

    def _conformed(self, s: float, x: float, z: float, height: float) -> float:
        for (lo, hi, fade, heights), at in zip(self._conform, self._conform_at):
            d = max(lo - s, s - hi, 0.0)
            if d >= fade:
                continue
            u = d / fade if fade > 1e-6 else 0.0
            w = 1.0 - u * u * (3.0 - 2.0 * u)
            there = at(x, z) if at is not None else float(heights(np.array([[x, z]]))[0])
            height += w * (there - height)
        return height

    def flare_extra(self, s: float) -> float:
        """Extra paved width each side at station ``s`` from junction corners."""
        extra = 0.0
        for at, direction, radius in self._flares:
            d = (at - s) * direction  # distance before the road's end
            if 0.0 <= d < radius:
                # (Never below nought: at the very end, ``d`` -0.0, the two squares differed in their last digit.)
                extra = max(extra, radius - math.sqrt(max(radius * radius - (radius - d) ** 2, 0.0)))
            elif -0.5 <= d < 0.0:
                extra = max(extra, radius)
        return extra

    def sample(
        self,
        x: float,
        z: float,
        include_features: bool = True,
        tyre: Optional[Tuple[float, float, float]] = None,
    ) -> Optional[Tuple[float, bool]]:
        """Surface under a point: ``(height, on the paved deck)`` or None.

        With ``tyre = (vx, vz, radius)`` the height is where a rolling tyre of
        that radius rests: it bridges holes shorter than its own footprint and
        meets a raised edge before the axle is over it.
        """

        if self.snow is not None:
            self.last_bank = (0.0, 0.0)
        if self._use_mask and not self._on_road(x, z):
            return None
        hit = self._project(x, z)
        if hit is None:
            return None
        j, t, offset, ux, uz = hit
        if not self._use_mask and (t <= 0.0 or t >= 1.0):
            # Past the end of the road there is no road: in a network that
            # ground belongs to whatever this road joins.
            k = j if t <= 0.0 else j + 1
            along = (x - self._cx[k]) * ux + (z - self._cz[k]) * uz
            if (t <= 0.0 and j == 0 and along < -0.3) or (
                t >= 1.0 and j == self._count - 2 and along > 0.3
            ):
                return None
        reach = abs(offset)
        span = self._span[j]
        if span == 1 and reach > self._deck_limit:
            return None  # off the side of a bridge
        s = self._s[j] + (self._s[j + 1] - self._s[j]) * t
        if self._outer_extent > 0.0 and reach > self._outer_limit:
            if span == 2:
                # In a tunnel the floor carries on to the wall.
                offset = self._outer_limit if offset > 0.0 else -self._outer_limit
            elif not (self._flares and reach <= self.half_road + self.flare_extra(s)):
                # (A junction's paved corner reaches further out than the road's own verge.)
                return None
        height = self._surface(j, t, offset)
        if self._conform:
            height = self._conformed(s, x, z, height)
        on_deck = reach <= self.half_road or (
            bool(self._flares) and reach <= self.half_road + self.flare_extra(s)
        )
        if include_features and self.snow is not None and not on_deck and span == 0:
            # A bank of snow beside the road, over whatever ground is there (see ``Terrain``).
            self.last_bank = self.snow.bank_at(s, offset)
        if not include_features or not self._bins:
            return height, on_deck
        entries = self._bins.get(int(math.floor(s / cfg.FEATURE_BIN)))
        if not entries:
            return height, on_deck
        best = self._feature_fade(offset) * self._feature_height(s, offset, entries)
        if tyre is not None:
            vx, vz, radius = tyre
            speed = math.hypot(vx, vz)
            if speed > 0.5:
                along = (vx * ux + vz * uz) / speed
                across = (vz * ux - vx * uz) / speed
            else:
                along, across = 1.0, 0.0
            r2 = radius * radius
            d = 0.05
            while d <= cfg.TYRE_ENVELOPE_REACH + 1e-9 and d < radius:
                lift = radius - math.sqrt(r2 - d * d)
                for sign in (-1.0, 1.0):
                    o_k = offset + sign * d * across
                    value = (
                        self._feature_fade(o_k)
                        * self._feature_height(s + sign * d * along, o_k, entries)
                        - lift
                    )
                    if value > best:
                        best = value
                d += 0.05
        return height + best, on_deck

    def open_ground(self, x: float, z: float, y: Optional[float] = None) -> bool:
        """Whether a point is beside the road on open ground: off the pavement, on no bridge, in no tunnel.

        The road keeps a graded verge out to some way from its edge.  Ground that was left or
        built higher than that verge (a hillside, the plot of a house) is the ground there.
        """
        hit = self.sample(x, z, False)
        if hit is None or hit[1]:
            return False
        found = self._project(x, z)
        return found is not None and self._span[found[0]] == 0

    def height_at(
        self, x: float, z: float, include_features: bool = True, y: Optional[float] = None
    ) -> Optional[float]:
        hit = self.sample(x, z, include_features)
        return None if hit is None else hit[0]

    def contact_height(
        self, x: float, z: float, vx: float, vz: float, radius: float, y: Optional[float] = None
    ) -> Optional[float]:
        """Height a rolling tyre of ``radius`` rests at over this point.

        On smooth road this is the surface height.  Near a pothole or bump the
        tyre is treated as a circle rolling along ``(vx, vz)``: it bridges
        holes shorter than its own footprint and meets a raised edge before
        the axle is over it.
        """

        hit = self.sample(x, z, True, (vx, vz, radius))
        return None if hit is None else hit[0]


def _relief_cells(surface, features, stations: np.ndarray, offsets: np.ndarray) -> dict:
    """Deck cells that a pothole or bump touches, with the mesh spacing each needs.

    Cells are keyed ``(ring index, offset index)``.  Sharp-edged holes get a
    finer grid than gentle swells.
    """

    cells: dict[tuple[int, int], float] = {}
    if len(stations) < 2 or len(offsets) < 2:
        return cells
    reach = surface.half_road + 0.5
    for feature in features:
        half_len = 0.5 * float(feature["length"])
        half_wid = 0.5 * float(feature["width"])
        if half_len <= 1e-6 or half_wid <= 1e-6:
            continue
        s0, o0 = float(feature["s"]), float(feature["offset"])
        wall = float(feature.get("edge", 1.0)) * min(half_len, half_wid)
        spacing = min(max(0.5 * wall, cfg.RELIEF_CELL_MIN), cfg.RELIEF_CELL_MAX)
        if feature.get("pattern"):
            spacing = 0.5 * cfg.RELIEF_CELL_MIN    # a cover's cast face is fine work
        yaw = float(feature.get("yaw", 0.0))
        if yaw:
            # Turned, it reaches this far along the road and across it.
            c, sn = abs(math.cos(yaw)), abs(math.sin(yaw))
            half_len, half_wid = half_len * c + half_wid * sn, half_len * sn + half_wid * c
        o_lo, o_hi = max(o0 - half_wid, -reach), min(o0 + half_wid, reach)
        i_lo = max(int(np.searchsorted(stations, s0 - half_len, side="right")) - 1, 0)
        i_hi = min(int(np.searchsorted(stations, s0 + half_len, side="left")), len(stations) - 1)
        j_lo = max(int(np.searchsorted(offsets, o_lo, side="right")) - 1, 0)
        j_hi = min(int(np.searchsorted(offsets, o_hi, side="left")), len(offsets) - 1)
        for i in range(i_lo, i_hi):
            for j in range(j_lo, j_hi):
                key = (i, j)
                cells[key] = min(cells.get(key, spacing), spacing)
    return cells


def _relief_cell_vertices(
    surface, corners, s_range, o_range, dir0, dir1, spacing: float, base_col
) -> np.ndarray:
    """Finely meshed copy of one deck cell with the features pressed into it.

    Returns vertices as ``x y z r g b a nx ny nz``.  Along the cell's border the
    features are zero, so it lines up with the plain deck around it.  The
    normal carries only the tilt the feature adds, so untouched road still
    lights exactly like the rest of the deck.
    """

    a, b, c, d = (np.asarray(p, dtype=float) for p in corners)
    s0, s1 = s_range
    o0, o1 = o_range
    nu = max(1, int(math.ceil((s1 - s0) / spacing)))
    nv = max(1, int(math.ceil((o1 - o0) / spacing)))
    u = np.linspace(0.0, 1.0, nu + 1)[:, None, None]
    v = np.linspace(0.0, 1.0, nv + 1)[None, :, None]
    pos = (1 - u) * (1 - v) * a + (1 - u) * v * b + u * (1 - v) * c + u * v * d
    s_grid = np.broadcast_to(s0 + (s1 - s0) * u[..., 0], (nu + 1, nv + 1))
    o_grid = np.broadcast_to(o0 + (o1 - o0) * v[..., 0], (nu + 1, nv + 1))
    height, depth, broken, tone = surface.feature_heights(s_grid, o_grid, holes=True, shade=True)
    pos = pos.copy()
    pos[..., 1] += height

    # Slope of the feature alone, along and across the road.
    d_s = np.gradient(height, axis=0) / max((s1 - s0) / nu, 1e-6)
    d_o = np.gradient(height, axis=1) / max((o1 - o0) / nv, 1e-6)
    along = dir0[None, :] + (dir1 - dir0)[None, :] * u[..., 0]  # (nu+1, 2)
    along = along / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    tx = along[:, 0][:, None]
    tz = along[:, 1][:, None]
    # A swell a few centimetres high over a metre is felt, not seen: only
    # slopes steep enough to catch the light (the walls of a hole, a sharp
    # bump) tilt the normal.  Otherwise a low sun paints a dark stripe across
    # the road at every gentle ridge.
    steep = np.clip((np.hypot(d_s, d_o) - cfg.RELIEF_LIT_SLOPE[0])
                    / (cfg.RELIEF_LIT_SLOPE[1] - cfg.RELIEF_LIT_SLOPE[0]), 0.0, 1.0)
    d_s, d_o = d_s * steep, d_o * steep
    normal = np.stack([-d_s * tx + d_o * tz, np.ones_like(height), -d_s * tz - d_o * tx], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)

    # A hole shows the darker, dirtier base under the asphalt; a raised patch
    # is only slightly off the road colour.
    base = np.asarray(base_col[:3], dtype=float)
    # The broken edge is already dark a centimetre down, so the walls read as
    # exposed base rather than as bright asphalt.
    # (Where the whole road has sunk a few centimetres nothing is broken, and nothing shows:
    # tinted, that is a dark stripe from kerb to kerb.)
    hole = np.clip(broken / cfg.POTHOLE_TINT_DEPTH, 0.0, 1.0)
    swell = np.where(height > 0.0, depth, 0.0)
    tint = np.array(cfg.POTHOLE_FLOOR_TINT, dtype=float)
    rgb = base[None, None, :] * (1.0 - hole[..., None] * (1.0 - tint[None, None, :]))
    rgb = rgb * (1.0 - cfg.BUMP_PATCH_SHADE * (swell * steep)[..., None])
    rgb = np.clip(rgb * tone[..., None], 0.0, 1.0)      # a patch's asphalt, a cover's iron
    alpha = np.full(height.shape + (1,), float(base_col[3]) if len(base_col) > 3 else 1.0)
    grid = np.concatenate([pos, rgb, alpha, normal], axis=-1)

    p00, p01 = grid[:-1, :-1], grid[:-1, 1:]
    p10, p11 = grid[1:, :-1], grid[1:, 1:]
    tris = np.stack([p00, p01, p10, p10, p01, p11], axis=2)
    return tris.reshape(-1, 10)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
# Public API


def build_road_vertices(
    terrain,
    path: List[Tuple[float, float]],
    lane_width: float,
    lanes: int,
    shoulder: float,
    road_height: float,
    cross_pitch: float,
    cross_pitch_profile=None,
    cross_pitch_mode: str = "crown",
    ditch_width: Optional[float] = None,
    ditch_depth: Optional[float] = None,
    road_color=cfg.ROAD_COL,
    skirt_color=None,
    drive_line: Optional[List[Tuple[float, float]]] = None,
    surface_features: Optional[Sequence[dict]] = None,
    **_: dict,
) -> dict[str, np.ndarray]:
    if ditch_width is None:
        ditch_width = cfg.DITCH_WIDTH_MAX
    if ditch_depth is None:
        ditch_depth = cfg.DITCH_DEPTH_MIN

    if skirt_color is None:
        skirt_color = road_color

    def base_height(x: float, z: float) -> float:
        return float(terrain.get_height(x, z, include_roads=False))

    cell = min(terrain.cell_size_x, terrain.cell_size_z)
    along_step = max(cell * cfg.ALONG_STEP_FACTOR, 0.35)
    half_road = 0.5 * lane_width * lanes
    half_plus_sh = half_road + shoulder

    path_np = [np.array(p, float) for p in path]
    lane_span = max(cfg.LANE_COUNT_MIN, min(cfg.LANE_COUNT_MAX, lanes))
    if cfg.LANE_COUNT_MAX > cfg.LANE_COUNT_MIN:
        t = (lane_span - cfg.LANE_COUNT_MIN) / (cfg.LANE_COUNT_MAX - cfg.LANE_COUNT_MIN)
    else:
        t = 0.0
    smooth_span = (
        cfg.ROAD_PROFILE_SMOOTH_MIN
        + t * (cfg.ROAD_PROFILE_SMOOTH_MAX - cfg.ROAD_PROFILE_SMOOTH_MIN)
    )

    # The collision surface built by ``apply_plan`` already holds this exact
    # geometry; reuse it rather than evaluating every cross-section again.
    road_surface = getattr(terrain, "road_surface", None)
    profile = getattr(road_surface, "profile", None)
    reuse = (
        profile is not None
        and profile.get("key") == _profile_key(
            path_np, half_road, shoulder, road_height, cross_pitch, cross_pitch_mode, ditch_width
        )
        and (
            cross_pitch_profile is profile.get("cross_pitch_profile")
            or (not cross_pitch_profile and not profile.get("cross_pitch_profile"))
        )
    )
    if not reuse:
        profile = _collect_profile(
            terrain,
            path_np,
            half_road,
            shoulder,
            road_height,
            cross_pitch,
            cross_pitch_profile,
            cross_pitch_mode,
            ditch_width,
            ditch_depth,
            along_step,
            smooth_span,
        )

    samples = profile["samples"]
    sample_info = profile["sample_info"]
    offsets = profile["offsets"]
    ditch_sigma = profile["ditch_sigma"]
    curb_height = profile["curb_height"]

    # prepare lane-marking definitions
    lines_list: list[tuple[float, list[float], bool]] = []
    left_edge_off = -half_road
    right_edge_off = half_road
    left_edge_col = cfg.WHITE_COL
    right_edge_col = cfg.YELLOW_COL if lanes == 1 else cfg.WHITE_COL
    lines_list.append((left_edge_off, left_edge_col, False))
    for k in range(1, lanes):
        off = -half_road + k * lane_width
        is_yellow = False
        if lanes % 2 == 0:
            if abs(off) < 1e-3:
                is_yellow = True
        else:
            mid_left = -half_road + (lanes // 2) * lane_width
            mid_right = mid_left + lane_width
            if abs(off - mid_left) < 1e-3 or abs(off - mid_right) < 1e-3:
                is_yellow = True
        col = cfg.YELLOW_COL if is_yellow else cfg.WHITE_COL
        dotted = not is_yellow
        lines_list.append((off, col, dotted))
    lines_list.append((right_edge_off, right_edge_col, False))

    period = cfg.DASH_LENGTH + cfg.GAP_LENGTH
    line_half = cfg.LINE_WIDTH * 0.5

    rings: list[list[list[float]]] = []
    ring_heights: list[np.ndarray] = []
    for info in sample_info:
        if reuse:
            cached = info["heights"]
            cx, cz = float(info["center"][0]), float(info["center"][1])
            nx, nz = float(info["nrm2"][0]), float(info["nrm2"][1])
            rings.append(
                [[cx + nx * off, float(y), cz + nz * off] for off, y in zip(offsets, cached)]
            )
            ring_heights.append(cached)
            continue
        ring: list[list[float]] = []
        heights: list[float] = []
        for off in offsets:
            x = info["center"][0] + info["nrm2"][0] * off
            z = info["center"][1] + info["nrm2"][1] * off
            y = _road_surface_height(
                terrain,
                base_height,
                info,
                off,
                half_road,
                shoulder,
                curb_height,
                float(info.get("cross_pitch", cross_pitch)),
                ditch_sigma,
                info["ditch_width"],
            )
            ring.append([x, y, z])
            heights.append(float(y))
        rings.append(ring)
        ring_heights.append(np.array(heights, dtype=float))

    deck_vertices: list[float] = []
    skirt_vertices: list[float] = []

    def emit_quad(bucket: list[float], a, b, c, d, cols):
        col_a, col_b, col_c, col_d = (list(cols[0]), list(cols[1]), list(cols[2]), list(cols[3]))
        bucket.extend(a + col_a)
        bucket.extend(b + col_b)
        bucket.extend(c + col_c)
        bucket.extend(c + col_c)
        bucket.extend(b + col_b)
        bucket.extend(d + col_d)

    road_col = list(road_color)
    skirt_col = list(skirt_color)
    shoulder_col = [
        float(0.5 * (rc + sc)) for rc, sc in zip(road_col[:3], skirt_col[:3])
    ]
    if len(road_col) > 3:
        shoulder_alpha = float(0.5 * (road_col[3] + skirt_col[3]))
        shoulder_col.append(shoulder_alpha)
    else:
        shoulder_col.append(1.0)
    if len(shoulder_col) < 4:
        shoulder_col.extend([1.0] * (4 - len(shoulder_col)))
    deck_limit = half_road + shoulder + 1e-6

    feature_surface = getattr(terrain, "road_surface", None) if surface_features else None
    ring_stations = np.array([float(info["s"]) for info in sample_info], dtype=float)
    relief_cells = (
        _relief_cells(feature_surface, surface_features, ring_stations, np.array(offsets, dtype=float))
        if feature_surface is not None
        else {}
    )
    relief_parts: list[np.ndarray] = []

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(len(r0) - 1):
            off_a = abs(offsets[j])
            off_b = abs(offsets[j + 1])
            spacing = relief_cells.get((i, j))
            if spacing is not None:
                if off_a <= half_road + 1e-6 and off_b <= half_road + 1e-6:
                    cell_col = road_col
                elif off_a <= deck_limit or off_b <= deck_limit:
                    cell_col = shoulder_col
                else:
                    cell_col = skirt_col
                relief_parts.append(
                    _relief_cell_vertices(
                        feature_surface,
                        (r0[j], r0[j + 1], r1[j], r1[j + 1]),
                        (ring_stations[i], ring_stations[i + 1]),
                        (offsets[j], offsets[j + 1]),
                        np.asarray(sample_info[i]["dir2"], dtype=float),
                        np.asarray(sample_info[i + 1]["dir2"], dtype=float),
                        spacing,
                        cell_col,
                    )
                )
                continue
            if off_a <= deck_limit or off_b <= deck_limit:
                in_lane = (
                    off_a <= half_road + 1e-6 and off_b <= half_road + 1e-6
                )
                if in_lane:
                    col0 = road_col
                    col1 = road_col
                    col2 = road_col
                    col3 = road_col
                else:
                    col0 = shoulder_col
                    col1 = shoulder_col
                    col2 = shoulder_col
                    col3 = shoulder_col
                emit_quad(
                    deck_vertices,
                    r0[j],
                    r0[j + 1],
                    r1[j],
                    r1[j + 1],
                    (col0, col1, col2, col3),
                )
            else:
                emit_quad(
                    skirt_vertices,
                    r0[j],
                    r0[j + 1],
                    r1[j],
                    r1[j + 1],
                    (skirt_col, skirt_col, skirt_col, skirt_col),
                )

    def _line_height(surface_y: float, offset: float) -> float:
        return surface_y + cfg.LINE_EPS

    offsets_np = np.array(offsets, dtype=float)
    uniform_offsets = False
    offset_min = 0.0
    offset_inv_step = 0.0
    if len(offsets_np) >= 2:
        diffs = np.diff(offsets_np)
        step = float(diffs[0])
        if abs(step) > 1e-9 and np.allclose(diffs, step, atol=1e-6, rtol=1e-6):
            uniform_offsets = True
            offset_min = float(offsets_np[0])
            offset_inv_step = 1.0 / step

    def _sample_cached_height(idx: int, offset: float) -> float:
        heights_arr = ring_heights[idx]
        if len(heights_arr) == 0:
            return 0.0
        if uniform_offsets:
            if offset <= offsets_np[0]:
                return float(heights_arr[0])
            if offset >= offsets_np[-1]:
                return float(heights_arr[-1])
            t = (offset - offset_min) * offset_inv_step
            base_idx = int(math.floor(t))
            if base_idx >= len(heights_arr) - 1:
                return float(heights_arr[-1])
            frac = t - base_idx
            h0 = heights_arr[base_idx]
            h1 = heights_arr[base_idx + 1]
            return float(h0 + (h1 - h0) * frac)
        return float(np.interp(offset, offsets_np, heights_arr))

    # Paint follows the surface, so lines ride over bumps and into dips.
    line_relief = None
    if feature_surface is not None and len(ring_stations):
        line_relief = {}
        for off, _, _ in lines_list:
            pair = np.array([off - line_half, off + line_half], dtype=float)
            lift, _ = feature_surface.feature_heights(
                np.repeat(ring_stations[:, None], 2, axis=1),
                np.repeat(pair[None, :], len(ring_stations), axis=0),
            )
            for idx in range(len(ring_stations)):
                line_relief[(off, idx)] = lift[idx]

    line_vertices: list[float] = []
    driveline_vertices: list[float] = []
    for off, col, dotted in lines_list:
        prev_pair = None
        prev_emit = False
        for idx, (sample, info) in enumerate(zip(samples, sample_info)):
            c = sample["center"]
            nrm2 = sample["nrm2"]
            s_val = sample["s"]
            emit = True
            if dotted:
                emit = (s_val % period) < cfg.DASH_LENGTH
            left_off = off - line_half
            right_off = off + line_half
            left_y = _sample_cached_height(idx, left_off)
            right_y = _sample_cached_height(idx, right_off)
            if line_relief is not None:
                left_y += float(line_relief[(off, idx)][0])
                right_y += float(line_relief[(off, idx)][1])
            a = [
                c[0] + nrm2[0] * left_off,
                _line_height(left_y, left_off),
                c[1] + nrm2[1] * left_off,
            ]
            b = [
                c[0] + nrm2[0] * right_off,
                _line_height(right_y, right_off),
                c[1] + nrm2[1] * right_off,
            ]
            this_pair = [a, b]
            if prev_pair is not None and emit and prev_emit:
                emit_quad(
                    line_vertices,
                    prev_pair[0],
                    prev_pair[1],
                    this_pair[0],
                    this_pair[1],
                    (col, col, col, col),
                )
            prev_pair = this_pair
            prev_emit = emit

    # green driveline extrusion
    road_surface_query: Optional[RoadSurface] = None
    if drive_line:
        road_surface_query = getattr(terrain, "road_surface", None)
        if road_surface_query is None:
            road_surface_query = RoadSurface(terrain, profile)
        half_dl = cfg.DRIVE_LINE_WIDTH * 0.5
        green = [0.0, 1.0, 0.0, 1.0]
        prev_pair = None
        for p0, p1 in zip(drive_line[:-1], drive_line[1:]):
            h0 = road_surface_query.height_at(p0[0], p0[1]) if road_surface_query else None
            h1 = road_surface_query.height_at(p1[0], p1[1]) if road_surface_query else None
            if h0 is None or h1 is None:
                continue
            h0 = h0 + cfg.DRIVE_LINE_HEIGHT
            h1 = h1 + cfg.DRIVE_LINE_HEIGHT
            a0 = np.array([p0[0], h0, p0[1]])
            a1 = np.array([p1[0], h1, p1[1]])
            if not (np.isfinite(a0).all() and np.isfinite(a1).all()):
                continue
            seg = a1 - a0
            dir2 = np.array([seg[0], seg[2]], dtype=float)
            L = np.linalg.norm(dir2)
            if L < 1e-6:
                continue
            dir2 /= L
            nrm2 = np.array([-dir2[1], dir2[0]], dtype=float)
            left = (a0 + np.array([nrm2[0]*half_dl, 0, nrm2[1]*half_dl])).tolist()
            right= (a0 - np.array([nrm2[0]*half_dl, 0, nrm2[1]*half_dl])).tolist()
            this_pair = [left, right]
            if prev_pair is not None:
                emit_quad(
                    driveline_vertices,
                    prev_pair[0],
                    prev_pair[1],
                    this_pair[0],
                    this_pair[1],
                    (green, green, green, green),
                )
            prev_pair = this_pair

    def _to_array(values: list[float]) -> np.ndarray:
        if not values:
            return np.zeros(0, dtype="f4")
        return np.array(values, dtype="f4")

    return {
        "deck": _to_array(deck_vertices),
        "skirt": _to_array(skirt_vertices),
        "lines": _to_array(line_vertices),
        "driveline": _to_array(driveline_vertices),
        # Deck cells with potholes and bumps pressed in: x y z, rgba, normal.
        "relief": (
            np.concatenate(relief_parts).astype("f4").ravel()
            if relief_parts
            else np.zeros(0, dtype="f4")
        ),
    }


def build_speed_sign_vertices(
    terrain,
    path: List[Tuple[float, float]],
    lane_width: float,
    lanes: int,
    shoulder: float,
    speed_limits: Optional[List[dict]] = None,
) -> tuple[np.ndarray, list[dict]]:
    """Return geometry for sign posts and textured sign billboards.

    The function returns a tuple ``(posts, billboards)`` where ``posts`` is a
    NumPy array of colored vertices for the vertical sign posts and
    ``billboards`` is a list of dictionaries with keys ``"speed"`` and
    ``"verts"`` describing the textured quads that display the generated sign
    images.
    """
    if not speed_limits:
        return np.zeros((0, 7), dtype="f4"), []

    path_np = [np.array(p, float) for p in path]
    half_road = 0.5 * lane_width * lanes
    half_plus_sh = half_road + shoulder

    post_verts: list[float] = []
    billboards: list[dict] = []

    def emit_rect(center, right, up, width, height, color):
        hw = width * 0.5
        hh = height * 0.5
        a = (center - right * hw - up * hh).tolist()
        b = (center + right * hw - up * hh).tolist()
        c = (center - right * hw + up * hh).tolist()
        d = (center + right * hw + up * hh).tolist()
        post_verts.extend(a + color)
        post_verts.extend(b + color)
        post_verts.extend(c + color)
        post_verts.extend(c + color)
        post_verts.extend(b + color)
        post_verts.extend(d + color)

    gray = [0.6, 0.6, 0.6, 1.0]

    for seg in speed_limits:
        idx = seg.get("sign_idx")
        if idx is None or idx < 0 or idx >= len(path_np):
            continue
        c = path_np[idx]
        if idx < len(path_np) - 1:
            tvec = path_np[idx + 1] - path_np[idx]
        else:
            tvec = path_np[idx] - path_np[idx - 1]
        L = float(np.linalg.norm(tvec))
        if L <= 1e-6:
            continue

        dir2 = tvec / L
        forward = np.array([-dir2[0], 0.0, -dir2[1]])
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right) + 1e-8
        up = np.array([0.0, 1.0, 0.0])

        sign_off = half_plus_sh + 2.0
        sx = c[0] + right[0] * sign_off
        sz = c[1] + right[2] * sign_off
        ground_y = terrain.get_height(sx, sz)
        sy = ground_y + 2.0
        center = np.array([sx, sy, sz])

        # Sign dimensions (in meters)
        sign_w = 1.2
        sign_h = 1.6

        # Post behind the sign
        post_width = 0.1
        post_height = (sy - sign_h * 0.5) - ground_y
        post_center = np.array([sx, ground_y + post_height * 0.5, sz]) - forward * 0.02
        emit_rect(post_center, right, up, post_width, post_height, gray)

        # Textured quad for the sign face
        hw = sign_w * 0.5
        hh = sign_h * 0.5
        a = (center - right * hw - up * hh).tolist()
        b = (center + right * hw - up * hh).tolist()
        c2 = (center - right * hw + up * hh).tolist()
        d = (center + right * hw + up * hh).tolist()
        billboard = {
            "speed": seg["speed_mph"],
            "verts": np.array(
                [
                    *a, 0.0, 1.0,
                    *b, 1.0, 1.0,
                    *c2, 0.0, 0.0,
                    *b, 1.0, 1.0,
                    *d, 1.0, 0.0,
                    *c2, 0.0, 0.0,
                ],
                dtype="f4",
            ),
        }
        billboards.append(billboard)

    return np.array(post_verts, dtype="f4"), billboards


def apply_plan(terrain, path: List[Tuple[float, float]], params: dict, rng: Optional[np.random.Generator] = None) -> None:
    """Apply non-destructive road data to the terrain."""

    terrain.road_surface = None
    terrain.road_design = None
    if not path:
        return

    road_friction = float(params.get("road_friction", 0.0))
    if road_friction <= 0.0:
        return

    lane_width = params.get("lane_width", cfg.LANE_WIDTH_MIN)
    lanes = params.get("lanes", 1)
    shoulder = params.get("shoulder", 0.0)
    road_height = float(params.get("road_height", 0.0))
    cross_pitch = float(params.get("cross_pitch", 0.0))
    cross_pitch_profile = params.get("cross_pitch_profile")
    cross_pitch_mode = str(params.get("cross_pitch_mode", "crown"))
    ditch_width = float(params.get("ditch_width", cfg.DITCH_WIDTH_MAX))
    ditch_depth = float(params.get("ditch_depth", cfg.DITCH_DEPTH_MIN))

    half_span = 0.5 * lane_width * lanes + shoulder
    if half_span <= 0.0:
        return

    cell = min(terrain.cell_size_x, terrain.cell_size_z)
    along_step = max(cell * cfg.ALONG_STEP_FACTOR, 0.35)
    offsets = np.linspace(-half_span, half_span, max(6, lanes * 3 + 3))
    path_np = [np.array(p, float) for p in path]

    lane_span = max(cfg.LANE_COUNT_MIN, min(cfg.LANE_COUNT_MAX, lanes))
    if cfg.LANE_COUNT_MAX > cfg.LANE_COUNT_MIN:
        t = (lane_span - cfg.LANE_COUNT_MIN) / (cfg.LANE_COUNT_MAX - cfg.LANE_COUNT_MIN)
    else:
        t = 0.0
    smooth_span = (
        cfg.ROAD_PROFILE_SMOOTH_MIN
        + t * (cfg.ROAD_PROFILE_SMOOTH_MAX - cfg.ROAD_PROFILE_SMOOTH_MIN)
    )

    half_road = 0.5 * lane_width * lanes
    max_pitch = abs(cross_pitch)
    if cross_pitch_profile and not callable(cross_pitch_profile):
        max_pitch = max(
            [max_pitch] + [abs(float(seg.get("cross_pitch", cross_pitch))) for seg in cross_pitch_profile]
        )
    _grade_terrain(
        terrain,
        path_np,
        half_road,
        shoulder,
        road_height,
        math.tan(max_pitch) * half_road,
        along_step,
        lanes=int(lanes),
        max_grade=params.get("max_grade"),
        steep_sections=params.get("steep_sections"),
    )

    profile = _collect_profile(
        terrain,
        path_np,
        half_road,
        shoulder,
        road_height,
        cross_pitch,
        cross_pitch_profile,
        cross_pitch_mode,
        ditch_width,
        ditch_depth,
        along_step,
        smooth_span,
    )

    for sample in profile["samples"]:
        c = sample["center"]
        nrm2 = sample["nrm2"]
        for off in offsets:
            x = c[0] + nrm2[0] * off
            z = c[1] + nrm2[1] * off
            if x < 0 or x > terrain.width or z < 0 or z > terrain.height:
                continue
            ix = min(max(int(x / terrain.cell_size_x), 0), terrain.res_x - 1)
            iz = min(max(int(z / terrain.cell_size_z), 0), terrain.res_z - 1)
            terrain.road_friction[ix, iz] = road_friction

    terrain.road_surface = RoadSurface(terrain, profile, params.get("surface_features"))
